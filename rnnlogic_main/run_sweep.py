import argparse
import fcntl
import gc
import json
import os
import random
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch

WORK_ROOT = Path("/kaggle/working")
REPO_DIR = WORK_ROOT / "RNNLogic"
RESULTS_DIR = WORK_ROOT / "results"
RULES_DIR = WORK_ROOT / "rules"
GIT_SYNC_DIR = WORK_ROOT / "_git_sync"

if str(WORK_ROOT) not in sys.path:
    sys.path.insert(0, str(WORK_ROOT))
if str(REPO_DIR / "src") not in sys.path:
    sys.path.insert(0, str(REPO_DIR / "src"))

import data as rl_data
from setup_env import prepare_rnnlogic_workdir
from eval_faithfulness import evaluate_weighted_forward_rules, load_relations_info
from repaired_em import (
    load_base_cfg,
    parse_mined_rules,
    train_predictor_best_valid,
    run_repaired_em_arm,
)

WN18RR_V1_S33_ANCHORS = {
    "pre_em": {"f1": 0.8409, "prec": 0.9024, "rec": 0.7872, "auc_pr": 0.8955, "bool_f1": 0.8473},
    "repaired_em": {"f1": 0.8256, "prec": 0.9103, "rec": 0.7553, "auc_pr": 0.8837, "bool_f1": 0.8294},
}


def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def atomic_write_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def save_weighted_forward_rules(path: Path, fwd_weighted):
    path.parent.mkdir(parents=True, exist_ok=True)
    sorted_rules = sorted(fwd_weighted, key=lambda x: (x[0], -x[2], len(x[1]), x[1]))
    lines = []
    for h_r, body, w in sorted_rules:
        body_str = "\t".join(str(b) for b in body)
        lines.append(f"{h_r}\t{body_str}\t{w:.8f}")
    tmp = path.with_suffix(".txt.tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def ensure_mined_rules(split_name: str, work_dir: Path) -> Path:
    mined_path = work_dir / "mined_rules.txt"
    if mined_path.exists() and mined_path.stat().st_size > 0:
        return mined_path

    miner_bin = REPO_DIR / "miner" / "rnnlogic"
    threads = max(1, os.cpu_count() or 4)
    # -iterations 0 skips C++ predictor scoring while dumping the exact 100% identical length-3 rule pool
    cmd = [
        str(miner_bin),
        "-data-path", str(work_dir),
        "-max-length", "3",
        "-threads", str(threads),
        "-lr", "0.01",
        "-wd", "0.0005",
        "-temp", "100",
        "-iterations", "0",
        "-top-n", "0",
        "-top-k", "0",
        "-top-n-out", "0",
        "-output-file", str(mined_path),
    ]
    print(f"[MINER] Mining length-3 rules for {split_name} using {threads} threads...")
    t0 = time.time()
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not mined_path.exists() or mined_path.stat().st_size == 0:
        print(res.stdout)
        print(res.stderr)
        raise RuntimeError(f"C++ miner failed for {split_name}")
    print(f"[MINER] Completed in {time.time() - t0:.2f}s -> {mined_path}")
    return mined_path


def _git(cmd, cwd, token):
    res = subprocess.run(["git"] + list(cmd), cwd=cwd, capture_output=True, text=True)
    if res.returncode != 0:
        err = res.stderr.replace(token, "***") if token else res.stderr
        raise RuntimeError(f"git {' '.join(cmd)} failed:\n{err}")
    return res.stdout.strip()


def restore_existing_from_repo():
    """Copy any previously synced results/rules from /kaggle/working/repo so restarts skip completed runs."""
    repo_src = WORK_ROOT / "repo" / "rnnlogic_main"
    if not repo_src.exists():
        return
    restored = 0
    for sub in ["results", "rules"]:
        src_dir = repo_src / sub
        if src_dir.exists():
            for fp in src_dir.rglob("*"):
                if fp.is_file():
                    dst = WORK_ROOT / sub / fp.relative_to(src_dir)
                    if not dst.exists():
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(fp, dst)
                        restored += 1
    if restored:
        print(f"[RESTORE] Restored {restored} previously completed result/rule file(s) from repo.")


def sync_to_github(split_label: str, user: str, repo: str, branch: str):
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if not token:
        print("[SYNC] GITHUB_TOKEN not set; skipping auto-push.")
        return

    url = f"https://{user}:{token}@github.com/{user}/{repo}.git"
    if GIT_SYNC_DIR.exists():
        shutil.rmtree(GIT_SYNC_DIR)

    try:
        _git(["clone", url, str(GIT_SYNC_DIR)], cwd=WORK_ROOT, token=token)
        _git(["config", "user.name", user], cwd=GIT_SYNC_DIR, token=token)
        _git(["config", "user.email", f"{user}@users.noreply.github.com"], cwd=GIT_SYNC_DIR, token=token)

        # Checkout existing remote branch or create it from main
        branches = _git(["branch", "-r"], cwd=GIT_SYNC_DIR, token=token)
        if f"origin/{branch}" in branches:
            _git(["checkout", "-B", branch, f"origin/{branch}"], cwd=GIT_SYNC_DIR, token=token)
        else:
            _git(["checkout", "-b", branch], cwd=GIT_SYNC_DIR, token=token)

        dst_root = GIT_SYNC_DIR / "rnnlogic_main"
        dst_root.mkdir(parents=True, exist_ok=True)

        # Sync scripts
        for fn in ["setup_env.py", "eval_faithfulness.py", "repaired_em.py", "run_sweep.py"]:
            src = WORK_ROOT / fn
            if src.exists():
                shutil.copy2(src, dst_root / fn)

        # Sync results and rules
        for sub in ["results", "rules"]:
            src_dir = WORK_ROOT / sub
            if src_dir.exists():
                for fp in src_dir.rglob("*"):
                    if fp.is_file() and not fp.name.endswith(".tmp"):
                        dst = dst_root / sub / fp.relative_to(src_dir)
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(fp, dst)

        _git(["add", "rnnlogic_main"], cwd=GIT_SYNC_DIR, token=token)
        status = _git(["status", "--porcelain"], cwd=GIT_SYNC_DIR, token=token)
        if not status:
            print(f"[SYNC] No new changes to push after {split_label}.")
            return

        _git(["commit", "-m", f"Add RNNLogic sweep outputs ({split_label})"], cwd=GIT_SYNC_DIR, token=token)
        _git(["push", "-u", "origin", branch], cwd=GIT_SYNC_DIR, token=token)
        print(f"[SYNC] Auto-pushed {split_label} cleanly to origin/{branch}!")
    except Exception as exc:
        msg = str(exc).replace(token, "***")
        print(f"[SYNC WARNING] Auto-push failed after {split_label} (local files are safe):\n{msg}")
    finally:
        if GIT_SYNC_DIR.exists():
            shutil.rmtree(GIT_SYNC_DIR, ignore_errors=True)


def run_single(
    split_name: str,
    raw_dir: Path,
    seed: int,
    arm: str,
    fixed_width: Optional[int],
    device: torch.device,
) -> dict:
    tag = arm if fixed_width is None else f"{arm}_fw{fixed_width}"
    json_path = RESULTS_DIR / split_name / f"{tag}_s{seed}.json"
    rules_path = RULES_DIR / split_name / f"{tag}_s{seed}.txt"

    if json_path.exists() and rules_path.exists():
        print(f"[SKIP] Already completed: {split_name} | {tag} | seed={seed}")
        return json.loads(json_path.read_text(encoding="utf-8"))

    t0 = time.time()
    set_all_seeds(seed)

    work_dir = prepare_rnnlogic_workdir(split_name, raw_dir)
    mined_path = ensure_mined_rules(split_name, work_dir)
    graph = rl_data.KnowledgeGraph(str(work_dir))
    base_cfg = load_base_cfg()

    _, _, num_fwd_rel, num_dir_rel = load_relations_info(raw_dir / "relations.dict")
    assert graph.relation_size == num_dir_rel == 2 * num_fwd_rel, (
        f"Relation count mismatch: graph={graph.relation_size}, dir={num_dir_rel}, fwd={num_fwd_rel}"
    )

    mined_rules = parse_mined_rules(mined_path, num_dir_rel)
    mined_fwd_set = {(h_r, body) for h_r, body in mined_rules if h_r < num_fwd_rel}

    print(
        f"\n[RUN] {split_name} | arm={tag} | seed={seed} | "
        f"|E_TV|={graph.entity_size} | |R_fwd|={num_fwd_rel} (dir={num_dir_rel}) | "
        f"train_facts={len(graph.train_facts)} | mined_fwd={len(mined_fwd_set)} (total={len(mined_rules)})",
        flush=True,
    )

    if arm == "pre_em":
        pred_model, fwd_weighted, arm_meta = train_predictor_best_valid(
            graph, mined_rules, base_cfg, device, epochs=5,
        )
        del pred_model
    elif arm == "repaired_em":
        fwd_weighted, arm_meta = run_repaired_em_arm(
            graph=graph,
            mined_rules=mined_rules,
            split_name=split_name,
            base_cfg=base_cfg,
            device=device,
            num_em_iters=5,
            em_lr=1e-3,
            prior_weight=0.001,
            fixed_width=fixed_width,
        )
    else:
        raise ValueError(f"Unknown arm: {arm}")

    save_weighted_forward_rules(rules_path, fwd_weighted)
    eval_res = evaluate_weighted_forward_rules(raw_dir, fwd_weighted, mined_fwd_set=mined_fwd_set)

    elapsed_sec = round(time.time() - t0, 2)
    payload = {
        "split": split_name,
        "arm": tag,
        "seed": seed,
        "elapsed_sec": elapsed_sec,
        "rules_file": str(rules_path.relative_to(WORK_ROOT)),
        "arm_meta": arm_meta,
        "eval": eval_res,
    }
    atomic_write_json(json_path, payload)

    lin = eval_res["diagnostics"]["Native_Linear"]
    bor = eval_res["diagnostics"]["Calibrated_Boolean_OR"]
    cov = eval_res["active_covering_SI"]
    compact_stdout = {
        "split": split_name,
        "arm": tag,
        "seed": seed,
        "elapsed_sec": elapsed_sec,
        "pool_stats": eval_res["pool_stats"],
        "Native_Linear": lin,
        "Calibrated_Boolean_OR": bor,
        "active_covering_SI": cov,
        "sweep_linear_f1": {k: v["f1"] for k, v in eval_res["sweep_linear"].items()},
        "sweep_linear_faith": {k: v["faith"] for k, v in eval_res["sweep_linear"].items()},
        "sweep_bool_or_f1": {k: v["f1"] for k, v in eval_res["sweep_boolean_or"].items()},
    }
    print("=== RESULT_JSON_START ===")
    print(json.dumps(compact_stdout))
    print("=== RESULT_JSON_END ===", flush=True)

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return payload


def print_summary_table(results: List[dict]):
    print("\n================ SWEEP SUMMARY ================")
    header = (
        f"{'Split':<13} {'Arm':<14} {'Seed':<5} {'Fwd':>5} {'Kept%':>6} "
        f"{'LinF1':>7} {'Prec':>7} {'Rec':>7} {'AUCPR':>7} "
        f"{'OR_k':>5} {'OR_F1':>7} {'Faith':>7} {'CovPos':>6}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        ps = r["eval"]["pool_stats"]
        lin = r["eval"]["diagnostics"]["Native_Linear"]
        bor = r["eval"]["diagnostics"]["Calibrated_Boolean_OR"]
        cov = r["eval"]["active_covering_SI"]
        kept = (ps["mined_kept_frac"] * 100.0) if ps["mined_kept_frac"] is not None else 0.0
        print(
            f"{r['split']:<13} {r['arm']:<14} {r['seed']:<5} {ps['fwd_rules']:>5} {kept:>5.1f}% "
            f"{lin['f1']*100:>6.2f}% {lin['prec']*100:>6.2f}% {lin['rec']*100:>6.2f}% {lin['auc_pr']*100:>6.2f}% "
            f"{bor['rules_above_beta']:>5} {bor['f1']*100:>6.2f}% {bor['faith']*100:>6.2f}% {cov['covering_pos_pairs']:>6}"
        )


def zip_outputs():
    zip_path = WORK_ROOT / "rnnlogic_outputs.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for folder in [RESULTS_DIR, RULES_DIR]:
            if folder.exists():
                for fp in sorted(folder.rglob("*")):
                    if fp.is_file() and not fp.name.endswith(".tmp"):
                        zf.write(fp, fp.relative_to(WORK_ROOT))
    print(f"[ZIP] Saved portable archive -> {zip_path} ({zip_path.stat().st_size / 1024:.1f} KB)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", nargs="+", default=["WN18RR_v1"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[33, 34, 35])
    parser.add_argument("--arms", nargs="+", default=["pre_em", "repaired_em"])
    parser.add_argument("--fixed-width", type=int, default=None, help="Set 100 for compact-beam parity check")
    parser.add_argument("--push-github", action="store_true", help="Auto-push to GitHub after each split")
    parser.add_argument("--github-user", default="Maedeh-Ghazanfari")
    parser.add_argument("--github-repo", default="kg-rule-faithfulness")
    parser.add_argument("--github-branch", default="kaggle-rnnlogic")
    args = parser.parse_args()

    restore_existing_from_repo()
    manifest = json.loads((WORK_ROOT / "splits_manifest.json").read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    all_results = []
    for split_name in args.splits:
        if split_name not in manifest:
            raise KeyError(f"Split '{split_name}' not found in manifest: {sorted(manifest.keys())}")
        raw_dir = Path(manifest[split_name])
        split_results = []
        for seed in args.seeds:
            for arm in args.arms:
                res = run_single(split_name, raw_dir, seed, arm, args.fixed_width, device)
                split_results.append(res)
                all_results.append(res)

        print_summary_table(split_results)
        with open(WORK_ROOT / ".sync.lock", "w") as lock_f:
            fcntl.flock(lock_f, fcntl.LOCK_EX)
            try:
                zip_outputs()
                if args.push_github:
                    sync_to_github(split_name, args.github_user, args.github_repo, args.github_branch)
            finally:
                fcntl.flock(lock_f, fcntl.LOCK_UN)

    if len(args.splits) > 1:
        print_summary_table(all_results)


if __name__ == "__main__":
    main()
