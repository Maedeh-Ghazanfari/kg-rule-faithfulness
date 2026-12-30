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
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

WORK_ROOT = Path("/kaggle/working")
REPO_DIR = WORK_ROOT / "RNNLogic"
RESULTS_DIR = WORK_ROOT / "results_v2"
RULES_DIR = WORK_ROOT / "rules_v2"
GIT_SYNC_DIR = WORK_ROOT / "_git_sync"

if str(WORK_ROOT) not in sys.path:
    sys.path.insert(0, str(WORK_ROOT))
if str(REPO_DIR / "src") not in sys.path:
    sys.path.insert(0, str(REPO_DIR / "src"))

import data as rl_data
from setup_env import prepare_rnnlogic_workdir
from eval_faithfulness import evaluate_weighted_forward_rules, load_relations_info
from repaired_em import (
    cap_mined_rules_train_only,
    load_base_cfg,
    parse_mined_rules,
    run_repaired_em_arm,
    train_predictor_best_valid,
)


def make_pipeline_version(mine_cap: int, laplace_alpha: float, b_min: int, b_max: int) -> str:
    return f"v2_clean_optA_M{mine_cap}_a{laplace_alpha:g}_b{b_min}_{b_max}"


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def save_weighted_forward_rules(path: Path, fwd_weighted) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sorted_rules = sorted(fwd_weighted, key=lambda x: (x[0], -x[2], len(x[1]), x[1]))
    lines = []
    for h_r, body, w in sorted_rules:
        body_str = "\t".join(str(b) for b in body)
        lines.append(f"{h_r}\t{body_str}\t{w:.10f}")
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def ensure_option_a_mined_rules(
    split_name: str,
    work_dir: Path,
    graph,
    mine_cap: int = 100,
    laplace_alpha: float = 5.0,
) -> Tuple[Path, Dict]:
    """Process-safe Option-A mining: exhaustive C++ closed paths + deterministic train-only top-M cap."""
    capped_path = work_dir / f"mined_rules_optA_M{mine_cap}_a{laplace_alpha:g}.txt"
    meta_path = work_dir / f"mined_rules_optA_M{mine_cap}_a{laplace_alpha:g}.meta.json"
    lock_path = WORK_ROOT / f".prep_{split_name}.lock"

    with open(lock_path, "a", encoding="utf-8") as lock_f:
        fcntl.flock(lock_f, fcntl.LOCK_EX)
        try:
            if capped_path.exists() and capped_path.stat().st_size > 0 and meta_path.exists():
                return capped_path, json.loads(meta_path.read_text(encoding="utf-8"))

            raw_mined_path = work_dir / "mined_rules_raw_exhaust.txt"
            if not (raw_mined_path.exists() and raw_mined_path.stat().st_size > 0):
                miner_bin = REPO_DIR / "miner" / "rnnlogic"
                threads = max(1, os.cpu_count() or 4)
                raw_tmp = work_dir / f"mined_rules_raw.{os.getpid()}.tmp"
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
                    "-output-file", str(raw_tmp),
                ]
                print(f"[MINER] Exhaustive length-3 mining for {split_name} ({threads} threads)...", flush=True)
                t0 = time.time()
                res = subprocess.run(cmd, capture_output=True, text=True)
                if res.returncode != 0 or not raw_tmp.exists() or raw_tmp.stat().st_size == 0:
                    print(res.stdout)
                    print(res.stderr)
                    raise RuntimeError(f"C++ miner failed for {split_name}")
                os.replace(raw_tmp, raw_mined_path)
                print(f"[MINER] Raw mining finished in {time.time() - t0:.2f}s -> {raw_mined_path}", flush=True)

            raw_rules = parse_mined_rules(raw_mined_path, graph.relation_size)
            capped_rules, cap_stats = cap_mined_rules_train_only(
                graph, raw_rules, max_rules_per_rel=mine_cap, laplace_alpha=laplace_alpha
            )

            lines = [
                f"{h_r}\t" + "\t".join(str(b) for b in body) + f"\t{sc:.10f}"
                for h_r, body, sc in capped_rules
            ]
            cap_tmp = capped_path.with_name(f"{capped_path.name}.{os.getpid()}.tmp")
            cap_tmp.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            os.replace(cap_tmp, capped_path)
            atomic_write_json(meta_path, cap_stats)

            print(
                f"[CAP] {split_name} | raw={cap_stats['raw_total_rules']} (max/rel={cap_stats['raw_per_rel_max']}) -> "
                f"capped={cap_stats['capped_total_rules']} (fwd={cap_stats['capped_fwd_rules']}, "
                f"max/rel={cap_stats['kept_per_rel_max']}) in {cap_stats['elapsed_sec']}s",
                flush=True,
            )
            return capped_path, cap_stats
        finally:
            fcntl.flock(lock_f, fcntl.LOCK_UN)


def _git(cmd, cwd, token):
    res = subprocess.run(["git"] + list(cmd), cwd=cwd, capture_output=True, text=True)
    if res.returncode != 0:
        err = res.stderr.replace(token, "***") if token else res.stderr
        raise RuntimeError(f"git {' '.join(cmd)} failed:\n{err}")
    return res.stdout.strip()


def _atomic_copy2(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.{os.getpid()}.tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def restore_existing_from_repo(pipeline_version: str) -> None:
    """Process-safe restore of ONLY version-matched v2 outputs from /kaggle/working/repo (M3 fix)."""
    repo_src = WORK_ROOT / "repo" / "rnnlogic_main"
    if not repo_src.exists():
        return
    res_root = repo_src / "results_v2"
    rul_root = repo_src / "rules_v2"
    if not res_root.exists():
        return

    with open(WORK_ROOT / ".sync.lock", "a", encoding="utf-8") as lock_f:
        fcntl.flock(lock_f, fcntl.LOCK_EX)
        try:
            restored = 0
            for jfp in res_root.rglob("*.json"):
                try:
                    payload = json.loads(jfp.read_text(encoding="utf-8"))
                except Exception:
                    continue
                if payload.get("pipeline_version") != pipeline_version:
                    continue
                rel = jfp.relative_to(res_root)
                rfp = rul_root / rel.with_suffix(".txt")
                if not rfp.exists():
                    continue
                dst_j = RESULTS_DIR / rel
                dst_r = RULES_DIR / rel.with_suffix(".txt")
                if not dst_r.exists():
                    _atomic_copy2(rfp, dst_r)
                    restored += 1
                if not dst_j.exists():
                    _atomic_copy2(jfp, dst_j)
                    restored += 1
            if restored:
                print(f"[RESTORE] Restored {restored} version-matched ({pipeline_version}) file(s) from repo.")
        finally:
            fcntl.flock(lock_f, fcntl.LOCK_UN)


def sync_to_github(
    split_label: str,
    user: str,
    repo: str,
    branch: str,
    sync_scripts: bool = False,
) -> None:
    """Process-safe GitHub sync with rebase retry loop and opt-in script syncing (M3 fix)."""
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if not token:
        print("[SYNC] GITHUB_TOKEN not set; skipping auto-push.")
        return

    url = f"https://{user}:{token}@github.com/{user}/{repo}.git"
    if GIT_SYNC_DIR.exists():
        shutil.rmtree(GIT_SYNC_DIR, ignore_errors=True)

    try:
        _git(["clone", url, str(GIT_SYNC_DIR)], cwd=WORK_ROOT, token=token)
        _git(["config", "user.name", user], cwd=GIT_SYNC_DIR, token=token)
        _git(["config", "user.email", f"{user}@users.noreply.github.com"], cwd=GIT_SYNC_DIR, token=token)

        branches = _git(["branch", "-r"], cwd=GIT_SYNC_DIR, token=token)
        remote_refs = {ln.strip().split()[0] for ln in branches.splitlines() if ln.strip()}
        branch_exists = f"origin/{branch}" in remote_refs
        if branch_exists:
            _git(["checkout", "-B", branch, f"origin/{branch}"], cwd=GIT_SYNC_DIR, token=token)
        else:
            _git(["checkout", "-b", branch], cwd=GIT_SYNC_DIR, token=token)

        dst_root = GIT_SYNC_DIR / "rnnlogic_main"
        dst_root.mkdir(parents=True, exist_ok=True)

        if sync_scripts:
            for fn in ["setup_env.py", "eval_faithfulness.py", "repaired_em.py", "run_sweep.py"]:
                src = WORK_ROOT / fn
                if src.exists():
                    shutil.copy2(src, dst_root / fn)

        # Only copy complete (json + txt) pairs so no orphan rules file is ever committed
        if RESULTS_DIR.exists():
            for jfp in RESULTS_DIR.rglob("*.json"):
                if jfp.name.endswith(".tmp"):
                    continue
                rel = jfp.relative_to(RESULTS_DIR)
                rfp = RULES_DIR / rel.with_suffix(".txt")
                if not rfp.exists():
                    continue
                dst_j = dst_root / "results_v2" / rel
                dst_r = dst_root / "rules_v2" / rel.with_suffix(".txt")
                dst_j.parent.mkdir(parents=True, exist_ok=True)
                dst_r.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(jfp, dst_j)
                shutil.copy2(rfp, dst_r)

        _git(["add", "rnnlogic_main"], cwd=GIT_SYNC_DIR, token=token)
        status = _git(["status", "--porcelain"], cwd=GIT_SYNC_DIR, token=token)
        if not status:
            print(f"[SYNC] No new changes to push after {split_label}.")
            return

        _git(["commit", "-m", f"Add RNNLogic v2_clean outputs ({split_label})"], cwd=GIT_SYNC_DIR, token=token)

        for attempt in range(1, 4):
            try:
                _git(["push", "-u", "origin", branch], cwd=GIT_SYNC_DIR, token=token)
                print(f"[SYNC] Auto-pushed {split_label} cleanly to origin/{branch}!")
                break
            except RuntimeError:
                if attempt == 3:
                    raise
                print(f"[SYNC] Push contention (attempt {attempt}/3), rebasing on origin/{branch}...")
                _git(["fetch", "origin", branch], cwd=GIT_SYNC_DIR, token=token)
                _git(["rebase", f"origin/{branch}"], cwd=GIT_SYNC_DIR, token=token)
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
    mine_cap: int,
    laplace_alpha: float,
    b_min: int,
    b_max: int,
    fixed_width: Optional[int],
    pipeline_version: str,
    force: bool,
    device: torch.device,
) -> dict:
    tag = arm if fixed_width is None else f"{arm}_fw{fixed_width}"
    json_path = RESULTS_DIR / split_name / f"{tag}_s{seed}.json"
    rules_path = RULES_DIR / split_name / f"{tag}_s{seed}.txt"

    if not force and json_path.exists() and rules_path.exists():
        try:
            existing = json.loads(json_path.read_text(encoding="utf-8"))
            if existing.get("pipeline_version") == pipeline_version:
                print(f"[SKIP] Version-matched ({pipeline_version}): {split_name} | {tag} | seed={seed}")
                return existing
            print(f"[RERUN] Stale version ({existing.get('pipeline_version')} != {pipeline_version}): {split_name} | {tag} | s{seed}")
        except Exception:
            print(f"[RERUN] Corrupted JSON, regenerating: {json_path}")

    t0 = time.time()
    set_all_seeds(seed)

    work_dir = prepare_rnnlogic_workdir(split_name, raw_dir)
    graph = rl_data.KnowledgeGraph(str(work_dir))
    mined_path, mining_meta = ensure_option_a_mined_rules(
        split_name, work_dir, graph, mine_cap=mine_cap, laplace_alpha=laplace_alpha
    )
    base_cfg = load_base_cfg()

    _, _, num_fwd_rel, num_dir_rel = load_relations_info(raw_dir / "relations.dict")
    assert graph.relation_size == num_dir_rel == 2 * num_fwd_rel, (
        f"Relation count mismatch: graph={graph.relation_size}, dir={num_dir_rel}, fwd={num_fwd_rel}"
    )

    mined_rules = parse_mined_rules(mined_path, num_dir_rel)
    mined_fwd_set = {(h_r, body) for h_r, body in mined_rules if h_r < num_fwd_rel}

    print(
        f"\n[RUN] {split_name} | arm={tag} | seed={seed} | ver={pipeline_version} | "
        f"|E_TV|={graph.entity_size} | |R_fwd|={num_fwd_rel} (dir={num_dir_rel}) | "
        f"train_facts={len(graph.train_facts)} | mined_fwd={len(mined_fwd_set)} (total={len(mined_rules)})",
        flush=True,
    )

    if arm == "pre_em":
        pred_model, fwd_weighted, arm_meta = train_predictor_best_valid(
            graph, mined_rules, base_cfg, device, epochs=5, log_prefix="PreEM-Pred",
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
            b_min=b_min,
            b_max=b_max,
            fixed_width=fixed_width,
        )
    else:
        raise ValueError(f"Unknown arm: {arm}")

    # Evaluate first, then atomically persist rules + JSON together (M3 fix)
    eval_res = evaluate_weighted_forward_rules(raw_dir, fwd_weighted, mined_fwd_set=mined_fwd_set)

    elapsed_sec = round(time.time() - t0, 2)
    payload = {
        "pipeline_version": pipeline_version,
        "split": split_name,
        "arm": tag,
        "seed": seed,
        "elapsed_sec": elapsed_sec,
        "rules_file": str(rules_path.relative_to(WORK_ROOT)),
        "mining_meta": mining_meta,
        "arm_meta": arm_meta,
        "eval": eval_res,
    }
    save_weighted_forward_rules(rules_path, fwd_weighted)
    atomic_write_json(json_path, payload)

    lin = eval_res["diagnostics"]["Native_Linear"]
    bor = eval_res["diagnostics"]["Calibrated_Boolean_OR"]
    cov = eval_res["active_covering_test_examples"]
    compact_stdout = {
        "pipeline_version": pipeline_version,
        "split": split_name,
        "arm": tag,
        "seed": seed,
        "elapsed_sec": elapsed_sec,
        "pool_stats": eval_res["pool_stats"],
        "Native_Linear": lin,
        "Calibrated_Boolean_OR": bor,
        "active_covering_test_examples": cov,
        "sweep_linear_abs_f1": {k: v["f1"] for k, v in eval_res["sweep_linear_abs"].items()},
        "sweep_linear_abs_faith": {k: v["faith"] for k, v in eval_res["sweep_linear_abs"].items()},
        "sweep_linear_pos_f1": {k: v["f1"] for k, v in eval_res["sweep_linear_pos"].items()},
        "sweep_bool_or_f1": {k: v["f1"] for k, v in eval_res["sweep_boolean_or"].items()},
    }
    print("=== RESULT_JSON_START ===")
    print(json.dumps(compact_stdout))
    print("=== RESULT_JSON_END ===", flush=True)

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return payload


def print_summary_table(results: List[dict]) -> None:
    print("\n================ SWEEP SUMMARY (v2_clean) ================")
    header = (
        f"{'Split':<13} {'Arm':<14} {'Seed':<5} {'Fwd':>5} {'PosW':>5} {'Kept%':>6} "
        f"{'LinF1':>7} {'AUCPR':>7} {'OR_k':>5} {'OR_F1':>7} {'Faith':>7} {'CovPos':>6} {'CovB':>5}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        ps = r["eval"]["pool_stats"]
        lin = r["eval"]["diagnostics"]["Native_Linear"]
        bor = r["eval"]["diagnostics"]["Calibrated_Boolean_OR"]
        cov = r["eval"]["active_covering_test_examples"]
        kept = (ps["mined_kept_frac"] * 100.0) if ps["mined_kept_frac"] is not None else 0.0
        print(
            f"{r['split']:<13} {r['arm']:<14} {r['seed']:<5} {ps['fwd_rules']:>5} {ps['pos_weight_rules']:>5} {kept:>5.1f}% "
            f"{lin['f1']*100:>6.2f}% {lin['auc_pr']*100:>6.2f}% {bor['rules_above_beta']:>5} "
            f"{bor['f1']*100:>6.2f}% {bor['faith']*100:>6.2f}% "
            f"{cov['covering_pos_rules_pos_pairs']:>6} {cov['covering_above_beta_or_pos_pairs']:>5}"
        )


def zip_outputs() -> None:
    zip_path = WORK_ROOT / "rnnlogic_outputs_v2.zip"
    tmp_zip = zip_path.with_name(f"{zip_path.name}.{os.getpid()}.tmp")
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        if RESULTS_DIR.exists():
            for jfp in sorted(RESULTS_DIR.rglob("*.json")):
                if not jfp.is_file() or jfp.name.endswith(".tmp"):
                    continue
                rel = jfp.relative_to(RESULTS_DIR)
                rfp = RULES_DIR / rel.with_suffix(".txt")
                if not rfp.is_file():
                    continue
                zf.write(jfp, jfp.relative_to(WORK_ROOT))
                zf.write(rfp, rfp.relative_to(WORK_ROOT))
    os.replace(tmp_zip, zip_path)
    print(f"[ZIP] Saved portable archive -> {zip_path} ({zip_path.stat().st_size / 1024:.1f} KB)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", nargs="+", default=["WN18RR_v1"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[33, 34, 35])
    parser.add_argument("--arms", nargs="+", default=["pre_em", "repaired_em"])
    parser.add_argument("--mine-cap", type=int, default=100)
    parser.add_argument("--laplace-alpha", type=float, default=5.0)
    parser.add_argument("--b-min", type=int, default=20)
    parser.add_argument("--b-max", type=int, default=150)
    parser.add_argument("--fixed-width", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--push-github", action="store_true")
    parser.add_argument("--sync-scripts", action="store_true")
    parser.add_argument("--github-user", default="Maedeh-Ghazanfari")
    parser.add_argument("--github-repo", default="kg-rule-faithfulness")
    parser.add_argument("--github-branch", default="kaggle-rnnlogic-v2")
    args = parser.parse_args()
    if args.fixed_width is None and (args.b_min < 0 or args.b_max < args.b_min):
        raise ValueError(f"Invalid adaptive beam bounds: b_min={args.b_min}, b_max={args.b_max}")

    pipeline_version = make_pipeline_version(args.mine_cap, args.laplace_alpha, args.b_min, args.b_max)
    restore_existing_from_repo(pipeline_version)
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
                res = run_single(
                    split_name=split_name,
                    raw_dir=raw_dir,
                    seed=seed,
                    arm=arm,
                    mine_cap=args.mine_cap,
                    laplace_alpha=args.laplace_alpha,
                    b_min=args.b_min,
                    b_max=args.b_max,
                    fixed_width=args.fixed_width,
                    pipeline_version=pipeline_version,
                    force=args.force,
                    device=device,
                )
                split_results.append(res)
                all_results.append(res)

        print_summary_table(split_results)
        with open(WORK_ROOT / ".sync.lock", "a", encoding="utf-8") as lock_f:
            fcntl.flock(lock_f, fcntl.LOCK_EX)
            try:
                zip_outputs()
                if args.push_github:
                    sync_to_github(
                        split_name,
                        args.github_user,
                        args.github_repo,
                        args.github_branch,
                        sync_scripts=args.sync_scripts,
                    )
            finally:
                fcntl.flock(lock_f, fcntl.LOCK_UN)

    if len(args.splits) > 1:
        print_summary_table(all_results)


if __name__ == "__main__":
    main()
