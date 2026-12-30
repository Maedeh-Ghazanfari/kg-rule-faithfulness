import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict

WORK_ROOT = Path("/kaggle/working")
REPO_DIR = WORK_ROOT / "RNNLogic"
TARGET_COMMIT = "c890b02"
INPUT_ROOT = Path("/kaggle/input")
DATA_WORK_ROOT = WORK_ROOT / "work_data_v2"
MANIFEST_PATH = WORK_ROOT / "splits_manifest.json"
WORKDIR_SENTINEL = ".ready_v2"

ALL_12_SPLITS = [
    "WN18RR_v1", "WN18RR_v2", "WN18RR_v3", "WN18RR_v4",
    "NELL-995_v1", "NELL-995_v2", "NELL-995_v3", "NELL-995_v4",
    "FB15k-237_v1", "FB15k-237_v2", "FB15k-237_v3", "FB15k-237_v4",
]

REQUIRED_SPLIT_FILES = [
    "T.txt",
    "V.txt",
    "S_I.txt",
    "S_M.txt",
    "relations.dict",
    "valid_examples_scores.tsv",
    "test_examples_scores.tsv",
]

SPLIT_RE = re.compile(
    r"(wn18rr|nell[-_]?995|nell|fb15k[-_]?237|fb237)[-_]?(v[1-4])(?![0-9])",
    re.IGNORECASE,
)

TORCH_SCATTER_SHIM = """# Pure-PyTorch torch_scatter shim for PyTorch 2.x.
# SCOPE GUARD:
#   - Guarantees exact numerical parity for DeepGraphLearning/RNNLogic Predictor
#     (entity_feature='none'), which only uses scatter(..., reduce='sum') / scatter_add
#     on int64 tensors with out=None inside torch.no_grad().
#   - NOT verified for PredictorPlus(aggregator='pna') (scatter_min/max return dummy
#     argmax/argmin indices and scatter_mean casts ints to float).
import torch


def _broadcast(src: torch.Tensor, other: torch.Tensor, dim: int) -> torch.Tensor:
    if dim < 0:
        dim = other.dim() + dim
    if src.dim() == 1:
        for _ in range(dim):
            src = src.unsqueeze(0)
    for _ in range(src.dim(), other.dim()):
        src = src.unsqueeze(-1)
    return src.expand_as(other)


def _init_out(src, index, dim, out, dim_size):
    if out is not None:
        return out
    size = list(src.size())
    if dim_size is not None:
        size[dim] = dim_size
    elif index.numel() == 0:
        size[dim] = 0
    else:
        size[dim] = int(index.max().item()) + 1
    return torch.zeros(size, dtype=src.dtype, device=src.device)


def scatter_add(src, index, dim=-1, out=None, dim_size=None):
    dim = dim if dim >= 0 else src.dim() + dim
    idx = _broadcast(index, src, dim)
    out = _init_out(src, index, dim, out, dim_size)
    return out.scatter_add_(dim, idx, src)


def scatter_sum(src, index, dim=-1, out=None, dim_size=None):
    return scatter_add(src, index, dim=dim, out=out, dim_size=dim_size)


def scatter_mean(src, index, dim=-1, out=None, dim_size=None):
    dim = dim if dim >= 0 else src.dim() + dim
    out = scatter_add(src, index, dim=dim, out=out, dim_size=dim_size)
    ones = torch.ones_like(src)
    count = scatter_add(ones, index, dim=dim, dim_size=out.size(dim)).clamp(min=1)
    return out / count


def scatter_min(src, index, dim=-1, out=None, dim_size=None):
    dim = dim if dim >= 0 else src.dim() + dim
    idx = _broadcast(index, src, dim)
    out = _init_out(src, index, dim, out, dim_size)
    out = out.scatter_reduce_(dim, idx, src, reduce="amin", include_self=False)
    return out, torch.zeros_like(out, dtype=torch.long)


def scatter_max(src, index, dim=-1, out=None, dim_size=None):
    dim = dim if dim >= 0 else src.dim() + dim
    idx = _broadcast(index, src, dim)
    out = _init_out(src, index, dim, out, dim_size)
    out = out.scatter_reduce_(dim, idx, src, reduce="amax", include_self=False)
    return out, torch.zeros_like(out, dtype=torch.long)


def scatter(src, index, dim=-1, out=None, dim_size=None, reduce="sum"):
    if reduce in ("sum", "add"):
        return scatter_add(src, index, dim=dim, out=out, dim_size=dim_size)
    if reduce == "mean":
        return scatter_mean(src, index, dim=dim, out=out, dim_size=dim_size)
    if reduce == "min":
        return scatter_min(src, index, dim=dim, out=out, dim_size=dim_size)[0]
    if reduce == "max":
        return scatter_max(src, index, dim=dim, out=out, dim_size=dim_size)[0]
    dim = dim if dim >= 0 else src.dim() + dim
    idx = _broadcast(index, src, dim)
    out = _init_out(src, index, dim, out, dim_size)
    return out.scatter_reduce_(dim, idx, src, reduce=reduce, include_self=False)
"""


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def canonical_split_name(path_str: str):
    matches = SPLIT_RE.findall(path_str)
    if not matches:
        return None
    ds_raw, ver = matches[-1]
    ds = ds_raw.lower()
    if "wn18rr" in ds:
        prefix = "WN18RR"
    elif "nell" in ds:
        prefix = "NELL-995"
    else:
        prefix = "FB15k-237"
    return f"{prefix}_{ver.lower()}"


def ensure_dependencies() -> None:
    _atomic_write_text(WORK_ROOT / "torch_scatter.py", TORCH_SCATTER_SHIM)
    try:
        import easydict  # noqa: F401
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "easydict"])


def ensure_rnnlogic_and_miner() -> None:
    if not REPO_DIR.exists():
        subprocess.check_call(
            ["git", "clone", "https://github.com/DeepGraphLearning/RNNLogic.git", str(REPO_DIR)]
        )
        subprocess.check_call(["git", "checkout", TARGET_COMMIT], cwd=REPO_DIR)

    miner_dir = REPO_DIR / "miner"
    miner_bin = miner_dir / "rnnlogic"
    if not miner_bin.exists():
        print("[SETUP] Compiling C++ miner (-std=c++11 -O3 -pthread)...")
        subprocess.check_call(
            ["g++", "-std=c++11", "-O3", "-pthread", "main.cpp", "rnnlogic.cpp", "-o", "rnnlogic"],
            cwd=miner_dir,
        )
    print(f"[SETUP] C++ miner ready -> {miner_bin}")


def discover_splits() -> Dict[str, str]:
    candidates = {}
    for t_file in sorted(INPUT_ROOT.rglob("T.txt")):
        split_dir = t_file.parent
        if not all((split_dir / f).exists() for f in REQUIRED_SPLIT_FILES):
            continue
        cname = canonical_split_name(str(split_dir))
        if not cname:
            continue
        is_preferred = int(
            any(k in str(split_dir).lower() for k in ("benchmarks-all", "benchmarks_all", "12splits"))
        )
        prev = candidates.get(cname)
        if prev is None or is_preferred > prev[0]:
            candidates[cname] = (is_preferred, str(split_dir))

    manifest = {k: v[1] for k, v in sorted(candidates.items())}
    _atomic_write_text(MANIFEST_PATH, json.dumps(manifest, indent=2))
    print(f"[SETUP] Discovered {len(manifest)}/12 split(s) -> {MANIFEST_PATH}")
    for s in ALL_12_SPLITS:
        if s in manifest:
            print(f"  {s:<13} | Option-A uniform C++ mine + cap | {manifest[s]}")
        else:
            print(f"  {s:<13} | MISSING")
    return manifest


def prepare_rnnlogic_workdir(split_name: str, raw_dir: Path) -> Path:
    """Create leak-free, process-safe RNNLogic workdir using ONLY T.txt and V.txt."""
    from eval_faithfulness import assert_split_disjointness, load_relations_info

    out_dir = DATA_WORK_ROOT / split_name
    lock_path = WORK_ROOT / f".prep_{split_name}.lock"
    expected_files = ("relations.dict", "entities.dict", "train.txt", "valid.txt", "test.txt")

    with open(lock_path, "a", encoding="utf-8") as lock_f:
        fcntl.flock(lock_f, fcntl.LOCK_EX)
        try:
            sentinel = out_dir / WORKDIR_SENTINEL
            if sentinel.exists() and all((out_dir / f).exists() for f in expected_files):
                return out_dir

            assert_split_disjointness(raw_dir)
            out_dir.mkdir(parents=True, exist_ok=True)

            rel2id, id2rel, num_fwd_rel, num_dir_rel = load_relations_info(raw_dir / "relations.dict")
            rel_lines = [f"{rid}\t{id2rel[rid]}" for rid in range(num_dir_rel)]
            _atomic_write_text(out_dir / "relations.dict", "\n".join(rel_lines) + "\n")

            entities = set()

            def _expand_and_write(src_name: str, dst_name: str) -> None:
                seen = set()
                out_lines = []
                for ln in (raw_dir / src_name).read_text(encoding="utf-8").splitlines():
                    ln = ln.strip()
                    if not ln:
                        continue
                    h, r, t = re.split(r"\s+", ln)[:3]
                    if r not in rel2id:
                        raise KeyError(f"Relation '{r}' in {raw_dir / src_name} not found in relations.dict")
                    rid = rel2id[r]
                    entities.add(h)
                    entities.add(t)

                    if (h, r, t) not in seen:
                        seen.add((h, r, t))
                        out_lines.append(f"{h}\t{r}\t{t}")

                    inv_rid = (rid + num_fwd_rel) if rid < num_fwd_rel else (rid - num_fwd_rel)
                    inv_r = id2rel[inv_rid]
                    if (t, inv_r, h) not in seen:
                        seen.add((t, inv_r, h))
                        out_lines.append(f"{t}\t{inv_r}\t{h}")

                _atomic_write_text(out_dir / dst_name, "\n".join(out_lines) + "\n")

            _expand_and_write("T.txt", "train.txt")
            _expand_and_write("V.txt", "valid.txt")
            _atomic_write_text(out_dir / "test.txt", (out_dir / "valid.txt").read_text(encoding="utf-8"))

            ent_lines = [f"{i}\t{e}" for i, e in enumerate(sorted(entities))]
            _atomic_write_text(out_dir / "entities.dict", "\n".join(ent_lines) + "\n")

            _atomic_write_text(sentinel, f"ready:{split_name}\n")
            return out_dir
        finally:
            fcntl.flock(lock_f, fcntl.LOCK_UN)


def main() -> None:
    ensure_dependencies()
    ensure_rnnlogic_and_miner()
    discover_splits()


if __name__ == "__main__":
    main()
