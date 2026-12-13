#!/usr/bin/env python3
"""Freeze GraIL FB15K-237 inductive splits (v1-v4) using the exact v1 protocol."""

import argparse
import hashlib
import json
import sys
import tempfile
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import max_cls as C

GRAIL_BASE = "https://raw.githubusercontent.com/kkteru/grail/master/data"


def sha256_16(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def write_triples_lf(path: Path, triples):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for h, r, t in triples:
            f.write(f"{h}\t{r}\t{t}\n")


def write_cls_tsv(path: Path, positives, negatives):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("head\trelation\ttail\tlabel\n")
        for h, r, t in positives:
            f.write(f"{h}\t{r}\t{t}\t1\n")
        for h, r, t in negatives:
            f.write(f"{h}\t{r}\t{t}\t0\n")


def download_grail_raw(split_name: str, out_dir: Path):
    urls = {
        "T.txt": f"{GRAIL_BASE}/{split_name}/train.txt",
        "V.txt": f"{GRAIL_BASE}/{split_name}/valid.txt",
        "S_I.txt": f"{GRAIL_BASE}/{split_name}_ind/train.txt",
        "S_M.txt": f"{GRAIL_BASE}/{split_name}_ind/test.txt",
    }
    bench = {}
    for fname, url in urls.items():
        dst = out_dir / fname
        if not dst.exists() or dst.stat().st_size == 0:
            print(f"  downloading {url}")
            urllib.request.urlretrieve(url, dst)
        triples = C.read_triples(str(dst))
        write_triples_lf(dst, triples)
        bench[fname.replace(".txt", "")] = triples
    return bench


def freeze_split(split_name: str, out_dir: Path, split_seed: int = 42,
                 train_seed: int = 33, observed_fraction: float = 0.75,
                 neg_distance: int = 3, neg_directed: bool = True):
    out_dir.mkdir(parents=True, exist_ok=True)
    bench = download_grail_raw(split_name, out_dir)
    T, V, S_I, S_M = bench["T"], bench["V"], bench["S_I"], bench["S_M"]

    assert not (set(T) & set(V)), f"{split_name}: T and V overlap"
    assert not (set(S_I) & set(S_M)), f"{split_name}: S_I and S_M overlap"

    rels_T = {r for _, r, _ in T}
    rels_V = {r for _, r, _ in V}
    rels_S = {r for _, r, _ in S_I} | {r for _, r, _ in S_M}
    assert rels_S <= (rels_T | rels_V), f"{split_name}: test has unseen relations"

    T_I, T_M = C.denoising_split(T, observed_fraction=observed_fraction, seed=split_seed)
    write_triples_lf(out_dir / "T_I.txt", T_I)
    write_triples_lf(out_dir / "T_M.txt", T_M)

    bench_rels = sorted(rels_T | rels_V | rels_S)
    rel_index = {r: i for i, r in enumerate(bench_rels)}

    # Train negatives (context=T_I, seed=split_seed+3)
    neg_tr = C.sample_negatives(
        C.Graph(T_I, rel_index), set(T), bench_rels,
        len(T_M), split_seed + 3, neg_distance, neg_directed,
    )
    # Valid negatives (context=T, seed=split_seed+1)
    neg_v = C.sample_negatives(
        C.Graph(T, rel_index), set(V) | set(T), bench_rels,
        len(V), split_seed + 1, neg_distance, neg_directed,
    )
    # Test negatives (context=S_I, seed=split_seed+2)
    neg_t = C.sample_negatives(
        C.Graph(S_I, rel_index), set(S_I) | set(S_M), bench_rels,
        len(S_M), split_seed + 2, neg_distance, neg_directed,
    )

    write_cls_tsv(out_dir / "train_cls.tsv", T_M, neg_tr)
    write_cls_tsv(out_dir / "valid_cls.tsv", V, neg_v)
    write_cls_tsv(out_dir / "test_cls.tsv", S_M, neg_t)

    tracked = [
        "T.txt", "V.txt", "S_I.txt", "S_M.txt", "T_I.txt", "T_M.txt",
        "train_cls.tsv", "valid_cls.tsv", "test_cls.tsv",
    ]
    manifest = {
        "benchmark": f"FB15K-237 {split_name.split('_')[-1]} (GraIL inductive split, Teru et al. 2020)",
        "split_seed": split_seed,
        "train_seed": train_seed,
        "observed_fraction": observed_fraction,
        "train_negative_seed": split_seed + 3,
        "valid_negative_seed": split_seed + 1,
        "test_negative_seed": split_seed + 2,
        "neg_distance": neg_distance,
        "neg_directed": neg_directed,
        "valid_context": "T",
        "counts": {
            "T": len(T), "T_I": len(T_I), "T_M": len(T_M),
            "V": len(V), "S_I": len(S_I), "S_M": len(S_M),
            "train_examples": len(T_M) + len(neg_tr),
            "valid_examples": len(V) + len(neg_v),
            "test_examples": len(S_M) + len(neg_t),
        },
        "example_files": {
            "train": "train_cls.tsv",
            "valid": "valid_cls.tsv",
            "test": "test_cls.tsv",
        },
        "contexts": {
            "train": "T_I (+ T_M entities as constants)",
            "valid": "T (+ V entities)",
            "test": "S_I (+ S_M entities)",
        },
        "files_sha256_16": {fn: sha256_16(out_dir / fn) for fn in tracked},
    }
    with open(out_dir / "manifest.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    return manifest


def verify_v1(reference_manifest: Path):
    ref = json.loads(reference_manifest.read_text(encoding="utf-8"))["files_sha256_16"]
    with tempfile.TemporaryDirectory() as tmp:
        got = freeze_split("fb237_v1", Path(tmp) / "fb237_v1")["files_sha256_16"]
    mismatches = []
    for fn, expected in ref.items():
        actual = got.get(fn)
        ok = "MATCH" if actual == expected else "MISMATCH"
        print(f"  {fn:16s} expected={expected}  actual={actual}  [{ok}]")
        if actual != expected:
            mismatches.append(fn)
    if mismatches:
        raise SystemExit(f"v1 verification FAILED on: {mismatches}")
    print("v1 byte-exact verification PASSED (9/9 files match).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-v1", type=Path, help="Path to Shared_Benchmarks/fb237_v1/manifest.json")
    ap.add_argument("--splits", nargs="+", default=[], help="Splits to freeze, e.g. fb237_v2 fb237_v3 fb237_v4")
    ap.add_argument("--out-root", type=Path, default=Path("Shared_Benchmarks"))
    args = ap.parse_args()

    if args.verify_v1:
        print("=== Verifying byte-exact reproduction of fb237_v1 ===")
        verify_v1(args.verify_v1)

    for split in args.splits:
        dst = args.out_root / split
        if (dst / "manifest.json").exists():
            print(f"[skip] {dst} already frozen.")
            continue
        print(f"=== Freezing {split} -> {dst} ===")
        m = freeze_split(split, dst)
        print("  counts:", m["counts"])


if __name__ == "__main__":
    main()