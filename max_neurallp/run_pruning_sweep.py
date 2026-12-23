#!/usr/bin/env python3
"""
Exact active-rule audit and Top-K weight pruning sweep for Max-NeuralLP.

Verifies 0 faithfulness disagreements against `max_cls.py` predictions on every
split/seed before computing minimum covering rule counts and pruning trade-offs
(Model Faithfulness, Ground-Truth F1, Harmful vs. Beneficial disagreements).
"""

import argparse
import json
import os
import pickle
import time
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


DEFAULT_SPLITS = [
    "WN18RR_v1", "WN18RR_v2", "WN18RR_v3", "WN18RR_v4",
    "nell_v1",   "nell_v2",   "nell_v3",   "nell_v4",
    "fb237_v1",  "fb237_v2",  "fb237_v3",  "fb237_v4",
]
DEFAULT_SEEDS = [33, 34, 35]
DEFAULT_K_GRID: List[Optional[int]] = [1, 2, 5, 10, 25, 50, 100, 500, 1000, None]


def build_adj(s_i_path: str, rel2id: Dict[str, int], num_rel: int) -> Dict[int, Dict[str, set]]:
    """Build adjacency matching `max_cls.Graph.apply_op`.

    For each fact (h, r, t) in S_I:
      - Forward op `rid` maps tail -> head (t -> h)
      - Inverse op `rid + num_rel` maps head -> tail (h -> t)
    """
    adj: Dict[int, Dict[str, set]] = defaultdict(lambda: defaultdict(set))
    with open(s_i_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            h, r, t = line.split("\t")
            if r in rel2id:
                rid = rel2id[r]
                adj[rid][t].add(h)
                adj[rid + num_rel][h].add(t)
    return adj


def inv_op(op: int, num_rel: int) -> int:
    return op + num_rel if op < num_rel else op - num_rel


def rule_fires_mitm(
    body: Sequence[int],
    start_tail: str,
    target_head: str,
    adj: Dict[int, Dict[str, set]],
    num_rel: int,
) -> bool:
    """Exact meet-in-the-middle path check matching `max_cls.derive_with_rules`."""
    length = len(body)
    if length == 0:
        return start_tail == target_head
    if length == 1:
        a0 = adj.get(body[0])
        return bool(a0 and target_head in a0.get(start_tail, ()))
    if length == 2:
        a0 = adj.get(body[0])
        a1 = adj.get(inv_op(body[1], num_rel))
        if not a0 or not a1:
            return False
        s1, t1 = a0.get(start_tail), a1.get(target_head)
        return bool(s1 and t1 and not s1.isdisjoint(t1))
    if length == 3:
        a0 = adj.get(body[0])
        a2 = adj.get(inv_op(body[2], num_rel))
        if not a0 or not a2:
            return False
        s1, t1 = a0.get(start_tail), a2.get(target_head)
        if not s1 or not t1:
            return False
        if len(s1) <= len(t1):
            a1 = adj.get(body[1])
            if not a1:
                return False
            for u in s1:
                nxt = a1.get(u)
                if nxt and not nxt.isdisjoint(t1):
                    return True
            return False
        a1_inv = adj.get(inv_op(body[1], num_rel))
        if not a1_inv:
            return False
        for v in t1:
            prv = a1_inv.get(v)
            if prv and not prv.isdisjoint(s1):
                return True
        return False

    # General meet-in-the-middle fallback for body length >= 4
    mid = length // 2
    cur = {start_tail}
    for op in body[:mid]:
        a = adj.get(op)
        if not a:
            return False
        nxt = set()
        for u in cur:
            if u in a:
                nxt.update(a[u])
        if not nxt:
            return False
        cur = nxt

    bwd = {target_head}
    for op in reversed(body[mid:]):
        a = adj.get(inv_op(op, num_rel))
        if not a:
            return False
        prv = set()
        for v in bwd:
            if v in a:
                prv.update(a[v])
        if not prv:
            return False
        bwd = prv

    return not cur.isdisjoint(bwd)


def evaluate_run(
    split: str,
    seed: int,
    res_root: str,
    bench_root: str,
    ckpt_root: str,
    k_grid: Sequence[Optional[int]],
) -> Tuple[dict, List[dict]]:
    """Run active-rule audit and Top-K pruning for one (split, seed)."""
    res_dir = os.path.join(res_root, f"{split}_pt_s{seed}")
    ckpt_dir = os.path.join(ckpt_root, f"{split}_max_pt_s{seed}")
    bench_dir = os.path.join(bench_root, split)

    with open(os.path.join(ckpt_dir, "model_AB.json"), "r", encoding="utf-8") as f:
        model_ab = json.load(f)
    num_rel = model_ab["num_relation"]
    rel2id = {name: int(k) for k, name in model_ab["query_names"].items() if int(k) < num_rel}

    with open(os.path.join(res_dir, "classification_metrics.json"), "r", encoding="utf-8") as f:
        beta = json.load(f)["details"]["beta"]

    with open(os.path.join(res_dir, "rules_beta.pckl"), "rb") as f:
        rules_by_q = pickle.load(f)

    # Preserve zero-padded numeric entity IDs (e.g. WN18RR synsets) as strings
    df_test = pd.read_csv(
        os.path.join(res_dir, "test_examples_scores.tsv"),
        sep="\t",
        dtype={"head": str, "relation": str, "tail": str},
    )
    adj = build_adj(os.path.join(bench_dir, "S_I.txt"), rel2id, num_rel)

    y_true = df_test["label"].astype(int).values
    y_model = (df_test["score"].values > beta).astype(int)  # Strict > matching max_cls.py
    first_fire_rank = np.full(len(df_test), np.inf)
    active_rule_keys = set()

    by_q: Dict[int, List[Tuple[int, str, str]]] = defaultdict(list)
    for idx, row in enumerate(df_test.itertuples(index=False)):
        rid = rel2id.get(row.relation)
        if rid is not None:
            by_q[rid].append((idx, row.tail, row.head))

    for q, triples in by_q.items():
        q_rules = sorted(rules_by_q.get(q, []), key=lambda x: x[1], reverse=True)
        pending = list(triples) if len(q_rules) <= 2000 else [t for t in triples if y_model[t[0]] == 1]

        for rank_idx, (body, _w) in enumerate(q_rules, start=1):
            if not pending:
                break
            b = [op for op in body if op != 2 * num_rel]
            still_pending = []
            fired_any = False
            for idx, tail_e, head_e in pending:
                if rule_fires_mitm(b, tail_e, head_e, adj, num_rel):
                    first_fire_rank[idx] = rank_idx
                    fired_any = True
                else:
                    still_pending.append((idx, tail_e, head_e))
            if fired_any:
                active_rule_keys.add((q, tuple(body)))
            pending = still_pending

    y_full = np.isfinite(first_fire_rank).astype(int)
    full_disagree = int((y_full != y_model).sum())
    if full_disagree != 0:
        raise AssertionError(f"{split} seed={seed}: expected 0 disagreements, got {full_disagree}")

    total_unique_rules = sum(len(v) for v in rules_by_q.values())
    active_record = {
        "split": split,
        "seed": seed,
        "total_rules": total_unique_rules,
        "min_covering_rules": len(active_rule_keys),
        "pct_covering": 100.0 * len(active_rule_keys) / max(1, total_unique_rules),
        "full_disagree_check": full_disagree,
    }

    sweep_records = []
    for k in k_grid:
        if k is None:
            y_pruned = y_full
            k_label = "All"
            kept_rules = total_unique_rules
        else:
            y_pruned = (first_fire_rank <= k).astype(int)
            k_label = str(k)
            kept_rules = sum(min(len(v), k) for v in rules_by_q.values())

        agree_m = 100.0 * (y_pruned == y_model).mean()
        harmful = int(((y_model == 1) & (y_pruned == 0) & (y_true == 1)).sum())
        beneficial = int(((y_model == 1) & (y_pruned == 0) & (y_true == 0)).sum())
        tot_dis = harmful + beneficial
        pct_beneficial = 100.0 * beneficial / tot_dis if tot_dis > 0 else np.nan

        tp = int(((y_pruned == 1) & (y_true == 1)).sum())
        fp = int(((y_pruned == 1) & (y_true == 0)).sum())
        fn = int(((y_pruned == 0) & (y_true == 1)).sum())
        prec = 100.0 * tp / max(1, tp + fp)
        rec = 100.0 * tp / max(1, tp + fn)
        f1 = 2.0 * prec * rec / max(1e-9, prec + rec)

        sweep_records.append({
            "split": split,
            "seed": seed,
            "K": k_label,
            "kept_rules": kept_rules,
            "faith_pct": agree_m,
            "f1_pct": f1,
            "prec_pct": prec,
            "rec_pct": rec,
            "harmful_disagree": harmful,
            "beneficial_disagree": beneficial,
            "pct_beneficial": pct_beneficial,
        })

    return active_record, sweep_records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Multi-seed Max-NeuralLP active-rule & pruning sweep.")
    parser.add_argument("--res_root", default="/content/drive/MyDrive/MaxNeuralLP_repro/results")
    parser.add_argument("--bench_root", default="/content/drive/MyDrive/Shared_Benchmarks")
    parser.add_argument("--ckpt_root", default="/content/drive/MyDrive/MaxNeuralLP_repro/checkpoints")
    parser.add_argument("--out_dir", default=None, help="Output directory (defaults to --res_root)")
    parser.add_argument("--splits", nargs="+", default=DEFAULT_SPLITS)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = args.out_dir or args.res_root
    os.makedirs(out_dir, exist_ok=True)

    t0 = time.time()
    active_rows: List[dict] = []
    sweep_rows: List[dict] = []

    for split in args.splits:
        for seed in args.seeds:
            act_rec, swp_recs = evaluate_run(
                split=split,
                seed=seed,
                res_root=args.res_root,
                bench_root=args.bench_root,
                ckpt_root=args.ckpt_root,
                k_grid=DEFAULT_K_GRID,
            )
            active_rows.append(act_rec)
            sweep_rows.extend(swp_recs)

    df_act = pd.DataFrame(active_rows)
    df_swp = pd.DataFrame(sweep_rows)
    df_act.to_csv(os.path.join(out_dir, "pruning_active_multiseed_runs.csv"), index=False)
    df_swp.to_csv(os.path.join(out_dir, "pruning_sweep_multiseed_runs.csv"), index=False)

    act_sum = df_act.groupby("split", sort=False).agg(
        total_mean=("total_rules", "mean"),
        total_std=("total_rules", "std"),
        cov_mean=("min_covering_rules", "mean"),
        cov_std=("min_covering_rules", "std"),
        pct_mean=("pct_covering", "mean"),
        pct_std=("pct_covering", "std"),
        disagree_sum=("full_disagree_check", "sum"),
    ).reset_index()
    act_sum.to_csv(os.path.join(out_dir, "pruning_active_multiseed_summary.csv"), index=False)

    swp_sum = df_swp.groupby(["split", "K"], sort=False).agg(
        kept_mean=("kept_rules", "mean"),
        faith_mean=("faith_pct", "mean"),
        faith_std=("faith_pct", "std"),
        f1_mean=("f1_pct", "mean"),
        f1_std=("f1_pct", "std"),
        harm_mean=("harmful_disagree", "mean"),
        harm_std=("harmful_disagree", "std"),
        ben_mean=("beneficial_disagree", "mean"),
        ben_std=("beneficial_disagree", "std"),
        pct_ben_mean=("pct_beneficial", "mean"),
    ).reset_index()
    swp_sum.to_csv(os.path.join(out_dir, "pruning_sweep_multiseed_summary.csv"), index=False)

    print(f"[DONE] {len(active_rows)} runs verified with 0 disagreements in {time.time() - t0:.1f}s")
    print(f"Saved summaries to: {out_dir}")


if __name__ == "__main__":
    main()