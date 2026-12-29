import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import sparse
from sklearn.metrics import average_precision_score

K_LADDER = [1, 2, 5, 10, 25, 50, 100, 500, 1000, "All"]


def load_relations_info(path: Path) -> Tuple[Dict[str, int], Dict[int, str], int, int]:
    raw_id2rel: Dict[int, str] = {}
    for ln in path.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        a, b = re.split(r"\s+", ln)[:2]
        if a.isdigit() and not b.isdigit():
            rid, rname = int(a), b
        elif b.isdigit() and not a.isdigit():
            rname, rid = a, int(b)
        else:
            rid, rname = int(a), b
        raw_id2rel[rid] = rname

    n = len(raw_id2rel)
    has_inv_half = (
        n % 2 == 0
        and n > 0
        and all((i in raw_id2rel and (i + n // 2) in raw_id2rel) for i in range(n // 2))
        and all(raw_id2rel[i + n // 2].startswith("!") for i in range(n // 2))
    )
    if has_inv_half:
        num_fwd_rel, num_dir_rel = n // 2, n
        id2rel = dict(raw_id2rel)
    else:
        num_fwd_rel, num_dir_rel = n, 2 * n
        id2rel = dict(raw_id2rel)
        for i in range(num_fwd_rel):
            id2rel[i + num_fwd_rel] = "!" + id2rel[i]

    rel2id = {name: rid for rid, name in id2rel.items()}
    return rel2id, id2rel, num_fwd_rel, num_dir_rel


def load_triples_str(path: Path) -> List[Tuple[str, str, str]]:
    triples = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        parts = re.split(r"\s+", ln)
        if len(parts) >= 3:
            triples.append((parts[0], parts[1], parts[2]))
    return triples


def load_examples_tsv(path: Path, rel2id: Dict[str, int]) -> List[Tuple[str, int, str, int]]:
    rows: List[Tuple[str, int, str, int]] = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        parts = re.split(r"\t+", ln)
        if len(parts) < 4:
            parts = re.split(r"\s+", ln)
        if len(parts) < 4:
            continue
        h, r_str, t, y_str = parts[0], parts[1], parts[2], parts[3]
        try:
            y_val = int(round(float(y_str)))
            if y_val not in (0, 1):
                continue
        except ValueError:
            continue
        if r_str in rel2id:
            r_id = rel2id[r_str]
        elif r_str.isdigit():
            r_id = int(r_str)
        else:
            raise KeyError(f"Unknown relation '{r_str}' in {path}")
        rows.append((h, r_id, t, y_val))
    return rows


class DirectedSparseGraph:
    def __init__(self, triples: List[Tuple[str, str, str]], rel2id: Dict[str, int], num_fwd_rel: int):
        self.num_fwd_rel = int(num_fwd_rel)
        self.num_dir_rel = 2 * self.num_fwd_rel
        ent_set = set()
        for h, _, t in triples:
            ent_set.add(h)
            ent_set.add(t)
        self.ent2id = {e: i for i, e in enumerate(sorted(ent_set))}
        self.num_ent = len(self.ent2id)

        rows_by_rel = [[] for _ in range(self.num_dir_rel)]
        cols_by_rel = [[] for _ in range(self.num_dir_rel)]
        for h, r_str, t in triples:
            if r_str not in rel2id:
                continue
            hi, ti, ri = self.ent2id[h], self.ent2id[t], rel2id[r_str]
            inv_ri = (ri + self.num_fwd_rel) if ri < self.num_fwd_rel else (ri - self.num_fwd_rel)
            rows_by_rel[ri].append(hi)
            cols_by_rel[ri].append(ti)
            rows_by_rel[inv_ri].append(ti)
            cols_by_rel[inv_ri].append(hi)

        self.adj: List[sparse.csr_matrix] = []
        for r in range(self.num_dir_rel):
            if rows_by_rel[r]:
                data = np.ones(len(rows_by_rel[r]), dtype=np.float32)
                mat = sparse.csr_matrix(
                    (data, (rows_by_rel[r], cols_by_rel[r])),
                    shape=(self.num_ent, self.num_ent),
                    dtype=np.float32,
                )
                mat.sum_duplicates()
                mat.data[:] = 1.0
            else:
                mat = sparse.csr_matrix((self.num_ent, self.num_ent), dtype=np.float32)
            self.adj.append(mat)


def ground_examples_row_sliced(
    graph: DirectedSparseGraph,
    examples: List[Tuple[str, int, str, int]],
    rules_by_rel: Dict[int, List[Tuple[Tuple[int, ...], float]]],
) -> Dict[int, Tuple[np.ndarray, sparse.csr_matrix]]:
    ex_by_rel: Dict[int, List[int]] = defaultdict(list)
    for idx, (_, r_id, _, _) in enumerate(examples):
        ex_by_rel[r_id].append(idx)

    grounded: Dict[int, Tuple[np.ndarray, sparse.csr_matrix]] = {}
    ent2id, adj = graph.ent2id, graph.adj

    for r_id, ex_indices in ex_by_rel.items():
        ex_idx_arr = np.asarray(ex_indices, dtype=np.int64)
        rel_rules = rules_by_rel.get(r_id, [])
        n_q, n_rules = len(ex_indices), len(rel_rules)
        if n_rules == 0:
            grounded[r_id] = (ex_idx_arr, sparse.csr_matrix((n_q, 0), dtype=np.float32))
            continue

        valid_q_positions, valid_h_ids, valid_t_ids = [], [], []
        for local_i, ex_i in enumerate(ex_indices):
            h_str, _, t_str, _ = examples[ex_i]
            hi, ti = ent2id.get(h_str), ent2id.get(t_str)
            if hi is not None and ti is not None:
                valid_q_positions.append(local_i)
                valid_h_ids.append(hi)
                valid_t_ids.append(ti)

        if not valid_q_positions:
            grounded[r_id] = (ex_idx_arr, sparse.csr_matrix((n_q, n_rules), dtype=np.float32))
            continue

        uniq_h = sorted(set(valid_h_ids))
        h_to_row = {h: i for i, h in enumerate(uniq_h)}
        q_row_idx = np.asarray([h_to_row[h] for h in valid_h_ids], dtype=np.int64)
        q_col_idx = np.asarray(valid_t_ids, dtype=np.int64)
        q_pos_arr = np.asarray(valid_q_positions, dtype=np.int64)
        uniq_h_arr = np.asarray(uniq_h, dtype=np.int64)

        hop1_cache: Dict[int, sparse.csr_matrix] = {}
        hop2_cache: Dict[Tuple[int, int], sparse.csr_matrix] = {}
        coo_rows, coo_cols, coo_vals = [], [], []

        for rule_j, (body, _) in enumerate(rel_rules):
            L = len(body)
            if L == 0:
                continue
            b0 = body[0]
            if b0 not in hop1_cache:
                hop1_cache[b0] = adj[b0][uniq_h_arr, :]
            M = hop1_cache[b0]

            if L == 2:
                k2 = (b0, body[1])
                if k2 not in hop2_cache:
                    hop2_cache[k2] = M @ adj[body[1]]
                M = hop2_cache[k2]
            elif L == 3:
                k2 = (b0, body[1])
                if k2 not in hop2_cache:
                    hop2_cache[k2] = M @ adj[body[1]]
                M = hop2_cache[k2] @ adj[body[2]]
            elif L > 3:
                for bn in body[1:]:
                    M = M @ adj[bn]

            if M.nnz == 0:
                continue
            vals = np.asarray(M[q_row_idx, q_col_idx]).ravel()
            nz = np.flatnonzero(vals > 0)
            if nz.size > 0:
                coo_rows.append(q_pos_arr[nz])
                coo_cols.append(np.full(nz.size, rule_j, dtype=np.int64))
                coo_vals.append(vals[nz].astype(np.float32))

        if coo_rows:
            C = sparse.csr_matrix(
                (np.concatenate(coo_vals), (np.concatenate(coo_rows), np.concatenate(coo_cols))),
                shape=(n_q, n_rules),
                dtype=np.float32,
            )
        else:
            C = sparse.csr_matrix((n_q, n_rules), dtype=np.float32)
        grounded[r_id] = (ex_idx_arr, C)

    return grounded


def _score_subset(
    n_total: int,
    grounded: Dict[int, Tuple[np.ndarray, sparse.csr_matrix]],
    rules_by_rel: Dict[int, List[Tuple[Tuple[int, ...], float]]],
    mode: str,
    k_limit: Optional[int],
    positive_only: bool,
) -> Tuple[np.ndarray, np.ndarray, int, int]:
    scores = np.zeros(n_total, dtype=np.float64)
    reached = np.zeros(n_total, dtype=bool)
    rules_selected = 0
    rules_active = 0

    for r_id in set(rules_by_rel.keys()) | set(grounded.keys()):
        rel_rules = rules_by_rel.get(r_id, [])
        cand_idx = [j for j, (_, w) in enumerate(rel_rules) if w > 0.0] if positive_only else list(range(len(rel_rules)))
        if k_limit is not None:
            cand_idx = cand_idx[:k_limit]

        rules_selected += len(cand_idx)
        if not cand_idx or r_id not in grounded:
            continue

        ex_idx_arr, C = grounded[r_id]
        if C.shape[1] == 0:
            continue
        C_sub = C[:, cand_idx]
        if C_sub.nnz == 0:
            continue

        rules_active += int(np.count_nonzero(np.diff(C_sub.tocsc().indptr)))
        row_nnz = np.diff(C_sub.indptr)
        r_mask = row_nnz > 0
        reached[ex_idx_arr] = r_mask
        w_sub = np.asarray([rel_rules[j][1] for j in cand_idx], dtype=np.float64)

        if mode == "linear":
            scores[ex_idx_arr] = np.where(r_mask, C_sub.dot(w_sub), 0.0)
        elif mode == "binary_sum":
            scores[ex_idx_arr] = row_nnz.astype(np.float64)
        elif mode == "boolean_or":
            s = np.zeros(len(ex_idx_arr), dtype=np.float64)
            indptr, indices = C_sub.indptr, C_sub.indices
            for local_i in np.flatnonzero(r_mask):
                start, end = indptr[local_i], indptr[local_i + 1]
                s[local_i] = float(w_sub[indices[start:end]].max())
            scores[ex_idx_arr] = s
        else:
            raise ValueError(f"Unknown mode: {mode}")

    return scores, reached, rules_selected, rules_active


def calibrate_beta_largest_tie(y_true: np.ndarray, scores: np.ndarray, reached: np.ndarray) -> float:
    if not np.any(reached) or int(y_true.sum()) == 0:
        return float("inf")
    y_r, s_r = y_true[reached], scores[reached]
    total_pos = int(y_true.sum())
    uniq_scores = np.unique(s_r)
    best_f1, best_beta = -1.0, float(uniq_scores[-1])

    order = np.argsort(-s_r)
    s_desc, y_desc = s_r[order], y_r[order]
    cum_tp = np.cumsum(y_desc)
    cum_pred = np.arange(1, len(y_desc) + 1)

    for t in uniq_scores:
        n_ge = int(np.searchsorted(-s_desc, -t, side="right"))
        if n_ge == 0:
            f1 = 0.0
        else:
            tp, pred_pos = int(cum_tp[n_ge - 1]), int(cum_pred[n_ge - 1])
            denom = pred_pos + total_pos
            f1 = (2.0 * tp / denom) if denom > 0 else 0.0
        if f1 >= best_f1:
            best_f1, best_beta = f1, float(t)
    return best_beta


def compute_metrics_and_faithfulness(
    y_true: np.ndarray,
    scores: np.ndarray,
    reached: np.ndarray,
    beta: float,
    ref_pred: Optional[np.ndarray] = None,
) -> Tuple[Dict, np.ndarray]:
    pred = reached & (scores >= beta)
    tp = int(np.sum((y_true == 1) & pred))
    fp = int(np.sum((y_true == 0) & pred))
    fn = int(np.sum((y_true == 1) & (~pred)))

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    if np.any(reached):
        eval_scores = np.where(reached, scores, float(scores[reached].min()) - 1.0)
    else:
        eval_scores = np.zeros_like(scores, dtype=np.float64)
    auc_pr = float(average_precision_score(y_true, eval_scores)) if y_true.sum() > 0 else 0.0

    out = {
        "f1": round(float(f1), 6),
        "prec": round(float(prec), 6),
        "rec": round(float(rec), 6),
        "auc_pr": round(float(auc_pr), 6),
        "beta": None if not math.isfinite(beta) else round(float(beta), 8),
        "reached_pos": int(np.sum(reached & (y_true == 1))),
        "reached_neg": int(np.sum(reached & (y_true == 0))),
        "total_pos": int(np.sum(y_true == 1)),
        "total_neg": int(np.sum(y_true == 0)),
    }
    if ref_pred is not None:
        tp_to_fn = int(np.sum((y_true == 1) & ref_pred & (~pred)))
        fp_to_tn = int(np.sum((y_true == 0) & ref_pred & (~pred)))
        tn_to_fp = int(np.sum((y_true == 0) & (~ref_pred) & pred))
        fn_to_tp = int(np.sum((y_true == 1) & (~ref_pred) & pred))
        dis = tp_to_fn + fp_to_tn + tn_to_fp + fn_to_tp
        assert dis == int(np.sum(pred != ref_pred))
        out.update({
            "faith": round(float(np.mean(pred == ref_pred)), 6),
            "dis": dis,
            "ben": fp_to_tn + fn_to_tp,
            "harm": tp_to_fn + tn_to_fp,
            "tp_to_fn": tp_to_fn,
            "fp_to_tn": fp_to_tn,
            "tn_to_fp": tn_to_fp,
            "fn_to_tp": fn_to_tp,
        })
    return out, pred


def active_rule_covering_audit(
    test_examples: List[Tuple[str, int, str, int]],
    grounded_test: Dict[int, Tuple[np.ndarray, sparse.csr_matrix]],
    rules_by_rel: Dict[int, List[Tuple[Tuple[int, ...], float]]],
) -> Dict:
    total_fwd_rules = sum(len(v) for v in rules_by_rel.values())
    active_on_si = 0
    winners_all, winners_pos = set(), set()
    ranks_all, ranks_pos = [], []
    y_test = np.asarray([ex[3] for ex in test_examples], dtype=np.int64)

    for r_id, rel_rules in rules_by_rel.items():
        if not rel_rules or r_id not in grounded_test:
            continue
        ex_idx_arr, C = grounded_test[r_id]
        if C.shape[1] == 0 or C.nnz == 0:
            continue
        active_on_si += int(np.count_nonzero(np.diff(C.tocsc().indptr)))
        indptr, indices = C.indptr, C.indices
        for local_i, ex_i in enumerate(ex_idx_arr):
            start, end = indptr[local_i], indptr[local_i + 1]
            if start == end:
                continue
            best_col = int(indices[start:end].min())
            rank_1based = best_col + 1
            win_key = (r_id, best_col)
            winners_all.add(win_key)
            ranks_all.append(rank_1based)
            if y_test[ex_i] == 1:
                winners_pos.add(win_key)
                ranks_pos.append(rank_1based)

    def _stats(ranks: List[int]) -> Dict:
        if not ranks:
            return {"count": 0, "median": None, "p90": None, "max": None}
        arr = np.asarray(ranks, dtype=np.float64)
        return {
            "count": int(arr.size),
            "median": round(float(np.median(arr)), 2),
            "p90": round(float(np.percentile(arr, 90)), 2),
            "max": int(arr.max()),
        }

    denom = max(total_fwd_rules, 1)
    return {
        "total_fwd_rules": int(total_fwd_rules),
        "active_on_SI": int(active_on_si),
        "dead_on_SI_frac": round(1.0 - active_on_si / denom, 6),
        "covering_all_pairs": int(len(winners_all)),
        "covering_pos_pairs": int(len(winners_pos)),
        "redundant_or_dead_frac_all": round(1.0 - len(winners_all) / denom, 6),
        "redundant_or_dead_frac_pos": round(1.0 - len(winners_pos) / denom, 6),
        "winning_rank_all": _stats(ranks_all),
        "winning_rank_pos": _stats(ranks_pos),
    }


def evaluate_weighted_forward_rules(
    raw_split_dir: Path,
    fwd_rules: List[Tuple[int, Tuple[int, ...], float]],
    mined_fwd_set: Optional[set] = None,
) -> Dict:
    rel2id, _, num_fwd_rel, _ = load_relations_info(raw_split_dir / "relations.dict")
    valid_examples = load_examples_tsv(raw_split_dir / "valid_examples_scores.tsv", rel2id)
    test_examples = load_examples_tsv(raw_split_dir / "test_examples_scores.tsv", rel2id)
    y_valid = np.asarray([x[3] for x in valid_examples], dtype=np.int64)
    y_test = np.asarray([x[3] for x in test_examples], dtype=np.int64)

    rules_by_rel: Dict[int, List[Tuple[Tuple[int, ...], float]]] = defaultdict(list)
    for h_r, body, w in fwd_rules:
        if 0 <= h_r < num_fwd_rel and len(body) > 0:
            rules_by_rel[h_r].append((tuple(body), float(w)))
    for h_r in rules_by_rel:
        rules_by_rel[h_r].sort(key=lambda item: (-item[1], len(item[0]), item[0]))

    G_T = DirectedSparseGraph(load_triples_str(raw_split_dir / "T.txt"), rel2id, num_fwd_rel)
    G_SI = DirectedSparseGraph(load_triples_str(raw_split_dir / "S_I.txt"), rel2id, num_fwd_rel)
    grounded_valid = ground_examples_row_sliced(G_T, valid_examples, rules_by_rel)
    grounded_test = ground_examples_row_sliced(G_SI, test_examples, rules_by_rel)

    v_sc, v_rc, _, _ = _score_subset(len(valid_examples), grounded_valid, rules_by_rel, "linear", None, False)
    beta_ref = calibrate_beta_largest_tie(y_valid, v_sc, v_rc)
    t_sc, t_rc, sel_ref, act_ref = _score_subset(len(test_examples), grounded_test, rules_by_rel, "linear", None, False)
    ref_metrics, ref_pred = compute_metrics_and_faithfulness(y_test, t_sc, t_rc, beta_ref, ref_pred=None)
    ref_metrics.update({
        "rules_selected": sel_ref, "rules_active_SI": act_ref,
        "faith": 1.0, "dis": 0, "ben": 0, "harm": 0,
        "tp_to_fn": 0, "fp_to_tn": 0, "tn_to_fp": 0, "fn_to_tp": 0,
    })

    sweep_linear, sweep_bool_or = {}, {}
    for k in K_LADDER:
        k_key = str(k)
        k_lim = None if k == "All" else int(k)

        if k == "All":
            sweep_linear[k_key] = dict(ref_metrics)
        else:
            vs, vr, _, _ = _score_subset(len(valid_examples), grounded_valid, rules_by_rel, "linear", k_lim, False)
            bk = calibrate_beta_largest_tie(y_valid, vs, vr)
            ts, tr, sel_k, act_k = _score_subset(len(test_examples), grounded_test, rules_by_rel, "linear", k_lim, False)
            mk, _ = compute_metrics_and_faithfulness(y_test, ts, tr, bk, ref_pred=ref_pred)
            mk["rules_selected"], mk["rules_active_SI"] = sel_k, act_k
            sweep_linear[k_key] = mk

        vs_b, vr_b, _, _ = _score_subset(len(valid_examples), grounded_valid, rules_by_rel, "boolean_or", k_lim, True)
        bb = calibrate_beta_largest_tie(y_valid, vs_b, vr_b)
        ts_b, tr_b, sel_b, act_b = _score_subset(len(test_examples), grounded_test, rules_by_rel, "boolean_or", k_lim, True)
        mb, _ = compute_metrics_and_faithfulness(y_test, ts_b, tr_b, bb, ref_pred=ref_pred)
        mb["rules_selected"], mb["rules_active_SI"] = sel_b, act_b
        eff_k = 0
        if math.isfinite(bb):
            for rel_rules in rules_by_rel.values():
                pos_w = [w for _, w in rel_rules if w > 0.0]
                if k_lim is not None:
                    pos_w = pos_w[:k_lim]
                eff_k += sum(1 for w in pos_w if w >= bb)
        mb["rules_above_beta"] = int(eff_k)
        sweep_bool_or[k_key] = mb

    diagnostics = {"Native_Linear": dict(ref_metrics)}
    for diag_name, mode in [("PosWeights_Linear", "linear"), ("BinarySum", "binary_sum")]:
        vs, vr, _, _ = _score_subset(len(valid_examples), grounded_valid, rules_by_rel, mode, None, True)
        bd = calibrate_beta_largest_tie(y_valid, vs, vr)
        ts, tr, sel_d, act_d = _score_subset(len(test_examples), grounded_test, rules_by_rel, mode, None, True)
        md, _ = compute_metrics_and_faithfulness(y_test, ts, tr, bd, ref_pred=ref_pred)
        md["rules_selected"], md["rules_active_SI"] = sel_d, act_d
        diagnostics[diag_name] = md
    diagnostics["Calibrated_Boolean_OR"] = dict(sweep_bool_or["All"])

    covering = active_rule_covering_audit(test_examples, grounded_test, rules_by_rel)
    fwd_set = {(h_r, body) for h_r, rel_rules in rules_by_rel.items() for body, _ in rel_rules}
    mined_kept = round(len(fwd_set & mined_fwd_set) / len(mined_fwd_set), 6) if mined_fwd_set else None

    return {
        "pool_stats": {
            "fwd_rules": int(len(fwd_set)),
            "pos_weight_rules": int(sum(1 for rr in rules_by_rel.values() for _, w in rr if w > 0.0)),
            "neg_weight_rules": int(sum(1 for rr in rules_by_rel.values() for _, w in rr if w < 0.0)),
            "mined_kept_frac": mined_kept,
        },
        "diagnostics": diagnostics,
        "sweep_linear": sweep_linear,
        "sweep_boolean_or": sweep_bool_or,
        "active_covering_SI": covering,
    }
