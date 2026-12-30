import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy import sparse
from sklearn.metrics import average_precision_score

K_SWEEP_GRID: List[Optional[int]] = [1, 2, 5, 10, 25, 50, 100, 500, 1000, None]


def load_relations_info(path: Path) -> Tuple[Dict[str, int], Dict[int, str], int, int]:
    """Load relations.dict and normalize into 0..R-1 (forward) and R..2R-1 (inverse)."""
    raw_entries: List[Tuple[int, str]] = []
    for idx, ln in enumerate(path.read_text(encoding="utf-8").splitlines()):
        ln = ln.strip()
        if not ln:
            continue
        toks = re.split(r"\s+", ln)
        if len(toks) >= 2 and toks[0].lstrip("-").isdigit():
            rid, rname = int(toks[0]), toks[1]
        else:
            rid, rname = len(raw_entries), toks[0]
        raw_entries.append((rid, rname))

    raw_entries.sort(key=lambda x: x[0])
    actual_ids = [rid for rid, _ in raw_entries]
    if actual_ids != list(range(len(raw_entries))):
        raise ValueError(f"Non-contiguous relation IDs in {path}: {actual_ids[:10]}")

    names = [rname for _, rname in raw_entries]
    n = len(names)
    already_doubled = False
    if n > 0 and n % 2 == 0:
        half = n // 2

        def _is_inv_pair(fwd: str, inv: str) -> bool:
            return inv in (
                f"!{fwd}",
                f"inv_{fwd}",
                f"{fwd}_inv",
                f"{fwd}_reverse",
                f"reverse_{fwd}",
                f"{fwd}^-1",
            )

        if all(_is_inv_pair(names[i], names[i + half]) for i in range(half)):
            already_doubled = True

    rel2id: Dict[str, int] = {}
    id2rel: Dict[int, str] = {}
    if already_doubled:
        num_fwd = n // 2
        num_dir = n
        for i, rname in enumerate(names):
            rel2id[rname] = i
            id2rel[i] = rname
    else:
        num_fwd = n
        num_dir = 2 * n
        for i, rname in enumerate(names):
            rel2id[rname] = i
            id2rel[i] = rname
        for i, rname in enumerate(names):
            inv_name = f"!{rname}"
            if inv_name in rel2id:
                inv_name = f"__inv__{rname}"
            rel2id[inv_name] = i + num_fwd
            id2rel[i + num_fwd] = inv_name

    return rel2id, id2rel, num_fwd, num_dir


def load_triples_str(path: Path) -> List[Tuple[str, str, str]]:
    triples: List[Tuple[str, str, str]] = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        toks = re.split(r"\s+", ln)
        if len(toks) < 3:
            raise ValueError(f"Malformed triple in {path}: {ln}")
        triples.append((toks[0], toks[1], toks[2]))
    return triples


def load_examples_tsv(path: Path, rel2id: Dict[str, int]) -> List[Tuple[str, int, str, int]]:
    """Load (h, r_id, t, y) examples from valid/test_examples_scores.tsv (header-aware)."""
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        return []

    start_idx = 0
    y_col = 3
    first_toks = re.split(r"\s+", lines[0])
    if len(first_toks) < 4:
        raise ValueError(f"Malformed TSV header/row in {path}: {lines[0]}")

    # Detect header row cleanly
    if first_toks[1] not in rel2id and first_toks[3] not in ("0", "1", "0.0", "1.0"):
        start_idx = 1
        lower_cols = [c.lower() for c in first_toks]
        for cand_name in ("label", "y", "target", "is_pos", "gt"):
            if cand_name in lower_cols:
                y_col = lower_cols.index(cand_name)
                break

    examples: List[Tuple[str, int, str, int]] = []
    for line_no in range(start_idx, len(lines)):
        toks = re.split(r"\s+", lines[line_no])
        if len(toks) <= max(2, y_col):
            raise ValueError(f"Malformed TSV row at {path}:{line_no + 1}: {lines[line_no]}")
        h_str, r_str, t_str = toks[0], toks[1], toks[2]
        if r_str not in rel2id:
            raise KeyError(f"Unknown relation '{r_str}' in {path}:{line_no + 1}")
        y_float = float(toks[y_col])
        y_val = int(round(y_float))
        if y_val not in (0, 1) or abs(y_float - y_val) > 1e-9:
            raise ValueError(f"Non-binary label '{toks[y_col]}' at {path}:{line_no + 1} (col {y_col})")
        examples.append((h_str, rel2id[r_str], t_str, y_val))
    return examples


def assert_split_disjointness(raw_dir: Path) -> Dict[str, int]:
    """Verify inductive zero-leakage invariants on raw benchmark split files."""
    rel2id, id2rel, _, _ = load_relations_info(raw_dir / "relations.dict")
    t_triples = set(load_triples_str(raw_dir / "T.txt"))
    v_triples = set(load_triples_str(raw_dir / "V.txt"))
    si_triples = set(load_triples_str(raw_dir / "S_I.txt"))
    sm_triples = set(load_triples_str(raw_dir / "S_M.txt"))

    valid_ex = load_examples_tsv(raw_dir / "valid_examples_scores.tsv", rel2id)
    test_ex = load_examples_tsv(raw_dir / "test_examples_scores.tsv", rel2id)
    valid_ex_set = {(h, id2rel[r_id], t) for h, r_id, t, _ in valid_ex}
    test_ex_set = {(h, id2rel[r_id], t) for h, r_id, t, _ in test_ex}

    tv_overlap = len(t_triples & v_triples)
    si_sm_overlap = len(si_triples & sm_triples)
    tv_s_triple_overlap = len((t_triples | v_triples) & (si_triples | sm_triples))
    t_vex_overlap = len(t_triples & valid_ex_set)
    si_tex_overlap = len(si_triples & test_ex_set)

    e_tv = {e for h, _, t in (t_triples | v_triples) for e in (h, t)}
    e_s = {e for h, _, t in (si_triples | sm_triples) for e in (h, t)}
    ent_overlap = len(e_tv & e_s)

    if tv_overlap > 0:
        raise AssertionError(f"Split leakage in {raw_dir}: |T ∩ V| = {tv_overlap}")
    if si_sm_overlap > 0:
        raise AssertionError(f"Split leakage in {raw_dir}: |S_I ∩ S_M| = {si_sm_overlap}")
    if tv_s_triple_overlap > 0:
        raise AssertionError(f"Cross-split triple leakage in {raw_dir}: |(T∪V) ∩ (S_I∪S_M)| = {tv_s_triple_overlap}")
    if t_vex_overlap > 0:
        raise AssertionError(f"Validation self-grounding leakage in {raw_dir}: |T ∩ valid_examples| = {t_vex_overlap}")
    if si_tex_overlap > 0:
        raise AssertionError(f"Test self-grounding leakage in {raw_dir}: |S_I ∩ test_examples| = {si_tex_overlap}")
    if ent_overlap / max(len(e_s), 1) >= 0.01:
        raise AssertionError(
            f"Excessive entity overlap in {raw_dir}: |E_TV ∩ E_S| = {ent_overlap}/{len(e_s)} (>=1%)"
        )

    return {
        "T_triples": len(t_triples),
        "V_triples": len(v_triples),
        "S_I_triples": len(si_triples),
        "S_M_triples": len(sm_triples),
        "E_TV": len(e_tv),
        "E_S": len(e_s),
        "entity_overlap_E_TV_E_S": ent_overlap,
    }


class DirectedSparseGraph:
    """Float64 CSR adjacency representation (exact path-count multiplicity, zero float32 drift)."""

    def __init__(
        self,
        triples: Sequence[Tuple[str, str, str]],
        rel2id: Dict[str, int],
        num_fwd: int,
        num_dir: int,
    ):
        self.num_fwd = num_fwd
        self.num_dir = num_dir

        entities = sorted({e for h, _, t in triples for e in (h, t)})
        self.ent2id: Dict[str, int] = {e: i for i, e in enumerate(entities)}
        self.num_ent = len(entities)

        rows_by_rel: List[List[int]] = [[] for _ in range(num_dir)]
        cols_by_rel: List[List[int]] = [[] for _ in range(num_dir)]

        for h_str, r_str, t_str in triples:
            if r_str not in rel2id:
                raise KeyError(f"Unknown relation '{r_str}' encountered in DirectedSparseGraph")
            r_id = rel2id[r_str]
            hi = self.ent2id[h_str]
            ti = self.ent2id[t_str]
            rows_by_rel[r_id].append(hi)
            cols_by_rel[r_id].append(ti)

            inv_id = (r_id + num_fwd) if r_id < num_fwd else (r_id - num_fwd)
            rows_by_rel[inv_id].append(ti)
            cols_by_rel[inv_id].append(hi)

        self.adj: List[sparse.csr_matrix] = []
        for r in range(num_dir):
            if rows_by_rel[r]:
                data = np.ones(len(rows_by_rel[r]), dtype=np.float64)
                mat = sparse.csr_matrix(
                    (data, (rows_by_rel[r], cols_by_rel[r])),
                    shape=(self.num_ent, self.num_ent),
                    dtype=np.float64,
                )
                mat.sum_duplicates()
                mat.data[:] = 1.0
            else:
                mat = sparse.csr_matrix((self.num_ent, self.num_ent), dtype=np.float64)
            self.adj.append(mat)


def ground_examples_row_sliced(
    graph: DirectedSparseGraph,
    examples: Sequence[Tuple[str, int, str, int]],
    rules_by_rel: Dict[int, List[Tuple[Tuple[int, ...], float]]],
) -> Dict[int, Tuple[np.ndarray, sparse.csr_matrix]]:
    """Compute exact path-count matrix C[local_q, rule_j] with O(1)-memory prefix streaming."""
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
            grounded[r_id] = (ex_idx_arr, sparse.csr_matrix((n_q, 0), dtype=np.float64))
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
            grounded[r_id] = (ex_idx_arr, sparse.csr_matrix((n_q, n_rules), dtype=np.float64))
            continue

        uniq_h = sorted(set(valid_h_ids))
        h_to_row = {h: i for i, h in enumerate(uniq_h)}
        q_row_idx = np.asarray([h_to_row[h] for h in valid_h_ids], dtype=np.int64)
        q_col_idx = np.asarray(valid_t_ids, dtype=np.int64)
        q_pos_arr = np.asarray(valid_q_positions, dtype=np.int64)
        uniq_h_arr = np.asarray(uniq_h, dtype=np.int64)

        # Sort by prefix (b0, b1) so hop1/hop2 reuse uses O(1) memory while preserving rule_j columns
        order_rules = sorted(
            enumerate(rel_rules),
            key=lambda kv: (
                kv[1][0][0] if len(kv[1][0]) >= 1 else -1,
                kv[1][0][1] if len(kv[1][0]) >= 2 else -1,
                len(kv[1][0]),
                kv[0],
            ),
        )

        cur_b0: Optional[int] = None
        cur_m1: Optional[sparse.csr_matrix] = None
        cur_b01: Optional[Tuple[int, int]] = None
        cur_m2: Optional[sparse.csr_matrix] = None

        coo_rows, coo_cols, coo_vals = [], [], []
        for rule_j, (body, _) in order_rules:
            L = len(body)
            if L == 0:
                continue
            b0 = body[0]
            if b0 != cur_b0:
                cur_b0 = b0
                cur_m1 = adj[b0][uniq_h_arr, :]
                cur_b01 = None
                cur_m2 = None

            if L == 1:
                M = cur_m1
            elif L == 2:
                k2 = (b0, body[1])
                if k2 != cur_b01:
                    cur_b01 = k2
                    cur_m2 = cur_m1 @ adj[body[1]]
                M = cur_m2
            elif L == 3:
                k2 = (b0, body[1])
                if k2 != cur_b01:
                    cur_b01 = k2
                    cur_m2 = cur_m1 @ adj[body[1]]
                M = cur_m2 @ adj[body[2]]
            else:
                M = cur_m1
                for bn in body[1:]:
                    M = M @ adj[bn]

            if M.nnz == 0:
                continue
            vals = np.asarray(M[q_row_idx, q_col_idx]).ravel()
            nz = np.flatnonzero(vals > 0.0)
            if nz.size > 0:
                coo_rows.append(q_pos_arr[nz])
                coo_cols.append(np.full(nz.size, rule_j, dtype=np.int64))
                coo_vals.append(vals[nz].astype(np.float64))

        if coo_rows:
            C = sparse.csr_matrix(
                (np.concatenate(coo_vals), (np.concatenate(coo_rows), np.concatenate(coo_cols))),
                shape=(n_q, n_rules),
                dtype=np.float64,
            )
        else:
            C = sparse.csr_matrix((n_q, n_rules), dtype=np.float64)
        grounded[r_id] = (ex_idx_arr, C)

    return grounded


def _select_rule_indices(
    rel_rules: List[Tuple[Tuple[int, ...], float]],
    k_limit: Optional[int],
    positive_only: bool,
    rank_by: str = "signed",
) -> List[int]:
    """Select up to k_limit rule indices per relation.

    rel_rules is assumed pre-sorted by (-w, len(body), body).
    rank_by='abs' re-ranks by (-abs(w), -w, len(body), body) for signed linear pruning (M2 fix).
    """
    if positive_only:
        cand = [j for j, (_, w) in enumerate(rel_rules) if w > 0.0]
    elif k_limit is not None and rank_by == "abs":
        cand = sorted(
            range(len(rel_rules)),
            key=lambda j: (-abs(rel_rules[j][1]), -rel_rules[j][1], len(rel_rules[j][0]), rel_rules[j][0]),
        )
    else:
        cand = list(range(len(rel_rules)))

    if k_limit is not None:
        cand = cand[:k_limit]
    return cand


def _score_subset(
    n_total: int,
    grounded: Dict[int, Tuple[np.ndarray, sparse.csr_matrix]],
    rules_by_rel: Dict[int, List[Tuple[Tuple[int, ...], float]]],
    mode: str,
    k_limit: Optional[int],
    positive_only: bool,
    rank_by: str = "signed",
) -> Tuple[np.ndarray, np.ndarray, int, int]:
    """Score examples under exact Predictor linear, Boolean OR, or binary-ablation semantics."""
    scores = np.zeros(n_total, dtype=np.float64)
    reached = np.zeros(n_total, dtype=bool)
    rules_selected = 0
    rules_active = 0

    for r_id in set(rules_by_rel.keys()) | set(grounded.keys()):
        rel_rules = rules_by_rel.get(r_id, [])
        cand_idx = _select_rule_indices(rel_rules, k_limit, positive_only, rank_by=rank_by)
        rules_selected += len(cand_idx)

        if not cand_idx or r_id not in grounded:
            continue

        ex_idx_arr, C = grounded[r_id]
        if C.shape[0] == 0 or C.shape[1] == 0:
            continue

        C_sub = C[:, cand_idx].tocsr()
        w_sub = np.asarray([rel_rules[j][1] for j in cand_idx], dtype=np.float64)
        row_nnz = np.asarray(C_sub.getnnz(axis=1)).ravel()
        r_reached = row_nnz > 0
        rules_active += int(np.count_nonzero(np.asarray(C_sub.getnnz(axis=0)).ravel() > 0))

        if mode == "linear":
            r_scores = np.asarray(C_sub.dot(w_sub)).ravel()
        elif mode == "weighted_binary_sum":
            C_bin = C_sub.copy()
            C_bin.data[:] = 1.0
            r_scores = np.asarray(C_bin.dot(w_sub)).ravel()
        elif mode == "unweighted_pos_count":
            r_scores = row_nnz.astype(np.float64)
        elif mode == "boolean_or":
            r_scores = np.zeros(C_sub.shape[0], dtype=np.float64)
            indptr = C_sub.indptr
            indices = C_sub.indices
            for qi in np.flatnonzero(r_reached):
                cols = indices[indptr[qi]:indptr[qi + 1]]
                r_scores[qi] = float(w_sub[cols].max())
        else:
            raise ValueError(f"Unknown scoring mode: {mode}")

        scores[ex_idx_arr] = r_scores
        reached[ex_idx_arr] = r_reached

    return scores, reached, rules_selected, rules_active


def calibrate_beta_largest_tie(y_true: np.ndarray, scores: np.ndarray, reached: np.ndarray) -> float:
    """Exact O(N log N) F1-maximizing global threshold calibration (largest tie-break).

    Returns +inf when no reached positives exist or best_f1 <= 0.0 (audit minor fix).
    """
    total_pos = int(np.sum(y_true == 1))
    if total_pos == 0 or not np.any(reached):
        return float("inf")

    r_scores = scores[reached]
    r_y = y_true[reached]
    if int(np.sum(r_y == 1)) == 0:
        return float("inf")

    order = np.argsort(-r_scores, kind="mergesort")
    s_desc = r_scores[order]
    y_desc = r_y[order]

    is_group_end = np.empty(len(s_desc), dtype=bool)
    is_group_end[:-1] = s_desc[:-1] != s_desc[1:]
    is_group_end[-1] = True

    cum_tp = np.cumsum(y_desc == 1)[is_group_end]
    cum_pred = np.arange(1, len(s_desc) + 1)[is_group_end]
    uniq_desc = s_desc[is_group_end]

    f1s = (2.0 * cum_tp) / np.maximum(cum_pred + total_pos, 1)
    best_f1 = float(f1s.max())
    if best_f1 <= 0.0:
        return float("inf")

    # uniq_desc is strictly descending, so index 0 among ties has the largest threshold
    best_idx = int(np.flatnonzero(f1s >= best_f1 - 1e-12)[0])
    return float(uniq_desc[best_idx])


def compute_metrics_and_faithfulness(
    y_true: np.ndarray,
    scores: np.ndarray,
    reached: np.ndarray,
    beta: float,
    rules_selected: int,
    rules_active: int,
    ref_pred: Optional[np.ndarray] = None,
) -> Tuple[dict, np.ndarray]:
    y_pred = reached & (scores >= beta)

    tp = int(np.sum(y_pred & (y_true == 1)))
    fp = int(np.sum(y_pred & (y_true == 0)))
    fn = int(np.sum((~y_pred) & (y_true == 1)))

    prec = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    rec = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    total_pos = int(np.sum(y_true == 1))
    total_neg = int(np.sum(y_true == 0))
    if total_pos == 0:
        auc_pr = 0.0
    else:
        ap_scores = np.empty_like(scores, dtype=np.float64)
        if np.any(reached):
            floor_val = float(scores[reached].min()) - 1.0
            ap_scores[reached] = scores[reached]
            ap_scores[~reached] = floor_val
        else:
            ap_scores[:] = 0.0
        auc_pr = float(average_precision_score(y_true, ap_scores))

    if ref_pred is None:
        ref_pred = y_pred

    dis_mask = y_pred != ref_pred
    tp_to_fn = int(np.sum(dis_mask & (y_true == 1) & ref_pred & (~y_pred)))
    fn_to_tp = int(np.sum(dis_mask & (y_true == 1) & (~ref_pred) & y_pred))
    fp_to_tn = int(np.sum(dis_mask & (y_true == 0) & ref_pred & (~y_pred)))
    tn_to_fp = int(np.sum(dis_mask & (y_true == 0) & (~ref_pred) & y_pred))

    dis = tp_to_fn + fn_to_tp + fp_to_tn + tn_to_fp
    ben = fp_to_tn + fn_to_tp
    harm = tp_to_fn + tn_to_fp
    faith = 1.0 - (dis / max(len(y_true), 1))

    metrics = {
        "f1": round(f1, 6),
        "prec": round(prec, 6),
        "rec": round(rec, 6),
        "auc_pr": round(auc_pr, 6),
        "beta": None if np.isinf(beta) else float(beta),
        "beta_is_inf": bool(np.isinf(beta)),
        "reached_pos": int(np.sum(reached & (y_true == 1))),
        "reached_neg": int(np.sum(reached & (y_true == 0))),
        "total_pos": total_pos,
        "total_neg": total_neg,
        "rules_selected": int(rules_selected),
        "rules_active_on_test_examples": int(rules_active),
        "faith": round(faith, 6),
        "dis": int(dis),
        "ben": int(ben),
        "harm": int(harm),
        "tp_to_fn": int(tp_to_fn),
        "fp_to_tn": int(fp_to_tn),
        "tn_to_fp": int(tn_to_fp),
        "fn_to_tp": int(fn_to_tp),
    }
    return metrics, y_pred


def _rank_summary(ranks: List[int]) -> dict:
    if not ranks:
        return {"count": 0, "median": None, "p90": None, "max": None}
    arr = np.asarray(ranks, dtype=np.float64)
    return {
        "count": int(arr.size),
        "median": round(float(np.median(arr)), 2),
        "p90": round(float(np.percentile(arr, 90)), 2),
        "max": int(arr.max()),
    }


def active_rule_covering_audit(
    grounded_test: Dict[int, Tuple[np.ndarray, sparse.csr_matrix]],
    rules_by_rel: Dict[int, List[Tuple[Tuple[int, ...], float]]],
    y_test: np.ndarray,
    beta_or: float,
) -> dict:
    """C3-fixed covering audit strictly over positive-weight rules (w > 0) and rules >= beta_or.

    Never crowns negative/zero-weight inhibitory rules as winning covering rules, and labels
    activity explicitly as evaluated on test_examples_scores.tsv.
    """
    total_fwd_rules = sum(len(v) for v in rules_by_rel.values())
    total_pos_rules = sum(sum(1 for _, w in v if w > 0.0) for v in rules_by_rel.values())
    total_above_beta_or = sum(
        sum(1 for _, w in v if (w > 0.0 and w >= beta_or)) for v in rules_by_rel.values()
    )

    active_all_sign_test = 0
    active_pos_test = 0
    active_above_beta_test = 0

    cov_pos_all: Set[Tuple[int, int]] = set()
    cov_pos_pos: Set[Tuple[int, int]] = set()
    cov_beta_all: Set[Tuple[int, int]] = set()
    cov_beta_pos: Set[Tuple[int, int]] = set()

    win_pos_ranks_all: List[int] = []
    win_pos_ranks_pos: List[int] = []

    for r_id, (ex_idx_arr, C) in grounded_test.items():
        rel_rules = rules_by_rel.get(r_id, [])
        if not rel_rules or C.shape[0] == 0 or C.shape[1] == 0:
            continue

        active_all_sign_test += int(np.count_nonzero(np.asarray(C.getnnz(axis=0)).ravel() > 0))

        # Slice strictly to positive-weight rules (already sorted descending by w)
        pos_idx = [j for j, (_, w) in enumerate(rel_rules) if w > 0.0]
        if pos_idx:
            C_pos = C[:, pos_idx].tocsr()
            active_pos_test += int(np.count_nonzero(np.asarray(C_pos.getnnz(axis=0)).ravel() > 0))
            indptr = C_pos.indptr
            indices = C_pos.indices
            for local_i, ex_i in enumerate(ex_idx_arr):
                s, e = indptr[local_i], indptr[local_i + 1]
                if s == e:
                    continue
                # Column 0 is highest positive weight; min index is the winning positive rule
                best_pos_col = int(indices[s:e].min())
                cov_pos_all.add((r_id, best_pos_col))
                win_pos_ranks_all.append(best_pos_col + 1)
                if y_test[ex_i] == 1:
                    cov_pos_pos.add((r_id, best_pos_col))
                    win_pos_ranks_pos.append(best_pos_col + 1)

        # Slice strictly to rules that actually predict positive in Calibrated_Boolean_OR (w >= beta_or)
        beta_idx = [j for j, (_, w) in enumerate(rel_rules) if (w > 0.0 and w >= beta_or)]
        if beta_idx:
            C_beta = C[:, beta_idx].tocsr()
            active_above_beta_test += int(np.count_nonzero(np.asarray(C_beta.getnnz(axis=0)).ravel() > 0))
            indptr_b = C_beta.indptr
            indices_b = C_beta.indices
            for local_i, ex_i in enumerate(ex_idx_arr):
                s, e = indptr_b[local_i], indptr_b[local_i + 1]
                if s == e:
                    continue
                best_b_col = int(indices_b[s:e].min())
                cov_beta_all.add((r_id, best_b_col))
                if y_test[ex_i] == 1:
                    cov_beta_pos.add((r_id, best_b_col))

    return {
        "total_fwd_rules": int(total_fwd_rules),
        "total_pos_weight_rules": int(total_pos_rules),
        "total_above_beta_or_rules": int(total_above_beta_or),
        "active_all_sign_on_test_examples": int(active_all_sign_test),
        "active_pos_on_test_examples": int(active_pos_test),
        "active_above_beta_or_on_test_examples": int(active_above_beta_test),
        "dead_pos_on_test_examples_frac": round(1.0 - (active_pos_test / max(total_pos_rules, 1)), 6),
        "covering_pos_rules_all_pairs": len(cov_pos_all),
        "covering_pos_rules_pos_pairs": len(cov_pos_pos),
        "covering_above_beta_or_all_pairs": len(cov_beta_all),
        "covering_above_beta_or_pos_pairs": len(cov_beta_pos),
        "redundant_or_dead_pos_frac_all": round(1.0 - (len(cov_pos_all) / max(total_pos_rules, 1)), 6),
        "redundant_or_dead_pos_frac_pos": round(1.0 - (len(cov_pos_pos) / max(total_pos_rules, 1)), 6),
        "redundant_or_dead_of_total_fwd_frac_pos": round(
            1.0 - (len(cov_pos_pos) / max(total_fwd_rules, 1)), 6
        ),
        "winning_pos_rank_all": _rank_summary(win_pos_ranks_all),
        "winning_pos_rank_pos": _rank_summary(win_pos_ranks_pos),
    }


def evaluate_weighted_forward_rules(
    raw_dir: Path,
    fwd_weighted: Sequence[Tuple[int, Tuple[int, ...], float]],
    mined_fwd_set: Optional[Set[Tuple[int, Tuple[int, ...]]]] = None,
) -> dict:
    """Leak-free offline evaluation reproducing Native_Linear (Predictor.forward) + pruning & OR audits."""
    split_integrity = assert_split_disjointness(raw_dir)
    rel2id, _, num_fwd, num_dir = load_relations_info(raw_dir / "relations.dict")

    # C1 defense-in-depth: assert no trivial identity rules ever enter evaluation
    id_rules = [
        (int(h_r), tuple(int(b) for b in body))
        for h_r, body, _ in fwd_weighted
        if tuple(int(b) for b in body) == (int(h_r),)
    ]
    if id_rules:
        raise AssertionError(f"C1 VIOLATION: {len(id_rules)} identity rule(s) reached evaluation: {id_rules[:3]}")

    # Organize forward rules per relation sorted by (-w, len(body), body)
    rules_by_rel: Dict[int, List[Tuple[Tuple[int, ...], float]]] = defaultdict(list)
    pos_count = zero_count = neg_count = 0
    seen_fwd: Set[Tuple[int, Tuple[int, ...]]] = set()

    for h_r, body, w in fwd_weighted:
        if not (0 <= h_r < num_fwd):
            continue
        key = (int(h_r), tuple(int(b) for b in body))
        if key in seen_fwd:
            continue
        seen_fwd.add(key)
        wf = float(w)
        if wf > 0.0:
            pos_count += 1
        elif wf < 0.0:
            neg_count += 1
        else:
            zero_count += 1
        rules_by_rel[h_r].append((key[1], wf))

    for r_id in rules_by_rel:
        rules_by_rel[r_id].sort(key=lambda x: (-x[1], len(x[0]), x[0]))

    mined_kept_frac = None
    if mined_fwd_set is not None:
        mined_kept_frac = round(len(seen_fwd & mined_fwd_set) / max(len(mined_fwd_set), 1), 6)

    # Build leak-free validation graph (T.txt) and inductive test graph (S_I.txt)
    g_val = DirectedSparseGraph(load_triples_str(raw_dir / "T.txt"), rel2id, num_fwd, num_dir)
    g_test = DirectedSparseGraph(load_triples_str(raw_dir / "S_I.txt"), rel2id, num_fwd, num_dir)

    val_ex = load_examples_tsv(raw_dir / "valid_examples_scores.tsv", rel2id)
    test_ex = load_examples_tsv(raw_dir / "test_examples_scores.tsv", rel2id)
    y_val = np.asarray([y for _, _, _, y in val_ex], dtype=np.int64)
    y_test = np.asarray([y for _, _, _, y in test_ex], dtype=np.int64)

    grounded_val = ground_examples_row_sliced(g_val, val_ex, rules_by_rel)
    grounded_test = ground_examples_row_sliced(g_test, test_ex, rules_by_rel)

    def _eval_config(mode: str, k_limit: Optional[int], positive_only: bool, rank_by: str, ref_pred):
        v_sc, v_rch, _, _ = _score_subset(
            len(val_ex), grounded_val, rules_by_rel, mode, k_limit, positive_only, rank_by=rank_by
        )
        beta = calibrate_beta_largest_tie(y_val, v_sc, v_rch)
        t_sc, t_rch, n_sel, n_act = _score_subset(
            len(test_ex), grounded_test, rules_by_rel, mode, k_limit, positive_only, rank_by=rank_by
        )
        metrics, y_pred = compute_metrics_and_faithfulness(
            y_test, t_sc, t_rch, beta, n_sel, n_act, ref_pred=ref_pred
        )
        return metrics, y_pred, beta

    # 1. Reference full signed Native_Linear (matches PyTorch Predictor.forward(entity_feature='none'))
    ref_metrics, ref_pred, _ = _eval_config("linear", None, False, "signed", None)

    # 2. Structural & logical-semantics diagnostics
    pos_lin_metrics, _, _ = _eval_config("linear", None, True, "signed", ref_pred)
    w_binsum_metrics, _, _ = _eval_config("weighted_binary_sum", None, True, "signed", ref_pred)
    unw_cnt_metrics, _, _ = _eval_config("unweighted_pos_count", None, True, "signed", ref_pred)
    bool_or_metrics, _, beta_or = _eval_config("boolean_or", None, True, "signed", ref_pred)

    bool_or_metrics["rules_above_beta"] = sum(
        sum(1 for _, w in rel_rules if (w > 0.0 and w >= beta_or))
        for rel_rules in rules_by_rel.values()
    )

    diagnostics = {
        "Native_Linear": ref_metrics,
        "PosWeights_Linear": pos_lin_metrics,
        "Weighted_BinarySum": w_binsum_metrics,
        "Unweighted_PosRuleCount": unw_cnt_metrics,
        "Calibrated_Boolean_OR": bool_or_metrics,
    }

    # 3. Top-K pruning sweeps (M2 fix: both |w|-ranked signed linear & positive-only linear + Boolean OR)
    sweep_linear_abs = {}
    sweep_linear_pos = {}
    sweep_boolean_or = {}
    for k in K_SWEEP_GRID:
        k_key = "All" if k is None else str(k)
        sweep_linear_abs[k_key], _, _ = _eval_config("linear", k, False, "abs", ref_pred)
        sweep_linear_pos[k_key], _, _ = _eval_config("linear", k, True, "signed", ref_pred)
        sweep_boolean_or[k_key], _, _ = _eval_config("boolean_or", k, True, "signed", ref_pred)

    # 4. C3-fixed positive-only covering audit
    covering_audit = active_rule_covering_audit(grounded_test, rules_by_rel, y_test, beta_or)

    return {
        "split_integrity": split_integrity,
        "pool_stats": {
            "fwd_rules": len(seen_fwd),
            "pos_weight_rules": pos_count,
            "zero_weight_rules": zero_count,
            "neg_weight_rules": neg_count,
            "mined_kept_frac": mined_kept_frac,
        },
        "diagnostics": diagnostics,
        "active_covering_test_examples": covering_audit,
        "sweep_linear_abs": sweep_linear_abs,
        "sweep_linear_pos": sweep_linear_pos,
        "sweep_boolean_or": sweep_boolean_or,
    }
