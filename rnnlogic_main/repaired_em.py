import copy
import math
import re
import sys
import time
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from scipy import sparse
from torch.utils.data import DataLoader

REPO_DIR = Path("/kaggle/working/RNNLogic")
if str(REPO_DIR / "src") not in sys.path:
    sys.path.insert(0, str(REPO_DIR / "src"))

import data as rl_data
import generators as rl_gen
import predictors as rl_pred
import trainer as rl_trainer

FLOAT32_EXACT_INT_LIMIT = 16_000_000.0  # Safe guard below 2^24 = 16,777,216 (M6)


class FastGraphCache:
    """GPU-resident CSR adjacency matrices + trie prefix-sharing grounder (100% exact).

    Upgrades in v2:
      - Frees non-leaf trie nodes immediately after their last child step (C2 memory guard).
      - Zero-sync GPU max_path_count tracker checked against 2^24 float32 ceiling (M6 guard).
    """

    def __init__(self, graph, device: torch.device):
        self.graph = graph
        self.device = device
        self.N = graph.entity_size
        self.R = graph.relation_size
        self.adj_csr = []
        self.node_in = []
        self.node_out = []
        self._max_val_gpu = torch.zeros((), dtype=torch.float32, device=device)

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*Sparse.*")
            for r in range(self.R):
                adj = graph.relation2adjacency[r][0]
                if adj.numel() == 0 or adj.size(1) == 0:
                    self.adj_csr.append(None)
                    self.node_in.append(torch.empty(0, dtype=torch.long, device=device))
                    self.node_out.append(torch.empty(0, dtype=torch.long, device=device))
                else:
                    n_out = adj[0].to(device=device, dtype=torch.long)
                    n_in = adj[1].to(device=device, dtype=torch.long)
                    self.node_out.append(n_out)
                    self.node_in.append(n_in)
                    idx = torch.stack([n_out, n_in], dim=0)
                    val = torch.ones(n_out.size(0), dtype=torch.float32, device=device)
                    coo = torch.sparse_coo_tensor(
                        idx, val, size=(self.N, self.N), device=device
                    ).coalesce()
                    self.adj_csr.append(coo.to_sparse_csr())

    def reset_max_path_count(self) -> None:
        self._max_val_gpu.zero_()

    def check_float32_exactness(self, context: str = "") -> float:
        max_val = float(self._max_val_gpu.item())
        if max_val >= FLOAT32_EXACT_INT_LIMIT:
            raise RuntimeError(
                f"M6 FLOAT32 CEILING BREACH ({context}): max_path_count={max_val:.1f} >= "
                f"{FLOAT32_EXACT_INT_LIMIT:.0f}. Switch FastGraphCache to float64 for this split."
            )
        return max_val

    @torch.no_grad()
    def propagate(self, x: torch.Tensor, rel: int, edges_to_remove=None) -> torch.Tensor:
        A = self.adj_csr[rel]
        if A is None:
            return torch.zeros_like(x)
        out = torch.sparse.mm(A, x)
        if out.numel() > 0:
            torch.maximum(self._max_val_gpu, out.max(), out=self._max_val_gpu)
        if edges_to_remove is not None:
            u = self.node_in[rel][edges_to_remove]
            v = self.node_out[rel][edges_to_remove]
            b_idx = torch.arange(x.size(1), device=x.device)
            out[v, b_idx] -= x[u, b_idx]
        return out

    def build_trie_plans(self, relation2rules):
        plans = []
        for r in range(self.R):
            cand = relation2rules[r]
            if not cand:
                plans.append(None)
                continue
            prefix2nid = {(): 0}
            steps = []
            # Build trie steps in DFS lexicographic prefix order so free_parent_after
            # keeps at most O(max_len) non-leaf tensors live at once while preserving
            # original rule_nids / rule_indices ordering.
            sorted_bodies = sorted({tuple(int(s) for s in r_body) for _, (_, r_body) in cand})
            for r_body_t in sorted_bodies:
                cur = ()
                parent_nid = 0
                for step_r in r_body_t:
                    nxt = cur + (step_r,)
                    if nxt not in prefix2nid:
                        child_nid = len(prefix2nid)
                        prefix2nid[nxt] = child_nid
                        steps.append((parent_nid, step_r, child_nid))
                    parent_nid = prefix2nid[nxt]
                    cur = nxt

            rule_nids = [prefix2nid[tuple(int(s) for s in r_body)] for _, (_, r_body) in cand]
            rule_indices = [int(idx) for idx, _ in cand]

            rule_nid_set = set(rule_nids)
            last_parent_step: Dict[int, int] = {}
            for s_idx, (parent_nid, _, _) in enumerate(steps):
                last_parent_step[parent_nid] = s_idx
            free_parent_after = [
                (s_idx == last_parent_step[parent_nid]) and (parent_nid not in rule_nid_set)
                for s_idx, (parent_nid, _, _) in enumerate(steps)
            ]

            plans.append({
                "steps": steps,
                "free_parent_after": free_parent_after,
                "rule_nids": rule_nids,
                "rule_indices": torch.tensor(rule_indices, dtype=torch.long, device=self.device),
                "num_nodes": len(prefix2nid),
            })
        return plans

    @torch.no_grad()
    def eval_trie(self, all_h: torch.Tensor, query_r: int, plan: dict, edges_to_remove=None):
        B = all_h.size(0)
        x0 = torch.zeros((self.N, B), dtype=torch.float32, device=self.device)
        x0[all_h, torch.arange(B, device=self.device)] = 1.0
        nodes: List[Optional[torch.Tensor]] = [None] * plan["num_nodes"]
        nodes[0] = x0
        for (parent_nid, step_r, child_nid), free_p in zip(plan["steps"], plan["free_parent_after"]):
            rem = edges_to_remove if (edges_to_remove is not None and step_r == query_r) else None
            nodes[child_nid] = self.propagate(nodes[parent_nid], step_r, rem)
            if free_p:
                nodes[parent_nid] = None
        return nodes


class FastPredictor(rl_pred.Predictor):
    """Drop-in Predictor subclass using GPU trie grounding + chunked cuBLAS matmul."""

    def __init__(
        self,
        graph,
        entity_feature: str = "none",
        graph_cache: Optional[FastGraphCache] = None,
        chunk_size: int = 128,
    ):
        super().__init__(graph, entity_feature=entity_feature)
        self._graph_cache = graph_cache
        self._chunk_size = chunk_size
        self._trie_plans = None

    def set_rules(self, input):
        super().set_rules(input)
        if self._graph_cache is not None:
            self._trie_plans = self._graph_cache.build_trie_plans(self.relation2rules)

    def forward(self, all_h, all_r, edges_to_remove):
        if self._graph_cache is None or self._trie_plans is None:
            return super().forward(all_h, all_r, edges_to_remove)

        query_r = int(all_r[0].item())
        if not bool((all_r == query_r).all().item()):
            raise ValueError("FastPredictor.forward expects homogeneous query relation per batch")

        device = all_r.device
        B = all_r.size(0)
        N = self.num_entities
        plan = self._trie_plans[query_r]

        if plan is None:
            mask = torch.zeros(B, N, device=device)
            if self.entity_feature == "bias":
                return mask + self.bias.unsqueeze(0), (1 - mask).bool()
            return torch.full_like(mask, float("-inf")), mask.bool()

        nodes = self._graph_cache.eval_trie(all_h, query_r, plan, edges_to_remove)
        rule_nids = plan["rule_nids"]
        rule_indices = plan["rule_indices"]
        num_r = len(rule_nids)

        score_T = torch.zeros(N, B, dtype=torch.float32, device=device)
        mask_T = torch.zeros(N, B, dtype=torch.float32, device=device)

        for s in range(0, num_r, self._chunk_size):
            e = min(s + self._chunk_size, num_r)
            X_chunk = torch.stack([nodes[nid] for nid in rule_nids[s:e]], dim=0)
            w_chunk = self.rule_weights[rule_indices[s:e]]
            score_T = score_T + torch.matmul(w_chunk, X_chunk.view(e - s, -1)).view(N, B)
            with torch.no_grad():
                mask_T.add_(X_chunk.sum(dim=0))

        del nodes
        score = score_T.transpose(0, 1).contiguous()
        mask = mask_T.transpose(0, 1).contiguous()

        if mask.sum().item() == 0:
            if self.entity_feature == "bias":
                return mask + self.bias.unsqueeze(0), (1 - mask).bool()
            return torch.full_like(mask, float("-inf")), mask.bool()

        if self.entity_feature == "bias":
            score = score + self.bias.unsqueeze(0)
            mask = torch.ones_like(mask).bool()
        else:
            mask = (mask != 0)
            score = score.masked_fill(~mask, float("-inf"))
        return score, mask


def load_base_cfg() -> dict:
    cfg_path = REPO_DIR / "config" / "wn18rr.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_mined_rules(rule_file: Path, num_dir_rel: int) -> List[Tuple[int, Tuple[int, ...]]]:
    """Parse mined rules with C1 identity-rule ban and robust trailing-float stripping."""
    seen = set()
    rules: List[Tuple[int, Tuple[int, ...]]] = []

    for ln in rule_file.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        toks = re.split(r"\s+", ln)
        if len(toks) < 2:
            continue
        # Strip trailing float score (e.g. %.16lf from C++ miner or Laplace-PCA score).
        # Check len(toks) >= 2 so empty-body self-loop lines emitted by C++ miner
        # (e.g. "5 0.0000000000000000") are stripped cleanly instead of crashing int().
        if len(toks) >= 2 and not toks[-1].lstrip("-").isdigit():
            toks = toks[:-1]
        if len(toks) < 2:
            continue
        ints = [int(x) for x in toks]
        h_r = ints[0]
        body = tuple(ints[1:])
        if len(body) == 0 or not (0 <= h_r < num_dir_rel):
            continue
        if any(b < 0 or b >= num_dir_rel for b in body):
            continue
        # C1 defense-in-depth: forbid trivial length-1 identity rule (h_r, (h_r,))
        if body == (h_r,):
            continue
        key = (h_r, body)
        if key not in seen:
            seen.add(key)
            rules.append(key)
    return rules


def _build_train_csr_and_pairs(graph):
    num_dir_rel = graph.relation_size
    num_fwd_rel = num_dir_rel // 2
    num_ent = graph.entity_size

    rows_by_rel = [[] for _ in range(num_dir_rel)]
    cols_by_rel = [[] for _ in range(num_dir_rel)]
    pairs_by_rel: Dict[int, set] = defaultdict(set)

    has_inv = any(int(f[1]) >= num_fwd_rel for f in graph.train_facts)
    for fact in graph.train_facts:
        h, r, t = int(fact[0]), int(fact[1]), int(fact[2])
        rows_by_rel[r].append(h)
        cols_by_rel[r].append(t)
        pairs_by_rel[r].add((h, t))
        if not has_inv and r < num_fwd_rel:
            r_inv = r + num_fwd_rel
            rows_by_rel[r_inv].append(t)
            cols_by_rel[r_inv].append(h)
            pairs_by_rel[r_inv].add((t, h))

    adj: List[sparse.csr_matrix] = []
    for r in range(num_dir_rel):
        if rows_by_rel[r]:
            data = np.ones(len(rows_by_rel[r]), dtype=np.float64)
            mat = sparse.csr_matrix(
                (data, (rows_by_rel[r], cols_by_rel[r])),
                shape=(num_ent, num_ent),
                dtype=np.float64,
            )
            mat.sum_duplicates()
            mat.data[:] = 1.0
        else:
            mat = sparse.csr_matrix((num_ent, num_ent), dtype=np.float64)
        adj.append(mat)
    return adj, pairs_by_rel


def cap_mined_rules_train_only(
    graph,
    raw_rules: List[Tuple[int, Tuple[int, ...]]],
    max_rules_per_rel: int = 100,
    laplace_alpha: float = 5.0,
) -> Tuple[List[Tuple[int, Tuple[int, ...], float]], Dict]:
    """Option-A deterministic train-only top-M capping on T.txt (exact leave-one-edge-out).

    Ranks each candidate rule per directed relation strictly on T.txt by:
      1. Laplace-smoothed PCA confidence: supp_excl / (pca_denom + laplace_alpha)
      2. Leave-one-edge-out closed-path support: supp_excl
      3. Shorter body length: len(body)
      4. Lexicographic body tuple: body
    Bans (h_r, (h_r,)) and any rule with supp_excl == 0.
    """
    t0 = time.time()
    num_dir_rel = graph.relation_size
    num_fwd_rel = num_dir_rel // 2
    adj, pairs_by_rel = _build_train_csr_and_pairs(graph)
    adj_T = [A.T.tocsr() for A in adj]
    diag_1 = [np.asarray(A.diagonal(), dtype=np.float64) for A in adj]
    diag_2_cache: Dict[Tuple[int, int], np.ndarray] = {}

    def _get_diag2(r1: int, r2: int) -> np.ndarray:
        k = (r1, r2)
        arr = diag_2_cache.get(k)
        if arr is None:
            arr = np.asarray(adj[r1].multiply(adj_T[r2]).sum(axis=1), dtype=np.float64).ravel()
            diag_2_cache[k] = arr
        return arr

    rules_by_rel: Dict[int, List[Tuple[int, ...]]] = defaultdict(list)
    for h_r, body in raw_rules:
        if len(body) == 0 or body == (h_r,):
            continue
        rules_by_rel[h_r].append(body)

    capped: List[Tuple[int, Tuple[int, ...], float]] = []
    per_rel_raw_counts = []
    per_rel_kept_counts = []
    dropped_zero_excl = 0

    for h_r in range(num_dir_rel):
        bodies = rules_by_rel.get(h_r, [])
        per_rel_raw_counts.append(len(bodies))
        pairs = sorted(pairs_by_rel.get(h_r, ()))
        if not bodies or not pairs:
            per_rel_kept_counts.append(0)
            continue

        uniq_h = sorted({h for h, _ in pairs})
        h_to_row = {h: i for i, h in enumerate(uniq_h)}
        uniq_h_arr = np.asarray(uniq_h, dtype=np.int64)
        pair_rows = np.asarray([h_to_row[h] for h, _ in pairs], dtype=np.int64)
        pair_h = np.asarray([h for h, _ in pairs], dtype=np.int64)
        pair_t = np.asarray([t for _, t in pairs], dtype=np.int64)
        eq_ht = (pair_h == pair_t)

        # Prefix sort for O(1)-memory streaming over even 6k+ rules/relation
        bodies_sorted = sorted(
            set(bodies),
            key=lambda b: (b[0], b[1] if len(b) >= 2 else -1, len(b), b),
        )
        cur_b0: Optional[int] = None
        cur_m1: Optional[sparse.csr_matrix] = None
        cur_b01: Optional[Tuple[int, int]] = None
        cur_m2: Optional[sparse.csr_matrix] = None

        scored = []
        for body in bodies_sorted:
            L = len(body)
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
                dropped_zero_excl += 1
                continue

            raw_cnt = np.asarray(M[pair_rows, pair_t], dtype=np.float64).ravel()
            self_cnt = np.zeros_like(raw_cnt)

            # Exact leave-one-edge-out path subtraction when head relation appears in body
            if h_r in body:
                if L == 2:
                    b0_, b1_ = body
                    if b0_ == h_r:
                        self_cnt += diag_1[b1_][pair_t]
                    if b1_ == h_r:
                        self_cnt += diag_1[b0_][pair_h]
                    if b0_ == h_r and b1_ == h_r and np.any(eq_ht):
                        self_cnt[eq_ht] -= 1.0
                elif L == 3:
                    b0_, b1_, b2_ = body
                    if b0_ == h_r:
                        self_cnt += _get_diag2(b1_, b2_)[pair_t]
                    if b1_ == h_r:
                        self_cnt += diag_1[b0_][pair_h] * diag_1[b2_][pair_t]
                    if b2_ == h_r:
                        self_cnt += _get_diag2(b0_, b1_)[pair_h]
                    if b0_ == h_r and b2_ == h_r:
                        c13 = np.asarray(adj[b1_][pair_t, pair_h], dtype=np.float64).ravel()
                        self_cnt -= c13
                    if b0_ == h_r and b1_ == h_r and np.any(eq_ht):
                        self_cnt[eq_ht] -= diag_1[b2_][pair_t[eq_ht]]
                    if b1_ == h_r and b2_ == h_r and np.any(eq_ht):
                        self_cnt[eq_ht] -= diag_1[b0_][pair_h[eq_ht]]
                    if b0_ == h_r and b1_ == h_r and b2_ == h_r and np.any(eq_ht):
                        self_cnt[eq_ht] += 1.0
                elif L > 3:
                    raise NotImplementedError(
                        f"Exact leave-one-edge-out self_cnt not implemented for L={L} when h_r in body"
                    )
                self_cnt = np.clip(self_cnt, 0.0, raw_cnt)

            excl_cnt = raw_cnt - self_cnt
            supp_excl = int(np.count_nonzero(excl_cnt > 0.5))
            if supp_excl == 0:
                dropped_zero_excl += 1
                continue

            only_via_self = int(np.count_nonzero((raw_cnt > 0.5) & (excl_cnt <= 0.5)))
            pca_denom = max(supp_excl, int(M.nnz) - only_via_self)
            smooth_pca = float(supp_excl) / (float(pca_denom) + float(laplace_alpha))
            scored.append((body, smooth_pca, supp_excl))

        scored.sort(key=lambda x: (-x[1], -x[2], len(x[0]), x[0]))
        kept_rel = scored[:max_rules_per_rel] if max_rules_per_rel > 0 else scored
        per_rel_kept_counts.append(len(kept_rel))
        for body, score_val, _ in kept_rel:
            capped.append((h_r, body, score_val))

    stats = {
        "max_rules_per_rel": int(max_rules_per_rel),
        "laplace_alpha": float(laplace_alpha),
        "raw_total_rules": len(raw_rules),
        "capped_total_rules": len(capped),
        "capped_fwd_rules": sum(1 for h_r, _, _ in capped if h_r < num_fwd_rel),
        "dropped_zero_excl": int(dropped_zero_excl),
        "raw_per_rel_max": max(per_rel_raw_counts) if per_rel_raw_counts else 0,
        "kept_per_rel_max": max(per_rel_kept_counts) if per_rel_kept_counts else 0,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    return capped, stats


def filter_rules_grounded_on_T(
    graph,
    rules: List[Tuple[int, Tuple[int, ...]]],
) -> Tuple[List[Tuple[int, Tuple[int, ...]]], Dict[str, int]]:
    """Filter candidate rules to those with >=1 grounding on T (O(1)-memory prefix streaming + C1 ban)."""
    num_dir_rel = graph.relation_size
    num_fwd_rel = num_dir_rel // 2
    adj, pairs_by_rel = _build_train_csr_and_pairs(graph)

    rules_by_rel: Dict[int, List[Tuple[int, ...]]] = defaultdict(list)
    for h_r, body in rules:
        # C1 defense-in-depth
        if len(body) == 0 or body == (h_r,):
            continue
        rules_by_rel[h_r].append(body)

    kept: List[Tuple[int, Tuple[int, ...]]] = []
    for h_r, bodies in rules_by_rel.items():
        q_heads = sorted({h for h, _ in pairs_by_rel.get(h_r, ())})
        if not q_heads:
            continue
        q_heads_arr = np.asarray(q_heads, dtype=np.int64)
        bodies_sorted = sorted(
            set(bodies),
            key=lambda b: (b[0], b[1] if len(b) >= 2 else -1, len(b), b),
        )
        cur_b0: Optional[int] = None
        cur_m1: Optional[sparse.csr_matrix] = None
        cur_b01: Optional[Tuple[int, int]] = None
        cur_m2: Optional[sparse.csr_matrix] = None

        for body in bodies_sorted:
            L = len(body)
            b0 = body[0]
            if b0 != cur_b0:
                cur_b0 = b0
                cur_m1 = adj[b0][q_heads_arr, :]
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

            if M.nnz > 0:
                kept.append((h_r, body))

    stats = {
        "raw_total_rules": len(rules),
        "grounded_total_rules": len(kept),
        "dropped_ungrounded_rules": len(rules) - len(kept),
        "grounded_fwd_rules": sum(1 for h_r, _ in kept if h_r < num_fwd_rel),
    }
    return kept, stats


def build_generator(graph, base_cfg: dict, device: torch.device):
    gcfg = base_cfg["generator"]["model"]
    return rl_gen.Generator(
        graph=graph,
        num_layers=int(gcfg["num_layers"]),
        embedding_dim=int(gcfg["embedding_dim"]),
        hidden_dim=int(gcfg["hidden_dim"]),
    ).to(device)


def set_predictor_rules_and_move(predictor, rules: List[Tuple[int, Tuple[int, ...]]], device: torch.device):
    flat_rules = [[int(h_r)] + [int(b) for b in body] for h_r, body in rules]
    predictor.set_rules(flat_rules)
    predictor.to(device)


def extract_predictor_forward_weights(
    predictor,
    rules: List[Tuple[int, Tuple[int, ...]]],
    num_fwd_rel: int,
) -> List[Tuple[int, Tuple[int, ...], float]]:
    w = predictor.rule_weights.detach().cpu().view(-1)
    assert w.numel() == len(rules), f"Weight length ({w.numel()}) != rule count ({len(rules)})"
    return [
        (int(h_r), tuple(body), float(w[idx].item()))
        for idx, (h_r, body) in enumerate(rules)
        if h_r < num_fwd_rel
    ]


def train_predictor_best_valid(
    graph,
    rules: List[Tuple[int, Tuple[int, ...]]],
    base_cfg: dict,
    device: torch.device,
    epochs: int = 5,
    eval_valid: bool = True,
    graph_cache: Optional[FastGraphCache] = None,
    log_prefix: str = "Pred",
) -> Tuple[object, List[Tuple[int, Tuple[int, ...], float]], Dict]:
    num_fwd_rel = graph.relation_size // 2
    batch_size = int(base_cfg["data"]["batch_size"])
    opt_cfg = base_cfg["predictor"]["optimizer"]
    tr_cfg = base_cfg["predictor"]["train"]
    expectation = bool(base_cfg["predictor"]["eval"]["expectation"])

    if graph_cache is None and device.type == "cuda":
        graph_cache = FastGraphCache(graph, device)
    if graph_cache is not None:
        graph_cache.reset_max_path_count()

    predictor = FastPredictor(graph, entity_feature="none", graph_cache=graph_cache)
    set_predictor_rules_and_move(predictor, rules, device)

    optimizer = torch.optim.Adam(
        predictor.parameters(),
        lr=float(opt_cfg["lr"]),
        weight_decay=float(opt_cfg["weight_decay"]),
    )

    train_set = rl_data.TrainDataset(graph, batch_size)
    valid_set = rl_data.ValidDataset(graph, batch_size)
    # Dynamic GPU index (minor audit fix)
    gpus = [device.index if device.index is not None else 0] if device.type == "cuda" else None

    trainer_pred = rl_trainer.TrainerPredictor(
        model=predictor,
        train_set=train_set,
        valid_set=valid_set,
        test_set=valid_set,
        optimizer=optimizer,
        scheduler=None,
        gpus=gpus,
        num_worker=0,
    )

    best_mrr = -1.0
    best_epoch = 0
    best_state = copy.deepcopy(predictor.state_dict())
    epoch_mrrs = []

    bpe = int(tr_cfg["batch_per_epoch"])
    smoothing = float(tr_cfg["smoothing"])
    max_path_seen = 0.0

    for ep in range(1, epochs + 1):
        t_ep = time.time()
        trainer_pred.train(batch_per_epoch=bpe, smoothing=smoothing, print_every=10**9)
        if graph_cache is not None:
            max_path_seen = max(max_path_seen, graph_cache.check_float32_exactness(f"{log_prefix}_ep{ep}_train"))
        if eval_valid:
            mrr = float(trainer_pred.evaluate("valid", expectation=expectation))
            if graph_cache is not None:
                max_path_seen = max(max_path_seen, graph_cache.check_float32_exactness(f"{log_prefix}_ep{ep}_valid"))
            epoch_mrrs.append(round(mrr, 6))
            if mrr > best_mrr:
                best_mrr = mrr
                best_epoch = ep
                best_state = copy.deepcopy(predictor.state_dict())
            print(
                f"  [{log_prefix} ep {ep}/{epochs}] {time.time() - t_ep:.1f}s | val_MRR={mrr:.4f} (best={best_mrr:.4f})",
                flush=True,
            )
        else:
            best_epoch = ep
            print(f"  [{log_prefix} ep {ep}/{epochs}] {time.time() - t_ep:.1f}s", flush=True)

    if eval_valid:
        predictor.load_state_dict(best_state)
    fwd_weighted = extract_predictor_forward_weights(predictor, rules, num_fwd_rel)
    info = {
        "best_valid_mrr": round(best_mrr, 6) if eval_valid else None,
        "best_epoch": best_epoch,
        "epoch_valid_mrrs": epoch_mrrs,
        "max_path_count_seen": round(max_path_seen, 1),
    }
    return predictor, fwd_weighted, info


@torch.no_grad()
def extract_adaptive_beam_rules(
    generator,
    num_dir_rel: int,
    mined_counts_by_rel: Dict[int, int],
    b_min: int = 20,
    b_max: int = 150,
    max_len: int = 3,
    fixed_width: Optional[int] = None,
    device: torch.device = torch.device("cuda"),
) -> Tuple[List[Tuple[int, Tuple[int, ...]]], Dict[Tuple[int, Tuple[int, ...]], float]]:
    """Dataset-agnostic adaptive beam search (M1 fix) with C1 identity-rule ban."""
    generator.eval()
    ending_idx = int(generator.ending_idx)

    all_rules: List[Tuple[int, Tuple[int, ...]]] = []
    log_prior_map: Dict[Tuple[int, Tuple[int, ...]], float] = {}

    for h_r in range(num_dir_rel):
        m_r = int(mined_counts_by_rel.get(h_r, 0))
        if m_r == 0:
            # M1 fix: never allocate beam budget to relations with 0 mined/training rules
            continue
        if fixed_width is not None:
            beam_w = int(fixed_width)
        else:
            beam_w = min(int(b_max), max(int(b_min), int(math.ceil(1.5 * m_r))))
        if beam_w <= 0:
            continue

        rel_tensor = torch.tensor([h_r], dtype=torch.long, device=device)
        init_in = torch.tensor([[h_r]], dtype=torch.long, device=device)
        logits0, h0 = generator(init_in, rel_tensor, None)
        lp0 = F.log_softmax(logits0[:, -1, :], dim=-1)[0]

        k0 = min(beam_w, num_dir_rel)
        top_scores, top_toks = torch.topk(lp0[:num_dir_rel], k=k0)

        active_seqs = top_toks.unsqueeze(1)
        active_scores = top_scores
        active_hidden = tuple(x.repeat(1, k0, 1).contiguous() for x in h0)

        finished: Dict[Tuple[int, ...], float] = {}

        for step in range(1, max_len + 1):
            cur_k = active_seqs.size(0)
            if cur_k == 0:
                break
            rel_rep = rel_tensor.expand(cur_k)
            last_tok = active_seqs[:, -1:]
            logits, next_hidden = generator(last_tok, rel_rep, active_hidden)
            lp = F.log_softmax(logits[:, -1, :], dim=-1)

            end_scores = active_scores + lp[:, ending_idx]
            seqs_cpu = active_seqs.detach().cpu().tolist()
            end_cpu = end_scores.detach().cpu().tolist()
            for seq_list, sc in zip(seqs_cpu, end_cpu):
                body = tuple(int(x) for x in seq_list)
                # C1 FIX: forbid terminating trivial identity rule (h_r, (h_r,)) at length 1,
                # while keeping active_seqs=[h_r] alive for length-2/3 expansions.
                if body == (h_r,):
                    continue
                prev = finished.get(body)
                if prev is None or sc > prev:
                    finished[body] = float(sc)

            if step == max_len:
                break

            cand_scores = active_scores.unsqueeze(1) + lp[:, :num_dir_rel]
            flat_scores = cand_scores.view(-1)
            k_next = min(beam_w, flat_scores.numel())
            top_sc, top_flat = torch.topk(flat_scores, k=k_next)
            parent_idx = top_flat // num_dir_rel
            tok_idx = top_flat % num_dir_rel

            active_seqs = torch.cat([active_seqs[parent_idx], tok_idx.unsqueeze(1)], dim=1)
            active_scores = top_sc
            active_hidden = tuple(x[:, parent_idx, :].contiguous() for x in next_hidden)

        ranked = sorted(finished.items(), key=lambda kv: (-kv[1], len(kv[0]), kv[0]))[:beam_w]
        for body, lp_val in ranked:
            key = (h_r, body)
            all_rules.append(key)
            log_prior_map[key] = lp_val

    return all_rules, log_prior_map


@torch.no_grad()
def compute_repaired_e_step_weights(
    predictor,
    graph,
    rules: List[Tuple[int, Tuple[int, ...]]],
    log_prior_map: Dict[Tuple[int, Tuple[int, ...]], float],
    batch_size: int,
    prior_weight: float = 0.001,
    device: torch.device = torch.device("cuda"),
    chunk_size: int = 128,
) -> Tuple[torch.Tensor, Dict]:
    predictor.eval()
    num_rules = len(rules)
    log_prior_all = torch.tensor(
        [log_prior_map.get(r, -20.0) for r in rules],
        dtype=torch.float32,
        device=device,
    )
    post_accum = torch.zeros(num_rules, dtype=torch.float64, device=device)

    train_set = rl_data.TrainDataset(graph, batch_size)
    loader = DataLoader(train_set, batch_size=1, shuffle=False, num_workers=0)

    cache = getattr(predictor, "_graph_cache", None)
    plans = getattr(predictor, "_trie_plans", None)
    use_fast = (cache is not None) and (plans is not None)
    if cache is not None:
        cache.reset_max_path_count()

    total_queries = 0
    alive_queries = 0

    for batch in loader:
        all_h, all_r, all_t, target, edges_to_remove = batch
        all_h = all_h.squeeze(0).to(device)
        all_r = all_r.squeeze(0).to(device)
        all_t = all_t.squeeze(0).to(device)
        if isinstance(edges_to_remove, torch.Tensor):
            edges_to_remove = edges_to_remove.squeeze(0).to(device)

        query_r = int(all_r[0].item())
        if not bool((all_r == query_r).all().item()):
            raise ValueError("compute_repaired_e_step_weights expects homogeneous query relation per batch")
        B = all_r.size(0)

        if use_fast:
            plan = plans[query_r]
            if plan is None:
                total_queries += int(B)
                continue

            nodes = cache.eval_trie(all_h, query_r, plan, edges_to_remove)
            rule_nids = plan["rule_nids"]
            idx_long = plan["rule_indices"]
            num_r = len(rule_nids)
            N = predictor.num_entities
            b_idx = torch.arange(B, device=device)

            mask_T = torch.zeros((N, B), dtype=torch.float32, device=device)
            for nid in rule_nids:
                mask_T.add_(nodes[nid])

            neg_index_T = (mask_T != 0).float()
            neg_denom = torch.clamp(neg_index_T.sum(dim=0), min=1.0)

            H_chunks = []
            fired_chunks = []
            for s in range(0, num_r, chunk_size):
                e = min(s + chunk_size, num_r)
                X_chunk = torch.stack([nodes[nid] for nid in rule_nids[s:e]], dim=0)
                w_chunk = predictor.rule_weights[idx_long[s:e]].view(-1, 1)
                fired_c = (X_chunk.sum(dim=1) > 0).transpose(0, 1)
                pos_raw = X_chunk[:, all_t, b_idx]
                neg_raw = torch.einsum("cnb,nb->cb", X_chunk, neg_index_T)
                H_c = (w_chunk * (pos_raw - neg_raw / neg_denom.unsqueeze(0))).transpose(0, 1)
                H_chunks.append(H_c)
                fired_chunks.append(fired_c)

            del nodes
            H_score = torch.cat(H_chunks, dim=-1).float()
            fired_mask = torch.cat(fired_chunks, dim=-1).bool()
        else:
            cand_list = predictor.relation2rules[query_r]
            if not cand_list:
                total_queries += int(B)
                continue

            rule_scores = []
            rule_fired = []
            rule_indices = []
            mask = torch.zeros(B, predictor.num_entities, device=device)

            for idx, (r_head, r_body) in cand_list:
                x = predictor.graph.grounding(all_h, r_head, r_body, edges_to_remove)
                fired_j = (x.sum(dim=1) > 0)
                score_j = x * predictor.rule_weights[idx]
                mask += x
                rule_scores.append(score_j)
                rule_fired.append(fired_j.unsqueeze(-1))
                rule_indices.append(idx)

            idx_long = torch.tensor(rule_indices, dtype=torch.long, device=device)
            pos_index = F.one_hot(all_t, predictor.num_entities).bool()
            neg_index = (mask != 0)
            pos_denom = torch.clamp(pos_index.sum(1), min=1)
            neg_denom = torch.clamp(neg_index.sum(1), min=1)

            H_cols = []
            for score_j in rule_scores:
                pos_score = (score_j * pos_index).sum(1) / pos_denom
                neg_score = (score_j * neg_index).sum(1) / neg_denom
                H_cols.append((pos_score - neg_score).unsqueeze(-1))

            H_score = torch.cat(H_cols, dim=-1).float()
            fired_mask = torch.cat(rule_fired, dim=-1).bool()

        log_prior = log_prior_all[idx_long]

        # Repaired inside-softmax posterior + empty-query guard
        z = (H_score + prior_weight * log_prior.unsqueeze(0)).masked_fill(~fired_mask, float("-inf"))
        alive = fired_mask.any(dim=-1, keepdim=True)
        z_safe = torch.where(alive, z, torch.zeros_like(z))
        q = torch.softmax(z_safe, dim=-1) * alive.to(z.dtype)

        total_queries += int(alive.numel())
        alive_queries += int(alive.sum().item())

        post_accum.index_add_(0, idx_long, q.sum(dim=0).double())

    max_path_seen = cache.check_float32_exactness("E-step") if cache is not None else 0.0

    weights = torch.clamp(post_accum, min=0.0).float()
    neg_weight_frac = float((weights < 0).float().mean().item())
    assert neg_weight_frac == 0.0, f"SANITY ASSERTION FAILED: neg_weight_frac={neg_weight_frac}"

    pos_mask = weights > 0
    if pos_mask.any():
        weights[pos_mask] = weights[pos_mask] / weights[pos_mask].mean()

    diag = {
        "neg_weight_frac": neg_weight_frac,
        "alive_query_frac": round(alive_queries / max(total_queries, 1), 6),
        "pos_weight_rule_count": int(pos_mask.sum().item()),
        "pos_weight_rule_frac": round(float(pos_mask.float().mean().item()), 6),
        "mean_pos_weight": round(float(weights[pos_mask].mean().item()), 6) if pos_mask.any() else 0.0,
        "max_path_count_seen": round(max_path_seen, 1),
    }
    return weights.detach().cpu(), diag


def m_step_update_generator(
    generator,
    optimizer,
    rules: List[Tuple[int, Tuple[int, ...]]],
    weights: torch.Tensor,
    num_iters: int,
    batch_size: int,
    device: torch.device,
) -> Dict:
    generator.train()
    ending_idx = int(generator.ending_idx)
    padding_idx = int(generator.padding_idx)

    pos_indices = torch.nonzero(weights > 0, as_tuple=False).view(-1).tolist()
    if not pos_indices:
        raise RuntimeError("No positive-weight rules available for M-step!")

    pos_rules = [rules[i] for i in pos_indices]
    pos_weights = weights[pos_indices].numpy().astype(np.float32)

    max_body_len = max(len(body) for _, body in pos_rules)
    seq_len = max_body_len + 1

    N = len(pos_rules)
    inputs_arr = np.full((N, seq_len), padding_idx, dtype=np.int64)
    target_arr = np.full((N, seq_len), padding_idx, dtype=np.int64)
    mask_arr = np.zeros((N, seq_len), dtype=bool)

    for i, (h_r, body) in enumerate(pos_rules):
        L = len(body)
        inputs_arr[i, 0] = h_r
        for t in range(L):
            inputs_arr[i, t + 1] = body[t]
            target_arr[i, t] = body[t]
            mask_arr[i, t] = True
        target_arr[i, L] = ending_idx
        mask_arr[i, L] = True

    neg_denom_batches = 0
    total_batches = 0
    losses = []

    bs = min(batch_size, N)
    for _ in range(num_iters):
        idx = torch.randint(0, N, (bs,)).numpy()
        inp = torch.from_numpy(inputs_arr[idx]).to(device)
        tgt = torch.from_numpy(target_arr[idx]).to(device)
        msk = torch.from_numpy(mask_arr[idx]).to(device)
        w = torch.from_numpy(pos_weights[idx]).to(device)

        total_batches += 1
        if float(w.sum().item()) <= 0.0:
            neg_denom_batches += 1

        optimizer.zero_grad()
        loss = generator.loss(inp, tgt, msk, w, None)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(generator.parameters(), max_norm=5.0)
        optimizer.step()
        losses.append(float(loss.item()))

    neg_denom_frac = neg_denom_batches / max(total_batches, 1)
    assert neg_denom_frac == 0.0, f"SANITY ASSERTION FAILED: neg_denom_batch_frac={neg_denom_frac}"
    return {
        "m_step_mean_loss": round(float(np.mean(losses)), 6),
        "neg_denom_batch_frac": neg_denom_frac,
        "m_step_batches": total_batches,
    }


def run_repaired_em_arm(
    graph,
    mined_rules: List[Tuple[int, Tuple[int, ...]]],
    split_name: str,
    base_cfg: dict,
    device: torch.device,
    num_em_iters: int = 5,
    em_lr: float = 1e-3,
    prior_weight: float = 0.001,
    pretrain_iters: int = 10000,
    pretrain_lr: float = 1e-3,
    m_step_iters: int = 100,
    pred_em_epochs: int = 1,
    pred_final_epochs: int = 5,
    b_min: int = 20,
    b_max: int = 150,
    fixed_width: Optional[int] = None,
) -> Tuple[List[Tuple[int, Tuple[int, ...], float]], Dict]:
    num_dir_rel = graph.relation_size
    graph_cache = FastGraphCache(graph, device) if device.type == "cuda" else None

    mined_counts_by_rel: Dict[int, int] = defaultdict(int)
    for h_r, _ in mined_rules:
        mined_counts_by_rel[h_r] += 1

    generator = build_generator(graph, base_cfg, device)
    gen_bs = int(base_cfg["generator"]["train"]["batch_size"])
    pred_bs = int(base_cfg["data"]["batch_size"])

    t_pre = time.time()
    pre_opt = torch.optim.Adam(generator.parameters(), lr=pretrain_lr)
    uniform_w = torch.ones(len(mined_rules), dtype=torch.float32)
    pre_diag = m_step_update_generator(
        generator, pre_opt, mined_rules, uniform_w,
        num_iters=pretrain_iters, batch_size=gen_bs, device=device,
    )
    print(f"  [Pretrain] {time.time() - t_pre:.1f}s | loss={pre_diag['m_step_mean_loss']:.4f}", flush=True)

    em_opt = torch.optim.Adam(generator.parameters(), lr=em_lr)
    em_history = []

    for it in range(1, num_em_iters + 1):
        t_it = time.time()
        cand_rules, log_prior_map = extract_adaptive_beam_rules(
            generator, num_dir_rel, mined_counts_by_rel,
            b_min=b_min, b_max=b_max, max_len=3, fixed_width=fixed_width, device=device,
        )
        grounded_cands, g_stats = filter_rules_grounded_on_T(graph, cand_rules)

        predictor_it, _, p_info = train_predictor_best_valid(
            graph, grounded_cands, base_cfg, device, epochs=pred_em_epochs,
            eval_valid=(pred_em_epochs > 1), graph_cache=graph_cache,
            log_prefix=f"EM{it}-Pred",
        )

        post_w, e_diag = compute_repaired_e_step_weights(
            predictor_it, graph, grounded_cands, log_prior_map,
            batch_size=pred_bs, prior_weight=prior_weight, device=device,
        )

        m_diag = m_step_update_generator(
            generator, em_opt, grounded_cands, post_w,
            num_iters=m_step_iters, batch_size=gen_bs, device=device,
        )

        em_history.append({
            "iter": it,
            "beam_stats": g_stats,
            "pred_valid_mrr": p_info["best_valid_mrr"],
            "e_step": e_diag,
            "m_step": m_diag,
        })
        mrr_str = f"{p_info['best_valid_mrr']:.4f}" if p_info["best_valid_mrr"] is not None else "skip"
        print(
            f"  [EM {it}/{num_em_iters}] ({time.time() - t_it:.1f}s) raw={g_stats['raw_total_rules']} "
            f"grounded_fwd={g_stats['grounded_fwd_rules']} | "
            f"val_MRR={mrr_str} | alive_q={e_diag['alive_query_frac']:.3f} | "
            f"pos_w={e_diag['pos_weight_rule_count']} | "
            f"neg_w={e_diag['neg_weight_frac']:.1f} neg_den={m_diag['neg_denom_batch_frac']:.1f}",
            flush=True,
        )
        del predictor_it
        if device.type == "cuda":
            torch.cuda.empty_cache()

    final_raw_rules, _ = extract_adaptive_beam_rules(
        generator, num_dir_rel, mined_counts_by_rel,
        b_min=b_min, b_max=b_max, max_len=3, fixed_width=fixed_width, device=device,
    )
    final_grounded_rules, final_beam_stats = filter_rules_grounded_on_T(graph, final_raw_rules)

    final_pred, fwd_weighted, final_pred_info = train_predictor_best_valid(
        graph, final_grounded_rules, base_cfg, device, epochs=pred_final_epochs,
        eval_valid=True, graph_cache=graph_cache, log_prefix="Final-Pred",
    )
    del final_pred

    meta = {
        "b_min": b_min,
        "b_max": b_max,
        "fixed_width": fixed_width,
        "em_lr": em_lr,
        "num_em_iters": num_em_iters,
        "prior_weight": prior_weight,
        "pretrain": pre_diag,
        "em_history": em_history,
        "final_beam_stats": final_beam_stats,
        "final_predictor": final_pred_info,
    }
    return fwd_weighted, meta
