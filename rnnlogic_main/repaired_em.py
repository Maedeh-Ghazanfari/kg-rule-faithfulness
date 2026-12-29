import copy
import math
import re
import sys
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


def load_base_cfg() -> dict:
    cfg_path = REPO_DIR / "config" / "wn18rr.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_bmax_for_split(split_name: str) -> int:
    low = split_name.lower()
    if "wn18rr" in low:
        return 300
    if "nell" in low:
        return 250
    if "fb15k" in low or "fb237" in low:
        return 150
    return 250


def parse_mined_rules(rule_file: Path, num_dir_rel: int) -> List[Tuple[int, Tuple[int, ...]]]:
    seen = set()
    rules: List[Tuple[int, Tuple[int, ...]]] = []

    for ln in rule_file.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        toks = re.split(r"\s+", ln)
        if len(toks) < 2:
            continue
        if not toks[-1].lstrip("-").isdigit():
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
        key = (h_r, body)
        if key not in seen:
            seen.add(key)
            rules.append(key)
    return rules


def filter_rules_grounded_on_T(
    graph,
    rules: List[Tuple[int, Tuple[int, ...]]],
) -> Tuple[List[Tuple[int, Tuple[int, ...]]], Dict[str, int]]:
    num_dir_rel = graph.relation_size
    num_fwd_rel = num_dir_rel // 2
    num_ent = graph.entity_size

    rows_by_rel = [[] for _ in range(num_dir_rel)]
    cols_by_rel = [[] for _ in range(num_dir_rel)]
    heads_by_rel: Dict[int, set] = defaultdict(set)

    has_inv = any(int(f[1]) >= num_fwd_rel for f in graph.train_facts)
    for fact in graph.train_facts:
        h, r, t = int(fact[0]), int(fact[1]), int(fact[2])
        rows_by_rel[r].append(h)
        cols_by_rel[r].append(t)
        heads_by_rel[r].add(h)
        if not has_inv and r < num_fwd_rel:
            r_inv = r + num_fwd_rel
            rows_by_rel[r_inv].append(t)
            cols_by_rel[r_inv].append(h)
            heads_by_rel[r_inv].add(t)

    adj: List[sparse.csr_matrix] = []
    for r in range(num_dir_rel):
        if rows_by_rel[r]:
            data = np.ones(len(rows_by_rel[r]), dtype=np.float32)
            mat = sparse.csr_matrix((data, (rows_by_rel[r], cols_by_rel[r])), shape=(num_ent, num_ent))
            mat.sum_duplicates()
            mat.data[:] = 1.0
        else:
            mat = sparse.csr_matrix((num_ent, num_ent), dtype=np.float32)
        adj.append(mat)

    rules_by_rel: Dict[int, List[Tuple[int, ...]]] = defaultdict(list)
    for h_r, body in rules:
        rules_by_rel[h_r].append(body)

    kept: List[Tuple[int, Tuple[int, ...]]] = []
    for h_r, bodies in rules_by_rel.items():
        q_heads = sorted(heads_by_rel.get(h_r, ()))
        if not q_heads:
            continue
        q_heads_arr = np.asarray(q_heads, dtype=np.int64)
        hop1_cache: Dict[int, sparse.csr_matrix] = {}
        hop2_cache: Dict[Tuple[int, int], sparse.csr_matrix] = {}

        for body in bodies:
            L = len(body)
            if L == 0:
                continue
            b0 = body[0]
            if b0 not in hop1_cache:
                hop1_cache[b0] = adj[b0][q_heads_arr, :]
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
) -> Tuple[object, List[Tuple[int, Tuple[int, ...], float]], Dict]:
    num_fwd_rel = graph.relation_size // 2
    batch_size = int(base_cfg["data"]["batch_size"])
    opt_cfg = base_cfg["predictor"]["optimizer"]
    tr_cfg = base_cfg["predictor"]["train"]
    expectation = bool(base_cfg["predictor"]["eval"]["expectation"])

    predictor = rl_pred.Predictor(graph, entity_feature="none")
    set_predictor_rules_and_move(predictor, rules, device)

    optimizer = torch.optim.Adam(
        predictor.parameters(),
        lr=float(opt_cfg["lr"]),
        weight_decay=float(opt_cfg["weight_decay"]),
    )

    train_set = rl_data.TrainDataset(graph, batch_size)
    valid_set = rl_data.ValidDataset(graph, batch_size)
    gpus = [0] if device.type == "cuda" else None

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

    for ep in range(1, epochs + 1):
        trainer_pred.train(batch_per_epoch=bpe, smoothing=smoothing, print_every=10**9)
        mrr = float(trainer_pred.evaluate("valid", expectation=expectation))
        epoch_mrrs.append(round(mrr, 6))
        if mrr > best_mrr:
            best_mrr = mrr
            best_epoch = ep
            best_state = copy.deepcopy(predictor.state_dict())

    predictor.load_state_dict(best_state)
    fwd_weighted = extract_predictor_forward_weights(predictor, rules, num_fwd_rel)
    info = {
        "best_valid_mrr": round(best_mrr, 6),
        "best_epoch": best_epoch,
        "epoch_valid_mrrs": epoch_mrrs,
    }
    return predictor, fwd_weighted, info


@torch.no_grad()
def extract_adaptive_beam_rules(
    generator,
    num_dir_rel: int,
    mined_counts_by_rel: Dict[int, int],
    b_max: int,
    max_len: int = 3,
    fixed_width: Optional[int] = None,
    device: torch.device = torch.device("cuda"),
) -> Tuple[List[Tuple[int, Tuple[int, ...]]], Dict[Tuple[int, Tuple[int, ...]], float]]:
    generator.eval()
    ending_idx = int(generator.ending_idx)

    all_rules: List[Tuple[int, Tuple[int, ...]]] = []
    log_prior_map: Dict[Tuple[int, Tuple[int, ...]], float] = {}

    for h_r in range(num_dir_rel):
        if fixed_width is not None:
            beam_w = int(fixed_width)
        else:
            m_r = int(mined_counts_by_rel.get(h_r, 0))
            beam_w = min(int(b_max), max(200, int(math.ceil(1.5 * m_r))))

        rel_tensor = torch.tensor([h_r], dtype=torch.long, device=device)
        init_in = torch.tensor([[h_r]], dtype=torch.long, device=device)
        logits0, h0 = generator(init_in, rel_tensor, None)
        lp0 = F.log_softmax(logits0[:, -1, :], dim=-1)[0]

        # Step 0: directed relations 0..(num_dir_rel-1) only; length-0 empty rules banned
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

        ranked = sorted(finished.items(), key=lambda kv: -kv[1])[:beam_w]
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
        cand_list = predictor.relation2rules[query_r]
        if not cand_list:
            total_queries += int(all_r.size(0))
            continue

        B = all_r.size(0)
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

        # Exact Section 5 repaired inside-softmax posterior + empty-query guard
        z = (H_score + prior_weight * log_prior.unsqueeze(0)).masked_fill(~fired_mask, float("-inf"))
        alive = fired_mask.any(dim=-1, keepdim=True)
        z_safe = torch.where(alive, z, torch.zeros_like(z))
        q = torch.softmax(z_safe, dim=-1) * alive.to(z.dtype)

        total_queries += int(alive.numel())
        alive_queries += int(alive.sum().item())

        post_accum.index_add_(0, idx_long, q.sum(dim=0).double())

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
    fixed_width: Optional[int] = None,
) -> Tuple[List[Tuple[int, Tuple[int, ...], float]], Dict]:
    num_dir_rel = graph.relation_size
    b_max = get_bmax_for_split(split_name)

    mined_counts_by_rel: Dict[int, int] = defaultdict(int)
    for h_r, _ in mined_rules:
        mined_counts_by_rel[h_r] += 1

    generator = build_generator(graph, base_cfg, device)
    gen_bs = int(base_cfg["generator"]["train"]["batch_size"])
    pred_bs = int(base_cfg["data"]["batch_size"])

    pre_opt = torch.optim.Adam(generator.parameters(), lr=pretrain_lr)
    uniform_w = torch.ones(len(mined_rules), dtype=torch.float32)
    pre_diag = m_step_update_generator(
        generator, pre_opt, mined_rules, uniform_w,
        num_iters=pretrain_iters, batch_size=gen_bs, device=device,
    )

    em_opt = torch.optim.Adam(generator.parameters(), lr=em_lr)
    em_history = []

    for it in range(1, num_em_iters + 1):
        cand_rules, log_prior_map = extract_adaptive_beam_rules(
            generator, num_dir_rel, mined_counts_by_rel, b_max=b_max,
            max_len=3, fixed_width=fixed_width, device=device,
        )
        grounded_cands, g_stats = filter_rules_grounded_on_T(graph, cand_rules)

        predictor_it, _, p_info = train_predictor_best_valid(
            graph, grounded_cands, base_cfg, device, epochs=pred_em_epochs,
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
        print(
            f"  [EM {it}/{num_em_iters}] raw={g_stats['raw_total_rules']} "
            f"grounded_fwd={g_stats['grounded_fwd_rules']} | "
            f"val_MRR={p_info['best_valid_mrr']:.4f} | "
            f"alive_q={e_diag['alive_query_frac']:.3f} | "
            f"pos_w={e_diag['pos_weight_rule_count']} | "
            f"neg_w={e_diag['neg_weight_frac']:.1f} neg_den={m_diag['neg_denom_batch_frac']:.1f}"
        )
        del predictor_it
        if device.type == "cuda":
            torch.cuda.empty_cache()

    final_raw_rules, _ = extract_adaptive_beam_rules(
        generator, num_dir_rel, mined_counts_by_rel, b_max=b_max,
        max_len=3, fixed_width=fixed_width, device=device,
    )
    final_grounded_rules, final_beam_stats = filter_rules_grounded_on_T(graph, final_raw_rules)

    final_pred, fwd_weighted, final_pred_info = train_predictor_best_valid(
        graph, final_grounded_rules, base_cfg, device, epochs=pred_final_epochs,
    )
    del final_pred

    meta = {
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
