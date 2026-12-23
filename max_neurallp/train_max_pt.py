"""PyTorch GPU/CPU trainer for Max-NeuralLP (exact parity with patched TF 1.0.1 Learner).
Exports identical model_AB.json and training_time.json for max_cls.py.
"""
import argparse, json, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def read_vocab(path):
    mapping = {}
    with open(path) as f:
        for line in f:
            tok = line.strip().split()
            if tok:
                assert len(tok) == 1
                mapping[tok[0]] = len(mapping)
    return mapping


def read_triplets(path, rel2id, ent2id):
    out = []
    if not os.path.isfile(path):
        return out
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            h, r, t = line.split("\t")
            out.append((rel2id[r], ent2id[h], ent2id[t]))
    return out


def augment_reverse(triplets, num_rel):
    aug = []
    for r, h, t in triplets:
        aug.append((r, h, t))
        aug.append((r + num_rel, t, h))
    return aug


class MaxNeuralLP(nn.Module):
    def __init__(self, num_entity, num_relation, num_step=4,
                 rnn_state_size=128, query_embed_size=128,
                 thr=1e-20, dropout=0.0, seed=33):
        super().__init__()
        self.num_entity = num_entity
        self.num_relation = num_relation
        self.num_operator = 2 * num_relation
        self.num_query = 2 * num_relation
        self.num_step = num_step
        self.rnn_state_size = rnn_state_size
        self.query_embed_size = query_embed_size
        self.thr = thr
        self.dropout = dropout

        rng = np.random.RandomState(seed)
        bound = 6.0 / np.sqrt(query_embed_size)
        q_init = rng.uniform(-bound, bound, (self.num_query + 1, query_embed_size)).astype(np.float32)
        q_init /= np.linalg.norm(q_init, axis=1, keepdims=True)
        self.query_embed = nn.Embedding(self.num_query + 1, query_embed_size)
        with torch.no_grad():
            self.query_embed.weight.copy_(torch.from_numpy(q_init))

        self.rnn_cell = nn.LSTMCell(query_embed_size, rnn_state_size)
        with torch.no_grad():
            nn.init.xavier_uniform_(self.rnn_cell.weight_ih)
            nn.init.xavier_uniform_(self.rnn_cell.weight_hh)
            self.rnn_cell.bias_ih.zero_()
            self.rnn_cell.bias_hh.zero_()
            self.rnn_cell.bias_ih[rnn_state_size:2 * rnn_state_size].fill_(1.0)

        self.W = nn.Parameter(torch.from_numpy(
            rng.randn(rnn_state_size, self.num_operator).astype(np.float32)))
        self.b = nn.Parameter(torch.zeros(1, self.num_operator))

    def compute_attentions(self, qq):
        B = qq.shape[0]
        device = qq.device
        end_tok = torch.full((B, 1), self.num_query, dtype=torch.long, device=device)
        q_seq = torch.cat([qq.unsqueeze(1).expand(B, self.num_step - 1), end_tok], dim=1)
        x_seq = self.query_embed(q_seq)

        h = torch.zeros(B, self.rnn_state_size, device=device)
        c = torch.zeros(B, self.rnn_state_size, device=device)
        rnn_outputs = []
        for t in range(self.num_step):
            h, c = self.rnn_cell(x_seq[:, t, :], (h, c))
            rnn_outputs.append(h)

        attn_ops = [F.softmax(ro @ self.W + self.b, dim=1) for ro in rnn_outputs]
        attn_mems = []
        for t in range(self.num_step):
            hist = torch.stack(rnn_outputs[:t + 1], dim=2)
            logits = torch.bmm(rnn_outputs[t].unsqueeze(1), hist).squeeze(1)
            attn_mems.append(F.softmax(logits, dim=1))
        return attn_ops, attn_mems

    def forward(self, qq, tt, edge_rel, edge_dst, edge_src):
        B = qq.shape[0]
        device = qq.device
        attn_ops, attn_mems = self.compute_attentions(qq)

        memories = F.one_hot(tt, num_classes=self.num_entity).float().unsqueeze(1)
        for t in range(self.num_step):
            am = attn_mems[t]
            memory_read = (am.unsqueeze(2) * memories).max(dim=1).values

            if t < self.num_step - 1:
                out = torch.zeros(B, self.num_entity, device=device, dtype=memory_read.dtype)
                if edge_rel.numel() > 0:
                    contrib = memory_read[:, edge_src] * attn_ops[t][:, edge_rel]
                    idx = edge_dst.unsqueeze(0).expand(B, -1)
                    out = out.scatter_reduce(1, idx, contrib, reduce="amax", include_self=True)
                if self.dropout > 0.0 and self.training:
                    out = F.dropout(out, p=self.dropout, training=True)
                memories = torch.cat([memories, out.unsqueeze(1)], dim=1)
            else:
                predictions = memory_read
        return predictions


def run_epoch(model, triplets, edge_rel, edge_dst, edge_src, batch_size,
              device, optimizer=None, top_k=10, thr=1e-20):
    is_train = optimizer is not None
    model.train(is_train)
    n = len(triplets)
    if n == 0:
        return 0.0, 0.0

    qq_all = torch.tensor([x[0] for x in triplets], dtype=torch.long, device=device)
    hh_all = torch.tensor([x[1] for x in triplets], dtype=torch.long, device=device)
    tt_all = torch.tensor([x[2] for x in triplets], dtype=torch.long, device=device)

    losses, hits = [], []
    k_eff = min(top_k, model.num_entity)
    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            qq, hh, tt = qq_all[start:end], hh_all[start:end], tt_all[start:end]
            preds = model(qq, tt, edge_rel, edge_dst, edge_src)
            target_scores = preds.gather(1, hh.unsqueeze(1)).squeeze(1)
            loss_vec = -torch.log(torch.clamp(target_scores, min=thr))

            if is_train:
                optimizer.zero_grad()
                loss_vec.mean().backward()
                for p in model.parameters():
                    if p.grad is not None:
                        p.grad.data.clamp_(-5.0, 5.0)
                optimizer.step()

            topk_idx = torch.topk(preds, k=k_eff, dim=1).indices
            in_top = (topk_idx == hh.unsqueeze(1)).any(dim=1).float()
            losses.append(loss_vec.detach().cpu().numpy())
            hits.append(in_top.detach().cpu().numpy())

    return float(np.concatenate(losses).mean()), float(np.concatenate(hits).mean())


def export_model_ab(model, rel2id, out_path, device):
    model.eval()
    R = model.num_relation
    id2rel = {v: k for k, v in rel2id.items()}
    names = {}
    for k, v in id2rel.items():
        names[str(k)] = v
        names[str(k + R)] = "inv_" + v

    with torch.no_grad():
        all_q = torch.arange(2 * R, dtype=torch.long, device=device)
        attn_ops, attn_mems = model.compute_attentions(all_q)
        attn_ops = [a.cpu().numpy() for a in attn_ops]
        attn_mems = [a.cpu().numpy() for a in attn_mems]

    queries = {}
    for q in range(2 * R):
        queries[str(q)] = {
            "ops": [[float(x) for x in attn_ops[t][q]] for t in range(model.num_step)],
            "mems": [[float(x) for x in attn_mems[t][q]] for t in range(model.num_step)],
        }

    out = {
        "num_step": int(model.num_step),
        "num_operator": int(2 * R),
        "num_relation": int(R),
        "aggregation": "max",
        "no_norm": True,
        "query_names": names,
        "operator_names_same_for_all_queries": True,
        "operator_names": names,
        "queries": queries,
    }
    with open(out_path, "w") as f:
        json.dump(out, f)
    print(f"[pt-max-nlp] model_AB.json written: {len(queries)} query entries, R={R}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datadir", required=True)
    ap.add_argument("--exp_dir", required=True)
    ap.add_argument("--num_step", type=int, default=4)
    ap.add_argument("--rnn_state_size", type=int, default=128)
    ap.add_argument("--query_embed_size", type=int, default=128)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--learning_rate", type=float, default=0.001)
    ap.add_argument("--min_epoch", type=int, default=5)
    ap.add_argument("--max_epoch", type=int, default=10)
    ap.add_argument("--top_k", type=int, default=10)
    ap.add_argument("--thr", type=float, default=1e-20)
    ap.add_argument("--seed", type=int, default=33)
    args = ap.parse_args()

    os.makedirs(args.exp_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[pt-max-nlp] device={device} | seed={args.seed} | batch_size={args.batch_size}", flush=True)

    rel2id = read_vocab(os.path.join(args.datadir, "relations.txt"))
    ent2id = read_vocab(os.path.join(args.datadir, "entities.txt"))
    R, N = len(rel2id), len(ent2id)

    facts = read_triplets(os.path.join(args.datadir, "facts.txt"), rel2id, ent2id)
    train_raw = read_triplets(os.path.join(args.datadir, "train.txt"), rel2id, ent2id)
    valid_raw = read_triplets(os.path.join(args.datadir, "valid.txt"), rel2id, ent2id)
    test_raw = read_triplets(os.path.join(args.datadir, "test.txt"), rel2id, ent2id)

    train_data = augment_reverse(train_raw, R)
    valid_data = augment_reverse(valid_raw, R)
    test_data = augment_reverse(test_raw, R)

    rng = np.random.RandomState(args.seed)
    rng.shuffle(train_data)

    e_rel, e_dst, e_src = [], [], []
    for r, h, t in facts:
        e_rel.append(r);     e_dst.append(h); e_src.append(t)
        e_rel.append(r + R); e_dst.append(t); e_src.append(h)
    edge_rel = torch.tensor(e_rel, dtype=torch.long, device=device)
    edge_dst = torch.tensor(e_dst, dtype=torch.long, device=device)
    edge_src = torch.tensor(e_src, dtype=torch.long, device=device)
    print(f"[pt-max-nlp] N={N}, R={R}, facts={len(facts)} (2E={len(e_rel)}), "
          f"train={len(train_data)}, valid={len(valid_data)}, test={len(test_data)}", flush=True)

    model = MaxNeuralLP(
        num_entity=N, num_relation=R, num_step=args.num_step,
        rnn_state_size=args.rnn_state_size, query_embed_size=args.query_embed_size,
        thr=args.thr, seed=args.seed,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    best_valid_loss = float("inf")
    best_valid_in_top = 0.0
    train_updates_seconds = 0.0
    epochs_trained = 0
    t_wall0 = time.time()

    log_lines = []
    for epoch in range(1, args.max_epoch + 1):
        t0 = time.time()
        tr_loss, tr_top = run_epoch(
            model, train_data, edge_rel, edge_dst, edge_src,
            args.batch_size, device, optimizer=optimizer, top_k=args.top_k, thr=args.thr
        )
        train_updates_seconds += time.time() - t0
        epochs_trained += 1

        va_loss, va_top = run_epoch(
            model, valid_data, edge_rel, edge_dst, edge_src,
            args.batch_size, device, optimizer=None, top_k=args.top_k, thr=args.thr
        )
        te_loss, te_top = run_epoch(
            model, test_data, edge_rel, edge_dst, edge_src,
            args.batch_size, device, optimizer=None, top_k=args.top_k, thr=args.thr
        )

        best_valid_loss = min(best_valid_loss, va_loss)
        best_valid_in_top = max(best_valid_in_top, va_top)
        elapsed_min = (time.time() - t_wall0) / 60.0
        msg = (f"Epoch {epoch:2d} | train loss={tr_loss:.4f} top{args.top_k}={tr_top:.4f} | "
               f"valid loss={va_loss:.4f} top{args.top_k}={va_top:.4f} | "
               f"test top{args.top_k}={te_top:.4f} | elapsed={elapsed_min:.2f}m")
        print(msg, flush=True)
        log_lines.append(msg)

        loss_improve = (best_valid_loss == va_loss)
        top_improve = (best_valid_in_top == va_top)
        if not (loss_improve or top_improve) and epoch >= args.min_epoch:
            print(f"[pt-max-nlp] Early stopped at epoch {epoch}", flush=True)
            log_lines.append(f"Early stopped at epoch {epoch}")
            break

    total_wall = time.time() - t_wall0
    torch.save(model.state_dict(), os.path.join(args.exp_dir, "model_pt.pt"))
    export_model_ab(model, rel2id, os.path.join(args.exp_dir, "model_AB.json"), device)

    with open(os.path.join(args.exp_dir, "log.txt"), "w") as f:
        f.write("\n".join(log_lines) + "\n")

    time_info = {
        "train_wall_clock_seconds": total_wall,
        "train_wall_clock_minutes": total_wall / 60.0,
        "convention": "wall-clock of PyTorch Max-NeuralLP train(): all epochs INCLUDING per-epoch validation/test passes",
        "train_updates_seconds": train_updates_seconds,
        "epochs_trained": epochs_trained,
        "aggregation": "max",
        "backend": f"pytorch_{torch.__version__}_{device.type}",
    }
    with open(os.path.join(args.exp_dir, "training_time.json"), "w") as f:
        json.dump(time_info, f, indent=2, sort_keys=True)

    cfg = vars(args).copy()
    cfg.update({"aggregation": "max", "no_norm": True, "num_entity": N, "num_relation": R, "device": str(device)})
    with open(os.path.join(args.exp_dir, "max_config.json"), "w") as f:
        json.dump(cfg, f, indent=2, sort_keys=True)

    print(f"[pt-max-nlp] DONE in {total_wall:.1f}s ({total_wall/60:.2f} min), epochs={epochs_trained}", flush=True)


if __name__ == "__main__":
    main()
