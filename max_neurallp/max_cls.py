"""Paper-protocol classification experiment for Max-NeuralLP (Python 3 + NumPy only).

Tena Cucala, Cuenca Grau, Motik, "Faithful Approaches to Rule Learning", KR 2022:
  Sec. 5.1  training as a denoising autoencoder: split the training KG T 3:1 into an incomplete KG T_I and
            missing facts T_M; positive examples are (T_I, alpha) for alpha in T_M.
  Sec. 5.3  testing: positives (S_I, alpha) for alpha in S_M; |S_M| negatives sampled uniformly from the facts
            R(a,b) not in S, R a predicate of the benchmark, a and b at distance <= 3 in S_I (a = b, or facts
            R1(a,c1),...,Rn(c_{n-1},b) in S_I, n <= 3).  Threshold beta = argmax of the validation F1 over a range of
            thresholds in [0,1]; precision / recall / accuracy / F1 at that beta; AUC-PR over the same thresholds.
The MODEL is M = (A, B, beta): A and B are read from the trained original-NeuralLP network (model_AB.json) and
evaluated with the max-NeuralLP equations (16)/(17) on the example's own graph.  No TensorFlow is needed here.

Every choice the paper leaves open is a named parameter and is written to the output files.
"""
from __future__ import print_function
import json, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from max_rules import extract_all, print_rules_compat       # noqa: E402

PAPER_MAX = {"Precision (%)": 30.7, "Recall (%)": 19.0, "Accuracy (%)": 38.0,
             "F1 (%)": 23.5, "AUC-PR (%)": 25.4, "Training time (min)": 3.3}
PAPER_NEURALLP = {"Precision (%)": 37.8, "Recall (%)": 16.6, "Accuracy (%)": 44.6,
                  "F1 (%)": 23.1, "AUC-PR (%)": 23.3, "Training time (min)": 3.8}
METRIC_KEYS = list(PAPER_MAX.keys())


# ============================================================================== io
def read_triples(path):
    out = []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            p = line.rstrip("\n").split("\t") if "\t" in line else line.split()
            if len(p) != 3:
                raise ValueError("expected 3 columns in %s: %r" % (path, line))
            out.append((p[0], p[1], p[2]))
    return out


def write_triples(path, triples):
    with open(path, "w") as f:
        for h, r, t in triples:
            f.write("%s\t%s\t%s\n" % (h, r, t))


# ============================================================================== training data (Sec. 5.1)
def denoising_split(triples, observed_fraction=0.75, seed=42):
    """3:1 split of T into (T_I, T_M).  Deterministic given the seed; original order kept inside each part."""
    triples = list(triples)
    order = np.random.RandomState(seed).permutation(len(triples))
    n_obs = int(round(len(triples) * observed_fraction))
    observed = [triples[i] for i in sorted(order[:n_obs])]
    missing = [triples[i] for i in sorted(order[n_obs:])]
    return observed, missing


def build_training_dataset(out_dir, T, V, observed_fraction=0.75, seed=42, vocab_template_dir=None):
    """Writes the dataset folder read by the ORIGINAL NeuralLP data.py:
         facts.txt = T_I        (the incomplete KG: the database)
         train.txt = T_M        (the missing facts: one positive example (T_I, alpha) per fact)
         valid.txt = V          (original early stopping / diagnostics; database T_I + T_M)
         test.txt  = V + coverage triples   (diagnostics only; see below)
       Coverage: the original code extracts attentions only for queries that occur in train.txt / test.txt.  The
       classification needs A and B for EVERY predicate, so one existing triple of each predicate that is missing from
       T_M and V is appended to test.txt.  (A predicate that never occurs in T_M has an untrained controller output, in
       the paper as well; coverage only makes that output readable.)  test.txt is NOT the paper's test set (S_M is
       scored by classify.py and never enters the NeuralLP folder)."""
    T_I, T_M = denoising_split(T, observed_fraction, seed)
    relations = sorted(set(r for _, r, _ in T) | set(r for _, r, _ in V))
    covered = set(r for _, r, _ in T_M) | set(r for _, r, _ in V)
    coverage = []
    for r in relations:
        if r not in covered:
            pool = [x for x in T_I if x[1] == r]
            if pool:
                coverage.append(pool[0])
    os.makedirs(out_dir, exist_ok=True)
    write_triples(os.path.join(out_dir, "facts.txt"), T_I)
    write_triples(os.path.join(out_dir, "train.txt"), T_M)
    write_triples(os.path.join(out_dir, "valid.txt"), V)
    write_triples(os.path.join(out_dir, "test.txt"), list(V) + coverage)
    ents_I = set(h for h, _, _ in T_I) | set(t for _, _, t in T_I)
    meta = {"seed": seed, "observed_fraction": observed_fraction, "T": len(T), "T_I": len(T_I), "T_M": len(T_M),
            "V": len(V), "coverage_triples": [list(x) for x in coverage],
            "relations": len(relations), "relations_missing_from_T_M_and_V": len(set(relations) - covered),
            "T_M_triples_with_entity_not_in_T_I": sum(1 for h, _, t in T_M if h not in ents_I or t not in ents_I)}
    json.dump(meta, open(os.path.join(out_dir, "dataset_meta.json"), "w"), indent=2)
    _maybe_write_vocab(out_dir, vocab_template_dir, relations, T, V)
    return T_I, T_M, meta


def _maybe_write_vocab(out_dir, template_dir, relations, T, V):
    """If the shipped NeuralLP datasets carry relations.txt / entities.txt in a plain one-name-per-line format, write
    the same files here; otherwise leave the loader to build its own vocabularies (nothing is guessed)."""
    if not template_dir:
        return
    ents = sorted(set(h for h, _, _ in list(T) + list(V)) | set(t for _, _, t in list(T) + list(V)))
    for fn, names in (("relations.txt", relations), ("entities.txt", ents)):
        p = os.path.join(template_dir, fn)
        if os.path.exists(p):
            first = open(p).readline().rstrip("\n")
            if first and "\t" not in first and " " not in first.strip():
                with open(os.path.join(out_dir, fn), "w") as f:
                    f.write("".join(n + "\n" for n in names))


# ============================================================================== graphs
class Graph(object):
    """A dataset D as sparse operators.  Operator ids follow the original NeuralLP: k < R is relation k (matrix
    M[row=first argument, col=second argument] = 1 iff R_k(row, col) in D), k >= R is the inverse of relation k-R
    (the transpose).  The model starts from the SECOND argument (u^0 = e_j) and scores the FIRST (u_i), eq. (3)/(4)."""

    def __init__(self, triples, relation_index, extra_entities=()):
        self.R = len(relation_index)
        ents = set(h for h, _, _ in triples) | set(t for _, _, t in triples) | set(extra_entities)
        self.entities = sorted(ents)
        self.ent = dict((e, i) for i, e in enumerate(self.entities))
        self.n = len(self.entities)
        self.triples = list(triples)
        self.triple_set = set(self.triples)
        h = np.array([self.ent[x[0]] for x in triples], dtype=np.int64)
        r = np.array([relation_index[x[1]] for x in triples], dtype=np.int64)
        t = np.array([self.ent[x[2]] for x in triples], dtype=np.int64)
        self.h, self.r, self.t = h, r, t
        rows = np.concatenate([h, t]); cols = np.concatenate([t, h]); opid = np.concatenate([r, r + self.R])
        order = np.argsort(rows, kind="stable")
        self.rows, self.cols, self.opid = rows[order], cols[order], opid[order]
        if len(self.rows):
            self.row_ids, self.starts = np.unique(self.rows, return_index=True)
        else:
            self.row_ids, self.starts = np.zeros(0, np.int64), np.zeros(0, np.int64)
        self._per_op = None

    def op_entries(self, k):
        if self._per_op is None:
            self._per_op = {}
            for kk in np.unique(self.opid):
                m = self.opid == kk
                self._per_op[int(kk)] = (self.rows[m], self.cols[m])
        return self._per_op.get(int(k), (np.zeros(0, np.int64), np.zeros(0, np.int64)))

    def apply_op(self, k, frontier):
        """boolean propagation of one operator: derived[p] = exists t: M_k[p,t] and frontier[t]"""
        rows, cols = self.op_entries(k)
        out = np.zeros(self.n, dtype=bool)
        if len(rows):
            out[rows[frontier[cols]]] = True
        return out

    def adjacency(self, directed=True):
        A = np.zeros((self.n, self.n), dtype=np.float32)
        A[self.h, self.t] = 1.0                      # edge a -> c for a fact R(a, c)
        if not directed:
            A = np.maximum(A, A.T)
        return A


def reachable_within(graph, max_distance=3, directed=True):
    """boolean [n,n]: (a,b) with a = b, or facts R1(a,c1),...,Rn(c_{n-1},b) in the graph for some n <= max_distance"""
    A = graph.adjacency(directed)
    reach = np.eye(graph.n, dtype=np.float32)
    P = np.eye(graph.n, dtype=np.float32)
    for _ in range(max_distance):
        P = ((P @ A) > 0).astype(np.float32)
        reach = np.maximum(reach, P)
    return reach > 0


# ============================================================================== negatives (Sec. 5.3)
def sample_negatives(graph, excluded, relations, n, seed, max_distance=3, directed=True):
    """n distinct facts R(a,b), uniformly at random from {R(a,b): R in relations, (a,b) at distance <= max_distance in
    `graph`} minus `excluded`.  Rejection sampling from the full candidate set, so every admissible fact is equally
    likely.  directed=True is the paper's literal definition (facts R1(a,c1),...,Rn(c_{n-1},b) in the graph)."""
    reach = reachable_within(graph, max_distance, directed)
    pairs = np.argwhere(reach)
    rels = list(relations)
    excl = set(excluded)
    in_cand = 0
    for (a, r, b) in excl:
        if a in graph.ent and b in graph.ent and r in rels and reach[graph.ent[a], graph.ent[b]]:
            in_cand += 1
    available = len(rels) * len(pairs) - in_cand
    if n > available:
        raise ValueError("cannot sample %d negatives from %d admissible facts" % (n, available))
    rng = np.random.RandomState(seed)
    chosen, seen = [], set()
    while len(chosen) < n:
        batch = max(2048, 2 * (n - len(chosen)))
        ri = rng.randint(len(rels), size=batch)
        pi = rng.randint(len(pairs), size=batch)
        for a, b in zip(ri, pi):
            tr = (graph.entities[pairs[b, 0]], rels[a], graph.entities[pairs[b, 1]])
            if tr in excl or tr in seen:
                continue
            seen.add(tr)
            chosen.append(tr)
            if len(chosen) == n:
                break
    return chosen


# ============================================================================== the model (A, B) and eq. (16)/(17)
def load_model(path):
    m = json.load(open(path))
    L = m["num_step"] - 1
    q = {}
    for k, v in m["queries"].items():
        ops = np.array(v["ops"][:L], dtype=np.float64)                       # A[h,:,l] for l = 1..L   (L x num_operator)
        mems = [np.array(x, dtype=np.float64) for x in v["mems"]]            # B[h,l,1..l]             (lengths 1..L+1)
        q[int(k)] = (ops, mems)
    names = dict((int(k), v) for k, v in m["query_names"].items())
    rel_index = dict((names[i], i) for i in range(m["num_relation"]) if i in names)
    return {"L": L, "R": m["num_relation"], "num_operator": m["num_operator"], "q": q, "relation_index": rel_index,
            "query_names": names, "raw": m}


class MaxScorer(object):
    """u^{L+1} of max-Neural-LP (eq. 16, 17), for the query predicate h and second argument b, on a Graph."""

    def __init__(self, model):
        self.m = model
        self.L = model["L"]
        self._cache = {}

    def vector(self, graph, qid, start):
        key = (id(graph), qid, start)
        if key in self._cache:
            return self._cache[key]
        ops, mems = self.m["q"][qid]
        n, L = graph.n, self.L
        u = [np.zeros(n)]
        u[0][start] = 1.0
        for l in range(1, L + 1):
            mix = np.max([mems[l - 1][lp] * u[lp] for lp in range(l)], axis=0)        # max_{l'<l} b * u^{l'}
            out = np.zeros(n)
            if len(graph.rows):
                vals = ops[l - 1][graph.opid] * mix[graph.cols]                        # a_k * M_k[p,t] * mix[t]
                out[graph.row_ids] = np.maximum.reduceat(vals, graph.starts)           # max over (k, t) per row p
            u.append(out)
        final = np.max([mems[L][l] * u[l] for l in range(L + 1)], axis=0)             # eq. (17)
        self._cache[key] = final
        return final

    def score(self, graph, rel_index, triples):
        """score of R(a,b) on `graph`; 0 if a or b is not a constant of the graph (rules with empty body only derive
        R(a,a) for constants of the dataset)."""
        out = np.zeros(len(triples))
        for i, (a, r, b) in enumerate(triples):
            if a in graph.ent and b in graph.ent:
                out[i] = self.vector(graph, rel_index[r], graph.ent[b])[graph.ent[a]]
        return out


# ============================================================================== metrics, threshold, AUC-PR
def make_beta_grid():
    """Candidate thresholds in [0,1] (the paper only says 'a range of thresholds between 0 and 1'): 0, a log grid
    1e-12..1 with 20 points per decade (max-Neural-LP thresholds are ~1e-5) and a linear grid with step 0.01."""
    return np.unique(np.concatenate([[0.0], 10.0 ** np.linspace(-12, 0, 12 * 20 + 1), np.linspace(0.0, 1.0, 101)]))


def confusion(y, pred):
    y = np.asarray(y).astype(bool); pred = np.asarray(pred).astype(bool)
    return int(np.sum(y & pred)), int(np.sum(~y & pred)), int(np.sum(y & ~pred)), int(np.sum(~y & ~pred))


def metrics_at(y, scores, beta):
    """precision, recall, accuracy, F1 of the rule 'positive iff score > beta' (paper: u_i^{L+1} > beta).
    Undefined ratios are 0 (scikit-learn's zero_division=0)."""
    tp, fp, fn, tn = confusion(y, np.asarray(scores) > beta)
    p = tp / float(tp + fp) if tp + fp else 0.0
    r = tp / float(tp + fn) if tp + fn else 0.0
    return {"precision": p, "recall": r, "accuracy": (tp + tn) / float(len(y)), "f1": 2 * p * r / (p + r) if p + r else 0.0,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn, "beta": float(beta)}


def select_beta(y, scores, grid=None):
    """beta maximising the validation F1 over the grid; ties -> the LARGEST beta (the paper does not specify)."""
    grid = make_beta_grid() if grid is None else np.asarray(grid)
    best_b, best = None, None
    for b in grid:
        m = metrics_at(y, scores, b)
        if best is None or m["f1"] > best["f1"] or (m["f1"] == best["f1"] and b > best_b):
            best_b, best = float(b), m
    return best_b, best


def pr_points(y, scores, grid=None):
    """(recall, precision) in order of DECREASING threshold (so recall never decreases), scikit-learn convention:
    the curve starts at (recall 0, precision 1) and a threshold with no predicted positive gives precision 1."""
    grid = make_beta_grid() if grid is None else np.asarray(grid)
    pts = [(0.0, 1.0)]
    for b in sorted(grid, reverse=True):
        m = metrics_at(y, scores, b)
        pts.append((m["recall"], m["precision"] if (m["tp"] + m["fp"]) else 1.0))
    return np.array(pts)


def auc_pr(y, scores, grid=None):
    """area under the precision-recall curve built from the grid thresholds (trapezoidal rule over recall, i.e.
    sklearn.metrics.auc(recall, precision) on the points of pr_points)"""
    pts = pr_points(y, scores, grid)
    x, yy = pts[:, 0], pts[:, 1]
    assert np.all(np.diff(x) >= -1e-12), "recall must not decrease with decreasing threshold"
    return float(np.sum((x[1:] - x[:-1]) * (yy[1:] + yy[:-1]) / 2.0))


# ============================================================================== rules at gamma = beta, and their derivations
def derive_with_rules(bodies, graph, start):
    """Boolean vector over entities: facts R_h(a, start) derived by the chain rules `bodies` (lists of operator ids)
    on `graph` (immediate consequence operator of the program, paper Sec. 2)."""
    trie = {}
    for body in bodies:
        node = trie
        for k in body:
            node = node.setdefault(k, {})
        node[None] = True
    result = np.zeros(graph.n, dtype=bool)
    f0 = np.zeros(graph.n, dtype=bool)
    f0[start] = True
    stack = [(trie, f0)]
    while stack:
        node, fr = stack.pop()
        if None in node:
            result |= fr
        for k, child in node.items():
            if k is None:
                continue
            new = graph.apply_op(k, fr)
            if new.any():
                stack.append((child, new))
    return result


def faithfulness_check(scorer, consolidated, graph, rel_index, triples, beta):
    """Theorem 3 on real data: for every (h, b) among the examples, the facts scored > beta by the model are exactly
    the facts derived by the rules extracted with gamma = beta.  Returns (n_queries, n_disagreeing_queries)."""
    bad, seen = 0, set()
    for (a, r, b) in triples:
        if a not in graph.ent or b not in graph.ent:
            continue
        key = (rel_index[r], graph.ent[b])
        if key in seen:
            continue
        seen.add(key)
        model_pred = scorer.vector(graph, key[0], key[1]) > beta
        rule_pred = derive_with_rules([body for body, _w in consolidated.get(key[0], [])], graph, key[1])
        if not np.array_equal(model_pred, rule_pred):
            bad += 1
    return len(seen), bad


# ============================================================================== ranking consistency check
def in_top_k_fraction(scorer, graph, model, triples, k=10, reverse_roles=False):
    """Fraction of queries whose true entity is in the top k (TF in_top_k semantics: fewer than k entities with a
    strictly larger score).  Forward queries (start from the second argument, predict the first) and inverse queries
    (start from the first, predict the second) as the original training loop does.  reverse_roles=True swaps which
    argument is the start - used only to detect a wrong head/tail convention."""
    R, rel = model["R"], model["relation_index"]
    hits = tot = 0
    for (a, r, b) in triples:
        if a not in graph.ent or b not in graph.ent:
            continue
        pairs = [(rel[r], graph.ent[b], graph.ent[a]), (rel[r] + R, graph.ent[a], graph.ent[b])]
        if reverse_roles:
            pairs = [(rel[r], graph.ent[a], graph.ent[b]), (rel[r] + R, graph.ent[b], graph.ent[a])]
        for qid, start, target in pairs:
            if qid not in model["q"]:
                continue
            u = scorer.vector(graph, qid, start)
            hits += int(np.sum(u > u[target]) < k)
            tot += 1
    return hits / float(max(tot, 1)), tot


# ============================================================================== the whole protocol
def run_protocol(bench, model_path, out_dir, seed=42, neg_distance=3, neg_directed=True, observed_fraction=0.75,
                 valid_context="T", training_time_json=None, beta_grid=None, rules_out_prefix="rules_beta",
                 parser=None, max_raw_per_query=1000000, max_total_raw=4000000):
    """bench: dict with lists of triples T, V, S_I, S_M (train graph, validation facts, incomplete test graph, missing
    test facts).  Everything that is measured is written to out_dir."""
    os.makedirs(out_dir, exist_ok=True)
    model = load_model(model_path)
    rel_index = model["relation_index"]
    bench_rels = sorted(set(r for k in ("T", "V", "S_I", "S_M") for _, r, _ in bench[k]))
    unknown = [r for r in bench_rels if r not in rel_index]
    if unknown:
        raise RuntimeError("benchmark predicates unknown to the trained model: %s" % unknown[:5])
    missing_q = [r for r in bench_rels if rel_index[r] not in model["q"]]
    if missing_q:
        raise RuntimeError("no attention (A,B) was extracted for %d predicates, e.g. %s: they must occur in train.txt or "
                           "test.txt of the NeuralLP folder (build_training_dataset adds coverage triples)"
                           % (len(missing_q), missing_q[:3]))
    scorer = MaxScorer(model)
    T, V, S_I, S_M = bench["T"], bench["V"], bench["S_I"], bench["S_M"]
    ctx_valid_triples = list(T) if valid_context == "T" else denoising_split(T, observed_fraction, seed)[0]
    g_valid = Graph(ctx_valid_triples, rel_index, extra_entities=[x for tr in V for x in (tr[0], tr[2])])
    g_test = Graph(S_I, rel_index, extra_entities=[x for tr in S_M for x in (tr[0], tr[2])])
    # validation examples: (context, alpha) for alpha in V + |V| negatives not in V and not in T
    excl_v = set(V) | set(T)
    neg_v = sample_negatives(Graph(ctx_valid_triples, rel_index), excl_v, bench_rels, len(V), seed + 1, neg_distance, neg_directed)
    # test examples: (S_I, alpha) for alpha in S_M + |S_M| negatives not in S = S_I u S_M, at distance <= 3 in S_I
    excl_t = set(S_I) | set(S_M)
    neg_t = sample_negatives(Graph(S_I, rel_index), excl_t, bench_rels, len(S_M), seed + 2, neg_distance, neg_directed)
    yv = np.array([1] * len(V) + [0] * len(neg_v)); yt = np.array([1] * len(S_M) + [0] * len(neg_t))
    ex_v, ex_t = list(V) + neg_v, list(S_M) + neg_t
    sv = scorer.score(g_valid, rel_index, ex_v)
    st = scorer.score(g_test, rel_index, ex_t)
    beta, val_m = select_beta(yv, sv, beta_grid)
    test_m = metrics_at(yt, st, beta)
    test_m["auc_pr"] = auc_pr(yt, st, beta_grid)
    # ---- artifacts
    for name, ex, y, s in (("valid", ex_v, yv, sv), ("test", ex_t, yt, st)):
        with open(os.path.join(out_dir, "%s_examples_scores.tsv" % name), "w") as f:
            f.write("head\trelation\ttail\tlabel\tscore\n")
            for (a, r, b), yy, ss in zip(ex, y, s):
                f.write("%s\t%s\t%s\t%d\t%.17g\n" % (a, r, b, yy, ss))
    json.dump({"beta": beta, "criterion": "max validation F1 over the grid; ties -> largest beta", "validation": val_m,
               "grid_size": int(len(make_beta_grid() if beta_grid is None else beta_grid))},
              open(os.path.join(out_dir, "threshold.json"), "w"), indent=2)
    tt = json.load(open(training_time_json)) if training_time_json and os.path.exists(training_time_json) else None
    result = {"Precision (%)": 100 * test_m["precision"], "Recall (%)": 100 * test_m["recall"],
              "Accuracy (%)": 100 * test_m["accuracy"], "F1 (%)": 100 * test_m["f1"], "AUC-PR (%)": 100 * test_m["auc_pr"],
              "Training time (min)": tt["train_wall_clock_minutes"] if tt else None,
              "details": {"beta": beta, "test": test_m, "validation_at_beta": val_m, "n_valid": [int(len(V)), int(len(neg_v))],
                          "n_test": [int(len(S_M)), int(len(neg_t))], "seed": seed, "neg_distance": neg_distance,
                          "neg_directed": neg_directed, "valid_context": valid_context, "observed_fraction": observed_fraction,
                          "training_time": tt, "model_file": os.path.basename(model_path)}}
    # the classification result does not depend on the rules: save it first, so a failing rule extraction cannot lose it
    json.dump(result, open(os.path.join(out_dir, "classification_metrics.json"), "w"), indent=2)
    # ---- rules at gamma = beta (same output format as the original rules.txt / rules.pckl) + raw unfoldings.
    # Faithful only for gamma == beta (Theorem 3).  If that is too many rules to enumerate, gamma is raised in steps of 10x
    # (gamma >= beta keeps the program SOUND, Theorem 1, but no longer complete) and the result is flagged faithful=False.
    attn_lists = dict((q, ([list(row) for row in model["q"][q][0]] + [[0.0] * model["num_operator"]], [list(m) for m in model["q"][q][1]]))
                      for q in model["q"])
    gamma, note = beta, None
    while True:
        try:
            cons, raw = extract_all(attn_lists, gamma, max_raw_per_query, max_total_raw)
            break
        except RuntimeError as e:
            note = str(e)
            gamma = max(gamma * 10.0, 1e-12)
            if gamma > 1.0:
                raise
    import pickle
    pickle.dump(cons, open(os.path.join(out_dir, rules_out_prefix + ".pckl"), "wb"), 2)
    pickle.dump(raw, open(os.path.join(out_dir, rules_out_prefix + "_raw.pckl"), "wb"), 2)
    if parser is None:
        raw_m = model["raw"]
        names = raw_m["operator_names"]
        op_names = dict((int(k), v) for k, v in names.items()) if raw_m["operator_names_same_for_all_queries"] else None
        parser = {"query": model["query_names"],
                  "operator": dict((q, op_names) for q in model["q"]) if op_names else
                              dict((int(q), dict((int(k), v) for k, v in d.items())) for q, d in names.items())}
    lines = []
    for q in sorted(cons):
        lines += print_rules_compat(q, cons[q], parser, False)
    with open(os.path.join(out_dir, rules_out_prefix + ".txt"), "w") as f:
        f.write("".join(l + "\n" for l in lines))
    n_raw = sum(len(v) for v in raw.values())
    n_uni = sum(len(v) for v in cons.values())
    nq, nbad = faithfulness_check(scorer, cons, g_test, rel_index, ex_t, beta)
    faithful = gamma == beta
    result["details"]["rules"] = {"beta": beta, "gamma_used": gamma, "faithful_expected": faithful, "raw_entries": n_raw, "unique_bodies": n_uni,
                                  "faithfulness_test_queries": nq, "faithfulness_disagreeing_queries": nbad,
                                  "note": None if faithful else "gamma raised above beta because enumeration at gamma = beta was infeasible (%s); the rules are sound but NOT complete for the model" % note}
    json.dump(result, open(os.path.join(out_dir, "classification_metrics.json"), "w"), indent=2)
    return result


# ============================================================================== paper comparison
def interpret(metric, paper, ours):
    if ours is None:
        return "not measured"
    d = ours - paper
    if metric == "Training time (min)":
        ratio = ours / paper
        tag = "comparable" if 0.75 <= ratio <= 1.25 else ("longer" if ratio > 1.25 else "shorter")
        return "%s (%.2fx the paper's time; different hardware and TF version, not a like-for-like timing)" % (tag, ratio)
    mag = abs(d)
    size = "close to" if mag <= 2 else ("moderately %s" if mag <= 5 else "clearly %s")
    if mag <= 2:
        return "%s the paper (within 2 points)" % size
    return (size % ("above" if d > 0 else "below")) + " the paper (%.1f points)" % mag


def comparison_rows(measured):
    rows = []
    for k in METRIC_KEYS:
        o = measured.get(k)
        rows.append({"Metric": k, "Paper Max-NeuralLP": PAPER_MAX[k], "Ours (measured)": None if o is None else round(float(o), 2),
                     "Difference (ours - paper)": None if o is None else round(float(o) - PAPER_MAX[k], 2),
                     "Interpretation": interpret(k, PAPER_MAX[k], o)})
    return rows