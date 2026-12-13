"""Tests of the paper-protocol classification code (max_cls.py).  NumPy / scikit-learn only; no TensorFlow."""
from __future__ import print_function
import os, sys, json, tempfile, shutil, pickle, itertools
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, ROOT); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "src"))
import max_cls as C
import maxnlp_reference as ref
import max_rules

FAILS = []
def check(name, ok, info=""):
    print("[%s] %s %s" % ("PASS" if ok else "FAIL", name, info))
    if not ok: FAILS.append(name)

def softmax(z):
    e = np.exp(z - z.max(-1, keepdims=True)); return e / e.sum(-1, keepdims=True)

def random_model_json(rng, R, L, names, sharp=2.0):
    D = 2 * R
    q = {}
    for h in range(D):
        q[str(h)] = {"ops": [list(softmax(rng.normal(size=D) * sharp)) for _ in range(L + 1)],
                     "mems": [list(softmax(rng.normal(size=t + 1) * sharp)) for t in range(L + 1)]}
    qn = dict((str(i), names[i]) for i in range(R)); qn.update(dict((str(i + R), "inv_" + names[i]) for i in range(R)))
    return {"num_step": L + 1, "num_operator": D, "num_relation": R, "aggregation": "max", "no_norm": True,
            "query_names": qn, "operator_names_same_for_all_queries": True,
            "operator_names": dict((str(i), qn[str(i)]) for i in range(D)), "queries": q}

def random_triples(rng, ents, rels, n):
    s = set()
    while len(s) < n:
        s.add((ents[rng.randint(len(ents))], rels[rng.randint(len(rels))], ents[rng.randint(len(ents))]))
    return sorted(s)

# ------------------------------------------------------------------ 1 metrics vs scikit-learn
from sklearn import metrics as skm
rng = np.random.RandomState(0); ok = True
for _ in range(50):
    y = rng.randint(0, 2, size=60); s = rng.rand(60) * rng.choice([1, 1e-3, 1e-6]); beta = float(rng.choice(C.make_beta_grid()))
    m = C.metrics_at(y, s, beta); pred = (s > beta).astype(int)
    ok &= abs(m["precision"] - skm.precision_score(y, pred, zero_division=0)) < 1e-12
    ok &= abs(m["recall"] - skm.recall_score(y, pred, zero_division=0)) < 1e-12
    ok &= abs(m["accuracy"] - skm.accuracy_score(y, pred)) < 1e-12
    ok &= abs(m["f1"] - skm.f1_score(y, pred, zero_division=0)) < 1e-12
check("precision/recall/accuracy/F1 equal scikit-learn (50 random cases, strict '>' rule)", ok)
check("strict threshold: score == beta is NOT positive", C.metrics_at([1, 0], [0.5, 0.2], 0.5)["tp"] == 0 and C.metrics_at([1, 0], [0.5, 0.2], 0.49)["tp"] == 1)

# ------------------------------------------------------------------ 2 threshold selection
b, m = C.select_beta([1, 1, 0, 0], [0.8, 0.6, 0.4, 0.1], grid=[0.0, 0.2, 0.5, 0.7, 0.9])
check("select_beta: perfectly separable toy -> beta 0.5 with F1 1 (largest of the tied optimal betas)", b == 0.5 and m["f1"] == 1.0)
check("select_beta: tie -> largest beta", C.select_beta([1, 0], [0.9, 0.1], grid=[0.2, 0.5, 0.8])[0] == 0.8)

# ------------------------------------------------------------------ 3 AUC-PR
y = rng.randint(0, 2, size=400); s = np.clip(y * 0.3 + rng.rand(400) * 0.7, 0, 1)
grid = C.make_beta_grid(); pts = C.pr_points(y, s, grid)
ours = C.auc_pr(y, s, grid)
check("AUC-PR trapezoid equals scikit-learn auc() on the same points", abs(ours - skm.auc(pts[:, 0], pts[:, 1])) < 1e-9, "(%.4f)" % ours)
pr, rc, _ = skm.precision_recall_curve(y, s)
check("AUC-PR on the fine grid is close to scikit-learn's exact-threshold PR-AUC (within 0.02)", abs(ours - skm.auc(rc, pr)) < 0.02, "(%.4f vs %.4f)" % (ours, skm.auc(rc, pr)))
check("AUC-PR of a perfect scorer is 1", abs(C.auc_pr([1, 1, 0, 0], [0.9, 0.8, 0.1, 0.0]) - 1.0) < 1e-9)
yc, sc_ = [1, 0, 1, 0], [0.3, 0.3, 0.3, 0.3]
p_, r_, _ = skm.precision_recall_curve(yc, sc_)
check("AUC-PR of an all-equal scorer equals scikit-learn's trapezoid value (linear interpolation: 0.75)", abs(C.auc_pr(yc, sc_) - skm.auc(r_, p_)) < 1e-9 and abs(C.auc_pr(yc, sc_) - 0.75) < 1e-9)

# ------------------------------------------------------------------ 4 denoising split
T = [("e%d" % (i % 17), "r%d" % (i % 5), "e%d" % ((i * 7 + 3) % 17)) for i in range(400)]
T = sorted(set(T)); TI, TM = C.denoising_split(T, 0.75, 42); TI2, TM2 = C.denoising_split(T, 0.75, 42); TI3, _ = C.denoising_split(T, 0.75, 43)
check("denoising split: 3:1 sizes, disjoint, union = T", len(TI) == round(0.75 * len(T)) and len(TM) == len(T) - len(TI) and not set(TI) & set(TM) and set(TI) | set(TM) == set(T), "(%d + %d)" % (len(TI), len(TM)))
check("denoising split: reproducible for a seed, different for another", TI == TI2 and TM == TM2 and TI != TI3)

# ------------------------------------------------------------------ 5 negative sampler
rels = ["r0", "r1"]; ri = {"r0": 0, "r1": 1}
S_I = [("a", "r0", "b"), ("b", "r1", "c"), ("c", "r0", "d"), ("d", "r1", "e"), ("x", "r0", "a")]
g = C.Graph(S_I, ri)
reach = C.reachable_within(g, 3, True)
E = g.ent
exp_pairs = set()
for a in g.entities:                       # brute force: directed paths of length <= 3 (a = b included)
    frontier = {a}; exp_pairs.add((a, a)); seen = {a}
    for _ in range(3):
        nxt = set(t for (h, r, t) in S_I if h in frontier)
        for t in nxt: exp_pairs.add((a, t))
        frontier = nxt
check("reachable_within equals brute-force directed distance <= 3", set((g.entities[i], g.entities[j]) for i, j in np.argwhere(reach)) == exp_pairs)
excl = set(S_I) | {("a", "r0", "a"), ("a", "r1", "c")}
cands = set((a, r, b) for (a, b) in exp_pairs for r in rels) - excl
neg = C.sample_negatives(g, excl, rels, 12, seed=5)
check("negatives: distinct, admissible (distance <= 3, not in S), requested number", len(neg) == 12 == len(set(neg)) and set(neg) <= cands)
check("negatives: reproducible with the seed, different with another", neg == C.sample_negatives(g, excl, rels, 12, seed=5) and neg != C.sample_negatives(g, excl, rels, 12, seed=6))
cnt = {c: 0 for c in cands}
for sd in range(3000):
    cnt[C.sample_negatives(g, excl, rels, 1, seed=sd)[0]] += 1
from scipy.stats import chisquare
p = chisquare(list(cnt.values())).pvalue
check("negatives are uniform over the admissible facts (chi-square, 3000 single draws)", p > 0.001, "(%d candidates, p=%.3f)" % (len(cands), p))
try:
    C.sample_negatives(g, excl, rels, len(cands) + 1, seed=1); raised = False
except ValueError:
    raised = True
check("negatives: asking for more than exist raises", raised)
und = C.reachable_within(g, 3, False)
check("undirected distance is a superset of the directed one", bool(np.all(und >= reach)) and und.sum() > reach.sum())

# ------------------------------------------------------------------ 6 scorer == literal eq. (16)/(17), incl. inverse operators
rng = np.random.RandomState(3); bad = 0; worst = 0.0
for trial in range(25):
    R, L = 3, int(rng.randint(1, 4)); names = ["r%d" % i for i in range(R)]; ri = dict((n_, i) for i, n_ in enumerate(names))
    ents = ["e%d" % i for i in range(7)]; trip = random_triples(rng, ents, names, 14)
    graph = C.Graph(trip, ri); mj = random_model_json(rng, R, L, names)
    path = os.path.join(tempfile.mkdtemp(), "m.json"); json.dump(mj, open(path, "w")); model = C.load_model(path); sc = C.MaxScorer(model)
    D = 2 * R; A = np.zeros((D, D, L + 1)); B = np.zeros((D, L + 2, L + 2))
    for h in range(D):
        for l in range(1, L + 1): A[h, :, l] = mj["queries"][str(h)]["ops"][l - 1]
        for l in range(1, L + 2): B[h, l, 1:l + 1] = mj["queries"][str(h)]["mems"][l - 1]
    Ms = [np.zeros((graph.n, graph.n)) for _ in range(D)]
    for hh, rr, tt in zip(graph.h, graph.r, graph.t): Ms[rr][hh, tt] = 1; Ms[rr + R][tt, hh] = 1
    for qid in range(D):
        for start in range(graph.n):
            d = np.abs(sc.vector(graph, qid, start) - ref.forward(A, B, Ms, qid, start, L, "max")).max(); worst = max(worst, d); bad += d > 1e-12
check("MaxScorer == literal max-Neural-LP eq. (16)/(17) (oracle) for all queries, starts, 25 random models/graphs", bad == 0, "(max |diff| %.1e)" % worst)

# ------------------------------------------------------------------ 7 rules at gamma = beta are faithful (Theorem 3), through the real code path
rng = np.random.RandomState(4); bad = 0; checked = 0
for trial in range(20):
    R, L = 3, int(rng.randint(1, 4)); names = ["r%d" % i for i in range(R)]; ri = dict((n_, i) for i, n_ in enumerate(names))
    ents = ["e%d" % i for i in range(8)]; graph = C.Graph(random_triples(rng, ents, names, 16), ri); mj = random_model_json(rng, R, L, names)
    path = os.path.join(tempfile.mkdtemp(), "m.json"); json.dump(mj, open(path, "w")); model = C.load_model(path); sc = C.MaxScorer(model)
    beta = float(10 ** rng.uniform(-4, -1.5))
    attn = dict((q, ([list(r) for r in model["q"][q][0]] + [[0.0] * model["num_operator"]], [list(m) for m in model["q"][q][1]])) for q in model["q"])
    cons, raw = max_rules.extract_all(attn, beta)
    for qid in model["q"]:
        for start in range(graph.n):
            checked += 1
            bad += not np.array_equal(sc.vector(graph, qid, start) > beta, C.derive_with_rules([b_ for b_, _ in cons[qid]], graph, start))
check("rules extracted with gamma = beta derive exactly the facts the model classifies positive (all heads incl. inverse)", bad == 0, "(%d (head,start) pairs)" % checked)
try:
    max_rules.extract_all(attn, 0.0, max_raw_per_query=5); raised = False
except RuntimeError:
    raised = True
check("extract_all limit guard raises RuntimeError", raised)

# ------------------------------------------------------------------ 8 printed rules identical to the original print_rules (verbatim copy)
def original_print_rules(q_id, rules, parser, query_is_language):
    if len(rules) == 0:
        return []
    if not query_is_language:
        query = parser["query"][q_id]
    else:
        query = parser["query"](q_id)
    max_w = rules[0][1]
    rules = [[rule[0], rule[1], rule[1] / max_w] for rule in rules]
    printed_rules = []
    for rule, w, w_normalized in rules:
        if len(rule) == 0:
            printed_rules.append("%0.3f (%0.3f)\t%s(B, A) <-- equal(B, A)" % (w, w_normalized, query))
        else:
            lvars = [chr(i + 65) for i in range(1 + len(rule))]
            printed_rule = "%0.3f (%0.3f)\t%s(%c, %c) <-- " % (w, w_normalized, query, lvars[-1], lvars[0])
            for i, literal in enumerate(rule):
                if not query_is_language:
                    literal_name = parser["operator"][q_id][literal]
                else:
                    literal_name = parser["operator"][literal]
                printed_rule += "%s(%c, %c), " % (literal_name, lvars[i + 1], lvars[i])
            printed_rules.append(printed_rule[0:-2])
    return printed_rules
rng = np.random.RandomState(9); same = True
parser = {"query": {0: "likes", 1: "inv_likes"}, "operator": {0: {0: "likes", 1: "inv_likes", 2: "knows", 3: "inv_knows"}, 1: {0: "likes", 1: "inv_likes", 2: "knows", 3: "inv_knows"}}}
for _ in range(100):
    rules = sorted([([int(x) for x in rng.randint(0, 4, size=rng.randint(0, 4))], float(rng.rand())) for _ in range(rng.randint(0, 6))], key=lambda x: -x[1])
    same &= original_print_rules(1, rules, parser, False) == max_rules.print_rules_compat(1, rules, parser, False)
check("print_rules_compat == original utils.print_rules (100 random rule lists, incl. empty-body rules)", same)

# ------------------------------------------------------------------ 9 training-dataset builder
rng = np.random.RandomState(11); ents = ["m%d" % i for i in range(60)]; rl = ["rel%d" % i for i in range(12)]
Tt = random_triples(rng, ents, rl[:10], 150); Vv = random_triples(rng, ents, rl[:9], 20)
Tt += [("m1", "rel10", "m2"), ("m3", "rel11", "m4")]; Tt = sorted(set(Tt))
out = tempfile.mkdtemp(); TI, TM, meta = C.build_training_dataset(os.path.join(out, "d"), Tt, Vv, 0.75, 42)
rd = lambda f: C.read_triples(os.path.join(out, "d", f))
check("dataset folder: facts = T_I, train = T_M, valid = V, original file names", rd("facts.txt") == TI and rd("train.txt") == TM and rd("valid.txt") == Vv)
cov = [tuple(x) for x in meta["coverage_triples"]]
check("every predicate of T u V occurs in train.txt or test.txt (attentions can be extracted for all)",
      set(r for _, r, _ in Tt + Vv) <= set(r for _, r, _ in rd("train.txt") + rd("test.txt")) and rd("test.txt") == Vv + cov)
check("coverage triples are existing facts of T_I", all(c in set(TI) for c in cov))

# ------------------------------------------------------------------ 10 whole protocol with a stand-in trained model
rng = np.random.RandomState(21)
names = ["r%d" % i for i in range(5)]; ri = dict((n_, i) for i, n_ in enumerate(names))
ents_T = ["t%d" % i for i in range(40)]; ents_S = ["s%d" % i for i in range(30)]
bench = {"T": random_triples(rng, ents_T, names, 120), "V": random_triples(rng, ents_T, names, 25),
         "S_I": random_triples(rng, ents_S, names, 70), "S_M": random_triples(rng, ents_S, names, 12)}
bench["V"] = [x for x in bench["V"] if x not in set(bench["T"])]; bench["S_M"] = [x for x in bench["S_M"] if x not in set(bench["S_I"])]
mj = random_model_json(rng, 5, 3, names, sharp=3.0)
od = tempfile.mkdtemp(); mp = os.path.join(od, "model_AB.json"); json.dump(mj, open(mp, "w"))
tt = os.path.join(od, "training_time.json"); json.dump({"train_wall_clock_minutes": 1.5}, open(tt, "w"))
res = C.run_protocol(bench, mp, os.path.join(od, "cls"), seed=42, training_time_json=tt)
files = sorted(os.listdir(os.path.join(od, "cls")))
check("run_protocol writes examples+scores, threshold, metrics, rules (txt/pckl/raw) ",
      set(["valid_examples_scores.tsv", "test_examples_scores.tsv", "threshold.json", "classification_metrics.json", "rules_beta.txt", "rules_beta.pckl", "rules_beta_raw.pckl"]) <= set(files), str(files))
rows = [l.rstrip("\n").split("\t") for l in open(os.path.join(od, "cls", "test_examples_scores.tsv"))][1:]
yt = np.array([int(r[3]) for r in rows]); st = np.array([float(r[4]) for r in rows]); beta = json.load(open(os.path.join(od, "cls", "threshold.json")))["beta"]
mm = C.metrics_at(yt, st, beta)
check("metrics in classification_metrics.json are reproducible from the saved test scores/labels and beta",
      abs(res["Precision (%)"] - 100 * mm["precision"]) < 1e-9 and abs(res["Recall (%)"] - 100 * mm["recall"]) < 1e-9 and
      abs(res["Accuracy (%)"] - 100 * mm["accuracy"]) < 1e-9 and abs(res["F1 (%)"] - 100 * mm["f1"]) < 1e-9 and abs(res["AUC-PR (%)"] - 100 * C.auc_pr(yt, st)) < 1e-9)
check("test set = |S_M| positives + |S_M| negatives; negatives are not facts of S", yt.sum() == len(bench["S_M"]) == (len(yt) - yt.sum())
      and not any((r[0], r[1], r[2]) in set(bench["S_I"]) | set(bench["S_M"]) for r in rows if r[3] == "0"))
check("training time is taken from training_time.json", abs(res["Training time (min)"] - 1.5) < 1e-12)
d = res["details"]["rules"]
check("rules at gamma = beta reproduce the model's predictions on every test query (Theorem 3 on the protocol output)", d["faithful_expected"] and d["faithfulness_disagreeing_queries"] == 0 and d["faithfulness_test_queries"] > 0, str(d))
res2 = C.run_protocol(bench, mp, os.path.join(od, "cls_small"), seed=42, training_time_json=tt, max_raw_per_query=40)
d2 = res2["details"]["rules"]
check("infeasible enumeration at gamma = beta: gamma is raised (sound, flagged not faithful), metrics are still saved",
      (not d2["faithful_expected"]) and d2["gamma_used"] > d2["beta"] and d2["note"] and os.path.exists(os.path.join(od, "cls_small", "classification_metrics.json")), str({k: d2[k] for k in ("beta", "gamma_used", "faithful_expected")}))
lines = open(os.path.join(od, "cls", "rules_beta.txt")).read().splitlines()
import re
check("rules_beta.txt lines have the original format '<w> (<w/max>)<TAB>Head(X, Y) <-- Body, ...'", len(lines) > 0 and all(re.match(r"^\d\.\d{3} \(\d\.\d{3}\)\t\S+\([A-Z], [A-Z]\) <-- .+$", l) for l in lines))
cons = pickle.load(open(os.path.join(od, "cls", "rules_beta.pckl"), "rb")); raw = pickle.load(open(os.path.join(od, "cls", "rules_beta_raw.pckl"), "rb"))
check("rules_beta.pckl is {query: [(body, weight)]} with unique bodies; raw keeps every unfolding",
      all(len(set(tuple(b) for b, _ in v)) == len(v) for v in cons.values()) and sum(map(len, raw.values())) >= sum(map(len, cons.values())))
try:
    bad_b = dict(bench); bad_b["S_M"] = bench["S_M"] + [("s1", "unknown_rel", "s2")]; C.run_protocol(bad_b, mp, os.path.join(od, "x")); raised = False
except RuntimeError:
    raised = True
check("unknown predicate -> clear error (no silent fallback)", raised)

# ------------------------------------------------------------------ 11 comparison table
meas = {"Precision (%)": 31.2, "Recall (%)": 12.0, "Accuracy (%)": 38.0, "F1 (%)": 23.5, "AUC-PR (%)": 40.0, "Training time (min)": 3.3}
rows = C.comparison_rows(meas); byk = dict((r["Metric"], r) for r in rows)
check("comparison: differences are ours - paper", abs(byk["Precision (%)"]["Difference (ours - paper)"] - 0.5) < 1e-9 and abs(byk["Recall (%)"]["Difference (ours - paper)"] + 7.0) < 1e-9)
check("comparison: interpretation text follows the size/sign of the difference",
      "within 2 points" in byk["Precision (%)"]["Interpretation"] and "below" in byk["Recall (%)"]["Interpretation"] and "above" in byk["AUC-PR (%)"]["Interpretation"] and "comparable" in byk["Training time (min)"]["Interpretation"])
check("comparison: paper numbers are the published Table 3 Max-Neural-LP / FB15K-237 v1 values", C.PAPER_MAX == {"Precision (%)": 30.7, "Recall (%)": 19.0, "Accuracy (%)": 38.0, "F1 (%)": 23.5, "AUC-PR (%)": 25.4, "Training time (min)": 3.3})

print("\n%s" % ("ALL CLASSIFICATION TESTS PASSED" if not FAILS else "FAILED: %s" % FAILS))
sys.exit(1 if FAILS else 0)