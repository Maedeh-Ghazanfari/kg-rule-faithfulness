"""NumPy-only tests (no TensorFlow): the paper's math, rule extraction, consolidation, faithfulness.
Run with python3 (Colab kernel) or python2.  Exit code 0 = all passed."""
from __future__ import print_function
import os, sys, itertools
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "src"))
import maxnlp_reference as ref
import max_rules

FAILS = []
def check(name, ok, info=""):
    print("[%s] %s %s" % ("PASS" if ok else "FAIL", name, info))
    if not ok: FAILS.append(name)

# --- verbatim copy of the ORIGINAL utils.list_rules (NeuralLP baseline), for contrast only
def original_list_rules(attn_ops, attn_mems, the):
    num_step = len(attn_ops)
    paths = dict((t + 1, []) for t in range(num_step))
    paths[0] = [([], 1.)]
    for t in range(num_step):
        for m, attn_mem in enumerate(attn_mems[t]):
            for p, w in paths[m]:
                paths[t + 1].append((p, w * attn_mem))
        if t < num_step - 1:
            new_paths = []
            for o, attn_op in enumerate(attn_ops[t]):
                for p, w in paths[t + 1]:
                    if w * attn_op > the:
                        new_paths.append((p + [o], w * attn_op))
            paths[t + 1] = new_paths
    # original line is  min([the], max([...]))  - with numpy float32 weights under python 2 this behaves as
    # min(the, max weight): the threshold is lowered so that at least the top rule survives
    this_the = min(the, max([w for (_, w) in paths[num_step]]))
    final_paths = [x for x in paths[num_step] if x[1] >= this_the]
    final_paths.sort(key=lambda x: x[1], reverse=True)
    return final_paths

def random_model(rng, delta=3, L=2, sharp=2.0):
    A = ref.softmax(rng.normal(size=(delta, delta, L + 1)) * sharp, axis=1)
    B = np.zeros((delta, L + 2, L + 2))
    for h in range(delta):
        for l in range(1, L + 2):
            B[h, l, 1:l + 1] = ref.softmax(rng.normal(size=l) * sharp, axis=0)
    return A, B

def attn_lists(A, B, h, L):
    """the lists the TF model exposes: attn_ops[t][k], attn_mems[t][l'] (t = 0..L)"""
    ops = [list(A[h, :, t + 1]) for t in range(L)] + [[0.0] * A.shape[1]]      # last step has no operator
    mems = [list(B[h, t + 1, 1:t + 2]) for t in range(L + 1)]
    return ops, mems

# 1 --------------------------------------------------------------- sum != max on the paper's example
res = ref.theorem2_example()
check("Theorem-2 example: sum-NeuralLP gives 0.5 on D1 and 1.0 on D2 (different)",
      abs(res[("sum", "D1")][0] - 0.5) < 1e-12 and abs(res[("sum", "D2")][0] - 1.0) < 1e-12)
check("Theorem-2 example: max-NeuralLP gives 0.5 on both D1 and D2",
      abs(res[("max", "D1")][0] - 0.5) < 1e-12 and abs(res[("max", "D2")][0] - 0.5) < 1e-12)

# 2 --------------------------------------------------------------- extraction == Algorithm 1
rng = np.random.default_rng(7)
bad = 0; T = 200
for _ in range(T):
    delta, L = 3, int(rng.integers(1, 4))
    A, B = random_model(rng, delta, L)
    gamma = float(10 ** rng.uniform(-5, -1.5))
    for h in range(delta):
        ops, mems = attn_lists(A, B, h, L)
        mine = sorted((tuple(b), round(w, 12)) for b, w, _ in max_rules.enumerate_raw_rules(ops, mems, gamma))
        orac = sorted((tuple(r), round(s, 12)) for hh, r, s in ref.extract_rules(A, B, L, gamma) if hh == h)
        bad += mine != orac
check("enumerate_raw_rules == Algorithm 1 (same multiset of (body, weight)), %d random cases" % T, bad == 0, "mismatches=%d" % bad)

# 3 --------------------------------------------------------------- consolidation = max over unfoldings
rng = np.random.default_rng(8); bad = 0; dups = 0; T = 200
for _ in range(T):
    A, B = random_model(rng, 3, 3); ops, mems = attn_lists(A, B, 0, 3)
    raw = max_rules.enumerate_raw_rules(ops, mems, 1e-4)
    cons = dict((tuple(b), w) for b, w in max_rules.consolidate_max(raw))
    exp = {}
    for b, w, lam in raw: exp[tuple(b)] = max(exp.get(tuple(b), 0.0), w)
    bad += cons != exp
    dups += len(raw) - len(exp)
check("consolidate_max: weight = max over unfoldings; raw entries untouched", bad == 0, "(%d duplicate entries merged in total)" % dups)

# 4 --------------------------------------------------------------- faithfulness with gamma == beta
def run_faithfulness(mode, trials=300, seed=0):
    rng = np.random.default_rng(seed); ok = unsound = incomplete = 0
    for _ in range(trials):
        delta, L, n = 3, 2, 6
        A, B = random_model(rng, delta, L)
        Ms = [(rng.random((n, n)) < 0.25).astype(float) for _ in range(delta)]
        beta = float(10 ** rng.uniform(-4, -1))
        TM = ref.predict(A, B, Ms, L, beta, mode)
        rules = []
        for h in range(delta):
            ops, mems = attn_lists(A, B, h, L)
            rules += [(h, body, w) for body, w in max_rules.list_rules_max(ops, mems, beta)]   # gamma = beta
        TR = ref.apply_rules(rules, Ms, delta)
        ok += int((TM == TR).all()); unsound += int((TR & ~TM).any()); incomplete += int((TM & ~TR).any())
    return ok, unsound, incomplete, trials
ok, uns, inc, t = run_faithfulness("max")
check("max-NeuralLP: extracted rules (gamma=beta) reproduce the model's predictions exactly", ok == t, "faithful %d/%d, unsound %d, incomplete %d" % (ok, t, uns, inc))
ok, uns, inc, t = run_faithfulness("sum")
check("contrast, sum-NeuralLP: rules are sound but NOT complete (Theorem 1)", uns == 0 and inc > 0, "faithful %d/%d, unsound %d, incomplete %d" % (ok, t, uns, inc))

# 5 --------------------------------------------------------------- fixed gamma vs the original adaptive threshold
ops = [[0.5, 0.5], [0.0, 0.0]]; mems = [[1.0], [0.2, 0.8]]          # every rule weight is <= 0.4
gamma = 0.5
orig = original_list_rules(ops, mems, gamma)
mine = max_rules.list_rules_max(ops, mems, gamma)
check("original list_rules adds the top rule even below the threshold; list_rules_max does not",
      len(orig) >= 1 and max(w for _, w in orig) <= gamma and mine == [], "orig=%s mine=%s" % (orig, mine))

print("\n%s" % ("ALL NUMPY TESTS PASSED" if not FAILS else "FAILED: %s" % FAILS))
sys.exit(1 if FAILS else 0)