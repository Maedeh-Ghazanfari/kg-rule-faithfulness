"""
Stage-0 reference oracle (NumPy only, dense, tiny graphs) for
  Tena Cucala, Cuenca Grau, Motik (KR 2022), "Faithful Approaches to Rule Learning".

Implements, exactly as written in the paper:
  sum-NeuralLP : eq. (3), (4)
  max-NeuralLP : eq. (16), (17) with the max-product of Definition 4
  Algorithm 1  : rule extraction (threshold gamma)
and the checks of Theorem 2 (paper's counter-example) and Theorem 3 / Theorem 1.

Indexing follows the paper:  A[h,k,l] (l = 1..L),  B[h,l,lp1] with lp1 = l'+1.
Relations k are 0-based here (paper: 1-based); levels l are 1-based as in the paper.
Chain-rule body kappa = [k1..kn] is ordered from x0 (the query's 2nd argument) outward.
"""
import itertools
import numpy as np


def maxprod_mat_vec(M, v):
    """(M (x) v)[p] = max_t M[p,t] * v[t]   (Definition 4, matrix-vector case)."""
    return np.max(M * v[None, :], axis=1)


def forward(A, B, Ms, h, j, L, mode):
    """Return u^{L+1} (vector over entities) for query head h, 2nd argument j."""
    n = Ms[0].shape[0]
    u = [None] * (L + 2)
    u[0] = np.zeros(n); u[0][j] = 1.0
    delta = len(Ms)
    for l in range(1, L + 1):
        if mode == "sum":                                   # eq. (3)
            mix = sum(B[h, l, lp + 1] * u[lp] for lp in range(l))
            u[l] = sum(A[h, k, l] * (Ms[k] @ mix) for k in range(delta))
        else:                                               # eq. (16)
            cand = [A[h, k, l] * B[h, l, lp + 1] * maxprod_mat_vec(Ms[k], u[lp])
                    for k in range(delta) for lp in range(l)]
            u[l] = np.max(cand, axis=0)
    if mode == "sum":                                       # eq. (4)
        return sum(B[h, L + 1, l + 1] * u[l] for l in range(L + 1))
    return np.max([B[h, L + 1, l + 1] * u[l] for l in range(L + 1)], axis=0)   # eq. (17)


def predict(A, B, Ms, L, beta, mode):
    """T_M(D) as a boolean tensor [h, i, j]."""
    delta, n = len(Ms), Ms[0].shape[0]
    out = np.zeros((delta, n, n), bool)
    for h in range(delta):
        for j in range(n):
            out[h, :, j] = forward(A, B, Ms, h, j, L, mode) > beta
    return out


def extract_rules(A, B, L, gamma):
    """Algorithm 1 -> list of (h, kappa, score s)."""
    delta = A.shape[0]
    rules = []
    for h in range(delta):
        R = {0: [(1.0, [])]}
        for l in range(1, L + 2):
            Rhat = []
            for lp in range(1, l + 1):                       # l' in {1..l}
                for s, rho in R[lp - 1]:
                    Rhat.append((s * B[h, l, lp], rho))
            if l <= L:
                R[l] = [(s * A[h, k, l], rho + [k]) for s, rho in Rhat for k in range(delta)]
            else:
                R[l] = Rhat
        rules += [(h, rho, s) for s, rho in R[L + 1] if s > gamma]
    return rules


def apply_rules(rules, Ms, delta):
    """T_R(D): derive R_h(c_i,c_j) iff some rule body matches (Boolean composition)."""
    n = Ms[0].shape[0]
    out = np.zeros((delta, n, n), bool)
    for h, kappa, _ in rules:
        for j in range(n):
            v = np.zeros(n); v[j] = 1.0
            for k in kappa:
                v = (Ms[k] @ v > 0).astype(float)
            out[h, :, j] |= v > 0
    return out


def softmax(x, axis):
    e = np.exp(x - x.max(axis=axis, keepdims=True)); return e / e.sum(axis=axis, keepdims=True)


# ---------------------------------------------------------------- Theorem 2 example
def theorem2_example():
    delta, L, beta = 2, 2, 0.75
    A = np.zeros((delta, delta, L + 1)); B = np.zeros((delta, L + 2, L + 2))
    A[0, 1, 1] = 0.5; A[0, 1, 2] = 1.0           # a_{1,2,1}, a_{1,2,2}
    B[0, 1, 1] = B[0, 2, 2] = B[0, 3, 3] = 1.0   # b_{1,1,1}, b_{1,2,2}, b_{1,3,3}
    ents = {"a": 0, "b": 1, "c": 2, "d": 3}
    def dataset(facts):
        Ms = [np.zeros((4, 4)) for _ in range(delta)]
        for (x, y) in facts: Ms[1][ents[x], ents[y]] = 1.0     # R2(x,y)
        return Ms
    D1 = dataset([("a", "b"), ("b", "d")])
    D2 = dataset([("a", "b"), ("b", "d"), ("a", "c"), ("c", "d")])
    res = {}
    for mode in ("sum", "max"):
        for name, D in (("D1", D1), ("D2", D2)):
            u = forward(A, B, D, 0, ents["d"], L, mode)[ents["a"]]
            res[(mode, name)] = (u, u > beta)
    return res


# ---------------------------------------------------------------- Theorems 1 & 3, randomised
def random_check(trials=300, seed=0):
    rng = np.random.default_rng(seed)
    stats = {m: dict(faithful=0, unsound=0, incomplete=0) for m in ("sum", "max")}
    for _ in range(trials):
        delta, L, n = 3, 2, 6
        A = softmax(rng.normal(size=(delta, delta, L + 1)) * 2, axis=1)      # softmax over k
        B = np.zeros((delta, L + 2, L + 2))
        for h in range(delta):
            for l in range(1, L + 2):
                B[h, l, 1:l + 1] = softmax(rng.normal(size=l) * 2, axis=0)   # softmax over l'
        Ms = [(rng.random((n, n)) < 0.25).astype(float) for _ in range(delta)]
        beta = float(10 ** rng.uniform(-4, -1))
        for mode in ("sum", "max"):
            TM = predict(A, B, Ms, L, beta, mode)
            TR = apply_rules(extract_rules(A, B, L, beta), Ms, delta)         # gamma = beta
            stats[mode]["unsound"] += int((TR & ~TM).any())
            stats[mode]["incomplete"] += int((TM & ~TR).any())
            stats[mode]["faithful"] += int((TM == TR).all())
    return trials, stats


if __name__ == "__main__":
    print("== Theorem 2 example (beta = 0.75): u^{L+1} for R1(a,d), and 'predicted?' ==")
    for (mode, name), (u, p) in theorem2_example().items():
        print(f"  {mode}-NeuralLP on {name}: u = {u:.2f}  predicted = {bool(p)}")
    t, s = random_check()
    print(f"\n== Random check, gamma = beta, {t} random models/datasets (delta=3, L=2, n=6) ==")
    for m, d in s.items():
        print(f"  {m}: faithful {d['faithful']}/{t} | runs with unsound rules {d['unsound']} | runs with incompleteness {d['incomplete']}")