"""TensorFlow tests of the max-product backends and of the three-call patch.  Run INSIDE the
Python 2.7 / TF 1.0.1 environment.  Writes tests/backend_status.json (which backends pass every
check, and how long one reasoning step takes on a UMLS-sized problem) so the notebook can pick the
fastest correct backend.  Exit code 0 = the dense reference backend passed everything."""
from __future__ import print_function
import os, sys, json, time
import numpy as np
import tensorflow as tf
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import max_ops

IMPLS = ["dense", "segment_unsorted", "segment_sorted"]
STATUS = dict((i, True) for i in IMPLS)
FAILED = []

def check(name, ok, info="", impl="dense"):
    print("[%s] %-16s %s %s" % ("PASS" if ok else "FAIL", impl, name, info))
    if not ok:
        STATUS[impl] = False
        FAILED.append("%s/%s" % (impl, name))

def sess_graph():
    g = tf.Graph()
    return g, tf.Session(graph=g)

def np_maxprod(M, X):
    return np.max(M[:, :, None] * X[None, :, :], axis=1)

def sp_value(idx, shape, vals=None):
    vals = np.ones(len(idx), np.float32) if vals is None else vals
    return tf.SparseTensorValue(np.asarray(idx, np.int64).reshape(-1, 2), vals, np.array(shape, np.int64))

# ----------------------------------------------------------------------------- hand-checkable data
IDX = np.array([[3, 0], [0, 2], [1, 2], [0, 1]], dtype=np.int64)         # deliberately NOT sorted
SHAPE = (6, 4)                                                              # rows 2, 4, 5 have no entries
M = np.zeros(SHAPE, np.float32); M[IDX[:, 0], IDX[:, 1]] = 1.0
X = np.array([[0.5, 1.0], [0.2, 0.0], [0.4, 0.3], [0.0, 0.9]], np.float32)
# row0 = {x[1], x[2]}: sum [0.6, 0.3]  vs  max [0.4, 0.3]   <- sum and max differ here
EXPECT_MAX = np.array([[0.4, 0.3], [0.4, 0.3], [0, 0], [0.5, 1.0], [0, 0], [0, 0]], np.float32)
EXPECT_SUM = np.array([[0.6, 0.3], [0.4, 0.3], [0, 0], [0.5, 1.0], [0, 0], [0, 0]], np.float32)

for impl in IMPLS:
    try:
        g, s = sess_graph()
        with g.as_default():
            sp = tf.sparse_placeholder(tf.float32); x = tf.placeholder(tf.float32, [None, None])
            mx = max_ops.max_sparse_dense(sp, x, impl)
            sm = tf.sparse_tensor_dense_matmul(sp, x)
        out_max, out_sum = s.run([mx, sm], {sp: sp_value(IDX, SHAPE), x: X})
        check("values: max-product equals the hand-computed result", np.allclose(out_max, EXPECT_MAX, atol=1e-6), impl=impl)
        check("shape is [rows, cols] incl. empty rows", out_max.shape == (6, 2), str(out_max.shape), impl=impl)
        check("sum path (tf.sparse_tensor_dense_matmul) equals hand-computed sum", np.allclose(out_sum, EXPECT_SUM, atol=1e-6), impl=impl)
        check("max differs from sum on this example (row 0, col 0: 0.4 vs 0.6)", abs(out_max[0, 0] - out_sum[0, 0]) > 0.1, impl=impl)
    except Exception as e:
        check("values (exception: %s)" % str(e)[:200], False, impl=impl)

    try:   # transposed sparse tensor = inverse relation
        g, s = sess_graph()
        with g.as_default():
            sp = tf.sparse_placeholder(tf.float32); x2 = tf.placeholder(tf.float32, [None, None])
            out = max_ops.max_sparse_dense(tf.sparse_transpose(sp), x2, impl)
        X2 = np.random.RandomState(0).rand(6, 3).astype(np.float32)
        got = s.run(out, {sp: sp_value(IDX, SHAPE), x2: X2})
        check("transposed sparse operator (inverse relation)", np.allclose(got, np_maxprod(M.T, X2), atol=1e-6), impl=impl)
    except Exception as e:
        check("transposed sparse operator (exception: %s)" % str(e)[:200], False, impl=impl)

    try:   # relation without any fact
        g, s = sess_graph()
        with g.as_default():
            sp = tf.sparse_placeholder(tf.float32); x3 = tf.placeholder(tf.float32, [None, None])
            out = max_ops.max_sparse_dense(sp, x3, impl)
        got = s.run(out, {sp: sp_value(np.zeros((0, 2), np.int64), (5, 4)), x3: X})
        check("operator with no facts -> zeros [5, 2]", got.shape == (5, 2) and not got.any(), impl=impl)
    except Exception as e:
        check("operator with no facts (exception: %s)" % str(e)[:200], False, impl=impl)

    try:   # gradient
        g, s = sess_graph()
        with g.as_default():
            sp = tf.sparse_placeholder(tf.float32)
            # Fixed feature dimensions let TF 1.0.1 materialize the sparse
            # IndexedSlices gradient as a dense tensor for the hand-check below.
            xv = tf.placeholder(tf.float32, [SHAPE[1], X.shape[1]])
            w = tf.constant(np.arange(1, 13, dtype=np.float32).reshape(6, 2))
            loss_max = tf.reduce_sum(w * max_ops.max_sparse_dense(sp, xv, impl))
            loss_sum = tf.reduce_sum(w * tf.sparse_tensor_dense_matmul(sp, xv))
            gmax_raw = tf.gradients(loss_max, xv)[0]
            gsum_raw = tf.gradients(loss_sum, xv)[0]
            gmax = tf.convert_to_tensor(gmax_raw) if gmax_raw is not None else None
            gsum = tf.convert_to_tensor(gsum_raw) if gsum_raw is not None else None
            if gmax is not None: gmax.set_shape(xv.get_shape())
            if gsum is not None: gsum.set_shape(xv.get_shape())
        check("gradient is connected (not None)", gmax is not None and gsum is not None, impl=impl)
        gm, gs = s.run([gmax, gsum], {sp: sp_value(IDX, SHAPE), xv: X})
        gm = np.asarray(gm)
        hand = np.array([[7, 8], [0, 0], [4, 6], [0, 0]], np.float32)   # only the arg-max entries get gradient
        check("max gradient flows only to the winning entries (hand-derived)", np.allclose(gm, hand, atol=1e-6), impl=impl)
        check("sum gradient (contrast) also reaches the losing entry x[1,:]", abs(np.asarray(gs)[1, 0]) > 0, impl=impl)
    except Exception as e:
        check("gradient (exception: %s)" % str(e)[:200], False, impl=impl)

# ----------------------------------------------------------------------------- patch on a toy reasoning loop
def toy_reasoning(tails, attn_ops, attn_mems, db, num_step, num_operator, n):
    """Mirrors the structure of the NeuralLP loop (memory read, per-operator sparse product, sum over operators)."""
    memories = tf.expand_dims(tf.one_hot(tails, n), 1)
    predictions = None
    for t in range(num_step):
        memory_read = tf.squeeze(tf.matmul(tf.expand_dims(attn_mems[t], 1), memories), [1])
        if t < num_step - 1:
            results = []
            memory_read = tf.transpose(memory_read)
            for r in range(num_operator // 2):
                for op_matrix, op_attn in zip([db[r], tf.sparse_transpose(db[r])],
                                              [attn_ops[t][:, r], attn_ops[t][:, r + num_operator // 2]]):
                    product = tf.sparse_tensor_dense_matmul(op_matrix, memory_read)
                    results.append(tf.transpose(product * op_attn))
            added = tf.add_n(results)
            memories = tf.concat([memories, tf.expand_dims(added, 1)], 1)
        else:
            predictions = memory_read
    return predictions

def np_forward(tail, a_ops, a_mems, Ms_ops, num_step, mode):
    """literal eq. (3)/(4) (sum) or (16)/(17) (max); a_ops[t][k], a_mems[t][l'] for ONE query"""
    n = Ms_ops[0].shape[0]
    u = [np.eye(n)[tail]]
    for t in range(num_step - 1):
        if mode == "max":
            cand = [a_ops[t][k] * a_mems[t][lp] * np.max(Mk * u[lp][None, :], axis=1)
                    for k, Mk in enumerate(Ms_ops) for lp in range(t + 1)]
            u.append(np.max(cand, axis=0))
        else:
            mix = sum(a_mems[t][lp] * u[lp] for lp in range(t + 1))
            u.append(sum(a_ops[t][k] * Mk.dot(mix) for k, Mk in enumerate(Ms_ops)))
    last = [a_mems[num_step - 1][l] * u[l] for l in range(num_step)]
    return np.max(last, axis=0) if mode == "max" else sum(last)

def softmax(z):
    e = np.exp(z - z.max(-1, keepdims=True)); return e / e.sum(-1, keepdims=True)

rs = np.random.RandomState(3)
n, R, num_step, B, H = 7, 3, 3, 4, 5
num_operator = 2 * R
facts = [(rs.rand(n, n) < 0.3).astype(np.float32) for _ in range(R)]
Ms_ops = [f.astype(np.float64) for f in facts] + [f.T.astype(np.float64) for f in facts]
tails = rs.randint(0, n, size=B).astype(np.int32)
A_ops = [softmax(rs.randn(B, num_operator) * 2).astype(np.float32) for _ in range(num_step)]
A_mem = [softmax(rs.randn(B, t + 1) * 2).astype(np.float32) for t in range(num_step)]
W = rs.rand(B, n).astype(np.float32)
Q = rs.randn(B, 1, H).astype(np.float32); K = rs.randn(B, H, 3).astype(np.float32)   # controller-like operands

for impl in IMPLS:
    try:
        g, s = sess_graph()
        with g.as_default():
            t_ph = tf.placeholder(tf.int32, [None])
            ops_ph = [tf.placeholder(tf.float32, [None, num_operator]) for _ in range(num_step)]
            mem_ph = [tf.placeholder(tf.float32, [None, t + 1]) for t in range(num_step)]
            db = [tf.sparse_placeholder(tf.float32) for _ in range(R)]
            q_ph = tf.placeholder(tf.float32, [None, 1, H]); k_ph = tf.placeholder(tf.float32, [None, H, 3])
            orig = (tf.sparse_tensor_dense_matmul, tf.add_n, tf.matmul)
            pred_sum = toy_reasoning(t_ph, ops_ph, mem_ph, db, num_step, num_operator, n)     # unpatched = NeuralLP
            with max_ops.MaxPatch(num_step, num_operator, impl) as p:
                ctrl = tf.matmul(q_ph, k_ph)          # rank-3 x rank-3 that is NOT a memory read (dot-product attention)
                pred_max = toy_reasoning(t_ph, ops_ph, mem_ph, db, num_step, num_operator, n)
            restored = (tf.sparse_tensor_dense_matmul, tf.add_n, tf.matmul) == orig
            loss = tf.reduce_sum(pred_max * W)
            grads = tf.gradients(loss, ops_ph[:num_step - 1] + mem_ph)
        feed = {t_ph: tails, q_ph: Q, k_ph: K}
        for t in range(num_step): feed[ops_ph[t]] = A_ops[t]; feed[mem_ph[t]] = A_mem[t]
        for r in range(R):
            feed[db[r]] = sp_value(np.argwhere(facts[r] > 0), (n, n))
        pm, ps, gr, cv = s.run([pred_max, pred_sum, grads, ctrl], feed)
        check("patch replaced the expected number of calls", p.counts() == p.expected(), str(p.counts()), impl=impl)
        p.check()
        check("controller-like rank-3 matmul [B,1,H]x[B,H,3] is NOT turned into a max (dot product kept)",
              np.allclose(cv, np.matmul(Q, K), atol=1e-5) and sum(1 for m in p.matmul3 if not m["replaced"]) == 1, impl=impl)
        check("patch restores tf.sparse_tensor_dense_matmul / tf.add_n / tf.matmul on exit", restored, impl=impl)
        a64 = lambda L, b: [L[t][b].astype(np.float64) for t in range(num_step)]
        ref_max = np.array([np_forward(tails[b], a64(A_ops, b), a64(A_mem, b), Ms_ops, num_step, "max") for b in range(B)])
        ref_sum = np.array([np_forward(tails[b], a64(A_ops, b), a64(A_mem, b), Ms_ops, num_step, "sum") for b in range(B)])
        check("patched graph == literal eq. (16)/(17)  (max |diff| %.2e)" % np.abs(pm - ref_max).max(),
              np.allclose(pm, ref_max, atol=1e-5), impl=impl)
        check("unpatched graph == literal eq. (3)/(4)  (sum path still works, max |diff| %.2e)" % np.abs(ps - ref_sum).max(),
              np.allclose(ps, ref_sum, atol=1e-5), impl=impl)
        check("max and sum give different predictions on this model", np.abs(pm - ps).max() > 1e-3, impl=impl)
        check("all attention gradients are connected", all(x is not None for x in grads), impl=impl)
        def loss_np(ops_list, mem_list):
            return sum((W[b] * np_forward(tails[b], [ops_list[t][b] for t in range(num_step)],
                                          [mem_list[t][b] for t in range(num_step)], Ms_ops, num_step, "max")).sum()
                       for b in range(B))
        ops64 = [a.astype(np.float64) for a in A_ops]; mem64 = [a.astype(np.float64) for a in A_mem]
        worst = 0.0
        flat = [("ops", t) for t in range(num_step - 1)] + [("mem", t) for t in range(num_step)]
        for gi, (kind, t) in enumerate(flat):
            base = ops64[t] if kind == "ops" else mem64[t]
            num = np.zeros_like(base)
            for idx in np.ndindex(*base.shape):
                for sgn in (+1, -1):
                    pert = base.copy(); pert[idx] += sgn * 1e-5
                    o = [x.copy() for x in ops64]; m_ = [x.copy() for x in mem64]
                    (o if kind == "ops" else m_)[t] = pert
                    num[idx] += sgn * loss_np(o, m_) / 2e-5
            gg = gr[gi]
            gg = gg if isinstance(gg, np.ndarray) else np.asarray(gg)
            worst = max(worst, np.abs(num - gg).max())
        check("attention gradients match finite differences of eq. (16)/(17)  (max |diff| %.2e)" % worst, worst < 2e-3, impl=impl)
    except Exception as e:
        import traceback; traceback.print_exc()
        check("patched toy reasoning (exception: %s)" % str(e)[:200], False, impl=impl)

# mismatching structure must be detected, not silently accepted
try:
    p = max_ops.MaxPatch(num_step + 1, num_operator, "dense")
    g, s = sess_graph()
    with g.as_default():
        t_ph = tf.placeholder(tf.int32, [None]); db = [tf.sparse_placeholder(tf.float32) for _ in range(R)]
        ops_ph = [tf.placeholder(tf.float32, [None, num_operator]) for _ in range(num_step)]
        mem_ph = [tf.placeholder(tf.float32, [None, t + 1]) for t in range(num_step)]
        with p:
            toy_reasoning(t_ph, ops_ph, mem_ph, db, num_step, num_operator, n)
    try:
        p.check(); detected = False
    except RuntimeError:
        detected = True
    check("MaxPatch.check() raises when the graph structure does not match", detected)
except Exception as e:
    check("structure-mismatch detection (exception: %s)" % str(e)[:200], False)

# ----------------------------------------------------------------------------- speed on a UMLS-sized step
def bench(impl, n=135, K=92, B=64, nnz=90, repeats=3):
    rs = np.random.RandomState(1)
    g, s = sess_graph()
    with g.as_default():
        x = tf.placeholder(tf.float32, [n, B]); a = tf.placeholder(tf.float32, [K, B])
        sps = [tf.sparse_placeholder(tf.float32) for _ in range(K)]
        outs = [max_ops.max_sparse_dense(sps[k], x, impl) * a[k] for k in range(K)]
        loss = tf.reduce_sum(tf.reduce_max(tf.stack(outs), 0))
        grad = tf.gradients(loss, [x, a])
    feed = {x: rs.rand(n, B).astype(np.float32), a: rs.rand(K, B).astype(np.float32)}
    for k in range(K):
        idx = rs.randint(0, n, size=(nnz, 2))
        feed[sps[k]] = sp_value(idx, (n, n))
    s.run([loss, grad], feed)                                   # warm-up
    ts = []
    for _ in range(repeats):
        t0 = time.time(); s.run([loss, grad], feed); ts.append(time.time() - t0)
    return sorted(ts)[len(ts) // 2]

SECONDS = {}
for impl in IMPLS:
    if STATUS[impl]:
        try:
            SECONDS[impl] = round(bench(impl), 3)
            print("[time] %-16s one reasoning step (92 operators, 135 entities, batch 64, forward+backward): %.3f s" % (impl, SECONDS[impl]))
        except Exception as e:
            print("[time] %-16s benchmark failed: %s" % (impl, str(e)[:200]))
            STATUS[impl] = False
json.dump({"status": STATUS, "seconds_per_reasoning_step": SECONDS}, open(os.path.join(HERE, "backend_status.json"), "w"), indent=2)

print("\nFAILED CHECKS: %s" % (FAILED or "none"))
print("backend status: %s" % STATUS)
if not STATUS["dense"]:
    print("-> the dense reference backend failed: do not train.")
sys.exit(0 if STATUS["dense"] else 1)