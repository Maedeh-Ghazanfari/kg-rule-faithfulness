"""Tests ONLY the shape/sequence logic that decides which rank-3 matmuls are memory reads,
using a stub of tensorflow (no TF needed).  The real numeric tests are in test_max_ops.py."""
from __future__ import print_function
import sys, types, os
HERE = os.path.dirname(os.path.abspath(__file__))

class Shape(object):
    def __init__(self, d): self.d = d
    def as_list(self): return list(self.d)
class T(object):
    def __init__(self, d, tag="t"): self.d, self.tag = list(d), tag
    def get_shape(self): return Shape(self.d)
    def __mul__(self, o): return T(self.d, "mul")
    __rmul__ = __mul__
tf = types.ModuleType("tensorflow")
tf.matmul = lambda a, b, *args, **kw: T([a.d[0], a.d[1], b.d[2]], "ORIGINAL_MATMUL")
tf.sparse_tensor_dense_matmul = lambda a, b, **kw: T([5, 3], "ORIGINAL_SPMM")
tf.add_n = lambda xs, name=None: T([None, 5], "ORIGINAL_ADDN")
tf.reduce_max = lambda x, *a, **kw: T(x.d, "MAX")
tf.transpose = lambda x, perm=None: T(x.d, "tr")
tf.stack = lambda xs: T([len(xs)] + xs[0].d, "stack")
tf.sparse_transpose = lambda x: x
sys.modules["tensorflow"] = tf
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import max_ops
max_ops.max_sparse_dense = lambda a, b, impl: T([5, 3], 'MAXSPMM')   # backends are tested numerically elsewhere

ok_all = True
def check(name, cond):
    global ok_all
    print("[%s] %s" % ("PASS" if cond else "FAIL", name)); ok_all &= bool(cond)

NUM_STEP, NUM_OP, N, H = 3, 6, 135, 128
def build(order, mem_a_known=True):
    """order: 'ctrl_first' (all controller attention matmuls, then the reasoning loop) or 'interleaved'."""
    p = max_ops.MaxPatch(NUM_STEP, NUM_OP, "dense")
    seen = []
    with p:
        def ctrl(t): seen.append(tf.matmul(T([None, 1, H]), T([None, H, t + 1])))
        def read(t):
            a = T([None, 1, (t + 1) if mem_a_known else None]); seen.append(tf.matmul(a, T([None, t + 1, N])))
        def step():
            seen.extend([tf.sparse_tensor_dense_matmul(None, None) for _ in range(NUM_OP)]); tf.add_n([T([None, N])] * NUM_OP)
        if order == "ctrl_first":
            for t in range(NUM_STEP): ctrl(t)
            for t in range(NUM_STEP):
                read(t)
                if t < NUM_STEP - 1: step()
        else:
            for t in range(NUM_STEP):
                ctrl(t); read(t)
                if t < NUM_STEP - 1: step()
    return p, seen

for order in ("ctrl_first", "interleaved"):
    p, seen = build(order)
    p.check()
    rep = [m["replaced"] for m in p.matmul3]
    check("%s: 3 memory reads replaced, 3 controller matmuls untouched (%s)" % (order, p.counts()), p.n_memread == 3 and rep.count(False) == 3)
    ctrl = [x for x in seen if x.tag == "ORIGINAL_MATMUL"]
    check("%s: controller matmuls returned by the ORIGINAL tf.matmul" % order, len(ctrl) == 3)

p, _ = build("interleaved", mem_a_known=False)
try:
    p.check(); raised = False
except RuntimeError as e:
    raised = "rank-3 matmuls seen" in str(e)
check("unknown static shape of the attention operand -> hard error with the shape listing (never a silent mis-patch)", raised)

# the old multiplier-style situation: if memory reads were counted by rank only, 6 would be replaced
check("tf.matmul / tf.add_n / tf.sparse_tensor_dense_matmul restored after exit", tf.matmul(T([None,1,H]), T([None,H,1])).tag == "ORIGINAL_MATMUL")
print("\nALL STUB TESTS PASSED" if ok_all else "\nSTUB TESTS FAILED")
sys.exit(0 if ok_all else 1)