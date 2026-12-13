"""Max-NeuralLP max-product ops + in-memory patch. Python 2.7 + TF 1.0.1 compatible."""
from __future__ import print_function
import inspect, linecache, os
import tensorflow as tf


def _dense_shape(sp_a):
    return sp_a.dense_shape


def max_sparse_dense_dense(sp_a, b):
    """Dense reference, coalescing duplicate coordinates by max."""
    sp_a = tf.sparse_reorder(sp_a)
    shape = sp_a.dense_shape
    indices = sp_a.indices
    flat_ids = indices[:, 0] * shape[1] + indices[:, 1]
    # Reordered flat IDs are sorted. tf.unique therefore produces sorted,
    # contiguous segment IDs and lets TF 1.0.1 coalesce duplicate entries.
    unique_ids, segment_ids = tf.unique(flat_ids)
    unique_values = tf.segment_max(sp_a.values, segment_ids)
    dense_flat = tf.scatter_nd(
        tf.expand_dims(unique_ids, 1), unique_values,
        tf.reshape(shape[0] * shape[1], [1]))
    dense = tf.reshape(dense_flat, tf.cast(shape, tf.int32))
    prod = tf.expand_dims(dense, 2) * tf.expand_dims(b, 0)
    return tf.reduce_max(prod, axis=1)

def _max_sparse_dense_segment_safe(sp_a, b):
    """Sparse max-product using TF 1.0.1-compatible sorted segment_max."""
    m = tf.cast(sp_a.dense_shape[0], tf.int32)
    rows = sp_a.indices[:, 0]
    cols = sp_a.indices[:, 1]
    contributions = tf.gather(b, cols) * tf.expand_dims(sp_a.values, 1)

    # Add one zero dummy for every row so segment IDs are contiguous and
    # empty sparse rows produce zeros. Sort a scalar-ID SparseTensor to obtain
    # the same permutation for the rank-2 contribution vectors; SparseTensor
    # values themselves must remain rank one.
    dummy_rows = tf.range(tf.cast(m, tf.int64), dtype=tf.int64)
    dummy_cols = tf.zeros_like(dummy_rows)
    all_indices = tf.concat(
        [sp_a.indices, tf.stack([dummy_rows, dummy_cols], axis=1)], axis=0)
    n_real = tf.shape(sp_a.indices)[0]
    n_dummy = tf.shape(dummy_rows)[0]
    order_ids = tf.range(tf.cast(n_real + n_dummy, tf.int64), dtype=tf.int64)
    sorter = tf.SparseTensor(all_indices, order_ids, sp_a.dense_shape)
    sorted_entries = tf.sparse_reorder(sorter)
    permutation = tf.cast(sorted_entries.values, tf.int32)
    sorted_rows = sorted_entries.indices[:, 0]

    all_values = tf.concat(
        [contributions, tf.zeros([m, tf.shape(b)[1]], dtype=b.dtype)], axis=0)
    sorted_values = tf.gather(all_values, permutation)
    result = tf.segment_max(sorted_values, sorted_rows)
    return tf.maximum(result, tf.zeros_like(result))

def max_sparse_dense_segment_unsorted(sp_a, b):
    return _max_sparse_dense_segment_safe(sp_a, b)


def max_sparse_dense_segment_sorted(sp_a, b):
    return _max_sparse_dense_segment_safe(sp_a, b)


def max_sparse_dense(sp_a, b, impl="dense"):
    if impl == "dense":
        return max_sparse_dense_dense(sp_a, b)
    elif impl == "segment_unsorted":
        return max_sparse_dense_segment_unsorted(sp_a, b)
    elif impl == "segment_sorted":
        return max_sparse_dense_segment_sorted(sp_a, b)
    else:
        raise ValueError("unknown max_impl %r" % (impl,))


def _site():
    try:
        frame = inspect.currentframe()
        if frame is None:
            return "unknown"
        # _site <- patched_matmul <- caller
        caller = frame.f_back.f_back if frame.f_back is not None else None
        if caller is None:
            return "unknown"
        filename = caller.f_code.co_filename
        lineno = caller.f_lineno
        line = linecache.getline(filename, lineno).strip()
        return "%s:%d: %s" % (os.path.basename(filename), lineno, line)
    except Exception:
        return "unknown"


def _shape_list(x):
    try:
        s = x.get_shape()
        if hasattr(s, "as_list"):
            return s.as_list()
        return list(s)
    except Exception:
        return []


class MaxPatch(object):
    def __init__(self, num_step, num_operator, impl="dense"):
        self.num_step = int(num_step)
        self.num_operator = int(num_operator)
        self.impl = impl
        self.n_memread = 0
        self.n_opprod = 0
        self.n_opadd = 0
        self.matmul3 = []
        self._next_t = 0
        self._orig = None

    def counts(self):
        return {"memory_reads": self.n_memread,
                "operator_products": self.n_opprod,
                "operator_sums": self.n_opadd}

    def expected(self):
        return {"memory_reads": self.num_step,
                "operator_products": (self.num_step - 1) * self.num_operator,
                "operator_sums": self.num_step - 1}

    def check(self):
        if self.counts() != self.expected():
            raise RuntimeError(
                "MaxPatch structure mismatch: replaced %s != expected %s; "
                "rank-3 matmuls seen: %s" % (self.counts(), self.expected(), self.matmul3))

    def report(self):
        return {"expected": self.expected(),
                "replaced": self.counts(),
                "rank3_matmuls": self.matmul3}

    def __enter__(self):
        orig_matmul = tf.matmul
        orig_spmm = tf.sparse_tensor_dense_matmul
        orig_add_n = tf.add_n
        self._orig = (orig_matmul, orig_spmm, orig_add_n)
        patch = self

        def patched_spmm(a, b, **kw):
            patch.n_opprod += 1
            return max_sparse_dense(a, b, patch.impl)

        def patched_add_n(xs, name=None):
            patch.n_opadd += 1
            # max over the list instead of sum
            return tf.reduce_max(tf.stack(xs), axis=0)

        def patched_matmul(a, b, *args, **kw):
            a_shape = _shape_list(a)
            b_shape = _shape_list(b)
            if len(a_shape) != 3 or len(b_shape) != 3:
                return orig_matmul(a, b, *args, **kw)
            # rank-3: decide memory-read vs controller
            t = patch._next_t
            is_memread = False
            if t < patch.num_step:
                # memory read: a=[B,1,t+1], b=[B,t+1,n]
                if (a_shape[1] == 1 and a_shape[2] == t + 1 and
                    b_shape[2] is not None and b_shape[2] != t + 1):
                    is_memread = True
            site = _site()
            patch.matmul3.append({"replaced": bool(is_memread),
                                  "a": list(a_shape), "b": list(b_shape),
                                  "site": site})
            if is_memread:
                patch.n_memread += 1
                patch._next_t += 1
                # out[B,1,n] = max_l a[B,1,l] * b[B,l,n]
                if hasattr(tf, "expand_dims"):
                    a_exp = tf.expand_dims(a, 3)
                    b_exp = tf.expand_dims(b, 1)
                    prod = a_exp * b_exp
                    return tf.reduce_max(prod, axis=2)
                else:
                    # stub TF in test_patch_logic_stub.py has no expand_dims;
                    # T.__mul__ / reduce_max there only need to preserve counts/tags.
                    return tf.reduce_max(a * b, axis=2)
            else:
                return orig_matmul(a, b, *args, **kw)

        tf.sparse_tensor_dense_matmul = patched_spmm
        tf.add_n = patched_add_n
        tf.matmul = patched_matmul
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._orig is not None:
            tf.matmul, tf.sparse_tensor_dense_matmul, tf.add_n = self._orig
            self._orig = None
        return False
