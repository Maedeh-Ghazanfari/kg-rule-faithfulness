"""Runner for NeuralLP / Max-NeuralLP.  Python 2.7 + TensorFlow 1.0.1 (same env as the baseline).

Usage (from the repo-max root, exactly like src/main.py plus two optional flags):
    python run_max.py --aggregation max [--max_impl dense|segment_unsorted|segment_sorted] <all normal main.py flags>
    python run_max.py --aggregation sum                           <all normal main.py flags>

No file of the original NeuralLP source is edited.  This script imports the original modules,
installs three in-memory patches when --aggregation max is given, and then executes the
original src/main.py unchanged:
    1. model.Learner.__init__   -> builds the graph under max_ops.MaxPatch (eq. 16/17)
    2. experiment.list_rules    -> max_rules.list_rules_max (Algorithm 1, fixed gamma, max-consolidation)
    3. Experiment.get_rules     -> additionally writes rules_raw.pckl (all unfoldings, unconsolidated)
--aggregation sum installs nothing except a read-only graph-statistics hook (baseline behaviour).
Always written to <exp dir>/max_config.json: aggregation, impl, thresholds, TF op histogram.
"""
from __future__ import print_function
import sys, os, json, runpy, pickle, collections, time


def pop_arg(argv, name, default):
    val, i = default, 0
    while i < len(argv):
        a = argv[i]
        if a == name and i + 1 < len(argv):
            val = argv[i + 1]
            del argv[i:i + 2]
            continue
        if a.startswith(name + "="):
            val = a.split("=", 1)[1]
            del argv[i]
            continue
        i += 1
    return val


HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "src")
sys.path.insert(0, SRC)

argv = sys.argv[1:]
AGG = pop_arg(argv, "--aggregation", "sum")
IMPL = pop_arg(argv, "--max_impl", "dense")
if AGG not in ("sum", "max"):
    raise SystemExit("--aggregation must be 'sum' or 'max'")
NO_NORM_FLAG = "--no_norm" in argv
if AGG == "max" and not NO_NORM_FLAG:
    # eq. (3)/(4) of the paper have no per-step normalisation; Theorem 3 (faithfulness) needs the
    # model to be exactly (16)/(17).  The NeuralLP code divides each memory by its sum unless --no_norm.
    argv.append("--no_norm")
    NO_NORM_FLAG = True
    print("[max-nlp] --no_norm added (the paper's model has no per-step normalisation)")

import tensorflow as tf                      # noqa: E402
import model as model_mod                    # noqa: E402
import experiment as exp_mod                 # noqa: E402

RAW, HOLD = {}, {}

if AGG == "max":
    import max_ops, max_rules                # noqa: E402,E401


_orig_init = model_mod.Learner.__init__


def _init(self, option):
    if AGG == "max" and int(option.rnn_state_size) <= int(option.num_step):
        raise RuntimeError("rnn_state_size must be larger than num_step: the memory-read shape test would be ambiguous")
    patch = max_ops.MaxPatch(option.num_step, option.num_operator, IMPL) if AGG == "max" else None
    t0 = time.time()
    if patch is not None:
        patch.__enter__()
    try:
        _orig_init(self, option)
    finally:
        if patch is not None:
            patch.__exit__(None, None, None)
    hist = collections.Counter(op.type for op in tf.get_default_graph().get_operations())
    keys = ("SparseTensorDenseMatMul", "AddN", "Max", "BatchMatMul", "MatMul", "SegmentMax",
            "UnsortedSegmentMax", "SparseToDense", "GatherV2", "Gather")
    cfg = {"aggregation": AGG, "max_impl": IMPL if AGG == "max" else None,
           "rule_thr(gamma=beta)": option.rule_thr, "seed": option.seed,
           "num_step": option.num_step, "num_operator": option.num_operator,
           "no_norm_flag_in_command": NO_NORM_FLAG, "tf_version": tf.__version__,
           "graph_build_seconds": round(time.time() - t0, 1),
           "graph_op_histogram": dict((k, hist[k]) for k in keys),
           "patch": patch.report() if patch else None}
    with open(os.path.join(option.this_expsdir, "max_config.json"), "w") as f:
        json.dump(cfg, f, indent=2, sort_keys=True)
    print("[max-nlp] aggregation=%s impl=%s | graph built in %.1fs | ops: %s"
          % (AGG, cfg["max_impl"], cfg["graph_build_seconds"], cfg["graph_op_histogram"]))
    if patch is not None:
        patch.check()
        r = patch.report()
        print("[max-nlp] patch OK: replaced %s" % (r["replaced"],))
        for m in r["rank3_matmuls"]:
            print("[max-nlp]   rank-3 matmul %-10s a=%s b=%s  %s"
                  % ("-> MAX" if m["replaced"] else "(untouched)", m["a"], m["b"], m["site"]))


model_mod.Learner.__init__ = _init

# ---- hooks that are active for BOTH aggregations (they only record information) ------------------------------
_orig_get_attentions = exp_mod.Experiment.get_attentions
_orig_get_rules = exp_mod.Experiment.get_rules
TIMES = {"train_updates_seconds": 0.0, "epochs_trained": 0}


def _get_attentions(self):
    res = _orig_get_attentions(self)
    HOLD["attn"] = res
    return res


def _dump_model_params(self):
    """model_AB.json: the learned tensors A and B (paper Sec. 2) as plain JSON + the name vocabularies.
    A[h,k,l] = ops[l-1][k] and B[h,l,l'+1] = mems[l-1][l'] of the entry for query id h (ids >= R are the inverse queries)."""
    ops_all, mems_all = HOLD["attn"][0], HOLD["attn"][1]
    parser = self.data.parser
    num_operator = int(self.option.num_operator)
    R = num_operator // 2

    def qid_of(q):
        try:
            return int(q)
        except TypeError:          # a tuple/array query: the first entry is the relation id
            return int(q[0])

    queries = {}
    for q in ops_all:
        queries[str(qid_of(q))] = {"ops": [[float(x) for x in step] for step in ops_all[q]],
                                   "mems": [[float(x) for x in step] for step in mems_all[q]]}
    q_names = dict((str(k), v) for k, v in parser["query"].items())
    op_dicts = parser["operator"]
    first = op_dicts[sorted(op_dicts.keys())[0]]
    same = all(op_dicts[k] == first for k in op_dicts)
    out = {"num_step": int(self.option.num_step), "num_operator": num_operator, "num_relation": R,
           "aggregation": AGG, "no_norm": bool(getattr(self.option, "no_norm", False)),
           "query_names": q_names, "operator_names_same_for_all_queries": same,
           "operator_names": dict((str(k), v) for k, v in first.items()) if same else
                             dict((str(q), dict((str(k), v) for k, v in d.items())) for q, d in op_dicts.items()),
           "queries": queries}
    with open(os.path.join(self.option.this_expsdir, "model_AB.json"), "w") as f:
        json.dump(out, f)
    print("[max-nlp] model_AB.json written: %d query entries, R=%d" % (len(queries), R))


def _get_rules(self):
    RAW.clear()
    _orig_get_rules(self)
    _dump_model_params(self)
    if AGG == "max":
        ops_all = HOLD["attn"][0]
        raw_by_q = dict((q, RAW[id(ops)]) for q, ops in ops_all.items() if id(ops) in RAW)
        n_raw = sum(len(v) for v in raw_by_q.values())
        n_uni = sum(len(set(tuple(b) for b, _w, _l in v)) for v in raw_by_q.values())
        with open(os.path.join(self.option.this_expsdir, "rules_raw.pckl"), "wb") as f:
            pickle.dump(raw_by_q, f, 2)
        print("[max-nlp] rules: %d raw entries (unfoldings), %d unique bodies, gamma=beta=%g"
              % (n_raw, n_uni, self.option.rule_thr))


def _train(self):
    t0 = time.time()
    res = _orig_train(self)
    total = time.time() - t0
    info = {"train_wall_clock_seconds": total, "train_wall_clock_minutes": total / 60.0,
            "convention": "wall-clock of Experiment.train(): all epochs INCLUDING the original per-epoch validation/test passes and checkpoint saving",
            "train_updates_seconds": TIMES["train_updates_seconds"], "epochs_trained": TIMES["epochs_trained"],
            "aggregation": AGG}
    with open(os.path.join(self.option.this_expsdir, "training_time.json"), "w") as f:
        json.dump(info, f, indent=2, sort_keys=True)
    print("[max-nlp] training wall-clock: %.1f s (%.2f min), parameter-update passes only: %.1f s, epochs: %d"
          % (total, total / 60.0, TIMES["train_updates_seconds"], TIMES["epochs_trained"]))
    return res


_orig_train = exp_mod.Experiment.train
exp_mod.Experiment.train = _train
if hasattr(exp_mod.Experiment, "one_epoch_train"):
    _orig_epoch = exp_mod.Experiment.one_epoch_train

    def _one_epoch_train(self, *a, **k):
        t0 = time.time()
        r = _orig_epoch(self, *a, **k)
        TIMES["train_updates_seconds"] += time.time() - t0
        TIMES["epochs_trained"] += 1
        return r

    exp_mod.Experiment.one_epoch_train = _one_epoch_train
exp_mod.Experiment.get_attentions = _get_attentions
exp_mod.Experiment.get_rules = _get_rules

if AGG == "max":
    def _list_rules(attn_ops, attn_mems, the):
        raw = max_rules.enumerate_raw_rules(attn_ops, attn_mems, the)
        RAW[id(attn_ops)] = raw
        return max_rules.consolidate_max(raw)

    exp_mod.list_rules = _list_rules

sys.argv = [os.path.join(SRC, "main.py")] + argv
runpy.run_path(os.path.join(SRC, "main.py"), run_name="__main__")