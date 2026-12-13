"""Max-NeuralLP rule extraction (Algorithm 1 of Tena Cucala, Cuenca Grau, Motik, KR 2022).

Python 2.7 / 3 compatible, NumPy-free.  Same call signature as the original
utils.list_rules(attn_ops, attn_mems, the), so experiment.py can use it unchanged.

Differences to utils.list_rules (the NeuralLP version), all on purpose:
  * FIXED threshold gamma.  The original keeps at least the top rule of every query
    (this_the = min([the], max(w))).  Theorem 3 of the paper needs gamma == beta exactly,
    so no rule below gamma is ever added.
  * Weights are computed in float64 (python floats), not in the float32 of the TF outputs.
  * The raw entries (one per memory path / "unfolding" lambda) are kept; the returned
    list is CONSOLIDATED: one entry per unique body, weight = max over its unfoldings.
    Under max semantics the effective score of a chain rule is that maximum.
"""
from __future__ import print_function

try:
    _range = xrange  # noqa: F821  (Python 2)
except NameError:
    _range = range


def enumerate_raw_rules(attn_ops, attn_mems, gamma, max_entries=None):
    """All (body, weight, lam) with weight > gamma.

    body : list of operator ids [k1..kn] (k1 adjacent to the query's second argument),
           exactly like utils.list_rules.
    lam  : tuple of memory indices chosen at steps 1..num_step (the unfolding).
    max_entries: if given, raise RuntimeError as soon as an intermediate list exceeds it (no silent truncation).
    """
    ops = [[float(a) for a in v] for v in attn_ops]
    mems = [[float(a) for a in v] for v in attn_mems]
    num_step = len(ops)
    paths = {0: [([], 1.0, ())]}
    for t in _range(num_step):
        paths[t + 1] = []
        for m, a_mem in enumerate(mems[t]):
            for (p, w, lam) in paths[m]:
                paths[t + 1].append((p, w * a_mem, lam + (m,)))
            if max_entries is not None and len(paths[t + 1]) > max_entries:
                raise RuntimeError("more than %d intermediate rule entries at gamma=%g" % (max_entries, gamma))
        if t < num_step - 1:
            new_paths = []
            for o, a_op in enumerate(ops[t]):
                for (p, w, lam) in paths[t + 1]:
                    if w * a_op > gamma:
                        new_paths.append((p + [o], w * a_op, lam))
                if max_entries is not None and len(new_paths) > max_entries:
                    raise RuntimeError("more than %d intermediate rule entries at gamma=%g" % (max_entries, gamma))
            paths[t + 1] = new_paths
    return [e for e in paths[num_step] if e[1] > gamma]


def consolidate_max(raw):
    """One entry per unique body; weight = max over the raw entries with that body.
    Returns [(body_list, weight)] sorted by weight (desc), ties by body."""
    best = {}
    for body, w, _lam in raw:
        key = tuple(body)
        if key not in best or w > best[key]:
            best[key] = w
    out = [(list(k), w) for k, w in best.items()]
    out.sort(key=lambda x: (-x[1], x[0]))
    return out


def list_rules_max(attn_ops, attn_mems, the):
    return consolidate_max(enumerate_raw_rules(attn_ops, attn_mems, the))


# ----------------------------------------------------------------------------- original-compatible output
def print_rules_compat(q_id, rules, parser, query_is_language=False):
    """Same output as the ORIGINAL utils.print_rules (copied logic, range instead of xrange).
    rules: [(operator_id_list, weight)] sorted by weight descending.  Returns a list of strings
    '<w> (<w/max w>)\t<Head>(X, Y) <-- Body1(B, A), Body2(C, B)'  - the format of rules.txt."""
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
            lvars = [chr(i + 65) for i in _range(1 + len(rule))]
            printed_rule = "%0.3f (%0.3f)\t%s(%c, %c) <-- " % (w, w_normalized, query, lvars[-1], lvars[0])
            for i, literal in enumerate(rule):
                if not query_is_language:
                    literal_name = parser["operator"][q_id][literal]
                else:
                    literal_name = parser["operator"][literal]
                printed_rule += "%s(%c, %c), " % (literal_name, lvars[i + 1], lvars[i])
            printed_rules.append(printed_rule[0:-2])
    return printed_rules


def extract_all(attentions, gamma, max_raw_per_query=1000000, max_total_raw=4000000):
    """attentions: {query_id: (attn_ops, attn_mems)}.  Returns (consolidated, raw) dicts keyed by query id.
    Fixed threshold gamma (== beta for faithfulness).  No truncation: if one query exceeds max_raw_per_query raw
    entries, or all queries together exceed max_total_raw, RuntimeError is raised (use a larger gamma/beta)."""
    consolidated, raw_by_q, total = {}, {}, 0
    for q in sorted(attentions):
        ops, mems = attentions[q]
        raw = enumerate_raw_rules(ops, mems, gamma, max_entries=max_raw_per_query)
        total += len(raw)
        if total > max_total_raw:
            raise RuntimeError("more than %d raw rule entries in total at gamma=%g (at query %r)" % (max_total_raw, gamma, q))
        raw_by_q[q] = raw
        consolidated[q] = consolidate_max(raw)
    return consolidated, raw_by_q