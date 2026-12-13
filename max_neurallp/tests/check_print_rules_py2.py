"""Run in the Python 2.7 environment: the rules written by the classification protocol (rules_beta.pckl) are printed by
the ORIGINAL src/utils.print_rules and by max_rules.print_rules_compat; both must give identical lines."""
from __future__ import print_function
import sys, os, json, pickle
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import utils            # the ORIGINAL repo module
import max_rules
model_json, rules_pckl = sys.argv[1], sys.argv[2]
m = json.load(open(model_json))
cons = pickle.load(open(rules_pckl, "rb"))
qn = dict((int(k), v) for k, v in m["query_names"].items())
assert m["operator_names_same_for_all_queries"], "type_check models are not covered by this check"
ops = dict((int(k), v) for k, v in m["operator_names"].items())
parser = {"query": qn, "operator": dict((q, ops) for q in cons)}
n = bad = 0
for q in sorted(cons):
    a = utils.print_rules(q, cons[q], parser, False)
    b = max_rules.print_rules_compat(q, cons[q], parser, False)
    n += len(a)
    bad += int(a != b)
print("print_rules (original) vs print_rules_compat: %d rule lines over %d queries, %d queries differ" % (n, len(cons), bad))
print("PRINT RULES COMPAT PASSED" if bad == 0 and n > 0 else "PRINT RULES COMPAT FAILED")
sys.exit(0 if bad == 0 and n > 0 else 1)