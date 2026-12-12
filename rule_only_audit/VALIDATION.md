# Validation performed for v9

## Executed

- 10 unit/integration tests passed (`python -m unittest discover -s tests -v`).
- Real max-Neural-LP v1 model loaded from the user's saved `model_AB.json`; no retraining.
- Native NumPy scores reproduced saved validation and test score TSVs with maximum absolute error **0.0**.
- Forward-headed extraction regenerated at saved gamma=beta=**2.2387211385683423e-05**.
- Exported **431,567 unique rules**; lengths 0:88, 1:39,658, 2:216,162, 3:175,659.
- Frozen reference for **378** relation-tail queries appearing in the test examples; each checks **all 1,093 head candidates**, totalling **413,154 binary decisions**. This is NOT the full set of 196,740 relation-tail queries.
- Model-free audit: model facts = rule facts = intersection = **4,207**; exact equality; soundness/completeness/Jaccard/agreement all 1.0.
- Across all rules on S_I: **44,545 active**, **387,022 inactive** (89.6783%).
- Across **361,978 rules of the 151 audited predicates**: **925** LORO-essential, **99.7445%** individually zero-change.
- **6,928 rule–fact witnesses / 4,207 distinct derived facts = 1.646779** supporting rules per derived fact.
- Lowest-confidence-first reverse deletion retained **1,062 rules** on this query domain.
- A **separate execution** of those 1,062 rules reproduced every frozen decision on the same 378 queries, with downstream F1 **50.77399%** on all 410 test examples.
- Confidence top-k example-pair agreement matches earlier outputs (k=1:81.2195%; k=500:96.0976%). All-head binary agreement is different (k=1:99.0413%) because most candidate heads are negatives; report the denominator/domain.

## Interpretation of 1,062

This is **oracle compression on this fixed graph/query domain**, not a trained compact predictor and not an unseen-query result. It does not establish full-graph faithfulness. On this domain only, the minimum sufficient subset is bounded between the **925 individually indispensable rules** and the **1,062-rule verified subset**. No exact minimum was computed. No conclusion about v2–v4 follows.

## Not executed with v9

- New exhaustive full-graph v1 audit (the earlier v8 full-graph result remains a separate run).
- Real-graph fixpoint closure. Only the toy recursion/convergence/limit tests ran.
- Real RNNLogic inference or extraction. The normalized export/import round trip was tested on a toy native scorer only.
- v2–v4 experiments, model training, or LoH optimization.

## Reproducible files

The companion ZIP includes the actual `example_run/` bundle, compressed full rule pool, extraction metadata, full audit, kept IDs, independent kept-subset audit and console logs. These are not illustrative numbers. The reference bundle contains hashes of its context, entity order, query order and predictions, plus model/threshold provenance and saved-score checks.

To rerun without a model (from the extracted package root):

```bash
pip install -r requirements.txt
python audit.py audit --bundle example_run/reference \
  --rules example_run/rules.jsonl.gz --examples example_run/test_cls.tsv \
  --out /tmp/v9_recheck --greedy
python audit.py audit --bundle example_run/reference \
  --rules example_run/rules.jsonl.gz --keep-ids /tmp/v9_recheck/greedy_rule_ids.json \
  --examples example_run/test_cls.tsv --out /tmp/v9_subset_recheck
```

The source model is not needed for either command.
