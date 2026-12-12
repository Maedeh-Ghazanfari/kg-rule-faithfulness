# Rule-only faithfulness & redundancy audit — v9

**Research question:** To what extent do extracted rule sets faithfully reproduce their differentiable KG source models on unseen inductive graphs, and how large and redundant are the rule sets needed to preserve faithfulness?

This is an RQ1 audit, **not LoH training**, not source-model retraining, and not a claim that RNNLogic is already integrated end to end.

## What “remove the model” means

1. **Model-dependent preparation:** freeze the exact model's binary decisions, entity universe, query plan, graph, threshold and provenance. Export rules.
2. **Model-free evaluation:** `audit.py` uses only these exported rules and frozen reference predictions. It never loads model tensors/checkpoints.
3. At deployment, the standalone rule executor needs only the graph and rules. During a faithfulness experiment, frozen source predictions remain necessary as the reference.

The source's binary decision rule must be fixed on validation, never test. The comparator is **one-step Boolean disjunction**, not weighted-score equality. For max-Neural-LP, the adapter extracts at its saved gamma=beta; 1e-5 is an observed scale, **not a hardcoded threshold**. For RNNLogic, gamma=beta is not assumed to have any faithfulness guarantee: audit the full **exported** pool and record how that pool was generated.

## Deliverables / entry points

- `RuleOnly_v9_MaxNeuralLP_RNNLogic.ipynb`: self-contained Colab notebook (embeds all code).
- `prepare.py`: exact max-Neural-LP adapter + normalized native-export adapter.
- `audit.py`: model-free execution, faithfulness, LORO, joint pruning, top-k and fixpoint.
- `export_native.py`: helper called from your RNNLogic inference environment.
- `run_sweep.py` + `experiments.example.json`: model/version sweep; explicit failure records for missing runs.
- `tests/`: unit tests including native-export round trip and recursion.
- `vendor/`: max reference scorer and extraction code copied from the user's v8 notebook; not a new implementation of RNNLogic.

## Diagnostics implemented

| Diagnostic | Exact meaning |
|---|---|
| Full-pool baseline | Model/rule fact counts, intersection, soundness, completeness, Jaccard, binary agreement, disagreeing relation-tail queries, and exact equality flag |
| Size | Unique forward-headed rules (with either direction of body relation), body-length histogram, extraction metadata |
| Inactivity | Rules with no grounding anywhere on the context; graph-specific, distinct from query-specific LORO |
| LORO | Fraction of rules of audited head predicates whose individual removal changes no derived output on the audited query domain |
| Average support | Sum of rule–fact witnesses / distinct derived facts. One rule contributes once per fact regardless of how many paths prove it |
| Joint pruning | Optional lowest-confidence-first reverse deletion, retaining full-rule outputs on this fixed query domain. Inclusion-minimal for this order/domain, **not globally minimum** |
| Confidence top-k | k=1,2,3,5,10,20,50,100,500 **per head predicate**, sorted by descending signed `weight`, ties by ID. No retraining or threshold retuning |
| Recursion | Synchronous closure D0=G, D(i+1)=D(i) union T_R(D(i)); all rule predicates and inverse body edges updated together |

For fixpoint comparisons, observed base facts are not automatically counted as rule-derived facts. Only a `converged` result is called a fixpoint. `max_iter`, `time_cap`, and `fact_cap` are **inconclusive**, not zero divergence. Caps are checked between queries; timeout is cooperative. Report one-step vs fixpoint derived-set growth and final rule outputs vs the source model on the **original graph**. The recursive program uses forward-headed rules; inverse body operators are derived by reversing those relations, not separate inverse-head rules.

`binary_agreement` over all heads can be dominated by shared negatives. Always show completeness/Jaccard and exact equality too. `example_pair_metrics` separately reproduces classification-example agreement and F1; do not confuse it with all-head agreement. Undefined empty-denominator ratios are null. No probability AUC is manufactured from Boolean predictions.

## Domains and leakage

- `mode=all`: every benchmark relation x every tail constant, and **all head constants** per query. This is the full-graph audit.
- `mode=examples`: relation-tail queries in the fixed classification TSV, but still all heads for each such query. Useful smoke test; **not full graph**.
- `mode=sample`: fixed-seed sampled tails per relation. **Not full graph** unless it happens to exhaust all tails.
- Constants are endpoints of the context and the positive targets, matching v8. Target **edges** are never added to the context.
- Train context T_I, valid context T, inductive test context S_I. Preserve the existing frozen benchmark envelope.
- Train/valid/test triples do not share the inductive entity universe. One model snapshot and validation-selected threshold per dataset version; the code does not train missing v2–v4 models or generate their frozen benchmarks.
- **LORO and oracle greedy pruning on test are diagnostics about that graph.** They must not be called learned, deployable, or unseen-query compression. For a generalization experiment, choose IDs on train/validation and freeze them before evaluating test. Never filter candidate rules by test activity.

### Cardinality interpretation

Full extraction gives a **sufficient count** only if its audited outputs are exactly faithful. LORO-essential rules give an indispensable-rule lower bound for preserving the full rule outputs on that same domain. Greedy joint pruning provides a sufficient upper bound if completed; it does not prove a minimum, and only preserves source faithfulness when the full pool was itself faithful. Individually removable rules cannot all be dropped simultaneously. If a full Boolean pool is incomplete, no subset can recover its missing source predictions.

## Local / Colab quick start

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
python prepare.py --model max \
  --bench /path/Shared_Benchmarks/fb237_v1 \
  --model-ab /path/model_AB.json --threshold /path/threshold.json \
  --out /path/runs/max_v1 --mode all
# After preparation the model is no longer needed:
python audit.py audit --bundle /path/runs/max_v1/reference \
  --rules /path/runs/max_v1/rules.jsonl.gz \
  --examples /path/Shared_Benchmarks/fb237_v1/test_cls.tsv \
  --out /path/runs/max_v1/results
python audit.py fixpoint --bundle /path/runs/max_v1/reference \
  --rules /path/runs/max_v1/rules.jsonl.gz \
  --out /path/runs/max_v1/results/fixpoint.json \
  --max-iter 10 --max-facts 2000000 --max-seconds 1800
```

Put saved `valid_examples_scores.tsv` and `test_examples_scores.tsv` next to `model_AB.json` for native re-scoring checks (automatic). Extraction safety caps raise an error; gamma is **never silently increased**. Full v1 may take many minutes; denser versions/closure may take far longer or hit limits. No promise of a short full v2–v4 run.

Optional `--greedy` uses bounded rule–fact incidence storage per predicate. If a cap is exceeded, the report explicitly says incomplete, and no complete subset is emitted. The full-pool/LORO/top-k audit still completes. To test a saved subset independently:

```bash
python audit.py audit --bundle .../reference --rules .../rules.jsonl.gz \
  --keep-ids .../results/greedy_rule_ids.json --out .../subset_verified
```

Rule IDs are pool-specific. Reuse the same exported pool and retain its hash when transferring a subset between graphs.

## RNNLogic: supported boundary and remaining integration

**Implemented and unit-tested:** a common normalized chain-rule schema, query-plan generation, complete native prediction export, strict import, and all model-free audits. **Not available/tested:** your RNNLogic checkpoint loader, its native inference callback, or its raw rule-ID decoder. Those require your actual notebook/artifacts. This package will not silently approximate its sum/path-count/softmax/MLP predictor with Boolean OR.

1. Freeze the SAME benchmark and query domain:

```bash
python prepare.py --model plan --bench /path/fb237_v1 \
  --out /path/rnn_plan --mode all
```

2. Decode RNNLogic rules into JSONL, one unique head/body per line:

```json
{"rule_id":"0","head_rel":"H","weight":0.7,"body":[{"rel":"s","direction":"in"},{"rel":"r","direction":"in"}]}
```

This means H(x,y) <- r(x,z), s(z,y). Canonical execution starts from y, traverses incoming s then incoming r, and returns x. Empty body means x=y. Use `audit.natural_chain(id, head, [(r,'out'),(s,'out')], weight)` for head-to-tail path exports. Decode inverse relation IDs explicitly; never assume RNNLogic's inverse-ID layout matches max-Neural-LP. Duplicate bodies are rejected: consolidate with a documented policy appropriate to your export, and retain raw counts separately.

3. In the environment with your trained RNNLogic predictor:

```python
from export_native import export_reference

def score_all_heads(relation, tail, entity_names):
    # Implement using YOUR native predictor on the frozen context.
    # Return one score per relation(head,tail), in entity_names order.
    # Evaluate all heads, using the native normalization/candidate denominator.
    # A tail-scoring API cannot simply have its softmax transposed to head scoring.
    raise NotImplementedError('Connect the actual RNNLogic inference API')

export_reference(
    '/path/rnn_plan', '/path/native_test.jsonl.gz', '/path/native_metadata.json',
    score_all_heads,
    decision_rule={'beta': YOUR_VALIDATION_BETA, 'comparison': '>',
                   'score_semantics': 'describe native score, softmax and predictor variant'},
    checkpoint_sha256=YOUR_REAL_CHECKPOINT_DIGEST,
    source_model='RNNLogic w/o embeddings')
```

For a linear predictor and RNNLogic+ MLP, export references separately and label them accurately. Record raw/unique rule counts, beam/sampling budget, truncation status, and cutoff policy in your experiment notes; “full pool” for a finite RNNLogic export does not mean all rules the generator could ever produce. Source-model path multiplicity belongs in the **native reference**; Boolean proof existence belongs in the **rule-only comparator**.

4. Import and audit:

```bash
python prepare.py --model rnnlogic --bench /path/fb237_v1 --mode all \
  --rules /path/rules.jsonl.gz --native-predictions /path/native_test.jsonl.gz \
  --source-metadata /path/native_metadata.json --out /path/runs/rnnlogic_v1
python audit.py audit --bundle /path/runs/rnnlogic_v1/reference \
  --rules /path/runs/rnnlogic_v1/rules.jsonl.gz --out /path/runs/rnnlogic_v1/results
```

A complete query export includes empty prediction sets. Missing queries, wrong entity universe, wrong plan digest, partial candidate scoring, or altered bundle files fail validation. Checkpoint/normalization claims are exporter attestations, not independently verified by this generic adapter. RNNLogic beta is validation-selected under the same binary protocol, **not borrowed from max-Neural-LP**.

## v1–v4 sweep

Edit `experiments.example.json` to point to **real** frozen benchmarks and matching artifacts. Paths are templates, not discovered files. Then run:

```bash
python run_sweep.py experiments.example.json
```

Each model/version has its own output folder. `sweep_summary.json` records complete/failed runs and fixpoint convergence status separately. Do not mix sample/example results with exhaustive ones when reporting v1–v4.

## What was actually run while developing v9

See `VALIDATION.md`. Fresh max v1 example-query audit and separate subset verification completed; full v1, v2–v4, real RNNLogic, and real-graph recursive closure were **not run with v9**. Existing v8 full-graph results are separate artifacts, not new v9 executions.
