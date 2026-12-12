# PC comparison for frozen max-Neural-LP

## Status

User selected BOTH experiments: (A) the paper's PC learning/inference transferred to max-Neural-LP rules, and (B) PC-guided selection with the current Boolean rule executor. No PC model has been trained, no PC results are available, and no superiority claim is made.

Reviewed arXiv:2508.06706v2, https://arxiv.org/html/2508.06706v2 . The appendix refers to a supplementary `PC-Context-Learning` project with Python preprocessing, Julia Hidden Chow-Liu Tree / EM learning through Juice, and prediction/evaluation scripts. Targeted public searches did not locate the project. The downloaded arXiv source archive contains manuscript sources and figures but not this project. Archive contents are recorded in `source_review/source_archive_contents.txt`.

**Immediate dependency:** obtain the authors' supplementary project or repository URL. If unavailable, explicitly agree on a paper-based reimplementation, document every deviation, and validate it; do not quietly substitute independent Bernoulli marginals or a generic surrogate and call it the published method.

## Fixed scientific question

Does PC-guided selection or PC inference offer a useful rule-count / source-fidelity / task-performance trade-off for frozen max-Neural-LP on FB15K-237 v1?

The source model, source threshold, full extraction, graph splits, entity mapping and evaluation examples remain fixed. Do not retrain max-Neural-LP.

## Existing reference

- Full extracted pool: 431,567 rules.
- Test-graph active-only oracle export: 44,545 rules.
- Test-graph support-preserving reverse-delete oracle export: 40,272 rules.
- Full-pool indispensable rules on the audited test graph: 39,371.
- Accepted source facts: 918,842.
- Audited test decisions: 215,036,820 over 196,740 queries and 1,093 head candidates.
- Both exported oracle subsets independently checked with zero disagreement.

The bound 39,371–40,272 applies ONLY to subsets of this rule pool preserving the same one-step Boolean outputs on this fixed domain. It is not an optimization bound for a PC system with changed inference semantics.

## Input and leakage controls

1. Start from the full frozen source extraction, not from test-active or test-pruned exports.
2. Construct the PC training association data from the designated training graph and training targets only. Validate orientation, inverse predicates, zero-length identity rules, duplicate groundings and rule IDs against the current executor before trusting a PyClause conversion.
3. Explicitly specify whether a training head triple is removed from its context when constructing associations. Match the inductive train-context/target protocol and do not insert training target edges into the context by accident.
4. Training-only activity filtering may be used if documented. Apply the SAME candidate restriction to learned-selector baselines; report full-pool and restriction-relative coverage separately. A rule inactive in training may fire at test time.
5. Fit the paper-style PC using the paper's training-label context construction first. Source-model-labeled contexts would be a separate distillation adaptation, not the published training procedure.
6. Tune PC thresholds/hyperparameters only on validation data. Never reuse the max-Neural-LP numeric threshold for PC probabilities by default: their score scales differ.
7. Preserve test labels for final evaluation. Graph-specific coverage repair on the test domain, if performed, is explicitly an ORACLE diagnostic, not held-out generalization.

## Stage 0 — source-code validation and feasibility

- Identify exact code version and dependencies.
- Run the authors' smallest provided example as a smoke test; this is not a claim of full paper reproduction.
- Reconcile manuscript/code evidence encoding. Version 2 describes non-associated indicators as missing, while version 1 describes binary contexts. Do not silently fill missing entries with zero. Check that the evidence mask, structure learner and EM actually implement the intended version.
- Test marginal, negation/union probability and lower-bound computations by brute-force enumeration on tiny circuits.
- Inspect selected-rule versus all-rule support conventions for PC scoring, exact versus lower-bound variants, and empty-support predictions.
- Profile a training/validation pilot before full-pool fitting. Any cap or per-relation decomposition introduced for feasibility must be labeled as an adaptation and shared by comparable baselines. A capped pilot cannot certify full-domain exact reproduction.

## Experiment A — paper-style PC learning and probabilistic inference

Transfer the authors' learning and scoring pipeline to max-Neural-LP's fixed rules and our inductive splits. This is a cross-source / cross-protocol evaluation, not a direct reproduction of AnyBURL benchmark numbers.

Priority variants: SingletonLB and SingletonExact. Attempt GreedyLB after profiling if feasible; record it as not run if runtime or memory prevents it. Do not approximate an exact variant without relabeling it.

Use PC-ranked rule-budget sweeps with matched confidence-ranked baselines. Set final budgets after profiling; include the existing top-50/100/500-per-predicate comparison points where feasible, explicitly using the same global or per-predicate budget convention across selectors. Include an uncapped endpoint if feasible. Three seeds are desirable for learned results, not a prerequisite for a first smoke test.

Report:
- Retained unique rules, candidate-pool size, training/test active rules.
- Source-model binary soundness, completeness, Jaccard, positive-set disagreement and binary agreement.
- Labeled classification precision, recall and F1 on existing frozen examples.
- Optional filtered ranking metrics only after an identical candidate/filter/tie protocol is implemented for all relevant scorers. Do not compare unfiltered MRR or top-k lower-bound MRR with exact filtered MRR.
- PC preparation/learning/selection/inference time and peak memory separately.

PC is allowed to change predictions. Better ground-truth performance does not imply faithful source reproduction.

## Experiment B — PC-guided selection with unchanged rule execution

Use the PC's rule ranking or selected subsets from Experiment A, but execute the retained rules using the established one-step Boolean engine, without PC score aggregation. This isolates selection from scoring.

Compare confidence-ranked and PC-ranked subsets at identical budgets and from identical candidate pools. Evaluate all source-fidelity and task metrics above.

Optional, separately labeled oracle arm: use PC ranking to choose the reverse-deletion order, permit deletion only when every source-positive output retains support, and independently export/reload/verify the final program. Compare against the existing 40,272-rule oracle result on the same domain. The selection order alone is learned; exact preservation comes from coverage constraints and verification, NOT from PC learning. Never present this arm as a train-only selector.

For any claimed exact replacement, evaluate all 215,036,820 frozen binary decisions. Example-only agreement is insufficient.

## Final comparison table

Columns: method; selection data; candidate pool; selected rule count; inference semantics; source soundness/completeness/Jaccard; disagreement count; labeled F1; selection/inference runtime; seed; exact-domain verification status.

Rows: full extraction; confidence baselines; PC-ranked Boolean subsets; PC probabilistic variants; existing reverse-delete oracle; optional PC-order reverse-delete oracle.

## Stopping rule

Close this bounded max-Neural-LP comparison once validated feasible PC variants have a documented budget curve and final report, or a concrete reproducibility/resource blocker is recorded. Do not keep expanding model variants to chase a win. An honest negative result is useful. RNNLogic remains the next independent RQ1 evaluation; this v1 PC comparison does not complete v2–v4 replication.
