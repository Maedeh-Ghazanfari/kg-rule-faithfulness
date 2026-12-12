# Research handover and onboarding prompt: RNNLogic faithfulness audit

## Instructions to the receiving assistant

Please onboard to this ongoing master's thesis project using this document and the accompanying files. Act as a careful research and implementation assistant. The immediate job is to start a REAL RNNLogic evaluation, not invent an implementation, assume it is unfaithful, or begin LoH training prematurely.

Read the entire document before recommending a change of direction. Distinguish completed experiments, existing infrastructure, hypotheses, missing inputs, and future work. Inspect actual files and source code before claiming they are executable or compatible. State explicitly which files you can access. Paths from the previous workspace do not automatically exist in your environment, and a Drive URL does not guarantee access.

Keep explanations accessible and focused. The user has sometimes felt that exploring new techniques was obscuring the main research question. Preserve several possible lines of investigation, as the supervisor recommends, but keep implementation milestones bounded. Explain the scientific purpose of each experiment before providing commands. The user is comfortable with English technical discussions and sometimes needs natural, informal Persian messages for the supervisor. Do not automatically produce long documents when a short explanation is requested.

No assistant output, including this handover, substitutes for code inspection or experimental evidence. Identify inconsistencies rather than propagating them. Do not claim novelty from a limited literature search. Do not claim to have run experiments when only a notebook or script has been generated. Never substitute a toy test for an actual model evaluation.

---

## 1. Thesis in plain language

A neural knowledge-graph reasoning model predicts facts. Logical rules extracted from it are supposed to describe that behavior. Three connected questions organize the work:

1. **RQ1: Do the rules reproduce their source model, and how large/redundant is the required program?**
2. **RQ2: Given the same candidate rules, does Logic of Hypotheses (LoH) select a better subset than confidence-based and other appropriate selection methods?**
3. **RQ3: As the rule budget shrinks, what happens to source-model faithfulness and predictive quality against data labels?**

The conceptual progression is:

**Audit the available explanations → compare selection strategies → characterize the size–fidelity–quality trade-off.**

### Current RQ1 wording

“To what extent do extracted rule sets from differentiable KG rule learners faithfully reproduce their source models on unseen inductive graphs, and how large and redundant are the rule sets required to preserve faithfulness?”

Core intended learners: **max-Neural-LP and RNNLogic**. Intended benchmark family: **FB15K-237 inductive v1–v4**, starting with v1. Actual completed source-model results are max-Neural-LP v1 only.

RNNLogic may involve discrete rule generation and a learned predictor; inspect its architecture rather than overclaiming that all components are differentiable.

---

## 2. Research history and rationale

### Initial model: NeuralLP

The user initially selected NeuralLP. The original paper is from2017, which the supervisor considered old as the sole focus. More importantly, prior work already establishes a mismatch between general NeuralLP predictions and ordinary extracted Datalog rules: weighted sums and proof multiplicity cannot generally be represented by existential Boolean rule firing alone.

### Switch to max-Neural-LP

max-Neural-LP, introduced in “Faithful Approaches to Rule Learning” (KR2022), replaces relevant sums with maxima. Under the stated regularity assumptions and extraction threshold gamma equal to the binary decision threshold beta, the complete extracted program faithfully reproduces model outputs under the specified one-step semantics.

This is a controlled faithful baseline, NOT a universal assertion that max-Neural-LP is more accurate, and NOT a guarantee that every rule is necessary or true in the world.

### Initial deletion experiments

In initial LORO deletions, many removals changed no predictions. This motivated investigating unused rules and alternative supporting rules, independent rule execution, and joint compression.

**Do not say “LORO cannot break max-Neural-LP faithfulness.”** The full-domain analysis identifies indispensable rules whose removal DOES change outputs. The extraction theorem applies to the complete correctly extracted program, not arbitrary pruned subsets.

### What “remove the neural model” means

First freeze native source-model predictions and export the rules. Subsequently, execute the rules using only the graph and the rule program. During the audit, saved source predictions are still needed as the comparison reference; the neural model is not called by the standalone rule evaluator. No neural retraining was performed per deletion.

---

## 3. Dataset: exact benchmark envelope

The executed benchmark is **FB15K-237 v1, GraIL inductive split**, not full transductive FB15K-237.

Why: training and inductive-test graphs have disjoint entity sets. This evaluates transfer of entity-independent relational patterns to unseen test entities. Test relation types are known during training.

**Important correction:** do NOT claim that validation entities are disjoint from training entities. The relevant established separation is training versus inductive test.

### Frozen v1 statistics

| Item | Count / configuration |
|---|---:|
| Training-graph entities |1,594|
| Test entity universe |1,093|
| Relations audited |180|
| Training facts T |4,245|
| Observed training context T_I |3,184|
| Missing training targets T_M |1,061|
| Validation positives V |489|
| Test context S_I |1,993|
| Test positives S_M |205|
| Training classification examples |2,122|
| Validation classification examples |978|
| Test classification examples |410:205 positive+205 negative|

Read `Shared_Benchmarks/fb237_v1/manifest.json` in the package for seeds and hashes. Current manifest includes split seed42, train seed33, observed fraction0.75, train/validation/test negative seeds45/43/44, negative distance3, `neg_directed=true`, and validation contextT.

Contexts:
- Training: T_I; targetsT_M.
- Validation: T; targetsV.
- Test: S_I; targetsS_M.

The candidate constant universe includes context endpoints and positive-target endpoints. **Target edges are never added to the inference context.** Including endpoint names in the universe is not permission to insert target facts.

This envelope was frozen for controlled comparisons. It should not be silently changed to match a different library default. Some choices may differ from an original paper's exact protocol. Report deviations rather than claiming exact paper-score reproduction.

### Query convention

A fact is `relation(head,tail)`. A query is `(relation,tail)`, returning all possible heads. Traversal in the executor follows tail→head with explicit in/out relation orientation; inspect actual rule schema.

Full v1 test audit:

180 relations×1,093 tails=196,740 queries.

196,740 queries×1,093 head candidates=**215,036,820 binary decisions**.

“Full” means exhaustive over THIS frozen finite domain, not every possible input graph.

---

## 4. Completed max-Neural-LP v1 results

### 4.1 Full extraction and independent execution

Saved decision threshold:

`beta = gamma = 2.2387211385683423e-05`, acceptance uses strict `>`.

-550,491 weighted unfoldings.
-431,567 unique, untruncated rules after deduplication.
-Body-length counts: length0=88; length1=39,658; length2=216,162; length3=175,659.
-918,842 positive facts from the source model.
-918,842 positive facts from the rule program, exactly the same set.
-Zero disagreements over215,036,820 decisions.
-Soundness, completeness, Jaccard and binary agreement all1.0.

These are binary-output results, NOT equality of scores or probabilities.

### 4.2 LORO, activity, and supporting-rule counts

LORO is leave-one-rule-out of the extracted program. The neural model was not retrained or rerun separately for every deletion.

| Category relative to the full program on this domain |Rules|
|---|---:|
|Indispensable: has at least one uniquely supported output|39,371|
|Active but individually removable|5,174|
|Inactive: no output on this graph/domain|387,022|
|Total active|44,545|
|Total individually removable, including inactive|392,196|
|Full pool|431,567|

-90.8771987% of all rules individually removable.
-88.3848% of ACTIVE rules indispensable.
-1,106,893 distinct rule–fact supports for918,842 rule-positive facts.
-Mean distinct supporting rules per positive fact=**1.2046608666**, approximately1.205.

One rule counts ONCE per derived fact, however many grounding paths prove it. Do not confuse distinct-rule support with proof/path multiplicity.

**Individual removability is not simultaneous removability.** Two rules may each be safe to delete alone but unsafe to delete together.

### 4.3 Actual joint compression: executed v10

Method: **inactive-rule elimination followed by support-preserving greedy reverse deletion**.

1. Remove rules producing no facts on the audited graph.
2. Visit active rules lowest-confidence first. Ties follow reversed lexicographic rule ID in the actual implementation.
3. Delete a rule only if every output it produces retains another supporting rule.
4. Export the selected rules.
5. Freshly reload and independently recompute all predictions through Boolean sparse all-pairs matrix composition, separate from the trie-based support collector.

|Program|Rules|Reduction vs original|Disagreements|
|---|---:|---:|---:|
|Full extraction|431,567|—|0|
|Active-only export|44,545|89.6783%|0|
|Jointly pruned export|40,272|90.6684%|0|

Joint pruning removed4,273 additional active rules, or9.5925% of the active pool.

Both actual exported subsets were independently verified across the full215,036,820-decision domain and recovered the same918,842 model positives.

**39,371≤minimum sufficient subset size≤40,272.** Gap901 rules. This bound concerns subsets of THIS pool under THIS one-step graph/domain semantics.

The final subset is **inclusion-minimal**: deleting any remaining rule loses some output. It is NOT proved minimum-cardinality. A different order or optimizer might find a smaller cover.

Compression plus both independent verification passes took304.558736 seconds in the previous sandbox, excluding source-reference preparation. This is NOT a deployment inference-speed benchmark. Twelve unit/integration tests passed in that environment; rerun them in a new environment.

This heuristic should not be claimed as an invented algorithm or as PC.

### 4.4 Confidence-based top-k pruning

k is **per head predicate**, not global. Source threshold is not retuned per subset.

|Selection|Retained rules|Completeness vs model positives|Soundness|
|---|---:|---:|---:|
|Top50/predicate|9,000|19.946955%|100%|
|Top100/predicate|18,000|29.006837%|100%|
|Top500/predicate|89,619|58.571550%|100%|

Top500 binary agreement≈99.822978%, despite poor positive recovery. Always-negative agreement≈99.572705%. Shared negatives dominate full-domain agreement; show completeness and positive-set overlap prominently.

### 4.5 Ground-truth classification is separate

On the410 frozen test examples:
-TP82, FP36, FN123; therefore TN169.
-Precision69.4915%, recall40%, F1=0.507739938≈50.77%.

A program exactly matching the source decisions on these examples must have the same task metrics. These numbers are NOT claimed to reproduce the paper's published F1 exactly. A causal explanation of the difference from the original table is not established.

### 4.6 Recursive experiment

One-step execution was compared conceptually with synchronous recursive closure:

`D_(i+1)=D_i union T_R(D_i)`.

The actual recursive run hit the fact cap and did NOT converge. Limits included max_iter10, max_facts2,000,000, max_seconds1,800. Completed iteration1 produced918,842 derived facts, closure919,125, new917,132. Do not interpret this as final closure or divergence metrics.

A cap/timeout/nonconverged run is inconclusive. One-step equivalence does not imply recursive equivalence.

### 4.7 Smaller earlier example is superseded for headline purposes

An earlier audit covered378 queries×1,093 heads, not the full domain. It found4,207 exact positives and an independently verified1,062-rule subset, with925 indispensable rules. Its99.74% individual redundancy is NOT the full-domain figure. Do not mix that example with the exhaustive results above.

---

## 5. Critical limitations and interpretation

1. **Graph-specific oracle compression:** support-based selection used the test graph. It is a diagnostic, not a selector demonstrated to generalize without test access.
2. **No test leakage in future learned selectors:** do not feed LoH or PC a candidate pool filtered by activity or pruning on the test graph. Start from a justified train-derived pool; use the same pool across comparable selectors.
3. An inactive rule can matter on another graph or after graph enrichment.
4. Source-relative soundness/completeness are not truth-relative precision/recall.
5. Binary equality is not score equality.
6. Full program faithful does not imply every subset faithful.
7. Preserving outputs of an already-unfaithful extracted program does not make it faithful to its source model.
8. Under fixed one-step positive-rule subset semantics, deletion cannot introduce positives: it may remove false positives but cannot repair source false negatives absent from the full program.
9. Unknown KG facts are not automatically truly false. State the negative-sampling convention.
10. No RNNLogic, PC, LoH, max-v2/v3/v4 results have been executed or established.

---

## 6. Supervisor feedback and requested diagnostic

The supervisor encouraged keeping multiple research lines open rather than prematurely committing to one technique.

The supervisor specifically asked whether the mean supporting-rule count≈1.205 would be calculated for BOTH max-Neural-LP and RNNLogic. Answer: yes. It could characterize redundancy and help interpret selection in RQ2.

Recommended comparison:
-Mean supporting DISTINCT rules per rule-derived positive fact.
-Fraction with zero/one/multiple supports under clearly specified denominators.
-Support histogram/quantiles, and per-relation summaries.
-Inactive-rule fraction.
-Individually necessary/removable rules under the specified executor.

For incomplete extraction, report support both over rule-positive facts and source-model positives; the latter may include zero-supported source positives. Do not silently compare different denominators between learners.

**RNNLogic caution:** multiple supports do not establish functional redundancy. Native weights, counts, softmax competition, or MLPs may make several rules jointly necessary. Boolean LORO measures redundancy of the Boolean extracted program, not automatically sensitivity of the native predictor. If native rule ablations are added, label them separately and keep weights fixed unless explicitly studying retraining.

The supervisor's suggested workflow includes: unique rule extraction/counts; graph+rule-only inference; exhaustive decision comparison; counts of model/rule positives; soundness/completeness/Jaccard/agreement; classify disagreement causes as missing extraction, limited extraction, or aggregation mismatch; then LORO and rule-support analysis.

---

## 7. RNNLogic: immediate task and missing dependencies

### What has NOT been supplied

No verified RNNLogic repository/version, native checkpoint, training run, scorer, decoder, threshold specification, or artifact location has been provided in this conversation. Do NOT pretend a real native RNNLogic adapter already exists.

### Architecture to investigate, not blindly assume

The prior literature reading focused on an inductive **RNNLogic without entity embeddings** variant. The paper's non-embedding linear predictor uses learned rule weights and path counts with a softmax; a RNNLogic+ variant uses an MLP over path-count-weighted rule embeddings. Embedding-augmented variants have different inductive suitability.

Read the exact repository and equations. Confirm which variant is actually available. Do not call a model with different aggregation “the source RNNLogic.”

### Required distinctions

A. **Native source model:** exact checkpoint, predictor, rule pool used internally, evidence aggregation, scoring, and fixed decision rule.

B. **Standalone symbolic program:** normalized extracted rules under explicitly specified Boolean one-step semantics.

C. Optional **standalone native-semantics executor:** reproduces the original rule-weight/count/scoring computation without the original neural runtime. This is different from ordinary Boolean rules and must be labeled separately.

RQ1 can examine B versus A, and C versus A may validate implementation. Agreement of C alone does not prove that ordinary Datalog rules B are faithful.

### First practical milestone

1. Inspect the uploaded bundle and paper/repository sources.
2. Inventory available/missing RNNLogic artifacts.
3. Ask targeted questions only for genuine blockers: repository, variant, checkpoint, Colab/local environment and hardware.
4. If no checkpoint exists, prepare a clearly labeled reproducible training plan on the frozen v1 training context/targets. Do not train on the inductive test graph.
5. Confirm inductive suitability, relation/inverse mapping, scorer orientation, candidate universe and training objective before implementing the adapter.
6. Run a tiny native-inference sanity check; verify adapter scores against native outputs before freezing a full reference.
7. Produce a smoke-test export with real RNNLogic, followed by full-domain evaluation if feasible.

### Native decision semantics

The frozen comparison needs a validation-defined binary decision rule. RNNLogic may natively be evaluated by rankings, not calibrated Boolean thresholds. State that a validation-selected binary operating point is an evaluation adaptation. Record whether thresholds are global/per-relation, what scores are used, tie behavior, and whether softmax normalizes over the full entity universe. Never reuse max-Neural-LP beta numerically for RNNLogic.

A top-k candidate list is not an exhaustive native prediction tensor unless missing-candidate semantics are verified. Softmax over sampled candidates cannot silently stand in for softmax over all candidates.

### Extraction completeness

Record beam width, sampling count, maximum length, filtering and deduplication, retained rule count, random seed, and whether export is exhaustive over the trained predictor's actual rule pool. “Full exported pool” may not mean all rules that a generator could produce.

Disagreements require diagnosis. Distinguish insufficient extraction coverage, omitted low-confidence rules, path multiplicity, cross-rule aggregation, softmax competition, representation differences, orientation bugs and universe mismatches. Do not assert an inherent theoretical impossibility based on one empirical mismatch.

---

## 8. Existing implementation: reuse carefully

### Included framework

`rule_only_audit/` contains:
-`prepare.py`: working max adapter and normalized-native-export import path.
-`audit.py`: model-free Boolean rule execution, baseline comparison, support counts, LORO, optional reverse-delete, top-k, capped recursion.
-`export_native.py`: normalized export helper, NOT an actual RNNLogic native scorer.
-`compress_full_graph.py`: exhaustive max-v1 compression and independent verifier.
-`run_sweep.py`, example configuration, vendored max scorer/extractor and tests.

`RuleOnly_v9_MaxNeuralLP_RNNLogic.ipynb` exists but its name is NOT evidence of an implemented native RNNLogic integration. Toy normalized export round-trip tests are not real RNNLogic results.

### Model-dependent / model-free separation

**Preparation requires native model access.** Export graph, constants, query plan, predictions, rule pool and provenance. The audit then uses only the exported bundle.

Bundle schema: `rule-only-audit-v1`. Read actual schema and importer code before emitting data.

Typical framework commands, subject to inspecting CLI:

```bash
pip install -r rule_only_audit/requirements.txt
python -m unittest discover -s rule_only_audit/tests -v
python rule_only_audit/audit.py --help
python rule_only_audit/prepare.py --help
```

Historical full compression command:

```bash
python compress_full_graph.py --bundle reference --rules rules_full_regenerated.jsonl.gz --out recomputed
```

Only-export verification:

```python
from compress_full_graph import verify_export
report = verify_export('reference', 'results/rules_joint_pruned.jsonl.gz', 'reverified.json')
assert report['baseline']['exact_on_audited_domain']
```

### Domain modes

-`all`: all benchmark relation×tail queries and all heads.
-`examples`: relation–tail queries represented in classification examples, all heads per query; not exhaustive.
-`sample`: fixed-seed query sampling, not exhaustive unless explicitly demonstrated.

Empty rule bodies represent identity. Inverse body directions and duplicate proof paths need tests. Negative learned weights must not be treated as independent positive logical confidence without an explicit interpretation.

### Stale documentation warnings

Some older README/notes/config comments predate later clarifications:
-Any claim of train/validation/test THREE-WAY disjoint entity universes is incorrect here; the crucial separation is train versus inductive test.
-Any statement that RNNLogic “breaks faithfulness” or is already a certified novelty is a hypothesis/overstatement, NOT a result.
-Paths under a hypothetical `RNNLogic_repro/v1/` in example configs are examples, not proof files exist.
-Do not use the earlier378-query subset as an exhaustive result.

---

## 9. PC paper: user wants a bounded additional comparison

Paper: **Probabilistic Circuits for Knowledge Graph Completion with Reduced Rule Sets**, arXiv:2508.06706.

User read it and explicitly selected BOTH:
1. The authors' PC learning/probabilistic inference transferred to max-Neural-LP rules.
2. PC-guided selection with the existing Boolean executor unchanged.

The appendix mentions a supplementary project `PC-Context-Learning`. Public searches and inspection of the downloaded arXiv v2 manuscript-source archive did not locate that implementation. This is an access/reproducibility blocker, not proof that code is unavailable anywhere.

The user has emailed first author Jaikrishna Manojkumar Patil requesting the code. **Awaiting response. No PC experiment has run.** Do not send another email automatically.

Pipeline described in the paper: PyClause rule associations; Hidden Chow-Liu Tree structure; EM through Julia/Juice; SingletonLB, SingletonExact, optional GreedyLB.

A potentially important version difference needs inspection: v2 describes unassociated indicators as missing observations, whereas v1 describes binary contexts. Do not replace missing evidence with zero or use independent Bernoulli marginals and call it the published method. Validate source code, evidence masks and tiny circuit probabilities first.

Train/validation-selected PC subsets must not use the test-active/pruned pool. Optional PC-ranked reverse-delete with test support constraints is an oracle experiment and must be labeled separately. Its exact preservation comes from support constraints and verification, not PC itself.

The39,371 lower bound applies to Boolean subsets on the fixed graph; it does NOT bound a PC system that changes inference semantics.

PC is optional/complementary. Do not indefinitely delay RNNLogic while waiting. Protocol included as `PC_MaxNeuralLP/EXPERIMENT_PROTOCOL.md`.

---

## 10. How to conclude RQ1 and transition to LoH

Do not pre-write a favorable result. Possible conclusions:

-If both models' full programs are faithful but large: compact selection is the main unresolved practical problem.
-If RNNLogic's Boolean extraction disagrees: diagnose extraction completeness and aggregation semantics before attributing failure to architecture.
-If redundancy differs: examine how candidate generation and inference influence selection sensitivity.

Summarize each learner with the same clearly defined metrics, but do not force semantically different quantities into one misleading table. A model-specific native comparison can accompany the shared Boolean audit.

### RQ2: LoH selection

LoH means **Logic of Hypotheses**, not LORO. Prior proposal references Bizzaro & Daniele, arXiv:2509.21663. Read the primary paper and check actual capabilities; no relational implementation or theorem has been established in this project.

Working idea: ground candidate KG rule firings into sparse example×rule features and adapt LoH as a selection layer. Two targets:

**A: Ground-truth labels.** Aim for predictive quality, possibly departing from source behavior.

**B: Frozen source-model outputs.** Aim for fidelity/distillation.

Confidence vs LoH vs PC where feasible should be compared WITHIN the SAME rule-source pool and at matched budgets. “LoH versus max-Neural-LP” is too vague: learner, candidate quality, selector and inference semantics are different axes.

No assumption that LoH is better. Its generalization and discretization must be tested. A theorem for discretizing a selection model is not automatically a theorem of fidelity to the original KG model.

### RQ3: budget curves

Sweep relative and/or per-predicate budgets with identical conventions. Plot size versus fidelity and size versus labeled-data performance. Analyze positive completeness/Jaccard rather than relying on negative-dominated agreement. Report minimum sizes reaching specified fidelity targets and, if justified, areas under curves. Repeat on additional splits as feasible.

The current40,272-rule test-graph oracle is a reference point, not a no-test-access learned selector. Preserve that distinction.

### AnyBURL

Discussed but not committed. It learns symbolic rules directly, so it is not an equivalent neural extraction-faithfulness source. It could be an optional RQ2/RQ3 rule-source extension or frozen-system compression baseline. Do not add it as mandatory before completing the two core models.

---

## 11. Metrics to implement and report

Let M+ be source-model accepted facts and R+ be rule-derived facts on the exact same domain.

-Source-relative soundness=`|R+∩M+|/|R+|`.
-Source-relative completeness=`|R+∩M+|/|M+|`.
-Jaccard=`|R+∩M+|/|R+∪M+|`.
-Binary agreement over ALL audited decisions, with denominator explicit.
-Absolute disagreement count and disagreeing-query count.
-Rule-only positives and model-only positives separately.
-Labeled-data precision/recall/F1 and appropriate score-based metrics separately.
-Unique rule count, body lengths, inactive rules, LORO categories, support distribution.

Specify empty-denominator behavior. Do not fabricate AUC from Boolean decisions. Do not compare exact MRR, truncated lower-bound MRR, filtered and unfiltered ranking without documenting differences.

For RNNLogic, provide concrete disagreement examples with rule supports, path counts and native score computation where possible. Such examples often explain more than a single agreement percentage.

---

## 12. Reproducibility and acceptance criteria

A credible first RNNLogic milestone should include:

1. Exact repository version and model variant.
2. Training/evaluation commands and dependency versions; actual logs if executed.
3. Native checkpoint provenance and hash, or an explicit statement it is still missing.
4. Split/context/query/entity/threshold definitions.
5. Rule export metadata and consistent IDs/orientation.
6. Adapter score checks against native code on real examples.
7. Frozen reference bundle and model-free baseline evaluation.
8. Separate smoke-test versus exhaustive coverage labels.
9. All metrics with clear denominators, support counts and initial discrepancy diagnosis.
10. A runnable Colab notebook or equivalent script, with tests and saved results. The user's prior preference is a clean Colab workflow using Google Drive.

The model may need training; the max compression does not. Explain resource requirements before launching expensive jobs. Record timeouts as incomplete. Do not promise CPU/GPU speedups without measurement.

---

## 13. Files and provenance

### Accompanying handover ZIP

`Gemini_RNNLogic_Onboarding_Package.zip` should contain:
-This handover.
-`Shared_Benchmarks/fb237_v1/`: frozen graphs, examples, manifest.
-`rule_only_audit/`: inspectable implementation and tests, no claim of native RNNLogic support.
-`PC_MaxNeuralLP/EXPERIMENT_PROTOCOL.md`.
-`FullGraph_Compression_v10/RESULTS.md`, compression summary and independent verification reports.
-Latest expanded Persian supervisor PDF and English progress PDF.

The compact handover ZIP deliberately does not duplicate the full15MB executed-results archive. Upload that archive as a second file if the receiving assistant needs the exact full rule pool, exported subsets and full reference arrays.

### Full executed max archive

`FullGraph_Compression_v10_Executed_Results.zip`: actual reference, full rules, subsets, verification reports, sources and logs.

Previously uploaded Drive copy:
https://drive.google.com/file/d/1ZeVlLC50Xfhfkj5iHIDi77mO_oNvMrQl/view

Reproducibility notebook:
https://colab.research.google.com/drive/1MMCcEab-Kpx3HLlpBPd0e0fJcoEzBED6

The notebook was prepared for reruns; numerical results came from actually executed scripts, not execution of that notebook itself.

### Drive organization known from earlier work

Shared_Benchmarks is a SIBLING of MaxNeuralLP_repro, not inside it. Access permissions and mount paths must be checked in the new environment.

Shared_Benchmarks folder ID:`1vKNsI4WlCF-1yk4mDUphbgd2WQJLg1GQ`.
User exhaustive audit/result folder ID:`1YrZm0Q0srdsqQcsFZ_286MhxcObn_8O_`.

These IDs are prior provenance, not proof of current access. Do not invent new artifact IDs or claim Drive files were inspected without doing so.

### Hash evidence

Regenerated max reference matched the user's original full-run manifest byte-for-byte:
-Context SHA256:`73b4e20fd35c719e9cec0e3e534df6e844b189a19729b6bb1802c9201a868d39`.
-Entities:`544da915ef1d219ded964e0cce56c267443cbc72fc6911db2be9b876d9b06a7f`.
-Queries:`80c98326654423194c13aef5536205ac984c585682c10f1a5642d7ed56a8f189`.
-Prediction NPZ:`8dc166469698ec7f34d076482ab8242add1c3c34adf10f226fd99caedd07958f`.
-Model:`90a99e77fb6575715886f744ce1197a95990b402e3d3b7430636f33f8f775bf4`.

Context here refers to the prepared reference representation, not necessarily raw S_I.txt, which has its own manifest hash. Gzip archive hashes may differ due to metadata even when decompressed rules match.

---

## 14. Primary literature to consult

These are entry points, not a certified exhaustive review:

-Qu et al., **RNNLogic: Learning Logic Rules for Reasoning on Knowledge Graphs**, ICLR2021: https://arxiv.org/abs/2010.04029 . Locate and verify the authors' repository rather than assuming a particular URL or branch.
-Tena Cucala, Cuenca Grau & Motik, **Faithful Approaches to Rule Learning**, KR2022: https://proceedings.kr.org/2022/50/kr2022-0050-tena-cucala-et-al.pdf .
-Teru, Denis & Hamilton, **Inductive Relation Prediction by Subgraph Reasoning**, ICML2020: https://arxiv.org/abs/1911.06962 .
-Wang et al., **Faithful Rule Extraction for Differentiable Rule Learning Models**, ICLR2024: http://www.cs.ox.ac.uk/people/ian.horrocks/Publications/download/2024/WangCG024.pdf . Relevant dataset-specific DRUM extraction prior art; do not claim fixed-graph faithful extraction is entirely new.
-Patil et al., **Probabilistic Circuits for Knowledge Graph Completion with Reduced Rule Sets**: https://arxiv.org/abs/2508.06706 .
-Gu, Guan & Missier, **Building Rule Hierarchies for Efficient Logical Rule Learning from Knowledge Graphs**: https://arxiv.org/abs/2006.16171 .
-Ott, Meilicke & Samwald, **SAFRAN**: https://arxiv.org/abs/2109.08002 .
-LoH working reference: https://arxiv.org/abs/2509.21663 . Verify bibliographic details and actual scope directly.

Prior searches did not identify an exact matching max-Neural-LP compression audit or a formal RNNLogic faithfulness analysis. This is NOT proof that none exists. General rule pruning, redundancy-aware aggregation, set cover and model distillation are established ideas.

---

## 15. What to do in your FIRST response

Do not immediately emit a large unverified notebook. Instead:

1. Briefly restate the scientific objective and distinguish native RNNLogic predictions from Boolean rule execution.
2. State which supplied files you actually inspected and inventory available artifacts.
3. Identify the smallest set of missing inputs blocking a real run.
4. Check the official paper/repository and propose the appropriate inductive variant based on evidence.
5. Give a short staged implementation plan: native baseline → verified export → independent rule execution → discrepancy analysis → support/LORO diagnostics.
6. Ask for any required repository/checkpoint/environment information that cannot be established from files.

If training is required, explain this honestly. If a repository assumes a transductive setting or entity embeddings, explain what adaptation is needed before presenting results as inductive.

**Success means a reproducible, interpretable result—even if it is negative—not a predetermined claim that RNNLogic fails or LoH wins.**
