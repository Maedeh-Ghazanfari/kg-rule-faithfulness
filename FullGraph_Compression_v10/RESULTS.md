# Executed full-graph rule compression — max-Neural-LP / FB15K-237 v1

## Result

| Rule program | Rules | Removed vs original | Full-graph disagreement |
|---|---:|---:|---:|
| Original extraction | 431,567 | — | 0 (user's v9 audit) |
| Active-only export | 44,545 | 89.6783% | **0** (fresh independent verification) |
| Jointly pruned export | **40,272** | **90.6684%** | **0** (fresh independent verification) |

The two newly exported subsets both derive **918,842 facts**, exactly matching the frozen model's accepted facts. Soundness, completeness, Jaccard and binary agreement are all **1.0**. Each check covers **196,740 relation-tail queries × 1,093 head candidates = 215,036,820 binary decisions**, not merely classification examples.

Joint pruning removed **4,273 additional active rules** (9.5925% of the active pool). The original full-pool LORO lower bound is **39,371 indispensable rules**. Therefore, among subsets of this extracted pool preserving all one-step outputs on this fixed graph:

**39,371 ≤ minimum sufficient subset size ≤ 40,272.**

The remaining gap is **901 rules**. It is not legitimate to delete those 901 automatically: some retained rules collectively cover facts with alternative choices. The final subset is **inclusion-minimal** on this domain: every retained rule has a sole-witness output relative to the final subset. Inclusion-minimal is not minimum-cardinality.

## What was actually executed

1. Regenerated the exhaustive reference from the already-saved model_AB.json and saved beta; **no training**.
2. Confirmed the graph, entity list, query list and model-prediction NPZ are **byte-identical** to the four hashes in the user's supplied full-run manifest. Model SHA-256 also matches `90a99e77fb6575715886f744ce1197a95990b402e3d3b7430636f33f8f775bf4`.
3. Regenerated the forward-headed pool deterministically from that saved model at gamma=beta=2.2387211385683423e-05. The exact regenerated pool is included; archive-level gzip hashes can differ due to metadata.
4. Identified active rules via existential Boolean traversal on the original S_I graph and exported 44,545 rules with original IDs.
5. **Freshly reloaded** the active export and executed it by whole-relation Boolean sparse matrix composition; compared with all frozen model decisions.
6. Collected rule–fact support using the v9 trie executor, then reverse-deleted rules from lowest confidence upward, only when all outputs remained supported. Tie order is reversed lexicographic rule ID.
7. Checked preservation and inclusion-minimality per predicate. Exported the 40,272-rule joint subset.
8. **Freshly reloaded** the joint subset and independently recomputed all-pairs predictions by Boolean matrix composition. No pruning incidence/support data were reused by this verifier.
9. Twelve unit/integration tests passed, including direct composition versus trie traversal, duplicate-support safeguards, empty bodies/inverses, and a complete toy compression/export/verification round trip.

Compression plus both independent verifications took approximately **305 seconds in this sandbox**, excluding source-reference preparation. This is not a promised Colab runtime.

## Scope and limitations

- This is **test-graph oracle compression** on the fixed FB15K-237 v1 S_I context, with the frozen entity universe. It does not show that a subset selected without test-graph access generalizes to unseen graphs.
- Equality is for **one-step Boolean predictions**, not scores/probabilities or recursive closure.
- An inactive rule can become active on a different or enriched graph. The subsets must not be substituted into the recursive experiment as if equivalence were guaranteed.
- We did not prove the globally smallest subset. Another deletion order or an exact optimizer could find a different/smaller cover.
- This is not an RNNLogic or v2–v4 result.
- No claim of faster inference is made; that requires a timed deployment benchmark.

## Files

- `results/rules_active.jsonl.gz` — actual 44,545-rule program.
- `results/rules_joint_pruned.jsonl.gz` — actual 40,272-rule program.
- `results/active_verification.json`, `results/joint_pruned_verification.json` — complete independent verification, with per-predicate metrics.
- `results/compression_summary.json` — counts, bounds, method, timing and provenance.
- `results/*rule_ids.json` — selected and indispensable rule IDs, relative to the included regenerated full pool.
- `results/per_predicate/` — checkpointed support/pruning summaries.
- `reference/` — frozen reference bundle; four key files byte-identical to the user's supplied run.
- `reference_match_to_user_run.json` — explicit hash comparison.
- `rules_full_regenerated.jsonl.gz` — exact full rule pool used in this experiment.
- `compress_full_graph.py`, `audit.py` — executable source.
- `FullGraph_Compression_v10.ipynb` — Colab follow-up using your existing v9 Drive outputs. CPU only; no source model required.
- `execution.log`, `preparation.log`, `compression_tests.log` — actual console logs.

## Rerun locally without a neural model

From this extracted folder:

```bash
pip install numpy scipy
python compress_full_graph.py --bundle reference \
  --rules rules_full_regenerated.jsonl.gz --out recomputed
```

To verify only one exported subset, independently of pruning:

```python
from compress_full_graph import verify_export
report = verify_export('reference', 'results/rules_joint_pruned.jsonl.gz',
                       'reverified_joint_subset.json')
assert report['baseline']['exact_on_audited_domain']
```

The output directories should be fresh for a changed experiment. Checkpoint reuse is intended only for the same reference and rule pool.
