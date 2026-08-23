# Candidate-OPD Amendment 2: prospective shadow Recall@100 confirmation

**Recorded:** 2026-08-12, before computing any metric on the shadow holdout  
**Status:** prospective amendment for a secondary, hypothesis-generating signal  
**Official NFCorpus test status:** locked and excluded

## 1. Why this amendment exists

The inspected NFCorpus development results failed the amended primary candidate-freshness gate. Fresh-current KD preserved the untouched baseline under both noninferiority tests, but its nDCG@10 effects versus static-diverse KD and dynamic-noKD were below +0.005 and both confidence intervals crossed zero. That failure remains binding.

The development analysis nevertheless showed a secondary Recall@100 signal for fresh-current KD relative to dynamic mining without KD. Because this endpoint and contrast were selected after inspecting development results, they are explicitly **hypothesis generating**. This amendment records a single prospective shadow-holdout test of that secondary hypothesis before any shadow metric is computed.

This study cannot rescue, reverse, or replace the failed candidate-freshness primary claim. At most, it can provide independent evidence for the narrower hypothesis that, for the already trained configuration, teacher feedback improved Recall@100 relative to otherwise dynamic current-candidate mining.

## 2. Frozen shadow holdout

### 2.1 Deterministic construction

Let `train_qids` be the NFCorpus training query IDs in lexicographic order, exactly matching the order that `dataset.query_ids("train")` returns. For this amendment, obtain that list with a train-qrels-only reader over `qrels/train.tsv`; do not instantiate a loader that enumerates qrels files or scans the shared query file merely to construct the split. Construct the same fixed permutation used by the pilot:

```python
rng = numpy.random.default_rng(20260812)
ordered = numpy.asarray(train_qids)[rng.permutation(len(train_qids))]
```

The partitions are fixed as follows:

| Permuted positions | Count | Role |
|---:|---:|---|
| `0:384` | 384 | parameter-update queries used by the completed run |
| `384:512` | 128 | internal validation queries used by the completed run |
| `512:1024` | 512 | **shadow holdout for this amendment** |

Python slice semantics apply: position 512 is included and position 1024 is excluded. No replacement or eligibility filtering may be performed after the permutation. If fewer than 1,024 training query IDs are available, the study stops rather than changing the definition.

Before evaluation, write and retain:

- the ordered list of 512 shadow query IDs;
- its SHA-256 digest using newline-joined UTF-8 query IDs;
- the SHA-256 digests of the 384 update-query and 128 internal-validation-query lists;
- a zero-overlap assertion among all three partitions.

### 2.2 Meaning of "untouched"

Before this amendment, no shadow query may have contributed to:

- parameter updates;
- epoch or hyperparameter selection;
- candidate generation used for training;
- teacher scoring used for training;
- early stopping;
- development reporting or model selection;
- any retrieval metric.

Immutable base-query embeddings may already exist in a frozen cache spanning training queries and, if previously used, development queries. That cache must exclude the official test split. Its existence does not authorize inspecting shadow rankings, labels, or metrics. The cache and encoder hashes must remain unchanged.

Only the NFCorpus **train** qrels file may be opened by the shadow evaluator, and metric computation must retain only the 512 fixed IDs. Query representations must come from the already frozen cache, with provenance showing that the cache was built without the official test split, or from an equivalently pre-frozen shadow-only artifact. If neither is available, the study stops. The evaluator must not load, parse, enumerate, or inspect official test queries or test qrels.

## 3. Frozen checkpoints and analysis inputs

Evaluate only the already trained, selected checkpoints for the same five matched seeds:

\[
\{13,17,23,29,31\}.
\]

The required arms are:

- untouched baseline;
- dynamic mining without KD;
- static-diverse KD, for description only;
- fresh-current KD.

Before any shadow inference, record a SHA-256 digest for every checkpoint or complete state artifact for every arm and seed. Also hash:

- the exact training configuration;
- student encoder and immutable document-embedding cache;
- teacher model artifact;
- corpus/document-ID ordering;
- evaluation code;
- repository source snapshot or commit, where available.

If an exact selected checkpoint was not persisted, that arm/seed cannot be recreated for this study. Re-running training, even with the same random seed, counts as retraining and is prohibited by this amendment.

No checkpoint may be changed after development inspection. In particular, this amendment permits no:

- retraining or additional gradient update;
- new epoch selection;
- learning-rate, trust-weight, supervised-weight, KD-weight, or temperature change;
- candidate-mixture change;
- checkpoint averaging;
- seed substitution or exclusion;
- query or document encoder change;
- dev-driven post-processing or score calibration;
- retrieval-depth or metric implementation change.

## 4. Hypothesis H2 and estimand

### 4.1 Primary H2

For each shadow query and each matched seed, compute Recall@100 for fresh-current KD and dynamic-noKD. The primary effect is

\[
\Delta^{\mathrm{shadow}}_{R@100}
=
\operatorname{Recall@100}(\text{fresh-current KD})
-
\operatorname{Recall@100}(\text{dynamic-noKD}),
\]

averaged over the fully crossed set of five seeds and 512 shared query IDs.

H2 passes only if all three conditions hold:

1. \(\Delta^{\mathrm{shadow}}_{R@100}\ge +0.005\);
2. the lower endpoint of the crossed paired **two-sided 95% bootstrap confidence interval** is strictly above zero;
3. the aggregate per-seed effect is positive in at least four of five matched seeds.

### 4.2 Required baseline-utility conditions

H2 cannot pass unless fresh-current KD is also noninferior to the untouched baseline on both:

- Recall@100;
- nDCG@10.

For each metric \(M\), define

\[
\Delta_{M,\mathrm{base}}
=M(\text{fresh-current KD})-M(\text{untouched baseline}).
\]

Noninferiority requires the crossed paired **one-sided 95% bootstrap lower bound** to be strictly greater than \(-0.005\). A point estimate within the margin is insufficient.

### 4.3 Static-diverse comparison

Fresh-current versus static-diverse KD may be reported as a descriptive effect with arm means and per-seed values. Its numerical result is not a confirmatory criterion and cannot be used to restore the failed candidate-freshness claim. Availability and provenance of the predeclared static artifacts remain covered by gate condition 6 solely to make the required descriptive report complete.

The mixed Candidate-OPD arm is outside this amendment. Its development result was already rejected as the primary candidate treatment for this configuration.

## 5. Crossed paired bootstrap

Seeds and queries are crossed: every seed-specific checkpoint is evaluated on the same 512 queries. They must not be analyzed as though queries were nested independently inside seeds.

Use 50,000 bootstrap replicates and random seed 20260812. For each replicate:

1. sample five matched seed indices with replacement;
2. independently sample 512 shared query indices with replacement;
3. take the Cartesian product of sampled seed and query indices;
4. average the paired per-query treatment differences over that Cartesian product.

For H2 superiority, use the 2.5th and 97.5th percentiles as the two-sided 95% interval. For baseline noninferiority, use the 5th percentile as the one-sided 95% lower bound.

All arms must contain exactly the same five seeds and exactly the same 512 query IDs. Missing arms, missing queries, replacement seeds, or intersection-only pairing invalidate the analysis.

## 6. Exact shadow go/no-go gate

The shadow decision is **H2 supported on the shadow holdout** only if every condition below is true:

1. fresh-current minus dynamic-noKD Recall@100 is at least +0.005;
2. its crossed paired two-sided 95% interval has lower endpoint greater than zero;
3. the Recall@100 direction is positive in at least 4/5 seeds;
4. fresh-current versus baseline Recall@100 has a crossed paired one-sided 95% lower bound greater than -0.005;
5. fresh-current versus baseline nDCG@10 has a crossed paired one-sided 95% lower bound greater than -0.005;
6. exactly the five frozen matched-seed checkpoints are present for every required arm;
7. every checkpoint, configuration, encoder, cache, corpus ordering, and analysis-code hash matches the frozen provenance record;
8. the 512 query IDs equal positions `512:1024` of the specified permutation and are disjoint from update and internal-validation IDs;
9. no checkpoint was retrained, updated, averaged, substituted, or selected using shadow information;
10. no official test query, qrel, ranking, or metric was accessed.

Failure of any condition yields **H2 not supported**. No condition may be replaced by a favorable secondary metric.

## 7. Reporting requirements

Report all of the following, including unfavorable values:

- arm means for Recall@100 and nDCG@10;
- the fresh-current versus dynamic-noKD Recall@100 point effect and crossed paired 95% interval;
- all five per-seed Recall@100 effects and the positive-seed count;
- fresh-current versus baseline Recall@100 and nDCG@10 effects;
- the one-sided 95% lower bound and -0.005 margin decision for both baseline comparisons;
- descriptive static-diverse arm means and fresh-minus-static effects;
- the 512-query ID hash and partition-overlap audit;
- every checkpoint and code/data artifact hash;
- any missing, malformed, or excluded artifact;
- the exact gate result and every failed condition.

Do not tune, select, or rewrite the hypothesis after observing shadow output. If an implementation error is discovered after metrics are visible, archive the failed analysis and treat any corrected rerun as exploratory unless a new untouched holdout is defined prospectively.

## 8. Claim boundary and official-test lock

A passing result supports only this statement:

> On the prospectively defined 512-query NFCorpus training shadow holdout, the already trained fresh-current KD checkpoints improved Recall@100 over the matched dynamic-noKD checkpoints while remaining noninferior to the untouched baseline under the prespecified margins.

It does not establish:

- the original candidate-freshness primary claim;
- superiority to static-diverse KD;
- benefit of pure on-policy candidate selection in general;
- robustness to retraining, other corpora, ANN search, or index lag;
- out-of-domain or production utility.

The official NFCorpus test split remains locked regardless of the shadow result. A passing shadow gate does not automatically authorize official-test evaluation; that would require a separate prospective decision and confirmation protocol. A failed shadow gate ends this H2 confirmation attempt for the existing checkpoints.

## 9. Pre-evaluation design audit

**Audit recorded:** 2026-08-12, before shadow inference or metric computation  
**Audit scope:** written protocol and source-level data-access/statistical design only; no checkpoint, cache payload, query list, qrel, ranking, or metric was opened or computed  
**Verdict:** **PASS prospectively, subject to the existing pre-inference artifact and provenance gates**

- **Internal consistency: PASS.** The failed development primary gate remains binding; H2 is explicitly secondary and hypothesis generating. The static arm is descriptive, while its artifact completeness requirement is now explicit and does not turn its numerical result into a confirmatory criterion.
- **Leakage control: PASS.** Shadow IDs are derived only from train qrels, fixed before evaluation, and disjoint from update and internal-validation IDs. The evaluator must fail closed unless query representations have frozen provenance excluding the official test split; no test query or test qrel access is permitted.
- **Statistical design: PASS.** The paired estimands use identical seeds and shared query IDs; the independent seed/query resampling and Cartesian-product average match the crossed design. The superiority and two noninferiority conditions form a conjunctive gate, so no favorable endpoint can substitute for a failed condition. Five seed clusters limit precision and generalizability, but that limitation is reflected in the narrow claim boundary and does not create an internal inconsistency.
- **Freeze integrity: PASS.** No endpoint, contrast, margin, confidence level, bootstrap count, seed-consistency rule, or decision threshold was changed by this audit. Artifact availability and hash equality remain execution-time conditions; this audit does not attest that the required artifacts exist or match.
