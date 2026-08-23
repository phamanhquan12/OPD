# Candidate-policy distillation for dense retrieval: research conclusion

**Recorded:** 2026-08-12  
**Status:** one narrow empirical hypothesis supported; the original candidate-freshness hypothesis rejected  
**Official NFCorpus test:** locked; no ranking or metric computed

## Executive verdict

The research program has produced a rigorous but deliberately narrow positive result.

> On the prospectively defined 512-query NFCorpus training shadow holdout, the already trained fresh-current KD checkpoints improved Recall@100 over the matched dynamic-noKD checkpoints while remaining noninferior to the untouched baseline under the prespecified margins.

This statement is secured by a successful prospective shadow gate, immutable checkpoint and analysis provenance, exact full-corpus evaluation, five matched training seeds, and crossed paired seed-by-query inference.

The broader claim that current-candidate provenance is better than a compute-matched static-diverse KD policy is **not secured**. It failed the repaired development primary gate, and the shadow comparison with static-diverse KD was descriptive and inconclusive. The positive shadow result therefore supports the contribution of teacher KD within this particular adaptive training protocol, not a general advantage of on-policy candidate freshness.

## 1. What is and is not a defensible literature gap

The literature review rules out the broad claim that distillation for embedding retrieval is missing. Dense retriever KD, refreshed hard negatives, iterative retriever-reranker training, and listwise ranking distillation are established by work including TCT-ColBERT, Margin-MSE, ANCE/ADORE, RocketQAv2, AR2, CL-DRD, PairDistill, RankDistil, and CoRR. Rabtriever is also a direct novelty collision because it explicitly uses the phrase “on-policy distillation” for retrieval.

The defensible gap is narrower:

> Dense-text retrieval lacks a standard, auditable controlled study that isolates current-student candidate provenance under a frozen teacher while jointly reporting candidate support, candidate/index lag, served top-\(N\) quality, teacher-call parity, and total compute.

This is a benchmark-and-causal-design gap, not a “first retrieval distillation” claim. Confidence in the negative literature finding is medium rather than absolute: before publication, the live literature search should be refreshed and Rabtriever's code or authors should be checked specifically for current-student top-\(K\) candidate generation. The individual mathematical results should not be advertised as novel without a separate theorem-prior-art search. The full evidence map and novelty boundaries are in `on_policy_distillation_for_embedding_retrieval.md`.

## 2. Hypothesis ledger

| Claim | Test | Verdict | Permitted conclusion |
|---|---|---|---|
| Original candidate-freshness primary | Fresh-current KD versus static-diverse KD and dynamic-noKD on development nDCG@10, minimum effect +0.005 with positive CI | **Rejected / no-go** | The configured experiment did not establish candidate-freshness superiority. |
| Narrow shadow H2 | Fresh-current KD versus dynamic-noKD on untouched shadow Recall@100 | **Supported** | In the frozen configuration, adding teacher KD mitigated deep-recall loss relative to otherwise matched dynamic mining. |
| Baseline utility guard | Fresh-current KD versus untouched baseline on Recall@100 and nDCG@10 | **Passed** | The supported H2 was not purchased by degradation exceeding the prespecified -0.005 noninferiority margin. |
| Fresh-current versus static-diverse on shadow | Descriptive only | **Inconclusive** | No superiority claim is allowed. |
| General on-policy retrieval benefit | Other corpora, retraining, ANN/index lag, OOD, production | **Untested** | No generalization claim is allowed. |

The development failure remains binding. Its exploratory Recall@100 signal was used only to define a new hypothesis before the shadow metrics were opened.

## 3. Prospective shadow result

The shadow set contained 512 previously unevaluated queries selected as positions `512:1024` of the preregistered train-query permutation. It was disjoint from 384 update queries and 128 internal-calibration queries. The evaluator used the already trained checkpoints and exact full-corpus search; retraining, averaging, substitution, threshold changes, and test access were prohibited.

### Arm means

| Arm | Recall@100 | nDCG@10 |
|---|---:|---:|
| Untouched baseline | 0.30802 | 0.31609 |
| Dynamic-noKD | 0.30374 | 0.31782 |
| Static-diverse KD | 0.30970 | 0.31747 |
| Fresh-current KD | **0.31148** | **0.31961** |

### Confirmatory gate

| Condition | Result | Gate |
|---|---:|---:|
| Fresh-current minus dynamic-noKD Recall@100 | **+0.00774** | observed effect \(\ge +0.005\) |
| Crossed paired two-sided 95% CI | **[+0.00245, +0.01337]** | lower endpoint \(>0\) |
| Matched-seed effects | +0.00700, +0.00661, +0.00541, +0.01238, +0.00729 | 5/5 positive; required at least 4/5 |
| Fresh-current minus baseline Recall@100 | +0.00345; one-sided 95% LCB **-0.00068** | LCB \(>-0.005\) |
| Fresh-current minus baseline nDCG@10 | +0.00352; one-sided 95% LCB **-0.00007** | LCB \(>-0.005\) |

All ten prespecified statistical, artifact, split, and leakage conditions passed under the protocol's scope: the repaired shadow evaluator and its frozen inputs. Inference used 50,000 crossed paired bootstrap replicates with independently resampled seed and shared-query indices and the Cartesian-product mean.

The design establishes a positive effect and an observed effect above +0.005. Because the 95% interval's lower endpoint is +0.00245 rather than +0.005, it does **not** establish with 95% confidence that the population effect itself exceeds +0.005.

The shadow fresh-minus-static Recall@100 effect was only +0.00177, 95% CI [-0.00323, +0.00692]. This is consistent with either a small benefit or no benefit and cannot revive the rejected freshness claim.

This is a same-corpus, fixed-checkpoint confirmation rather than a retraining replication: the five checkpoints were trained once and evaluated on held-out queries drawn from the NFCorpus training distribution. The setup uses a query-side rank-16 adapter, a frozen document tower, exact search, and candidate width \(K=16\). It does not establish robustness across new training runs, models, teachers, domains, ANN indices, or trainable document encoders.

## 4. Theoretical status

The theory package contains thirteen propositions and five counterexamples, independently audited as correct under their explicit assumptions. Its central results establish:

1. the distinction between stochastic candidate-policy gradients and deterministic top-\(K\) semi-gradients;
2. bounds for stale candidate risk and top-\(K\) stability under score margins;
3. support-censoring and nonidentifiability results showing why unseen documents cannot be recovered from purely local feedback without assumptions or exploration;
4. valid discovery and propensity-correction statements under known positive inclusion probabilities;
5. counterexamples showing that small KL, a choice of KL direction, or local teacher agreement alone does not guarantee corpus top-\(N\) relevance;
6. a rank-relaxation lower bound for teacher-student representational capacity;
7. Proposition 12's exact candidate-local forward-KL retention threshold.

For one fixed candidate set \(C\), teacher distribution \(p\), post-update student distribution \(r\), and a strict teacher boundary \(a=p_{(N)}>b=p_{(N+1)}\), Proposition 12 proves

\[
r(T_N(p))\ge p(T_N(p))-\sqrt{\mathrm{KL}(p\Vert r)/2},
\]

and exact conditional top-\(N\) retention whenever

\[
\mathrm{KL}(p\Vert r)
<
\Gamma_N(p)
=a\log\frac{2a}{a+b}+b\log\frac{2b}{a+b}.
\]

The threshold is sharp up to boundary tie-breaking.

### Theory-to-experiment boundary

Proposition 12 does **not** prove or explain the shadow Recall@100 gain. The experiment trained on candidate sets with \(K=16\), so the proposition cannot even be instantiated at \(N=100\). The study also did not measure post-update candidate-local KL, \(\Gamma_N\), or conditional membership retention on the logged sets. Moreover, the theorem does not constrain corpus documents outside \(C\), assert teacher relevance, distinguish fresh from static provenance, or imply held-query generalization.

The empirical result is therefore only *consistent with* teacher feedback constraining harmful representation changes. A causal mechanism claim requires a separate logged-candidate diagnostic at a cutoff \(N<K\).

## 5. Integrity and reproducibility record

- The protocol and its pre-evaluation design audit were written before shadow inference.
- Exactly 20 required checkpoints were frozen: four arms by five seeds.
- The manifest fixes checkpoints, model trees, corpus order, qrels, caches, split IDs, configuration, protocol, and analysis sources by SHA-256.
- Query-partition overlaps were all zero.
- The artifact record contains one shadow evaluation. File chronology plus checkpoint hashes support that no model was retrained, substituted, or selected using shadow output, although absence of an unrecorded external action is not cryptographically provable.
- A separate read-only audit reconstructed every reported statistic from the raw per-query results with the preregistered 50,000-replicate bootstrap and verified all 36 frozen file hashes plus both model-tree hashes.
- `official_test_accessed=false` and `official_test_remains_locked=true` describe the repaired shadow evaluator: it opened only train qrels and produced no test ranking or metric.
- Historical caveat: an earlier discarded loader parsed downloaded test qrels and base-encoded test queries into an older shared cache. Those artifacts were not used for training, selection, candidate generation, or evaluation. The repaired run and shadow confirmation instead froze a train+previously-used-dev cache that excludes test. Consequently, “the project never opened test data” would be false; “the confirmatory pipeline excluded test data and no test ranking or metric was computed” is accurate.
- The repaired development artifact audit replayed every dynamic candidate set from its exact pre-update checkpoint, verified equal logical teacher budgets, and found no train/dev/test leakage.
- Before freezing, 33 unit tests passed; all six numerical theory regression checks passed, including randomized verification of Proposition 12 with zero violations in 1,000 trials.

Key immutable fingerprints:

| Artifact | SHA-256 |
|---|---|
| Frozen manifest | `f8a6adbd463b41adfe7ca5e826458f2e1c61f9a2394f9b23f02a0c8d27bbee98` |
| Shadow results | `0364df7f86b4228b57a1e63a0a63ef8dc811d0abd768e1f583dcc98d9e0e51e2` |
| Shadow analysis | `803e0659ecb27a49f830015ef048fc1534e28701d1ff1fab88697ba55bff6ca5` |
| Shadow query partition | `f5846a47630ec6e52eb9b2c622574b6aa8093a65e0bf26c1743d4c3ce54347f0` |

## 6. What is now publishable

A defensible result statement is:

> Under a prospectively frozen NFCorpus train-shadow evaluation, teacher distillation on current student candidates improved Recall@100 relative to matched current-candidate supervised training without KD, while satisfying baseline noninferiority guards. This establishes a checkpoint- and protocol-specific teacher-feedback effect, not superiority of current over static candidate provenance.

Unsafe statements include:

- “on-policy distillation is generally better for embedding retrieval”;
- “fresh candidates beat offline/static distillation”;
- “Proposition 12 explains the Recall@100 improvement”;
- “forward KL uniquely improves recall”;
- “the method is robust across domains, ANN indices, retraining, or production.”

## 7. Remaining research gaps, in priority order

### P0 — Directly retest the rejected freshness claim

Run a new preregistered, independently trained multi-corpus candidate-age × teacher-feedback factorial: static, lagged, and current candidates crossed with KD and no-KD. Match the frozen teacher, query exposure, optimizer schedule, candidate width, unique teacher-scored pairs, supervised negatives, positive inclusion, rank/hardness strata, repetition/diversity, and report a separate total-compute frontier. This is the experiment required to isolate candidate provenance from ordinary dynamic mining and KD regularization.

### P0 — Test the proposed retention mechanism

For every logged pre-update candidate set, use a served cutoff smaller than \(K\), recompute the post-update student distribution on the identical set, and record \(\mathrm{KL}(p\Vert r)\), \(\Gamma_N(p)\), threshold passage, and actual conditional top-\(N\) agreement. Compare KD and no-KD arms without treating this local diagnostic as corpus recall.

### P0 — Resolve support censoring

Cross current-only candidates with logged lexical, diverse, and small full-support exploration proposals. Measure positive discovery and source contribution under complete judgments or an explicit missingness model; sparse-qrel “judged coverage” must not be called true recall coverage.

### P1 — Establish external validity

Replicate prospectively on multiple independently held corpora and then test BEIR/BRIGHT or a multilingual slice. Five seeds and one in-domain train-shadow split are adequate for the narrow checkpoint result, not for a general method claim.

### P1 — Add real serving constraints

Cross exact search with audited ANN recall and controlled document-index lag. Report quality, teacher calls, re-encoding/rebuild cost, latency, memory, and index bytes as a Pareto frontier.

## 8. Final decision

The narrow shadow H2 is **successfully confirmed and theoretically compatible**, with rigorous prospective and provenance controls. It is not theoretically derived, and its mechanism remains unverified.

The original research thesis—candidate freshness itself improves served top-\(N\) retrieval over a matched static policy—remains **rejected for this configuration and open as a research gap**. The official NFCorpus test stays locked until a new, separate prospective protocol is justified.
