# Candidate-OPD amended development verdict

**Recorded:** 2026-08-12, after the repaired NFCorpus development analysis and before any official-test or shadow-holdout evaluation.

## Decision

The amended primary candidate-freshness hypothesis is **no-go**. It is not secured and the official NFCorpus test remains locked.

The repaired run used the single train-only-calibrated setting (learning rate \(10^{-3}\), trust weight 1.0, supervised weight 0.1, three fixed epochs), five matched seeds, 384 parameter-update queries, 128 disjoint internal-validation queries, exact full-corpus search, \(K=16\), \(N=10\), and 18,432 logical teacher-scored pairs per KD arm and seed. Per-arm early stopping was disabled.

## Development means

| Arm | nDCG@10 | Recall@100 | MRR@10 |
|---|---:|---:|---:|
| Untouched baseline | 0.30258 | 0.30460 | 0.50744 |
| Dynamic-noKD | 0.30321 | 0.29777 | 0.50788 |
| Static-diverse KD | 0.30377 | 0.30438 | 0.50657 |
| Fresh-current KD | 0.30457 | 0.30605 | 0.50933 |
| Mixed Candidate-OPD | 0.30407 | 0.30178 | 0.50543 |

## Primary crossed-bootstrap contrasts

All intervals below are paired crossed seed-by-query 90% intervals with 10,000 replicates.

| Contrast and metric | Effect | 90% CI | Positive seeds |
|---|---:|---:|---:|
| Fresh vs static, nDCG@10 | +0.00080 | [-0.00275, +0.00439] | 4/5 |
| Fresh vs dynamic-noKD, nDCG@10 | +0.00136 | [-0.00315, +0.00601] | 4/5 |
| Fresh vs baseline, nDCG@10 | +0.00198 | [-0.00209, +0.00617] | 5/5 |
| Fresh vs baseline, Recall@100 | +0.00145 | [-0.00295, +0.00582] | 4/5 |

Fresh-current passed the prespecified one-sided 90% noninferiority tests against baseline for both nDCG@10 and Recall@100. It failed both required superiority contrasts: neither nDCG@10 effect reached +0.005 and neither 90% interval excluded zero. Those failures are decisive; passing baseline utility, direction, budget, or engineering checks cannot replace them.

## Audit status

- For each trained arm, all 5,760 candidate events (1,152 per seed) were tied to pre-update adapter checkpoints and replayed from their recorded hashes.
- Every strict fresh-current and dynamic candidate set reproduced from the exact model version.
- Static manifests reproduced, data splits were disjoint, and only train/dev qrels were opened.
- Logical teacher budgets were exactly equal across KD arms for every seed.
- The train-only calibration manifest hash was enforced by the run configuration.
- No official test metric was computed.

## Narrow hypothesis-generation observation

Fresh-current KD versus dynamic-noKD improved development Recall@100 by **+0.00828**, 90% CI **[+0.00265, +0.01385]**, positive in 5/5 seeds. This is a secondary, post-selection observation and is not confirmatory evidence. It motivates a separately timestamped shadow-holdout protocol using immutable checkpoints and previously unevaluated train queries.

Even if that narrower confirmation succeeds, the correct conclusion is limited to teacher KD mitigating deep-recall loss under current-candidate supervised tuning. It does not rescue the rejected claim that fresh-current candidate provenance beats a compute-matched static-diverse KD policy on the primary endpoint.
