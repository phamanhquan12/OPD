# Candidate-OPD pilot diagnostic and protocol amendment

**Timestamp:** 2026-08-12, after the NFCorpus development-pilot results and before any NFCorpus test evaluation.

## Status

The first five-seed pilot is a **no-go for the configured method**, despite passing the original relative mixed-versus-static gate. All trained arms degraded against the untouched MiniLM baseline, so a relative advantage among degraded systems is not sufficient to secure the research hypothesis.

No NFCorpus test metric has been computed and no test query has been used for candidate generation, teacher scoring, model selection, or stopping. The downloaded test qrels were parsed by the dataset loader, and test queries were base-encoded in the shared immutable embedding cache, but neither artifact was consulted by training or evaluation code. All reported results below use the official development split.

## Diagnostic run

Configuration: five paired seeds; 384 training queries; three epochs; exact search over the full NFCorpus corpus; \(K=16\), \(N=10\); frozen MiniLM document embeddings; a rank-16 trainable query adapter; frozen `cross-encoder/ms-marco-MiniLM-L-6-v2` teacher; identical 18,432 logical teacher-scored pairs per seed for every KD arm.

| Arm | Mean MRR@10 | Mean nDCG@10 | Mean Recall@100 |
|---|---:|---:|---:|
| Untouched baseline | 0.50744 | 0.30258 | 0.30460 |
| Dynamic mining, no KD | 0.37247 | 0.19588 | 0.21045 |
| Static-diverse KD | 0.29121 | 0.15647 | 0.19059 |
| Fresh-current KD | 0.45374 | 0.25471 | 0.26801 |
| Mixed Candidate-OPD | 0.44178 | 0.24497 | 0.25673 |

The originally executed paired hierarchical bootstrap on development queries found:

- Fresh-current versus static-diverse: \(\Delta\)MRR@10 = **+0.16253**, 90% CI **[+0.13046, +0.19193]**, positive in 5/5 seeds.
- Fresh-current versus dynamic-noKD: \(\Delta\)MRR@10 = **+0.08127**, 90% CI **[+0.06632, +0.09648]**, positive in 5/5 seeds.
- Mixed versus fresh-current: \(\Delta\)MRR@10 = **-0.01197**, 90% CI **[-0.01988, -0.00434]**, negative in 5/5 seeds.

The qrel-based statistic originally labeled "candidate recall ceiling" was 0.08495 static, about 0.1658 fresh-current, and about 0.1778 mixed. Because NFCorpus judgments are incomplete, it is now called **judged candidate coverage** and is neither a lower nor an upper bound on true relevant-document coverage. The mixed pool exposed more judged-relevant support while producing worse final quality than fresh-current; this diagnostic alone cannot establish the theoretical Recall@\(N\) ceiling.

A subsequent theory/inference audit found that seeds and evaluation queries are crossed rather than nested. The historical hierarchical intervals above are retained only to document what was originally run and are not used for any later gate. Every prospective calibration and development analysis below uses the crossed paired bootstrap specified in the amended protocol.

## Interpretation fixed before further runs

1. The result supports only a narrow diagnostic statement: **under an unstable shared optimization regime, current-candidate teacher feedback was substantially less damaging than static-diverse feedback**.
2. It does not show that Candidate-OPD improves a competent retriever.
3. The supervised update itself is unstable: dynamic-noKD also degraded heavily.
4. The tested 50/25/18.75/6.25 current/lexical/score-stratified/random mixture is rejected for this setting; it improved candidate support but hurt retrieval relative to pure fresh-current KD.
5. The untouched baseline must become an explicit utility gate. Passing a relative candidate-provenance contrast while degrading the base model is no longer sufficient.

## Amendment 1: optimization calibration and stronger gate

This amendment is prospective for all later runs and is recorded before any locked-test evaluation.

### Data separation

- Draw a fixed internal validation subset from NFCorpus **train** queries not used for parameter updates.
- Use internal validation only for learning-rate/trust calibration and epoch selection.
- Treat the already inspected official development split as exploratory confirmation.
- Keep the official test split locked until a configuration passes every amended gate.

### Shared optimization calibration

Calibrate one shared optimization configuration using only the dynamic-noKD arm and internal train validation. Candidate/KD arms must inherit it unchanged. Search a predeclared small grid over:

- learning rate: \(10^{-4}\), \(3\times10^{-4}\), \(10^{-3}\);
- trust weight: 0.1, 1.0;
- supervised weight: 0.1, 1.0;
- up to three epochs, selecting among epoch 0, 1, 2, and 3 by internal-validation nDCG@10.

Use the same five fixed seeds (13, 17, 23, 29, and 31). Treat each pair consisting of one grid configuration and one **shared** epoch \(e\in\{1,2,3\}\) as a candidate; epoch 0 is the untouched reference and cannot be selected. A candidate is eligible only if (i) all five checkpoints contain genuine parameter updates, (ii) at least 4/5 per-seed nDCG@10 differences exceed -0.005, and (iii) the crossed paired-bootstrap one-sided 90% lower confidence bound for its per-query nDCG@10 difference from epoch 0 is greater than -0.005. Among eligible candidates, select the largest mean internal-validation nDCG@10; break exact ties by lower learning rate, then higher trust weight, then lower supervised weight, then lower epoch. Every later arm inherits this single configuration and shared epoch, with per-arm early stopping disabled. This prevents epoch-0 selection from making noninferiority tautological and preserves matched update counts. If no candidate is eligible, stop: the adapter/training design is invalid and candidate-policy hypotheses cannot be interpreted.

### Amended development go gate

Fresh-current KD is the primary candidate arm for the next exploratory run because the tested mixed arm failed against it. Advance to the locked test only if all conditions hold:

1. fresh-current nDCG@10 is noninferior to the untouched baseline: the crossed paired-bootstrap one-sided 90% lower bound for the difference is greater than \(-0.005\);
2. fresh-current beats static-diverse KD by at least +0.005 nDCG@10 with a crossed paired 90% interval above zero;
3. fresh-current beats dynamic-noKD by at least +0.005 nDCG@10 with a crossed paired 90% interval above zero;
4. Recall@100 is noninferior to baseline: the crossed paired-bootstrap one-sided 90% lower bound for the difference is greater than \(-0.005\);
5. the direction is positive in at least 4/5 seeds for both causal contrasts;
6. logical teacher budgets differ by less than 0.5%;
7. exact-search, provenance, and leakage invariants continue to pass.

The mixed arm remains a secondary falsification treatment. It cannot replace fresh-current as the primary arm unless a new mixture is specified and validated in a separate study.

### Locked-test confirmation

If the amended development gate passes, run the already selected configuration once on the official test split using the same five trained-seed checkpoints. Require 95% paired confidence intervals above zero for fresh-current versus static-diverse and dynamic-noKD, plus 95% lower confidence bounds greater than -0.005 for nDCG@10 and Recall@100 versus baseline. Failure on the locked test rejects the claim for NFCorpus.
