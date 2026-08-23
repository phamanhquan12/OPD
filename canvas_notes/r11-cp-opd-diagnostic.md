# R11: credible-preference diagnostic

**Agent note:** Repo-readable copy of a Cursor canvas. Treat this file as the source of truth if the canvas is unavailable.

| Field | Value |
| --- | --- |
| Canvas (Cursor IDE only) | `C:\Users\ADMIN\.cursor\projects\d-OPD\canvases\r11-cp-opd-diagnostic.canvas.tsx` |
| Status lock | `KILL_CP_OPD` |
| Date | 2026-08-18 |
| Source | Drive `OPD/r11` |
| Protocol | MiniLM Top-32, bge-reranker-v2-m3, M=8 native dropout (p=0.1, not added). 2048 hypothesis_confirm queries plus TREC DL 2019/2020. Judged pairs only when both documents have unequal grades. |

Stochastic preference stability does not beat the point-estimate teacher margin. On 15,249 TREC judged pair relations, |Δ| AUROC is **0.74** versus **0.62** for |p̂−0.5|. Risk–coverage is dominated at every operating point. Do not train RankNet CP-OPD.

## Headlines

| Quantity | Value |
| --- | --- |
| H0 | Dropout p=0.1, median score std 0.30 (pass) |
| Point-estimate edges Wilson-unresolved | 16% |
| Stability AUROC on judged pairs | 0.62 |
| Deterministic \|margin\| AUROC | 0.74 |

## H1: preferences are not uniformly stable

| Pool | Checkpoint | Unresolved among point-estimate edges |
| --- | ---: | ---: |
| hypothesis_confirm | 0 | 16.8% |
| TREC DL 19+20 | 0 | 15.9% |
| hypothesis_confirm | 5000 | 17.5% |
| TREC DL 19+20 | 5000 | 15.5% |

About one in six asserted pair signs is not identified by a 95% Wilson interval at M=8. That is a real phenomenon. It is not a better reliability label than the margin that caused the flips.

## H2: |p̂−0.5| vs point confidence (TREC, θ0, n=15,249)

AUROC for point-estimate correctness:

| Feature | AUROC |
| --- | ---: |
| \|Δ_det\| | 0.739 |
| Pair entropy | 0.739 |
| \|p̂−0.5\| M=8 | 0.621 |
| Slate entropy | 0.57 |

Pair entropy of the two-document softmax is essentially |Δ|/τ_T.

## Risk versus coverage (higher score kept first)

| Coverage kept | Deterministic \|margin\| risk | MC \|p̂−0.5\| risk |
| ---: | ---: | ---: |
| 10% | 0.020 | 0.177 |
| 20% | 0.035 | 0.172 |
| 30% | 0.060 | 0.185 |
| 40% | 0.083 | 0.176 |
| 50% | 0.108 | 0.164 |
| 60% | 0.133 | 0.179 |
| 70% | 0.163 | 0.183 |
| 80% | 0.190 | 0.190 |
| 90% | 0.212 | 0.214 |
| 100% | 0.241 | 0.241 |

At 50% coverage, margin risk is 0.108 versus 0.164 for MC stability. Wilson-credible pairs (87% of judged) have risk 0.208; unresolved 0.466. Abstention removes errors, but a margin cutoff at the same coverage would remove more of them. M=2/4/8 AUROCs are 0.55 / 0.59 / 0.62 — extra passes never overtake |Δ|.

## What this does not kill

Teacher point estimates can still be wrong (24% of judged pair signs). Filtering by |Δ| remains a baseline, not a paper. R10 still stands: entropy/margin do not predict cross-query transfer. Do not add dropout, ensembles, or a learned p_ij predictor to rescue this as epistemic OPD without a selector that beats |Δ|.
