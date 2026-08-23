# KILL_R15_A0 — registered Q2 fired on a degenerate metric

**Agent note:** Repo-readable copy of a Cursor canvas. Treat this file as the source of truth if the canvas is unavailable.

| Field | Value |
| --- | --- |
| Canvas (Cursor IDE only) | `C:\Users\ADMIN\.cursor\projects\d-OPD\canvases\r15-a0-opera.canvas.tsx` |
| Status lock | `KILL_R15_A0` |
| Date | 2026-08-20 09:43 UTC |
| Source | Drive `OPD/r15/reports/r15_a0.json` |
| Protocol | BGE-base-v1.5 + MiniLM-L6 · query-only · 512 queries · m=32 · τ_S=0.0131 τ_T=0.674 · B1 not started |

A0 ran on 512 nested train queries, m=32 student-only anchors, and the three existing R13 Top-32 students. The frozen meaning gate fired. That gate is **not usable** on this data: query supports barely overlap, and gold qrels never overlap. Teacher-induced query geometry is real, and ordinary Top-32 OPD does not align it.

## Headlines

| Quantity | Value |
| --- | --- |
| Gate | `KILL_R15_A0` |
| std off-diagonal Rᵀ (GO ≥ 0.08) | 0.283 |
| G_rel = CKA_post − CKA_pre | +0.001 |
| Spearman vs local / gold Jaccard | 0.000 |

**Do not start the 12-run B1 on this kill.** Q2 asked whether high Rᵀ_ij means shared teacher-preferred documents. Init Top-32 union is 16,326 unique rows out of 16,384 slots, so local supports are almost disjoint. All 512 queries have qrels, but pairwise gold Jaccard is identically 0 (MS MARCO: one unique passage per query). Spearman against a constant-zero matrix is undefined or zero by construction. That is not evidence that the signatures are meaningless.

## Q1 — teacher signatures have structure

Off-diagonal cosine of row-zscored MiniLM scores on the same 32 student-chosen anchors. Null independently permutes each query’s signature coordinates.

| Quantity | Value |
| --- | ---: |
| mean Rᵀ | 0.308 |
| std Rᵀ | 0.283 |
| pairs with Rᵀ > 0.5 | 29% |
| null pairs with Rᵀ > 0.5 | 1.2% |

Histogram share of query pairs (bins): [−0.6,−0.4) 0.00006; [−0.4,−0.2) 0.0082; [−0.2,0) 0.176; [0,0.2) 0.207; [0.2,0.4) 0.214; [0.4,0.6) 0.206; [0.6,0.8) 0.156; [0.8,1] 0.032.

| Gram | mean | std | p10 | p50 | p90 | P(R>0.5) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rᵀ (teacher signatures) | 0.308 | 0.283 | −0.061 | 0.303 | 0.695 | 0.290 |
| Rᵀ column-shuffle null | 0.000 | 0.179 | −0.204 | −0.019 | 0.222 | 0.012 |

Null std ≈ 1/√31, as random 32-d cosines should. Observed mean and right tail are far above that. Probe-set Jaccard of teacher top-8 tracks Rᵀ at Spearman **0.478**. That is the only non-degenerate “meaning” number A0 can compute here.

## Q3 — row-wise OPD does not move query geometry

Linear CKA(Z_Q, row-zscored teacher signatures). Same 512 queries and same anchors for init BGE-base and the three R13 Top-32 students. Ceiling is 1. GO ceiling reference was CKA_post 0.7.

| Checkpoint | CKA | G_rel vs init | local reverse-KL |
| --- | ---: | ---: | ---: |
| init BGE-base | 0.377 | — | 1.024 |
| R13 Top32 seed 13 (in-distribution) | 0.384 | +0.007 | 0.746 |
| R13 Top32 seed 17 | 0.373 | −0.003 | 0.903 |
| R13 Top32 seed 29 | 0.377 | +0.001 | 0.911 |
| mean of 3 trained | 0.378 | +0.001 | 0.853 |

Local KL dropped 1.024 → 0.853, so these students did learn the teacher on their slates. CKA did not move. Seed 13 was trained on this nested draw and still only gained +0.007 CKA. Reverse-KL is not a relational-geometry method.

## Frozen A0 scorecard vs what would be re-registered

| Question | Frozen gate | Observed | Usable? |
| --- | --- | --- | --- |
| Q1 structure | std ≥ 0.08, mean ≤ 0.90 | std 0.283, mean 0.308 | yes — GO |
| Q2 meaning (local Jaccard) | Spearman ≥ 0.20 | −0.0002 | no — supports disjoint |
| Q2 meaning (gold Jaccard) | not a frozen gate | 0 (512/512 labeled) | no — one unique relevant doc/query |
| Q2 meaning (probe Jaccard) | not the frozen gate | Spearman 0.478 | yes, but same score matrix |
| Q3 CKA gap | CKA_post < 0.70, G_rel < 0.15, KL drop ≥ 0.05 | 0.378, +0.001, ΔKL 0.171 | yes — GO |

B1 stays locked. If Q2 is re-registered as “Rᵀ exceeds the shuffle null, and probe Spearman ≥ 0.20”, A0 is GO_R15_A0 and the four-arm budget-matched factorial is the usefulness test. If CKA rises there without nDCG, kill OPERA. Do not add Qwen, RankNet, or another selector in this slot. A0b was that cleaner follow-up and also killed (`KILL_R15_FINAL`).
