# R10: transfer-utility critic POC

**Agent note:** Repo-readable copy of a Cursor canvas. Treat this file as the source of truth if the canvas is unavailable.

| Field | Value |
| --- | --- |
| Canvas (Cursor IDE only) | `C:\Users\ADMIN\.cursor\projects\d-OPD\canvases\r10-transfer-utility.canvas.tsx` |
| Status lock | `KILL_TU_OPD` |
| Date | 2026-08-18 |
| Source | Drive `OPD/r10` |
| Protocol | Single-query virtual AdamW on vanilla_s13, K=32, steps 0/500/2000/5000. ρ_ij is teacher-consistent boundary-utility change on a disjoint probe. 96+32 sources × 16+16 probes, hypothesis_confirm only, no qrels. Test n=2048 query-disjoint pairs. Not a method. |

A relational critic cannot predict whether a teacher correction will help another query. Held-out Spearman is **0.024** versus GO=0.20. Local OPD still succeeds (~90% ΔL>0) while signed cross-query ΔU is a coin flip of size ~10⁻³. Do not implement TU-OPD.

## Headlines

| Quantity | Value |
| --- | ---: |
| Relational Spearman on held-out pairs | 0.02 |
| Harm AUROC (ρ<0) | 0.55 |
| Local OPD success (ΔL>0) | 90% |
| Cross-query harm rate | 50.6% |

## H1: local uncertainty does not predict transfer

Absolute Spearman vs ρ_ij on the query-disjoint test split. H1 passes: none of entropy, KL, or teachability reach 0.15.

| Feature | \|Spearman\| vs ρ_ij |
| --- | ---: |
| H_T | 0.012 |
| H_S | 0.003 |
| KL | 0.000 |
| ΔL | 0.004 |
| local ΔU | 0.020 |
| source MLP | 0.027 |
| relational MLP | 0.024 |
| z_i·z_j | 0.040 |

GO required 0.20. The best cheap interaction feature, query-embedding dot product, is 0.04.

## Per-checkpoint transport

| Step | Local success | Mean ΔL | Harm rate | Mean ρ |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.922 | 0.607 | 0.507 | −0.000003 |
| 500 | 0.914 | 0.166 | 0.518 | −0.00026 |
| 2000 | 0.883 | 0.165 | 0.543 | −0.00024 |
| 5000 | 0.906 | 0.157 | 0.467 | +0.00011 |

Test ρ std is 0.0017. A one-query AdamW step at lr=1e-5 moves teacher-consistent probe utility by an amount comparable to noise. Harm is ~50% at every checkpoint, so the destination effect is not a stable source property. That matches V16’s near-zero ICC, now at the actual per-query unit the paper wanted to control.

## The critic overfits destinations it has seen

| Split | Relational Spearman | Source-only Spearman | Harm AUROC |
| --- | ---: | ---: | ---: |
| Inner val (seen probes) | 0.46 | −0.06 | — |
| Query-disjoint test | 0.024 | 0.027 | 0.545 |
| Leave-future ckpt 5000 | 0.073 | 0.009 | 0.552 |

Val Spearman 0.46 is fit to training destinations. It does not become p(ρ_ij | q_i, F_i, q_j) on new queries. Leave-future z_i·z_j = 0.14 is the strongest scalar we saw and still misses GO.

## Gap remains; this controller does not

R7 still stands: the same 512 queries are locally learnable (C≈0.32) and the held-out training distribution transfers none of that. V12’s pack-level harm still stands. What is killed is weighting individual OPD examples by predicted pairwise transfer utility. Do not rescue with pack-level virtual-update reweighting, Jacobians/TAG, or entropy/teachability selectors.
