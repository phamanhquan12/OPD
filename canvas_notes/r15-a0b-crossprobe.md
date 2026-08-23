# KILL_R15_FINAL — probe geometry does not drive student updates

**Agent note:** Repo-readable copy of a Cursor canvas. Treat this file as the source of truth if the canvas is unavailable.

| Field | Value |
| --- | --- |
| Canvas (Cursor IDE only) | `C:\Users\ADMIN\.cursor\projects\d-OPD\canvases\r15-a0b-crossprobe.canvas.tsx` |
| Status lock | `KILL_R15_FINAL` |
| Date | 2026-08-20 10:02 UTC |
| Source | Drive `OPD/r15/reports/r15_a0b.json` |
| Protocol | Same 512 queries · disjoint A=32 / B=128 · anchor seed 29 · student-only picks before teacher scoring · init BGE-base |

A0b was a **new prospective Q2**, not a relabel of A0. Teacher signatures remain structured on a fresh 32-probe set. That structure only weakly reproduces on 128 held-out probes, and it has **no detectable relationship** to reverse-KL gradients on each query’s own Top-32. OPERA B1 is not unlocked. `KILL_R15_A0` stays on the original A0 record.

## Headlines

| Quantity | Value |
| --- | --- |
| Gate | `KILL_R15_FINAL` |
| ρ(Rᴬ, Rᴮ) (bar 0.20) | 0.173 |
| NNOverlap@10 vs shuffle p95 | 0.163 vs 0.024 |
| ρ(Rᴬ, G) gradient Gram | 0.001 |

**Do not implement the 12-run OPERA B1.** The method needs teacher-induced query relations that (1) survive changing the probes and (2) tell a shared encoder how to move. Q2a misses the frozen 0.20 bar (point 0.173; query-bootstrap 95% CI [0.093, 0.241]). Q2b is a clean null: top vs bottom Rᴬ deciles differ by 0.0006 in gradient cosine, CI includes 0.

## Q1 still holds on a new probe set

A and B were drawn with seed 29 from the same Top-32 union as A0, not the original 32 A0 anchors. Column-shuffle null on A.

| Gram | mean | std | P(R>0.5) |
| --- | ---: | ---: | ---: |
| Rᴬ (32 probes) | 0.362 | 0.290 | 0.367 |
| Rᴬ column-shuffle null | 0.000 | 0.179 | 0.013 |
| Rᴮ (128 probes) | 0.179 | 0.210 | 0.106 |

std(Rᴬ)=0.290 vs shuffle 0.179, so A0 structure is not one unlucky 32-document draw. The 128-probe view is milder (mean 0.179, 10.6% of pairs > 0.5). A 32-d fingerprint inflates pairwise similarity relative to a richer teacher view of the same queries.

## Q2a — cross-probe Spearman missed 0.20

| Statistic | Value |
| --- | --- |
| point Spearman(Rᴬ, Rᴮ) | 0.173 |
| query-bootstrap 95% CI | [0.093, 0.241] |
| NNOverlap@10 / shuffle p95 | 0.163 / 0.024 |

| k | NNOverlap@k | shuffle mean | shuffle p95 |
| ---: | ---: | ---: | ---: |
| 5 | 0.123 | 0.010 | 0.013 |
| 10 | 0.163 | 0.021 | 0.024 |
| 20 | 0.211 | 0.040 | 0.045 |

Neighborhoods are more stable than a query-shuffle at every frozen k. That is real, but it is not the primary statistic, and it is not enough for GO without Q2a and Q2b. The bootstrap CI for ρ includes 0.20; the point estimate does not clear it.

## Q2b — local distillation directions are unrelated

G_ij = cos(∇_z reverse-KL) on each query’s own Top-32, not on A or B. Init student. Frozen document embeddings. Local KL mean 1.024, matching A0’s init KL on the same slates.

| Statistic | Value |
| --- | ---: |
| E[G \| Rᴬ top 10%] | 0.0016 |
| E[G \| Rᴬ bottom 10%] | 0.0010 |
| Δ (top − bottom) | +0.0006 |
| query-bootstrap 95% CI | [−0.0017, +0.0034] |
| ρ(Rᴬ, G) | 0.001 |

High-Rᴬ pairs do not share update directions. Gradient cosines are near zero in both tails. Aligning Rᴬ in embedding space would not be aligning the OPD vector field.

## Status after A0 + A0b

| Claim | Result |
| --- | --- |
| `KILL_R15_A0` (registered A0 Q2) | kept; not relabeled GO |
| Teacher score function is nonrandom across queries | yes (A0 and A0b Q1) |
| Row-wise OPD acquires that geometry | no (A0 CKA 0.377→0.378) |
| 32-probe geometry predicts 128-probe geometry at ρ≥0.20 | no (0.173) |
| Relations match local reverse-KL gradients | no |
| Implement OPERA B1 / CKA loss / Qwen | no |
