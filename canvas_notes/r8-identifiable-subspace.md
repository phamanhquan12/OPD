# R8: identifiable-subspace audit

**Agent note:** Repo-readable copy of a Cursor canvas. Treat this file as the source of truth if the canvas is unavailable.

| Field | Value |
| --- | --- |
| Canvas (Cursor IDE only) | `C:\Users\ADMIN\.cursor\projects\d-OPD\canvases\r8-identifiable-subspace.canvas.tsx` |
| Status lock | `KILL_SUBSPACE` |
| Date | 2026-08-18 |
| Source | Drive `OPD/r8` |
| Protocol | Same R1 512×512 block. Closed-form min-norm / min-change in row(X_q) versus free-z reverse-KL, forward-KL, and centered score regression. Evaluation is Top-10 C on all 512 frozen MiniLM documents. Not a method. |

## KILL_SUBSPACE

Keeping the pretrained query in ker(X_q) does not retain the 0.70 ranking oracle. At K=256, min-change from z0 is C=0.343 versus min-norm-from-zero C=0.339. Rewinding reverse-KL / forward-KL unidentified movement adds +0.017 / +0.016. The finite-slate nullspace is real. The proposed gauge — student retains the unidentified component — is not.

| Quantity | Value |
| --- | ---: |
| R5 available in col(V0), K=256 | 0.70 |
| Free-z forward-KL | 0.51 |
| Min-change from z0 = min-norm | 0.34 |
| RKL rewind unidentified → z0 | +0.02 |

## K=256 particular solutions, same observed slate

All four z-space solutions fit the same centered Top-256 teacher scores. R5 is a different representative of that affine space: min-norm coefficients in the left singular basis of the full 512-doc V0.

| Solution | Top-10 C vs teacher |
| --- | ---: |
| R5 col(V0) | 0.70 |
| Free-z FKL | 0.51 |
| FKL rewind | 0.526 |
| Min-change z0 | 0.343 |
| Min-norm 0 | 0.339 |
| Free-z RKL | 0.297 |
| RKL rewind | 0.314 |
| Score rewind | 0.138 |
| Score Adam | −0.087 |

## C vs teacher-call K

Min-change and min-norm stay within 0.02 of each other at every K. Rank(X_q)=K−1 exactly.

| K | R5 C_available_fixed-doc | Free-z FKL | Min-change from z0 | Min-norm from zero | Free-z RKL |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 0.226 | 0.188 | 0.247 | 0.226 | −0.013 |
| 64 | 0.427 | 0.316 | 0.400 | 0.381 | 0.072 |
| 128 | 0.621 | 0.433 | 0.494 | 0.478 | 0.192 |
| 256 | 0.700 | 0.510 | 0.343 | 0.339 | 0.297 |

## The nullspace is exact, and then washed out

| K | rank(X) | dim ker | \|\|z_mc\|\| | unid. energy of z_mc | cos(z_mc, z_mn) | C_mc − C_mn |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 31 | 353 | 11.5 | 1.5% | 0.992 | +0.021 |
| 64 | 63 | 321 | 14.5 | 0.75% | 0.996 | +0.019 |
| 128 | 127 | 257 | 19.6 | 0.29% | 0.999 | +0.016 |
| 256 | 255 | 129 | 37.7 | 0.025% | 1.000 | +0.004 |

(I−P)z+ = (I−P)z0 holds to 1e−12. Because the identified least-squares step has \|\|z\|\| ≈ 12–38 versus \|\|z0\|\|=1, those 129–353 preserved directions are a vanishing fraction of the vector that actually ranks documents. L_slate MSE after either closed form is ~1e−29.

## Unsupported movement does not predict lost teacher agreement

| K | RKL C | RKL rewind | r_unsupported | Spearman vs ΔJaccard |
| ---: | ---: | ---: | ---: | ---: |
| 32 | −0.013 | 0.061 | 0.71 | +0.62 |
| 64 | 0.072 | 0.144 | 0.65 | +0.65 |
| 128 | 0.192 | 0.261 | 0.54 | +0.62 |
| 256 | 0.297 | 0.314 | 0.33 | +0.49 |

Spearman of r_unsupported versus per-query Top-10 Jaccard gain is positive under reverse-KL. Queries whose update had a larger unidentified fraction gained more teacher overlap, not less. Score Adam is the exception: at K=256, C=−0.087 and rewind recovers only 0.138 — the R7 score catastrophe is real, and restoring z0 in ker does not return the 0.70 closed-form.

## What still stands

Teacher feedback identifies an equivalence class, not a point. That is why L_slate → 0 can coexist with worse global ranking, and why z-space least squares peaks at K=128 (C=0.49) then falls at K=256 (C=0.34) while R5’s col(V0) gauge keeps rising to 0.70. The failed claim is specifically that the pretrained retriever’s component in ker(X_q) is the right representative.

No identifiable-subspace trainer. No ReFIT, no pairwise+L2, no encoder regression onto z*. V15 studied a parameter-update nullspace; this was the query-representation nullspace of the observed reranker operator X_q = C V_q. Both are closed as explanations of the 0.70 → 0.31 → 0 chain.
