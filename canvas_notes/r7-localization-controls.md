# R7: three localization controls

**Agent note:** Repo-readable copy of a Cursor canvas. Treat this file as the source of truth if the canvas is unavailable.

| Field | Value |
| --- | --- |
| Canvas (Cursor IDE only) | `C:\Users\ADMIN\.cursor\projects\d-OPD\canvases\r7-localization-controls.canvas.tsx` |
| Status | Diagnostic, not a method |
| Date | 2026-08-18 |
| Source | Drive `OPD/r7` |
| Protocol | Same R1 512×512 block |

All 512 evaluation queries sit in the design partition. Vanilla / R4 / R7 neural runs train on final_train (476,115 queries). Overlap with the block is zero. Free-z was optimized on the evaluation queries; the neural encoder was not.

| Quantity | Value |
| --- | ---: |
| Closed-form L_score in frozen V0 | 0.70 |
| Shared MiniLM RKL on the 512 queries | 0.32 |
| Neural FKL on final_train, K=256 | −0.02 |
| Neural L_score on final_train, K=256 | −0.36 |

## Control 3: memorization vs free-z on the same 512 queries

Frozen θ0 Top-256 observations. Shared MiniLM at lr=1e-5. Vertical axis: Top-10 C vs teacher. Reverse-KL on the encoder matches free-z reverse-KL.

Shared encoder vs step (0 / 500 / 1000 / 1500 / 2000):

| Loss | 0 | 500 | 1000 | 1500 | 2000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| reverse-KL | 0 | 0.132 | 0.214 | 0.279 | 0.321 |
| forward-KL | 0 | 0.226 | 0.311 | 0.362 | 0.390 |
| L_score | 0 | −0.356 | −0.359 | −0.360 | −0.361 |

Reference lines: closed-form L_score = 0.70; free-z RKL = 0.31; free-z FKL = 0.51.

| Setting | Reverse-KL | Forward-KL | L_score |
| --- | ---: | ---: | ---: |
| Free z_i on the 512 queries | 0.309 | 0.510 | 0.700† |
| Shared encoder on the 512 queries | 0.321 | 0.390 | −0.361 |
| Shared encoder on final_train, eval on block | −0.004 | −0.021 | −0.358 |

† Closed-form observed-centered LS in col(V0). Iterative Adam on z does not recover it (unconstrained −0.176, unit-sphere −0.087).

## What the 0.31 → 0 gap actually was

On the evaluation queries, a shared MiniLM can acquire the reverse-KL extractable target (0.32 ≈ 0.31). Trained on final_train, neither reverse-KL nor forward-KL transfers that target to the held-out block. The interface gap (0.70 − 0.31) remains. The second R6 gap was mostly **generalization**, not an inability of shared parameters to represent per-query z_i*.

Forward KL, score regression, and query-vector optimization stay controls. Score regression as a training loss actively destroys global ranking under MiniLM’s unit sphere. Identifiable-subspace / set-valued distillation is not implemented.
