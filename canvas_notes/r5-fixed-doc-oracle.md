# R5: frozen-document query oracle

**Agent note:** Repo-readable copy of a Cursor canvas. Treat this file as the source of truth if the canvas is unavailable.

| Field | Value |
| --- | --- |
| Canvas (Cursor IDE only) | `C:\Users\ADMIN\.cursor\projects\d-OPD\canvases\r5-fixed-doc-oracle.canvas.tsx` |
| Status | Diagnostic. Supports amortization as the remaining design question. |
| Date | 2026-08-18 |
| Source | Drive `OPD/r5` |
| Protocol | Same R1 512×512 block. V0 is MiniLM’s frozen document matrix (512×384, r_eff=381). C is Top-10 teacher-agreement headroom vs S_θ0. |

## Query amortization gap

Teacher ranking is largely representable with frozen MiniLM document vectors plus a free 384-d vector per query (C_fixed-doc = 0.70). At K=256, Top-K observations identify almost that entire target (C_available_fixed-doc = 0.70). Vanilla OPD still sits at C_student ≈ 0. This is no longer an optimistic free-factorization artifact.

| Quantity | Value |
| --- | ---: |
| C_free (rank-384 UVᵀ) | 0.96 |
| C_fixed-doc (frozen V0 + free U) | 0.70 |
| C_available_fixed at K=256 | 0.70 |
| C_student at K=256 | 0.00 |

Where the 0.96 teacher headroom goes: frozen-document geometry gap 0.25 (C_free − C_fixed-doc); query amortization gap 0.71 (C_fixed-doc − C_student). Acquired ≈ 0.

## Availability under the actual MiniLM document geometry

Fixed-doc availability uses observed-only centering (no leak of held-out teacher scores).

| K | C_avail free | C_avail fixed-doc | C_student |
| ---: | ---: | ---: | ---: |
| 8 | −0.029 | −0.134 | −0.010 |
| 16 | 0.113 | 0.016 | −0.009 |
| 32 | 0.283 | 0.226 | −0.009 |
| 64 | 0.452 | 0.427 | −0.006 |
| 128 | 0.644 | 0.621 | −0.005 |
| 256 | 0.822 | 0.700 | −0.004 |

## Raw CE least squares is the wrong ranking proxy

The closed-form U* = T V0 (V0ᵀV0 + λI)⁻¹ on raw CE logits gives C_fixed-doc = 0.05. That is not a conditioning bug: truncated projection onto col(V0) agrees (C = 0.051, r_eff = 381, Frobenius relative error 0.13). Ranking only cares about per-query relative scores. After row-centering (or z-scoring) T, the same frozen V0 yields C = 0.70. Masked availability uses the mean of the observed Top-K only.

## What this licenses

R4 stays labeled AVAILABILITY RISES / VANILLA GLOBAL ACQUISITION FLAT. R5 now supports the stronger claim: a globally useful teacher correction exists inside the student’s frozen document space, Top-K feedback identifies it, and the shared neural query encoder does not produce it. The remaining design question is amortization, not candidate selection, uncertainty, gradient routing, or teacher budget.
