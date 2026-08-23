# R6: free-query reverse-KL audit

**Agent note:** Repo-readable copy of a Cursor canvas. Treat this file as the source of truth if the canvas is unavailable.

| Field | Value |
| --- | --- |
| Canvas (Cursor IDE only) | `C:\Users\ADMIN\.cursor\projects\d-OPD\canvases\r6-free-query-audit.canvas.tsx` |
| Status | Diagnostic, not a method |
| Date | 2026-08-18 |
| Source | Drive `OPD/r6` |
| Protocol | Same R1 block. Independent z_i ∈ R^384, frozen MiniLM documents, frozen θ0 Top-K observations, V12 reverse-KL (τ_S=0.020, τ_T=0.688). |

Both of the last two arrows are broken. Free per-query vectors under ordinary reverse-KL saturate at C≈0.31, far below the fixed-document ranking oracle (0.70) and far above the neural student (0). A forward-KL control on the same slates reaches 0.51. The OPD interface leaves ranking on the table, and the shared encoder still fails to acquire even the reverse-KL-extractable part.

| Quantity | Value |
| --- | ---: |
| C_available_fixed-doc at K=256 | 0.70 |
| Free z, forward-KL control | 0.51 |
| Free z, reverse-KL (10k steps) | 0.31 |
| Shared MiniLM query encoder | 0.00 |

At K=256: reverse-KL interface gap 0.39 (0.70 − 0.31); neural amortization gap 0.31 (0.31 − 0).

## C vs teacher-call K

Reverse-KL points are 2000 Adam steps (K=256 is 0.297; 10k steps only reach 0.309).

| K | C_avail fixed-doc | C_fwdKL control | C_revKL free-z | C_student |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 0.226 | 0.188 | −0.013 | −0.009 |
| 64 | 0.427 | 0.316 | 0.072 | −0.006 |
| 128 | 0.621 | 0.433 | 0.192 | −0.005 |
| 256 | 0.700 | 0.510 | 0.297 | −0.004 |
| 256 at 10k steps | 0.700 | — | 0.309 | −0.004 |

## What this does not license

Free z_i is a diagnostic, not a method. Optimizing query vectors from reranker feedback is already close to TOUR/ReFIT. Encoder regression onto R5’s U* is a standard distillation baseline. The scientific remainder is why reverse-KL on a slate cannot reach the ranking oracle even with free z, and why a shared encoder cannot produce the z_i that reverse-KL can.
