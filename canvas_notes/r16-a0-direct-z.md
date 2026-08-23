# GO_R16_AMORTIZATION — MiniLM Top-32 contains a large unused ceiling

**Agent note:** Repo-readable copy of a Cursor canvas. Treat this file as the source of truth if the canvas is unavailable.

| Field | Value |
| --- | --- |
| Canvas (Cursor IDE only) | `C:\Users\ADMIN\.cursor\projects\d-OPD\canvases\r16-a0-direct-z.canvas.tsx` |
| Status lock | `GO_R16_AMORTIZATION` |
| Date | 2026-08-20 |
| Source | Drive `OPD/r16/reports/r16_a0.json` |
| Protocol | 2,000 official MS MARCO passage-dev queries · TREC DL confirmatory · BGE-base × MiniLM-L6 · K=32 · τ_S=0.0131 τ_T=0.674 · sphere-SGD with backtracking, 50 steps, lr=0.05 · C_0 not refreshed |

Direct query-embedding reverse-KL on a frozen student Top-32, then full-corpus retrieval with `z*`. No encoder training. **Case A:** local KL collapses and nDCG@10 rises far past trained Top-32 OPD. The teacher scores were never only +0.003. Amortizing `z*` into a standalone retriever is now the method target. **AQR is not implemented.**

An earlier Adam `lr=0.1` run raised KL and is archived as invalid (`r16_a0_invalid_adam_lr0.1.json`), not this fork.

## Headlines

| Quantity | Value |
| --- | --- |
| Case | A (KL drop 1.12; ΔnDCG +0.054) |
| ΔnDCG@10 vs frozen BGE-base | +0.054 |
| ΔnDCG@10 vs mean Top32 OPD | +0.052 |
| AQR | locked; target only; not implemented |

**Preregistered GO fired.** Frozen bar was ΔnDCG ≥ +0.010 vs frozen and ≥ +0.005 vs trained OPD, with query-bootstrap 95% CIs excluding 0. Observed: **+0.0537** vs frozen CI **[0.043, 0.065]** and **+0.0521** vs OPD CI **[0.042, 0.063]** on 2,000 queries.

## Four systems on the same 2,000 MS MARCO queries

| System | Teacher at eval? | nDCG@10 | Δ vs frozen |
| --- | --- | ---: | ---: |
| Frozen BGE-base | no | 0.404 | 0 |
| R13 Top32 OPD (mean of 3 seeds) | no | 0.405 | +0.002 |
| MiniLM rerank of C0 only | yes | 0.459 | +0.056 |
| Direct-z on C0, then full-corpus search | yes | 0.457 | +0.054 |

Exact search k=256. OPD seeds 13/17/29: 0.406 / 0.404 / 0.406. Direct-z saturates almost the MiniLM permutation of the same 32 documents.

## KL and nDCG@10 through embedding-only steps

Source: `r16_a0.json` marco.traj. Sphere-SGD step on frozen C0.

| Step | KL(p_S \|\| p_T) | nDCG@10 |
| ---: | ---: | ---: |
| 0 | 1.141 | 0.404 |
| 10 | 0.083 | 0.455 |
| 20 | 0.044 | 0.457 |
| 30 | 0.031 | 0.457 |
| 40 | 0.025 | 0.458 |
| 50 | 0.020 | 0.457 |

Almost all retrieval gain is in the first 10 steps. Further KL fit (0.083 → 0.020) does not move nDCG. mean cos(z_t, z_0) ends at **0.978** (p10=0.960): a small sphere move, not an orthogonal jump.

## TREC DL confirmatory (n=97)

| System | nDCG@10 | Δ vs frozen |
| --- | ---: | ---: |
| Frozen BGE-base | 0.714 | 0 |
| R13 Top32 OPD mean | 0.716 | +0.002 |
| MiniLM rerank of C0 | 0.742 | +0.028 |
| Direct-z | 0.743 | +0.029 |

## Promotions from a 32-document teacher slate

| Event | MS MARCO per query | TREC per query |
| --- | ---: | ---: |
| New docs enter top-10 | 3.02 | 2.66 |
| of those, from outside top-256 | 0.013 | 0.00 |
| New docs enter top-100 | 18.88 | 16.28 |
| of those, from outside top-256 | 2.51 | 1.87 |

Gold is already in C0 for **78.1%** of MARCO queries. Recall@10 0.618 → 0.663; Recall@100 0.889 → 0.890. The ceiling is mostly a better ranking of documents the student already retrieved, realized as a query-vector move that still works against the full 8.8M index.

## What this is not

Query-vector refinement from a reranker is occupied (TOUR, ReFIT, TTT-Embed). Direct-z is the **oracle**, not the paper. The remaining method, if written, is amortizing these query-wise `z*` into a standalone encoder. Do not claim the test-time refinement itself.
