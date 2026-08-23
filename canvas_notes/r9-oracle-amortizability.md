# R9: oracle-correction amortizability

**Agent note:** Repo-readable copy of a Cursor canvas. Treat this file as the source of truth if the canvas is unavailable.

| Field | Value |
| --- | --- |
| Canvas (Cursor IDE only) | `C:\Users\ADMIN\.cursor\projects\d-OPD\canvases\r9-oracle-amortizability.canvas.tsx` |
| Status lock | `QUERY_SPECIFIC` |
| Date | 2026-08-18 |
| Source | Drive `OPD/r9` |
| Protocol | Same R1 512×512 block. Target z* is the R5 available oracle (θ0 Top-256, obs-centered LS in col(V0)). Predictors never see a held-out query’s z*. 4-fold OOF, 384/128. Not a method. |

**This lock does not kill R16 Direct-z as a ceiling test.** R9’s target is the large, nearly orthogonal R5 ranking oracle (norm ~85). R16’s target is a small reverse-KL move on the unit sphere (cos≈0.98) that *does* raise nDCG.

## QUERY_SPECIFIC

The globally useful teacher correction is not a reusable function of the query. Direct oracle-target training on 384 queries gives C≈−0.07 on the held-out 128. Ordinary OPD is not failing to communicate a transferable z*; a query-only encoder does not infer that correction from text or from z0.

| Quantity | Value |
| --- | ---: |
| C_oracle from reconstructed z* | 0.70 |
| OOF MiniLM toward z* | −0.07 |
| OOF linear map on z0 | −0.03 |
| In-sample MiniLM toward z* | 0.07 |

## Held-out C vs in-sample ceiling

Top-10 C vs teacher on all 512 frozen MiniLM documents. OOF uses only fold models that never trained on that query’s z*. In-sample fits all 512 and is not the fork metric.

| Predictor | Out-of-fold C | In-sample ceiling |
| --- | ---: | ---: |
| R5 z* | 0.696 | 0.696 |
| Linear | −0.034 | 0.333 |
| MLP on z0 | −0.103 | 0.393 |
| MiniLM → z* | −0.070 | 0.070 |
| Mean δ | −0.169 | −0.160 |
| z0 | 0.000 | 0.000 |

## z* is almost orthogonal to the pretrained query

| Quantity | Value |
| --- | ---: |
| C_oracle (unit z* identical) | 0.696 |
| mean \|\|z*\|\| | 85.0 |
| mean \|\|δ*\|\| = \|\|z* − z0\|\| | 84.9 |
| mean cos(z*, z0) | 0.047 |
| OOF MiniLM mean cos to z* | 0.256 |
| In-sample MiniLM mean cos to z* | 0.870 |
| In-sample MLP mean cos to z* | 0.945 |

A global mean correction already hurts ranking (C=−0.17). Linear and MLP can reconstruct some of z* when they see the same queries (C=0.33 / 0.39) and then collapse out of fold. MiniLM is L2-normalized, so it cannot match the scale of z*; even matching unit(z*) on the training queries only reaches C=0.07. R7’s shared encoder could memorize reverse-KL at C=0.32 on these 512 queries. It cannot memorize this ranking oracle.

## Occupied exits are still occupied

Query-specific useful adaptations that cannot be inferred from query text alone. Do not implement test-time query-vector optimization (ReFIT), learned global/task/query correction states (TTT-Embed), GP reconstruction from sparse teacher scores (BAGEL), or encoder-to-z* distillation as *this* paper. Those are not this paper.

Increasing K on fewer queries cannot be amortized onto queries that never received teacher feedback. A fixed budget’s remaining diagnostic is coverage vs depth (N vs K), not “learn the correction once and transfer.” That allocation is not a method yet.
