# v11 left the nDCG Pareto edge (score-space FPD)

**Agent note:** Repo-readable copy of a Cursor canvas. Treat this file as the source of truth if the canvas is unavailable.

| Field | Value |
| --- | --- |
| Canvas (Cursor IDE only) | `C:\Users\ADMIN\.cursor\projects\d-OPD\canvases\score-space-fpd.canvas.tsx` |
| Status | Not method-claim eligible |
| Session | Colab G4 `20260816T015609Z` |
| Protocol | MiniLM student/teacher, train-qrels only, five seeds, mean nDCG@10. Write-enable rates 0.155 / 0.814. |

NFCorpus teacher pair accuracy is 14.1%. SciFact Recall@100 dropped.

| Headline | Value |
| --- | ---: |
| v11 NFCorpus | 0.318 |
| v11 SciFact | 0.714 |
| Prior NF best | 0.310 |
| Prior SF best | 0.710 |

Certificate as write-enable, not as a target mix. Skipping uncertified queries removed the PairMSE tax on NFCorpus and the MarginMSE tax on SciFact. certified_only_frontier is 0.318 / 0.714 against v6 0.298 / 0.710 and MarginMSE 0.310 / 0.689. The σ* projection still adds a small SciFact lift over certified-only PairMSE (0.714 vs 0.709).

## Mean nDCG@10

Seeds 13, 17, 23, 29, 31. Sources: v6 `20260815T205405Z`, v8 `20260816T010643Z`, v10 `20260816T014606Z`, v11 `20260816T015609Z`.

| Arm | NFCorpus | SciFact |
| --- | ---: | ---: |
| Initial MiniLM | 0.309 | 0.672 |
| MarginMSE | 0.310 | 0.689 |
| PairMSE | 0.301 | 0.703 |
| v6 always-write + σ* | 0.298 | 0.710 |
| v7/v8 MarginMSE + σ* | 0.309 | 0.697 |
| v10 repaired frontier | 0.298 | 0.704 |
| v11 certified-only PairMSE | 0.317 | 0.709 |
| v11 certified-only + σ* | 0.318 | 0.714 |

## Recall@100 caveat

| Arm | NFCorpus | SciFact |
| --- | ---: | ---: |
| PairMSE | 0.296 | 0.933 |
| v6 always-write + σ* | 0.292 | 0.941 |
| v11 certified-only + σ* | 0.318 | 0.912 |

NFCorpus recall rose with nDCG. SciFact recall fell about 0.03 versus v6, so the served top-10 improved while the top-100 tail did not. The frozen recall-noninferiority gate versus supervised-only also fails.

## Keep / do not claim

Keep: write-enable is the first compact change that improved both nDCG numbers at once. The 2×2 isolates it: always-write PairMSE/v6 stayed on the old edge; certified-only moved both corpora.

Do not claim yet: teacher validity still fails on NFCorpus. SciFact Recall@100 is worse. A method claim needs a valid teacher on both corpora, or the Qwen Jacobian probe, plus a recall-safe variant.
