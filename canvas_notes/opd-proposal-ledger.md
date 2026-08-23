# What we tried, in one sentence each

**Agent note:** Repo-readable copy of a Cursor canvas. Treat this file as the source of truth if the canvas is unavailable.

| Field | Value |
| --- | --- |
| Canvas (Cursor IDE only) | `C:\Users\ADMIN\.cursor\projects\d-OPD\canvases\opd-proposal-ledger.canvas.tsx` |
| Status | `GO_R16_AMORTIZATION` |
| Companion | [`../README.md`](../README.md) (full plain-language writeup) |

Same story every time: a cheap search model (student) retrieves 32 documents, an expensive reranker (teacher) scores them, and we try to make the cheap model rank more like the teacher. nDCG@10 is search quality of the top 10.

Ordinary training on BGE-base + MiniLM only gains about **+0.003**. Moving each question vector by itself with the same 32 scores gains about **+0.054**.

| Headline | Value |
| --- | --- |
| Best ceiling (move the question vector) | +0.054 |
| Normal trained OPD on the same 2,000 questions | +0.002 |
| Next method | AQR not built — teach the encoder to output those vectors |

**How to read “failed”:** we would not ship or publish that idea as the method. Some tests still taught us something real (for example: updates can hurt other questions, but we cannot predict which).

## Each proposal

| Name | In one sentence, we asked… | What happened | Stopped because |
| --- | --- | --- | --- |
| Fresh candidates | Is scoring the student’s latest top-32 better than a fixed document set? | +0.005 nDCG, interval includes 0 | Cannot claim freshness is the method |
| v1–v11 extra top-10 loss | Should we also match the served top-10 cutoff? | v1 crashed NFCorpus; later versions ≈ simple KD | Teacher is wrong 86% of the time on NFCorpus |
| V12 CSR | Can we down-weight updates that would hurt other questions? | 22% of updates do hurt others; weights don’t predict it | Problem real, controller not |
| V13 shared cone | Do all questions need the same simple geometric fix? | No such geometry | Nothing to distill |
| V14–V15 parameter tricks | Is harm a linear-algebra conflict we can project away? | Diagnostics null | No new training loss |
| V16 / R10 critic | Can we predict which questions help which others? | Coin flip (correlation 0.02) | Nothing stable to learn |
| R11 dropout pairs | Should we ignore teacher preferences that flip under dropout? | Simple score gap beats dropout (0.74 vs 0.62) | Not better than a margin filter |
| R3–R9 MiniLM block | Is unused teacher ranking sitting in the student’s geometry? | Yes (~0.70); shared encoder takes ~0 of it | Diagnostics, not methods; R8/R9 killed two follow-ups |
| R12 capacity law | Should a bigger student get a stronger MiniLM teacher? | True in a toy world; false on real BGE | Stop choosing teacher by layer count |
| R13 diverse 32 | If we show MiniLM a more spread-out 32, does nDCG rise? | More diversity, same +0.003 as top-32 | Selectors don’t beat top-32 |
| R14 replay | Does later training undo earlier teacher fit? | No — old batches keep improving | No forgetting to replay |
| R15 similar questions | Should we align “who looks like whom” under MiniLM? | Pattern exists; it doesn’t match training gradients | Relation idea closed |
| R16 move each question vector | How much nDCG is actually in those 32 MiniLM scores? | +0.054 vs frozen, +0.052 vs trained OPD | Did not fail — this is the ceiling |

## Three labs we used

| When | Cheap search model | Expensive reranker | Data |
| --- | --- | --- | --- |
| v1–v11 and freshness | MiniLM-L6 bi-encoder | MiniLM-L6 cross-encoder | NFCorpus, SciFact |
| V12, R10, R11 | MiniLM-L6 questions only | BGE-reranker-v2-m3 | MS MARCO 8.8M + TREC |
| R12–R16 | BGE-base questions only | MiniLM-L6 cross-encoder | MS MARCO 8.8M + TREC |
