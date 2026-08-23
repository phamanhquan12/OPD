# OPD embedding objective: why it failed, what iteration changed

**Agent note:** Repo-readable copy of a Cursor canvas. Treat this file as the source of truth if the canvas is unavailable.

| Field | Value |
| --- | --- |
| Canvas (Cursor IDE only) | `C:\Users\ADMIN\.cursor\projects\d-OPD\canvases\opd-objective-failure.canvas.tsx` |
| Status | Method claim not supported |
| Sessions | v1 `20260815T192345Z`; v2 `20260815T201606Z`; v3 `20260815T202320Z` |
| Protocol | Compact MiniLM student/teacher, train-qrels only, five seeds, mean nDCG@10 |

Teacher validity is 14.1% on NFCorpus and 69.5% on SciFact in every run.

| Headline | Value |
| --- | ---: |
| Method claim | Not supported |
| NFCorpus teacher accuracy | 14.1% |
| v1 NFCorpus collapse | 0.016 |
| v2/v3 NFCorpus recovery | 0.303 |

The Codex idea was distorted, then restored, then shown to be teacher-limited. Original FPD is ordinary KD plus an equal-weight served-boundary residual, gated on teacher validity. Compact v1 dropped the KD proximity term and kept only a local hinge, so NFCorpus collapsed to supervised-only. v2/v3 put PairMSE back. That fixes the collapse. It does not beat MarginMSE on NFCorpus or on-policy KL on SciFact, because the MiniLM MS MARCO teacher is inverted on NFCorpus qrels. Further loss mixing under this teacher is not a scientific iteration of the idea.

## Mean nDCG@10 (rounded as in the canvas tables)

NFCorpus (more digits in the canvas constants): MarginMSE 0.3105, initial 0.3091, v2 0.3028, v3 0.3022, PairMSE 0.3010, on-policy KL 0.1271, static KL 0.0298, supervised 0.0171, v1 0.0164.

SciFact: v1 0.7106, on-policy KL 0.7070, PairMSE 0.7034, v2 0.7017, v3 0.7016, static KL 0.6997, supervised 0.6950, MarginMSE 0.6865, initial 0.6718.

## Iteration table

| Arm | NFCorpus | SciFact | What it is |
| --- | ---: | ---: | --- |
| Initial MiniLM | 0.309 | 0.672 | Untouched student |
| Supervised only | 0.017 | 0.695 | Qrel contrastive; destroys NFCorpus |
| On-policy KL | 0.127 | 0.707 | Standard embedding OPD |
| MarginMSE | 0.310 | 0.686 | Best NFCorpus baseline |
| PairMSE | 0.301 | 0.703 | Ordinary relational KD |
| v1 frontier hinge | 0.016 | 0.711 | Local hinge only; SciFact best, NF collapse |
| v2 PairMSE + equal residual | 0.303 | 0.702 | FPD proximity restored; collapse fixed |
| v3 PairMSE + local residual | 0.302 | 0.702 | v1 kernel added back; same as v2 |

## Why the original idea failed

| Failure | Evidence | Not a software bug |
| --- | --- | --- |
| Qwen F6/G6 transport | Local JVP certificate failed at β 0.5 and 1.0 | FPD was correctly not claimed as a method |
| v1 deployable translation | NF 0.016 ≈ supervised 0.017 | Dropped ‖p − p_KD‖²; exponential kernel zeroed large residuals |
| Invalid teacher on NFCorpus | Pair accuracy 0.141, Wilson CI 0.09–0.21 | MS MARCO MiniLM prefers student hard-negatives over medical qrels |
| Supervised contrastive vs MiniLM | Initial 0.309 → supervised 0.017 | Qrel pull wrecks pretrained ranking unless full-slate KD fights it |

## What remains of the Codex idea

- Served-boundary residual helps when the teacher is valid.
- Ordinary KD proximity is required.
- Same MiniLM teacher cannot support a method claim.

On SciFact, where teacher validity passes, v1’s local served-prefix hinge is still the best arm, including versus on-policy KL. On NFCorpus the teacher is not a relevance teacher, so any method that trusts its top-10 either collapses (v1) or quietly becomes PairMSE (v2/v3). The next real iteration is a teacher that passes the validity gate on both corpora, not another frozen mix of the same MiniLM logits.

Novelty boundary unchanged: not first OPD retriever, not first ranking-boundary method. Remaining object is a shared query-encoder update that closes unresolved served-prefix inversions when the teacher is actually a teacher.
