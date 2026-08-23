# Original v1 versus v11: theory, translation, results

**Agent note:** Repo-readable copy of a Cursor canvas. Treat this file as the source of truth if the canvas is unavailable.

| Field | Value |
| --- | --- |
| Canvas (Cursor IDE only) | `C:\Users\ADMIN\.cursor\projects\d-OPD\canvases\v1-vs-v11-report.canvas.tsx` |
| Status | Not method-claim eligible |
| Sessions | v1 `20260815T192345Z` (`frontier_weighted_opd`); v11 `20260816T015609Z` (`certified_only_frontier`) |
| Protocol | Compact MiniLM student/teacher, NFCorpus and SciFact train qrels only, five seeds, mean nDCG@10 |

Neither run is Jacobian FPD. NFCorpus teacher pair accuracy is **14.1%**.

| Headline | Value |
| --- | ---: |
| v1 NFCorpus | 0.016 |
| v1 SciFact | 0.711 |
| v11 NFCorpus | 0.318 |
| v11 SciFact | 0.714 |

**One-sentence difference:** v1 tried to replace ordinary KD with a served-prefix hinge and still wrote on every query. v11 keeps ordinary PairMSE, optionally projected toward that hinge in score space, and refuses to write when the labeled positive is not in the teacher’s current top-10.

## Shared compact loop

Student `all-MiniLM-L6-v2`. Teacher `ms-marco-MiniLM-L6-v2`. Documents are frozen embeddings. Each update: embed query, retrieve current top-32, score with teacher, AdamW on query encoder. Served target is ordered top-10. Official dev/test qrels unused. Loss mix: supervised contrastive CE, a KD term, and a 0.05 cosine anchor to the frozen MiniLM query vector.

| Piece | v1 and v11 (shared) | Not in this loop |
| --- | --- | --- |
| Support | Current-student top-32, teacher scored, 32 logical calls | Qwen 0.6B/4B, Jacobian J_q, cloned p_KD branches |
| Supervised row | One train-qrel positive + 8 frozen-top-100 unlabeled negatives | Forced positives inside the KD slate |
| Primary metric | Held-out nDCG@10; Recall@100 / MRR@10 / MAP@100 secondary | Exact top-10 boundary crossings, F11 retention |

## Intuitive framework the paper actually states

Conventional OPD assumes that reducing a teacher–student distribution loss on the current slate will improve the ranking served to users. The paper denies that equivalence. Knowledge is treated as an inversion (q, a, b): the teacher prefers a over b, the student still ranks b above a, unresolved margin m = s(q,b) − s(q,a). A proposed query displacement z is useful only if it drives that hinge to zero on the served prefix, after the actual optimizer step, on the full corpus.

| Bottleneck | Question | If it fails |
| --- | --- | --- |
| 1. Exposure | Is the useful preference on the current top-K? | No candidate-conditioned method can transfer it |
| 2. Local geometry | Could an independent query vector fix the order in budget? | The inversion is locally unreachable |
| 3. Shared transport | Can one encoder update move many queries at once? | Coupling cancels the locally feasible direction |
| 4. Objective / optimizer | Does ordinary KD+AdamW select that feasible direction? | A useful shared update exists and is not taken |
| 5. Retention | Does a beneficial crossing survive later on-policy steps? | The win is a one-step artifact |

Frontier Projection Distillation is the paper’s causal probe of bottleneck 4, not a deployable loss. It constructs the realized ordinary KD increment p_KD, then projects:

p* = argmin_p Σ_κ [m_κ − (v_a − v_b)ᵀ J_q p]_+ + 0.01 ‖p − p_KD‖²

The compact MiniLM loop is an analysis-blind attempt to steal that intuition without J_q.

## Original compact v1

Arm `frontier_weighted_opd`. Always-on L_sup. Always-on local hinge with teacher-tie confidence and an exponential near-boundary kernel. No PairMSE, no KL, no ‖p − p_KD‖² proximity. Large residuals were down-weighted to near zero, so the hinge often contributed nothing and L_sup ran the encoder.

v1 is a distorted FPD, not FPD: original FPD is ordinary KD plus a nearby projection. v1 dropped the ordinary-KD witness.

| v1 behavior | NFCorpus | SciFact |
| --- | ---: | ---: |
| Write rate | 1.0 (always) | 1.0 (always) |
| Teacher pair accuracy | 0.141 (invalid) | 0.695 (valid) |
| nDCG@10 | 0.016 | 0.711 |
| vs initial MiniLM | collapse (−0.293) | gain (+0.039) |

Where the teacher prefers MS-MARCO hard-negatives over medical qrels, trusting its top-10 is poison. v1 had no refusal rule.

## v11

Arm `certified_only_frontier`. If μ_q = 1: CE + PairMSE(s, stopgrad(σ*)). If μ_q = 0: both terms zero. σ* is an 8-step score-space projection of a virtual PairMSE landing, proximity weight 0.01.

| v11 2×2 | PairMSE to t | PairMSE to σ* |
| --- | --- | --- |
| Always write | opd_pair_mse 0.301 / 0.703 | v6 replica 0.298 / 0.710 |
| Certified only | certified_only_pair_mse 0.317 / 0.709 | candidate 0.318 / 0.714 |

Write rates: 0.155 on NFCorpus, 0.814 on SciFact. Teacher-call budget stayed 32 per query. 85% of NFCorpus queries took no CE or KD step.

## Mean nDCG@10, compact MiniLM

NFCorpus: v11 0.318; certified-only PairMSE 0.317; MarginMSE 0.310; initial 0.309; v6 0.298; PairMSE 0.301; on-policy KL 0.127; v1 0.016.

SciFact: v11 0.714; v1 0.711; v6 0.710; certified-only PairMSE 0.709; on-policy KL 0.706; PairMSE 0.703; supervised 0.695; MarginMSE 0.689; initial 0.672.

## Theory mapping

| Paper object | v1 translation | v11 translation |
| --- | --- | --- |
| Exposure (slate) | Uses current top-32; always trusts teacher order | Uses current top-32; writes only if d+ is in teacher top-10 |
| Served-prefix residual | The training loss itself (exponential local hinge) | Constructor of σ* only, stopgrad |
| Ordinary-KD proximity | Dropped | Kept: σ* near virtual PairMSE landing, weight 0.01 |
| p_KD / Jacobian FPD | Absent | Absent. Score-space surrogate, not J_q p |
| Objective-selection failure | Replace KL with a hinge; still write everywhere | Refuse the write when the certificate is off |
| Supervised safety | Always-on CE; destroyed NFCorpus | CE gated by μ_q |

## Fairness and novelty

v11 is not a new KD family. Selective / self-paced distillation already exists (ADAM, TA-OPD). The NFCorpus nDCG lift is partly tautological: the teacher is 14% accurate, always-write arms must imitate it, v11 refuses 85% of those writes. A skip-rate-matched random gate was not run. SciFact is the fairer corpus: nDCG 0.714 versus v1 0.711 and v6 0.710, with Recall@100 down to 0.912 from v6’s 0.941.

| Claim | Supported? | Why |
| --- | --- | --- |
| v1 implements FPD | No | Missing p_KD proximity; hinge replaced ordinary KD |
| v11 implements FPD | No | No Jacobian, no cloned optimizer increment, score-space only |
| v11 is first OPD retriever | No | Rabtriever already uses that label; compact loop is MiniLM |
| v11 left the compact nDCG Pareto | Yes, exploratory | 0.318 / 0.714 vs MarginMSE 0.310 / 0.689 and v6 0.298 / 0.710 |
| Method claim eligible | No | NFCorpus teacher invalid; SciFact recall-noninferiority fails |

Keep from v1: on a valid teacher, concentrating on the served prefix beat full-slate KL. Keep from v11: certificate as write-enable moved both nDCG numbers; evidence for “visible disagreement is not actionable knowledge,” not that a new objective was invented. Qwen F0–F13 Jacobian study is a separate protocol and is not superseded.
