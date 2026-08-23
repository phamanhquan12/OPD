# Frozen object: OPD scaling laws for dense retrieval

**Agent note:** Repo-readable copy of a Cursor canvas. Treat this file as the source of truth if the canvas is unavailable.

| Field | Value |
| --- | --- |
| Canvas (Cursor IDE only) | `C:\Users\ADMIN\.cursor\projects\d-OPD\canvases\opd-scaling-law-freeze.canvas.tsx` |
| Status | Parked 2026-08-18 in favor of CP-OPD, then R12. **Not the next method.** R12 later killed capacity×exposure on real BGE. |
| Protocol intent | K=32. Source: survey conjecture + R1–R10 bottlenecks. |

## Claim boundary

Not first distillation scaling (Busbridge et al., ICML 2025). Not first teacher/student capacity-gap law (ACL 2025). Not first retrieval model/data scaling. Not OPD test-time pass@K. The object is a training-time law over student capacity, teacher capability, and on-policy slate volume for candidate-on-policy dense-retriever distillation, especially their interactions.

| Axis | Meaning |
| --- | --- |
| N_S | Student capacity (own frozen index) |
| N_T / Q_T | Teacher size and retrieval quality |
| D_on | Teacher-supervised student slates, K=32 |

## Still locked from R8–R10

| Lock | Do not do |
| --- | --- |
| `KILL_SUBSPACE` | Identifiable-subspace KD, preserve z0 in ker |
| `QUERY_SPECIFIC` | ReFIT / TTT-Embed / BAGEL / encoder→z* |
| `KILL_TU_OPD` | Transfer-utility critic, LCB probe-bank weighting |
| R4 | Treat candidate depth K as the scaling axis |

## Four questions, not a curve-fitting contest

| RQ | Question | Publishable answers |
| --- | --- | --- |
| RQ1 | Does L_ret follow E + C D_on^{-γ}, or saturate immediately? | Power law, early plateau, or no held-out movement |
| RQ2 | Does student size change the value of OPD data? γ = γ(N_S)? | Small student flat while larger student still improves |
| RQ3 | Is a stronger teacher always better after OPD? | Capacity-gap: Q(T_large)>Q(T_med) but distilled T_med wins |
| RQ4 | Can more on-policy slates substitute for a weaker teacher? | Same asymptote (substitutes) vs distinct L_∞(T) (ceiling) |

The survey’s separable power law is a nested baseline (Model A), not the hypothesis. The result is whether Model B/C interaction terms (N_S×N_T, N_T×D_on, N_S×D_on) improve held-out prediction of L_ret. Fit L_ret, then show it tracks MRR@10 / nDCG@10 / Recall@100. Do not fit discrete retrieval metrics directly.

## Define D_on as experience, not unique qids

A student-generated state is q → TopK_θ(q). Count D_on as the number of teacher-supervised slates (steps × batch), K fixed at 32. Teacher score budget is B_T = 32 D_on. Log unique queries as a covariate, do not make uniqueness the axis. vanilla_s13 already has D_on ≈ 5000×64 = 320k slates on MiniLM; held-out teacher-C was ~0. MiniLM-only data sweeps are therefore not a new RQ1 discovery — they are the small-N_S saturation point.

Retrieval teachers are not a clean parameter ladder. Record both parameter count N_T and teacher retrieval quality Q_T (plus headroom vs the student).

## Paper grid vs the actual bottleneck

| Layer | Scale | Cost that matters |
| --- | --- | --- |
| Full paper | 4 students × 3 teachers × 6 D_on ≈ 72 cells | 1 seed full grid; 3 seeds on anchors; intermediate ckpts as extra D_on |
| Arms | No KD, off-policy KD, on-policy KD | Same N_S, N_T, D; OPD vs off-policy is the strongest possible result |
| Real bottleneck | Each N_S needs an 8.8M-doc frozen index | Not 72 short trains — 4 corpus encodes. Add students one at a time |

Teacher headroom ≠ available ≠ extractable ≠ held-out improvement. Local KD can succeed while cross-query transfer is noise (R7, R10). That is why a monotone “more teacher + more data” law is doubtful, and why a negative or interactive law is still a paper.

## S11 gate (before 72 cells)

| Step | What | Kill / go |
| --- | --- | --- |
| S11-A | Define frozen L_ret (contrastive NLL on a fixed eval candidate pool, not student Top-K). Score existing MiniLM vanilla_s13 ckpts 0/500/2000/5000. | Confirms whether this pair’s held-out loss moves at all. Expected: near-flat. Not sufficient to kill the paper. |
| S11-B | One larger student (own index) × same teacher × OPD vs off-policy, D_on read from intermediate ckpts. | GO if the larger student has a visible data exponent or a different OPD/off-policy surface. KILL as a scaling-law paper if every N_S is flat on L_ret within noise. |
| S11-C | Only then add teachers and the N_T×D_on substitute test (RQ4). | Do not start the 4×3×6 grid until S11-B shows a surface worth fitting. |

**What we will not claim even if the grid works:** first KD scaling law, first capacity-gap law, first retrieval scaling law, first retrieval OPD, or a new training algorithm.

**What happened later:** R12-A1 killed T*(N_S, D_on) on query-only BGE × MiniLM. Do not reopen the 72-cell grid as a rescue of that claim.
