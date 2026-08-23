# Frozen object: credible teacher preferences (CP-OPD)

**Agent note:** Repo-readable copy of a Cursor canvas. Treat this file as the source of truth if the canvas is unavailable.

| Field | Value |
| --- | --- |
| Canvas (Cursor IDE only) | `C:\Users\ADMIN\.cursor\projects\d-OPD\canvases\cp-opd-claim-freeze.canvas.tsx` |
| Status | Claim freeze as of 2026-08-18. Later **killed**: [`r11-cp-opd-diagnostic.md`](r11-cp-opd-diagnostic.md) (`KILL_CP_OPD`) |
| Protocol intent | K=32. Scaling-law grid and TU-OPD parked. Source: survey’s epistemic-teacher gap + R10 killing aleatoric shortcuts. |

## R11 KILL_CP_OPD (result, recorded on this freeze canvas)

Native MC-dropout on bge-m3 moves scores (H0 pass) and leaves ~16% of point-estimate edges unresolved (H1). |p̂−0.5| does not beat |Δ| (AUROC 0.62 vs 0.74 on TREC judged pairs). Do not train RankNet CP-OPD.

## The question

When should the student trust teacher feedback at all? Not “will this update help another query?” (R10 / TU-OPD). Not “which z satisfies the scores?” (R8). Whether the teacher’s asserted pair preference is epistemically identified.

| Failure type | Label |
| --- | --- |
| Unreliable | Teacher may not know d_a ≻ d_b — this was the object |
| Uninformative | Entropy/margins; not the object |
| Unlearnable | Locally ruled out (ΔL high) |
| Non-transferable | Observed; R10 says unpredictable |

## Four failures, only one was still open as a method (then killed)

| Failure | Meaning | Status |
| --- | --- | --- |
| Unreliable | Another plausible teacher would not make the same pair judgment | Was open; R11 killed the MC-dropout filter |
| Uninformative | Point-estimate p_T is diffuse | Partly covered; R10 says H_T does not predict transfer |
| Unlearnable | Student cannot absorb the correction here | Locally ruled out (~90% ΔL>0 on MiniLM) |
| Non-transferable | Learned here, does not help q_j | Observed (V12/R7). Predictor killed (R10). |

## Object (as proposed, not implemented)

One deterministic score vector t treats t_i > t_j as fact. CP-OPD treats the teacher as a distribution over preferences. From M teacher realizations, Δ_ij^(m)=t_i^(m)−t_j^(m) and p_ij=P_T(d_i ≻ d_j | q). Keep an edge (i,j) only when the sign is identified, e.g. 0 outside a 1−α CI on Δ_ij. Distill RankNet on those edges only. Supervision is a partial order, not a total ranking.

| Killed / parked | Random variable | CP-OPD |
| --- | --- | --- |
| R8 | Which z in the slate affine space? | Not a representation gauge |
| R10 / TU-OPD | P(ρ_{i→j}>0 \| F_i, q_i, q_j) | No cross-query critic |
| Entropy / ADAM-style | H(p_T) or point-estimate confidence | H2 must show this is not the same |
| Scaling grid | L(N_S, N_T, D_on) | Parked; not the method |

## Novelty — do not overclaim

| Claim | Risk |
| --- | --- |
| Pairwise retrieval KD | 9/10 — PairDistill |
| Teacher-confidence weighting | 9/10 — ADAM, Veto, entropy gates |
| Uncertainty-aware KD in general | 9/10 |
| Epistemic uncertainty in OPD | 5–6/10 — survey-open, literature moving |
| Epistemic partial-order feedback on student-induced slates | 4–5/10 on current search — the only defensible slice |

Do not claim first pairwise KD, first reliability-aware retrieval KD, first “not all feedback is useful” (TA-OPD), or first OPD gating (Veto).

## Gates that were then run in R11

H0: M=8 MC-dropout yields non-degenerate Var(t_i). H1: P(correct | p_ij>0.95) ≫ P(correct | p_ij≈0.5) on TREC judged pairs. H2: H(p_T), margins, |t_i−t_j| do not recover the same pair set. POC: vanilla RKL vs pairwise OPD vs entropy filter vs CP-OPD RankNet.

R11: H0 passed, H1 phenomenon real, H2 failed (|Δ| beats stability). RankNet POC not trained.

Cost if it had been trained: M teacher forwards per slate, B_T = M·K·D_on. M=8 at K=32 is 8× vanilla teacher calls.
