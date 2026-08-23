# Frozen object: capacity–exposure OPD (CE-OPD)

**Agent note:** Repo-readable copy of a Cursor canvas. Treat this file as the source of truth if the canvas is unavailable.

| Field | Value |
| --- | --- |
| Canvas (Cursor IDE only) | `C:\Users\ADMIN\.cursor\projects\d-OPD\canvases\ce-opd-claim-freeze.canvas.tsx` |
| Status | Claim freeze as of 2026-08-18. Later **killed** on real models: [`r12-a1-pipeline-audit.md`](r12-a1-pipeline-audit.md) |
| Note | R10 and R11 are killed. R12-A0 is a configuration-level diagnostic, not a method. |

## A1 54-cell grid invalid — τ swap, not KILL_R12

A1 trained with τ_S and τ_T swapped. Every ΔnDCG@10 is negative and ρ_fit≈0 because reverse-KL saw a uniform student vs a delta teacher. Do not call GO or KILL from that grid. No A2 from it. Fix the unpack, then the four pipeline checks, not another 54-cell run until one-slate OPD actually fits.

The valid A1.2 24-cell run is in [`r12-a1-pipeline-audit.md`](r12-a1-pipeline-audit.md) (`KILL_R12_CAPACITY`).

## R12-A0 GO_R12_A0 — A1 is the real test

Synthetic T*(S) tracks student rank; a stronger teacher can transfer less; residual (I−P)r survives extra slates. Nested-prefix A0 cannot support the CE-OPD claim. A1 must show an S×T interaction on real BGE × MiniLM OPD. Do not train a router or projected KD.

## A1 protocol (frozen before the 54 cells)

Reverse-KL only. Equal compute: 8192 consumed slates; D=2k is 2000 unique × ~4 replay, D=8k is 8000 unique × 1; 2k nested in 8k at each of four refreshes. τ_T matched on median slate entropy; uncalibrated scale logged. T*(S) is measured, not preregistered as L2/L4/L6 match. Teacher order is empirical Q_T on TREC, not layer count. No m3 until A2.

R12 does not score individual teacher edges. There is no uncertainty selector, MC dropout, learned critic, amortized p_ij, or selective RankNet. A particular edge can be unpredictable while an aggregate (S, T, D_on) law still exists.

| Object | Role |
| --- | --- |
| T*(N_S, D_on) | Object: best teacher is joint |
| Q_T | Not the object (teacher quality alone) |
| p_ij / ρ_ij | Not the object (killed in R10/R11) |

## Claim boundary

| Claim | Status |
| --- | --- |
| Joint N_S × N_T × D_on surface on endogenous student Top-k supports | The only candidate. A0 supports a matched-capacity peak, not T_max. |
| First KD scaling law | No. ICML 2025 distillation scaling laws. |
| First capacity-gap KD | No. ACL 2025 teacher-scale vs student-scale. |
| First capacity-aware OPD / first realizability analysis | No. Aug 2026 VLM Fisher-projection OPD. |
| Teacher selection for retrieval KD | Not enough. Adaptive / TA KD already exists. |
| Router, assistants, curriculum, projected targets, learned κ | Forbidden until a real grid reproduces the law. Stage B only. |

## Killed or parked, do not reopen as R12 methods

| Label | Meaning |
| --- | --- |
| `KILL_TU_OPD` | No per-edge transfer-utility critic |
| `KILL_CP_OPD` | No MC-dropout RankNet / pair filter |
| `KILL_SUBSPACE` | No identifiable-subspace KD |
| `QUERY_SPECIFIC` | No test-time z* / encoder-to-oracle (R5-style) |
| `csr_unlocked=false` | CSR remains locked |

D_on is unique student-generated (q, C_θ(q), T(q,C)) slates, not pair counts and not extra SGD. k=32. Same optimizer, LR, weight decay, clip, batch, reverse-KL, and pretrained init hash across teachers. Only N_S, N_T, and unique exposure vary. GO needs ordered Q_T, an S×T shift, a stronger-worse cell, and non-uniform 8k−2k gains. PARK if CIs overlap on the L6−L4 contrast. KILL if L6≥L4≥L2 for every student and exposure is a uniform offset.

**Later result:** the valid A1.2 grid killed T*(N_S, D_on) on real BGE.
