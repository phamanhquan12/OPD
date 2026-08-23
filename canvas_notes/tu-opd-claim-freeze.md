# Frozen object: cross-query transfer utility (TU-OPD)

**Agent note:** Repo-readable copy of a Cursor canvas. Treat this file as the source of truth if the canvas is unavailable.

| Field | Value |
| --- | --- |
| Canvas (Cursor IDE only) | `C:\Users\ADMIN\.cursor\projects\d-OPD\canvases\tu-opd-claim-freeze.canvas.tsx` |
| Status | Claim freeze as of 2026-08-18. **Killed** by R10: [`r10-transfer-utility.md`](r10-transfer-utility.md) |

## R10 KILL_TU_OPD

The critic POC failed. Held-out Spearman for ρ_ij is **0.024** (GO was 0.20). Local OPD success stays ~90%, but signed cross-query ΔU is a coin flip of size ~10⁻³. Do not implement TU-OPD. The gap (local learnability ≠ held-out transfer) remains an analysis fact from R7/V12/V16, not a method.

## Claim boundary

Existing selective OPD asks whether feedback is useful for the current state or trajectory. We ask whether learning from this teacher feedback produces a useful parameter update for other, unseen inputs. Local or temporal utility is not cross-input transfer utility through shared parameters.

| Not the object | Object |
| --- | --- |
| H(p_T) teacher confidence now | ρ_i→j: transfer after virtual update |
| Δ KL_i local teachability | |

## Three selectors

| Selector | Question | Failure it misses |
| --- | --- | --- |
| Confidence | Is the teacher sure on this slate? | Confident corrections can still poison other queries |
| Teachability | Can the student absorb this correction here? | R7: same 512 queries are learnable; held-out block is not |
| Transfer utility | Will Δθ_i help q_j? | Remaining gap if the critic can predict ρ_ij — it cannot |

## Why this was still a gap after August 2026 (literature)

| Work | What it asks | Difference |
| --- | --- | --- |
| Entropy-Aware OPD | Is teacher entropy high? | Current-state uncertainty |
| TIP | Is this token informative given student entropy? | Current token importance |
| TA-OPD | Is disagreement locally learnable? | Same-context KL improvement |
| TrOPD | Is the current region reliable for OPD? | Local trust region |
| Unmasking OPD | Does teacher gradient align with an ideal one? | Mostly token/question-local |
| FutureBridge | Does guidance improve later trajectory states? | Same-input temporal future |
| Counterfactual Recoverability | Retain or roll back this prefix? | Same-trajectory recoverability |
| CROP | Is token supervision task-relevant under prompt changes? | Task relevance, not cross-input Δθ |

Generic virtual-update → validation loss → reweight (Ren et al.) and gradient-to-other-task effects (TAG) are also not the contribution. Do not ship Jacobians.

## Evidence already in hand

| Result | What it showed |
| --- | --- |
| V12 | Among locally successful OPD updates, ~22% of measured source–probe interactions decreased teacher-consistent utility |
| V16 | Update quality is not intrinsic to the source; destination-dependent; source ICC near 0 at trained checkpoints |
| R7 | C_shared,RKL=0.321 vs C_free-z,RKL=0.309 on the same 512 queries; training on final_train transfers none of that to the held-out block |

## Scientific object (as proposed)

Dense retrieval has no autoregressive y_t → y_{t+1}. The analogue of predictive uncertainty is q_i → teacher correction → Δθ_i → effect on q_j. ρ_ij = U(q_j; θ_i+) − U(q_j; θ), with U the teacher-consistent boundary ranking utility (no qrels). The critic predicts p(ρ_ij | q_i, feedback, θ, q_j), not H(p_T).

## R10 critic POC (gate for TU-OPD)

| Setting | Value |
| --- | --- |
| K | 32 (paper is no longer about candidate depth) |
| Sources × probes × ckpts | 96+32 train/test sources, 16+16 probes, steps 0/500/2000/5000 |
| Queries | hypothesis_confirm only; disjoint source/probe/train/test; no eval qrels |
| Baselines | H_T, H_S, KL, TA-style ΔL, source-only MLP |
| Proposed | Relational MLP (μ, σ) on z_i, z_j, interactions, F_i |
| GO | Spearman ≥ 0.20, +0.08 vs best local scalar, +0.05 vs source-only, harm AUROC ≥ 0.60 |
| KILL | Do not implement the TU-OPD training controller |

**What we will not claim even if GO:** first selective OPD, first uncertainty-aware OPD, first future-aware OPD, first meta-reweighting, first gradient-transfer analysis, or first retrieval OPD.
