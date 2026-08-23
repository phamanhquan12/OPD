# R3: spectral observability of teacher feedback

**Agent note:** Repo-readable copy of a Cursor canvas. Treat this file as the source of truth if the canvas is unavailable. Per-mode series with 48 points are summarized here; the canvas has the full downsampled curves.

| Field | Value |
| --- | --- |
| Canvas (Cursor IDE only) | `C:\Users\ADMIN\.cursor\projects\d-OPD\canvases\r3-spectral-observability.canvas.tsx` |
| Status | Diagnostic only — not a method |
| Date | 2026-08-17 |
| Source | Drive `OPD/r3` |
| Protocol | Same 512×512 R1 block. Equal-budget masks K=64. SoftImpute rank-384. |

The predicted pattern was that student Top-K hides higher student-representable teacher modes while random or score-stratified probes recover them. On this block the reverse happens: student Top-K is the only mask that reconstructs ranking structure. Random and stratified equal-budget controls collapse.

| Quantity | Value |
| --- | ---: |
| Student Top-K C_mask | 0.45 |
| Random C_mask | −0.27 |
| a₁ (dominant mode, 20% energy) | 0.35 |
| Free SVD C_r at rank 384 | 0.96 |

## Top-10 teacher-agreement vs reconstruction rank

C_mask = headroom preserved vs student θ0. Free curve is the dense SVD oracle from R1/R2. Student Top-K saturates; uniform probes go negative (worse than the student itself).

| Rank r | Free SVD (dense T) | Student Top-K | Random | Score-stratified |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 0.365 | 0.303 | −0.213 | −0.249 |
| 128 | 0.552 | 0.424 | −0.228 | −0.266 |
| 256 | 0.826 | 0.450 | −0.255 | −0.283 |
| 384 | 0.957 | 0.452 | −0.269 | −0.296 |

## Mode recovery a_ℓ from the rank-384 completion

a_ℓ = ⟨T̂_Ω, T_ℓ⟩_F / ‖T_ℓ‖_F². Ideal is 1. Downsampled every 8 modes. Student Top-K recovers mid modes; the leading mode is weak (a₁≈0.35). Random / stratified stay near 0.1.

Band-mean a_ℓ at r=384, K=64:

| Band | Student Top-K | Random | Stratified |
| --- | ---: | ---: | ---: |
| 1–16 | 0.671 | 0.129 | 0.128 |
| 17–64 | 0.825 | 0.144 | 0.109 |
| 65–128 | 0.839 | 0.147 | 0.073 |
| 129–256 | 0.695 | 0.129 | 0.076 |
| 257–384 | 0.619 | 0.130 | 0.096 |

Observed mode energy vs p = K/m = 0.125: random sits on the baseline. Student oversamples coarse modes; high modes are not hidden (≈1.06×p).

## Primary cell (θ0, K=64, r=384)

| Mask | C_mask | a 1–50 | a 150–384 | obs low / p | obs high / p |
| --- | ---: | ---: | ---: | ---: | ---: |
| Student Top-K | 0.452 | 0.771 | 0.645 | 1.41 | 1.06 |
| Random | −0.269 | 0.142 | 0.130 | 1.01 | 1.00 |
| Score-stratified | −0.296 | 0.120 | 0.088 | 1.00 | 1.00 |

## What this does not justify

SoftImpute restarts are stable (std of mean a_1–50 < 0.001). Step-5000 student Top-K overlaps 80.8% with θ0. Caveats still apply: no text features, MNAR missingness, rank-384 underdetermined for a generic matrix. A neural encoder could infer more than this oracle.

Do not build a candidate sampler, CE factorization distillation, or embedding-geometry method from R3. The endogenous “policy hides high modes that random would reveal” mechanism is discarded on this block. The live remainder is R2’s saturation: even the best mask here (student Top-K) plateaus at C≈0.45 while the free rank-384 teacher reaches 0.96.
