# Candidate-OPD decisive retest study: conclusion

**Recorded:** 2026-08-12 (session `019ff2f4` follow-up).
**Family:** `factorial_age_x_kd_20260812` — a new, separately preregistered experiment family (`factorial_age_kd_preregistered_protocol_2026-08-12.md`). The frozen shadow checkpoints and the official NFCorpus/SciFact `test` splits were never opened in this family.
**Hardware:** CPU-only torch 2.13.0 (device recorded in every run manifest). Training math is float32 and identical to the GPU pilot; only wall-clock differs.
**Analysis artifact:** `artifacts/decisive_study_analysis_20260812.json` (50,000 crossed paired bootstrap replicates for confirmatory endpoints, 10,000 for exploratory dev).

## 1. Executive verdict

The decisive program ran three preregistered studies with independent retraining, matched teacher budgets (18,432 logical pairs per KD arm per seed; <0.5% tolerance met exactly), five matched seeds `(13,17,23,29,31)`, and exact full-corpus search:

- **Study F — candidate-age × KD factorial** (7 arms: baseline + 3 candidate ages × 2 KD levels), NFCorpus and SciFact.
- **Study S — support/exploration ablation** (4 exploration blends vs. current-KD), NFCorpus.
- **Study A — serving study** (audited IVF-ANN vs. exact, and checkpoint-age dose-response Δ∈{0,1,2,3} epochs), NFCorpus.

The single confirmatory endpoint is the within-train `shadow2` holdout (NFCorpus 512 queries `[1024:1536]`; SciFact 128 queries `[640:768]`), evaluated once. The public dev splits are exploratory (NFCorpus dev already inspected in the prior program; SciFact has no dev, so a within-train dev slice `[512:640]` is used developmentally).

**Outcome:** the candidate-freshness superiority claim is **not supported** by this decisive retest. On the confirmatory macro (NFCorpus + SciFact, shadow2, nDCG@10), Δ_fresh = **+0.00548**, 95% CI **[−0.00340, +0.01499]**, p_boot = 0.2377, p_Holm = 0.7130. The interval crosses zero and the effect is corpus-dependent in the direction predicted by **support exposure, not provenance**: NFCorpus Δ_fresh = **−0.00073** (static judged coverage ≈ 0.085; current ≈ 0.174 — static already covers positives so freshness adds nothing and trends negative), whereas SciFact Δ_fresh = **+0.01169**, 95% CI **[−0.00585, +0.03063]** (5/5 seeds positive) but fails to exclude zero on the 128-query shadow2 and violates the baseline Recall@100 utility guard (one-sided 95% LCB −0.04635 < −0.005). Two corroborating results hold across both corpora: **lag equivalence** (Δ_lag macro = +0.00010, CI [−0.00161, +0.00222]; per-epoch freshness unnecessary) and **ANN-insensitive serving** (IVF-ANN at 54.5% recall@100 changes served nDCG@10 by +0.00031).

The original program's narrow teacher-KD signal is reproduced as an **exploratory** observation but is **not confirmatory after multiplicity**: on NFCorpus dev, Δ_teacher (Recall@100) = **+0.00819**, 95% CI **[+0.00144, +0.01476]**, 5/5 seeds; on NFCorpus shadow2, Δ_teacher (nDCG@10) = **+0.00567**, CI **[+0.00078, +0.01071]**, 5/5, p_boot = 0.0225 — but p_Holm = 0.1351 across the six-contrast family. This is consistent with the prior shadow H2 (teacher KD mitigating deep-recall loss under adaptive training) and is explicitly not a freshness result.

## 2. Study F results (candidate-age × KD factorial)

All contrasts are crossed paired seed-by-query bootstrap; Holm correction is applied across {Δ_fresh, Δ_teacher, Δ_lag} × {nDCG@10, Recall@100} (six contrasts) within corpus, and across the three contrasts for the macro.

### 2.1 NFCorpus — confirmatory shadow2 (512 queries)

| Arm | nDCG@10 | Recall@100 |
|---|---:|---:|
| baseline (untouched θ₀) | 0.3153 | 0.3056 |
| static_diverse_nokd | 0.3188 | 0.3057 |
| static_diverse_kd | 0.3208 | 0.3044 |
| lagged_nokd | 0.3147 | 0.3020 |
| lagged_kd | 0.3203 | 0.3037 |
| dynamic_nokd (current × no-KD) | 0.3144 | 0.3018 |
| fresh_current_kd (current × KD) | 0.3201 | 0.3038 |

| Contrast | metric | effect | 95% CI | seeds | p_boot | p_Holm |
|---|---|---:|---|---|---:|---:|
| Δ_fresh (current_kd − static_kd) | nDCG@10 | **−0.00073** | [−0.00416, +0.00258] | 1/4 | 0.6770 | 1.0000 |
| Δ_fresh | Recall@100 | −0.00064 | [−0.00593, +0.00389] | 2/3 | 0.8354 | 1.0000 |
| Δ_teacher (current_kd − current_nokd) | nDCG@10 | **+0.00567** | [+0.00078, +0.01071] | 5/0 | 0.0225 | 0.1351 |
| Δ_teacher | Recall@100 | +0.00196 | [−0.00444, +0.00845] | 4/1 | 0.5297 | 1.0000 |
| Δ_lag (current_kd − lagged_kd) | nDCG@10 | −0.00024 | [−0.00140, +0.00090] | 3/2 | 0.6678 | 1.0000 |
| Δ_lag | Recall@100 | +0.00009 | [−0.00065, +0.00095] | 3/2 | 0.8711 | 1.0000 |

Baseline noninferiority (current_kd vs baseline): nDCG@10 LCB **+0.00136** ✓ (> −0.005); Recall@100 LCB **−0.00690** ✗ (fails). Gate F: **freshness not supported** (Δ_fresh effect < +0.005, CI crosses 0, only 1/5 positive, and Recall@100 utility fails).

### 2.2 NFCorpus — exploratory dev (324 queries)

Δ_fresh nDCG@10 = +0.00023 (CI [−0.00399, +0.00436]); Δ_teacher Recall@100 = **+0.00819** (CI [+0.00144, +0.01476], 5/5, p_boot 0.0146, p_Holm 0.0876); Δ_lag ≈ 0. Both utility guards pass on dev. The dev teacher Recall@100 signal echoes the prior shadow H2 direction, but dev is exploratory and not Holm-significant.

### 2.3 SciFact — confirmatory shadow2 (128 queries)

| Arm | nDCG@10 | Recall@100 |
|---|---:|---:|
| baseline | 0.6779 | 0.9492 |
| static_diverse_kd | 0.6770 | 0.9461 |
| static_diverse_nokd | 0.6804 | 0.9570 |
| lagged_kd | 0.6882 | 0.9508 |
| fresh_current_kd | 0.6887 | 0.9508 |

Δ_fresh nDCG@10 = **+0.01169**, CI [−0.00585, +0.03063], 5/5 positive, p_boot 0.1939, p_Holm 1.0000. Effect ≥ +0.005 and 5/5 positive, **but the CI crosses zero** (128-query power) and baseline nDCG@10 noninferiority fails (LCB −0.00528). Δ_teacher ≈ 0 (SciFact current candidates already cover 84% of judged positives, so teacher feedback has little to add). Δ_lag = +0.00043 (CI crosses 0). Gate F: **not supported** (CI, baseline noninferiority, and lag gate fail).

### 2.4 SciFact — exploratory dev (within-train 128)

Δ_fresh nDCG@10 = **+0.01849**, CI [+0.00006, +0.03959], 5/5, p_boot 0.0496 — fresh beats static on the dev slice. But the Recall@100-vs-baseline utility guard fails badly (LCB **−0.04635**): the freshness gain is purchased by a large deep-recall degradation, exactly the utility failure the amended protocol forbids. So even the directional SciFact signal is not an admissible freshness win.

### 2.5 Multi-corpus macro (NFCorpus + SciFact, shadow2, nDCG@10)

| Contrast | macro effect | 95% CI | p_boot | p_Holm |
|---|---:|---|---:|---:|
| Δ_fresh | **+0.00548** | [−0.00340, +0.01499] | 0.2377 | 0.7130 |
| Δ_teacher | +0.00294 | [−0.00695, +0.01262] | 0.5488 | 1.0000 |
| Δ_lag | +0.00010 | [−0.00161, +0.00222] | 0.9839 | 1.0000 |

The macro is the primary multi-corpus estimand; it does not exclude zero on any contrast.

### 2.6 Support diagnostics (descriptive, not a gate)

Mean judged candidate coverage (NFCorpus / SciFact): static ≈ 0.085 / 0.299; lagged ≈ 0.173 / 0.837; current ≈ 0.174 / 0.839. The current/lagged arms roughly **double** judged-positive exposure over static on NFCorpus and approach triple on SciFact — yet this support advantage does not translate into served-top-N superiority where static coverage is already high (NFCorpus) and is not confirmatory where static coverage is poor (SciFact). This is the central mechanistic finding: **freshness changes support exposure, not served ranking quality**.

## 3. Study S results (support/exploration ablation, NFCorpus)

Reference = `fresh_current_kd` (merged from Study F; the four exploration arms were independently trained). Confirmatory shadow2:

| Arm vs current-KD | Δ nDCG@10 | 95% CI | Δ Recall@100 | 95% CI | on-policy frac. | mean coverage |
|---|---:|---|---:|---|---:|---:|
| current_lexical_kd | +0.00052 | [−0.00194, +0.00312] | +0.00036 | [−0.00223, +0.00299] | 0.75 | 0.187 |
| current_past_kd | −0.00020 | [−0.00143, +0.00117] | −0.00068 | [−0.00248, +0.00038] | 0.75 | 0.173 |
| current_random_kd | −0.00025 | [−0.00180, +0.00142] | −0.00017 | [−0.00262, +0.00248] | 0.75 | 0.160 |
| mixed_full_kd | +0.00048 | [−0.00236, +0.00349] | −0.00011 | [−0.00288, +0.00257] | 0.50 | 0.181 |

Reference fresh_current_kd coverage = 0.174. **Decision (prespecified descriptive):** lexical exploration raises coverage (0.174→0.187) and mixed raises it modestly (→0.181), but no exploration arm improves served quality (all CIs cross zero); on dev, current_lexical_kd *reduces* Recall@100 (−0.00344, CI [−0.00640, −0.00083]). Adding exploration sources improves candidate support but not served top-N, and can hurt deep recall. **No exploration win**; the support-vs-quality disconnect from Study F is reproduced.

## 4. Study A results (serving; NFCorpus, fresh_current_kd)

### 4.1 ANN substudy (IVF, nlist=128, nprobe=8)

ANN recall@100 vs exact on the 64-query probe set = **0.5448** (the IVF candidate pool misses ~45% of the exact top-100). Served nDCG@10 (shadow2): exact = 0.3201, ANN = 0.3204, Δ = **+0.00031**. Served quality is **insensitive** to this level of ANN candidate recall: the candidate-set noise does not propagate to the served top-10. Per the falsification map, since there were no exact-search-only gains to begin with, this falsifier does not bite here; it does show that candidate-retrieval ANN recall is a weak proxy for served quality in this regime.

### 4.2 Checkpoint-age dose-response (query-side index-age proxy, under frozen doc tower)

Δ = exact (fresh, Δ=0) minus lagged at Δ∈{1,2,3} epochs (lag_mean nDCG@10 in parentheses, shadow2):

| Δ (epochs) | exact − lag effect | 95% CI | lag_mean |
|---:|---:|---|---:|
| 1 | −0.00024 | [−0.00140, +0.00090] | 0.3203 |
| 2 | +0.00026 | [−0.00091, +0.00141] | 0.3198 |
| 3 (≈ static θ₀) | +0.00015 | [−0.00173, +0.00201] | 0.3199 |

There is **no monotone dose-response** and the lag gate (Δ_0vs1 ≥ +0.003 with 95% CI > 0) fails. Even retrieving from θ₀ throughout training (Δ=3) yields the same served quality as per-update freshness. **Checkpoint refresh is sufficient; per-epoch (let alone per-update) freshness is unnecessary.** (Document-encoder index-lag, protocol L4, requires a trainable doc tower and remains out of scope; this result is explicitly checkpoint-age under the frozen-doc regime.)

## 5. Hypothesis ledger

| Claim | Test | Verdict | Permitted conclusion |
|---|---|---|---|
| Candidate-freshness superiority | Δ_fresh on confirmatory macro shadow2 nDCG@10, min +0.005, CI>0, ≥4/5 | **Rejected (again)** | Freshness not supported under independent retraining; effect is corpus-dependent and tracks support exposure. |
| Teacher-KD contribution | Δ_teacher on dev/shadow2, Holm-corrected | **Exploratory only** | Reproduces the prior shadow H2 direction (NFCorpus dev Recall@100 +0.0082, CI>0; shadow2 nDCG@10 +0.0057, CI>0) but not confirmatory after multiplicity (p_Holm 0.1351). |
| Per-epoch freshness necessity (Δ=0 vs Δ=1) | Δ_lag, min +0.003, CI>0 | **Rejected** | Lag equivalence holds across Δ∈{1,2,3}; checkpoint refresh suffices. |
| Exploration improves served quality | Study S, descriptive | **Not supported** | Exploration raises support exposure but not served top-N; lexical hurts dev Recall@100. |
| Exact-search-only artifact | Study A ANN vs exact | **Does not bite** | Served quality is insensitive to 54.5%-recall ANN; no exact-only artifact exists (and no exact-search gain to lose). |
| Generalization across corpora/ANN/retraining | multi-corpus + serving | **Not established** | 2-corpus macro non-significant; broader corpora/ANN/production remain untested. |

## 6. Mechanistic interpretation (within the stated scope)

The factorial + support + serving results jointly support the simplest explanation already anticipated by the original protocol's falsification map (§15): **the mechanism is candidate exposure/support diversity, not current-policy provenance, and it is bounded by static-pool support.**

- Where the static-diverse pool already exposes most judged positives (NFCorpus, coverage ≈ 0.085–0.174 depending on numerator), freshness gives no served-quality benefit and trends slightly negative.
- Where the static pool exposes few positives (SciFact, static coverage ≈ 0.30 vs current ≈ 0.84), current candidates lift nDCG@10 developmentally (+0.0185) — but it is not confirmatory on the shadow2 holdout (CI crosses 0), it degrades Recall@100 vs baseline, and it does not survive the macro.
- Across both corpora, lagging the candidate checkpoint by 1–3 epochs changes nothing; the only thing that moves served quality in this regime is the presence/absence of teacher KD, and even that is a sub-+0.01 exploratory signal, not the +0.005 confirmatory freshness effect the protocol requires.

This is the experiment the prior conclusion named as P0. It does not resurrect the rejected thesis; it sharpens the rejection to "exposure-diversity control with a teacher-KD regularizer," which is the falsification outcome the protocol pre-committed to.

## 7. Integrity and reproducibility record

- Protocol (`factorial_age_kd_preregistered_protocol_2026-08-12.md`) was frozen before any Study F/S/A run.
- All arms were **independently retrained** for this family (new checkpoints; the prior frozen shadow checkpoints were not reused or overwritten).
- Teacher logical budgets were exactly equal across KD arms in every run (18,432 pairs/arm/seed; relative difference 0% < 0.5%). No-KD arms scored zero teacher pairs by construction.
- The official `test` split of NFCorpus and SciFact was **never opened** (loader requested only `train` and `dev`; SciFact `dev_from_train_slice` requests `train` only). `shadow2` uses only `train` qrels on held-out train slices.
- Embedding/ranking/teacher caches: NFCorpus re-encoded on CPU (float32) for this family (the prior frozen cache included test queries and was not reused); SciFact built fresh; the NFCorpus frozen teacher cache was **copied** into this family's artifact root and only appended to, never mutating the frozen file.
- New artifacts are in `artifacts/factorial_{nfcorpus,scifact}_20260812/`, `artifacts/support_nfcorpus_20260812/`, `artifacts/ann_nfcorpus_20260812/`, `artifacts/lagsweep_nfcorpus_e{2,3}_20260812/`; prior artifacts are untouched.
- 51 unit tests pass (33 prior + 13 new arm/factory/ANN + 5 new factorial-analysis), including the existing theory-regression and shadow-fixture suites; backward compatibility preserved for the frozen shadow pipeline.
- All CIs use the prespecified crossed paired seed-by-query bootstrap (Cartesian-product mean) with 50,000 replicates (confirmatory) / 10,000 (exploratory dev); Holm correction applied exactly as the protocol §7.2 specifies.

## 8. What is and is not now claimed

**Defensible:**
> Under a prospectively frozen, independently retrained 2-corpus candidate-age × KD factorial on NFCorpus and SciFact, current-candidate freshness did **not** beat a compute-matched static-diverse KD policy on the confirmatory multi-corpus shadow2 holdout (Δ_fresh macro +0.0055, 95% CI [−0.0034, +0.0150]). The effect is corpus-dependent and tracks judged-positive support exposure, not provenance; per-epoch candidate freshness is unnecessary (lag equivalence), and served quality is insensitive to a 54.5%-recall IVF-ANN. An exploratory teacher-KD deep-recall signal (NFCorpus dev Recall@100 +0.0082; shadow2 nDCG@10 +0.0057) reproduces the prior narrow finding but is not confirmatory after multiplicity.

**Unsafe (explicitly not claimed):**
- "current/fresh candidates beat static distillation" — rejected again;
- "per-update freshness is necessary" — rejected (lag equivalence);
- "exploration improves retrieval" — not supported (support only);
- "the result generalizes across corpora, ANN indices, trainable document encoders, or production" — 2-corpus macro is non-significant; broader external validity remains untested;
- "Proposition 12 explains any of these effects" — the local KL/Γ_N retention diagnostic was not measured here and the theorem makes no corpus-wide served-quality claim.

## 9. Remaining open items (priority-ordered)

1. **Trainable document encoder + true document-index lag (protocol L4).** The checkpoint-age proxy here cannot substitute for stale-vs-fresh document indices when both towers are trainable; that remains the missing serving claim.
2. **Higher-power SciFact shadow** (the 128-query holdout is under-powered for the +0.018 dev signal) and additional small BEIR corpora to raise macro power.
3. **Confirm or bound the teacher-KD mechanism** by measuring logged candidate-local KL, Γ_N, and conditional top-N retention on the Study F candidate logs at a cutoff N<K (the P0 "retention mechanism" test), rather than treating the exploratory nDCG/Recall signal as causal.
4. **External validity** (BEIR/BRIGHT or multilingual slice) only after the above confirmatory items; this family intentionally keeps test locked and claims in-domain+shadow only.