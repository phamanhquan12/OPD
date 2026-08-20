# On-policy distillation for dense retrieval — proposal ledger

Detailed record of every proposal that was actually run. Compiled from workspace READMEs and result canvases only. **No code in this repository.**

**Current fork:** `GO_R16_AMORTIZATION` (Case A). On BGE-base × MiniLM-L6, trained Top-32 reverse-KL transfers about **+0.003 nDCG@10**. Direct query-embedding refinement on the *same* MiniLM Top-32 scores reaches about **+0.054**. Selector, critic, capacity, replay, and relation methods around that slate did not close the gap. Amortizing those query-wise `z*` into a standalone encoder is the method target; it is **not implemented**. Query-vector refinement itself is occupied (TOUR, ReFIT, TTT-Embed).

---

## Two experimental regimes

| Regime | Student | Teacher | Corpus | Typical eval | Training rule |
| --- | --- | --- | --- | --- | --- |
| Compact FPD / freshness (v1–v11, factorial age) | `sentence-transformers/all-MiniLM-L6-v2` | `cross-encoder/ms-marco-MiniLM-L6-v2` | BEIR **NFCorpus**, **SciFact** | mean nDCG@10, 5 seeds; train-qrels only (official dev unused in the compact loop) | mix of supervised CE, KD, 0.05 cosine anchor |
| V12 CSR (H1/H2, R10–R11) | `sentence-transformers/all-MiniLM-L6-v2` (query encoder; **docs frozen**) | `BAAI/bge-reranker-v2-m3` | **MS MARCO passage**, 8,841,823 docs | official MS MARCO dev, TREC DL | reverse-KL, **no qrels in the training rule** |
| R1–R9 block audits | MiniLM query + frozen MiniLM docs (same 512×512 R1 block) | CE scores on that block | 512 queries × 512 docs from the MiniLM geometry | Top-10 teacher-agreement `C` vs `S_θ0` | mostly diagnostics, not methods |
| R12-A1 → R16 | `BAAI/bge-base-en-v1.5` (query-only; **docs/index frozen**) | `cross-encoder/ms-marco-MiniLM-L-6-v2` | MS MARCO 8.84M + TREC DL | nDCG@10 on official-dev (R16: 2,000 held-out) and TREC | reverse-KL, `K=32`, `τ_S≈0.0131`, `τ_T≈0.674` |

Qwen3-Reranker-4B → Qwen3-Embedding-0.6B was reserved as V12 Stage 6 / later B1 and **was never unlocked**.

---

## Freshness / candidate-policy OPD

- **Gap.** Fresh/current student candidates should beat a matched static-diverse distillation policy.
- **Models.** Same compact MiniLM bi-encoder student and MiniLM-L6 CE teacher as the factorial age study (research-gap bundle, 2026-08-12). Frozen document tower.
- **Datasets.** Two-corpus confirmatory **shadow2** split: **NFCorpus** and **SciFact**.
- **Baselines.** Matched static-diverse KD; lagged “fresh-minus-lag” (lags 1–3); lexical / mixed exploration policies; IVF ANN vs exact (descriptive).
- **Method.** On-policy candidate generation vs a static diverse set; same teacher, top-N retrieval.
- **Results.**

  | Claim | Evidence | Verdict |
  | --- | --- | --- |
  | Fresh beats static-diverse | Macro `Δ_fresh = +0.00548` nDCG@10, 95% CI `[-0.00340, +0.01499]`, bootstrap `p=0.2377`, Holm `p=0.7130` | **Not supported**; operational no-go |
  | Effect consistent across corpora | NFCorpus `−0.00073`, CI `[-0.00416, +0.00258]`; SciFact `+0.01169`, CI `[-0.00585, +0.03063]` (failed utility guard) | **Not supported** (signs differ; both CIs include 0) |
  | Per-epoch freshness necessary | lag 1 `−0.00024`; lag 2 `+0.00026`; lag 3 `+0.00015`; no monotone dose | **Not supported** in frozen-doc-tower regime |
  | Exploration/support mixing | coverage rose; all quality-difference CIs crossed 0; lexical exploration **hurt** NFCorpus dev Recall@100 by `−0.00344` | **Not supported** |

- **Why it failed.** The preregistered superiority gate failed. Positive point estimate, interval includes 0, Holm-adjusted p is large. Not a proof of a universal null; it is a program decision to stop selling “freshness” as the method. Coverage was not identified as a causal moderator from two corpus points.

Sources: `research_gaps/README.md`, `research_gaps/04_empirical_hypothesis_ledger.md`.

---

## Compact FPD / v1–v11 (NFCorpus, SciFact)

- **Gap.** Ordinary KD does not target the served top-10 boundary. Frontier-weighted OPD (FPD) was meant to add a served-prefix residual, gated on teacher validity.
- **Models.** Student `all-MiniLM-L6-v2`. Teacher `ms-marco-MiniLM-L6-v2`. Frozen document embeddings. Query encoder trained with AdamW.
- **Datasets.** BEIR **NFCorpus** and **SciFact**. Training uses **train qrels only**. Official dev/test unused in the compact loop. Five seeds, mean nDCG@10.
- **Baselines (always in the same loop).** Initial MiniLM; supervised contrastive CE only; static KL; on-policy KL; MarginMSE; PairMSE; cosine anchor 0.05 to frozen MiniLM `z0`.
- **Method variants.**
  - **v1:** dropped the KD proximity term; local served-prefix hinge; wrote on every query.
  - **v2/v3:** restored PairMSE (± residual / routing).
  - **v6–v10:** always-write + score-space `σ*` projection; MarginMSE+`σ*`; repaired frontier.
  - **v11:** ordinary PairMSE, optional `σ*` toward the hinge, **certified-only write-enable** (skip query if labeled positive ∉ teacher top-10).
- **Results (mean nDCG@10).**

  | Arm | NFCorpus | SciFact |
  | --- | ---: | ---: |
  | Initial MiniLM | 0.309 | 0.672 |
  | Supervised only | 0.017 | 0.695 |
  | Static KL | 0.030 | 0.700 |
  | On-policy KL | 0.127 | 0.707 |
  | MarginMSE | 0.310 | 0.689 |
  | PairMSE | 0.301 | 0.703 |
  | **v1 hinge (always write)** | **0.016** | 0.711 |
  | v2 residual+PairMSE | 0.303 | 0.702 |
  | v3 routed+PairMSE | 0.302 | 0.702 |
  | v6 always-write + `σ*` | 0.298 | 0.710 |
  | v11 certified-only PairMSE | 0.317 | 0.709 |
  | **v11 certified-only + `σ*`** | **0.318** | **0.714** |

  Teacher **pair accuracy is 14.1% on NFCorpus and 69.5% on SciFact in every run.** Write-enable rates in v11 matched known gates (0.155 / 0.814).

- **Why it failed as a method.**
  1. v1 collapsed NFCorpus to supervised-only because it removed KD (`0.309 → 0.016`).
  2. Restoring PairMSE fixes the collapse but **does not beat MarginMSE on NFCorpus** (`0.303` vs `0.310`) or on-policy KL on SciFact (`0.702` vs `0.707`).
  3. The MS MARCO MiniLM teacher is **inverted on NFCorpus qrels**. Further loss mixing under that teacher is not a scientific iteration of FPD.
  4. v11 moves both nDCG numbers, but SciFact **Recall@100 dropped**, and NFCorpus teacher validity still fails. Not method-claim eligible. Neither run is Jacobian FPD.

Sources: canvases `opd-objective-failure`, `v1-vs-v11-report`, `score-space-fpd`.

---

## V12 — CSR-OPD (cross-slate routability)

- **Gap.** Local OPD learnability ≠ cross-slate routability: an update can fit the teacher on slate A and hurt slate B through shared query parameters.
- **Models.** Design pair: student `sentence-transformers/all-MiniLM-L6-v2` (trainable **query** encoder), teacher `BAAI/bge-reranker-v2-m3`. Document embeddings encoded **once** and frozen. Headroom labeled “BGE→MiniLM”.
- **Datasets.** Full MS MARCO passage collection (**8,841,823**). Train queries: MS MARCO train qrels, split by qid. Official MS MARCO dev and TREC DL held out. Qrels **never** enter the training rule.
- **Baselines.** Vanilla reverse-KL OPD (`L = KL(p_S ‖ p_T)` on student Top-K). Temperatures fit on a design partition so mean softmax entropy is `0.5 log K`, then frozen.
- **Method.** Minibatch 64, split A/B of 32. Virtual AdamW on each half; routability `ρ_{A→B}` = mean teacher-consistent utility change of B after A’s virtual update. Soft weights `w ∝ exp(ρ/τ_ρ)` mix `L_A` and `L_B`.
- **Results (from V13 lineage README).**

  | Gate | Verdict | Number |
  | --- | --- | --- |
  | Teacher headroom | **PASS** | `ΔnDCG@10 = 0.0971`, CI `[0.0881, 0.1057]` |
  | H1 (cross-slate harm exists) | **PASS** | `p_harm ≈ 0.221` (~22% of updates hurt the other slate) |
  | H2 (CSR weights predict who benefits) | **INCONCLUSIVE** | `R²_imp,cross = 0.0157 < 0.02`; `R²_imp,qrel = 0.0634` |
  | CSR unlock | **false** | do not deploy CSR as the method |

- **Why it failed.** Harm is real at pack level, but the proposed **weights are not identified** as the predictor of who benefits (`R²` below the frozen bar). Later work must not be “another CSR revision.”

Sources: `opera/v12/README.md`, `opera/v12/PREREGISTRATION.md`, `opera/v13/README.md`.

---

## V13 — SCT-OPD (shared-cone transport)

- **Gap.** A CE requests many query-specific ranking corrections; a shared dense retriever should absorb a compact shared geometry in query space.
- **Models / data.** Same V12 MiniLM student, BGE-m3 teacher, MS MARCO frozen index. Reuses V12 H1 episodes / corpus. No qrels, no ρ, no KL mix in Stage A.
- **Baselines.** Vanilla OPD geometry; shuffle / ρ controls on the spectral diagnosis.
- **Method.** Each teacher preference `a ≻ b` is a half-space `(v_a − v_b)⊤ z > 0`. Joint low-nuclear-norm correction `ΔZ`, then train the query encoder toward detached normalized targets.
- **Results.** Stage A (output-space spectral diagnosis vs ρ): **NOT SUPPORTED** (flat / wrong-sign). Stage B/C **locked**.
- **Why it failed.** There was no compact shared cone to distill. Low output-space rank would not have proved neural realizability anyway. Do not invent SCT v2 from this.

Source: `opera/v13/README.md`.

---

## V14 — shared parameter realizability

- **Gap.** H1 harm might be neural realization conflict `R_param = Σ‖J_i p* − δ_i‖² / Σ‖δ_i‖²`, not output-space geometry.
- **Models / data.** Same reconstructed V12 H1 episodes (MiniLM query encoder, BGE-m3 teacher). No new OPD training.
- **Baselines.** The actual vanilla OPD update vs a shared ridge-least-squares parameter step (CG + JVP/VJP).
- **Result.** Lineage records **`R_param` NULL**.
- **Why it failed.** The diagnostic did not support a new training loss.

Sources: `opera/v14/README.md`, `opera/v15/README.md`.

---

## V15 — Q-OPD (functional equivalence / nullspace)

- **Gap.** OPD may realize the right local functional change with the wrong parameter (`p = p_eff + p_null` with `G_A p_null ≈ 0`). Vanilla AdamW picks one member of the equivalence class; Q-OPD would pick a low-collateral member.
- **Models / data.** Same V12 H1 episodes. Not ideal-gradient cosine (Unmasking OPD). Not CSR reweighting.
- **Baselines.** Vanilla OPD update vs nullspace-stripped update; predicted `ρ < 0 ⇒ h_null < 0`.
- **Result.** **NOT SUPPORTED.** No Q-OPD training was unlocked.
- **Why it failed.** The mechanism (nullspace collateral as the source of H1 harm) was not supported, so the controller was not trained.

Sources: `opera/v15/README.md`, `opera/v16/README.md`.

---

## V16 — transport variance decomposition

- **Gap.** Is the ~22% H1 negativity an intrinsic property of source updates, or interaction noise with probe B?
- **Models / data.** Same V12 pair. Smoke: N=32 probes M=16 at step 2000; full: N=64 × M=16 × 4 checkpoints.
- **Baselines.** ICC `= Var(a_i) / (Var(a_i)+Var(ε_ij))` vs a world where harm is a stable source trait.
- **Result.** Diagnostic only. R10 canvas: **near-zero ICC** — destination effect is not a stable source property. Matches later R10: signed cross-query `ΔU` is a coin flip of size `~10⁻³`.
- **Why it failed as a method.** There is nothing stable for a source-side critic to own. No new training method.

Sources: `opera/v16/README.md`, canvas `r10-transfer-utility`.

---

## R1 — teacher relevance compressibility

- **Gap.** How much useful CE relevance is dual-encoder compatible (rank ≤ 384), and how much of that does vanilla OPD amortize?
- **Models / data.** 512×512 query–doc block; CE teacher matrix vs MiniLM dual-encoder geometry. SVD rank `r=384` as an **optimistic free-DE oracle** (not claiming Yadav et al. CE factorization as the algorithm).
- **Baselines.** Vanilla OPD student `S_θ`; free rank-r reconstruction of T.
- **Result.** Free rank-384 Top-10 teacher-agreement **`C ≈ 0.96`** (R3/R4 canvases on this block). This block is reused for R3–R9.
- **Why it stopped (audit, not a method).** Small `C_384` would have ended OPD chasing (structure eats headroom). The block showed the opposite: large representable headroom that vanilla OPD does not take.

Sources: `opera/r1/README.md`; canvases `r3-spectral-observability`, `r4-feedback-sufficiency`.

---

## R3 — spectral observability

- **Gap.** Hypothesis: student Top-K **hides** high student-representable teacher modes; random or score-stratified equal-budget probes recover them.
- **Models / data.** Same R1 512×512 MiniLM block. Equal-budget masks `K=64`. SoftImpute rank 384. Source Drive OPD/r3 · 2026-08-17.
- **Baselines.** Free dense SVD of T; student Top-K mask; uniform random mask; score-stratified mask.
- **Results (primary cell θ0, K=64, r=384).**

  | Mask | `C_mask` | mean `a_ℓ` bands 1–50 | 150–384 |
  | --- | ---: | ---: | ---: |
  | Student Top-K | **0.452** | 0.771 | 0.645 |
  | Random | **−0.269** | 0.142 | 0.130 |
  | Score-stratified | **−0.296** | 0.120 | 0.088 |
  | Free SVD r=384 | **0.957** | — | — |

  Dominant mode `a₁ ≈ 0.35` (20% energy). Student Top-K saturates by r=128 (`C≈0.45`); random/stratified go **negative** (worse than the student itself).

- **Why it failed.** The predicted pattern is reversed. Do not build a candidate sampler from “the policy hides high modes that random would reveal.” Remainder: even the best mask plateaus at `C≈0.45` vs free `0.96`.

Source: canvas `r3-spectral-observability`.

---

## R4 — available vs acquired (raise K)

- **Gap.** Maybe vanilla OPD fails because teacher-call budget K is too small.
- **Models / data.** Same R1 block. Vanilla OPD, 1000 steps (K=32 also at 5000). `C` = Top-10 teacher-agreement headroom vs `S_θ0`. Drive OPD/r4 · 2026-08-18.
- **Baselines.** `C_free` (rank-384 SVD); `C_available` (on-policy Top-K mask of the *trained* student); `C_student` (what the neural MiniLM actually acquired).
- **Results.**

  | K | `C_available` | `C_student` | `A = C_student / C_available` |
  | ---: | ---: | ---: | ---: |
  | 8 | −0.037 | −0.010 | (ratio of two near-zero negatives; ignore) |
  | 16 | 0.104 | −0.009 | −0.08 |
  | 32 | 0.267 | −0.009 | −0.03 |
  | 64 | 0.433 | −0.006 | −0.01 |
  | 128 | 0.629 | −0.005 | −0.01 |
  | 256 | **0.820** | **−0.004** | **0.00** |
  | 32 @ 5000 steps | 0.271 | −0.009 | −0.03 |

- **Why it failed.** Availability rises (`0.82` at K=256, vs `C_free 0.96`). **Acquisition stays at zero.** Longer training does not help. The bottleneck is not teacher-call budget.

Source: canvas `r4-feedback-sufficiency`.

---

## R5 — frozen-document query oracle

- **Gap.** Is R4’s 0.96 an optimistic UVᵀ artifact, or is the teacher ranking inside MiniLM’s **actual** document geometry?
- **Models / data.** Same block. `V0` = MiniLM frozen document matrix (512×384, `r_eff=381`). Free 384-d vector per query. Drive OPD/r5 · 2026-08-18.
- **Baselines.** `C_free` (rank-384 UVᵀ); `C_fixed-doc` (frozen `V0` + free `U`, **row-centered** teacher scores); `C_available_fixed-doc` under θ0 Top-K; `C_student`.
- **Results.** `C_fixed-doc = 0.70`. At K=256, Top-K observations identify essentially that whole target (`C_available_fixed-doc = 0.70`). Vanilla OPD still `C_student ≈ 0`. Split of the 0.96: geometry gap `0.25`, amortization gap `0.71`. Raw (uncentered) CE least squares on `V0` is a **wrong ranking proxy** (`C=0.05`); row-centering is required.
- **Why it did not “fail.”** It is a diagnostic success: a globally useful teacher correction exists in col(`V0`), Top-K identifies it, the shared neural query encoder does not produce it. That licenses **amortization**, not another sampler.

Source: canvas `r5-fixed-doc-oracle`.

---

## R6 — free-query reverse-KL

- **Gap.** Split “the OPD *loss* cannot extract ranking” vs “the *shared encoder* cannot produce the z the loss wants.”
- **Models / data.** Same block. Independent `z_i ∈ R^{384}`, frozen MiniLM documents, frozen θ0 Top-K observations. V12 reverse-KL `τ_S=0.020`, `τ_T=0.688`. Drive OPD/r6 · 2026-08-18.
- **Baselines.** R5 `C_available_fixed-doc`; free-z **forward-KL**; free-z **reverse-KL**; shared MiniLM query encoder.
- **Results at K=256.**

  | System | Top-10 C vs teacher |
  | --- | ---: |
  | Fixed-doc ranking oracle (R5) | **0.70** |
  | Free `z`, forward-KL | **0.51** |
  | Free `z`, reverse-KL (10k steps) | **0.31** |
  | Shared MiniLM query encoder | **0.00** |

  Reverse-KL at 2000 steps is 0.297; 10k steps only reach 0.309.

- **Why it failed (as a path to a method).** Both remaining arrows are broken: reverse-KL leaves `0.39` of ranking on the table vs the oracle, and the shared encoder acquires **none** of the reverse-KL-extractable `0.31`. Free-z is a diagnostic, not a contribution (TOUR/ReFIT-adjacent).

Source: canvas `r6-free-query-audit`.

---

## R7 — localization / generalization controls

- **Gap.** R6’s neural zero might be “shared parameters cannot represent per-query `z*`” or “train/eval split.”
- **Models / data.** Same 512 evaluation queries, **held out** of `final_train` (**476,115** queries, overlap zero). Shared MiniLM, lr=`1e-5`, frozen θ0 Top-256 observations.
- **Baselines.** Closed-form `L_score` in col(`V0`) = 0.70; free-z RKL 0.31 / FKL 0.51; shared encoder on the 512 queries vs on `final_train`.
- **Results (Top-10 C).**

  | Setting | Reverse-KL | Forward-KL | `L_score` |
  | --- | ---: | ---: | ---: |
  | Free `z_i` on the 512 queries | 0.309 | 0.510 | 0.700 (closed form) |
  | Shared MiniLM **on the 512 queries** | **0.321** | 0.390 | **−0.361** |
  | Shared MiniLM on `final_train`, eval on block | **−0.004** | **−0.021** | −0.358 |

  Iterative Adam on z does **not** recover the closed-form LS (unconstrained `−0.176`, unit-sphere `−0.087`).

- **Why the 0.31→0 gap failed as “can’t represent.”** On the evaluation queries a shared MiniLM **can** match free-z reverse-KL (`0.32 ≈ 0.31`). Trained on `final_train`, **neither** RKL nor FKL transfers. The second R6 gap was mostly **generalization**. Score regression as a training loss **destroys** global ranking under MiniLM’s unit sphere. Not a method.

Source: canvas `r7-localization-controls`.

---

## R8 — identifiable subspace (`KILL_SUBSPACE`)

- **Gap.** Finite-slate LS has a large nullspace. Maybe keep pretrained `z0` in `ker(X_q)` and only move in the identified subspace.
- **Models / data.** Same R1 block. Closed-form min-norm / min-change in `row(X_q)`. Eval: Top-10 C on all 512 frozen MiniLM documents. Drive OPD/r8 · 2026-08-18.
- **Baselines.** R5 col(`V0`) oracle 0.70; free-z FKL 0.51 / RKL 0.30; FKL/RKL rewind of unidentified movement; score Adam.
- **Results at K=256.** Min-change from `z0` **C=0.343** vs min-norm-from-zero **0.339**. RKL/FKL rewind adds only **+0.017 / +0.016**. `rank(X_q)=K−1` exactly. Unidentified energy of min-change z is 1.5% at K=32 and **0.025% at K=256**. `cos(z_mc, z_mn) → 1`.
- **Why it failed.** The nullspace is real; the proposed **gauge** (retain unidentified `z0`) does not keep the 0.70 oracle. Min-change ≈ min-norm. Do not implement identifiable-subspace KD.

Source: canvas `r8-identifiable-subspace`.

---

## R9 — oracle-correction amortizability (`QUERY_SPECIFIC`)

- **Gap.** If R5’s `z*` is a reusable function of the query (or of `z0`), a query encoder could regress onto it.
- **Models / data.** Same block. Target = R5 available oracle (θ0 Top-256, obs-centered LS in col(`V0`)). Predictors **never see** a held-out query’s `z*`. 4-fold OOF, 384/128. Drive OPD/r9 · 2026-08-18.
- **Baselines.** Reconstructed `z*` itself; linear map on `z0`; MLP on `z0`; MiniLM → `z*`; mean δ; pretrained `z0`.
- **Results (Top-10 C vs teacher on all 512 docs).**

  | Predictor | Out-of-fold C | In-sample ceiling |
  | --- | ---: | ---: |
  | R5 `z*` (oracle) | **0.696** | 0.696 |
  | Linear on `z0` | **−0.034** | 0.333 |
  | MLP on `z0` | −0.103 | 0.393 |
  | MiniLM → `z*` | **−0.070** | 0.070 |
  | Mean δ | −0.169 | −0.160 |
  | `z0` | 0 | 0 |

  `mean ‖z*‖ = 85`, `mean cos(z*, z0) = 0.047`. MiniLM is L2-normalized so it cannot match scale; even matching `unit(z*)` in-sample only reaches C=0.07. R7’s shared encoder could memorize reverse-KL at C=0.32 on these 512 queries; it **cannot** memorize this ranking oracle.

- **Why it failed.** The globally useful correction is **query-specific and not inferable** from text or `z0` on held-out queries. Do not implement encoder→R5-`z*` / ReFIT / TTT-Embed / BAGEL as *this* paper. (R16 later shows a *different* `z*` — reverse-KL on Top-32, not R5 LS — *does* help retrieval; that is not this kill.)

Source: canvas `r9-oracle-amortizability`.

---

## R10 — transfer-utility critic (`KILL_TU_OPD`)

- **Gap.** Weight OPD examples by predicted cross-query transfer utility `ρ_ij` (does learning from i help j?).
- **Models / data.** V12 `vanilla_s13` MiniLM student, BGE-m3 teacher, K=32. Checkpoints 0/500/2000/5000. `ρ_ij` = teacher-consistent boundary-utility change on a **disjoint** probe. 96+32 sources × 16+16 probes, `hypothesis_confirm` only, **no qrels**. Test **n=2048 query-disjoint pairs**. Drive OPD/r10 · 2026-08-18.
- **Baselines / features.** Teacher entropy `H_T`, student entropy `H_S`, KL, local `ΔL`, local `ΔU`, source-only MLP, relational MLP, `z_i·z_j`. GO bar: Spearman **0.20**.
- **Results.**

  | Quantity | Value |
  | --- | ---: |
  | Relational Spearman on held-out pairs | **0.024** |
  | Harm AUROC (`ρ<0`) | **0.55** |
  | Local OPD success (`ΔL>0`) | **~90%** |
  | Cross-query harm rate | **50.6%** |
  | Best cheap feature `z_i·z_j` | 0.04 |
  | Inner-val Spearman (seen probes) | 0.46 (overfit) |
  | Leave-future ckpt 5000 Spearman | 0.073 |

  Per checkpoint, mean `ρ` is `~10⁻⁴` to `10⁻³`; test `ρ` std is 0.0017. Harm ~50% at every step.

- **Why it failed.** Local OPD still works; **signed transfer is noise**. A critic cannot predict who will be helped. Do not implement TU-OPD, LCB probe-bank weighting, or entropy/teachability as that controller. The R7/V12 gap (local ≠ held-out) remains an analysis fact, not a method.

Sources: canvases `r10-transfer-utility`, `tu-opd-claim-freeze`.

---

## R11 — credible-preference OPD (`KILL_CP_OPD`)

- **Gap.** Maybe only *stable* teacher pair preferences should train RankNet / pair filters.
- **Models / data.** Student slates: **MiniLM Top-32**. Teacher: `bge-reranker-v2-m3` with **native dropout** M=8, p=0.1 (not added). 2048 `hypothesis_confirm` queries + **TREC DL 2019/2020**. Judged pairs only when both documents have unequal grades. Drive OPD/r11 · 2026-08-18.
- **Baselines.** Deterministic teacher `|margin|`; pair entropy of two-document softmax; slate entropy; MC `|p̂−0.5|` at M=2/4/8.
- **Results.** Median dropout score std **0.30** (H0: dropout is live). ~16% of point-estimate edges are 95% Wilson-unresolved (real). On **15,249 TREC judged pair relations**:

  | Score used to keep pairs | AUROC for point-estimate correctness |
  | --- | ---: |
  | Deterministic `|Δ|` | **0.74** |
  | Pair entropy | 0.74 (essentially `|Δ|/τ_T`) |
  | MC `|p̂−0.5|` M=8 | **0.62** |
  | Slate entropy | 0.57 |
  | M=2 / 4 / 8 stability AUROC | 0.55 / 0.59 / 0.62 |

  Risk–coverage: at 50% coverage, margin risk **0.108** vs MC **0.164**. Extra MC passes never overtake `|Δ|`. Teacher point estimates are still wrong on 24% of judged pair signs.

- **Why it failed.** Stochastic stability is **worse** than the margin that caused the flips. Filtering by `|Δ|` remains a baseline, not a paper. Do not train RankNet CP-OPD.

Source: canvas `r11-cp-opd-diagnostic`.

---

## R12 — capacity–exposure (CE-OPD)

### R12-A0 (synthetic) — `GO_R12_A0`

- **Gap.** Distillability as a law over student rank `r_S`, teacher rank `r_T`, and on-policy slate count `D_on`.
- **Models / data.** **Synthetic latent-factor retrieval**, true rank 16. Student prefix ranks `{2,4,8}`, teacher prefixes `{2,4,8,16}`. k=32 reverse-KL OPD, 3 seeds. `D_on` = unique student Top-32 query-slates. Held-out 256 queries, binary nDCG vs true top-10. Baseline: shared **1-factor init**.
- **Results at `D_on=1024` (mean ΔnDCG@10 vs 1-factor init).**

  | Teacher | Q vs gold | Δ student-2 | Δ student-4 | Δ student-8 |
  | --- | ---: | ---: | ---: | ---: |
  | T2 | 0.056 | **0.017** (T*) | 0.021 | 0.015 |
  | T4 | 0.123 | 0.015 | **0.074** (T*) | 0.057 |
  | T8 | 0.278 | 0.011 | 0.073 | **0.203** (T*) |
  | T16 (true ranker) | **1.000** | 0.013 | 0.066 | **0.168** |

  `T*(S)` tracks matched student rank (2→4→8). Stronger teacher can transfer **less**. Residual `(I−P)r` does not vanish with more slates (~400 residual² for S=2/T16 after 1024 slates). D_on 64→1024 adds ~+0.05 on S=8 T8, still below T8 vs T16.

- **Why it is not a method.** The cartoon “large student wants T_max” did **not** appear. A1 on real BGE × MiniLM was allowed as the **same diagnostic**, not as a router or projected-KD method.

Source: canvas `r12-capacity-exposure`.

### R12-A1 (real BGE × MiniLM) — `KILL_R12_CAPACITY`

- **Gap.** Does `T*(N_S, D_on)` appear on real models?
- **Models.** Students: BGE-**small** and BGE-**large** (`BAAI/bge-*-en-v1.5`), query-only, frozen docs. Teachers: MiniLM-**L4** and MiniLM-**L6**. (An earlier 54-cell grid with **swapped `τ_S`/`τ_T`** is invalid — uniform student vs delta teacher, all ΔnDCG negative — and is **not** this fork.)
- **Datasets.** MS MARCO, nested `D_on` 2k ⊂ 8k, seeds 13/17/29, equal compute 256×32. 24 cells. Primary metric: official-dev nDCG@10 vs frozen init.
- **Baselines.** Same reverse-KL OPD; compare L4 vs L6 within student; 2k vs 8k exposure; interaction `I_ST`.
- **Results (mean MS MARCO ΔnDCG@10, 3 paired seeds).**

  | Student | L4 @ 2k | L6 @ 2k | L4 @ 8k | L6 @ 8k |
  | --- | ---: | ---: | ---: | ---: |
  | small | +0.0010 | +0.0011 | +0.0025 | +0.0031 |
  | large | −0.0025 | −0.0023 | −0.0016 | −0.0012 |

  Mean `I_ST(2k)=+0.00006`, `I_ST(8k)=−0.00005`, `I_STD=−0.00011`. Signs disagree across seeds; every interaction is `10⁻³` or smaller. Exposure gain E(8k−2k) is a small same-sign bump for both teachers, not a crossover.

- **Why it failed.** Query-only OPD **can follow** MiniLM (`ρ_local>0`, 24/24 valid cells) and does not destroy BGE (`|ΔnDCG|<0.004`). The **capacity-dependent teacher law did not transfer**. Do not launch 54 cells, refresh a shared tower, or hunt another MiniLM-depth ladder for this claim.

Sources: canvases `r12-a1-pipeline-audit`, `ce-opd-claim-freeze`.

---

## R13 — support-coverage OPD (SC-OPD)

### R13-A0 (no training) — `GO_R13_A0`

- **Gap.** Under teacher budget `B_T=K=32`, Top-32 OPD cannot see ranking structure MiniLM puts on BGE Top-256.
- **Models.** `BAAI/bge-base-en-v1.5` × `ms-marco-MiniLM-L-6-v2`. `τ_S=0.0131`, `τ_T=0.674`. Query-only, frozen docs.
- **Datasets.** 2,000 nested **MS MARCO train** queries + 97 TREC DL 19/20. Pool: student Top-256; select K=32; h=8 head. Pool min-max teacher scores. No training. nDCG untested.
- **Baselines.** Top-32; Random-32; ScoreCover; Rank bands; teacher oracle on the M=256 pool.
- **Results (train, n=2000).** Mean pair inversions `I_32=0.115`. Coverage: Top-32 **0.582**, Random **0.788**, SC **0.791**, Rank32 **0.838**, Oracle **1.000** (`η_coverage≈0.50` vs oracle). SC **ties random** on coverage; head anchoring keeps judged-document recall `R⁺` near Top-32 while random collapses it. Median teacher mass outside Top-32 is 0.048 (below a 0.10 bar); mean mass 0.146 (p90=0.459). Teacher argmax is almost always already in the head (`P=0.045` outside). The hole is **ranking structure**, not a missing best document.
- **Why it did not end the program.** Coverage proxy is real; **retrieval was still untested**.

Source: canvas `r13-a0-sc-opd`.

### R13-B1 (training) — `PARK_R13_B1`

- **Gap.** Turn extra ranking constraints into nDCG vs standard Top-32 OPD.
- **Models / protocol.** Same BGE-base × MiniLM-L6, query-only, M=256 K=32 h=8, `D_on=8000`, seeds 13/17/29, 256 reverse-KL steps, equal teacher-call budget.
- **Datasets.** Primary: official MS MARCO passage-dev nDCG@10 vs frozen init student. Confirmatory: TREC DL 19/20. 18 cells.
- **Baselines / arms.** Top32; Random32; ScoreCover32; HeadRandom (Top-8 + random-24); SC (Top-8 + score anchors); RankBands (8 per band).
- **Results (mean ΔnDCG@10 vs init).**

  | Arm | z13 | z17 | z29 | mean MARCO | mean TREC | mean TCP@10 |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: |
  | **Top32** | +0.00327 | +0.00331 | +0.00314 | **+0.00324** | +0.00188 | 0.493 |
  | ScoreCover32 | +0.00391 | +0.00369 | +0.00257 | +0.00339 | +0.00286 | 0.474 |
  | RankBands | +0.00383 | +0.00325 | +0.00236 | +0.00315 | +0.00069 | 0.483 |
  | SC | +0.00391 | +0.00313 | +0.00164 | +0.00290 | +0.00230 | 0.487 |
  | HeadRandom | +0.00332 | +0.00314 | +0.00183 | +0.00276 | +0.00190 | 0.476 |
  | Random32 | −0.00104 | −0.00084 | −0.00181 | **−0.00123** | −0.00012 | 0.467 |

  Mean(SC − Top32) = **−0.00034**; SC wins **1/3** seeds. Seed-13 bootstrap SC vs Top-32 on 6,980 MARCO queries: +0.00064, 95% CI `[−0.00021, +0.00153]`. GO needed mean(SC−Top32)≥0.003, ≥2 seeds +, and SC>HeadRandom.

  Slate mechanism still holds: SC `Y_cross=0.116`, `N_cross-inv=21.9`, stage-0 `R⁺=0.737` vs Top-32 `R⁺=0.791` vs Random `R⁺=0.119`. Broader support is real. It did **not** buy nDCG.

- **Why it failed.** Every non-random arm is ~+0.003 vs init (query-only OPD works). The **selector is not the thing that did it**. Spatial support selection is parked. Do not add Qwen to rescue this pair.

Source: canvas `r13-b1-preregister`.

---

## R14 — forgetting / replay (`KILL_R14`)

- **Gap.** Maybe later Top-32 OPD undoes earlier teacher KL, so near-policy replay would help.
- **Models / data.** BGE-base × MiniLM-L6, Top-32 reverse-KL, query-only, `D_on=8000`, seeds 13/17/29. Four sequential banks × 2000 queries. Drive `OPD/r14/reports/r14_a0_summary.json`.
- **Baselines.** KL on bank i at collect time vs after later fits. Unlock replay if median F-hat ≥ 0.20 (later KL **rises** on earlier banks).
- **Results.** Median F-hat **−0.081** (18 off-diagonal cells). Mean first-fit KL drop `G_i = +0.193`. `ρ_local` fraction = 1.00 on all chunks. Seed-13 bank B0: `1.067 → 0.806 → 0.788 → 0.785 → 0.780` (monotone down). Seeds 17/29 look the same. Per-seed median F-hat: −0.118 / −0.028 / −0.084.
- **Why it failed.** The **opposite** of catastrophic forgetting: later stages keep *lowering* earlier-bank KL. Replay has nothing to preserve. Do not implement replay.

Source: canvas `r14-a0-forgetting`.

---

## R15 — OPERA (teacher-induced query geometry)

### R15-A0 — `KILL_R15_A0`

- **Gap.** MiniLM scores on shared student anchors might induce a query–query geometry that OPD should align (CKA / relation KD).
- **Models.** BGE-base × MiniLM-L6, query-only. Anchors: m=32 **student-only**. Students: init BGE-base + three R13 Top-32 checkpoints (seeds 13/17/29).
- **Datasets.** 512 nested **MS MARCO train** queries. Same `τ`. Drive `OPD/r15/reports/r15_a0.json` · 2026-08-20. B1 not started.
- **Baselines.** Column-shuffle null on signatures; local Jaccard of Top-32 supports; gold Jaccard of qrels; linear CKA(`Z_Q`, row-zscored teacher signatures).
- **Results.**

  | Question | Frozen gate | Observed |
  | --- | --- | --- |
  | Q1 structure | std(`R^T`) ≥ 0.08 | **0.283** vs shuffle 0.179; mean 0.308; 29% vs 1.2% of pairs `>0.5` |
  | Q2 local Jaccard | Spearman ≥ 0.20 | **−0.0002** (supports almost disjoint: union 16,326 / 16,384) |
  | Q2 gold Jaccard | (not a gate) | **0** on 512/512 labeled queries (one unique relevant passage / query) |
  | Q2 probe Jaccard | not the frozen gate | Spearman **0.478** (same score matrix; circular) |
  | Q3 CKA | CKA_post < 0.70, `G_rel`<0.15, KL drop ≥ 0.05 | CKA 0.377→**0.378**, `G_rel=+0.001`, KL **1.024→0.853** |

  Per checkpoint CKA: init 0.377; z13 0.384 (`+0.007`, in-distribution); z17 0.373; z29 0.377.

- **Why it failed.** Registered Q2 fired on a **degenerate metric** (disjoint supports; MS MARCO one-gold). That is not evidence signatures are meaningless, and it is **not** a GO to train four-arm OPERA B1. Reverse-KL is not a relational-geometry method (KL falls, CKA does not move).

Source: canvas `r15-a0-opera`.

### R15-A0b — `KILL_R15_FINAL`

- **Gap.** Do teacher relations survive a new probe set, and do they match reverse-KL **gradient** geometry on each query’s own Top-32?
- **Models / data.** Same 512 queries, init BGE-base. Disjoint student-only probes A=32 / B=128, anchor seed 29, **before** teacher scoring. Drive `OPD/r15/reports/r15_a0b.json`.
- **Baselines.** Column-shuffle on A; Spearman bar 0.20; NNOverlap vs shuffle p95; gradient Gram G (reverse-KL on own Top-32).
- **Results.**

  | Gram | mean | std | P(R>0.5) |
  | --- | ---: | ---: | ---: |
  | `R^A` (32 probes) | 0.362 | 0.290 | 0.367 |
  | `R^A` shuffle | 0.000 | 0.179 | 0.013 |
  | `R^B` (128 probes) | 0.179 | 0.210 | 0.106 |

  Q2a: `ρ(R^A, R^B) = 0.173` (bar 0.20), query-bootstrap 95% CI `[0.093, 0.241]`. NNOverlap@5/10/20 = 0.123 / **0.163** / 0.211 vs shuffle p95 0.013 / 0.024 / 0.045. Q2b: `ρ(R^A, G) = 0.001`; E[G|top]−E[G|bottom] = **+0.0006**, CI includes 0.

- **Why it failed.** Structure is real on a fresh 32-probe set but **weakly reproduces** on 128 held-out probes and has **no relationship** to the gradients that actually update the encoder. Do not implement CKA alignment or OPERA B1. Relation idea closed.

Source: canvas `r15-a0b-crossprobe`.

---

## R16 — Direct-z oracle (`GO_R16_AMORTIZATION`, Case A)

- **Gap.** After R11–R15: does MiniLM Top-32 contain only ~+0.003 nDCG, or ~+0.02 that encoder training fails to extract?
- **Models.** Student retrieval: frozen `BAAI/bge-base-en-v1.5` query encoder + **frozen BGE-base 8.84M document index** (exact inner product, no ANN). Teacher: `cross-encoder/ms-marco-MiniLM-L-6-v2`. **No encoder training.** `K=32`, `τ_S=0.0131`, `τ_T=0.674`. Support `C_0` **not refreshed**.
- **Datasets.** **2,000 official MS MARCO passage-dev** queries (has qrels; seed-13 permutation; not the R13 train 8k). Confirmatory: **TREC DL** all years, n=97. Eval k=256 for nDCG@10.
- **Optimizer.** Sphere-SGD with per-query backtracking, 50 steps, lr=0.05. (A first Adam `lr=0.1` run *raised* KL `1.14→1.37`, collapsed nDCG, and `cos(z,z0)≈0.06`. That run is **invalid** and is not this fork.)
- **Baselines (same queries, same K=32 teacher scores).**

  | System | Teacher at eval? | What it measures |
  | --- | --- | --- |
  | Frozen BGE-base | no | M0 |
  | R13 Top-32 OPD, seeds 13/17/29, re-eval at k=256 | no | current amortized transfer |
  | MiniLM **rerank of `C_0` only** (permute 32 docs; no extra corpus) | yes | in-support teacher ranking |
  | Direct-z then **full-corpus** search | yes | realizable embedding-space ceiling |

  Frozen GO bars: ΔnDCG(`z*`, frozen) ≥ **+0.010** and ΔnDCG(`z*`, mean OPD) ≥ **+0.005**, both query-bootstrap 95% CIs excluding 0.

- **Results — MS MARCO n=2000.**

  | System | nDCG@10 | Δ vs frozen |
  | --- | ---: | ---: |
  | Frozen BGE-base | 0.4038 | 0 |
  | R13 Top-32 OPD mean (0.4063 / 0.4039 / 0.4061) | 0.4054 | +0.0017 |
  | MiniLM rerank of `C_0` | 0.4593 | +0.0556 |
  | **Direct-z** | **0.4575** | **+0.0537** |

  KL `1.141 → 0.020` (drop 1.12). Bootstrap vs frozen mean +0.0537, CI **`[0.043, 0.065]`**. vs OPD mean +0.0521, CI **`[0.042, 0.063]`**. OPD vs frozen CI **`[-0.0026, +0.0060]`** (the +0.002 is **not** reliably above 0 on this 2k slice).

  Trajectory: almost all nDCG is in by step 10 (`0.404 → 0.455`); further KL `0.083 → 0.020` does not move retrieval. `cos(z*, z0)` mean **0.978** (p10=0.960). Gold already in `C_0` for **78.1%** of queries. Recall@10 `0.618 → 0.663`; Recall@100 `0.889 → 0.890`. Promotions per query: 3.02 new docs enter top-10 (0.013 from outside top-256); 18.88 enter top-100 (2.51 from outside top-256).

- **Results — TREC n=97.** Frozen 0.714; OPD 0.716 (`+0.002`); MiniLM rerank 0.742; Direct-z **0.743** (`+0.029`). KL `1.051 → 0.046`. `cos=0.979`.

- **Why this one did not fail.** Unconstrained `z` turns the same 32 MiniLM scores into a full-corpus gain an **order of magnitude** above trained OPD and **saturates** in-support MiniLM rerank. Case A: teacher signal is useful; **amortizing it into shared encoder parameters is the problem.** Direct-z is an oracle, not a paper (TOUR/ReFIT/TTT-Embed). AQR-OPD (inner `z*`, outer `1−cos(f_θ(q), sg(z*))`) is the named next method and is **not implemented**.

Source: canvas `r16-a0-direct-z`; Drive `OPD/r16/reports/r16_a0.json`.

---

## Closed vs open

| Closed on BGE-base × MiniLM-L6 Top-32 | Open |
| --- | --- |
| Another selector, teacher router, replay, MiniLM-depth capacity ladder, RankNet/CP, TU critic, OPERA relation KD | Amortizing Direct-z `z*` into a standalone query encoder, after a novelty search vs TOUR / ReFIT / TTT-Embed |
| Treating `ΔnDCG ≈ +0.001` as a new method | Whether reverse-KL remains the right *outer* loss once `z*` is the target |
| Encoder regression onto **R5** LS `z*` (QUERY_SPECIFIC) | R16’s **reverse-KL** `z*` on Top-32 is a different target and is the one with +0.054 nDCG |

Do not reopen: `KILL_SUBSPACE`, `QUERY_SPECIFIC` as encoder→R5-`z*`, `KILL_TU_OPD`, `KILL_CP_OPD`, `KILL_R12_CAPACITY`, `PARK_R13_B1`, `KILL_R14`, `KILL_R15_FINAL`.
