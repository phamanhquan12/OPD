# On-policy distillation for dense retrieval — proposal ledger

Short record of every proposal that was actually run. Compiled from workspace READMEs and result canvases only. No code in this repository.

**Current fork:** `GO_R16_AMORTIZATION` (Case A). Standard Top-32 reverse-KL on BGE-base × MiniLM-L6 transfers about **+0.003 nDCG@10**. Direct query-embedding refinement on the same MiniLM Top-32 scores reaches about **+0.054**. Selector / critic / capacity / replay / relation methods around that slate did not close the gap. Amortizing those query-wise `z*` into a standalone encoder is the method target; it is **not implemented**, and query-vector refinement itself is occupied (TOUR, ReFIT, TTT-Embed).

Pair used for R12–R16 unless noted: **BGE-base-en-v1.5** student, **MiniLM-L6** teacher, query-only, frozen document index, `K=32`, `τ_S≈0.0131`, `τ_T≈0.674`.

---

## Freshness / candidate-policy OPD

- **Gap.** Broad claim that *fresh* student candidates beat a matched static-diverse policy.
- **Method.** On-policy candidate generation vs a static diverse set; same teacher, top-N retrieval.
- **Result.** Macro `Δ_fresh = +0.00548` nDCG@10, 95% CI `[-0.00340, +0.01499]`, Holm-adjusted `p = 0.7130`.
- **Why it stopped.** Preregistered gate: not supported / inconclusive, not a proof of zero. The open problem moved to *when* teacher knowledge is observable, representable, and reachable.

Source: `research_gaps/README.md`.

---

## Compact FPD / v1–v11 (NFCorpus, SciFact)

- **Gap.** Ordinary KD does not target the served top-10 boundary. Frontier-weighted OPD (FPD) was meant to add a served-prefix residual, gated on teacher validity.
- **Method.** MiniLM student/teacher, frozen docs, on-policy Top-32, train-qrels only. v1 replaced KD with a local hinge and wrote on every query. v2/v3 restored PairMSE. Later v6–v11 mixed PairMSE / MarginMSE with a score-space `σ*` projection and, in v11, skipped uncertified queries (labeled positive not in teacher top-10).
- **Result.** Teacher pair accuracy is **14.1% on NFCorpus** and 69.5% on SciFact in every run. v1 NFCorpus collapsed `0.309 → 0.016`. v2/v3 recovered to `~0.303`, not above MarginMSE `0.310`. v11 certified-only + `σ*` is `0.318 / 0.714` vs initial `0.309 / 0.672`.
- **Why it stopped.** Not method-claim eligible: the MS MARCO MiniLM teacher is inverted on NFCorpus qrels. Loss mixing under that teacher is not a scientific iteration of FPD. SciFact Recall@100 still dropped in the v11 write-up.

Sources: canvases `opd-objective-failure`, `v1-vs-v11-report`, `score-space-fpd`.

---

## V12 — CSR-OPD (cross-slate routability)

- **Gap.** Local teacher absorption may not *transport* to other queries’ slates.
- **Method.** Reverse-KL OPD plus a routability diagnosis (H1 harm, H2 R² of improvement). BGE → MiniLM. Headroom first.
- **Result.** Headroom **PASS** (`ΔnDCG@10 = 0.0971`, CI `[0.0881, 0.1057]`). H1 **PASS** (`p_harm ≈ 0.221`). H2 **INCONCLUSIVE** (`R²_imp,cross = 0.0157 < 0.02`). CSR unlock **false**.
- **Why it stopped.** Transport harm is real at pack level, but the proposed CSR weights are not identified as the thing that predicts who benefits. Do not treat later work as another CSR revision.

Sources: `opera/v12/README.md`, `opera/v13/README.md`.

---

## V13 — SCT-OPD (shared-cone transport)

- **Gap.** Many query-specific CE corrections; a shared retriever should absorb a compact shared geometry.
- **Method.** Each teacher pair `a ≻ b` is a half-space on `z`. Joint low-nuclear-norm `ΔZ` on current-student support, then train the query encoder toward detached targets. No qrels in the first experiments.
- **Result.** Stage A (output-space spectral diagnosis vs ρ): **NOT SUPPORTED** (flat / wrong-sign). Stage B/C locked.
- **Why it stopped.** Shared-cone structure was not there to distill. Do not invent SCT v2 from this. Next was parameter realizability (V14).

Source: `opera/v13/README.md`.

---

## V14 — shared parameter realizability

- **Gap.** H1 cross-slate harm might be *neural realization conflict* (`R_param`), not output-space geometry.
- **Method.** Ridge-least-squares shared parameter update via CG + JVP/VJP on reconstructed V12 H1 episodes. No new OPD training.
- **Result.** Lineage records **`R_param` NULL**.
- **Why it stopped.** Not a method. Did not justify a new training loss.

Source: `opera/v14/README.md`, `opera/v15/README.md`.

---

## V15 — Q-OPD (functional-equivalence / nullspace)

- **Gap.** OPD may realize the right local functional change with the wrong parameter realization (`p = p_eff + p_null`).
- **Method.** Decompose vanilla OPD updates; measure nullspace collateral harm vs ρ. No Q-OPD training until the diagnostic supports it.
- **Result.** **NOT SUPPORTED.**
- **Why it stopped.** The equivalence-class controller was not unlocked.

Sources: `opera/v15/README.md`, `opera/v16/README.md`.

---

## V16 — transport variance decomposition

- **Gap.** Is the ~22% H1 negativity an intrinsic source-update property or interaction noise with probe B?
- **Method.** For each source update, sample probes; estimate ICC of signed transport.
- **Result.** Diagnostic only. R10 canvas records this as **near-zero ICC**: destination effect is not a stable source trait.
- **Why it stopped.** No new method. Harm is not something a source-side critic can own.

Sources: `opera/v16/README.md`, canvas `r10-transfer-utility`.

---

## R1 — teacher relevance compressibility

- **Gap.** How much useful CE relevance is dual-encoder compatible (rank ≤ 384), and how much of that does vanilla OPD amortize?
- **Method.** SVD / CUR-style **optimistic free-DE oracle** on a 512×512 query–doc block. Not claiming CE matrix factorization as an algorithm.
- **Result.** Used as the shared block for R3–R9. Free rank-384 teacher agreement **C ≈ 0.96** (reported on the R3/R4 canvases).
- **Why it stopped.** Audit, not a method. Small `C_384` would have ended OPD chasing; the block instead showed large representable headroom that vanilla OPD does not take.

Source: `opera/r1/README.md`; numbers on canvases `r3-spectral-observability`, `r4-feedback-sufficiency`.

---

## R3 — spectral observability

- **Gap.** Hypothesis: student Top-K hides high student-representable teacher modes; random / stratified probes recover them.
- **Method.** Equal-budget masks `K=64` on the R1 block; SoftImpute rank 384.
- **Result.** Reverse of the prediction. Student Top-K `C_mask = 0.45`; random `−0.27`; stratified `−0.30`. Free SVD at rank 384 is `0.96`. Dominant mode recovery `a₁ ≈ 0.35`.
- **Why it stopped.** Hypothesis not supported. Do not build a sampler from “policy hides high modes.” Remainder: even the best mask plateaus at `C≈0.45` vs free `0.96`.

Source: canvas `r3-spectral-observability`.

---

## R4 — available vs acquired (raise K)

- **Gap.** Maybe vanilla OPD fails because the Top-K budget is too small to identify the teacher.
- **Method.** Vanilla OPD at 1000 steps across `K ∈ {8,…,256}` (also K=32 at 5000 steps). `C` = Top-10 teacher-agreement headroom vs `S_θ0`.
- **Result.** `C_available` rises to **0.82 at K=256**. `C_student ≈ 0` at every K. `A(K) = C_student / C_available ≈ 0`. Longer training does not move `C_student`.
- **Why it stopped.** Availability is not the bottleneck. Acquisition is.

Source: canvas `r4-feedback-sufficiency`.

---

## R5 — frozen-document query oracle

- **Gap.** Is the R4 headroom an optimistic factorization artifact, or is it inside MiniLM’s actual document geometry?
- **Method.** Freeze MiniLM document matrix `V0`; free 384-d vector per query (row-centered teacher scores).
- **Result.** `C_fixed-doc = 0.70`. At K=256, Top-K observations identify essentially that whole target. Vanilla OPD still `C_student ≈ 0`. Geometry gap `0.96−0.70 ≈ 0.25`; amortization gap `0.70−0 ≈ 0.70`.
- **Why it stopped.** Not a failure of the *oracle*. It licensed amortization as the design question, not candidate selection / uncertainty / budget.

Source: canvas `r5-fixed-doc-oracle`.

---

## R6 — free-query reverse-KL

- **Gap.** Split “objective cannot extract ranking” vs “shared encoder cannot produce the z that the objective wants.”
- **Method.** Independent unit `z_i` under V12 reverse-KL (`τ_S=0.020`, `τ_T=0.688`) on frozen θ0 Top-K; forward-KL control.
- **Result.** At K=256: fixed-doc oracle **0.70**, free-z forward-KL **0.51**, free-z reverse-KL **0.31** (10k steps), shared MiniLM encoder **0**.
- **Why it stopped.** Both remaining arrows are broken: reverse-KL leaves ranking on the table relative to the oracle, and the shared encoder acquires none of the reverse-KL-extractable part. Free-z is a diagnostic, not a method (TOUR/ReFIT-adjacent).

Source: canvas `r6-free-query-audit`.

---

## R7 — localization / generalization controls

- **Gap.** The R6 neural zero might be “shared parameters cannot represent per-query z*” or “train/eval split.”
- **Method.** Same 512-query block is held out of `final_train`. Shared MiniLM trained (i) on the 512 queries, (ii) on `final_train`.
- **Result.** On the 512 queries, shared reverse-KL reaches **0.32 ≈ free-z 0.31**. On `final_train` → eval block: reverse-KL **−0.004**, forward-KL **−0.021**. Score regression **destroys** global ranking (`C ≈ −0.36`).
- **Why it stopped.** The 0.31→0 gap was mostly **generalization**, not an inability of shared weights to memorize reverse-KL on those queries. Not a method.

Source: canvas `r7-localization-controls`.

---

## R8 — identifiable subspace (keep z0 in ker)

- **Gap.** Finite-slate least squares has a large nullspace; maybe keep the pretrained query in `ker(X_q)` and only move in the identified subspace.
- **Method.** Closed-form min-norm / min-change in `row(X_q)` vs free-z RKL/FKL and score regression.
- **Result.** **`KILL_SUBSPACE`.** At K=256, min-change from z0 `C=0.343` vs min-norm-from-zero `0.339`. Rewinding unidentified RKL/FKL movement adds only `+0.017 / +0.016`. Rank(`X_q`)=K−1 exactly; unidentified energy of min-change z is tiny at large K.
- **Why it stopped.** The nullspace is real; the proposed *gauge* (retain unidentified z0) does not keep the 0.70 oracle.

Source: canvas `r8-identifiable-subspace`.

---

## R9 — oracle-correction amortizability

- **Gap.** If R5’s `z*` is a reusable function of the query (or of `z0`), a query encoder could regress onto it.
- **Method.** Target = R5 oracle `z*` (θ0 Top-256, obs-centered LS in col(V0)). 4-fold OOF. Linear / MLP on `z0`, MiniLM → `z*`, mean δ.
- **Result.** **`QUERY_SPECIFIC`.** Oracle C **0.70**. OOF MiniLM toward `z*` **−0.07**. OOF linear **−0.03**. In-sample MiniLM only **0.07** (cannot match `||z*||≈85`, `cos(z*,z0)≈0.05`). Mean correction hurts (`C=−0.17`).
- **Why it stopped.** The useful correction is not inferable from text or `z0` on held-out queries. Do not implement encoder→`z*` / ReFIT / TTT-Embed as *this* paper.

Source: canvas `r9-oracle-amortizability`.

---

## R10 — transfer-utility critic (TU-OPD)

- **Gap.** Weight OPD examples by predicted cross-query transfer utility `ρ_ij`.
- **Method.** Single-query virtual AdamW; relational MLP critic; query-disjoint test n=2048 pairs.
- **Result.** **`KILL_TU_OPD`.** Held-out Spearman **0.024** vs GO **0.20**. Harm AUROC **0.55**. Local OPD still succeeds (~90% `ΔL>0`) while signed cross-query `ΔU` is a coin flip of size `~10⁻³`. Inner-val Spearman 0.46 overfits seen probes.
- **Why it stopped.** A relational critic cannot predict who will be helped. Do not implement TU-OPD, LCB probe-bank weighting, or entropy/teachability selectors as that controller.

Source: canvas `r10-transfer-utility`.

---

## R11 — credible-preference OPD (CP-OPD)

- **Gap.** Maybe only *stable* teacher pair preferences should train RankNet / pair filters.
- **Method.** Native dropout M=8 on bge-reranker-v2-m3; MiniLM Top-32; TREC judged pairs with unequal grades.
- **Result.** **`KILL_CP_OPD`.** About 16% of point-estimate edges are Wilson-unresolved (real). But `|p̂−0.5|` AUROC **0.62** vs deterministic `|margin|` **0.74**. Risk–coverage dominated at every operating point.
- **Why it stopped.** Stochastic stability is not a better reliability label than the margin that caused the flips. Do not train RankNet CP-OPD.

Source: canvas `r11-cp-opd-diagnostic`.

---

## R12 — capacity–exposure (CE-OPD)

### R12-A0 (synthetic)

- **Gap.** Distillability as a law over student rank `r_S`, teacher rank `r_T`, and on-policy slate count `D_on`.
- **Method.** Latent-factor retrieval, true rank 16, reverse-KL OPD, 3 seeds. Diagnostic, not a router.
- **Result.** **`GO_R12_A0`**, narrower than the cartoon. `T*(S)` tracks matched student rank (2→4→8). Stronger teacher can transfer *less* (`S=8`: T16 `ΔnDCG 0.168` < T8 `0.203`). Residual does not vanish with more slates.
- **Why it stopped.** Allowed a real BGE × MiniLM A1 as the *same diagnostic*, not as a method.

Source: canvas `r12-capacity-exposure`.

### R12-A1 (BGE × MiniLM)

- **Gap.** Does `T*(N_S, D_on)` appear on real models (small/large × L4/L6 × 2k/8k)?
- **Method.** Query-only reverse-KL, 24 cells, 3 seeds, equal compute. (An earlier 54-cell grid with **swapped τ** was invalid and is not this fork.)
- **Result.** **`KILL_R12_CAPACITY`.** Pipeline valid (24/24, `ρ_local` majority). Interaction `I_ST ≈ 10⁻⁴`. Small student `ΔnDCG ≈ +0.001…+0.003`; large slightly negative. L6 does not beat L4 in a capacity-dependent way.
- **Why it stopped.** Query-only OPD *works* as a tiny gain; matched-capacity teacher choice does not. Do not launch 54 cells, refresh a shared tower, or hunt another MiniLM-depth ladder for this claim.

Sources: canvases `r12-a1-pipeline-audit`, `ce-opd-claim-freeze`.

---

## R13 — support-coverage OPD (SC-OPD)

### R13-A0 (no training)

- **Gap.** Top-32 cannot see ranking structure MiniLM puts on BGE Top-256. Select K=32 with student-only coverage.
- **Method.** M=256, K=32, h=8; coverage / inversions vs Top-32, random, rank bands, teacher oracle.
- **Result.** **`GO_R13_A0`.** Mean inversions `I_32 = 0.115`. Coverage SC **0.791** vs Top-32 **0.582** vs oracle **1.0** (`η≈0.50`). SC ties random on coverage; rank bands higher (0.838). Head anchoring keeps judged recall near Top-32; random collapses it.
- **Why it did not end the program.** Coverage proxy is real; **nDCG still untested**.

Source: canvas `r13-a0-sc-opd`.

### R13-B1 (training)

- **Gap.** Turn extra ranking constraints into retrieval vs standard Top-32 OPD.
- **Method.** Six arms, 3 seeds, D_on=8000, query-only reverse-KL, equal K=32 teacher calls.
- **Result.** **`PARK_R13_B1`.** Mean `ΔnDCG@10` vs init: Top-32 **+0.00324**, ScoreCover **+0.00339**, SC **+0.00290**, Random32 **−0.00123**. Mean(SC − Top-32) **−0.00034**; SC wins 1/3 seeds. GO needed +0.003 and two seeds.
- **Why it stopped.** Spatial support selection is done. Top-32 ≈ ScoreCover ≈ SC ≈ RankBands. Do not add Qwen to rescue this pair.

Source: canvas `r13-b1-preregister`.

---

## R14 — forgetting / replay

- **Gap.** Maybe later Top-32 OPD undoes earlier teacher KL, so replay would help.
- **Method.** Four sequential banks × 2000 queries, 3 seeds; measure F-hat (later KL rise on earlier banks).
- **Result.** **`KILL_R14`.** Median F-hat **−0.081** (need ≥0.20 to unlock replay). Mean first-fit KL drop `G_i = +0.193`. After a bank is fitted, later stages **keep lowering** its KL (e.g. seed-13 B0: 1.067 → 0.806 → 0.780).
- **Why it stopped.** The opposite of catastrophic forgetting. Cached near-policy replay has nothing to preserve. Do not implement replay.

Source: canvas `r14-a0-forgetting`.

---

## R15 — OPERA (teacher-induced query geometry)

### R15-A0

- **Gap.** MiniLM scores on shared student anchors might induce a query–query geometry that OPD should align (CKA / relation KD).
- **Method.** 512 nested train queries, m=32 student-only anchors; R13 Top-32 students; Q1 structure, Q2 meaning vs Jaccard, Q3 CKA gap.
- **Result.** **`KILL_R15_A0`.** Q1 passes: `std(R^T)=0.283` vs shuffle 0.179; 29% vs 1.2% of pairs `>0.5`. Q3: CKA 0.377→0.378 while KL 1.024→0.853 (`G_rel≈+0.001`). Q2 Spearman vs local/gold Jaccard **0**.
- **Why it stopped.** Registered Q2 fired on a **degenerate metric**: supports almost disjoint (union 16326/16384); gold Jaccard identically 0 (one MS MARCO passage per query). Not evidence that signatures are meaningless; also not a GO to train OPERA B1.

Source: canvas `r15-a0-opera`.

### R15-A0b (prospective Q2)

- **Gap.** Do teacher relations survive a new probe set, and do they match reverse-KL gradient geometry on each query’s own Top-32?
- **Method.** Same 512 queries; disjoint A=32 / B=128; student-only picks before teacher scoring.
- **Result.** **`KILL_R15_FINAL`.** Q1 still holds on A (`std 0.290` vs shuffle 0.179). Q2a `ρ(R^A, R^B) = 0.173` (bar 0.20), CI `[0.093, 0.241]`. NNOverlap@10 0.163 vs shuffle p95 0.024 (beats shuffle, not enough). Q2b `ρ(R^A, G) = 0.001`; top−bottom gradient cosine **+0.0006**, CI includes 0.
- **Why it stopped.** Structure does not reliably cross probes and does not drive student updates. Do not implement CKA alignment or four-arm OPERA B1. Relation idea closed.

Source: canvas `r15-a0b-crossprobe`.

---

## R16 — Direct-z oracle (embedding-space ceiling)

- **Gap.** After R11–R15, unknown whether MiniLM Top-32 contains only ~+0.003 nDCG or contains much more that encoder training fails to extract.
- **Method.** No encoder training. Frozen BGE docs/index. One Top-32 `C_0`. Optimize each query vector on the unit sphere with reverse-KL (`sphere-SGD` + backtracking; 50 steps). Then full-corpus retrieve with `z*`. Compare frozen BGE, R13 Top-32 OPD (3 seeds), MiniLM rerank of `C_0`, and Direct-z. Held-out **2,000 official MS MARCO passage-dev** queries + TREC DL. (Adam `lr=0.1` first run *raised* KL and is **invalid**, not this fork.)
- **Result.** **`GO_R16_AMORTIZATION`, Case A.**

  | System | Teacher at eval? | MS MARCO nDCG@10 | Δ vs frozen |
  | --- | --- | ---: | ---: |
  | Frozen BGE-base | no | 0.404 | 0 |
  | R13 Top-32 OPD (mean 3 seeds) | no | 0.405 | +0.002 |
  | MiniLM rerank of `C_0` | yes | 0.459 | +0.056 |
  | Direct-z then full-corpus search | yes | 0.457 | **+0.054** |

  KL `1.141 → 0.020`. Bootstrap vs frozen `[0.043, 0.065]`; vs OPD `[0.042, 0.063]`. TREC: frozen 0.714 → Direct-z 0.743 (rerank 0.742). `cos(z*, z_0) = 0.978`. Gold already in `C_0` for 78% of MARCO queries. Almost all nDCG appears by step 10.

- **Why this one did not fail.** Unconstrained `z` turns the same 32 MiniLM scores into a full-corpus gain an order of magnitude above trained OPD, and it saturates in-support MiniLM rerank. That localizes the bottleneck: **teacher signal is useful; amortizing it into shared encoder parameters is the problem.**

- **What not to claim.** Direct-z is an oracle, not a contribution (TOUR / ReFIT / TTT-Embed). AQR-OPD (inner `z*`, outer `1−cos(f_θ(q), sg(z*))`) is the named next method and is **not in this repo**.

Source: canvas `r16-a0-direct-z`; Drive `OPD/r16/reports/r16_a0.json`.

---

## Closed vs open

| Closed on BGE × MiniLM Top-32 | Open |
| --- | --- |
| Another selector, teacher router, replay, capacity ladder, RankNet/CP, TU critic, OPERA relation KD | Amortizing Direct-z `z*` into a standalone query encoder, after a novelty search vs TOUR/ReFIT/TTT-Embed |
| Treating `ΔnDCG ≈ +0.001` as a new method | Whether reverse-KL remains the right *outer* loss once `z*` is the target |

Do not reopen: `KILL_SUBSPACE`, `QUERY_SPECIFIC` as encoder→R5-`z*`, `KILL_TU_OPD`, `KILL_CP_OPD`, `KILL_R12_CAPACITY`, `PARK_R13_B1`, `KILL_R14`, `KILL_R15_FINAL`.
