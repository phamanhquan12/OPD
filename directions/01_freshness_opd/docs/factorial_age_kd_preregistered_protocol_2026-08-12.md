# Candidate-OPD decisive retest study: preregistered protocol

**Status:** protocol draft frozen before any run in this experiment family.
**Recorded:** 2026-08-12 (session `019ff2f4` follow-up).
**Family id:** `factorial_age_x_kd_20260812` — a new experiment family, explicitly exploratory/development for the dev split and confirmatory only for the within-train shadow holdout declared below. It is **not** a reopening of the frozen shadow protocol; the frozen shadow checkpoints and the official NFCorpus test remain untouched and locked.

## 1. Motivation and scope

The prior candidate-freshness primary hypothesis was rejected on the repaired NFCorpus development split, and the narrow shadow H2 (Fresh-current KD vs. Dynamic-noKD on Recall@100) was supported on a held-out 512-query train slice. The conclusion (`candidate_opd_research_conclusion_2026-08-12.md`, §7) names the decisive next step:

> Run a new preregistered, independently trained multi-corpus candidate-age × teacher-feedback factorial: static, lagged, and current candidates crossed with KD and no-KD. ... followed by support/exploration and ANN/index-lag experiments.

This protocol implements exactly that program within the resource envelope available in this environment (CPU, frozen MiniLM student/teacher, two small BEIR corpora). Three studies are preregistered here in dependency order:

- **Study F** — candidate-age × KD factorial, independent retraining, multi-corpus (NFCorpus + SciFact).
- **Study S** — support/exploration ablation crossing current-only candidates with lexical, past-policy, and uniform sources.
- **Study A** — serving/index-lag study: audited ANN candidate retrieval and a checkpoint-age dose-response.

### 1.1 Scope limits fixed in advance

- **Corpus scope.** Only BEIR NFCorpus and SciFact are used. MS MARCO and other large corpora are out of scope (CPU-only torch, no production ANN library). The "multi-corpus" estimand is therefore the fixed 2-corpus macro; broader generalization is explicitly **untested**.
- **Encoder regime.** Query-only low-rank residual adapter (rank 16) over a frozen MiniLM document tower; document embeddings are computed once. This is the protocol's P1/S2 query-only regime. A trainable document encoder (true document-index lag, L4) is **out of scope** for Study A; instead Study A tests checkpoint-age (query-side index age) and ANN retrieval, which are the feasible serving proxies under the frozen-doc regime and are labeled as such.
- **Evaluation split.** The primary development endpoint is the public `dev` split (already inspected in the prior program → exploratory/development). The official `test` split is **never loaded**. A new within-train shadow holdout (`shadow2`, slice `[1024:1536]` of the frozen train permutation), previously unevaluated, is the only confirmatory endpoint of this family.
- **No claim upgrading.** Per the conclusion's interpretation constraints, no result here will be described as the first on-policy retriever. A passing freshness contrast references only static-diverse KD with matched teacher budget.

## 2. Shared compute and model regime (all studies)

Inherited directly from the prior train-only calibration so that the factorial is interpretable:

- student: `sentence-transformers/all-MiniLM-L6-v2` (frozen doc tower), query-side rank-16 residual adapter (zero-init up-projection ⇒ θ₀ ≈ base query);
- teacher: `cross-encoder/ms-marco-MiniLM-L-6-v2` (frozen), deterministic, scores only;
- optimizer AdamW, lr `1e-3`, weight decay `1e-4`, batch 16;
- supervised weight `0.1`, trust weight `1.0`, KD weight `1.0`, student temperature `0.05`, teacher temperature `1.0`;
- epochs `3`, fixed shared epoch (per-arm early stopping disabled);
- candidate depth `K = 16`, served cutoff `N = 10`, supervised negatives `8`, static pool width `128`;
- matched seeds `(13, 17, 23, 29, 31)`, selection seed `20260812`;
- device `cpu` (this environment's torch build is CPU-only). Training math is float32 and identical to the GPU run; only wall-clock differs. Device is part of the run manifest.
- exact search over the full corpus for candidate retrieval and evaluation (Study A excepted, where ANN retrieval is the treatment).
- teacher logical budget: K candidate pairs per query per update for every KD arm; the controlled run disables cross-round teacher-score caching so static/lagged arms cannot gain extra training from lower teacher cost. Budget mismatch > 0.5% invalidates the matched comparison.

## 3. Study F — candidate-age × KD factorial

### 3.1 Arms (6 factorial cells + 1 reference)

| Arm name | Candidate age | KD | Protocol analogue |
|---|---|---|---|
| `baseline` | — (untouched θ₀) | — | A0 |
| `dynamic_nokd` | current | no | A1 (current × no-KD) |
| `fresh_current_kd` | current | yes | A4 (current × KD) |
| `static_diverse_nokd` | static-diverse | no | A3 × no-KD (new) |
| `static_diverse_kd` | static-diverse | yes | A3 |
| `lagged_nokd` | lagged (Δ = 1 epoch) | no | A5 × no-KD (new) |
| `lagged_kd` | lagged (Δ = 1 epoch) | yes | A5 (new) |

`baseline` is the utility reference (no updates). The six factorial arms share identical supervised loss, candidate count, query order, optimizer, seeds, sequence lengths, and number of updates; KD arms additionally share identical teacher-call count.

### 3.2 Lagged arm definition

`lagged_*` retrieves candidates with a *lagged* adapter snapshot aged by exactly one epoch (Δ = one collection/training round, per protocol §A5/P1). At epoch 1 the lagged adapter is θ₀ (zero up-projection ⇒ identity ⇒ base dense ranking). At the end of each epoch the live adapter's state is copied into the lagged adapter, so epoch `e>1` retrieves with θ at the end of epoch `e−1`. The live adapter receives the gradient update; the lagged adapter is read-only for retrieval. This makes checkpoint lag exactly one epoch without per-update retrieval.

### 3.3 Estimands

`Q(A)` = retrieval metric averaged over matched seeds on the chosen split.

- **Primary (retest the rejected freshness claim):**
  `Δ_fresh = Q(current_kd) − Q(static_diverse_kd)` on nDCG@10, dev.
- **Teacher contribution:** `Δ_teacher = Q(current_kd) − Q(current_nokd)`.
- **Lag vs. fresh:** `Δ_lag = Q(current_kd) − Q(lagged_kd)`.
- **Factorial effects:** main effect of KD `M_kd = mean_age(Q(.kd) − Q(.nokd))`; main effect of age via pairwise current-vs-static and current-vs-lagged; interaction `current:kd`.
- **Utility guard:** `current_kd − baseline` noninferiority on nDCG@10 and Recall@100 (one-sided 95% LCB > −0.005).
- **Multi-corpus macro:** the fixed 2-corpus macro effect, computed by macro-averaging per-corpus crossed bootstrap draws (§7.1). Both per-corpus and macro are reported; per-corpus claims use Holm within corpus.

### 3.4 Gate F (confirmatory, on `shadow2`)

Advance the candidate-age effect as supported only if, on `shadow2`:
1. `Δ_fresh` ≥ +0.005 nDCG@10;
2. the crossed paired 95% CI for `Δ_fresh` excludes 0;
3. ≥ 4/5 seeds positive for `Δ_fresh`;
4. `current_kd` noninferior to `baseline` (one-sided 95% LCB > −0.005) on nDCG@10 and Recall@100;
5. logical teacher budgets for the three KD arms differ by < 0.5%;
6. exact-search/provenance/leakage invariants pass; no NaN/Inf.
The dev-split analysis is exploratory and cannot by itself confirm; `shadow2` is the single confirmatory decision of this family.

### 3.5 Falsification outcomes (fixed in advance)

| Observation | Required conclusion |
|---|---|
| `current_kd` does not beat `static_diverse_kd` on `shadow2` | Candidate freshness not supported by this retest. |
| `current_kd ≈ current_nokd` (95% CI within ±0.003) | Teacher KD unnecessary within the margin; dynamic mining explains it. |
| `current_kd ≈ lagged_kd` (95% CI within ±0.003) | Per-epoch freshness unnecessary; checkpoint refresh suffices. |
| `static_diverse_kd ≈ current_kd` after equalizing unique-pair diversity | Mechanism is exposure diversity, not provenance. |
| Effect on dev but not on `shadow2` | In-domain dev overfit; no confirmatory claim. |

## 4. Study S — support/exploration ablation

Run only after Study F (per protocol §13). Tests whether exploration mitigates support censoring. All arms use KD and `K = 16`, current candidates plus a controlled exploration source:

| Arm | Blend (K=16) | Source labels |
|---|---|---|
| `fresh_current_kd` | 16 current | current (reference) |
| `current_lexical_kd` | 12 current + 4 lexical | current, lexical |
| `current_past_kd` | 12 current + 4 past-policy (θ₀ dense) | current, past |
| `current_random_kd` | 12 current + 4 uniform | current, random |
| `mixed_full_kd` | 8 current + 4 lexical + 2 past + 2 random | current, lexical, past, random |

(`mixed_full_kd` is the protocol-A6 blend; the historical `mixed_candidate_opd` arm from the prior pilot used a current/lexical/score-stratified/random blend and is not reused in Study S.)

Diagnostics fixed in advance: natural judged-positive discovery rate, mean judged candidate coverage (labeled a support diagnostic, not true recall under incomplete qrels), source-wise candidate contribution, teacher-score entropy, teacher–student disagreement, and served retrieval quality (nDCG@10, Recall@100).

Estimand (support): `Δ_support = Q(arm_with_exploration) − Q(fresh_current_kd)`. Decision is **descriptive**: an improvement in positive discovery that does not improve (or degrades) retrieval is reported as support–quality trade-off, not a win.

## 5. Study A — serving/index-lag study

### 5.1 ANN substudy (audited)

Train `fresh_current_kd` and evaluate retrieval under (i) exact and (ii) IVF-ANN candidate retrieval at prespecified `(nlist, nprobe)`. ANN recall@100 is measured against exact search on a fixed training-query probe set. Estimand `Δ_ann = Q(ANN-served) − Q(exact-served)`. Per the protocol's falsification map, gains that vanish under ANN cannot be claimed at production scale.

### 5.2 Checkpoint-age dose-response (query-side index-age proxy)

Because the document encoder is frozen, document-index age is not manipulable; instead we sweep candidate-generation checkpoint age Δ ∈ {0, 1, 2, 3} epochs on the KD arm (Δ=0 ⇒ current; Δ=3 ⇒ retrieves from θ₀ throughout, i.e. effectively static-top). Arm `lagged_kd` already provides Δ=1. This is explicitly labeled checkpoint-age (not document-index-age). Estimand: monotone dose-response of nDCG@10 vs. Δ; claim a lag effect only if Δ=0 beats Δ=1 by ≥ +0.003 with 95% CI > 0 (Gate L analog), and Δ=3 (≈ static) is the worst.

## 6. Data construction and locked artifacts

- NFCorpus and SciFact are downloaded in BEIR layout under `data/`. Only `train` and `dev` qrels are opened; `test` is never read.
- Frozen immutable caches (embeddings, static dense + lexical rankings, teacher scores) are built once per corpus and SHA-256 recorded. NFCorpus reuses the prior frozen embedding/ranking/teacher caches where hash-identical (student doc tower unchanged).
- New artifact roots: `artifacts/factorial_<corpus>_20260812/` (Study F), `.../support_...` (Study S), `.../ann_...` (Study A). The prior shadow/repair artifacts are never overwritten.
- New teacher cache-misses for new arms are appended to a *copy* of the frozen teacher cache placed under each new artifact root, so the frozen cache file is not mutated.
- A locked run manifest (§3 of the original protocol) is written before each run with all fields hashed (checkpoints, model trees, corpus order, qrels, caches, split IDs, config, code, device, software versions, repository state).

## 7. Statistical analysis

### 7.1 Crossed paired bootstrap with fixed-corpus macro

For a contrast and corpus, construct the matched seed × shared-query matrix of paired arm differences. Resample seeds and query IDs independently with replacement (Cartesian-product mean) over `R = 50,000` replicates (dev uses `R = 10,000` for the exploratory look; `shadow2` confirmatory uses `R = 50,000`). Report mean, 95% CI, one-sided lower bound, per-seed effects, standardized effect.

For the 2-corpus macro: on each bootstrap draw, compute the per-corpus effect and average the two; the macro CI is the quantiles of the draw-wise macro average. This treats the 2-corpus suite as fixed (per protocol §9.4 analog).

### 7.2 Multiplicity and noninferiority

- `Δ_fresh` is the single primary superiority contrast at α = 0.05 (one-sided lower bound for noninferiority; two-sided for superiority).
- Holm correction across the family {`Δ_fresh`, `Δ_teacher`, `Δ_lag`} for nDCG@10 and, separately, Recall@100.
- Noninferiority uses the one-sided 95% LCB > −0.005; the lower bound, not the point estimate, must clear the margin.
- Per-corpus significance claims use Holm within corpus; the macro is primary for the multi-corpus statement.

### 7.3 Power note

P1/`shadow2` variance from this run is reported; S2/C3-scale power is not asserted. The +0.005 minimum effect is fixed a priori and not re-derived from observed effects.

## 8. Futility and safety stopping

Stop a stage immediately for: NaN/Inf loss or embeddings; candidate/index corruption; teacher-budget mismatch > 0.5%; accidental use of `test` queries/qrels; > 10% relative validation degradation across two consecutive prespecified checks. No early stopping for efficacy on `shadow2`; it is evaluated once at the end.

## 9. Integrity rules inherited from the original protocol

Freeze and hash the teacher before candidate construction; never generate or score training artifacts for evaluation queries; tune nothing on dev for the confirmatory decision (all hyperparameters are fixed from the prior train-only calibration); keep all BEIR `test` locked; deduplicate train queries against dev/test queries and report removals; persist candidate provenance and all model/index versions before the associated update; report failed runs and exclusions. The earlier discarded test-qrels parsing incident is not repeated: the dataset loader for this family opens only `train` and `dev`.