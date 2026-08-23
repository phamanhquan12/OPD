# Candidate-OPD: preregistered experimental protocol

**Status:** protocol draft to be frozen before confirmatory runs  
**Target:** dense dual-encoder retrieval returning a top-\(N\) document slate  
**Primary question:** under matched teacher and student compute, does distillation on candidates produced by the current student improve retrieval more than distillation on an equally large, equally diverse pool produced by the initial student?

This protocol separates candidate-policy freshness, dynamic negative mining, teacher feedback, and exploratory support. It starts with an exact-search pilot and advances to full MS MARCO and locked BEIR evaluation only after explicit stage gates are passed.

**Notation bridge:** the protocol's treatment-candidate count \(B\) is the theory note's candidate depth \(K\), so \(B=K\). The served retrieval cutoff is \(N\). Primary runs require \(K>N\) (the NFCorpus pilot uses \(K=16,N=10\); the default scaled run uses \(K=32,N=10\)). A judged positive injected only for supervised learning is outside the treatment set \(C\), is not part of the teacher/student distributions normalized on \(C\), and does not change \(K\).

## 1. Claims and causal estimands

Let \(Q(A)\) be a retrieval-quality metric for treatment arm \(A\), evaluated on the same queries and averaged over matched training seeds.

### 1.1 Primary estimand: candidate freshness

\[
\Delta_{\mathrm{fresh}}
=Q(\text{Fresh-current KD})
-Q(\text{Static-diverse KD}).
\]

The two arms use the same frozen teacher, student initialization, supervised and KD losses, candidate count, teacher-score budget, optimizer, training queries, and number of student updates. They differ in whether candidate documents come from the current student or a pool frozen before training.

### 1.2 Secondary estimand: teacher contribution

\[
\Delta_{\mathrm{teacher}}
=Q(\text{Fresh-current KD})
-Q(\text{Dynamic-noKD}).
\]

This contrast tests whether any improvement comes from teacher feedback rather than current-student hard-negative mining alone.

### 1.3 Secondary estimand: exploratory support

\[
\Delta_{\mathrm{explore}}
=Q(\text{Mixed Candidate-OPD})
-Q(\text{Fresh-current KD}).
\]

This contrast tests whether a logged mixture of current-policy and exploratory candidates mitigates support censoring.

### 1.4 Interpretation constraints

- Beating a fixed top-\(B\) pool but not the static-diverse pool is evidence for candidate diversity, not candidate freshness.
- Matching Dynamic-noKD does not establish a distillation benefit.
- Matching lagged KD does not establish that low policy lag is necessary.
- If only the mixed arm succeeds, the contribution is support-aware mixed-policy training, not pure candidate-on-policy training.
- No result will be described as the first on-policy retriever. The intended contribution is a controlled test of candidate provenance, support, and lag.

## 2. Experimental stages

| Stage | Data and search regime | Purpose | Training seeds |
|---|---|---|---:|
| E0: engineering | 10,000 passages and 2,000 train queries | Verify provenance, versioning, budgets, and exact-search correctness; no scientific claims | 1-2 |
| P1: exact-search pilot | 250,000 MS MARCO passages; 20,000 train, 2,000 validation, and 2,000 locked internal-test queries | Isolate candidate provenance with frozen document embeddings | 5 matched |
| S2: full-corpus screening | Full 8.8M-passage MS MARCO corpus; 100,000 train queries | Test whether the effect survives ANN retrieval and realistic corpus size | 3 matched |
| C3: MS MARCO confirmation | Full training set, if S2 passes | Confirm on official MS MARCO dev and TREC DL 2019/2020 | 3 matched |
| L4: index-lag study | Full corpus with both encoders trainable | Compare current and deliberately stale document indexes | 3 matched |
| O5: locked transfer | Predeclared BEIR suite | One-shot out-of-domain confirmation with no tuning | Same 3 checkpoints |

The internal pilot is a resource decision, not confirmatory evidence. Official MS MARCO dev, TREC DL, and BEIR remain locked until their designated stages.

## 3. Locked run manifest

Before P1 begins, record and hash the following in a machine-readable manifest:

- student checkpoint, tokenizer, pooling, similarity function, and embedding dimension;
- frozen cross-encoder teacher checkpoint and tokenizer;
- exact source revision or model artifact hashes;
- maximum query and document lengths;
- preprocessing and document chunking;
- training, validation, and internal-test query IDs;
- corpus document IDs and corpus-construction seed;
- candidate budgets and source mixture;
- optimizer, learning rate, schedule, batch size, gradient accumulation, and number of updates;
- supervised/KD loss weights and temperatures;
- random seeds;
- exact-search or ANN implementation and settings;
- teacher, student, and indexing hardware;
- software environment and repository commit.

No manifest field may be changed after examining locked-test results. A change creates a new experiment family and requires new locked evaluation data or an explicit exploratory label.

## 4. Data construction

### 4.1 Pilot

Construct P1 only from MS MARCO training queries. Query splits must be disjoint and determined by a fixed hash or seed before training. Normalize and deduplicate query text across train, validation, and internal test.

The 250,000-passage pilot corpus may include all judged positives needed for the selected queries plus deterministically sampled distractors. Because positive inclusion uses qrels, P1 is explicitly non-confirmatory. The same corpus is used for every arm.

### 4.2 Full-corpus stages

- Use the official MS MARCO passage corpus without label-dependent document filtering.
- Use only training qrels for optimization and support injection.
- Use internal validation for hyperparameters and early stopping.
- Evaluate official dev and TREC DL only after the model and analysis code are frozen.
- Evaluate BEIR once, after all choices are fixed from MS MARCO validation and confirmation.

### 4.3 Default model regime

P1 and S2 update only the query encoder. The document encoder is frozen and document vectors are computed once. This makes candidate freshness identifiable without document-index drift. Both encoders become trainable only in L4.

The primary teacher must be an open, deterministic cross-encoder with documented training provenance. A black-box LLM teacher may be studied secondarily but cannot provide the primary result because its training-data overlap and output stability are not auditable.

## 5. Treatment arms

All KD arms use the same teacher, student initialization, query order, supervised loss, KD loss, candidate count, sequence lengths, optimizer, and number of student updates.

### A0. Supervised-static

Judged-positive contrastive learning with a conventional fixed negative pool and no teacher loss. This is a low-cost reference, not a compute-matched KD comparison.

### A1. Dynamic-noKD

Candidates are retrieved by the current student immediately before use, but the teacher loss is zero. They enter the supervised contrastive loss as negatives under exactly the same selection and weighting rule used in A4. Thus A4 versus A1 changes only the presence of teacher-distribution KD on the same current-candidate mechanism. Student-side compute is matched to A4; teacher compute is reported separately.

### A2. Static-top KD

Retrieve the top \(B\) documents with the initial student \(\theta_0\) before training. Reuse the same set throughout training. This is the weak static baseline.

### A3. Static-diverse KD

Before training, retrieve a larger top-\(L\) pool with \(\theta_0\). Fix \(L=B V\) in the run manifest, where \(V\) is the predeclared maximum number of training visits per query; if the retrieval implementation draws multiple fixed sources, each source width must be at least \(L\). Reveal the prespecified size-\(B\) block for each visit, wrapping only if a separately declared ablation has more than \(V\) visits. \(L\) cannot depend on realized A4 diversity. Candidate IDs are immutable after training begins. This is the primary off-policy control.

### A4. Fresh-current KD

Retrieve candidates with the current query encoder \(\theta_t\) immediately before the corresponding gradient update. Each candidate set is consumed once and is not replayed. With frozen document embeddings and exact search, both checkpoint and index lag are zero.

### A5. Lagged KD

Retrieve with a previous checkpoint \(\theta_{t-\Delta}\). In P1, \(\Delta\) is one collection/training round. In L4, test prespecified ages of 100 steps, 1,000 steps, one epoch, and multiple epochs.

### A6. Mixed Candidate-OPD

Use \(B=32\) treatment candidates by default:

- 16 from the current student;
- 8 from BM25 or another fixed lexical retriever;
- 4 from \(\theta_0\) or a logged past-policy checkpoint;
- 4 from deterministic uniform-corpus sampling.

Every document records its source and, where available, sampling probability. Duplicates are removed and refilled from the same source. The on-policy fraction is reported as 0.5, not 1.0.

### A7. Optional upper bounds and external baselines

- strong dense or late-interaction retriever supplies candidates, with the same cross-encoder scoring them;
- Margin-MSE/TAS-B static KD;
- ANCE/ADORE-style dynamic negatives without teacher-distribution KD;
- PairDistill- or CL-DRD-style checkpoint refresh;
- CoRR-style adaptive sampling and sampled-KL training, if transferable to text retrieval.

External implementations are reported for ecological validity. The causal result rests on A3-A6 because architecture and compute can be matched exactly there.

## 6. Candidate and loss protocol

### 6.1 Candidate timing

- In A4 and the current component of A6, generate each candidate set after loading the exact checkpoint logged for that update.
- Perform the gradient update only after candidate IDs and teacher scores are persisted.
- Do not reuse strict-arm candidate sets after an update.
- In A2 and A3, checksum all candidate IDs before training.
- Log query ID, candidate ID, source, rank, student score, student checkpoint, document-encoder checkpoint, index version, and teacher score.

### 6.2 Positive support

Each arm receives the same judged-positive support. If a positive is naturally retrieved, record it as discovered. Otherwise, it may be injected identically into every arm as a separate supervised item. Forced positives:

- do not count toward the \(B\) treatment candidates;
- do not count as on-policy;
- do not count toward positive-discovery rate;
- receive identical loss treatment in every arm.
- remain outside the KD candidate set \(C\) and its normalizing denominator.

### 6.3 Primary training loss

Use one common loss across all KD arms:

\[
\mathcal L
=\lambda_{\mathrm{sup}}\mathcal L_{\mathrm{sup}}
+\lambda_{\mathrm{KD}}
D_{\mathrm{KL}}\!\left(p_T(\cdot\mid q,C)\,\|\,p_\theta(\cdot\mid q,C)\right).
\]

Teacher and student distributions are normalized over the same scored candidate set. Temperatures and loss weights are selected only on validation data and then frozen.

Do not give the proposed arm cutoff weighting, uncertainty gating, a different divergence, geometry alignment, or selective teacher calls in the primary comparison. Those are follow-up factorial ablations after a candidate-provenance effect is established.

### 6.4 Stochastic sampling

P1 may compare deterministic top-\(B\) retrieval against full-pilot-corpus Plackett-Luce or Gumbel sampling. At full scale, sampling within ANN top-\(L\) must be labeled a truncated policy; it is not a normalized whole-corpus policy.

## 7. Compute matching

### 7.1 Iso-supervision comparison

For A2-A6, match exactly:

- number of teacher-scored query-document slots;
- padded teacher input lengths or estimated teacher FLOPs;
- number of student updates;
- candidate rows per update;
- query and document truncation lengths;
- batch size and gradient accumulation;
- optimizer and schedule;
- training query order;
- matched initialization seeds.

The controlled run disables cross-round teacher-score caching, or charges every cache hit against the logical teacher budget, so static arms cannot gain extra training from lower teacher cost. Report both total scored slots and unique query-document pairs.

Budget mismatch above 0.5% invalidates the matched comparison.

### 7.2 Iso-total-cost comparison

Separately include all costs:

- teacher inference;
- student training;
- candidate retrieval;
- document re-encoding;
- index construction and refresh;
- cache operations;
- accelerator-hours and wall-clock time.

Evaluate quality at 1.0x, 1.25x, and 1.5x the total cost of A3. A practical Candidate-OPD result must be non-dominated at at least one cost checkpoint.

### 7.3 Query-only stage

In P1 and S2, frozen document embeddings eliminate re-encoding and index-refresh differences. Exact retrieval is used in P1. In S2, every arm uses the same ANN implementation and search parameters, and ANN recall is measured against exact search on a fixed training-query probe set.

## 8. Outcomes

### 8.1 Primary endpoints

- P1, S2, and C3 MS MARCO: MRR@10.
- TREC DL 2019/2020: nDCG@10.
- O5 BEIR: macro-average nDCG@10 over the preregistered dataset set.

### 8.2 Secondary retrieval endpoints

- Recall@1, Recall@5, Recall@10, and Recall@100;
- task-specific Success@\(N\);
- BEIR macro Recall@100;
- per-dataset values as well as macro averages.

### 8.3 Candidate-policy and support diagnostics

- natural positive-discovery rate;
- judged candidate coverage before reranking, explicitly labeled as neither a lower nor an upper bound on true coverage when qrels are incomplete;
- teacher agreement within each candidate pool and, separately, qrel-based best-possible ranking within the judged pool (never called a relevance oracle under incomplete judgments);
- top-\(N\) Jaccard and rank-biased overlap with prior checkpoints;
- candidate churn;
- unique teacher-scored pairs;
- source-wise candidate contribution;
- teacher-score entropy;
- teacher-student disagreement;
- judged-relevant mass outside the surfaced pool where estimable;
- checkpoint age and index age.

### 8.4 Index and representation diagnostics

- ANN recall relative to exact search;
- neighborhood overlap;
- hubness and anisotropy;
- embedding norm statistics;
- retrieval quality as a function of index age.

### 8.5 Cost outcomes

- teacher-scored pairs, tokens, FLOPs, and latency;
- student training FLOPs and accelerator-hours;
- index rebuild count and duration;
- document-encoding cost;
- peak memory, index size, and serving latency.

## 9. Statistical analysis

### 9.1 Pairing

Seeds are matched across arms. A matched seed uses the same initialization, data order, and stochastic choices wherever treatment semantics permit.

### 9.2 Primary test

For each stage, estimate \(\Delta_{\mathrm{fresh}}\) with a crossed paired bootstrap using 10,000 replicates:

1. construct the matched seed-by-shared-query matrix of paired arm differences;
2. resample matched seeds and shared query IDs independently with replacement;
3. average the Cartesian product of the sampled seed and query indices.

Report the mean difference, 95% confidence interval, per-seed differences, and standardized effect size. P1 may additionally report a 90% interval solely for the resource go/no-go decision.

### 9.3 TREC DL

Because the judged query sets are small, use an exact paired randomization test where feasible, otherwise at least 100,000 Monte Carlo sign permutations. Report effect sizes and confidence intervals alongside \(p\)-values.

### 9.4 BEIR

Treat the preregistered BEIR suite as fixed: compute each dataset's paired effect using crossed matched-seed/query resampling, then take the unweighted macro-average across the fixed datasets on every draw. A secondary random-effects meta-analysis may target a broader dataset superpopulation, but it must not replace the fixed-suite primary estimand. Also report:

- dataset win/tie/loss counts;
- a random-effects meta-analysis across datasets;
- per-dataset paired intervals.

The macro result is primary. Per-dataset significance claims use Holm correction.

### 9.5 Multiplicity and noninferiority

- \(\Delta_{\mathrm{fresh}}\) is the single primary superiority contrast at \(\alpha=0.05\).
- Apply Holm correction to \(\Delta_{\mathrm{teacher}}\), \(\Delta_{\mathrm{explore}}\), additional arms, and additional superiority metrics.
- Test noninferiority with a one-sided lower confidence bound at the stage's declared level; the lower bound, not merely the point estimate, must exceed the stated negative margin.
- Do not use significance on a secondary metric to replace failure of the primary endpoint.

### 9.6 Power and interim analysis

Use P1 variance to determine whether the planned S2/C3 query and seed counts have at least 80% power for the minimum worthwhile effect. Do not choose the effect threshold from the observed treatment effect.

Any interim check occurs once, at 50% of the training budget, and uses validation data only. It may stop a run for safety or futility. Locked test data are evaluated once at the end of the stage.

## 10. Minimum worthwhile effects and stage gates

Metric thresholds below are absolute differences on the \([0,1]\) scale.

### Gate E0: engineering validity

Proceed to P1 only if all conditions hold:

- exact-search top-\(k\) agrees with brute-force scoring on audit queries;
- every A4 candidate set is produced by the logged current checkpoint;
- strict-arm candidate sets are consumed once;
- static candidate files remain byte-identical during training;
- teacher and student budgets match within 0.5%;
- evaluation IDs do not appear in training artifacts;
- rerunning a fixed seed reproduces candidate IDs and metrics within the documented numerical tolerance.

### Gate P1: exact-search pilot

Advance the candidate-freshness hypothesis to S2 only if A4 versus A3 satisfies all of:

- \(\Delta\)MRR@10 is at least +0.005;
- the 90% crossed resource-decision interval excludes zero;
- at least four of five matched seeds have positive differences;
- the one-sided 90% lower confidence bound for Recall@100 exceeds the -0.005 margin;
- judged candidate coverage or natural judged-positive discovery improves by at least +0.02, interpreted only as a support diagnostic under incomplete qrels;
- total cost is below 2.0x A3;
- no arm exhibits numerical instability or representational collapse.

For a publication claim, retain the 95% interval even at P1.

Alternative gate outcomes:

- If A4 fails but A6 passes the same quality criteria against A3, advance only the mixed-policy hypothesis and drop the strict-freshness claim.
- If the 90% confidence interval for A4 minus A1 lies wholly within the prespecified +/-0.003 MRR@10 equivalence region (equivalently, both one-sided equivalence tests pass), do not claim a teacher-distillation benefit.
- If A4 beats A2 but not A3, stop the freshness claim and reframe the result as candidate-diversity control.

### Gate S2: full-corpus screening

Proceed to full confirmation only if:

- A4 or the preregistered surviving proposed arm beats A3 by at least +0.005 MRR@10;
- its crossed 95% confidence interval excludes zero;
- all three matched seeds have the same effect direction;
- the one-sided 95% lower confidence bound for Recall@100 exceeds the -0.01 margin;
- measured ANN recall differences cannot account for the quality difference;
- the method is non-dominated at one or more iso-total-cost checkpoints.

### Gate C3: MS MARCO confirmation

Declare an in-domain candidate-freshness result only if:

- \(\Delta_{\mathrm{fresh}}\) is at least +0.005 MRR@10;
- the 95% crossed paired interval excludes zero;
- all three matched seeds are positive;
- the one-sided 95% lower confidence bound for Recall@100 exceeds the -0.01 margin;
- TREC DL nDCG@10 does not decrease by more than 0.01 on either year;
- the result survives A3, A1, and A5 comparisons without changing loss or teacher budget.

Proceed to L4 only if C3 passes. Proceed to O5 if either C3 passes or the mixed-policy arm passes a separately preregistered equivalent gate.

### Gate L4: index-lag claim

Claim a meaningful lag effect only if zero-lag training beats the one-epoch-lag condition by at least +0.003 on the primary metric with a 95% paired interval excluding zero, while exact-search evaluation and ANN-recall controls agree on direction.

If zero lag does not beat a practical bounded-lag schedule, recommend checkpointed refresh rather than strict per-update retrieval.

### Gate O5: out-of-domain confirmation

Declare successful OOD transfer only if the surviving proposed arm versus A3 satisfies all of:

- BEIR macro \(\Delta\)nDCG@10 is at least +0.005;
- the fixed-suite macro 95% interval excludes zero;
- the method wins on at least 60% of preregistered datasets;
- no more than two datasets decline by over 0.02;
- the one-sided 95% lower bound shows that MS MARCO remains within the preregistered noninferiority margin;
- the method remains non-dominated at an iso-total-cost checkpoint.

## 11. Futility and safety stopping

Stop a stage immediately for:

- NaN/Inf loss or embeddings;
- reproducible candidate/index corruption;
- budget mismatch above 0.5%;
- accidental test-query or test-qrel use;
- greater than 10% relative degradation on validation retrieval for two consecutive prespecified evaluations.

At the single 50% validation checkpoint, stop for futility if the upper confidence bound for the primary effect is below +0.005 and neither judged candidate coverage nor judged-positive discovery improves. Do not stop early for apparent efficacy based on locked-test results.

## 12. Leakage and confound controls

- Freeze and hash the teacher before candidate construction.
- Record teacher training-data provenance and known benchmark overlap.
- Never generate or score training artifacts for official evaluation queries.
- Tune all temperatures, mixture weights, ANN settings, thresholds, and early stopping on internal validation only.
- Keep BEIR locked. If a BEIR dataset is inspected during development, remove it from the confirmatory suite before experimentation.
- Exact-hash and MinHash-deduplicate train queries against validation and evaluation queries; report removals.
- Generate and checksum A2/A3 candidate pools before training.
- Do not use qrels in retrieval or exploration except for identical supervised support injection.
- Select ANN hyperparameters on a fixed training-query probe set without test qrels.
- Separate force-included positives from naturally retrieved positives in every diagnostic.
- Persist candidate provenance and all model/index versions before applying the associated update.
- Pool and blindly audit a fixed sample of high-disagreement or unjudged documents across arms; annotators must not see treatment labels.
- Use deterministic teacher inference for the primary study. If teacher outputs are stochastic, predeclare sampling count and average the same number of samples in every arm.
- Report failed runs and exclusions. Exclude a run only under a rule written before test evaluation.

## 13. Prespecified ablations after the primary test

Only after a provenance effect is established, test:

- on-policy fractions 0, 0.25, 0.5, 0.75, and 1.0;
- candidate sizes 16, 32, 64, and 256 subject to equal teacher budget;
- deterministic top-\(k\) versus stochastic sampling;
- forward KL, reverse KL, JSD, and no distribution KD;
- cutoff/Lambda weighting versus unweighted listwise KD;
- no exploration versus BM25, teacher/diverse, past-policy, and random sources;
- confidence gating versus full teacher scoring;
- query-only versus query-and-document updates;
- exact/current versus controlled index ages;
- raw embedding alignment, relational geometry anchors, and no geometry term.

These are secondary factorial experiments. Their results cannot retroactively change the primary arm or endpoint.

## 14. Required reporting

Every result table must include:

- all training seeds, including failed seeds;
- point estimates and paired confidence intervals;
- teacher logical calls, actual calls, unique pairs, tokens, and FLOPs;
- student updates and FLOPs;
- retrieval and index-refresh costs;
- candidate-source proportions and natural positive discovery;
- checkpoint and index-age distributions;
- exact-versus-ANN recall audit;
- force-included-positive counts;
- quality at multiple cutoffs;
- quality-versus-total-cost curves.

Release, where licensing permits, the split IDs, static candidate hashes, per-round candidate/version logs, run manifests, statistical-analysis code, and full seed-level results.

## 15. Falsification map

| Observation | Required conclusion |
|---|---|
| A4 does not beat A3 under matched teacher budget | Candidate freshness is not supported. |
| A4 versus A1 passes the prespecified equivalence test | Dynamic mining explains the result; teacher KD is unnecessary within that margin. |
| A4 versus A5 passes the prespecified equivalence test | Per-update freshness is unnecessary within that margin; checkpoint refresh is sufficient. |
| A6 beats A4 but A4 does not beat A3 | Support-aware mixture helps, but strict candidate-on-policy KD is unsupported. |
| Gains vanish under iso-total-cost comparison | The method is scientifically interesting but not compute-efficient. |
| Gains occur only with exact search | Investigate ANN behavior; do not claim production-scale benefit. |
| MS MARCO improves but BEIR fails | Limit the claim to in-domain adaptation. |
| A3 matches A4 after unique-pair diversity is equalized | The mechanism is exposure diversity rather than current-policy provenance. |
| CoRR-, PairDistill-, or CL-DRD-style training matches the method | Narrow novelty to explicit support/lag measurement or benchmark protocol. |

The Candidate-OPD framing should be weakened or rejected when these controls support a simpler explanation.
