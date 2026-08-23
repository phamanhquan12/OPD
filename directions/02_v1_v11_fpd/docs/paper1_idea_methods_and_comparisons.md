# Paper 1: Routability of On-Policy Distillation in Dense Embedding Retrieval

## 1. One-paragraph summary

This paper studies a missing link in on-policy distillation (OPD) for dense retrieval. A student
embedding model retrieves its own candidate documents, and a stronger cross-encoder teacher scores
those candidates. Conventional OPD then minimizes a teacher--student distribution loss and assumes
that reducing this loss will improve the ranking served to users. Our paper follows the signal one
step further: it asks whether the realized, optimizer-conditioned update to one shared query encoder
actually crosses a teacher- and relevance-bearing boundary of the ordered top-10 ranking. It
decomposes failure into lack of candidate exposure, independent-query geometric limits, cross-query
coupling in a shared encoder, poor direction selection by ordinary KD and failure to retain a
beneficial crossing during later current-policy updates. A conditional Frontier Projection
Distillation (FPD) update is used as a causal probe of an observed objective gap; the current
exploratory notebook does not yet establish FPD as a competitive deployable method.

## 2. Is this still OPD for embedding models?

Yes. The primary student is the dense retriever `Qwen/Qwen3-Embedding-0.6B`. The primary teacher is
the pair-scoring cross-encoder `Qwen/Qwen3-Reranker-4B`. The document tower and document index are
frozen, while the student's query encoder is trainable.

The student induces the supervision support:

1. The current student query encoder embeds a query.
2. Exact cosine retrieval produces the student's natural top-64 candidates.
3. The teacher scores those same student-selected candidates.
4. Teacher and student distributions are formed on that common support.
5. A query-encoder update is computed.

The one-step causal study is on-policy when the candidates are collected, but it freezes those
candidates across counterfactual branches. This is necessary to isolate the causal effect of adding
KD; otherwise the branches would differ in both their data and their loss. The F11 trajectory is the
strict multi-step OPD component: each arm retrieves its own top-32 candidates from its own current
query encoder before every update.

The precise terminology is therefore:

> The main experiment uses on-policy candidate support with a frozen-support, cloned causal
> comparison. F11 uses genuinely refreshed, arm-specific multi-step OPD.

## 3. Intuitive example

Suppose a user asks, “What are the symptoms of vitamin D deficiency?” The student retrieves 64
documents and currently ranks the most directly relevant document fourth. The teacher says that this
document should outrank the three documents above it.

Ordinary OPD computes a softer probability-distribution mismatch and takes an optimizer step. That
step can reduce KL while producing several very different serving outcomes:

- the relevant document moves closer in embedding score but remains fourth;
- it crosses one document but remains outside the most useful positions;
- it reaches rank one;
- it reaches rank one but displaces a document that qrels consider even more relevant;
- it helps this query but damages other queries because every query shares one encoder;
- it crosses now but falls back after subsequent training or candidate refresh.

The paper treats these outcomes as different scientific events. A decrease in KD loss is not counted
as a retrieval improvement unless it leads to an observed beneficial ranking change.

## 4. Normal embedding OPD versus the proposed workflow

| Component | Conventional embedding OPD | This paper |
|---|---|---|
| Candidate support | Current student retrieves top-K | Same natural current-student support |
| Teacher signal | Teacher scores or ranks candidates | Same, with frozen raw teacher logits |
| Training loss | Usually listwise, pointwise or pairwise KD | Standard forward-KL remains the ordinary-KD baseline |
| Model update | Apply the optimizer step | Clone full state and isolate KD's incremental optimizer displacement |
| Primary intermediate signal | KD loss, score agreement or rank correlation | Exact ordered top-10 boundary distance and crossing |
| Failure diagnosis | Usually “KD helped/did not help” | Exposure, latent geometry, shared transport, objective selection and retention |
| Counterfactual | Usually absent | Independent latent, shared-encoder and exact KD-ray frontiers |
| Serving endpoint | Often evaluated only after training | Composed prospectively from update to full-corpus ordered ranking |
| Multi-step policy | Refresh candidates during training | F11 refreshes candidates separately for every arm and update |
| Safety | Aggregate retrieval metrics | Harmful crossings, teacher/qrel consistency and Recall@100 |

Normal OPD asks whether a distillation recipe improves retrieval after training. This paper first asks
why the next OPD update can or cannot convert already-visible teacher knowledge into a served ranking
change.

## 5. The knowledge-flow decomposition

The central object is a pipeline with five possible bottlenecks.

### 5.1 Exposure

Is a useful teacher preference visible on the student's natural candidate support? If the relevant
document is absent from the student top-64, candidate-conditioned OPD cannot transfer that preference.
The expanded audit pool diagnoses conditional exposure but cannot replace the natural-support result.

### 5.2 Independent-query latent geometry

If every normalized query embedding could be edited independently, could the desired ordering be
reached within the movement budget? Failure here means that the teacher preference is locally
unreachable even before accounting for shared neural parameters.

### 5.3 Shared-encoder transport

A real model does not have a separate parameter vector for every query. One shared parameter update
must move many evaluation-query embeddings simultaneously. Directions useful for different queries
can reinforce, cancel or conflict. The difference between independent-query reachability and the best
feasible shared update is the coupling loss.

### 5.4 Objective and optimizer selection

Even when a useful shared update exists, forward KL combined with the supervised gradient, clipping,
AdamW state, preconditioning and weight decay may select a worse direction. The difference between
the best feasible shared update and the realized ordinary-KD direction is the objective/optimizer
loss.

### 5.5 Retention

An immediate beneficial crossing can disappear after subsequent model updates or after candidate
refresh changes the supervision support. F11 measures time to crossing, survival, reversion and
retrieval utility over 20 current-policy updates.

## 6. Frozen training objectives

### 6.1 Supervised objective

For query `q`, let `P_q` be its judged positives and let `A_q` contain the natural student candidates
plus those positives. The supervised loss is a multi-positive log-softmax with frozen temperature
`0.05`. Forced positives are used for supervision but do not become natural KD candidates.

### 6.2 Ordinary KD objective

Teacher and student distributions are formed on the same untouched natural top-64:

\[
p_T(d\mid q)=\operatorname{softmax}(t_{qd}/\tau_T),\qquad
p_S(d\mid q)=\operatorname{softmax}(s_{qd}/\tau_S).
\]

Ordinary KD uses forward KL:

\[
L_{\mathrm{KD}}=D_{\mathrm{KL}}(p_T\Vert p_S).
\]

The matched branches are

\[
L_{\mathrm{control}}=L_{\mathrm{sup}},\qquad
L_{\mathrm{full}}=L_{\mathrm{sup}}+L_{\mathrm{KD}}.
\]

The KD coefficient is one. Teacher and student temperatures are selected on calibration queries by a
frozen grid and cannot be changed after analysis outcomes are inspected. The optimizer is fixed
AdamW with learning rate `1e-5`, betas `(0.9, 0.999)`, epsilon `1e-8`, weight decay `0.01`, global
gradient clipping at `1.0` and no scheduler.

### 6.3 Realized causal KD increment

Both branches begin with identical parameters, optimizer/scaler state, RNG state, dropout masks,
candidates and teacher logits. If the supervised-only branch ends at `theta_tilde` and the
supervised-plus-KD branch ends at `theta_full`, the realized incremental KD displacement is

\[
p_{\mathrm{KD}}=\theta_{\mathrm{full}}-\tilde\theta.
\]

This is more faithful than treating the raw KD gradient as the intervention. It includes AdamW
preconditioning, clipping, momentum, weight decay and interaction with the simultaneous supervised
gradient.

## 7. Ordered-ranking target and frontier objective

A knowledge unit is a teacher/student inversion `(q,a,b)`: the teacher prefers document `a` to
document `b`, while the post-supervised student still ranks `b` above `a`. Its current wrong-order
margin is

\[
m_\kappa=s(q,b)-s(q,a)>0.
\]

For a proposed query displacement `z_q`, the unresolved residual is

\[
[m_\kappa-(v_a-v_b)^\top z_q]_+.
\]

The frontier objective sums this residual with equal weight across eligible inversions. Intuitively,
it measures how much teacher-preferred ordering remains unresolved after using the available update
budget.

This hinge residual is a diagnostic surrogate, not nDCG. A lower residual neither guarantees nor is
required for better nDCG. Every chosen update is applied to an actual model clone, followed by exact
full-corpus retrieval and separate evaluation of ordered changes, teacher/qrel consistency,
nDCG@10, Recall@100 and MRR@10.

## 8. The three frontiers

### 8.1 Independent latent frontier

Every query embedding receives its own feasible tangent displacement. This is an optimistic oracle
that answers what could be achieved without shared-parameter coupling.

### 8.2 Shared-encoder frontier

All queries must be moved by one shared parameter displacement. The current compute scope solves a
certified subspace containing the actual KD direction rather than claiming to solve the entire
0.6B-parameter model.

### 8.3 Exact ordinary-KD ray

The direction is fixed to the realized `p_KD`; only the feasible distance along that ray varies. This
answers what the actual KD/optimizer direction selects from the opportunities that are geometrically
available.

The conceptual nesting is

```text
independent query movement
        ↓ shared-encoder coupling loss
best feasible shared update
        ↓ objective/optimizer direction loss
ordinary KD ray
```

Under the restricted shared subspace, the study reports an upper bound on coupling loss and a lower
bound on objective loss. It does not mislabel the restricted result as the full shared frontier.

## 9. Frontier Projection Distillation

FPD is run only if the preceding analysis demonstrates enough objective room. It minimizes

\[
\sum_\kappa[m_\kappa-(v_a-v_b)^\top J_qp]_+
+0.01\lVert p-p_{\mathrm{KD}}\rVert_2^2
\]

subject to matched output-space and parameter-space budgets and a frozen supervised-loss safety
constraint. The proximity term prevents FPD from selecting an arbitrarily unrelated update merely
because it performs well on the frontier surrogate.

FPD is constructed on the `frontier_design` half of each panel and evaluated only on the disjoint
`effect_holdout` half. Holdout teacher units, qrels, Jacobians, thresholds and losses may not influence
the FPD construction.

At this stage FPD is an analysis-time causal oracle. It can test whether redirecting the update closes
part of a demonstrated objective gap. It is not yet a deployable routing method because it consumes
design-query teacher units and Jacobians directly.

## 10. What exactly are we comparing against?

The answer depends on the claim being tested. There are four distinct comparator groups.

### 10.1 Group A: Stage-A causal controls

These answer whether the immediate FPD effect is real and frontier-specific:

| Arm | Purpose |
|---|---|
| Supervised only | Establishes the no-KD floor and controls for the simultaneous supervised step |
| Uniform listwise forward-KL KD | The standard OPD/KD baseline and main ordinary-KD reference |
| Uniform KD matched to FPD's realized output budget | Tests whether FPD merely takes a larger effective step |
| FPD or FPD-S | The proposed frontier-directed causal intervention |
| Permuted constraint/weight control | Tests whether improvement comes from marginal weighting/noise rather than meaningful frontier structure |

F11 narrows this to supervised only, uniform KD and FPD over 20 arm-specific current-policy updates.

### 10.2 Group B: diagnostic geometric references

These are essential scientific comparators but are not all deployable training methods:

| Reference | Question answered |
|---|---|
| Independent latent frontier | What is possible if every query vector can move independently? |
| Direct-KD cone / budget-matched ReFIT-like query update | What can direct per-query forward-KL motion achieve without shared-encoder coupling? |
| Best certified shared-subspace frontier | What can one shared encoder direction achieve within the declared space and budgets? |
| Exact ordinary-KD ray | What does the actually realized KD/AdamW direction achieve? |

These references identify where knowledge flow is lost. They must not be presented as four competing
end-to-end systems.

### 10.3 Group C: predictive baselines

For the claim that the frontier/residual representation predicts realized effects, the combined model
is compared separately with conventional one-feature diagnostics:

- teacher--student KL;
- teacher entropy;
- student entropy;
- gradient norm;
- direction-agnostic distance to the nearest ranking boundary;
- residual-only and signed-frontier-only predictors.

These are prediction baselines, not training arms.

### 10.4 Group D: external retrieval-distillation methods for a later competitive study

If the project advances from measurement plus causal probe to a method claim, it must compare the
learned, analysis-blind routing method with other retrieval KD families under the same
teacher--student system. The required panel is:

| Method family | Required comparator | What it tests |
|---|---|---|
| Standard listwise distribution matching | Uniform forward-KL KD | Whether routing beats the ordinary objective |
| Score-difference regression | MarginMSE | Whether the gain comes from using margins rather than frontier geometry |
| Pairwise score-relation matching | Centered all-pairs PairMSE | Whether ordinary pairwise relational distillation is sufficient |
| Candidate/supervision selection | Score-stratified candidate sampling | Whether better sampling alone explains the result |
| Retrieval-specific representation distillation | CL-DRD or a frozen faithful same-loop analogue | Whether a stronger retrieval KD formulation closes the same gap |
| Pairwise dark-example distillation | PairDistill, only if faithfully implemented | Whether its actual pairwise/dark-example mechanism is competitive |
| Selective/self-paced distillation | ADAM, only if faithfully implemented | Whether established selective weighting captures the same actionable signal |
| Rationale-aware latent/logit OPD | [Rabtriever](https://arxiv.org/abs/2604.23336), as a faithful architecture-aware comparator or explicitly labeled analogue | Whether JEPA feature reconstruction plus reverse KL transfers the reranker's signal without frontier routing |
| Support-aligned selective OPD | [TA-OPD](https://arxiv.org/abs/2605.26844), adapted prospectively to candidate-level retrieval only if the mapping is frozen before outcomes | Whether support-aligned disagreement alone explains the actionable-signal effect |

The competitor family is therefore **retrieval knowledge-distillation objectives, candidate-selection
strategies and selective/routed distillation methods**. We are not primarily comparing against larger
foundation models, unrelated retriever architectures or systems with a stronger teacher.

ANKD from the older planning documents is not a primary arm in the current protocol. Those stages
were superseded by the distillability-frontier design.

## 11. Fair-comparison contract

For a same-model method comparison, the following must be shared or explicitly budget-matched:

- teacher: `Qwen/Qwen3-Reranker-4B` at the frozen revision;
- student: `Qwen/Qwen3-Embedding-0.6B` at the frozen revision and dimension;
- frozen document tower and exact document index;
- retrieval instruction and serialization;
- initialization and warmed checkpoints;
- training queries and arm-specific current-policy refresh schedule;
- candidate count and teacher-scoring opportunity;
- cached teacher logits whenever the pair is identical;
- optimizer family, optimizer steps, clipping and scheduler;
- seed set and checkpoint-selection rule;
- tuning budget and access to development outcomes;
- parameter/output movement budgets for the causal comparison;
- full-corpus evaluation and qrel definitions;
- teacher-call accounting.

Some published methods define their own pair construction or candidate selection. Faithfulness takes
precedence over forcing every internal tensor to be identical, but they must receive the same source
candidate opportunity, teacher budget, training data and tuning opportunity. Any unavoidable
difference must be reported rather than hidden.

The BGE reranker run is not a method baseline. It changes the teacher family and is a cross-lab scope
replication. MRL-256 is also not a competitor; it is a capacity/deployment stress using the same
student weights.

### 11.1 Special treatment of Rabtriever

Rabtriever is a mandatory novelty citation because it explicitly uses the label **on-policy
distillation** for retrieval. It initializes a 7B student from its generative-reranker teacher,
freezes the backbone, trains a lightweight document-conditioned JEPA predictor, and combines latent
embedding MSE with reverse KL on logits. Its paper describes the updating student as rolling out the
training samples while the teacher remains frozen. It therefore invalidates claims such as “the first
OPD retriever” or “the first reranker-to-retriever OPD method.”

It does not, based on the published method description, establish the narrower object studied here:

- exact current-student corpus top-K candidate visitation at each update as the causal exposure unit;
- a cloned supervised-only versus supervised-plus-KD optimizer contrast;
- composition of the realized shared parameter displacement through held-out query Jacobians;
- exact full-corpus ordered top-10 boundary crossings;
- latent/shared/KD residual frontiers and their conservative gap bounds;
- retention and reversal of those crossings under arm-specific candidate refresh.

Rabtriever is also not automatically an apples-to-apples same-model baseline. Its predictor-only
training and initialization from the same 7B teacher backbone are part of its method. Forcing it into
the Qwen3-Reranker-4B to Qwen3-Embedding-0.6B architecture can change the method materially. A later
Stage-B protocol should therefore choose one of two honest treatments before outcomes are observed:

1. implement Rabtriever faithfully in its compatible architecture and report it as an external
   architecture-aware reference; or
2. implement a same-loop JEPA-plus-reverse-KL analogue under our teacher/student pair and label it
   `Rabtriever-inspired`, not Rabtriever.

## 12. Primary outcomes and interpretation

The study separately reports:

- teacher-signal exposure on natural support;
- exact internal-order and top-10-membership crossings;
- teacher-beneficial, teacher-harmful and unknown crossings;
- qrel-beneficial, qrel-harmful, neutral and unknown crossings;
- normalized latent, shared and KD residuals;
- conservative coupling/objective gap bounds;
- transport prediction versus actual model updates;
- nDCG@10, Recall@100 and MRR@10;
- FPD gap closure and supervised/retrieval safety;
- time to crossing, survival and reversion over 20 updates;
- teacher calls, wall-clock, peak VRAM and solver/JVP overhead.

The clean central claim is:

> In dense-retrieval OPD, visible teacher disagreement is not equivalent to actionable knowledge.
> The paper measures how much teacher-preferred ordered-ranking change is lost to local geometry,
> shared-encoder coupling and the direction selected by ordinary KD, then causally tests whether a
> frontier-directed update can recover part of that loss.

## 13. Current claim boundary

The current notebook can support a theory-and-measurement result and, if all gates pass, a causal
FPD probe. It cannot claim competitive method superiority. Such a claim requires a separately frozen
Stage-B protocol, a calibration-trained and analysis-blind routing rule, a power-derived seed count,
the external method panel above and untouched evaluation data.

## 14. What prior work has already established

The broad motivation is supported by prior literature, but the exact retrieval-frontier thesis is not
borrowed wholesale from one paper.

| Prior result | What is already established | What remains distinct here |
|---|---|---|
| [Rabtriever](https://arxiv.org/abs/2604.23336) | Retrieval can be explicitly framed as OPD from a generative reranker; latent JEPA reconstruction and reverse-KL distillation can produce an efficient retriever. | It does not report the realized shared-update-to-ordered-corpus-boundary decomposition above. |
| [Not All Disagreement Is Learnable](https://arxiv.org/abs/2605.26844) | In language-model OPD, raw disagreement is a coarse proxy; support-aligned token teachability better predicts fixed-context KL improvement. | It concerns token distributions and fixed-context KL reduction, not dense-retrieval shared-encoder transport or served ranking boundaries. |
| [Does Knowledge Distillation Really Work?](https://arxiv.org/abs/2106.05945) | A teacher/student predictive gap can remain even when capacity is sufficient; optimization difficulty can be responsible, and better teacher matching need not improve generalization. | It does not localize the gap into dense-retrieval ordered-ranking geometry. |
| [RankDistil](https://proceedings.mlr.press/v130/reddi21a.html) | Top-k-aware ranking distillation and its statistical foundations predate this work. | Our novelty cannot be “first top-k KD”; the target is realized optimizer action on a full-corpus ordered ranking. |
| [ReFIT](https://arxiv.org/abs/2305.11744) and TOUR | Direct test-time query-vector optimization guided by retrieved results/reranker feedback can improve a second retrieval. | Free per-query movement is an existing baseline; our focus is the loss introduced by one shared trainable encoder and its actual optimizer state. |
| [PairDistill](https://aclanthology.org/2024.emnlp-main.1013/) and MTA4DPR | Pairwise teacher preferences, iterative curricula and persistent teacher--student performance gaps are established in dense retrieval. | They do not supply the exact latent/shared/KD frontier decomposition or causal boundary-composition protocol. |

The defensible novelty statement is therefore narrow and should remain qualified by “to our
knowledge”: the current literature audit did not locate a prior prospective study that starts from a
realized shared KD/optimizer displacement, maps it through disjoint dense-retrieval query Jacobians,
and tests exact teacher/qrel-bearing crossings of the served ordered top-10 against the frozen full
corpus. This is a negative literature-search conclusion, not a mathematical proof that no such work
exists.

## 15. What we have proved versus what still needs empirical confirmation

### 15.1 Mathematical results already proved under stated assumptions

The protocol and theory appendix provide proofs for the following structural statements:

- the tangent-space forward-KL direction for a normalized query embedding;
- the exact ordered top-N path along a generic affine latent ray, including deterministic treatment
  of simultaneous roots;
- a finite-horizon exterior certificate for when the restricted event search is complete;
- non-identification of teacher preferences outside the observed candidate support;
- the reachability relationship between independent latent displacements and shared-encoder
  Jacobian images;
- nesting of latent, shared-encoder and KD-ray feasible sets when the shared space contains the KD
  direction;
- conservative one-sided objective-gap bounds from a feasible shared-subspace witness;
- a one-way sample-split witness that can be built on design queries and evaluated on held-out
  queries without re-optimizing on the holdout;
- a local Taylor/JVP remainder statement for neural transport;
- why the realized KD increment must be measured from cloned optimizer branches rather than inferred
  from the raw KD gradient;
- local FPD surrogate dominance over an included feasible KD witness and its first-order supervised
  safety condition.

These are conditional mathematical results. They prove how the quantities relate if their assumptions
and numerical certificates hold; they do not prove that the gaps are large in a real Qwen retriever.

### 15.2 Empirical claims not yet established for the current paper

The running F0--F13 experiment still has to determine whether:

- the fixed 4B teacher has a valid relevance advantage on both natural candidate supports;
- enough eligible teacher/student inversions exist;
- the local JVP transport model is accurate at the declared operating budget;
- a nontrivial coupling gap or objective-gap lower bound exists;
- residual plus signed-frontier information predicts realized crossings better than ordinary
  disagreement and entropy baselines;
- FPD closes at least the declared fraction of the demonstrated objective gap;
- its actual full-corpus changes are qrel-beneficial and Recall@100-safe;
- beneficial effects survive 20 current-policy updates;
- the direction replicates at MRL-256 and with the BGE teacher.

Until this run completes, those are hypotheses rather than proven findings.

### 15.3 What older repository experiments do and do not show

The previous repository studies do not confirm the current frontier thesis. They found a narrow
configuration-specific Recall@100 benefit of teacher KD over matched current-candidate supervised
training, but rejected the broader candidate-freshness superiority claim. A separate pilot using the
Qwen 0.6B reranker failed its teacher-validity gate, so the frontier/predictive stages were not run.
Those results motivate the present 4B-teacher study but cannot be reclassified as confirmation of its
H1--H5 claims.
