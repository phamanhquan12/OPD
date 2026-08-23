# Paper 1 Exploratory Protocol — Distillability Frontiers in Dense Retrieval

**Working title:** *Can the Student Realize the Teacher? Distillability Frontiers for Dense Retrieval*  
**Protocol version:** 1.2  
**Protocol date:** 2026-08-14  
**Target notebook:** `test.ipynb`  
**Hardware:** one NVIDIA H100 80 GB  
**Status:** exploratory protocol; no experiment in this protocol is confirmatory

This document is the scientific source of truth for the fresh-Colab Paper 1 pilot. It supersedes
the scientific stages, hypotheses, and ANKD method specification in `paper1_master_plan.md`,
`paper1_v3_spec.md`, and `prompts/h100_notebook_implementation.md`. The older documents remain a
record of idea development, but the notebook must not implement their ANKD stages or inherit their
claims.

No confirmation dataset may be opened by this notebook. Every result must carry
`"confirmatory": false`. A later confirmation requires a separate frozen protocol, fresh training
seeds, inaccessible outcome files, and a power calculation.

The frozen `NOTEBOOK_BUILD_ID` is `paper1-routability-frontier-v1-20260814`. Stage F0 must record an
externally computed SHA-256 of `test.ipynb` plus a per-cell source hash manifest. Once Stage F0 writes
the protocol, notebook, cell-manifest, archive, and run-configuration hashes, scientific changes require a
dated amendment written before the affected result is inspected. An amendment may narrow or stop the
study; it may not silently relax a failed gate.

---

## 1. Research question and paper type

The paper asks:

> Given teacher preferences that are visible on a student-induced retrieval support, how much of the
> desired ordered top-10 improvement is achievable by independent query movement, how much is
> transportable through one shared query encoder, and how much is selected by the actual KD/optimizer
> update?

Paper 1 is primarily a **theory-and-measurement paper**. A boundary-directed update is included only
as a cross-query causal probe of an observed objective gap. The current notebook cannot award a
method contribution; that requires a later calibration-trained, analysis-blind routing rule plus the
competitive baseline panel in Section 8.

The proposed knowledge-flow decomposition is:

1. **Exposure:** is the teacher preference present on the student-induced support?
2. **Latent geometry:** can independently movable normalized query embeddings realize it within the
   allowed output movement?
3. **Shared transport:** can one shared query encoder realize the movements simultaneously?
4. **Objective/optimizer selection:** does ordinary KD choose such a realizable movement?
5. **Retention:** does a beneficial crossing survive subsequent current-policy updates?

The study does not assume in advance which stage dominates.

### 1.1 Novelty boundary

This work is **not** the first to:

- compute a minimum perturbation to a decision boundary (for example, DeepFool);
- study top-k robustness or certification;
- study a minimal query-embedding perturbation that changes retrieval top-1;
- analyze OPD gradient geometry, normalization, selective distillation, or adaptive weighting;
- use teacher confidence, margins, disagreement, or candidate mining in retrieval KD; or
- observe that one neural update can have a small output effect.

The target novelty, subject to a final literature audit before submission, is narrower:

> In the primary literature audited through 2026-08-14, we found no prior study that prospectively
> composes a dense-retrieval KD signal with its realized shared-parameter, shared-batch,
> optimizer-conditioned update at the actual operating step, maps that update through each
> evaluation query's student Jacobian, and tests whether it crosses a relevance-bearing boundary of
> the served **ordered** top-\(N\) under a frozen document index.

The residual hierarchy separates latent, shared-transport, and objective/optimizer losses.
Exposure is measured separately on the declared audit pool; it is not a term proved by the residual
nesting theorem.

Unlike adversarial-boundary work, the direction is produced by or optimized for a teacher signal and
the outcome is teacher- or qrel-beneficial ranking change. Unlike existing OPD geometry work, the
observable endpoint is the ordered ranking served against a corpus. The paper must use “to our
knowledge” and must not claim that nobody has studied actionability, update geometry, or decision
boundaries.

ReFIT already distills a reranker's candidate distribution directly into each test query vector and
reretrieves; TOUR also performs teacher-guided direct query-vector updates; and RankDistil already
provides top-\(k\) ranking-distillation theory. The tangent KL formula in Theorem 1 and beneficial
reretrieval after a free latent update are therefore baselines, not contributions. The contribution
is the prospective composition from a realized shared training update on one batch, through the
shared encoder's effects on disjoint evaluation queries, to their served ordered rankings.
MTA4DPR and the broader teacher-assistant literature already identify a persistent teacher--student
capacity gap and staged transfer as a remedy. This paper may claim to localize and bound one
operating-step retrieval gap; it may not claim to discover the general capacity-gap phenomenon.

---

## 2. Scope, models, and data discipline

### 2.1 Retrieval scope

- The document tower and document index are frozen.
- Only the query encoder changes.
- Retrieval is exact cosine search for all scientific endpoints. ANN is outside this pilot.
- The primary served object is the **ordered top-10 tuple**, not merely the top-10 set.
- Ties are broken deterministically by ascending canonical document ID.
- The one-step causal experiment starts from a naturally retrieved current-student slate and is
  therefore on-policy for that step.
- A multi-step run is called OPD only if each arm refreshes candidates from its own current query
  encoder at the declared refresh interval. Fixed initial slates across a trajectory are not OPD.

### 2.2 Models

| Role | Repository | Analysis setting |
|---|---|---|
| Primary teacher | `Qwen/Qwen3-Reranker-4B` | raw final-position yes/no log-odds; inference only |
| Primary student | `Qwen/Qwen3-Embedding-0.6B` | native MRL-1024 primary |
| Deployment/capacity stress | same student | MRL-256, sliced and then renormalized |
| Cross-lab teacher replication | `BAAI/bge-reranker-v2-m3` | raw relevance logits or scores, calibrated separately |
| Debug-only teacher | `Qwen/Qwen3-Reranker-0.6B` | smoke test only; never a reported paper configuration |

Native MRL-1024 is primary because the published Qwen representation is full-dimensional. Making
MRL-256 primary would confound distillability with intentional truncation. MRL-256 is a useful
deployment/capacity stress replication.

The frozen retrieval instruction is
`Given a web search query, retrieve relevant passages that answer the query`. Query inputs are
serialized exactly as `Instruct: {instruction}\nQuery:{query}`; document inputs receive no
instruction and are serialized as stripped nonempty `title` and `text` joined by one newline.

The primary reranker uses the official chat prefix/suffix construction rather than an unconstrained
chat-template render. Its user content is
`<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {document}`. Content tokens are truncated
to `max_length - len(prefix_tokens) - len(suffix_tokens)` before the complete official prefix and
suffix are attached. The cached scientific score is the raw final-position
`logit("yes") - logit("no")`; sigmoid-normalized values may be used only for numerical parity with
an official wrapper. Prefix or suffix truncation is a blocking model-semantics failure.

The primary model revisions are frozen:

- student `Qwen/Qwen3-Embedding-0.6B` revision
  `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`;
- teacher `Qwen/Qwen3-Reranker-4B` revision
  `22e683669bc0f0bd69640a1354a6d0aebcfeede5`;
- cross-lab teacher `BAAI/bge-reranker-v2-m3` revision
  `953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e`;
- input archive `opd_exploratory_data_20260814.zip` SHA-256
  `80ea73aca5e76d3513d68ab56167fade98d8ede1fac1f4e4d88a1a16bfb84b76`.

Mutable `main` is forbidden. F0 must assert all three frozen model revisions before any snapshot is
downloaded.
All model, tokenizer, configuration, and prompt files used in the run must also be hashed.

The primary shared-encoder analysis uses the declared full trainable query tower. The existing
`LowRankResidualAdapter` may be used for pipeline smoke tests, but adapter-only results must be
written as adapter-restricted results and cannot support a claim about the full encoder.

### 2.3 Corpora and query split

Only the following already-consumed exploratory corpora may be loaded:

- NFCorpus;
- SciFact.

FiQA-2018, TREC-COVID, SciDocs, ArguAna, Touché-2020, and any later confirmation set are forbidden in
this notebook.

For both allowed corpora, the notebook may semantically parse only `qrels/train.tsv`. Corpus `dev`
and `test` qrels are sealed and must never be parsed, loaded into a table, used to form the query
universe, tune a threshold, or report an endpoint. Byte-level hashing during archive-integrity
verification is permitted, but its digest and byte count are the only values that may leave that
routine. The eligible exploratory query universe is the set of canonical query IDs present in
`qrels/train.tsv`; relevance grades remain hidden from the deterministic split procedure.

Within each allowed corpus, split those eligible query IDs without consulting query text or relevance
grades:

```text
h = SHA256("paper1-frontier-v1" + dataset_name + canonical_query_id)
calibration if uint64(h[0:8]) mod 5 == 0; analysis otherwise
```

The calibration split may determine numerical temperatures, the reference optimizer setting, and
implementation tolerances declared below. The analysis split supplies all reported frontier,
transport, gap, and intervention measurements. Query IDs and split hashes must be stored in F0.

This split does not restore confirmatory status to NFCorpus or SciFact. It only prevents direct
within-pilot calibration leakage.

### 2.4 Candidate supports

For each query $q$:

- $C_q$: the naturally retrieved exact student top-64; this is the KD support;
- $U_q$: the deduplicated union of exact student top-256, BM25 top-256, and all judged positives;
- $N=10$: served depth.

Natural membership in $C_q$ must be recorded before adding BM25 documents or qrel positives.
Teacher scoring over $U_q$ is an **audit-pool** approximation, not full-corpus teacher retrieval.
Accordingly, exposure claims are conditional on $U_q$. Full-corpus student retrieval remains exact.

### 2.5 Frozen exploratory sampling and compute design

Within each corpus and deterministic split, sort query IDs by the full SHA-256 digest used in
Section 2.3. Retain the first 96 calibration IDs and the first 192 analysis IDs. The cap is fixed for
H100 feasibility and is not a power claim. If a split contains fewer IDs, retain all of them and
record the shortfall before model inference.

The expanded audit pool $U_q$ is materialized only at the checkpoint with seed 1103, for the first
48 retained calibration IDs and first 48 retained analysis IDs per corpus under that same digest
order. All natural-$C_q$ primary analyses retain the full caps at every checkpoint. The $U_q$
restriction must be labeled `audit_subsample`; it cannot support a population exposure estimate or
replace any natural-support gate.

Produce five independently warmed query-encoder checkpoints with seeds
`[1103, 2207, 3301, 4409, 5519]`. Each starts from the identical frozen student revision and takes
100 supervised AdamW steps on calibration queries only, alternating corpora and reshuffling within
corpus from its own seed. The fixed optimizer is learning rate $10^{-5}$, betas $(0.9,0.999)$,
epsilon $10^{-8}$, weight decay $0.01$, global gradient-norm clipping at $1.0$, and no scheduler.
The full declared query tower is trainable. No analysis query may enter checkpoint warming or the
ordinary-KD calibration batches used to estimate (p_{\rm KD}). The only analysis-query updates are
the explicitly isolated FPD causal probe and retention arms: they may train on `frontier_design`
queries and must evaluate only on the disjoint `effect_holdout` queries.

For each warmed checkpoint and corpus, take eight causal update groups, each using eight calibration
queries without replacement within that checkpoint/corpus. Partition the 192 fixed analysis queries
by digest into eight disjoint panels of 24. Pair one panel with each update group, so every analysis
query is evaluated once per checkpoint and five times overall. Preserve canonical query IDs because
query effects are crossed with checkpoint effects in uncertainty estimation. This yields 40 update
groups and 960 evaluation-query records per corpus before numerical exclusions.

Within each 24-query panel, the first 12 IDs under a second fixed digest
`SHA256("paper1-fpd-role-v1" + corpus + qid)` are `frontier_design`; the remaining 12 are
`effect_holdout`. All-24 and design-only frontiers are descriptive. For primary H1, construct $S$
and a shared witness only on `frontier_design`, then evaluate the frozen witness and exact KD ray only
on `effect_holdout`. FPD construction, basis construction, constraint selection, and hyperparameters
may use only `frontier_design`; H3/H4 closure, crossings, and retrieval utility are evaluated only on
`effect_holdout`. Roles never change after an outcome.

The repeated on-policy F11 trajectory is a prospectively narrowed development subset, not all 80
groups: use only panel/update-group index 0 for each of five checkpoints and two corpora (10 matched
trajectory units). Each unit trains on its 12 `frontier_design` queries, evaluates its 12
`effect_holdout` queries, uses current-policy $K=32$, three arms, and 20 updates. The charged maximum
is therefore $10\times3\times20\times12\times32=230{,}400$ teacher-pair opportunities before cache
reuse. The group component of uncertainty is degenerate in this stage and must be labeled so; F11
can support exploratory retention evidence, but not a population or final training claim.

Student inputs are truncated to 512 tokens. Primary-teacher content is truncated to fit a total
length of 1024 tokens while preserving the complete official prefix and suffix. Embedding inference
uses batches of 32 and primary-teacher inference begins at batch 16 with deterministic OOM backoff
recorded as a runtime deviation. These engineering constants may be reduced for memory, never changed
in response to a scientific outcome.

---

## 3. Mathematical setup

Let $\mathcal D$ be a fixed corpus. The frozen normalized embedding of document $d$ is
$v_d\in\mathbb S^{h-1}$. The normalized query embedding is
$u_q(\theta)\in\mathbb S^{h-1}$, where $\theta$ denotes the declared trainable query parameters.
The retrieval score is

\[
s_\theta(q,d)=u_q(\theta)^\top v_d.
\]

Retrieval temperature is irrelevant to ordering and is not included in boundary formulas.
Temperatures $\tau_T$ and $\tau_S$ appear only in the distillation distributions. The supervised
warm/update loss uses its separately frozen temperature $\tau_{\rm sup}=0.05$.

Let $\pi_q(u)$ be the deterministic full-corpus total order and let $L_N(q,u)$ be its ordered
top-$N$ tuple.

### 3.1 Teacher distributions and the direct latent KD direction

On candidate support $C_q$, let

\[
p_T(d\mid q)=\operatorname{softmax}_{d\in C_q}(t_{qd}/\tau_T),\qquad
p_S(d\mid q)=\operatorname{softmax}_{d\in C_q}(u_q^\top v_d/\tau_S).
\]

For forward KL $D_{\rm KL}(p_T\Vert p_S)$, the negative gradient in the tangent space of the
normalized query is

\[
d_q^{\rm KD}
=\frac{1}{\tau_S}P_{u_q}^{\perp}
  \sum_{d\in C_q}\bigl(p_T(d\mid q)-p_S(d\mid q)\bigr)v_d,
\qquad P_{u_q}^{\perp}=I-u_qu_q^\top.
\]

The factor $1/\tau_S$ is included in $d_q^{\rm KD}$. It must not be multiplied into a boundary
threshold a second time.

Temperatures are selected separately on calibration queries by a frozen log-spaced grid minimizing
pairwise logistic NLL on qrel-ordered pairs. Matching teacher and student mean entropy is not the
calibration rule. Temperature changes can change the magnitude and direction of $d_q^{\rm KD}$, so
no percentile-ratio invariance is assumed.

### 3.2 Knowledge units

For a declared support $S_q\in\{C_q,U_q\}$, define

\[
H_q(S_q)=\operatorname{TopN}_{S_q}(s_\theta)\cup
          \operatorname{TopN}_{S_q}(t).
\]

After the supervised-only cloned branch described in Section 5, a target knowledge unit is a strict
teacher/student inversion

\[
\kappa=(q,a,b)\in\mathcal K_q(S_q)
\]

such that $a,b\in H_q(S_q)$, $t_{qa}>t_{qb}+\epsilon_T$, and

\[
m_\kappa=s_{\tilde\theta}(q,b)-s_{\tilde\theta}(q,a)>\epsilon_S,
\]

where $\tilde\theta$ is the supervised-only post-step parameter state. The tolerances
$\epsilon_T,\epsilon_S$ are numerical tie tolerances frozen in F0 from calibration precision audits,
not tuned to improve results.

For this run, freeze $\epsilon_T=0.25$ in raw primary-teacher yes-minus-no logit units and
$\epsilon_S=10^{-6}$ in float32 cosine-score units. The teacher floor is deliberately conservative
for bf16 final logits; the student floor covers normalized float32 dot-product noise. F2 must still
report duplicate-evaluation differences, but observed scientific outcomes may not relax these floors.

Primary residuals weight every eligible pair equally. Teacher-confidence weighting is a sensitivity
analysis only. On qrel-comparable pairs, label the teacher target as qrel-consistent,
qrel-inconsistent, or qrel-unknown. A teacher-beneficial event is not automatically qrel-beneficial.

Define the natural-support exposure ratio

\[
E_C=\frac{\sum_q|\{\kappa\in\mathcal K_q(U_q):a,b\in C_q\}|}
          {\sum_q|\mathcal K_q(U_q)|}.
\]

This is judged/audit-pool exposure, not full-corpus teacher exposure.

The primary teacher gate and every H1--H5 residual use the **natural current-policy support**
$C_q$. Accordingly, unless a formula is explicitly labeled as an audit-pool sensitivity,
$\mathcal K=\bigcup_q\mathcal K_q(C_q)$. The expanded $U_q$ is used only to estimate conditional
exposure and to test whether conclusions change when additional teacher preferences are made
visible. Results on $U_q$ cannot replace a failed $C_q$ gate.

---

## 4. Exact ordered-ranking geometry

### Theorem 1 — tangent KL direction

Under the distributions in Section 3.1, the negative gradient of
$D_{\rm KL}(p_T\Vert p_S)$ with respect to an unconstrained query vector is

\[
\frac{1}{\tau_S}\sum_{d\in C_q}(p_T(d\mid q)-p_S(d\mid q))v_d.
\]

For a normalized embedding, its first-order feasible component is the tangent projection shown in
Section 3.1.

**Proof sketch.** Differentiate log-softmax student scores, use
$\sum_d(p_T(d)-p_S(d))=0$, and apply the differential of $x/\|x\|$ at a unit vector,
$P_u^\perp$. This theorem concerns a direct latent gradient. It does not state that a shared neural
optimizer realizes independent query movements.

### Theorem 2 — exact ordered top-$N$ boundary path on a latent ray

Fix a query, normalized document vectors, $u\in\mathbb S^{h-1}$, and a tangent direction
$d\in T_u\mathbb S^{h-1}$. Let

\[
u_\alpha=\frac{u+\alpha d}{\|u+\alpha d\|},\qquad \alpha\in[0,H],
\]

and assume $u+\alpha d\ne0$ throughout the horizon. For documents $a,b$, write
$\Delta_{ab}=v_a-v_b$, $m_{ab}=u^\top\Delta_{ab}$, and
$c_{ab}=d^\top\Delta_{ab}$. Then

\[
\operatorname{sign}\bigl(s_a(u_\alpha)-s_b(u_\alpha)\bigr)
=\operatorname{sign}(m_{ab}+\alpha c_{ab}).
\]

If $c_{ab}\ne0$, the pair has at most one boundary

\[
\alpha_{ab}=-\frac{m_{ab}}{c_{ab}}.
\]

Under generic position—no initial ties and no simultaneous positive pair boundaries—the full order,
and therefore its ordered top-$N$, is constant on every open interval between sorted positive
boundaries. At a boundary, the tied documents are adjacent in the order immediately before the
event. The ordered top-$N$ changes exactly when either:

1. both tied documents are currently in top-$N$, producing an internal swap; or
2. exactly one is currently in top-$N$, producing a membership change.

Thus a sweep over the finite positive pair boundaries yields the exact ordered top-$N$ path, the
first ordered change, the first membership change, the first teacher-beneficial change, and the first
teacher-harmful change.

**Proof.** The common normalization denominator is strictly positive, so it cancels from every
pairwise comparison. Each numerator is affine in $\alpha$. A total order can change only at a pair
tie. With no simultaneous ties, two tied items have no third item at the same score and are adjacent.
The two cases above are precisely the adjacent transpositions that alter the ordered top-$N$.

This result is exact on the prescribed latent ray. There is no $O(\alpha^2)$ normalization error.
It is not an exact theorem about the path of a nonlinear encoder under AdamW.

**Corollary 2.1 (deterministic simultaneous-event extension).** At a boundary value
$\alpha_0$ shared by several pair roots, form every connected component of documents whose affine
numerators tie at $\alpha_0$.  The order immediately to the right of the boundary is obtained within
each component by decreasing slope $d^\top v_d$; equal slopes denote coincident affine lines and use
the frozen document-ID tie rule.  Disjoint tied components at the same $\alpha_0$ must be processed
in one event batch before the ordered prefix is compared with its left limit.

**Justification.** For tied documents $a,b$ and sufficiently small $\varepsilon>0$, their score
difference at $\alpha_0+\varepsilon$ is
$\varepsilon d^\top(v_a-v_b)$.  Components at distinct tied scores cannot interact in a small
neighborhood, while every simultaneous relation inside one component is resolved by these slopes.
Thus batching all components gives the exact right-limit total order.  Sequentially discarding a
second root merely because it has the same $\alpha_0$ is incorrect.  F5 includes a frozen synthetic
regression with two disjoint crossings at the same boundary and checks the complete interval path,
not only individually recorded events.

### Theorem 3 — finite-horizon exterior certificate

Let $G_{\max}=\max_d\|v_d\|$ and $B=H\|d\|G_{\max}$. If an exterior document $e$ starts more than
$2B$ in raw cosine numerator below the initial $N$-th document, then $e$ cannot enter top-$N$
for any $\alpha\in[0,H]$.

**Proof sketch.** For every document,

\[
|\alpha d^\top v_d|\le H\|d\|G_{\max}=B.
\]

An exterior document can rise by at most $B$, while each initial top-$N$ document can fall by at
most $B$. A gap greater than $2B$ cannot close. Because the ranking denominator is common and
positive, raw numerators suffice.

This certificate is exact only for the declared finite horizon $H$. Any shortlist used by the
notebook must record $H$, its band, and a full-corpus audit of excluded documents.

### Event labels

For each actual adjacent transposition, label the new pair order as:

- teacher-beneficial, teacher-harmful, or teacher-unknown/tied;
- qrel-beneficial, qrel-harmful, qrel-neutral, or qrel-unknown;
- internal top-10 swap or membership change.

“Any crossing” is not a utility claim. Set membership, ordered ranking, teacher preference, and qrel
utility must be reported separately.

---

## 5. The causal KD increment and common budgets

### 5.1 Frozen supervised and KD losses

For each calibration update query, let $P_q$ be all its judged-positive documents and let
$A_q=C_q\cup P_q$, with duplicate document IDs removed. The supervised loss is the multi-positive
log-softmax

\[
\ell_{\rm sup}(q)
=-\log\frac{\sum_{d\in P_q}\exp(s_\theta(q,d)/\tau_{\rm sup})}
                 {\sum_{d\in A_q}\exp(s_\theta(q,d)/\tau_{\rm sup})}.
\]

The separately frozen (\tau_{\rm sup}=0.05) matches checkpoint warming; the calibrated
(\tau_S) is reserved for the student distribution in the KD term and the direct latent KD
direction. This distinction is scientifically material because clipping couples the supervised and
KD gradients.

Forced positives are used only in this supervised support and in the explicitly labeled audit pool;
they never become natural candidates. The KD loss is exactly
$D_{\rm KL}(p_T(\cdot\mid q)\Vert p_S(\cdot\mid q))$ on the untouched natural $C_q$. The full branch
uses the mean of $\ell_{\rm sup}+\ell_{\rm KD}$ and the supervised branch uses the mean of
$\ell_{\rm sup}$, with unit KD coefficient. Both branches use the frozen optimizer and clipping rule
from Section 2.5.

### 5.2 Realized incremental update

For each batch, start from one frozen checkpoint and clone parameters, optimizer state, scaler state,
RNG state, dropout masks, candidates, and teacher logits.

- The supervised branch takes one complete supervised-only optimizer step and ends at
  $\tilde\theta$.
- The full branch takes one complete supervised-plus-KD optimizer step from the identical initial
  state and ends at $\theta^{+}_{\rm full}$.
- The realized incremental KD parameter displacement is

\[
p_{\rm KD}=\theta^{+}_{\rm full}-\tilde\theta.
\]

This difference includes the actual effects of the frozen AdamW state, preconditioning, weight
decay, clipping, and mixed precision. It is not assumed to equal a sum of independent query steps.
The local Jacobian $J_q$ and ranking deficits are evaluated at $\tilde\theta$. The exact observed
causal outcome compares $u_q(\theta^{+}_{\rm full})$ with $u_q(\tilde\theta)$.

### 5.3 Budget gauge

For a batch displacement $Z=(z_q)_{q\in B}$, define

\[
\|Z\|_{\mathcal B}
=\max\left\{
\sqrt{\frac1{|B|}\sum_q\|z_q\|_2^2},
\frac{1}{2}\max_q\|z_q\|_2
\right\}.
\]

This simultaneously controls RMS movement and prevents an oracle from spending the entire budget on
one query. Define

\[
\rho_{\rm KD}=\|(J_qp_{\rm KD})_q\|_{\mathcal B},\qquad
r_{\rm KD}=\|p_{\rm KD}\|_2.
\]

The frozen budget multipliers are

\[
\beta\in\{0,0.25,0.5,1,2\},\qquad
\rho_\beta=\beta\rho_{\rm KD},\quad r_\beta=\beta r_{\rm KD}.
\]

Every regime uses the same output budget. Shared parameter updates additionally satisfy
$\|p\|_2\le r_\beta$. The realized KD ray is feasible by construction. Concentration statistics are
reported even though the gauge controls them.

Budgets are defined from the complete cloned-branch increment, not from an ambiguous global learning
rate and not from an old MiniLM crossing curve.

---

## 6. Distillability residual frontiers

All local displacements are tangent displacements. For query $q$, let
$T_q=T_{u_q(\tilde\theta)}\mathbb S^{h-1}$.

### 6.1 Feasible sets

Independent latent set:

\[
\mathcal F_{\rm latent}(\beta)
=\left\{Z=(z_q):z_q\in T_q,
\|Z\|_{\mathcal B}\le\rho_\beta\right\}.
\]

Because ReFIT already updates each test query directly with the same forward-KL signal, include the
nonnegative direct-KD cone

\[
\mathcal F_{\rm latentKD}(\beta)
=\left\{Z=(\alpha_q d_q^{\rm KD})_q:\alpha_q\ge0,
\|Z\|_{\mathcal B}\le\rho_\beta\right\}.
\]

It supplies the valid comparison $R_{\rm latent}\le R_{\rm latentKD}$ and a ReFIT-like empirical
trajectory under the same output budget. It is not inserted between the shared feasible sets: its
independent per-query coefficients generally make it incomparable with $\mathcal F_{\rm enc}$.
Neither Theorem 1 nor improvement after this free latent update is a novelty claim.

Full shared-linear set:

\[
\mathcal F_{\rm enc}(\beta)
=\left\{Z=(J_qp)_q:
\|Z\|_{\mathcal B}\le\rho_\beta,
\|p\|_2\le r_\beta\right\}.
\]

Declared parameter-subspace set, if implementation restricts $p\in S$:

\[
\mathcal F_{{\rm enc},S}(\beta)
=\left\{Z=(J_qp)_q:p\in S,
\|Z\|_{\mathcal B}\le\rho_\beta,
\|p\|_2\le r_\beta\right\}.
\]

Realized KD ray:

\[
\mathcal F_{\rm KD}(\beta)
=\left\{Z=(J_q\alpha p_{\rm KD})_q:
0\le\alpha\le\beta\right\}.
\]

Any subspace $S$ used for a frontier must contain $p_{\rm KD}$; otherwise even the restricted
nesting result below does not hold.

The H100 notebook is frozen to the restricted shared problem, not the full 0.6B-parameter frontier.
For each update group, construct $S$ without holdout outcomes as follows. Put $p_{\rm KD}$ first.
Sort the 12 `frontier_design` queries by the role digest and form six consecutive two-query blocks.
For each block, add the negative parameter gradient at $\tilde\theta$ of the mean active target hinge,
first normalizing each query's hinge sum by its number of knowledge units. Perform deterministic
modified Gram--Schmidt with float64 chunked inner products in that order, dropping a new vector only
when its post-projection norm is below $10^{-10}$ times its original norm. The resulting dimension is
at most seven. Verify the relative projection error of $p_{\rm KD}$ into $S$ is at most $10^{-6}$.

This construction uses design-query teacher units to provide strong but fixed shared directions. It
does not identify the full coupling gap. Every artifact must be named `enc_S`, report the realized
dimension and Gram error, and use only $G_{\rm coupling}^{\rm UB}(S)$ and
$G_{\rm objective}^{\rm LB}(S)$. The full shared problem is `NOT RUN — COMPUTE SCOPE`, not a failed
solver and not evidence of unreachability.

### 6.2 Primary residual

For a target unit $\kappa=(q,a,b)$, let $A_\kappa=v_a-v_b$. For any feasible set
$\mathcal F$, define

\[
R_{\mathcal F}(\beta)
=\min_{Z\in\mathcal F(\beta)}
\sum_{\kappa\in\mathcal K}
\left[m_\kappa-A_\kappa^\top z_q\right]_+.
\]

Let $R_0=\sum_\kappa m_\kappa$ and report normalized residual
$\bar R_{\mathcal F}=R_{\mathcal F}/R_0$. If $R_0=0$, the target-knowledge gate fails.

The primary problem is convex for the latent and linearized shared sets. The notebook must report
constraint violation and a primal-dual gap or another solver certificate. Merely finding a good
primal update does not identify the full shared frontier.

### Theorem 4 — residual nesting

If the full shared set is solved and $p_{\rm KD}$ is defined as above, then

\[
R_{\rm latent}(\beta)
\le R_{\rm enc}(\beta)
\le R_{\rm KD}(\beta).
\]

If only a subspace $S\ni p_{\rm KD}$ is solved, then

\[
\boxed{
R_{\rm latent}(\beta)
\le R_{\rm enc}(\beta)
\le R_{{\rm enc},S}(\beta)
\le R_{\rm KD}(\beta).}
\]

**Proof.** The feasible sets are nested in the reverse order:

\[
\mathcal F_{\rm KD}
\subseteq\mathcal F_{{\rm enc},S}
\subseteq\mathcal F_{\rm enc}
\subseteq\mathcal F_{\rm latent}.
\]

Minimizing the same objective over a larger set cannot increase its optimum.

### 6.3 Identified gaps and subspace bounds

When the full shared problem is solver-certified, define

\[
G_{\rm coupling}(\beta)
=\frac{R_{\rm enc}(\beta)-R_{\rm latent}(\beta)}{R_0},
\qquad
G_{\rm objective}(\beta)
=\frac{R_{\rm KD}(\beta)-R_{\rm enc}(\beta)}{R_0}.
\]

If only $S$ is solved, then

\[
\frac{R_{{\rm enc},S}-R_{\rm latent}}{R_0}
\]

is an **upper bound** on the true coupling gap, while

\[
\frac{R_{\rm KD}-R_{{\rm enc},S}}{R_0}
\]

is a **lower bound** on the true objective gap. A positive subspace-to-latent difference does not
identify shared-encoder coupling. The paper and artifacts must use notation such as
$G_{\rm coupling}^{\rm UB}(S)$ and $G_{\rm objective}^{\rm LB}(S)$.

There is a useful one-sided numerical refinement. Let $U_{{\rm enc},S}$ be the objective of any
constraint-feasible subspace update, so $R_{{\rm enc},S}\le U_{{\rm enc},S}$. If the one-dimensional
KD ray is minimized exactly by enumerating its interval endpoints and all hinge breakpoints, then

\[
\frac{R_{\rm KD}-U_{{\rm enc},S}}{R_0}
\le
\frac{R_{\rm KD}-R_{{\rm enc},S}}{R_0}
\le G_{\rm objective}.
\]

Thus a positive feasible-witness value is already a conservative objective-gap lower bound; it does
not rely on treating an approximate SCS dual value as a formal certificate. No analogous shortcut
makes $U_{{\rm enc},S}-U_{\rm latent}$ a coupling upper bound, because that expression would require
a valid lower bound on the latent optimum. Solver primal/dual residuals and gaps are still required
before calling the numerical solutions optimal frontiers.

The primary H1 witness is cross-fitted. Let $c_{\rm design}$ be the shared coordinates solved using
only the 12 `frontier_design` queries, and let $c_{\rm KD}$ denote the ordinary KD coordinates. On
the disjoint 12-query holdout, freeze

\[
c_\gamma=c_{\rm KD}+\gamma(c_{\rm design}-c_{\rm KD}),
\]

where $\gamma$ is the largest value in $[0,1]$ satisfying the holdout output gauge and the common
parameter/safety constraints. The feasible set is convex and contains $c_{\rm KD}$, so its
intersection with this line is a closed interval containing zero in $\gamma$ coordinates. The
notebook finds the endpoint by deterministic bisection and verifies feasibility afterward. Scaling
from the zero vector is forbidden because the affine safety halfspace need not contain zero. H1 uses
exact holdout $R_{\rm KD}$ minus the residual of this frozen feasible witness. A holdout-optimized
subspace solution is secondary/descriptive and cannot replace the cross-fitted witness test.

### 6.4 Ranking-effect curves

For every optimized displacement, apply the latent retraction

\[
\operatorname{Retr}_{u_q}(z_q)=\frac{u_q+z_q}{\|u_q+z_q\|}
\]

or the actual parameter perturbation, retrieve against the full frozen corpus, and report:

- ordered top-10 changes;
- membership changes;
- teacher-beneficial, teacher-harmful, and unknown events;
- qrel-beneficial, qrel-harmful, neutral, and unknown events;
- pair satisfaction;
- nDCG@10, Recall@100, and MRR@10.

The optimized hinge residual is not nDCG. Residual improvement neither guarantees nor is necessary
for nDCG improvement. The achieved ranking curves are empirical outcomes, not exact maxima of nDCG.
No theorem in this protocol promises retrieval improvement.

---

## 7. Shared-linear transport and its limits

### Theorem 5 — local encoder remainder

Assume the normalized query encoder is twice differentiable on the segment
$\{\tilde\theta+tp:0\le t\le1\}$ and its Jacobian is $L_q$-Lipschitz there. Then

\[
u_q(\tilde\theta+p)=u_q(\tilde\theta)+J_qp+r_q(p),
\qquad
\|r_q(p)\|\le\frac{L_q}{2}\|p\|^2.
\]

For a document pair $a,b$,

\[
\left|
[s_a-s_b](\tilde\theta+p)
-\left([s_a-s_b](\tilde\theta)+(v_a-v_b)^\top J_qp\right)
\right|
\le
\frac{L_q}{2}\|v_a-v_b\|\|p\|^2.
\]

**Proof sketch.** Apply Taylor's theorem with integral remainder to the normalized encoder, then
Cauchy-Schwarz to the pairwise score.

If a valid upper bound on $L_q$ is available, this gives sufficient crossing and non-crossing
certificates. The pilot does not assume such a global bound is known. It empirically audits JVP
fidelity over the frozen budget grid. Empirical agreement supports a local approximation; it is not
a mathematical certificate outside the tested radius.

### 7.1 Required transport audit

For every analyzed batch and budget multiplier, compare JVP predictions with the actual cloned
parameter perturbation. Report:

- score-change relative MSE and calibration slope/intercept;
- ordered-change sensitivity, specificity, balanced accuracy, and confusion matrix;
- the same metrics separately for teacher-beneficial and teacher-harmful changes;
- boundary-depth error conditional on a crossing;
- results by corpus, dimension, and budget.

Raw agreement is prohibited because unchanged rankings can dominate. Evaluation queries do not
create additional independent training trajectories; queries are nested within update groups and
checkpoints in the uncertainty analysis.

If the audit fails at $\beta=1$, the protocol permits one predeclared fallback: restrict the local
frontier claim to $\beta\le0.5$ and rerun the gate. If it also fails there, the shared-linear paper
claim is killed. No smaller radius may be selected after inspecting additional outcomes.

---

## 8. Causal intervention, conditional on an objective gap

Only if the objective-gap gate passes, solve a **Frontier Projection Distillation** update:

\[
p^*=\arg\min_p
\sum_{\kappa\in\mathcal K}
[m_\kappa-A_\kappa^\top J_qp]_+
+\lambda\|p-p_{\rm KD}\|_2^2
\]

subject to the same output and parameter budgets and a frozen supervised-loss safety constraint. The
intervention may use the full shared solver or a declared subspace $S$. If it uses $S$, it is named
FPD-$S$, and all gap-closure denominators use the corresponding identified lower bound.

The safety constraint is fixed before outcomes are observed.  On the same calibration update batch
used to define $p_{\rm KD}$, evaluate

\[
g_{\rm sup}=\nabla_\theta L_{\rm sup}(\tilde\theta).
\]

FPD must be no worse than the ordinary-KD witness under the first-order supervised objective:

\[
\boxed{g_{\rm sup}^{\top}(p-p_{\rm KD})\le 0.}
\]

This uses only the already frozen calibration update group; it never reads an analysis holdout.
It includes $p_{\rm KD}$ as a feasible witness by equality.  After applying the updates, the notebook
must also report the nonlinear audit
$L_{\rm sup}(\tilde\theta+p)-L_{\rm sup}(\tilde\theta+p_{\rm KD})$; a value above $10^{-4}$ is a
safety failure, not grounds for relaxing the constraint.

For a (not necessarily exactly orthonormal) basis matrix $B$ with $p=Bc$, set
$G=B^\top B$ and $a=B^\top g_{\rm sup}$.  The subspace implementation must therefore use
$a^\top c\le a^\top c_{\rm KD}$, parameter norm $c^\top Gc$, and proximal term
$(c-c_{\rm KD})^\top G(c-c_{\rm KD})$.  Replacing the last expression by an unweighted coordinate
norm is allowed only after certifying $\lVert G-I\rVert_{\max}\le10^{-6}$.

The one-step causal arms are:

1. supervised only;
2. uniform listwise KD;
3. uniform KD matched to FPD's realized output-space budget;
4. FPD or FPD-$S$;
5. a permuted-constraint/weight control with identical marginal statistics.

All arms use identical initial parameters, full optimizer state, batch, natural candidates, teacher
logits, dropout masks, RNG state, and teacher-call count. ANKD is not a primary arm.

FPD is fitted only to the `frontier_design` half of each assigned analysis panel and applied once to
the shared model. Every causal and retrieval endpoint is computed on that panel's
`effect_holdout` half, which is disjoint from the calibration update batch and the FPD objective.
Using holdout teacher units, qrels, Jacobians, thresholds, or losses to construct or tune FPD is a
blocking leakage failure.

The frontier-specific contrast uses a frozen design-only ray rule. Let (c^*) be the declared
subspace coordinates of the shared target and, for every design knowledge unit with positive ray
effect (e_\kappa=A_\kappa^\top J_qp(c^*)>0), form the predicted root
(a_\kappa=m_\kappa/e_\kappa). With \(\delta\) fixed at 0.025, retain roots in
([\delta,1-\delta]), take their median (a_0), and compare the paired parameter rays
((a_0-\delta)c^*) and ((a_0+\delta)c^*). Both rays must pass the same safety and trust-region
checks. If no eligible design root exists, the frontier-specific part of H3 fails; an anchor may not
be chosen from holdout crossings. This contrast is then evaluated only on `effect_holdout` queries.

The local convex objective gives a surrogate-dominance result only when the measured
\(p_{\rm KD}\) satisfies the same safety and trust-region constraints. This is guaranteed directly
at \(\beta=1\) only after the feasibility audit; for \(\beta<1\), the scaled ray must be checked
again. Under those conditions the exact optimum cannot have higher local residual than the included
KD witness. It gives no nDCG guarantee, and solver error plus neural nonlinearity can eliminate the
advantage after application.

The five arms above are sufficient for the **cross-query causal mechanism** claim, not for a
competitive method claim. As defined here, FPD is still an analysis-time oracle because it consumes
teacher units and Jacobians from `frontier_design` queries. It cannot be called a deployable training
method. A later method study must first learn and freeze a routing rule on calibration data, then
apply that rule without reading any analysis-query teacher unit, qrel, Jacobian, or frontier target.
Before using the label “method contribution,” that study's budget-matched panel must also add
MarginMSE, centered all-pairs PairMSE, score-stratified candidate sampling, and CL-DRD (or a frozen
faithful same-loop analogue). PairDistill and ADAM may be named only if their pairwise teacher and
dark-example/self-paced components are implemented faithfully. Otherwise the decision ledger can
award measurement plus causal probe, but not measurement and method.

---

## 9. Hypotheses, gates, and kill rules

All confidence bounds below are cluster-aware and computed separately by corpus before a fixed
equal-corpus macro is reported. Because the same 192 analysis query IDs recur at five independently
warmed checkpoints, uncertainty uses a crossed multiway bootstrap: resample checkpoint seeds;
resample update groups within each sampled checkpoint; independently resample canonical query IDs;
and give each record the product of its checkpoint/group and query multiplicities. A naive query-row
bootstrap or a purely nested query-within-group bootstrap is forbidden. Two fixed corpora do not
justify inference to a population of domains.

H1 is the exception because each residual is a jointly budgeted group functional. Its primary table
contains one atomic 12-query holdout witness/KD-ray record per checkpoint--group cell. H1 resamples
checkpoint occurrences and independently resamples the eight group/panel cells within each sampled
checkpoint; it never bootstraps fixed per-query contributions from a solution optimized jointly on
the original 12 queries. The exact KD ray and witness residual are recomputed only if query weights
are resampled. Per-query H2/G8 and intervention endpoints retain the crossed canonical-query
multiplicity scheme, with the outer refitting rule stated under H2.

### 9.1 Blocking implementation and validity gates

| ID | Gate | Pass condition | Failure action |
|---|---|---|---|
| G0 | Provenance | approved H100 sm90 or RTX PRO 6000 Blackwell Server sm120 with >70 GiB and native Torch architecture support; frozen notebook build ID/SHA/cell manifest and model revisions; protocol/config/archive hashes; forbidden corpora absent | stop |
| G1 | Model semantics | primary reranker raw logits numerically match the official implementation within the F0 bf16 tolerance and Spearman \(\ge0.99\); MRL vectors have unit norm | stop |
| G2 | Teacher validity | on natural \(C_q\) for each analysis corpus, candidate-conditioned teacher-minus-student nDCG@10 point estimate \(\ge0.020\) and one-sided 95% LCB \(>0\); qrel-pair accuracy LCB \(>0.5\). \(U_q\) is reported as sensitivity only | stop; do not swap teacher |
| G3 | Target mass | at least 100 eligible knowledge units and 50 affected analysis queries per corpus | stop or collect a new separately specified development corpus |
| G4 | Ordered boundary engine | 100% below/above-boundary agreement on all nondegenerate cases; numerical exclusions <1%; zero finite-horizon shortlist violations | fix implementation before continuing |
| G5 | Clone determinism | duplicate control branch bit-identical in parameters and outputs on the same device | stop |
| G6 | Shared transport | at \(\beta=1\), score relative MSE \(\le0.20\); calibration slope in \([0.8,1.2]\); absolute intercept \(\le0.1\) observed score-change SD; beneficial-crossing balanced accuracy \(\ge0.70\), sensitivity and specificity each \(\ge0.60\); and Brier score improves over a no-change predictor, on both corpora | restrict once to \(\beta\le0.5\); if still failed, kill shared-linear claim |
| G7 | Solver validity | constraint violation and relative primal-dual gap each \(\le10^{-3}\); numerical residual nesting holds | stop or label only a non-frontier heuristic result |
| G8 | Teacher-to-qrel event validity | teacher-beneficial crossings have qrel-benefit odds ratio point estimate >1 and 95% LCB >1 on the qrel-comparable subset, fixed macro; inconsistency reported by corpus | if failed, teacher frontier cannot stand in for retrieval utility |

The bf16 max-absolute raw-logit tolerance in G1 is frozen at $0.75$ on the two official model-card
examples; rank order must match exactly and Spearman must be $1.0$ on that two-item parity probe.
It cannot be expanded after seeing analysis outputs. Duplicate runs through the notebook wrapper must
be bit-identical; this stricter duplicate condition is distinct from cross-wrapper parity.

### 9.2 Scientific hypotheses

At the ordinary-KD budget $\beta=1$:

**H1 — nontrivial local distillability loss.** At least one of the following holds on both corpora:

- a solver-certified full coupling gap $G_{\rm coupling}\ge0.10$ with 95% LCB $>0$; or
- an objective gap $G_{\rm objective}\ge0.10$ with 95% LCB $>0$; or, under a declared subspace,
  the valid lower bound $G_{\rm objective}^{\rm LB}(S)\ge0.10$ with 95% LCB $>0$. The latter may use
  the still more conservative exact-KD-minus-feasible-subspace-witness construction in Section 6.3.

A positive $G_{\rm coupling}^{\rm UB}(S)$ cannot pass H1 as a coupling result.

**H2 — residual/frontier complementarity and predictive validity.** Fit three frozen predictor
families: residual-only, signed ordered-frontier-only, and their combination. The combined model must
improve held-out proper score over each component alone, and over KL, teacher entropy, student
entropy, gradient norm, and direction-agnostic nearest-boundary distance. The preregistered
continuous endpoint is leave-one-corpus-out \(\Delta R^2\); the crossing endpoint uses
\(\Delta\)Brier score. Each incremental gain requires a 95% LCB \(>0\), accompanied by balanced
accuracy and calibration.

The names above are literal: a residual-only or frontier-only model may contain an intercept and its
named feature, but it may not silently include the baseline covariates. Each listed baseline is fit
as its own one-feature comparator; direction alignment is reported descriptively and is not added to
the frozen baseline family. Uncertainty uses an outer crossed bootstrap: every replicate resamples
both the training corpus and held-out corpus under the Section 9.1 topology, refits every model on the
resampled training corpus, and evaluates paired scores on the independently resampled held-out
corpus. Bootstrapping fixed out-of-fold predictions is insufficient because it conditions on the
estimated coefficients. Replicates without both binary classes or without a converged fit are
counted and cause H2 to fail if they exceed 1%; they are never silently dropped.

**H3 — causal closure and frontier specificity, conditional on objective room.** The actual
denominator below must be strictly positive with a 95% LCB \(>0\) before closure is reported.
Applied FPD closes at least 25% of the demonstrated objective gap:

\[
\operatorname{Closure}
=\frac{R_{\rm KD}^{\rm actual}-R_{\rm FPD}^{\rm actual}}
       {R_{\rm KD}^{\rm actual}-R_{\rm target}^{\rm actual}}
\ge0.25,
\]

where `target` is the full shared optimum or the declared $S$-restricted optimum. The paired 95%
LCB must exceed zero on both corpora. In addition, the frozen design-derived ray bracket from
Section 8 must produce more qrel-beneficial ordered crossings and positive
\(\Delta\)nDCG@10 just above its anchor than just below it on the paired holdout queries; both
paired LCBs must exceed zero on each corpus.

**H4 — safety.** FPD does not increase qrel-harmful ordered changes and Recall@100 relative to uniform
KD has a 95% LCB above $-0.005$.

**H5 — retention.** The frontier score predicts censored time to and survival of qrel-beneficial
crossings better than the same baselines as H2. The primary survival endpoint is the integrated
Brier score over updates 1--20; its paired improvement requires a 95% LCB \(>0\). The retained
qrel-utility contrast at updates 5 and 20 must also be positive with 95% LCB \(>0\). Immediate
survival and reversions are reported without treating a one-step non-crossing as wasted compute.

### 9.3 Paper and method kill criteria

Kill the Paper 1 direction in its proposed form if any of the following holds:

1. G2 or G3 fails for the fixed primary teacher;
2. G4 cannot be made exact under the predeclared tie policy;
3. G6 fails even at $\beta\le0.5$;
4. both identified normalized gaps are below 0.05 over all nonzero budgets on both corpora;
5. H1 fails after the predeclared sample is complete and its interval excludes a 0.10 gap;
6. G8 fails, and qrel-defined frontiers do not independently show a phenomenon;
7. effects reverse across NFCorpus and SciFact with no preregistered moderator explanation; or
8. H2 and H5 both fail, leaving the frontier unrelated to actual or retained ranking effects.

Values between 0.05 and 0.10 with wide intervals are inconclusive. They permit a prospective sample
expansion specified before new outcomes, not a method run or positive claim.

Kill only the method contribution if:

- the objective gap or its valid lower bound is below 0.10, leaving no demonstrated objective room;
- H3 fails;
- H4 fails; or
- the advantage vanishes in the multi-step current-policy trajectory.

A dominant, solver-certified coupling gap can support a measurement paper even if FPD fails. A large
subspace upper bound cannot do so without solving or tightly bounding the full shared problem.

---

## 10. Exact notebook stages F0–F13

Every stage has a markdown header, explicit input hashes, wall-clock timing, one atomic result JSON,
and a printed `PASS`, `FAIL`, or `NOT RUN — UPSTREAM GATE`. A failed blocking gate prevents all
downstream scientific stages.

### F0 — environment, build, storage, and run-contract freeze

- Start a fresh runtime and set `CUBLAS_WORKSPACE_CONFIG` before importing torch.
- Assert an approved 80 GB-class server profile: NVIDIA H100 capability `(9,0)` with native `sm_90`,
  or NVIDIA RTX PRO 6000 Blackwell Server Edition capability `(12,0)` with native `sm_120`; require
  VRAM above 70 GiB, deterministic algorithms, and bf16/no-FP8 execution. Record the exact profile
  and never pool timing or numerical measurements across device profiles.
- Assert the frozen `NOTEBOOK_BUILD_ID`. Before upload, the mechanical builder writes an external
  manifest containing the exact `test.ipynb` SHA-256, protocol SHA-256, source hashes, and per-cell
  hashes; F0 records the matching build ID and F13 joins the runtime bundle to that attestation.
- Read the frozen input archive only from a checksum-verified match found recursively under the
  approved `exploratory_data` roots (`/content/drive/MyDrive/OPD/paper1_routability/exploratory_data`,
  `/content/drive/MyDrive/paper1_routability/exploratory_data`,
  `/content/drive/MyDrive/OPD/exploratory_data`, or `/content/drive/MyDrive/exploratory_data`),
  write results/caches/checkpoints only under
  `/content/drive/MyDrive/OPD/paper1_routability`, verify the archive and every inner file, and
  extract inputs to ephemeral `/content`. Notebook functions and source are never loaded from Drive.
- Freeze query split IDs, prompts, tokenizer settings, max lengths, dtype, dimensions, $K=64$,
  $N=10$, audit-pool construction, temperature grid, tie tolerances, optimizer state source, budget
  grid, solver tolerances, and bootstrap topology.
- Record the protocol-document hash in the complete run configuration and hash that configuration.
- Assert that no forbidden dataset path exists in the loaded configuration.

**Gate:** runtime portion of G0; model-tree provenance is completed in F2.  
**Artifacts:** external `notebook_build_manifest.json` and SHA sidecars; runtime `environment.json`.

### F1 — sealed train-only data firewall and deterministic splits

- Parse only `qrels/train.tsv`; dev/test qrels remain opaque archive bytes and are never loaded.
- Hash-split eligible query IDs before joining query text or grades, then freeze 96 calibration and
  192 analysis IDs per corpus plus the independent 12/12 panel roles.
- Load the two allowed corpora and materialize deterministic BM25, exact retrieval, metric, and
  crossed-bootstrap primitives.

**Gate:** train-only firewall portion of G0.  
**Artifact:** `train_only_splits.json`.

### F2 — immutable model snapshots, semantics, base documents, and warm checkpoints

- Download the frozen primary model revisions only to ephemeral `/content`; hash every material model
  and tokenizer file. The BGE weights remain deferred until F12.
- Verify query/document serialization, last-token pooling, and slice-then-renormalize semantics.
- Compare primary-teacher raw logits against the official wrapper, including max-absolute error,
  rank order, Spearman, duplicate inference, and preserved suffix.
- Run duplicate full backward/AdamW controls and require bit-identical parameters and outputs.
- Encode every corpus document once at native 1024 and derive MRL-256 only by slicing that exact
  cached vector and renormalizing.
- Produce the five independent 100-step supervised checkpoints in Section 2.5 and losslessly snapshot
  model, optimizer, scaler, and RNG states.

**Gate:** G1 and completion of G0 model provenance.  
**Artifacts:** model-tree manifests, semantic/duplicate audits, base-document caches, warm checkpoints.

### F3 — per-checkpoint current-policy slates and audit pools

- At every warm checkpoint, encode calibration and analysis queries once at native 1024 and derive
  MRL-256 from the same vector.
- Build exact full-corpus top-64/top-256 with deterministic score/document-ID ties and freeze natural
  $C_q$ before any augmentation.
- Cross-check chunked and unchunked exact top-256 identity on the frozen calibration subset.
- At seed 1103 only, build $U_q$ from dense top-256, BM25 top-256, and train positives for the frozen
  48+48 audit subsample, preserving a source tag for every document.

**Gate:** exact-search identity, MRL single-forward identity, and unit norms.  
**Artifacts:** checkpoint query caches, slates, exact-search audit, audit-source manifest.

### F4 — raw teacher scores, calibration, validity, and preliminary exposure

- Score every unique $(q,d)$ needed by all natural checkpoint slates and the reference $U_q$ audit;
  cache raw yes-minus-no logits by full scoring provenance.
- Calibrate $\tau_T,\tau_S$ separately on calibration qrel pairs using the frozen grid and freeze them
  before analysis-query evaluation.
- Evaluate candidate-conditioned teacher validity on natural $C_q$ across all warm checkpoints;
  $U_q$ remains sensitivity-only.
- Materialize reference/pre-step knowledge and exposure diagnostics. Final target units and G3 are
  deliberately recomputed after the supervised cloned step in F5.

**Gate:** G2.  
**Artifacts:** raw-logit shards, temperature table, natural teacher-validity and $U_q$ sensitivity JSON.

### F5 — post-supervised targets and exact ordered latent-boundary engine

- For every calibration update group, first obtain the paired cloned branches needed to define
  $\tilde\theta$ and $p_{\rm KD}$; recompute all analysis-query target units at $\tilde\theta$.
- Report corpus-level target mass and affected canonical queries, and enforce G3 before claims.
- Enumerate internal top-10 and membership boundaries on full corpus embeddings.
- Sweep events to obtain exact ordered paths and first beneficial/harmful events.
- Verify every nondegenerate boundary at values immediately below and above it.
- Audit the finite-horizon shortlist against full-corpus search.
- Report set-only versus ordered crossing rates; neither is treated as utility by itself.

**Gates:** G3 and G4.  
**Artifacts:** `05_boundary_audit.json`, `05_boundaries.parquet`, ordered-path samples.

### F6 — cloned causal increment and transport audit

- Verify the supervised control clone twice before producing labels.
- Compute complete supervised-only and supervised-plus-KD AdamW branches.
- Store a reproducible specification or lossless cache of $p_{\rm KD}$.
- Compute $J_qp_{\rm KD}$ by JVP without materializing $J_q$.
- Apply actual parameter increments at every budget multiplier and retrieve full corpus.
- Compare predicted and actual score/ranking events, with class-balanced metrics.

**Gates:** G5 and G6.  
**Artifacts:** `06_clone_determinism.json`, `06_transport_validation.json`, direction/JVP caches.

### F7 — independent latent residual frontier

- Solve the convex tangent-space problem for every batch and budget.
- Solve the direct-KD cone restriction and run a budget-matched ReFIT-like forward-KL latent
  trajectory as the mandatory direct-query baseline.
- Record feasibility, objective, convergence, displacement concentration, and solution hashes.
- Retract solutions to the unit sphere and run exact full-corpus retrieval.

**Gate:** latent portion of G7.  
**Artifacts:** `07_latent_frontier.parquet`, solver audit, ranking outcomes.

### F8 — shared-linear and KD-ray frontiers

- Solve the full shared-linear problem with JVP/VJP products when feasible.
- If restricted to $S$, prove/check $p_{\rm KD}\in S$, name every output `enc_S`, and emit only the
  bounds in Section 6.3.
- Evaluate the realized KD ray on the same budgets.
- Check residual nesting numerically and apply all selected updates to actual model clones.

**Gate:** G7.  
**Artifacts:** `08_shared_frontier.parquet`, `08_kd_ray.parquet`, `08_solver_audit.json`.

### F9 — gap estimation and scientific kill switch

- Compute all-24 frontiers descriptively, but use only the cross-fitted 12-query holdout feasible
  witness and exact KD ray for the primary H1 objective lower bound.
- Bootstrap H1's atomic checkpoint/group records and per-query endpoints under their distinct frozen
  designs in Section 9.1.
- Report each corpus before the fixed macro.
- Compare teacher-event labels with qrel-event labels.
- Run H1 and G8 before attempting an intervention.

**Gates:** H1 and G8.  
**Artifacts:** `09_gap_analysis.json`, `09_frontiers.png`, `09_gap_decomposition.png`.

### F10 — conditional FPD causal probe

- Run only if an objective gap or valid lower bound is at least 0.10.
- Execute the five paired arms in Section 8 at matched output and parameter budgets.
- Construct the threshold bracket only from design-unit positive roots using the frozen median rule;
  verify both rays are feasible and evaluate them only on `effect_holdout`.
- Measure actual residual closure, ordered events, qrel utility, nDCG@10, Recall@100, and cost.

**Gates:** H3 and H4.  
**Artifacts:** `10_intervention.json`, paired arm table, closure plot.

### F11 — current-policy retention trajectory

- Use only frozen update-group/panel index 0 for each checkpoint and corpus, with $K=32$, as the
  explicitly development-scale 10-unit design in Section 2.5.
- Run supervised-only, uniform KD, and FPD from identical independently initialized/warmed seeds.
- Primary candidate refresh is every update; a lag-5 refresh is a labeled sensitivity analysis.
- Retrieve candidates separately from each arm's current query encoder and cache newly requested
  teacher pairs. Match $K$ and teacher-call opportunity across arms.
- Report time to first beneficial/harmful crossing, survival after 1/5/20 updates, reversions, and
  final retrieval metrics.
- These development-scale trajectories may estimate variance. A final training claim requires at least
  eight matched independent seeds or a larger power-derived count in a separate confirmation.

**Gate:** H5 for mechanism; method claim also requires persistent H3/H4 direction.  
**Artifacts:** `11_retention.json`, `11_survival.png`, trajectory caches.

### F12 — dimension and cross-lab replication

- Repeat F3–F9 at MRL-256.
- Repeat the teacher-dependent portions with `BAAI/bge-reranker-v2-m3` and the Qwen student.
- Freeze the cross-lab revision before access, reproduce its official scoring outputs numerically
  within a predeclared tolerance, and recalibrate it separately on calibration queries.
- Require the same natural-slate G2 point-effect and confidence-bound gate before computing any
  cross-lab frontier.
- Do not use a replication failure to replace the primary teacher or redefine targets.

**Gate:** qualitative scope audit; failures narrow the claim and may trigger the generality kill rule.  
**Artifacts:** `12_dimension_replication.json`, `12_crosslab_replication.json`.

### F13 — final audit and immutable manifest

- Verify every result references exact input/cache hashes and the protocol/config hashes.
- Record every deviation and whether it preceded the affected result.
- Confirm forbidden datasets were never loaded.
- Write a machine-readable gate ledger and a concise README, including nulls and stopped stages.
- Create a SHA-256 manifest covering protocol, configuration, notebook/cell provenance, cache manifests,
  per-stage results, analyses, and figures.

**Artifact:** `manifest.json`, `manifest.sha256`, `README.md`, `gate_ledger.json`.

---

## 11. Artifacts, storage, and cache identity

The run is self-contained in notebook cells. Runtime code is notebook-only under `/content`; there is
no Git clone, repository checkout, or runtime pull. Persistent state lives under:

```text
/content/drive/MyDrive/OPD/paper1_routability/cache/
/content/drive/MyDrive/OPD/paper1_routability/checkpoints/
/content/drive/MyDrive/OPD/paper1_routability/results/<run_id>/
```

Every write is local-first, copied to a `.partial` target, hashed, and atomically renamed. Results
are saved immediately after each stage. The final artifact paths above are logical names within the
run directory; the protocol does not also use a conflicting `artifacts/h100/` destination.

A cache key must include all inputs that can change the value:

- immutable model and tokenizer revisions;
- hashes of model, tokenizer, config, and special-token files;
- query/document prompt and instruction hashes;
- max length, truncation side, padding policy, pooling rule, and chat template;
- dtype and attention implementation;
- MRL dimension and post-slice normalization rule;
- corpus version and ordered query/document ID hashes;
- candidate-policy version and $K$;
- teacher raw-logit extraction rule;
- temperatures for probability caches (raw-logit caches omit temperature but record extraction);
- trainable-parameter mask, optimizer class/state hash, clipping, weight decay, and AMP state;
- `NOTEBOOK_BUILD_ID`, externally computed notebook SHA-256, per-cell source hash manifest, and protocol/config hashes.

Teacher raw logits do not depend only on the textual $(q,d)$ pair; they also depend on the model
revision, tokenizer, prompt, truncation, and extraction rule.

Required final scientific tables/figures are:

1. teacher/qrel target validity and exposure;
2. exact set, ordered, beneficial, and harmful boundary audit;
3. JVP-versus-actual transport calibration;
4. $\bar R_{\rm latent}$, $\bar R_{\rm enc}$ or $\bar R_{{\rm enc},S}$, and
   $\bar R_{\rm KD}$ versus budget;
5. identified gaps or explicitly labeled bounds;
6. achieved ranking-effect curves, separate from residual curves;
7. conditional FPD gap closure and safety;
8. multi-step event survival and reversions;
9. dimension and cross-lab scope replications;
10. wall-clock, peak VRAM, teacher calls, and solver/JVP overhead.

---

## 12. Explicit interpretation limits

1. **Local, not global.** Shared frontiers use the Jacobian at a fixed supervised-branch checkpoint.
   Their relevance outside the validated budget is unknown.
2. **Tangent-space restriction.** Independent movements are tangent vectors followed by spherical
   retraction. Unrestricted Euclidean movements are not a valid oracle for normalized embeddings.
3. **Subspace bounds.** If only $S$ is solved, the apparent coupling gap is an upper bound and the
   objective gap is a lower bound. Coupling is not identified.
4. **No nDCG theorem.** Preference residual and boundary crossing are not retrieval utility. Actual
   exact retrieval and qrels decide utility.
5. **Teacher fallibility.** Teacher-beneficial is not synonymous with relevant. Teacher/qrel
   consistency is a gate and unknown qrels remain unknown.
6. **Audit-pool exposure.** $U_q$ is not a full-corpus cross-encoder ranking. Exposure conclusions
   are conditional on the declared union.
7. **Frozen document index.** The conclusions apply to query-side adaptation with a frozen document
   tower. Trainable document encoders and index lag are outside Paper 1.
8. **One step versus training.** F4–F10 identify an immediate causal/local mechanism. Only F11 tests
   accumulation and retention, and even it is exploratory.
9. **True OPD.** Fixed cloned slates are appropriate for a one-step causal contrast. They do not
   establish an end-to-end on-policy training result; current-arm candidate refresh is required.
10. **No pseudoreplication.** Many queries sharpen query-population estimates but do not replace
    independent training trajectories.
11. **No capacity closure from old diagnostics.** Prior effective-rank and LP artifacts used
    mismatched dimensions/models and relaxed constraints. They may be historical appendix material,
    not evidence that geometry or encoder capacity is closed.
12. **No ANKD guarantee.** Per-example loss weights do not implement independent per-query step sizes
    in a shared neural encoder. ANKD is excluded from the primary protocol.
13. **No temperature-invariance claim.** Temperatures alter the soft distributions and generally the
    KD direction.
14. **Exploratory status.** Passing every gate supports designing a separately preregistered,
    independently seeded confirmation. It does not convert this notebook into confirmation.

---

## 13. Decision ledger

At completion, the README must choose exactly one outcome:

- **GO — measurement and method:** unavailable to this notebook. A later analysis-blind routing
  study must pass H1–H5 and complete the external budget-matched method panel in Section 8.
- **GO — measurement plus causal probe:** H1–H5 pass, but only the five mechanism arms have been
  run; do not claim competitive method superiority.
- **GO — measurement only:** an identified frontier gap and predictive/retention evidence survive,
  but the intervention fails or has no objective room.
- **NARROW:** the result is valid only at one dimension, teacher family, corpus, or local budget;
  state that scope explicitly before further work.
- **INCONCLUSIVE:** intervals include both negligible and material gaps; prospectively expand the
  exploratory sample without a positive claim.
- **NO-GO:** a paper kill criterion in Section 9.3 is met.

The ledger must report failed hypotheses and gates verbatim. No result may be relabeled as a success
because a different, post hoc threshold looks favorable.
