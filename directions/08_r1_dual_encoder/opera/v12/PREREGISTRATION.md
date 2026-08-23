# CSR-OPD / V12 — pre-registration (frozen before the first H1 run)

**Date frozen:** 2026-08-17  
**Working name:** CSR-OPD (Cross-Slate Routability On-Policy Distillation)  
**Do not use:** CR-OPD  

This file is the protocol. After H1 collection starts, numeric thresholds in
§8 are not rewritten. Bugfixes that do not change the scientific object are
allowed. New routers, new candidate samplers, and post-hoc threshold edits
are not.

---

## 0. Research contract

Object of study: **on-policy distillation for dense document retrieval**.

Not in scope: generic SFT+KD, token OPD, RL, teacher-generated trajectories,
FutureBridge/counterfactual autoregressive rollouts, Jacobian/frontier
oracles in the deployed method.

Student induces candidates

\[
C_{\theta_t}(q)=\mathrm{TopK}_{d\in D}\, s_{\theta_t}(q,d).
\]

The frozen teacher scores only documents already visited by the current
student.

**Training-rule bans (hard):**

- no relevance labels in the V12 training rule
- no SFT / contrastive / CE-with-qrels term in the V12 training rule
- no future trajectory simulation
- no oracle Jacobian or score-space frontier optimisation in deployed CSR-OPD

Qrels are used only for scientific evaluation **after** an update has been
constructed (headroom gate, H2 \(Y_{\mathrm{qrel}}\), MS MARCO / TREC / BEIR).

Central hypothesis:

**local OPD learnability ≠ cross-slate OPD routability.**

An OPD update can fit the teacher on the source slate while moving the
shared query encoder in a direction that does not help — and can hurt —
other states visited by the current student.

## 1. Claims we will not make

Retrieval OPD, dynamic retriever–reranker distillation, pairwise reranker
transfer, and selective KD are occupied (Rabtriever, RocketQAv2, PairDistill,
ADAM, TA-OPD). We will not claim first-of any of those.

Novelty object: **the parameter update**, not the candidate, teacher score,
KL magnitude, or ranking pair.

Gap under test:

> Does an actual OPD parameter update learned on one student-retrieved slate
> transfer beneficially to another independently sampled student-retrieved slate?

## 2. Method (deployed)

**Student.** Trainable query encoder, frozen document encoder/index.

\[
q_\theta=f_\theta(q),\quad v_d=g_{\phi_0}(d),\quad
s_\theta(q,d)=q_\theta^\top v_d
\]

(normalized embeddings). \(C_\theta(q)=\mathrm{TopK}\,s_\theta(q,d)\).
Document embeddings are encoded **once** at initialization and never
refreshed in the primary protocol. A shared-tower full-refresh run is a
later ablation only.

**Ordinary retrieval OPD** (reverse KL, OPERA convention):

\[
L_{\mathrm{OPD}}(q)=D_{\mathrm{KL}}(p_S(\cdot\mid q,C)\,\|\,p_T(\cdot\mid q,C)).
\]

Temperatures \(\tau_T,\tau_S\) are fit independently on the **design**
partition so that mean softmax entropy on the model's own Top-\(K\) slate
equals \(H^\star=0.5\log K\), then frozen.

**CSR-OPD.** Minibatch of 64 queries, random split \(A\cap B=\emptyset\),
\(|A|=|B|=32\). Retrieve and teacher-score both slates. Freeze candidates,
teacher logits, and inversion sets \(I_N\) **before** virtual updates.

Virtual AdamW branches (not committed):

\[
(\theta_A^+,\omega_A^+)=U(\theta_t,\omega_t,L_A),\qquad
(\theta_B^+,\omega_B^+)=U(\theta_t,\omega_t,L_B).
\]

Routability

\[
\rho_{A\to B}=\frac1{|B|}\sum_{q\in B}\big[u(q;\theta_A^+)-u(q;\theta_t)\big]
\]

and symmetrically \(\rho_{B\to A}\). Queries with \(|I_N(q)|=0\) are
excluded from the mean; their fraction is logged. If a probe set has no
finite \(u\), \(\rho=\mathrm{NaN}\) and CSR weights fall back to \(0.5/0.5\).

Soft weights (primary method; not a reject/accept gate):

\[
w_A=\frac{e^{\rho_{A\to B}/\tau_\rho}}{e^{\rho_{A\to B}/\tau_\rho}+e^{\rho_{B\to A}/\tau_\rho}},\quad
w_B=1-w_A.
\]

\[
L_{\mathrm{CSR}}=w_A L_A+w_B L_B,\qquad
(\theta_{t+1},\omega_{t+1})=U(\theta_t,\omega_t,L_{\mathrm{CSR}}).
\]

\(w_A,w_B\) are treated as constants (no differentiation through virtual
branches). When \(\rho_A=\rho_B\), \(w=0.5\) and CSR collapses to equal-weight
OPD.

**CSR-Veto** (\(g_t=1[\max(\rho_A,\rho_B)>0]\), skip \(U\) entirely when
\(g_t=0\)) is an ablation only.

**Boundary utility** (\(N=10\)):

\[
I_N(q)=\{(a,b):a\in T_N\setminus S_N,\; b\in S_N\setminus T_N,\; t_a>t_b\}
\]

\[
u(q;\vartheta)=\frac1{|I_N(q)|}\sum_{(a,b)\in I_N(q)}
\sigma\big((s_\vartheta(q,a)-s_\vartheta(q,b))/\tau_r\big).
\]

No qrels in \(I_N\) or \(u\).

## 3. Frozen identities

| Item | Value |
|---|---|
| Design pair (H1/H2) | \(T=\) `BAAI/bge-reranker-v2-m3`, \(S=\) `sentence-transformers/all-MiniLM-L6-v2` |
| Primary pair (Stage 6, after freeze) | \(T=\) `Qwen/Qwen3-Reranker-4B`, \(S=\) `Qwen/Qwen3-Embedding-0.6B` |
| Fallback primary | Qwen3-Reranker-4B → MiniLM-L6-v2 |
| Optional replication | bge-reranker-v2-m3 → `BAAI/bge-small-en-v1.5` |
| \(K\) | 32 |
| \(N\) | 10 |
| Batch | 64 queries, \(A=32\), \(B=32\) (Qwen teacher may use 32/16/16; math unchanged) |
| Optimizer | AdamW, \(\mathrm{lr}=10^{-5}\), \(\beta=(0.9,0.999)\), \(\epsilon=10^{-8}\), \(\mathrm{wd}=0.01\), clip \(=1.0\), **no scheduler** |
| AdamW impl | `foreach=False`, `fused=False` (functional match) |
| \(\tau_r\) | 0.05 |
| \(\tau_\rho\) | 0.05 until H2 passes; then design-only grid \(\{0.01,0.02,0.05,0.1,0.2\}\), then frozen before H3 |
| max seq (student) | 256 |
| max seq (teacher) | 512 |
| checkpoint_every | 500 |
| partition seed | 13 |
| design / confirm sizes | 5,000 / 20,000 queries; remainder = `final_train` |
| confirm seeds (Stage 5) | 13, 17, 29 |
| H1 checkpoints | \(\theta_0\), step 500, 2000, 5000 of **vanilla OPD** on `final_train` |
| H1 episodes / ckpt | 256 (smoke: 16 at \(\theta_0\) only) |
| Virtual AdamW atol | \(10^{-5}\) (Linear unit test); MiniLM integration \(10^{-4}\) |
| Retrieval / utility / teacher | `eval()` + `no_grad()` |
| OPD loss forward | `train()` (dropout allowed on the loss graph only) |

## 4. Data hygiene

- Corpus: full MS MARCO passage collection (8,841,823). No 500k subset for
  the main result. `--max-docs` is smoke-only.
- Train queries: MS MARCO train qrels, **split by qid**.
- Block: official dev, official test, TREC DL 2019/2020 query ids.
- Additionally drop normalized-text duplicates across partitions and vs
  blocked eval text (OPERA `prep_train.norm`).
- Official MS MARCO dev and TREC DL remain untouched evaluation sets.

## 5. Metrics

**H3 primary:** macro-mean of TREC DL19 nDCG@10 and DL20 nDCG@10.  
**In-domain large-query:** MS MARCO official-dev MRR@10; also nDCG@10, Recall@100, Hit@10.  
**OOD:** BEIR SciFact, NFCorpus, FiQA; primary nDCG@10.  
Do not report a single aggregate as the paper's only number.

Mechanistic log (every hypothesis episode): \(\Delta L_{\mathrm{local}}\),
\(\rho_{A\to B}\), teacher/student KL, entropies, margins, update/grad
norms, inversion counts, pair corrections, reverse crossings, Prop-4
resolution, candidate overlap, and when labels exist: qrel beneficial /
harmful / neutral / unknown.

## 6. Common-harness arms (implement before external papers)

| Tag | Role |
|---|---|
| `init` | no training |
| `static` | reverse KL on \(C_{\theta_0}(q)\) frozen |
| `vanilla` | on-policy reverse KL, uniform queries |
| `local_abs` | CSR machinery, weights from source-slate \(\Delta u\) |
| `permuted` | real \(\rho\), randomly permuted assignment, then softmax |
| `csr` | CSR-OPD (primary) |
| `csr_veto` | ablation |

Teacher-call fairness: CSR and mechanism controls score the same 64 queries
/ step. Virtual updates do not extra-call the teacher. A compute-matched
vanilla control (extra steps) is allowed later; do not claim efficiency
unless CSR wins after virtual-update cost.

Published comparisons (Stage 7 only, after H3 is worth it): faithful
Rabtriever if runnable, else Rabtriever-inspired and named as such;
PairDistill from the authors' objective; ADAM if implementation cost is
reasonable. RocketQAv2 is optional / related work.

## 7. Stage order (do not skip gates)

0. Infrastructure: full-corpus frozen index, teacher cache, virtual AdamW
   unit test, 50-step smoke.
1. Teacher headroom (BGE→MiniLM, then Qwen pair before Stage 6).
2. H1 only. No CSR training.
3. H2 only. If \(\rho\) adds no held-out value, stop.
4. One-seed method test: Vanilla / Local-Abs / Permuted / CSR.
5. 3-seed confirmation with frozen choices.
6. Qwen3-Reranker-4B → Qwen3-Embedding-0.6B.
7. External retrieval baselines.

Immediate compute: Stage 0 through H2 on BGE-reranker-v2-m3 → MiniLM-L6.
Qwen budget is not spent until H1/H2 pass.

## 8. Success / failure rules (numeric, frozen)

**Stage 1 headroom.** Design queries with train-qrels. Student retrieves
Top-200; teacher reranks that 200. \(\Delta\) = teacher nDCG@10 − student
nDCG@10 (binary MS MARCO labels). Bootstrap 2000, seed 13.

- PASS if 95% LCB(\(\Delta\)) \(> 0.02\).
- FAIL if UCB(\(\Delta\)) \(\le 0\): do not interpret later CSR failure as
  evidence against the hypothesis; use fallback pair or stop.
- GRAY otherwise: may enlarge design labeled set once; then freeze.

**H1.** Among locally successful updates (\(\Delta L_{\mathrm{local}}>10^{-8}\)):

- \(p_{\mathrm{harm}}=\Pr(\rho_{A\to B}<0\mid \text{local success})\)
- \(r_s=\mathrm{Spearman}(\Delta L_{\mathrm{local}},\rho_{A\to B})\)

Pooled over collected checkpoints.

- FAIL if \(p_{\mathrm{harm}}\) 95% UCB \(< 0.03\) **or** \(r_s\) 95% LCB \(> 0.85\).
- PASS if \(p_{\mathrm{harm}}\) 95% LCB \(> 0.05\) **and** \(r_s\) 95% UCB \(< 0.85\).
- GRAY: collect +256 episodes once at \(\theta_0\) (predeclared), re-evaluate,
  then freeze. Do not invent a new router.

If H1 fails: **stop**. The paper becomes a negative mechanistic result, not
a method hunt.

**H2.** Held-out even/odd split of confirmation episodes. Linear OLS
(intercept + features). Local features = {KL, \(H_T\), \(H_S\), teacher
margin, \(\Delta L_{\mathrm{local}}\), \(\|d\|\)}. Full = local + \(\rho\).

Primary statistic:

\[
R^2_{\mathrm{imp}}=1-\frac{\mathrm{MSE}_{\rho+\mathrm{local}}}{\mathrm{MSE}_{\mathrm{local}}}
\]

on held-out odd episodes, target \(Y_{\mathrm{crossing}}=\) count of \(I_N\)
pairs that flip to teacher-consistent. Secondary: \(Y_{\mathrm{qrel}}=\Delta\)nDCG@10.

- PASS if \(R^2_{\mathrm{imp}}\) on \(Y_{\mathrm{crossing}}>0.02\).
- FAIL if \(R^2_{\mathrm{imp}}\le 0\) on **both** \(Y_{\mathrm{crossing}}\) and \(Y_{\mathrm{qrel}}\).
- If H2 fails: **stop**. Do not tune \(\tau_\rho\) until it wins.

**H3 (Stage 4, seed 13, then Stage 5).** CSR must beat Vanilla **and**
Local-Absorption **and** Permuted on the H3 primary metric (paired
bootstrap over TREC DL queries, one-sided LCB(\(\Delta\)) \(>0\)). If Stage 4
fails after H1/H2 pass: mechanistic/diagnostic paper; no new candidate
policy.

## 9. What may still change after each stage

| After | Allowed | Forbidden |
|---|---|---|
| Stage 0 | engineering bugfixes, cache, atol if unit test reveals PyTorch mismatch | changing \(K,N,\mathrm{lr}\), adding SFT |
| Stage 1 FAIL | switch to fallback teacher–student pair | claiming the hypothesis is false because the teacher had no headroom |
| H1 FAIL | write the negative result | new router / new sampler |
| H1 PASS | nothing in the loss | \(\tau_\rho\) fishing on confirm |
| H2 FAIL | write the diagnostic paper | tune \(\tau_\rho\) to force H3 |
| H2 PASS | \(\tau_\rho\) on **design** grid only, then freeze | per-seed tuning |
| Stage 4 FAIL | diagnostic paper | operator #5 |
| Stage 4 PASS | 3-seed + Qwen under frozen protocol | changing \(K\) separately for CSR vs Vanilla |

Sensitivity \(K\in\{16,32,64\}\) is post-main-result only and must be applied
to CSR and Vanilla together.

## 10. Dropout / determinism invariant

Candidate retrieval, probe \(u\), and teacher scoring: `eval()` + `no_grad()`.  
OPD training forward: `train()`.  
Never use dropout-noisy embeddings for candidate retrieval.

## 11. Virtual AdamW gate

H1 data collection is illegal until `python -m opera.v12 test-virtual-adamw`
passes at atol \(10^{-5}\) on the Linear oracle. The clone path is the
reference; the functional path is what training uses. `deepcopy` of MiniLM
every step is forbidden in the deployed loop.

## 12. Paper logic (do not collapse)

Student visits a retrieval state → teacher provides a locally learnable
correction → that OPD update need not transport through the shared query
encoder → V12 measures \(\rho_{A\to B}\) before weighting the supervision.

Teachability (can I fit this teacher signal locally?) is not routability
(does fitting it improve other current-policy retrieval states?).
