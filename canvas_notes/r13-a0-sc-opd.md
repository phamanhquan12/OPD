# GO_R13_A0 — student-only support coverage is a real, budgeted proxy

**Agent note:** Repo-readable copy of a Cursor canvas. Treat this file as the source of truth if the canvas is unavailable.

| Field | Value |
| --- | --- |
| Canvas (Cursor IDE only) | `C:\Users\ADMIN\.cursor\projects\d-OPD\canvases\r13-a0-sc-opd.canvas.tsx` |
| Status lock | `GO_R13_A0` (diagnostic). Training test later **parked**: see [`r13-b1-preregister.md`](r13-b1-preregister.md) |
| Date | 2026-08-19 |
| Source | `v12-csropd-r13-a0-20260819T192053Z` |
| Protocol | BGE-base-v1.5 + MiniLM-L6 · 2,000 nested MS MARCO train queries + 97 TREC DL 19/20 · M=256 K=32 h=8 · pool min-max teacher scores · τ_S=0.0131 τ_T=0.674 |

Under a later teacher budget B_T=K=32, Top-32 OPD cannot see a substantial slice of MiniLM-L6 structure on BGE-base Top-256. Selecting with only student scores recovers about half of the teacher-oracle coverage gap. **No training was run in A0. nDCG is still untested here.**

## Headlines

| Quantity | Value |
| --- | ---: |
| mean I_32 (pair inversions) | 0.115 |
| Coverage SC − Top32 | +0.209 |
| η_coverage vs teacher oracle | 0.50 |

Budgeted student-only selection is not empty. SC coverage 0.791 vs Top-32 0.582 vs oracle 1.000. Random is 0.788 — SC does not beat random on coverage, it ties it. Rank bands are higher (0.838). The selector still earns its keep on judged-document recall: head anchoring keeps R⁺ near Top-32 while random collapses it.

Opportunity is skewed, not universal. Median teacher mass outside Top-32 is 0.048, below the frozen 0.10 bar. The gate passed on inversions (mean I_32=0.115) and on mean mass 0.146 (p90=0.459). Teacher argmax is almost always already in the head (P=0.045 outside). The hole is ranking structure, not a missing best document.

## SIGIR diversity on each K=32 slate (train, n=2000)

Coverage / 8-bin Shannon entropy (nats) / σ of teacher scores after min-max on the full Top-256 pool. Same quantities as Beyond Hard Negatives (SIGIR 2026 short). Their retriever-top Coverage≈0.196 is a different pool; do not treat the magnitudes as a replication.

| Selector | Teacher calls | Coverage | H_bin (nats) | σ_T | η vs Top32→oracle |
| --- | ---: | ---: | ---: | ---: | --- |
| Top32 | 32 | 0.582 | 1.282 | 0.146 | — |
| Random32 | 32 | 0.788 | 1.644 | 0.197 | — |
| SC (h=8) | 32 | 0.791 | 1.567 | 0.203 | 0.50 / 0.38 / 0.40 |
| Rank bands | 32 | 0.838 | 1.676 | 0.230 | — |
| Teacher oracle | 256 | 1.000 | 2.040 | 0.289 | 1 |

Rank-band ablation wins raw coverage. SC ≈ random. Oracle entropy sits at log 8 ≈ 2.079. SC recovers ~38–50% of the Top32→oracle gap without extra teacher calls.

## Statistic 1–3: useful teacher signal outside Top-32?

| Quantity | Value |
| --- | ---: |
| mean M_out32 (softmax mass r>32) | 0.146 |
| median M_out32 | 0.048 |
| P(teacher Top-8 ⊈ student Top-32) | 0.516 |

| Metric | mean | p10 | p25 | p50 | p75 | p90 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M_out32 | 0.146 | 0.000 | 0.004 | 0.048 | 0.227 | 0.459 |
| I_32 | 0.115 | 0.026 | 0.052 | 0.097 | 0.162 | 0.230 |
| I_10 | 0.056 | 0.005 | 0.013 | 0.033 | 0.075 | 0.135 |
| TeacherRecall@8 | 0.857 | 0.625 | 0.750 | 0.875 | 1.000 | 1.000 |
| TeacherRecall@32 | 0.594 | 0.406 | 0.500 | 0.594 | 0.719 | 0.781 |

On 51.6% of queries, at least one of the teacher’s top-8 in the pool sits outside student Top-32. Only 59.4% of teacher-top-32 in the pool is visible to standard OPD. Pair inversions across the 32-boundary are common (11.5% of head×tail pairs); crossings into Top-10 are rarer (5.6%).

## Student–teacher proxy

| Quantity | Value |
| --- | --- |
| mean Spearman ρ(s, t) on Top-256 | 0.55 |
| ρ p10–p90 | 0.33–0.75 |
| degenerate student score range | 0% |

E[MiniLM | student-score bin] train: −2.04, −0.29, 1.58, 3.29, 4.70, 5.89, 6.90, 7.91  
E[MiniLM | student-score bin] TREC DL: −2.68, −0.62, 1.43, 3.34, 5.12, 6.43, 7.27, 8.28

ρ≈0.55 is the intended regime: student scores predict teacher-score regions, but not the ranking. Covering student support is a bounded proxy for teacher coverage. Do not build the paper on a theorem until B1 shows the coverage→nDCG arrow. **B1 later showed it does not.**

## Judged-document opportunity

| Split | Queries with d⁺ missing Top-32 | P(d⁺ in 33–256 \| miss head) | R⁺ Top32 | R⁺ SC | R⁺ Rank | R⁺ Random | R⁺ Oracle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MS MARCO train | 448 | 0.750 | 0.829 | 0.764 | 0.707 | 0.117 | 0.552 |
| TREC DL 19/20 | 93 / 97 | 0.509 | 0.529 | 0.481 | 0.383 | 0.136 | 0.328 |

Random matches SC on teacher-score coverage and destroys relevant-document recall. Head set H is load-bearing.

## TREC DL 19/20 (n=97)

Coverage: Top32 0.586, Random32 0.806, SC 0.817, Rank32 0.882, Oracle 1.0. TREC η_coverage=0.56. Mean I_32=0.105. Spearman 0.57. Same qualitative order as train: Rank > SC ≈ Random > Top32, with SC keeping more judged documents than Rank or Random.

## What this did and did not unlock

B1 was unlocked as head + student-score coverage, B_T=K. Rank bands as ablation only. Need the chain SC → broader Coverage_T → beneficial crossings → nDCG, not coverage alone. Do not jump to Qwen. Do not refresh 8.8M embeddings. Do not reopen `KILL_R12_CAPACITY`.

| Occupied | Not claimed here |
| --- | --- |
| SIGIR 2026 teacher-score stratification | We never score the discarded M−K documents at train time |
| Rabtriever OPD-for-retrieval | Novelty is budgeted pre-teacher selection on evolving support |
| TAS / CL-DRD / PROD / ADAM | No curriculum, no dark examples, no extra network |
| Four rank bands as a method | Ablation only; coverage is higher, R⁺ is lower than SC |
