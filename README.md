# What we tried, in plain language

**Other agents:** Cursor canvases are IDE-only. Read [`canvas_notes/README.md`](canvas_notes/README.md) (or [`AGENTS.md`](AGENTS.md)) for the same numbers and locks in markdown. Per-direction code (data prep, models, train, eval) is in [`directions/`](directions/README.md); run a clone from [`directions/REPRODUCE.md`](directions/REPRODUCE.md).

This note explains every proposal we actually ran. No code. The goal throughout was the same:

**Can a cheap search model learn to rank like an expensive reranker, using only the reranker’s scores on documents the cheap model already retrieved?**

That recipe is **on-policy distillation (OPD)**. The cheap model is the **student**. The expensive model is the **teacher**. For each question, the student fetches its current top documents (usually 32). The teacher scores those 32. We train the student to match those scores.

**nDCG@10** is the quality number: how good are the top 10 search results? Higher is better. A change of **+0.003** is tiny. A change of **+0.05** is large for this setting.

**Where we are now:** ordinary training of this recipe on BGE-base + MiniLM only improves search by about **+0.003**. If we are allowed to move each question’s embedding by itself (no shared model), the same 32 teacher scores improve search by about **+0.054**. So the teacher signal is useful. Stuffing it into one shared encoder is the hard part. We have not built that next method yet.

---

## The setup in one paragraph

Search works like this. Each question becomes a vector. Each document already has a vector (we freeze those and do not re-encode 8.8 million passages). Similar vectors mean a match. A **cross-encoder teacher** reads the question and one document together and outputs a relevance score. That is slower and usually better.

We used three slightly different setups over time:

1. **Small BEIR tests (v1–v11, “freshness”).** Student and teacher are both MiniLM. Datasets: NFCorpus and SciFact (small scientific/medical search sets).
2. **V12 / R10–R11.** Student is MiniLM (question encoder only). Teacher is BGE-reranker-v2-m3. Dataset: MS MARCO (8.8 million web passages) plus TREC DL test questions.
3. **R12–R16 (the main later line).** Student is **BGE-base** (question encoder only; document index frozen). Teacher is **MiniLM-L6** cross-encoder. Same MS MARCO collection. R16 measures 2,000 official MS MARCO dev questions plus TREC.

Qwen models were reserved for later and **never run**.

---

## Freshness OPD — “always use the student’s latest top documents”

**The idea in plain English.** Maybe distillation works better if the teacher always scores *today’s* student top-32, instead of a fixed diverse set of documents chosen in advance.

**What we compared.** Fresh/current candidates vs a matched static diverse set. Also: using slightly stale candidates (1–3 steps old), and mixing in extra “exploration” documents.

**Where.** MiniLM student + MiniLM teacher. NFCorpus and SciFact.

**What happened.** Fresh looked slightly better on average (**+0.0055 nDCG@10**), but the confidence interval included zero (`−0.003` to `+0.015`). After multiple-testing correction, p = 0.71. On NFCorpus the effect was about zero (slightly negative). On SciFact it looked positive but the interval still included zero. Using last step’s candidates was just as good as using this step’s. Extra exploration documents raised coverage but did **not** raise search quality; lexical exploration even **hurt** Recall@100.

**Why we stopped.** We cannot honestly say “fresh candidates are the method.” The result is “not proven,” not “proven useless.” We moved on to a sharper question: *when* can teacher knowledge actually transfer?

---

## v1–v11 FPD — “also train the student to match the served top-10 boundary”

**The idea.** Ordinary distillation copies teacher scores. Maybe we should also push the student to get the same *top 10 order* that a search engine would show. That extra push is the “frontier” idea (FPD).

**Models.** MiniLM student, MiniLM-L6 teacher trained on MS MARCO. Frozen document vectors. Train on labeled training questions only. Average of 5 random seeds. Metric: nDCG@10 on NFCorpus and SciFact.

**What we compared.** Do nothing (initial MiniLM); train only on labels; copy teacher scores in different ways (KL, MarginMSE, PairMSE); then our v1–v11 mixes.

**What happened.**

| What we ran | NFCorpus nDCG@10 | SciFact nDCG@10 | Plain reading |
| --- | ---: | ---: | --- |
| Starting MiniLM | 0.309 | 0.672 | Baseline |
| Labels only | 0.017 | 0.695 | Destroys NFCorpus |
| Copy teacher (on-policy KL) | 0.127 | 0.707 | Hurts NFCorpus a lot |
| MarginMSE | 0.310 | 0.689 | Best simple KD on NFCorpus |
| PairMSE | 0.301 | 0.703 | Fine on SciFact |
| **v1 (hinge, drop ordinary KD)** | **0.016** | 0.711 | NFCorpus collapsed |
| v2/v3 (put PairMSE back) | ~0.303 | ~0.702 | Collapse fixed; not better than MarginMSE |
| **v11 (only train when the labeled answer is in the teacher’s top 10)** | **0.318** | **0.714** | Both nDCG numbers up a bit |

Critical fact: this teacher agrees with NFCorpus labels only **14.1%** of the time (69.5% on SciFact). It is the wrong teacher for NFCorpus.

**Why we stopped.** v1 failed because we removed ordinary distillation and NFCorpus crashed. Putting PairMSE back stops the crash but does not beat a simple baseline. The teacher is often *backwards* on NFCorpus, so mixing more losses is not science. v11’s nDCG bump still came with worse SciFact Recall@100. We cannot publish this as a method.

---

## V12 CSR — “don’t learn from questions that would hurt other questions”

**The idea.** The student has one set of weights for all questions. Fitting the teacher on question A might mess up question B. CSR tries to *down-weight* updates that look harmful to a held-out group of questions in the same batch.

**Models.** MiniLM question encoder. BGE-reranker-v2-m3 teacher. MS MARCO 8.8M passages. Labels are not used for training.

**What we compared.** Ordinary reverse-KL OPD vs the same loss with CSR’s extra weights.

**What happened.**
- The teacher is genuinely better than the student (**+0.097 nDCG@10** headroom). So there is something to learn.
- About **22%** of updates that help one group of questions hurt another. That problem is real.
- But CSR’s weights almost **cannot predict** who will benefit (`R² ≈ 0.016`, we needed at least 0.02). So we never turned CSR on as the deployed method.

**Why we stopped.** We found a real problem (updates don’t travel well). We did **not** find a working controller. Later methods are not “CSR v2.”

---

## V13 SCT — “all questions share one simple geometric correction”

**The idea.** Maybe the teacher’s many “prefer document A over B” requests line up as one low-complexity shift in question-vector space. Distill that shared shift, ignore the noisy leftovers.

**What happened.** A first diagnostic looking for that shared geometry came back **flat or the wrong sign**. We never trained the full method.

**Why we stopped.** There was no shared “cone” to distill.

---

## V14 — “the harm is because one weight update can’t satisfy every question”

**The idea.** Maybe H1’s 22% harm is a linear-algebra conflict: one shared parameter step cannot match every question’s desired change.

**What happened.** The diagnostic was recorded as **null**. We did not train a new loss.

**Why we stopped.** No evidence for a new training method.

---

## V15 Q-OPD — “use a different but equivalent weight update that hurts others less”

**The idea.** Many parameter updates can look the same on the current batch. Vanilla training picks one. Maybe we can pick the one that does less damage elsewhere (throw away the “nullspace” part).

**What happened.** **Not supported.** We never trained Q-OPD.

**Why we stopped.** The story did not show up in the diagnostic.

---

## V16 — “is ‘this update is harmful’ even a stable property of the update?”

**The idea.** If harm is a reliable trait of *this* update, a critic could learn it. If harm is just noise depending on which other questions you probe, a critic cannot.

**What happened.** Harm is **not stable**. Later R10 saw the same thing: whether question i helps question j is basically a coin flip of size 0.001.

**Why we stopped.** There is nothing consistent for a critic to learn.

---

## R1 — “how much of the teacher even fits in a dual encoder?”

**The idea.** A dual encoder (one vector per question, one per document) cannot represent every possible ranking. First check: if we give ourselves an unrealistically powerful dual-encoder oracle (SVD, rank 384), how much teacher ranking is left?

**Where.** A 512-question × 512-document MiniLM block, reused for R3–R9.

**What happened.** The oracle matches the teacher’s top-10 extremely well (**C ≈ 0.96**). Lots of teacher ranking *is* dual-encoder compatible.

**Why we stopped (this was an audit, not a method).** If that number had been tiny, we would have quit OPD. It was large. So the mystery is: why doesn’t ordinary training take that headroom?

---

## R3 — “maybe the student’s top-32 hides the useful teacher patterns”

**The idea.** Perhaps random or spread-out documents would reveal teacher structure that the student’s own top-32 conceals.

**What we compared.** Reconstruct the teacher from: student’s top-64, random 64, score-stratified 64, vs seeing the full matrix (free SVD).

**What happened.** The opposite of the hypothesis. Student top-K reconstruction **C = 0.45**. Random **−0.27**. Stratified **−0.30**. Full SVD still **0.96**. Random probes are *worse than doing nothing*.

**Why we stopped.** Do not build a sampler whose pitch is “the policy hides the good modes.” The live fact: even the best mask only gets to 0.45, not 0.96.

---

## R4 — “maybe we just need the teacher to score more documents per question”

**The idea.** Raise K from 8 to 256. If the student can see more teacher scores, maybe ordinary training will finally move.

**What happened.** Seeing more documents *does* unlock more teacher structure (`C_available` goes up to **0.82** at K=256). The trained MiniLM still acquires **none** of it (`C_student ≈ 0` at every K, even after 5000 steps).

**Why we stopped.** The problem is not “too few teacher calls.” The student is not taking what is already on the table.

---

## R5 — “is that unused headroom real inside MiniLM’s document geometry?”

**The idea.** R4’s 0.96 oracle is very generous (it can rebuild document vectors). What if we **freeze MiniLM’s actual document vectors** and only allow a new question vector?

**What happened.** That more realistic oracle still gets **C = 0.70**. At K=256, the student’s own top-K already identifies essentially all of that 0.70. Ordinary training still sits at **0**.

**Why we stopped (this one succeeded as a diagnosis).** A useful correction exists in the student’s own document space. Top-K is enough to see it. The shared question encoder does not produce it. Next question: amortization, not “pick different documents.”

---

## R6 — “give each question its own vector; can reverse-KL reach that 0.70?”

**The idea.** Don’t train a shared encoder. Optimize one vector per question. If even that cannot reach 0.70, the *loss* is the problem. If it can, and the shared encoder cannot, sharing is the problem.

**What happened at K=256.**

| Freedom | Top-10 match to teacher |
| --- | ---: |
| Frozen docs + free question vector, best ranking fit (R5) | 0.70 |
| Same, but trained with forward-KL | 0.51 |
| Same, but trained with reverse-KL (our OPD loss) | **0.31** |
| Shared MiniLM encoder (ordinary OPD) | **0.00** |

**Why we stopped.** Two problems, not one. Reverse-KL does not extract all of the ranking (0.31 vs 0.70). And the shared encoder extracts none of the 0.31. Moving each question’s vector with a reranker is also already a known idea (TOUR/ReFIT), so this is a test, not a paper.

---

## R7 — “can a shared encoder memorize those 512 questions if we let it?”

**The idea.** The 512 audit questions were never in the huge training set (476k questions). Maybe R6’s “shared encoder = 0” is just train/test mismatch.

**What happened.** If we train the shared MiniLM *on those 512 questions*, reverse-KL reaches **0.32**, matching free-vector reverse-KL. If we train on the 476k set and test on the 512, we get **about 0** again. A “fit the raw scores” loss actively **wrecks** ranking (C ≈ −0.36).

**Why we stopped.** Shared weights *can* represent the reverse-KL target on questions they are allowed to memorize. They do not **generalize** it. Score-fitting is a bad training loss here. Still not a method.

---

## R8 — “only change the part of the vector the 32 documents can see”

**The idea.** With only 32 documents, many directions in 384-d space are invisible. Keep the original question vector in those invisible directions; only move where the slate can supervise. Maybe that keeps MiniLM’s pretrained knowledge.

**What happened.** “Move as little as possible from the original vector” and “start from zero” get almost the **same** ranking quality (~0.34 vs 0.70). Putting the leftover unidentified movement back adds only **+0.02**.

**Why we stopped (`KILL_SUBSPACE`).** The invisible directions exist, but keeping them does not preserve the good 0.70 oracle. Not a method.

---

## R9 — “train the encoder to output R5’s ideal question vector”

**The idea.** R5 computed a target vector `z*` per question (the 0.70 oracle). Maybe a MiniLM can learn “question text → `z*`” and we are done.

**What happened.** On questions the model trained on, it can somewhat reconstruct `z*`. On **held-out** questions, MiniLM toward `z*` is **worse than doing nothing** (C = −0.07). A linear map on the original vector also fails (C = −0.03). The target `z*` is almost **orthogonal** to the pretrained question vector (cosine 0.05) and huge in length (norm ~85 vs MiniLM’s length 1).

**Why we stopped (`QUERY_SPECIFIC`).** That particular ideal vector is not a reusable function of the question text. This does **not** kill R16: R16’s target is a different, smaller move under reverse-KL on Top-32, and that one *does* help search.

---

## R10 — “learn which questions’ teacher scores help other questions”

**The idea.** Before applying an update from question i, predict whether it will help question j. Down-weight harmful examples.

**Models.** V12 MiniLM student, BGE-m3 teacher, MS MARCO. 2048 held-out question pairs. No labels in the critic.

**What we compared.** Cheap clues (entropy, KL, “did local loss go down?”) and a small neural critic. Success bar: correlation **0.20** with actual help/harm.

**What happened.** Held-out correlation **0.024**. Coin-flip at detecting harm (AUROC 0.55). Local training still “succeeds” ~90% of the time (loss on *this* question goes down). Effect on *other* questions is noise (~0.001). The critic looks good on probes it has seen (0.46) and dies on new questions.

**Why we stopped (`KILL_TU_OPD`).** You cannot predict who will be helped. Do not build this critic.

---

## R11 — “only trust teacher pairwise preferences that stay stable under dropout”

**The idea.** The teacher sometimes flips which of two documents is better. Use dropout as uncertainty: if the preference is unstable, don’t train on it.

**Models.** MiniLM top-32 candidates. BGE-reranker-v2-m3 with its own dropout (8 passes). TREC DL 2019/2020 judged pairs (15,249 relations) plus 2048 MS MARCO-style questions.

**What we compared.** “How sure is dropout?” vs the simple teacher score gap `|score_A − score_B|`.

**What happened.** About 1 in 6 asserted preferences are statistically unresolved. That part is real. But the score gap predicts correctness **better** than dropout stability (AUROC **0.74 vs 0.62**). More dropout passes never catch up. At the same “keep 50% of pairs” budget, the gap filter makes fewer mistakes.

**Why we stopped (`KILL_CP_OPD`).** Uncertainty is real; it is not a better filter than “ignore tiny score gaps.” Do not train RankNet CP-OPD.

---

## R12 — “maybe a bigger student wants a stronger teacher, given enough examples”

### R12-A0 (toy math world) — diagnostic passed, not a method

**The idea.** In a fake retrieval world where we control true complexity (rank 16), a student that can only represent 2 / 4 / 8 factors should want a teacher of matching complexity, not always the strongest teacher.

**What happened.** That **is** what we saw. A perfect teacher (quality 1.00) transferred **worse** to an 8-factor student than an 8-factor teacher ( **+0.168 vs +0.203** nDCG). Extra training slates did not erase the leftover. So a capacity law *can* exist.

**Why we did not publish this as the method.** It is a toy. We still had to check real BGE × MiniLM.

### R12-A1 (real models) — `KILL_R12_CAPACITY`

**The idea.** Same story on real models: BGE-small vs BGE-large students; MiniLM-L4 vs L6 teachers; 2,000 vs 8,000 unique training questions.

**What happened.** Small BGE gains about **+0.001 to +0.003** nDCG. Large BGE is slightly **worse** than doing nothing. L6 is not systematically better than L4. The “which teacher × which student” interaction is about **zero**. (An earlier giant grid with swapped temperatures was a bug and does not count.)

**Why we stopped.** Ordinary OPD still “works” as a tiny gain on small BGE. **Choosing teacher depth by student size does not.** Stop hunting MiniLM layer counts for this claim.

---

## R13 — “show the teacher a more diverse 32 documents, not just the top 32”

### R13-A0 (no training) — the diversity is real

**The idea.** MiniLM’s ranking structure on BGE’s top 256 is partly *outside* the top 32. If we pick 32 documents with student scores only (keep the very top 8, spread the rest), we should cover more of that structure.

**Where.** BGE-base + MiniLM-L6. 2,000 MS MARCO train questions + TREC. No training yet.

**What happened.** Top-32 covers **58%** of the teacher’s score range on the 256. Our coverage picker covers **79%**, about the same as random 32. Rank-band picking is 84%. Random **destroys** “is the labeled relevant document in the 32?” (recall collapses). Keeping the head (top 8) preserves that. The missing piece is usually *order*, not “the best document isn’t in the 32.”

**Why we continued.** Diversity is real. We still had to check whether it raises nDCG after training.

### R13-B1 (actual training) — `PARK_R13_B1`

**What we compared.** Train the same reverse-KL loss, but feed the teacher different 32-document sets: top-32, random 32, coverage, rank bands, “top 8 + random 24,” etc. Three seeds. 8,000 questions. MS MARCO dev nDCG@10.

**What happened.** Every sensible arm is about **+0.003 vs the frozen student**. Top-32: **+0.00324**. Coverage picker: **+0.00290** (slightly *worse*). Random 32: **−0.001**. Coverage beat top-32 on only 1 of 3 seeds. We had required a **+0.003** gap and 2 of 3 seeds.

**Why we stopped.** OPD’s tiny gain is real. **Which 32 documents you show the teacher does not beat top-32.** Do not keep inventing selectors. Do not jump to Qwen to save this.

---

## R14 — “later training forgets earlier teacher lessons, so replay”

**The idea.** Like catastrophic forgetting: after you train on the next 2,000 questions, the teacher fit on the previous 2,000 might get worse. If so, replay old slates.

**What happened.** The opposite. After a batch is fitted, later training **keeps improving** that old batch’s teacher match (KL keeps going down). The “forgetting” score is **negative** (we needed +0.20 to unlock replay).

**Why we stopped (`KILL_R14`).** Nothing is being forgotten. Do not implement replay.

---

## R15 — “make the student’s question vectors respect teacher similarity between questions”

### R15-A0

**The idea.** If two questions get similar MiniLM score patterns on the same 32 probe documents, they are “teacher-similar.” Maybe OPD should align that geometry (a relation / OPERA story).

**What happened.** Those similarity patterns are **real** (far from shuffled noise). Ordinary Top-32 OPD **does not** move them (CKA stays ~0.378 while local KL *does* improve). The registered “do similar questions share documents / labels?” test was **broken by construction**: each question’s top-32 barely overlaps others, and MS MARCO has **one** relevant passage per question, so label overlap is always 0.

**Why we stopped (`KILL_R15_A0`).** The meaning test could not fire honestly. We did not unlock a four-arm OPERA trainer. We ran a cleaner follow-up instead of relabeling this as a pass.

### R15-A0b

**The idea.** Rebuild the test: (1) does the similarity pattern repeat on a *new* set of probe documents? (2) does it match how reverse-KL actually wants to move each question?

**What happened.** Pattern on 32 probes is still real. It only weakly repeats on 128 different probes (correlation **0.173**, we needed 0.20). It has **zero** relationship to the training gradients (correlation **0.001**).

**Why we stopped (`KILL_R15_FINAL`).** Teacher “who is similar to whom” does not tell the encoder how to move. Do not implement relation / CKA distillation on this pair.

---

## R16 — “how much search gain is even sitting in those 32 teacher scores?” (`GO`)

**The idea.** After all of the above, we still did not know: are MiniLM’s 32 scores only worth +0.003, or are they worth more that training fails to use?

**The test (not a product).** Don’t train BGE. For each question: take BGE’s top 32, get MiniLM scores, then **move only that question’s vector** on the unit sphere until those 32 scores match MiniLM. Then search the full 8.8M index with the new vector. Compare:

| System | Uses MiniLM at test time? | MS MARCO nDCG@10 (2,000 questions) | Versus frozen BGE |
| --- | --- | ---: | ---: |
| Frozen BGE-base | no | 0.404 | — |
| Normal Top-32 OPD (3 trained models, averaged) | no | 0.405 | **+0.002** |
| MiniLM reorders only those 32 documents | yes | 0.459 | +0.056 |
| Move the question vector, then search everything | yes | **0.457** | **+0.054** |

We required at least **+0.010** vs frozen and **+0.005** vs trained OPD, with statistical CIs excluding zero. We got **+0.054** and **+0.052**, CIs about `[0.04, 0.06]`. TREC (97 questions): frozen 0.714 → moved-vector 0.743, basically matching MiniLM’s reorder of the 32.

The vector barely moves (cosine with the original ≈ **0.98**). Most of the gain appears in the first 10 steps. An earlier attempt with too-large Adam steps *destroyed* search and does not count.

**Why this one did not fail.** The same 32 MiniLM scores contain a **large** search improvement if each question may move on its own. Shared-encoder OPD extracts almost none of it. That is Case A: useful teacher signal; amortization is the bottleneck.

**What we are not claiming.** “Optimize the question vector with a reranker at test time” is already published (TOUR, ReFIT, TTT-Embed). R16 is the **ceiling test**. A later method would train BGE to *output* those corrected vectors so you do not need MiniLM at test time. We have not built that.

---

## One-page map

| We tried… | Hoping… | What we learned | Status |
| --- | --- | --- | --- |
| Fresh candidates | Newer top-32 beats a fixed set | Effect too small / uncertain | Stopped as a method |
| Frontier / extra top-10 loss (v1–v11) | Match the served cutoff | Wrong teacher on NFCorpus; v1 crashed | Not publishable |
| CSR weights | Skip updates that hurt other questions | Harm is real; weights don’t predict it | Unlocked? No |
| Shared geometric cone (V13) | One simple shift fits all questions | Geometry not there | Stopped |
| Smarter parameter step (V14–V15) | Same local fit, less collateral | Diagnostics null | Stopped |
| Predict who is helped (R10) | A critic for transfer | Coin flip | Killed |
| Dropout-stable pairs (R11) | Ignore flippy teacher prefs | Score gap is a better filter | Killed |
| Match teacher size to student (R12) | A capacity law on BGE × MiniLM | Toy yes; real models no | Killed |
| Show a more diverse 32 (R13) | Extra constraints → extra nDCG | Diversity yes; nDCG no | Parked |
| Replay old slates (R14) | Fight forgetting | No forgetting | Killed |
| Align question–question geometry (R15) | Relation distillation | Doesn’t drive gradients | Killed |
| Move each question vector (R16) | Upper bound of the 32 scores | **+0.054 vs +0.002** | **Passed** |

**Still closed:** another Top-32 selector, critic, replay, MiniLM-depth ladder, or relation loss on BGE × MiniLM.

**Still open:** teach one encoder to produce R16’s corrected question vectors at test time, without calling MiniLM — after checking that this is actually new versus TOUR/ReFIT.

---

## Code by direction

Each proposal has a folder under [`directions/`](directions/README.md) with a README plus the code used for download, data prep, models, the experiment, and evaluation. Weights and the 8.8M MS MARCO collection are not in git.
