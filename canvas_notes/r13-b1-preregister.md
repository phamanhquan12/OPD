# PARK_R13_B1 — support coverage did not beat Top-32 OPD

**Agent note:** Repo-readable copy of a Cursor canvas. Treat this file as the source of truth if the canvas is unavailable.

| Field | Value |
| --- | --- |
| Canvas (Cursor IDE only) | `C:\Users\ADMIN\.cursor\projects\d-OPD\canvases\r13-b1-preregister.canvas.tsx` |
| Status lock | `PARK_R13_B1` |
| Date | cells finished 2026-08-19 19:52–22:03 UTC |
| Source | Drive `OPD/r13/reports/r13_b1_summary.json` |
| Protocol | 18 cells · BGE-base-v1.5 + MiniLM-L6 · query-only frozen docs · M=256 K=32 h=8 · D_on=8000 · seeds 13/17/29 · τ_S=0.0131 τ_T=0.674 |

Head-anchored student support coverage (SC-OPD) was supposed to turn extra ranking constraints into retrieval. On BGE-base × MiniLM-L6, query-only reverse-KL, it did not. Mean ΔnDCG@10 vs the frozen init student is **+0.00290** for SC and **+0.00324** for standard Top-32. Mean(SC − Top-32) = **−0.00034**; SC wins on 1 of 3 seeds.

## Headlines

| Quantity | Value |
| --- | --- |
| Gate | PARK |
| mean SC − Top32 nDCG@10 | −0.00034 |
| seeds where SC > Top32 | 1 / 3 |
| best matched arm | Top32 (+0.00324); ScoreCover +0.00339 |

**GO_R13_B1 missed the 0.003 bar.** Pre-registered GO needed mean(SC − Top32) ≥ 0.003, at least two seeds positive, and SC beating HeadRandom. Observed: −0.00034, one seed, and SC ≈ HeadRandom (0.00290 vs 0.00276). Seed-13 bootstrap SC vs Top-32 is +0.00064 on 6,980 MS MARCO queries, 95% CI [−0.00021, +0.00153]. Do not add Qwen to rescue this pair.

## Mean ΔnDCG@10 vs init student (3 seeds)

Primary metric is MS MARCO nDCG@10. TREC DL 19/20 nDCG@10 is confirmatory. Equal compute: every arm retrieves Top-256, teacher sees K=32, 256 reverse-KL steps.

| Arm | MS MARCO ΔnDCG@10 | TREC DL ΔnDCG@10 |
| --- | ---: | ---: |
| Top32 | 0.00324 | 0.00188 |
| ScoreCover | 0.00339 | 0.00286 |
| RankBands | 0.00315 | 0.00069 |
| SC | 0.00290 | 0.00230 |
| HeadRandom | 0.00276 | 0.00190 |
| Random32 | −0.00123 | −0.00012 |

## Per-seed MS MARCO ΔnDCG@10

| Arm | seed 13 | seed 17 | seed 29 | mean ΔnDCG | mean ΔTREC | mean TCP@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Top32 | +0.00327 | +0.00331 | +0.00314 | +0.00324 | +0.00188 | 0.493 |
| Random32 | −0.00104 | −0.00084 | −0.00181 | −0.00123 | −0.00012 | 0.467 |
| ScoreCover32 | +0.00391 | +0.00369 | +0.00257 | +0.00339 | +0.00286 | 0.474 |
| HeadRandom | +0.00332 | +0.00314 | +0.00183 | +0.00276 | +0.00190 | 0.476 |
| SC | +0.00391 | +0.00313 | +0.00164 | +0.00290 | +0.00230 | 0.487 |
| RankBands | +0.00383 | +0.00325 | +0.00236 | +0.00315 | +0.00069 | 0.483 |

Seed 13 is the only SC win vs Top-32 (+0.00064). Seeds 17 and 29 reverse it. Random is negative on every seed. ScoreCover without a forced head is numerically best on the mean, still inside Top-32 noise.

## Mechanism chain held on the slate, not on nDCG

A0 predicted Top-32 hides cross-boundary constraints. B1 logged those constraints on the selected K=32 slate (student-only selection, teacher never scores the discarded M−K). Broader support is real. It did not buy extra nDCG over Top-32.

| Arm | mean Y_cross | mean N_cross-inv | stage-0 R⁺ | isolates |
| --- | ---: | ---: | ---: | --- |
| Top32 | — (no tail) | 0.0 | 0.791 | standard OPD |
| Random32 | 0.109 | 11.9 | 0.119 | pure breadth |
| ScoreCover32 | 0.115 | 24.7 | 0.675 | coverage, no head |
| HeadRandom | 0.057 | 12.8 | 0.614 | Top-8 + random-24 |
| SC | 0.116 | 21.9 | 0.737 | Top-8 + score anchors |
| RankBands | 0.102 | 26.1 | 0.663 | 8 per rank band |

Y_cross / N_cross-inv averaged over the four training stages. R⁺ is judged-document recall on the selected slate at stage 0 (MS MARCO train qrels, analysis only). TCP@10 is TREC teacher-concordant promotion at cutoff 10.

Random matches SC on coverage-like yield (Y_cross 0.109 vs 0.116) and collapses R⁺ from 0.79 to 0.12. Breadth without a head is not a retrieval method. SC keeps most of the head (R⁺ 0.74) and still fails to beat Top-32. The missing retrieval increment is not “more teacher diversity on the slate.”

## Registered forks vs what fired

| Fork | Rule | Observed | Fired? |
| --- | --- | --- | --- |
| GO_R13_B1 | mean(SC−Top32)≥0.003, ≥2/3 seeds +, SC>HeadRandom | −0.00034, 1/3 seeds, SC≈HeadRandom | no |
| PARK_HEADRANDOM | HeadRandom≈SC (ε=0.0015) and both beat Top32 by ≥0.003 | \|SC−HR\|=0.00014, neither beats Top32 | no |
| PARK_RANK | RankBands ≥ SC + 0.003 | Rank − SC = +0.00025 | no |
| KILL_SC_SELECTOR | Random wins vs SC and vs Top32 | Random −0.00123, worst arm | no |
| KILL_R13 | all \|ΔnDCG\| ≤ 0.002 | Top32/ScoreCover/Rank/SC all ~0.003 vs init | no |
| PARK_R13_B1 | mixed / below SC−Top32 bar | OPD moves nDCG; selector does not beat Top-K | **yes** |

Query-only OPD on this pair still works: every non-random arm is about +0.003 nDCG@10 vs init, and seed-13 Top-32 vs init has CI excluding zero. The SC selector is not the thing that did it. Stay on BGE×MiniLM; do not jump to Qwen, shared-tower, or rank-bands-as-method.
