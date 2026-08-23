# KILL_R14 — later Top-32 OPD does not undo earlier teacher KL

**Agent note:** Repo-readable copy of a Cursor canvas. Treat this file as the source of truth if the canvas is unavailable.

| Field | Value |
| --- | --- |
| Canvas (Cursor IDE only) | `C:\Users\ADMIN\.cursor\projects\d-OPD\canvases\r14-a0-forgetting.canvas.tsx` |
| Status lock | `KILL_R14` |
| Source | Drive `OPD/r14/reports/r14_a0_summary.json` |
| Protocol | BGE-base-v1.5 + MiniLM-L6 · Top-32 reverse-KL · query-only · D_on=8000 · seeds 13/17/29 · 4 stages × 2000 queries |

The log froze at seed-13 stage-1 collect 512/2000. The kernel finished all three cells anyway (z13 08:15 UTC, z17 08:32, z29 08:50). Current banks fit. Earlier banks do not bounce. Replay is not implemented.

## Headlines

| Quantity | Value |
| --- | ---: |
| median F-hat (18 off-diagonal cells) | −0.081 |
| mean G_i (KL drop when the bank is first fitted) | +0.193 |
| ρ_local fraction (all chunks, 3 seeds) | 1.00 |

**Do not implement replay.** F-hat is negative: after a bank is fitted, later stages keep lowering its KL. That is the opposite of L_{t−1} ↑ while L_t ↓. Cached near-policy replay has nothing to preserve on this pair. R13 spatial selection stays PARK. Do not add Qwen.

## Seed 13 KL matrix L_i,t (reverse-KL, lower is better)

Rows are collection stages. Columns are checkpoints: collect-time θ_i then after each subsequent fit. Empty cells are before that bank exists.

| Bank | θ0 collect | after B0 | after B1 | after B2 | after B3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| B0 | 1.067 | 0.806 | 0.788 | 0.785 | 0.780 |
| B1 | — | 0.980 | 0.800 | 0.775 | 0.775 |
| B2 | — | — | 0.989 | 0.820 | 0.796 |
| B3 | — | — | — | 0.952 | 0.777 |

Every filled row is monotone or flat after the first fit. B0 never returns toward 1.067. Seeds 17 and 29 look the same.

## Per-seed median F-hat (need ≥0.20 to unlock replay)

| Seed | median F-hat |
| --- | ---: |
| 13 | −0.118 |
| 17 | −0.028 |
| 29 | −0.084 |

## Correction retention R_corr(Δt)

Share of teacher inversions that were fixed on bank i and are still fixed after Δt later stages. Mean of 3 seeds. The hoped-for curve was 0.91 → 0.73 → 0.55. Observed: flat, then slightly up.

| Δt | seed 13 | seed 17 | seed 29 |
| --- | ---: | ---: | ---: |
| 1 | 0.741 | 0.761 | 0.788 |
| 2 | 0.755 | 0.752 | 0.760 |
| 3 | 0.779 | 0.784 | 0.815 |

About one in four learned pair flips is gone after the next stage (R_corr≈0.76). That rate does not grow with age. It is not the accumulating temporal collapse that would justify replay.

## What this does and does not kill

| Claim | Result |
| --- | --- |
| Current-support OPD works (ρ_local>0, G>0) | yes, all 3 seeds |
| Later OPD raises KL on earlier banks (F-hat>0) | no; median F-hat=−0.081 |
| Learned inversions collapse with Δt | no; R_corr 0.76→0.79 |
| Implement TSR replay on BGE×MiniLM | no |
| R13 spatial selectors | still PARK; not reopened |
