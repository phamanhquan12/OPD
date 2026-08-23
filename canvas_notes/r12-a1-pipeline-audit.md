# KILL_R12_CAPACITY — query-only OPD works; T*(N_S, D_on) does not

**Agent note:** Repo-readable copy of a Cursor canvas. Treat this file as the source of truth if the canvas is unavailable.

| Field | Value |
| --- | --- |
| Canvas (Cursor IDE only) | `C:\Users\ADMIN\.cursor\projects\d-OPD\canvases\r12-a1-pipeline-audit.canvas.tsx` |
| Status lock | `KILL_R12_CAPACITY` |
| Date | 2026-08-19 14:16–17:25 UTC |
| Source | `v12-csropd-r12-a12-20260819T141655Z.txt` |
| Protocol | Query-only frozen-doc reverse-KL · small/large × L4/L6 × 2k/8k × seeds 13/17/29 · equal compute 256×32 · nested 2k⊂8k |

Pipeline valid: 24/24 cells, ρ_local>0 majority, no collapse. The synthetic matched-capacity mechanism did not transfer. Paired teacher×student interaction stays at 10⁻⁴. Do not launch 54 cells. Do not add seeds. Do not refresh a shared tower. Do not hunt another teacher ladder for this claim.

## Headlines

| Quantity | Value |
| --- | ---: |
| mean I_ST(2k) | +0.00006 |
| mean I_ST(8k) | −0.00005 |
| mean I_STD | −0.00011 |
| Valid cells (ρ_local majority) | 24 / 24 |

Capacity-dependent teacher choice is not supported. I_ST(2k)≈0, I_ST(8k)≈0, I_STD≈0 across three paired seeds. C_small(8k)=+0.0005 and C_large(8k)=+0.0005. L6 does not beat L4 in a capacity-dependent way. Exposure does not create the A0 interaction. A2 and shared-tower refresh are not justified by this claim.

## Mean MS MARCO ΔnDCG@10 (3 paired seeds)

| Student | L4 @ 2k | L6 @ 2k | L4 @ 8k | L6 @ 8k |
| --- | ---: | ---: | ---: | ---: |
| small | +0.0010 | +0.0011 | +0.0025 | +0.0031 |
| large | −0.0025 | −0.0023 | −0.0016 | −0.0012 |

Small gets a ~0.001–0.003 gain; large a ~0.001–0.003 loss. Teacher column barely moves. 8k is slightly better than 2k for both, not a crossover.

## Paired within-seed I_ST and I_STD

| Seed | I_ST(2k) | I_ST(8k) | I_STD |
| --- | ---: | ---: | ---: |
| 13 | −0.0018 | −0.0007 | +0.0011 |
| 17 | +0.0013 | 0.0000 | −0.0013 |
| 29 | +0.0008 | +0.0005 | −0.0003 |
| mean | +0.0001 | −0.0001 | −0.0001 |

Signs disagree and every value is 10⁻³ or smaller. That is KILL, not PARK: more seeds would not turn this into a capacity law.

## Exposure gain E = M(8k)−M(2k), mean over seeds

|  | L4 | L6 |
| --- | ---: | ---: |
| small | +0.0016 | +0.0019 |
| large | +0.0009 | +0.0011 |

Not E_s,L4>E_s,L6 with E_l,L6>E_l,L4. Both teachers get the same small exposure bump. That is not CE-OPD.

## What still stands

| Claim | Status |
| --- | --- |
| Calibrated reverse-KL OPD can follow a MiniLM teacher (ρ_local>0) | Holds. A1.1 and all 24 A1.2 cells. |
| It does not intrinsically destroy BGE | Holds. \|ΔnDCG@10\| stayed below 0.004. The −0.10 grid was the τ swap. |
| T* = T*(N_S, D_on) on real MS MARCO, query-only BGE | Killed. I_ST≈0 at 2k and 8k. |
| A0 synthetic matched-prefix law | Unchanged. Mechanism can exist in nested-prefix scores. It did not appear here. |
