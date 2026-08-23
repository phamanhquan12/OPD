# R12-A0: capacity–exposure phase diagram

**Agent note:** Repo-readable copy of a Cursor canvas. Treat this file as the source of truth if the canvas is unavailable.

| Field | Value |
| --- | --- |
| Canvas (Cursor IDE only) | `C:\Users\ADMIN\.cursor\projects\d-OPD\canvases\r12-capacity-exposure.canvas.tsx` |
| Status | `GO_R12_A0` — toy diagnostic, not a method. Real BGE later killed: [`r12-a1-pipeline-audit.md`](r12-a1-pipeline-audit.md) |
| Date | 2026-08-18 |
| Source | `r12_work/reports/r12_a0_summary.json` |
| Protocol | Synthetic latent-factor retrieval. True rank 16, student prefix rank r_S ∈ {2, 4, 8}, teacher prefix rank r_T ∈ {2, 4, 8, 16}, k=32, reverse-KL OPD, 3 seeds. D_on counts unique student Top-32 query-slates, not pairs. |

## GO_R12_A0 — narrower law than the cartoon

T*(S) moves with student rank (2 → 4 → 8). Teacher quality alone fails: Q(T16)=1.00 vs Q(T8)=0.28, but ΔnDCG(S=8, T16)=0.168 < ΔnDCG(S=8, T8)=0.203. The constructed residual does not vanish with more slates. The cartoon “large student wants T_max” did not appear: T* tracks matched prefix capacity, not the strongest teacher. Do not train a new method. Stage A1 (BGE × MiniLM L2/L4/L6) is allowed as the same diagnostic, not as a router or projected-KD method.

| Headline | Value |
| --- | --- |
| T*(r_S) at D_on=1024 | 2 → 4 → 8 |
| ΔnDCG S=8, T16 vs T8 | 0.168 vs 0.203 |
| S=2/T16 residual² after 1024 slates | ~400 |
| Method | none; vanilla reverse-KL only |

## ΔnDCG@10 vs teacher rank

Vertical axis is improvement over the shared 1-factor init, mean of 3 seeds. Gold labels are the true 16-factor ranking.

**Student rank 2** (ceiling is teacher T2 quality ~0.056; T*=2)

| D_on | T2 | T4 | T8 | T16 |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 0.013 | 0.013 | 0.012 | 0.012 |
| 256 | 0.015 | 0.012 | 0.011 | 0.014 |
| 1024 | 0.017 | 0.015 | 0.011 | 0.013 |

**Student rank 4** (T*=4)

| D_on | T2 | T4 | T8 | T16 |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 0.016 | 0.065 | 0.063 | 0.055 |
| 256 | 0.019 | 0.077 | 0.068 | 0.072 |
| 1024 | 0.021 | 0.074 | 0.073 | 0.066 |

**Student rank 8** (T*=8, not 16)

| D_on | T2 | T4 | T8 | T16 |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 0.007 | 0.051 | 0.153 | 0.121 |
| 256 | 0.005 | 0.063 | 0.206 | 0.161 |
| 1024 | 0.015 | 0.057 | 0.203 | 0.168 |

D_on 64→1024 adds +0.05 on T8, +0.05 on T16, still below T8.

## Teacher quality vs transfer at D_on=1024

Mean ΔnDCG@10, 3 seeds. Held-out 256 queries, binary nDCG vs true top-10.

| Teacher | Q: nDCG@10 vs gold | Δ S=2 | Δ S=4 | Δ S=8 |
| --- | ---: | ---: | ---: | ---: |
| T2 (prefix 2) | 0.056 | 0.017 | 0.021 | 0.015 |
| T4 (prefix 4) | 0.123 | 0.015 | 0.074 | 0.057 |
| T8 (prefix 8) | 0.278 | 0.011 | 0.073 | 0.203 |
| T16 (true ranker) | 1.000 | 0.013 | 0.066 | 0.168 |

T16 is a strictly better ranker than T8 and a worse distillation target for every student that cannot represent all 16 factors.

## Reachability κ and novelty ν at init

κ_init:

|  | T2 | T4 | T8 | T16 |
| --- | ---: | ---: | ---: | ---: |
| S=2 | 1.00 | 0.37 | 0.19 | 0.13 |
| S=4 | 1.00 | 1.00 | 0.49 | 0.31 |
| S=8 | 1.00 | 1.00 | 1.00 | 0.60 |

ν_init:

|  | T2 | T4 | T8 | T16 |
| --- | ---: | ---: | ---: | ---: |
| S=2 | 0.37 | 0.45 | 0.47 | 0.48 |
| S=4 | 0.39 | 0.46 | 0.47 | 0.48 |
| S=8 | 0.40 | 0.45 | 0.47 | 0.48 |

High ν and low κ is the target quadrant: the teacher disagrees, but most of the correction r = t̃ − s̃ lies outside col(J). S=2/T16 is that cell (ν=0.48, κ=0.13). Residual² after 1024 slates is 404, vs 405 at init. More D_on does not remove (I−P_J)r.

## GO / KILL against the written rule

| Signature | Required | A0 result |
| --- | --- | --- |
| T*(S) shifts with N_S | Yes | T* = 2, 4, 8 |
| Stronger teacher, worse transfer | Yes | S=8: T16 < T8 |
| Residual survives D_on | Yes | Mismatch residual² unchanged |
| D_on helps compatible more (auto) | Full GO_R12 | Fail: +0.014 vs +0.012 |
| D_on rescues small-S/strong-T | Qualitative | No. S=2/T8: 0.012 → 0.011 |
| Large S wants T_max | Cartoon | No. T*(S=8)=8, not 16 |

## Construction caveat for Stage A1

Teachers here are nested prefixes of the same factors the student uses. T_max always includes unrealizable coordinates whenever r_S < 16, so T_max cannot be T* by construction. MiniLM-L2/L4/L6 is a quality ladder in one family, not a nested factor prefix. A1 is the test of whether the matched-capacity peak survives when “stronger” is not “strictly more orthogonal factors.” Freeze the same reverse-KL OPD. No router, no projected targets, no RankNet, no critic.
