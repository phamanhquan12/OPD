# R4: available vs acquired teacher knowledge

**Agent note:** Repo-readable copy of a Cursor canvas. Treat this file as the source of truth if the canvas is unavailable.

| Field | Value |
| --- | --- |
| Canvas (Cursor IDE only) | `C:\Users\ADMIN\.cursor\projects\d-OPD\canvases\r4-feedback-sufficiency.canvas.tsx` |
| Status | Diagnostic: availability rises; acquisition stays at zero |
| Date | 2026-08-18 |
| Source | Drive `OPD/r4` |
| Protocol | Same R1 512×512 block. Vanilla OPD at 1000 steps (K=32 also at 5000). C is Top-10 teacher-agreement headroom vs S_θ0. |

Raising teacher-call budget K unlocks student-compatible structure (C_available up to 0.82 at K=256, vs C_free 0.96). The neural MiniLM closes none of that headroom. A(K) is ~0 because the numerator is ~0, not because availability is small.

| Quantity | Value |
| --- | ---: |
| C_free (rank 384) | 0.96 |
| C_available at K=256 | 0.82 |
| C_student at every K | 0.00 |
| A(K) = C_student / C_available | 0 |

C_available uses the trained student’s on-policy Top-K mask.

| K | C_available | C_student | A |
| ---: | ---: | ---: | ---: |
| 8 | −0.037 | −0.010 | 0.29* |
| 16 | 0.104 | −0.009 | −0.08 |
| 32 | 0.267 | −0.009 | −0.03 |
| 64 | 0.433 | −0.006 | −0.01 |
| 128 | 0.629 | −0.005 | −0.01 |
| 256 | 0.820 | −0.004 | 0.00 |
| 32 at 5000 steps | 0.271 | −0.009 | −0.03 |

\*K=8 A is a ratio of two near-zero negatives; do not interpret it as acquisition. Longer training at K=32 (5000 steps) does not move C_student.
