# Canvas notes (agent-readable)

Cursor canvases live **outside this repo** at

`C:\Users\ADMIN\.cursor\projects\d-OPD\canvases\*.canvas.tsx`

They are a live IDE view. Other agents, GitHub clones, and WSL tools often **cannot** open them. These markdown files are the repo copy of the same scientific record.

**How to use this folder**

1. Start with [`opd-proposal-ledger.md`](opd-proposal-ledger.md) for the one-page map.
2. Open the matching note for the round you care about. Numbers and gates here should match the canvas.
3. Plain-language narrative of the whole program is also in [`../README.md`](../README.md).
4. Do **not** treat a missing canvas as “no result.” If the note exists, the result was recorded.

**Locks (do not reopen as methods on BGE-base × MiniLM-L6 Top-32)**

| Lock | Meaning |
| --- | --- |
| `KILL_SUBSPACE` | R8: do not keep pretrained query in the slate nullspace |
| `QUERY_SPECIFIC` | R9: do not train encoder → R5 `z*` (this does **not** kill R16 Direct-z as a *ceiling test*) |
| `KILL_TU_OPD` | R10: no transfer-utility critic |
| `KILL_CP_OPD` | R11: no MC-dropout RankNet pair filter |
| `KILL_R12_CAPACITY` | R12-A1: no teacher-depth × student-size law on real BGE |
| `PARK_R13_B1` | R13: selectors do not beat Top-32 on nDCG |
| `KILL_R14` | no replay |
| `KILL_R15_A0` / `KILL_R15_FINAL` | no OPERA / relation / CKA loss |
| `GO_R16_AMORTIZATION` | Direct-z ceiling passed; AQR not implemented |

Qwen was never unlocked. Do not invent another Top-32 selector, critic, replay, MiniLM-depth ladder, or relation loss on this pair.

**Still open:** amortize R16’s per-query `z*` into a shared encoder so MiniLM is not needed at test time, after a novelty check vs TOUR / ReFIT / TTT-Embed. Direct-z itself is the oracle, not the paper.

## Index

| Note | Canvas file | Status |
| --- | --- | --- |
| [Proposal ledger](opd-proposal-ledger.md) | `opd-proposal-ledger.canvas.tsx` | `GO_R16_AMORTIZATION` |
| [R16 Direct-z](r16-a0-direct-z.md) | `r16-a0-direct-z.canvas.tsx` | `GO_R16_AMORTIZATION` |
| [R15-A0b cross-probe](r15-a0b-crossprobe.md) | `r15-a0b-crossprobe.canvas.tsx` | `KILL_R15_FINAL` |
| [R15-A0 OPERA](r15-a0-opera.md) | `r15-a0-opera.canvas.tsx` | `KILL_R15_A0` |
| [R14 forgetting](r14-a0-forgetting.md) | `r14-a0-forgetting.canvas.tsx` | `KILL_R14` |
| [R13-B1 training](r13-b1-preregister.md) | `r13-b1-preregister.canvas.tsx` | `PARK_R13_B1` |
| [R13-A0 coverage](r13-a0-sc-opd.md) | `r13-a0-sc-opd.canvas.tsx` | `GO_R13_A0` (diagnostic; B1 parked) |
| [R12-A1 real BGE](r12-a1-pipeline-audit.md) | `r12-a1-pipeline-audit.canvas.tsx` | `KILL_R12_CAPACITY` |
| [CE-OPD claim freeze](ce-opd-claim-freeze.md) | `ce-opd-claim-freeze.canvas.tsx` | claim freeze; A1 τ-swap was invalid |
| [R12-A0 synthetic](r12-capacity-exposure.md) | `r12-capacity-exposure.canvas.tsx` | `GO_R12_A0` (toy only) |
| [CP-OPD claim freeze](cp-opd-claim-freeze.md) | `cp-opd-claim-freeze.canvas.tsx` | killed by R11 |
| [R11 dropout pairs](r11-cp-opd-diagnostic.md) | `r11-cp-opd-diagnostic.canvas.tsx` | `KILL_CP_OPD` |
| [Scaling-law freeze](opd-scaling-law-freeze.md) | `opd-scaling-law-freeze.canvas.tsx` | parked; not next method |
| [TU-OPD claim freeze](tu-opd-claim-freeze.md) | `tu-opd-claim-freeze.canvas.tsx` | killed by R10 |
| [R10 transfer critic](r10-transfer-utility.md) | `r10-transfer-utility.canvas.tsx` | `KILL_TU_OPD` |
| [R9 amortizability](r9-oracle-amortizability.md) | `r9-oracle-amortizability.canvas.tsx` | `QUERY_SPECIFIC` |
| [R8 subspace](r8-identifiable-subspace.md) | `r8-identifiable-subspace.canvas.tsx` | `KILL_SUBSPACE` |
| [R7 localization](r7-localization-controls.md) | `r7-localization-controls.canvas.tsx` | diagnostic |
| [R6 free-z](r6-free-query-audit.md) | `r6-free-query-audit.canvas.tsx` | diagnostic |
| [R5 fixed-doc oracle](r5-fixed-doc-oracle.md) | `r5-fixed-doc-oracle.canvas.tsx` | diagnostic |
| [R4 availability](r4-feedback-sufficiency.md) | `r4-feedback-sufficiency.canvas.tsx` | diagnostic |
| [R3 spectral](r3-spectral-observability.md) | `r3-spectral-observability.canvas.tsx` | diagnostic |
| [v1 vs v11](v1-vs-v11-report.md) | `v1-vs-v11-report.canvas.tsx` | not method-eligible |
| [v11 score-space FPD](score-space-fpd.md) | `score-space-fpd.canvas.tsx` | not method-eligible |
| [v1–v3 objective failure](opd-objective-failure.md) | `opd-objective-failure.canvas.tsx` | not method-eligible |

Canvas path prefix: `C:\Users\ADMIN\.cursor\projects\d-OPD\canvases\`  
WSL equivalent: `/mnt/c/Users/ADMIN/.cursor/projects/d-OPD/canvases/`

Mirrored 2026-08-23 from the canvases then in that folder. If a later canvas is added, add a matching note here in the same turn.
