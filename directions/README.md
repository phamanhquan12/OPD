# Code by direction

How to run a clone: [`REPRODUCE.md`](REPRODUCE.md).

Each folder has a README plus **that proposal’s unique code**. The MS MARCO
helpers that every V12–R16 experiment imported (`v12`, `scripts/code`) are
**not** copied into each folder. They live once in [`_shared/scripts/`](_shared/README.md).

`01_freshness_opd/beir_helpers/` is different: those are the older OPERA-phase
scripts for the freshness study, not a duplicate of the V12 runtime.

| Folder | Direction | Status |
| --- | --- | --- |
| [`01_freshness_opd`](01_freshness_opd/README.md) | Freshness OPD — current vs static-diverse candidates | Stopped as a method (not statistically supported) |
| [`02_v1_v11_fpd`](02_v1_v11_fpd/README.md) | v1–v11 compact FPD / served top-10 extra loss | Not method-claim eligible (NFCorpus teacher pair accuracy 14.1%) |
| [`03_v12_csr`](03_v12_csr/README.md) | V12 CSR — down-weight updates that hurt other questions | Problem real (~22% harm); controller not unlocked (`csr_unlocked=false`) |
| [`04_v13_sct`](04_v13_sct/README.md) | V13 SCT — shared geometric cone | NOT SUPPORTED (Stage A flat / wrong sign). Stage B locked. |
| [`05_v14_parameter_conflict`](05_v14_parameter_conflict/README.md) | V14 — shared parameter realizability | Diagnostic null. No new training loss. |
| [`06_v15_qopd`](06_v15_qopd/README.md) | V15 Q-OPD — throw away the nullspace part of the update | NOT SUPPORTED. Q-OPD never trained. |
| [`07_v16_harm_stability`](07_v16_harm_stability/README.md) | V16 — is ‘this update is harmful’ a stable property? | Harm is not stable (ICC near 0). No critic. |
| [`08_r1_dual_encoder`](08_r1_dual_encoder/README.md) | R1 — how much teacher ranking fits a dual encoder? | Audit, not a method. Large C≈0.96 at rank 384. |
| [`09_r2_availability_decomp`](09_r2_availability_decomp/README.md) | R2 — decompose available vs acquired teacher structure | Diagnostic used by R3–R9. Not a method. |
| [`10_r3_spectral_observability`](10_r3_spectral_observability/README.md) | R3 — does the student’s top-K hide useful teacher modes? | Hypothesis not supported. Diagnostic only. |
| [`11_r4_feedback_sufficiency`](11_r4_feedback_sufficiency/README.md) | R4 — raise K; does the student finally acquire the teacher? | Availability rises; acquisition stays ~0. Diagnostic. |
| [`12_r5_fixed_doc_oracle`](12_r5_fixed_doc_oracle/README.md) | R5 — freeze MiniLM documents; free query vector only | Diagnostic succeeded: C_fixed-doc ≈ 0.70; student still ~0. |
| [`13_r6_free_query`](13_r6_free_query/README.md) | R6 — free per-query vector under reverse-KL | Diagnostic. Reverse-KL reaches ~0.31, not the 0.70 oracle. Shared encoder ~0. |
| [`14_r7_localization`](14_r7_localization/README.md) | R7 — can a shared encoder memorize the 512 audit queries? | Diagnostic. Shared encoder can memorize RKL (C≈0.32) but does not generalize from 476k train. |
| [`15_r8_identifiable_subspace`](15_r8_identifiable_subspace/README.md) | R8 — keep pretrained query in the slate nullspace | `KILL_SUBSPACE` |
| [`16_r9_oracle_amortizability`](16_r9_oracle_amortizability/README.md) | R9 — train encoder to output R5’s z* | `QUERY_SPECIFIC` (does **not** kill R16 Direct-z as a ceiling test) |
| [`17_r10_transfer_utility`](17_r10_transfer_utility/README.md) | R10 — predict which questions’ updates help which others | `KILL_TU_OPD` |
| [`18_r11_credible_preferences`](18_r11_credible_preferences/README.md) | R11 — MC-dropout stable teacher pairs | `KILL_CP_OPD` |
| [`19_r12_capacity_exposure`](19_r12_capacity_exposure/README.md) | R12 — match teacher strength to student size | A0 toy `GO_R12_A0`; real BGE `KILL_R12_CAPACITY`. Invalid τ-swap grid does not count. |
| [`20_r13_support_coverage`](20_r13_support_coverage/README.md) | R13 — show MiniLM a more diverse 32, not just Top-32 | A0 `GO_R13_A0` (coverage real); B1 `PARK_R13_B1` (nDCG does not beat Top-32) |
| [`21_r14_forgetting`](21_r14_forgetting/README.md) | R14 — later training forgets earlier teacher KL, so replay | `KILL_R14` |
| [`22_r15_query_relations`](22_r15_query_relations/README.md) | R15 — align student geometry with teacher query–query similarity | `KILL_R15_A0` then `KILL_R15_FINAL`. OPERA B1 not unlocked. |
| [`23_r16_direct_z`](23_r16_direct_z/README.md) | R16 Direct-z — upper bound of Top-32 MiniLM scores | `GO_R16_AMORTIZATION` (Case A). AQR **not implemented**. |

Shared scientific narrative: [`../README.md`](../README.md) and [`../canvas_notes/`](../canvas_notes/README.md).

Weights and MS MARCO passages are downloaded at run time (Hugging Face / BEIR / NIST). They are not in git.

Shared runtime: [`_shared/scripts/v12`](_shared/scripts/v12) (corpus, index, teacher cache) and [`_shared/scripts/code`](_shared/scripts/code) (download/eval). Colab scripts still expect the original workspace `On-Policy-Distill/opera`.
