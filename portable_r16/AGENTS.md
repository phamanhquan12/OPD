# portable_r16 — isolated build context

Do not import `directions/`, `opera`, `v12`, `r12`–`r16`, or any sibling
OPD package. Port primitives into `src/opd_diag/` only.

GPU hosts get **Dockerfile + run.sh only**. `run.sh` pulls a digest-pinned
image and never `docker build`s on that host.

Scientific locks (same pair as R12–R16): BGE-base-en-v1.5 × MiniLM-L6, K=32.
Do not reopen killed/parked methods as methods on this pair. Do not implement
AQR. Do not train Qwen. Do not launch latent-R or a new selector/replay/relation
trainer from a failed diagnostic.

Gate ledger values: `PASS`, `FAIL`, `NOT RUN — UPSTREAM GATE`.
Debug overrides are invalid for scientific reporting.
