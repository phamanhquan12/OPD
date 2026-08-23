# SCT-OPD / V13 — Shared-Cone Transport On-Policy Distillation

## Research lock (do not reopen as V12 revision)

| Artifact | Status |
|---|---|
| V12 Headroom (BGE→MiniLM) | **PASS** — ΔnDCG@10 = 0.0971, CI [0.0881, 0.1057] |
| V12 H1 | **PASS** — p_harm ≈ 0.221, LCB ≈ 0.196 |
| V12 H2 | **INCONCLUSIVE** — R²_imp,cross = 0.0157 < 0.02; R²_imp,qrel = 0.0634 |
| CSR unlock | **false** |

Do **not** modify `colab_logs/_v12_h2_confirmatory_status.json`.
Do **not** rerun V12 H1/H2 as if SCT were another CSR revision.
Do **not** rename V13 exploratory outputs as V12 confirmation.

Lineage: OPERA/V1 (candidate-policy fails) → V12 (local absorption ≠ transport) → V13 (shared geometry of teacher corrections).

## Thesis

A cross-encoder can request many query-specific ranking corrections; a shared dense retriever should preferentially absorb the component that admits a compact shared geometric structure in query embedding space.

Each teacher preference \(a \succ b\) on frozen docs is a half-space \((v_a - v_b)^\top z > 0\). SCT jointly solves for a low-nuclear-norm correction matrix \(\Delta Z\) on current-student support, then trains the query encoder toward detached normalized targets. No qrels, no ρ, no virtual acceptance, no KL mix in first experiments.

**Claim boundary:** low output-space rank ≠ proof of neural parameter-space realizability.

## Layout

```
opera/v13/          # this package
runs/v13/           # under $V13_ROOT
reports/v13/
```

Reuses V12 corpus, frozen index, teacher cache, partitions, checkpoints via `--v12-root` / `$V12_ROOT`.

## Progression

1. **Stage A (DONE — NOT SUPPORTED)** — output-space spectral diagnosis vs ρ. Flat / wrong-sign. SCT Stage B/C **locked**.
2. Do **not** invent SCT v2 from this. Next track is **V14-A** (parameter realizability).
3. Qwen confirmation only after a mechanism that Stage A/B-style diagnostics actually support.

## CLI

```bash
python -m opera.v13 status
python -m opera.v13 test-solver
# LOCKED:
python -m opera.v13 one-step
python -m opera.v13 train --arm sct
```

See `opera/v14/` for the next exploratory diagnostic.
