# R16 Direct-z — upper bound of Top-32 MiniLM scores

**Status:** `GO_R16_AMORTIZATION` (Case A). AQR **not implemented**.

This folder is a snapshot of the code used for this direction (implementation,
data prep, model download, experiment launch, evaluation). Hugging Face weights
and the 8.8M MS MARCO collection are **not** stored here; they are downloaded
at run time.

Scientific record (numbers, gates, why we stopped): `../../canvas_notes/r16-a0-direct-z.md`

Do not reopen a killed or parked method on BGE-base × MiniLM-L6 Top-32.

## What we asked

How much nDCG is sitting in those 32 MiniLM scores if we may move each query vector on the sphere?

## Models and data

Student query encoder: `BAAI/bge-base-en-v1.5` (R12-A1 also small/large). Document index frozen.
Teacher: `cross-encoder/ms-marco-MiniLM-L-6-v2` (A1 also L2/L4).
Data: same MS MARCO 8.8M + TREC DL 19/20. K=32. τ_S≈0.0131, τ_T≈0.674. No encoder training. Frozen C_0. Sphere-SGD + backtracking, 50 steps, lr=0.05.

## Download / data prep

Hugging Face + ir-datasets/NIST (no files in git):

```bash
export PYTHONPATH="<repo>/directions/_shared:$PYTHONPATH"
export V12_ROOT=/path/to/drive/OPD/v12   # corpus, index, teacher cache
python -m opera.v12 prepare-data --root $V12_ROOT
python -m opera.v12 build-index --root $V12_ROOT
python -m opera.v12 calibrate --root $V12_ROOT
```

`prepare-data` pulls BeIR/msmarco via `opera/code/prep_data.py`. TREC DL files are fetched by `opera/v12/trecdl.py` (Azure query TSVs + ir-datasets qrel mirrors). Models download through `sentence-transformers` / `transformers` into `$HF_HOME`.

Uses R13 Top-32 OPD checkpoints for the trained-OPD baseline.

## Run the experiment

```bash
python -m opera.r16 a0 --root $R16_ROOT --v12-root $V12_ROOT
python -m opera.r16 a0-analyze --root $R16_ROOT
```

Invalid Adam lr=0.1 run is archived and must not be treated as Case C.


## Evaluation

n=2000 official MS MARCO passage-dev + TREC n=97. Direct-z nDCG@10 0.457 vs frozen 0.404 vs OPD 0.405 vs MiniLM rerank 0.459. CIs exclude 0.

## Layout

- `r16/` — code unique to this direction
- `colab/` — Colab launchers (if present)
- Shared MS MARCO runtime (download, index, eval) is **not** copied here. Use [`../_shared/opera/`](../_shared/README.md).


## Notes

Oracle, not the paper (TOUR/ReFIT/TTT-Embed occupy test-time query refinement). Next named method is amortizing z* into a shared encoder after a novelty check. Do not implement AQR in this snapshot.

To use the shared runtime (corpus prep / index / `opera.v12`):

```bash
export PYTHONPATH="<repo>/directions/_shared:$PYTHONPATH"
```

This folder’s unique sources are the top-level package directories listed above
(not a second copy of `opera/v12` or `opera/code`). Colab scripts still expect
the original workspace (`On-Policy-Distill/opera`).
