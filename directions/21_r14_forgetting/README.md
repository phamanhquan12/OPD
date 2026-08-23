# R14 — later training forgets earlier teacher KL, so replay

**Status:** `KILL_R14`

This folder is a snapshot of the code used for this direction (implementation,
data prep, model download, experiment launch, evaluation). Hugging Face weights
and the 8.8M MS MARCO collection are **not** stored here; they are downloaded
at run time.

Scientific record (numbers, gates, why we stopped): `../../canvas_notes/r14-a0-forgetting.md`

Do not reopen a killed or parked method on BGE-base × MiniLM-L6 Top-32.

## What we asked

After fitting the next 2,000 questions, does teacher KL on the previous bank bounce up?

## Models and data

Student query encoder: `BAAI/bge-base-en-v1.5` (R12-A1 also small/large). Document index frozen.
Teacher: `cross-encoder/ms-marco-MiniLM-L-6-v2` (A1 also L2/L4).
Data: same MS MARCO 8.8M + TREC DL 19/20. K=32. τ_S≈0.0131, τ_T≈0.674. D_on=8000; 4 stages × 2000; seeds 13/17/29.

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


## Run the experiment

```bash
python -m opera.r14 a0 --root $R14_ROOT --v12-root $V12_ROOT
```


## Evaluation

median F-hat = −0.081 (needed ≥0.20). Later stages keep lowering old-bank KL. No replay.

## Layout

- `r14/` — code unique to this direction
- `colab/` — Colab launchers (if present)
- Shared MS MARCO runtime (download, index, eval) is **not** copied here. Use [`../_shared/opera/`](../_shared/README.md).


## Notes

R13 selectors stay PARK. Do not implement TSR replay.

To use the shared runtime (corpus prep / index / `opera.v12`):

```bash
export PYTHONPATH="<repo>/directions/_shared:$PYTHONPATH"
```

This folder’s unique sources are the top-level package directories listed above
(not a second copy of `opera/v12` or `opera/code`). Colab scripts still expect
the original workspace (`On-Policy-Distill/opera`).
