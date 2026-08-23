# R7 — can a shared encoder memorize the 512 audit queries?

**Status:** Diagnostic. Shared encoder can memorize RKL (C≈0.32) but does not generalize from 476k train.

This folder is a snapshot of the code used for this direction (implementation,
data prep, model download, experiment launch, evaluation). Hugging Face weights
and the 8.8M MS MARCO collection are **not** stored here; they are downloaded
at run time.

Scientific record (numbers, gates, why we stopped): `../../canvas_notes/r7-localization-controls.md`

Do not reopen a killed or parked method on BGE-base × MiniLM-L6 Top-32.

## What we asked

Is R6’s ‘shared encoder = 0’ just train/test mismatch?

## Models and data

Same V12 MiniLM query encoder + BGE-m3 teacher, evaluated on the frozen R1 512×512 query–document block (not a new corpus encode). Neural runs train on final_train (476,115 queries); the 512 block is held out.

## Download / data prep

Hugging Face + ir-datasets/NIST (no files in git):

```bash
export PYTHONPATH="$(pwd):$PYTHONPATH"
export V12_ROOT=/path/to/drive/OPD/v12   # corpus, index, teacher cache
python -m opera.v12 prepare-data --root $V12_ROOT
python -m opera.v12 build-index --root $V12_ROOT
python -m opera.v12 calibrate --root $V12_ROOT
```

`prepare-data` pulls BeIR/msmarco via `opera/code/prep_data.py`. TREC DL files are fetched by `opera/v12/trecdl.py` (Azure query TSVs + ir-datasets qrel mirrors). Models download through `sentence-transformers` / `transformers` into `$HF_HOME`.

Requires the R1 block under `$R1_ROOT` (built once, reused by R2–R9).

## Run the experiment

```bash
python -m opera.r7 --root $R7_ROOT --v12-root $V12_ROOT
```


## Evaluation

On-block shared RKL 0.32 ≈ free-z RKL 0.31. Train on final_train → eval on block ≈ 0. Score-fit loss C≈−0.36.

## Layout

- `opera/r7/` — memorize, train_neural, free_z_score
- `opera/r6/` (shared optimizer)
- `opera/v12/` + `opera/code/`

## Notes

Score regression as a training loss destroys ranking on the MiniLM sphere. Not a method.

To import `opera.*` from this folder:

```bash
export PYTHONPATH="$(pwd):$PYTHONPATH"
```

Colab launchers under `colab/` were written for the original workspace
(`/mnt/d/OPD` + package `On-Policy-Distill/opera`). They still work from that
layout. From this snapshot, prefer `python -m opera.<pkg> ...` with `PYTHONPATH`
set as above.
