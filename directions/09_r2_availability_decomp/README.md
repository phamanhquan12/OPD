# R2 — decompose available vs acquired teacher structure

**Status:** Diagnostic used by R3–R9. Not a method.

This folder is a snapshot of the code used for this direction (implementation,
data prep, model download, experiment launch, evaluation). Hugging Face weights
and the 8.8M MS MARCO collection are **not** stored here; they are downloaded
at run time.

Scientific record (numbers, gates, why we stopped): `Supports R3–R9 canvases; no standalone method claim.`

Do not reopen a killed or parked method on BGE-base × MiniLM-L6 Top-32.

## What we asked

How much of the teacher matrix is recoverable from a mask, and how much does the student acquire?

## Models and data

Same V12 MiniLM query encoder + BGE-m3 teacher, evaluated on the frozen R1 512×512 query–document block (not a new corpus encode).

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
python -m opera.r2 --root $R2_ROOT --v12-root $V12_ROOT --r1-root $R1_ROOT
```


## Evaluation

C_available vs C_student on the R1 block. Feeds R3 masks and R4 K-sweep.

## Layout

- `opera/r2/` — decompose, mask, complete
- `opera/r1/` reused
- `opera/v12/` + `opera/code/`

## Notes

Keep with the MiniLM 512×512 block. Do not ship as a sampler.

To import `opera.*` from this folder:

```bash
export PYTHONPATH="$(pwd):$PYTHONPATH"
```

Colab launchers under `colab/` were written for the original workspace
(`/mnt/d/OPD` + package `On-Policy-Distill/opera`). They still work from that
layout. From this snapshot, prefer `python -m opera.<pkg> ...` with `PYTHONPATH`
set as above.
