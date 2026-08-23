# R3 — does the student’s top-K hide useful teacher modes?

**Status:** Hypothesis not supported. Diagnostic only.

This folder is a snapshot of the code used for this direction (implementation,
data prep, model download, experiment launch, evaluation). Hugging Face weights
and the 8.8M MS MARCO collection are **not** stored here; they are downloaded
at run time.

Scientific record (numbers, gates, why we stopped): `../../canvas_notes/r3-spectral-observability.md`

Do not reopen a killed or parked method on BGE-base × MiniLM-L6 Top-32.

## What we asked

Do random or score-stratified probes reveal teacher structure that student Top-K conceals?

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
python -m opera.r3 --root $R3_ROOT --v12-root $V12_ROOT --r1-root $R1_ROOT
```


## Evaluation

SoftImpute rank-384, K=64. Student Top-K C_mask≈0.45; random −0.27; stratified −0.30; free SVD 0.96.

## Layout

- `opera/r3/` — masks, SoftImpute, spectrum
- `opera/r1/`, `opera/r2/`
- `opera/v12/` + `opera/code/`

## Notes

Do not build a sampler whose pitch is ‘the policy hides the good modes.’

To import `opera.*` from this folder:

```bash
export PYTHONPATH="$(pwd):$PYTHONPATH"
```

Colab launchers under `colab/` were written for the original workspace
(`/mnt/d/OPD` + package `On-Policy-Distill/opera`). They still work from that
layout. From this snapshot, prefer `python -m opera.<pkg> ...` with `PYTHONPATH`
set as above.
