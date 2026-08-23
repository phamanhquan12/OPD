# R12 — match teacher strength to student size

**Status:** A0 toy `GO_R12_A0`; real BGE `KILL_R12_CAPACITY`. Invalid τ-swap grid does not count.

This folder is a snapshot of the code used for this direction (implementation,
data prep, model download, experiment launch, evaluation). Hugging Face weights
and the 8.8M MS MARCO collection are **not** stored here; they are downloaded
at run time.

Scientific record (numbers, gates, why we stopped): `../../canvas_notes/r12-capacity-exposure.md, ../../canvas_notes/r12-a1-pipeline-audit.md, ../../canvas_notes/ce-opd-claim-freeze.md`

Do not reopen a killed or parked method on BGE-base × MiniLM-L6 Top-32.

## What we asked

Should a bigger student get a stronger MiniLM teacher, given enough unique slates?

## Models and data

A0: synthetic latent-factor world (true rank 16).
A1: Student query encoder: `BAAI/bge-base-en-v1.5` (R12-A1 also small/large). Document index frozen.
Teacher: `cross-encoder/ms-marco-MiniLM-L-6-v2` (A1 also L2/L4).
Data: same MS MARCO 8.8M + TREC DL 19/20. K=32. τ_S≈0.0131, τ_T≈0.674.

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

A0 needs no MS MARCO (synthetic). A1 needs BGE indexes (small/base/large).

## Run the experiment

```bash
# A0 synthetic
python -m opera.r12 a0 --root $R12_ROOT

# A1 real BGE × MiniLM (24 valid cells). Do not rerun the τ-swapped 54-cell grid.
python -m opera.r12 a1 --root $R12_ROOT --v12-root $V12_ROOT
```


## Evaluation

Toy: T* tracks matched prefix (S=8 prefers T8 over T16). Real: I_ST≈0; small BGE +0.001–0.003; large slightly worse.

## Layout

- `r12/` — code unique to this direction
- `colab/` — Colab launchers (if present)
- Shared MS MARCO runtime (download, index, eval) is **not** copied here. Use [`../_shared/opera/`](../_shared/README.md).


## Notes

Stop choosing MiniLM layer count by student size. Do not launch 54 cells or shared-tower refresh for this claim.

To use the shared runtime (corpus prep / index / `opera.v12`):

```bash
export PYTHONPATH="<repo>/directions/_shared:$PYTHONPATH"
```

This folder’s unique sources are the top-level package directories listed above
(not a second copy of `opera/v12` or `opera/code`). Colab scripts still expect
the original workspace (`On-Policy-Distill/opera`).
