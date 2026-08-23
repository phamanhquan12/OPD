# R13 — show MiniLM a more diverse 32, not just Top-32

**Status:** A0 `GO_R13_A0` (coverage real); B1 `PARK_R13_B1` (nDCG does not beat Top-32)

This folder is a snapshot of the code used for this direction (implementation,
data prep, model download, experiment launch, evaluation). Hugging Face weights
and the 8.8M MS MARCO collection are **not** stored here; they are downloaded
at run time.

Scientific record (numbers, gates, why we stopped): `../../canvas_notes/r13-a0-sc-opd.md, ../../canvas_notes/r13-b1-preregister.md`

Do not reopen a killed or parked method on BGE-base × MiniLM-L6 Top-32.

## What we asked

If we pick 32 documents with student-score coverage (keep top 8, spread the rest), does nDCG rise?

## Models and data

Student query encoder: `BAAI/bge-base-en-v1.5` (R12-A1 also small/large). Document index frozen.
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

Needs the BGE-base frozen index used in R12-A1.

## Run the experiment

```bash
python -m opera.r13 a0 --root $R13_ROOT --v12-root $V12_ROOT
python -m opera.r13 b1 --root $R13_ROOT --v12-root $V12_ROOT
```


## Evaluation

A0: SC coverage 0.791 vs Top-32 0.582. B1 mean ΔnDCG Top32 +0.00324 vs SC +0.00290. Random32 negative.

## Layout

- `r13/` — code unique to this direction
- `colab/` — Colab launchers (if present)
- Shared MS MARCO runtime (download, index, eval) is **not** copied here. Use [`../_shared/opera/`](../_shared/README.md).


## Notes

Do not invent another selector. Do not jump to Qwen to save this pair.

To use the shared runtime (corpus prep / index / `opera.v12`):

```bash
export PYTHONPATH="<repo>/directions/_shared:$PYTHONPATH"
```

This folder’s unique sources are the top-level package directories listed above
(not a second copy of `opera/v12` or `opera/code`). Colab scripts still expect
the original workspace (`On-Policy-Distill/opera`).
