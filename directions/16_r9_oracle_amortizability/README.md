# R9 — train encoder to output R5’s z*

**Status:** `QUERY_SPECIFIC` (does **not** kill R16 Direct-z as a ceiling test)

This folder is a snapshot of the code used for this direction (implementation,
data prep, model download, experiment launch, evaluation). Hugging Face weights
and the 8.8M MS MARCO collection are **not** stored here; they are downloaded
at run time.

Scientific record (numbers, gates, why we stopped): `../../canvas_notes/r9-oracle-amortizability.md`

Do not reopen a killed or parked method on BGE-base × MiniLM-L6 Top-32.

## What we asked

Can MiniLM learn question text → R5 oracle vector z* on held-out queries?

## Models and data

Same V12 MiniLM query encoder + BGE-m3 teacher, evaluated on the frozen R1 512×512 query–document block (not a new corpus encode).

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

Requires the R1 block under `$R1_ROOT` (built once, reused by R2–R9).

## Run the experiment

```bash
python -m opera.r9 --root $R9_ROOT --v12-root $V12_ROOT
```


## Evaluation

OOF MiniLM toward z* C≈−0.07. Linear on z0 C≈−0.03. In-sample MiniLM C≈0.07. mean cos(z*,z0)=0.047, ||z*||≈85.

## Layout

- `r9/` — code unique to this direction
- `colab/` — Colab launchers (if present)
- Shared MS MARCO runtime (download, index, eval) is **not** copied here. Use [`../_shared/opera/`](../_shared/README.md).


## Notes

That z* is not a reusable function of the query. R16’s target is a different, small reverse-KL move on the unit sphere.

To use the shared runtime (corpus prep / index / `opera.v12`):

```bash
export PYTHONPATH="<repo>/directions/_shared:$PYTHONPATH"
```

This folder’s unique sources are the top-level package directories listed above
(not a second copy of `opera/v12` or `opera/code`). Colab scripts still expect
the original workspace (`On-Policy-Distill/opera`).
