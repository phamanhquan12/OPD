# R5 — freeze MiniLM documents; free query vector only

**Status:** Diagnostic succeeded: C_fixed-doc ≈ 0.70; student still ~0.

This folder is a snapshot of the code used for this direction (implementation,
data prep, model download, experiment launch, evaluation). Hugging Face weights
and the 8.8M MS MARCO collection are **not** stored here; they are downloaded
at run time.

Scientific record (numbers, gates, why we stopped): `../../canvas_notes/r5-fixed-doc-oracle.md`

Do not reopen a killed or parked method on BGE-base × MiniLM-L6 Top-32.

## What we asked

Is unused teacher ranking real inside MiniLM’s actual document geometry?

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
python -m opera.r5 --root $R5_ROOT --v12-root $V12_ROOT
```


## Evaluation

C_free 0.96; C_fixed-doc 0.70; C_available_fixed at K=256 = 0.70; C_student ≈ 0. Row-center teacher scores (raw CE LS is the wrong proxy).

## Layout

- `r5/` — code unique to this direction
- `colab/` — Colab launchers (if present)
- Shared MS MARCO runtime (download, index, eval) is **not** copied here. Use [`../_shared/opera/`](../_shared/README.md).


## Notes

Remaining design question is amortization, not candidate selection. R9 later showed this particular z* is not a reusable text→vector map.

To use the shared runtime (corpus prep / index / `opera.v12`):

```bash
export PYTHONPATH="<repo>/directions/_shared:$PYTHONPATH"
```

This folder’s unique sources are the top-level package directories listed above
(not a second copy of `opera/v12` or `opera/code`). Colab scripts still expect
the original workspace (`On-Policy-Distill/opera`).
