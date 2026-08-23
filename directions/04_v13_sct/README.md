# V13 SCT — shared geometric cone

**Status:** NOT SUPPORTED (Stage A flat / wrong sign). Stage B locked.

This folder is a snapshot of the code used for this direction (implementation,
data prep, model download, experiment launch, evaluation). Hugging Face weights
and the 8.8M MS MARCO collection are **not** stored here; they are downloaded
at run time.

Scientific record (numbers, gates, why we stopped): `../../canvas_notes/opd-proposal-ledger.md (V13); opera/v13/README.md`

Do not reopen a killed or parked method on BGE-base × MiniLM-L6 Top-32.

## What we asked

Do all questions share one low-complexity geometric correction in query space?

## Models and data

Student query encoder: `sentence-transformers/all-MiniLM-L6-v2` (document encoder/index frozen).
Teacher: `BAAI/bge-reranker-v2-m3`.
Data: MS MARCO passage collection (BeIR/msmarco, ~8.8M) + TREC DL 2019/2020. Reuses V12 corpus, index, teacher cache, checkpoints.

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

Requires an existing `$V12_ROOT` from direction 03.

## Run the experiment

```bash
python -m opera.v13 status
python -m opera.v13 test-solver
python -m opera.v13 diagnose --root $V13_ROOT --v12-root $V12_ROOT
```

Do **not** run `one-step` / `train --arm sct` (locked).


## Evaluation

Output-space spectral diagnosis vs ρ. No nDCG method claim. Geometry was not there.

## Layout

- `v13/` — code unique to this direction
- `colab/` — Colab launchers (if present)
- Shared MS MARCO runtime (download, index, eval) is **not** copied here. Use [`../_shared/opera/`](../_shared/README.md).


## Notes

Not a CSR v2. Next track was V14, not a new SCT loss.

To use the shared runtime (corpus prep / index / `opera.v12`):

```bash
export PYTHONPATH="<repo>/directions/_shared:$PYTHONPATH"
```

This folder’s unique sources are the top-level package directories listed above
(not a second copy of `opera/v12` or `opera/code`). Colab scripts still expect
the original workspace (`On-Policy-Distill/opera`).
