# V15 Q-OPD — throw away the nullspace part of the update

**Status:** NOT SUPPORTED. Q-OPD never trained.

This folder is a snapshot of the code used for this direction (implementation,
data prep, model download, experiment launch, evaluation). Hugging Face weights
and the 8.8M MS MARCO collection are **not** stored here; they are downloaded
at run time.

Scientific record (numbers, gates, why we stopped): `../../canvas_notes/opd-proposal-ledger.md (V14–V15); opera/v15/README.md`

Do not reopen a killed or parked method on BGE-base × MiniLM-L6 Top-32.

## What we asked

Can we pick an equivalent local update that does less damage on other questions?

## Models and data

Student query encoder: `sentence-transformers/all-MiniLM-L6-v2` (document encoder/index frozen).
Teacher: `BAAI/bge-reranker-v2-m3`.
Data: MS MARCO passage collection (BeIR/msmarco, ~8.8M) + TREC DL 2019/2020.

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

Requires `$V12_ROOT`.

## Run the experiment

```bash
python -m opera.v15 diagnose-null --root $V15_ROOT --v12-root $V12_ROOT --device cuda
```


## Evaluation

Decompose p_OPD = p_eff + p_null; check whether nullspace tracks ρ. Story did not show up.

## Layout

- `v15/` — code unique to this direction
- `colab/` — Colab launchers (if present)
- Shared MS MARCO runtime (download, index, eval) is **not** copied here. Use [`../_shared/opera/`](../_shared/README.md).


## Notes

Not ideal-gradient cosine (Unmasking OPD). Not CSR reweighting.

To use the shared runtime (corpus prep / index / `opera.v12`):

```bash
export PYTHONPATH="<repo>/directions/_shared:$PYTHONPATH"
```

This folder’s unique sources are the top-level package directories listed above
(not a second copy of `opera/v12` or `opera/code`). Colab scripts still expect
the original workspace (`On-Policy-Distill/opera`).
