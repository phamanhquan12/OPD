# R10 — predict which questions’ updates help which others

**Status:** `KILL_TU_OPD`

This folder is a snapshot of the code used for this direction (implementation,
data prep, model download, experiment launch, evaluation). Hugging Face weights
and the 8.8M MS MARCO collection are **not** stored here; they are downloaded
at run time.

Scientific record (numbers, gates, why we stopped): `../../canvas_notes/r10-transfer-utility.md, ../../canvas_notes/tu-opd-claim-freeze.md`

Do not reopen a killed or parked method on BGE-base × MiniLM-L6 Top-32.

## What we asked

Can a critic predict ρ_ij = whether a virtual OPD step on q_i helps q_j?

## Models and data

Student query encoder: `sentence-transformers/all-MiniLM-L6-v2` (document encoder/index frozen).
Teacher: `BAAI/bge-reranker-v2-m3`.
Data: MS MARCO passage collection (BeIR/msmarco, ~8.8M) + TREC DL 2019/2020. 2048 held-out query-disjoint pairs. No qrels in the critic.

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

Needs vanilla_s13 checkpoints at steps 0/500/2000/5000.

## Run the experiment

```bash
python -m opera.r10 --root $R10_ROOT --v12-root $V12_ROOT
```


## Evaluation

Held-out Spearman 0.024 (GO was 0.20). Harm AUROC 0.55. Local ΔL>0 ~90%. Do not implement TU-OPD.

## Layout

- `r10/` — code unique to this direction
- `colab/` — Colab launchers (if present)
- Shared MS MARCO runtime (download, index, eval) is **not** copied here. Use [`../_shared/opera/`](../_shared/README.md).


## Notes

Do not rescue with pack-level virtual-update reweighting, Jacobians/TAG, or entropy selectors.

To use the shared runtime (corpus prep / index / `opera.v12`):

```bash
export PYTHONPATH="<repo>/directions/_shared:$PYTHONPATH"
```

This folder’s unique sources are the top-level package directories listed above
(not a second copy of `opera/v12` or `opera/code`). Colab scripts still expect
the original workspace (`On-Policy-Distill/opera`).
