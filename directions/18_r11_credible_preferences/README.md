# R11 — MC-dropout stable teacher pairs

**Status:** `KILL_CP_OPD`

This folder is a snapshot of the code used for this direction (implementation,
data prep, model download, experiment launch, evaluation). Hugging Face weights
and the 8.8M MS MARCO collection are **not** stored here; they are downloaded
at run time.

Scientific record (numbers, gates, why we stopped): `../../canvas_notes/r11-cp-opd-diagnostic.md, ../../canvas_notes/cp-opd-claim-freeze.md`

Do not reopen a killed or parked method on BGE-base × MiniLM-L6 Top-32.

## What we asked

Should we ignore teacher pairwise preferences that flip under dropout?

## Models and data

Student candidates: MiniLM Top-32.
Teacher: `BAAI/bge-reranker-v2-m3` with native dropout p=0.1, M=8.
2048 hypothesis_confirm queries + TREC DL 2019/2020 judged pairs (15,249).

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


## Run the experiment

```bash
python -m opera.r11 --root $R11_ROOT --v12-root $V12_ROOT
```


## Evaluation

|Δ| AUROC 0.74 vs |p̂−0.5| 0.62. ~16% edges Wilson-unresolved. Do not train RankNet CP-OPD.

## Layout

- `opera/r11/` — teacher_mc, pairs, collect, audit
- `opera/v12/` + `opera/code/`

## Notes

Uncertainty is real; it is not a better filter than the score gap.

To import `opera.*` from this folder:

```bash
export PYTHONPATH="$(pwd):$PYTHONPATH"
```

Colab launchers under `colab/` were written for the original workspace
(`/mnt/d/OPD` + package `On-Policy-Distill/opera`). They still work from that
layout. From this snapshot, prefer `python -m opera.<pkg> ...` with `PYTHONPATH`
set as above.
