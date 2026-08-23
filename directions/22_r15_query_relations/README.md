# R15 — align student geometry with teacher query–query similarity

**Status:** `KILL_R15_A0` then `KILL_R15_FINAL`. OPERA B1 not unlocked.

This folder is a snapshot of the code used for this direction (implementation,
data prep, model download, experiment launch, evaluation). Hugging Face weights
and the 8.8M MS MARCO collection are **not** stored here; they are downloaded
at run time.

Scientific record (numbers, gates, why we stopped): `../../canvas_notes/r15-a0-opera.md, ../../canvas_notes/r15-a0b-crossprobe.md`

Do not reopen a killed or parked method on BGE-base × MiniLM-L6 Top-32.

## What we asked

If two questions have similar MiniLM score patterns, should OPD align that geometry?

## Models and data

Student query encoder: `BAAI/bge-base-en-v1.5` (R12-A1 also small/large). Document index frozen.
Teacher: `cross-encoder/ms-marco-MiniLM-L-6-v2` (A1 also L2/L4).
Data: same MS MARCO 8.8M + TREC DL 19/20. K=32. τ_S≈0.0131, τ_T≈0.674. 512 nested train queries; m=32 then A=32/B=128 probes.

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

Uses R13 Top-32 students (seeds 13/17/29).

## Run the experiment

```bash
python -m opera.r15 a0 --root $R15_ROOT --v12-root $V12_ROOT
python -m opera.r15 a0b --root $R15_ROOT --v12-root $V12_ROOT
```


## Evaluation

Signatures real (std Rᵀ=0.283). CKA 0.377→0.378. A0b ρ(Rᴬ,Rᴮ)=0.173 (bar 0.20); ρ vs gradients 0.001.

## Layout

- `opera/r15/` — a0, a0b, meaning, analyze
- `opera/r13/` student paths
- `opera/v12/` + `opera/code/`

## Notes

Do not implement relation / CKA distillation on this pair. Do not add Qwen.

To import `opera.*` from this folder:

```bash
export PYTHONPATH="$(pwd):$PYTHONPATH"
```

Colab launchers under `colab/` were written for the original workspace
(`/mnt/d/OPD` + package `On-Policy-Distill/opera`). They still work from that
layout. From this snapshot, prefer `python -m opera.<pkg> ...` with `PYTHONPATH`
set as above.
