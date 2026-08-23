# V12 CSR — down-weight updates that hurt other questions

**Status:** Problem real (~22% harm); controller not unlocked (`csr_unlocked=false`)

This folder is a snapshot of the code used for this direction (implementation,
data prep, model download, experiment launch, evaluation). Hugging Face weights
and the 8.8M MS MARCO collection are **not** stored here; they are downloaded
at run time.

Scientific record (numbers, gates, why we stopped): `../../canvas_notes/opd-proposal-ledger.md (V12 CSR); opera/v12/PREREGISTRATION.md`

Do not reopen a killed or parked method on BGE-base × MiniLM-L6 Top-32.

## What we asked

Can we down-weight OPD updates that would hurt other student slates?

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


## Run the experiment

```bash
python -m opera.v12 test
python -m opera.v12 train --root $V12_ROOT --arm vanilla --method-tag vanilla_s13 --seed 13 --steps 5000
python -m opera.v12 h1 --root $V12_ROOT --method-tag h1_s13
python -m opera.v12 h2 --root $V12_ROOT --ckpt $V12_ROOT/runs/vanilla_s13/ckpt/step_002000
```

Colab: `colab/v12_colab.sh` (expects original workspace).


## Evaluation

Headroom ΔnDCG@10 ≈ +0.097 vs MiniLM. H1 p_harm ≈ 0.221. H2 R² ≈ 0.016 (needed 0.02). CSR never deployed.

## Layout

- `v12/` — CSR-OPD implementation (this direction’s code)
- `colab/` — Colab launchers
- Dataset download/eval helpers are in [`../_shared/opera/code/`](../_shared/README.md). Later rounds reuse this same `v12` package from `_shared` instead of copying it again.


## Notes

No labels in the training rule. Qwen pair is Stage 6 only and was not run.

To use the shared runtime (corpus prep / index / `opera.v12`):

```bash
export PYTHONPATH="<repo>/directions/_shared:$PYTHONPATH"
```

This folder’s unique sources are the top-level package directories listed above
(not a second copy of `opera/v12` or `opera/code`). Colab scripts still expect
the original workspace (`On-Policy-Distill/opera`).
