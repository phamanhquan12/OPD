# Freshness OPD — current vs static-diverse candidates

**Status:** Stopped as a method (not statistically supported)

This folder is a snapshot of the code used for this direction (implementation,
data prep, model download, experiment launch, evaluation). Hugging Face weights
and the 8.8M MS MARCO collection are **not** stored here; they are downloaded
at run time.

Scientific record (numbers, gates, why we stopped): `../../canvas_notes/opd-proposal-ledger.md (Fresh candidates) and ../../research_gaps/README.md`

Do not reopen a killed or parked method on BGE-base × MiniLM-L6 Top-32.

## What we asked

Is scoring the student’s latest top-32 better than a matched static diverse document set?

## Models and data

Student: `sentence-transformers/all-MiniLM-L6-v2` (bi-encoder).
Teacher: `cross-encoder/ms-marco-MiniLM-L-6-v2`.
Data: BEIR NFCorpus and SciFact (train qrels for training; held-out nDCG@10).

## Download / data prep

```bash
python download/download_corpus.py --corpus nfcorpus --data-dir data
python download/download_corpus.py --corpus scifact --data-dir data
python download/download_pilot_assets.py
```

BEIR zips come from `https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/`.


## Run the experiment

Factorial candidate-age study (the numbered freshness result):

```bash
PYTHONPATH=src python scripts/run_factorial.py --config <frozen_factorial_config.json>
PYTHONPATH=src python scripts/analyze_factorial.py --input <results>
```

OPERA freshness vs stale arms (later Tensara/BEIR loop) live under `opera_code/`.


## Evaluation

nDCG@10 primary; Recall@100 / MRR@10 secondary. Macro Δ_fresh = +0.00548, 95% CI includes 0, Holm p=0.713.

## Layout

- `src/candidate_opd/` — dataset loaders, encoders, factorial analysis, metrics
- `scripts/` — download, run, analyze, freeze-manifest
- `docs/` — preregistration and conclusions
- `opera_code/` — OPERA train/eval helpers used in the same lab


## Notes

Cannot claim freshness as the method. Effect too small / uncertain.

To import `opera.*` from this folder:

```bash
export PYTHONPATH="$(pwd):$PYTHONPATH"
```

Colab launchers under `colab/` were written for the original workspace
(`/mnt/d/OPD` + package `On-Policy-Distill/opera`). They still work from that
layout. From this snapshot, prefer `python -m opera.<pkg> ...` with `PYTHONPATH`
set as above.
