# v1–v11 compact FPD / served top-10 extra loss

**Status:** Not method-claim eligible (NFCorpus teacher pair accuracy 14.1%)

This folder is a snapshot of the code used for this direction (implementation,
data prep, model download, experiment launch, evaluation). Hugging Face weights
and the 8.8M MS MARCO collection are **not** stored here; they are downloaded
at run time.

Scientific record (numbers, gates, why we stopped): `../../canvas_notes/v1-vs-v11-report.md, ../../canvas_notes/score-space-fpd.md, ../../canvas_notes/opd-objective-failure.md`

Do not reopen a killed or parked method on BGE-base × MiniLM-L6 Top-32.

## What we asked

Should we also train the student to match the served top-10 order, not only teacher scores?

## Models and data

Student: `sentence-transformers/all-MiniLM-L6-v2` (rev `c9745ed1d9f207416be6d2e6f8de32d1f16199bf`).
Teacher: `cross-encoder/ms-marco-MiniLM-L6-v2` (rev `c5ee24cb16019beea0893ab7796b1df96625c6b8`).
Frozen document embeddings. NFCorpus + SciFact. Seeds 13,17,23,29,31.

## Download / data prep

The benchmark script downloads student/teacher from Hugging Face on first run (`huggingface_hub.snapshot_download`). BEIR corpora as in direction 01.

```bash
python download/download_corpus.py --corpus nfcorpus --data-dir data
python download/download_corpus.py --corpus scifact --data-dir data
```


## Run the experiment

```bash
python small_model_objective_benchmark.py
```

Self-contained Colab-CLI script: resumable per corpus/arm/seed on Drive. Candidate arm is `certified_only_frontier` (v11).


## Evaluation

Mean nDCG@10 over 5 seeds. v11: NFCorpus 0.318, SciFact 0.714. SciFact Recall@100 dropped vs v6. Not publishable as a method.

## Layout

- `small_model_objective_benchmark.py` — train + eval loop (v1–v11 arms)
- `small_model_objective_benchmark_protocol.md` — frozen protocol
- `validate_small_model_benchmark_static.py` — static checks
- `docs/` — distillability-frontier protocol (Jacobian FPD was a separate unrun Qwen track)
- `download/` — BEIR fetchers


## Notes

v1 dropped ordinary KD and collapsed NFCorpus. v11 is a write-enable, not Jacobian FPD. Qwen was never run.

To import `opera.*` from this folder:

```bash
export PYTHONPATH="$(pwd):$PYTHONPATH"
```

Colab launchers under `colab/` were written for the original workspace
(`/mnt/d/OPD` + package `On-Policy-Distill/opera`). They still work from that
layout. From this snapshot, prefer `python -m opera.<pkg> ...` with `PYTHONPATH`
set as above.
