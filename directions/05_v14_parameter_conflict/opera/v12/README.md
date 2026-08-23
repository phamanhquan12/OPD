# V12 / CSR-OPD

Cross-slate routability for on-policy dense retrieval distillation.
Protocol freeze: [`PREREGISTRATION.md`](PREREGISTRATION.md).

Old OPERA Phase 1–7 scripts in `opera/code` are not modified. This package
reuses evaluation/data helpers from there and keeps every path configurable
(`--root` or `V12_ROOT`). There are no `/home/tensara` defaults.

## Colab

```bash
export V12_ROOT=/content/drive/MyDrive/OPD/v12
export HF_HOME=$V12_ROOT/hf
cd /content/On-Policy-Distill   # repo root
pip install sentence-transformers transformers pandas pyarrow pytrec_eval beir
python -m opera.v12 test
python -m opera.v12 prepare-data --root $V12_ROOT
python -m opera.v12 build-index --root $V12_ROOT
python -m opera.v12 calibrate --root $V12_ROOT
python -m opera.v12 test-virtual-adamw --root $V12_ROOT
python -m opera.v12 headroom --root $V12_ROOT
```

Do not run H1 until virtual AdamW and headroom pass.

```bash
# vanilla OPD checkpoints for H1 stages
python -m opera.v12 train --root $V12_ROOT --arm vanilla --method-tag vanilla_s13 \
  --seed 13 --steps 5000 --checkpoint-every 500

python -m opera.v12 h1 --root $V12_ROOT --method-tag h1_s13
# stop if H1 summary verdict is FAIL

python -m opera.v12 h2 --root $V12_ROOT --ckpt $V12_ROOT/runs/vanilla_s13/ckpt/step_002000
```

Qwen3-Reranker-4B → Qwen3-Embedding-0.6B is Stage 6 only.

`--fake-teacher` and `--max-docs` are infrastructure smoke. They are illegal
for H1/H2/H3.

## Layout under `$V12_ROOT`

```
data/                 corpus, partitions, tau_*.json
index/                frozen MiniLM (or Qwen) document embeddings
teacher_cache/        sqlite + jsonl, keyed teacher|qid|docid
runs/<tag>/           ckpt, metrics.csv, budget.json, branchlog.parquet
trecdl/ beir/         eval resources
```
