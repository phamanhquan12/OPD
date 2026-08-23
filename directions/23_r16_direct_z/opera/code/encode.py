#!/usr/bin/env python
"""
OPERA Pilot / Phase 1 — Step 2: encode corpus + queries with ONE model.

Mỗi model chạy trong một pod riêng => encode song song. Ghi ra:
  emb/<slug>.corpus.npy     float16, L2-normalised, hàng khớp corpus.jsonl
  emb/<slug>.queries.npy    float16, L2-normalised, hàng khớp queries.jsonl
  emb/<slug>.meta.json      dim, wall-clock, throughput

Wall-clock của phần corpus chính là **chi phí một lần refresh ANN index** trong
OPERA. Đây là con số Phase 2/3 cần để cân bằng ngân sách compute, nên nó được
ghi lại ngay từ Phase 1 chứ không đo lại sau.

Prompt/prefix: mỗi họ model có quy ước riêng cho query vs passage. Dùng sai
prefix làm hỏng retrieval của model đó và sẽ bị đọc nhầm thành "student lệch
teacher". Bảng PROMPTS bên dưới là phần kiểm soát đó.
"""

import argparse
import json
import os
import time

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

# query_prompt_name : dùng model.prompts[...] do model card định nghĩa (Qwen3)
# query_prefix      : tự nối chuỗi (BGE / E5)
PROMPTS = {
    "Qwen/Qwen3-Embedding-0.6B": {"query_prompt_name": "query"},
    "Qwen/Qwen3-Embedding-4B": {"query_prompt_name": "query"},
    "Qwen/Qwen3-Embedding-8B": {"query_prompt_name": "query"},
    "BAAI/bge-small-en-v1.5": {
        "query_prefix": "Represent this sentence for searching relevant passages: "
    },
    "BAAI/bge-base-en-v1.5": {
        "query_prefix": "Represent this sentence for searching relevant passages: "
    },
    "BAAI/bge-large-en-v1.5": {
        "query_prefix": "Represent this sentence for searching relevant passages: "
    },
    "intfloat/e5-base-v2": {"query_prefix": "query: ", "doc_prefix": "passage: "},
    # all-MiniLM-L6-v2 / all-mpnet-base-v2: symmetric, không prefix.
}


def slug(name: str) -> str:
    return name.replace("/", "__")


def read_jsonl(path):
    ids, texts = [], []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            ids.append(r["id"])
            texts.append(r["text"])
    return ids, texts


def build_model(name, max_seq_length):
    """transformers v5 đổi model_kwargs['torch_dtype'] -> 'dtype'. Thử cả hai
    rồi mới bỏ hẳn, để script không phụ thuộc version cụ thể trong image."""
    tk = {"padding_side": "left"} if "Qwen" in name else None
    last = None
    for kw in ({"dtype": torch.bfloat16}, {"torch_dtype": torch.bfloat16}, None):
        try:
            m = SentenceTransformer(name, trust_remote_code=True,
                                    model_kwargs=kw, tokenizer_kwargs=tk)
            print(f"[encode] loaded with model_kwargs={kw}", flush=True)
            return m
        except Exception as e:  # noqa: BLE001
            last = e
            print(f"[encode] model_kwargs={kw} failed: {type(e).__name__}: {e}", flush=True)
    raise last


def encode(model, texts, batch_size, prefix=None, prompt_name=None, tag="",
           chunk=50_000):
    """Encode theo chunk để log có tiến độ — pod logs là kênh quan sát duy nhất
    (SA không có quyền exec)."""
    if prefix:
        texts = [prefix + t for t in texts]
    kw = dict(batch_size=batch_size, show_progress_bar=False,
              normalize_embeddings=True, convert_to_numpy=True)
    if prompt_name is not None:
        try:
            model.encode(texts[:2], prompt_name=prompt_name, **kw)
        except Exception as e:  # noqa: BLE001
            print(f"[encode] prompt_name={prompt_name!r} rejected ({e}); dropping", flush=True)
            prompt_name = None
    if prompt_name is not None:
        kw["prompt_name"] = prompt_name

    t0 = time.time()
    parts = []
    for s in range(0, len(texts), chunk):
        parts.append(model.encode(texts[s:s + chunk], **kw).astype(np.float16))
        done = min(s + chunk, len(texts))
        el = time.time() - t0
        print(f"[encode] {tag}: {done}/{len(texts)}  {el/60:.1f} min  "
              f"{done/max(el,1e-9):.0f} texts/s  eta {(len(texts)-done)/max(done/max(el,1e-9),1e-9)/60:.1f} min",
              flush=True)
    dt = time.time() - t0
    emb = np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]
    print(f"[encode] {tag} DONE: {len(texts)} texts in {dt/60:.1f} min", flush=True)
    return emb, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="/home/tensara/opera/data")
    ap.add_argument("--out", default="/home/tensara/opera/emb")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--max-seq-length", type=int, default=512)
    ap.add_argument("--limit", type=int, default=0, help="0 = toàn bộ corpus (dùng cho smoke test)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    s = slug(args.model)
    cpath = os.path.join(args.out, f"{s}.corpus.npy")
    qpath = os.path.join(args.out, f"{s}.queries.npy")
    mpath = os.path.join(args.out, f"{s}.meta.json")
    if os.path.exists(mpath) and os.path.exists(cpath) and os.path.exists(qpath):
        print(f"[encode] already done: {mpath}", flush=True)
        return

    cids, ctexts = read_jsonl(os.path.join(args.data, "corpus.jsonl"))
    qids, qtexts = read_jsonl(os.path.join(args.data, "queries.jsonl"))
    if args.limit:
        ctexts = ctexts[: args.limit]
    print(f"[encode] model={args.model}  corpus={len(ctexts)}  queries={len(qtexts)}", flush=True)

    cfg = PROMPTS.get(args.model, {})
    model = build_model(args.model, args.max_seq_length)
    model.max_seq_length = min(args.max_seq_length, model.max_seq_length or args.max_seq_length)
    print(f"[encode] dim={model.get_sentence_embedding_dimension()} "
          f"max_seq_len={model.max_seq_length}", flush=True)

    q_emb, q_dt = encode(model, qtexts, args.batch_size,
                         prefix=cfg.get("query_prefix"),
                         prompt_name=cfg.get("query_prompt_name"),
                         tag="queries")
    c_emb, c_dt = encode(model, ctexts, args.batch_size,
                         prefix=cfg.get("doc_prefix"),
                         tag="corpus")

    np.save(qpath, q_emb)
    np.save(cpath, c_emb)
    with open(mpath, "w") as f:
        json.dump({
            "model": args.model,
            "dim": int(c_emb.shape[1]),
            "n_corpus": int(c_emb.shape[0]),
            "n_queries": int(q_emb.shape[0]),
            "corpus_encode_seconds": round(c_dt, 1),
            "queries_encode_seconds": round(q_dt, 1),
            "corpus_texts_per_sec": round(len(ctexts) / max(c_dt, 1e-9), 1),
            "max_seq_length": model.max_seq_length,
            "batch_size": args.batch_size,
            "prompt_cfg": cfg,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        }, f, indent=2)
    print(f"[encode] DONE -> {cpath}", flush=True)


if __name__ == "__main__":
    main()
