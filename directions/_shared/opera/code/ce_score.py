#!/usr/bin/env python
"""
OPERA Phase 7 — W1: chấm điểm CROSS-ENCODER trên một tập candidate cho trước.

Vì sao cần: toàn bộ pilot P1–P6 dùng teacher BI-ENCODER. Threat T1 của plan §7A
là "chuẩn ngành KD-for-retrieval là teacher cross-encoder / LLM-reranker" — nên
mọi kết luận âm tính có thể chỉ đúng cho cặp bi-encoder–bi-encoder. Script này
sinh ra nhãn mềm CE để (a) W1a chẩn đoán trên checkpoint đã có, (b) W1b train
B1-CE với candidate set ĐÓNG BĂNG y hệt B1 bi-encoder.

ĐIỂM TRẢ VỀ LÀ LOG-ODDS, KHÔNG PHẢI XÁC SUẤT.
  - bge-reranker-*  : logit thô của head phân loại (đã là log-odds).
  - Qwen3-Reranker-*: logit("yes") − logit("no") tại vị trí cuối.
Lý do: V-P7-1 của plan yêu cầu kiểm score có bão hoà 0/1 không. Xác suất sau
sigmoid bão hoà thì τ_CE fit ra vô nghĩa; log-odds không chặn nên softmax(s/τ)
còn calibrate được đúng giao thức P1.

Shard theo HÀNG QUERY (`--shard i --nshards n`) để chạy song song nhiều GPU
trong cùng một pod; merge bằng `--merge`.

Output: <out>/<name>.ce.npy  float32 (nq, k), hàng khớp cand_ids.
"""

import argparse
import glob
import json
import os
import time

import numpy as np
import torch

QWEN_TASK = ("Given a web search query, retrieve relevant passages that answer the query")
QWEN_PREFIX = ("<|im_start|>system\nJudge whether the Document meets the requirements "
               "based on the Query and the Instruct provided. Note that the answer can "
               "only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n")
QWEN_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def read_jsonl(path):
    ids, texts = [], []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            ids.append(r["id"])
            texts.append(r["text"])
    return ids, texts


class Reranker:
    """Bọc hai họ CE sau một chữ ký duy nhất: score(list[(q,d)]) -> log-odds."""

    def __init__(self, name, max_length, device="cuda"):
        from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer
        self.name, self.max_length, self.device = name, max_length, device
        self.is_qwen = "Qwen" in name and "Reranker" in name
        if self.is_qwen:
            self.tok = AutoTokenizer.from_pretrained(name, padding_side="left")
            self.model = AutoModelForCausalLM.from_pretrained(
                name, dtype=torch.bfloat16).to(device).eval()
            self.tid_yes = self.tok.convert_tokens_to_ids("yes")
            self.tid_no = self.tok.convert_tokens_to_ids("no")
            self.pre_ids = self.tok.encode(QWEN_PREFIX, add_special_tokens=False)
            self.suf_ids = self.tok.encode(QWEN_SUFFIX, add_special_tokens=False)
        else:
            self.tok = AutoTokenizer.from_pretrained(name)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                name, dtype=torch.bfloat16).to(device).eval()

    @torch.no_grad()
    def score(self, pairs):
        if self.is_qwen:
            body = [f"<Instruct>: {QWEN_TASK}\n<Query>: {q}\n<Document>: {d}" for q, d in pairs]
            budget = self.max_length - len(self.pre_ids) - len(self.suf_ids)
            enc = self.tok(body, truncation=True, max_length=budget,
                           add_special_tokens=False)["input_ids"]
            enc = [self.pre_ids + e + self.suf_ids for e in enc]
            batch = self.tok.pad({"input_ids": enc}, padding=True, return_tensors="pt").to(self.device)
            logits = self.model(**batch).logits[:, -1, :].float()
            return (logits[:, self.tid_yes] - logits[:, self.tid_no]).cpu().numpy()
        batch = self.tok([p[0] for p in pairs], [p[1] for p in pairs], padding=True,
                         truncation=True, max_length=self.max_length,
                         return_tensors="pt").to(self.device)
        out = self.model(**batch).logits.float()
        return (out[:, 0] if out.shape[-1] == 1 else out[:, -1] - out[:, 0]).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="BAAI/bge-reranker-v2-m3")
    ap.add_argument("--queries", required=True, help="jsonl chứa query (thứ tự = hàng cand_ids)")
    ap.add_argument("--corpus", required=True, help="corpus.jsonl (id theo hàng)")
    ap.add_argument("--cand-ids", required=True, help="npy (nq, k) chỉ số HÀNG corpus")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", default="/home/tensara/projects/opera/out_p7")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--max-length", type=int, default=320)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="chỉ chấm n query đầu (smoke)")
    ap.add_argument("--merge", action="store_true", help="ghép các shard rồi thoát")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    final = os.path.join(args.out, f"{args.name}.ce.npy")

    cand = np.load(args.cand_ids)
    if args.limit:
        cand = cand[: args.limit]
    nq, k = cand.shape

    if args.merge:
        parts = sorted(glob.glob(os.path.join(args.out, f"{args.name}.ce.shard*.npy")))
        acc = np.full((nq, k), np.nan, dtype=np.float32)
        for p in parts:
            lo, hi = [int(x) for x in os.path.basename(p).split(".shard")[1][:-4].split("_")]
            acc[lo:hi] = np.load(p)
        assert not np.isnan(acc).any(), f"thiếu shard: {np.isnan(acc).any(1).sum()} hàng trống"
        np.save(final, acc)
        print(f"[ce] merged {len(parts)} shard -> {final} shape={acc.shape} "
              f"min={acc.min():.3f} max={acc.max():.3f} mean={acc.mean():.3f} "
              f"std={acc.std():.3f}", flush=True)
        return

    lo = nq * args.shard // args.nshards
    hi = nq * (args.shard + 1) // args.nshards
    spath = os.path.join(args.out, f"{args.name}.ce.shard{lo}_{hi}.npy")
    if os.path.exists(spath):
        print(f"[ce] shard đã có: {spath}", flush=True)
        return

    _, qtexts = read_jsonl(args.queries)
    if args.limit:
        qtexts = qtexts[: args.limit]
    _, ctexts = read_jsonl(args.corpus)
    assert len(qtexts) == nq, f"queries {len(qtexts)} != cand_ids {nq}"

    rr = Reranker(args.model, args.max_length)
    print(f"[ce] {args.model} shard {args.shard}/{args.nshards} rows [{lo},{hi}) "
          f"k={k} pairs={(hi-lo)*k}", flush=True)

    out = np.empty((hi - lo, k), dtype=np.float32)
    t0 = time.time()
    buf, pos = [], []
    done = 0

    def flush():
        nonlocal buf, pos, done
        if not buf:
            return
        s = rr.score(buf)
        for (r, c), v in zip(pos, s):
            out[r, c] = v
        done += len(buf)
        el = time.time() - t0
        print(f"[ce] {done}/{(hi-lo)*k} pairs  {done/max(el,1e-9):.1f} pair/s  "
              f"eta {((hi-lo)*k-done)/max(done/max(el,1e-9),1e-9)/60:.1f} min", flush=True)
        buf, pos = [], []

    for i in range(lo, hi):
        q = qtexts[i]
        for j in range(k):
            buf.append((q, ctexts[int(cand[i, j])]))
            pos.append((i - lo, j))
            if len(buf) >= args.batch_size:
                flush()
    flush()

    np.save(spath, out)
    dt = time.time() - t0
    meta = {"model": args.model, "rows": [lo, hi], "k": int(k), "pairs": int((hi - lo) * k),
            "seconds": round(dt, 1), "pairs_per_sec": round((hi - lo) * k / max(dt, 1e-9), 1),
            "gpu_hours": round(dt / 3600, 4), "max_length": args.max_length,
            "score_min": float(out.min()), "score_max": float(out.max()),
            "score_mean": float(out.mean()), "score_std": float(out.std())}
    with open(spath.replace(".npy", ".json"), "w") as f:
        json.dump(meta, f, indent=2)
    print("[ce] DONE " + json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
