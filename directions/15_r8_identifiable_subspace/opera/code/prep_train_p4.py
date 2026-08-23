#!/usr/bin/env python
"""
OPERA Phase 4 — dựng lại tập train (HIỆU CHỈNH TIỀN-TRAIN 06/08/2026).

Bug phát hiện trước bước train đầu tiên: corpus 500k chỉ neo gold của 5k query
DEV (prep_data.py), prep_train.py không lọc gold-in-corpus → chỉ 6.01%
(9.009/150k) query train có gold trong corpus, trong khi gate P4 định tuyến
theo GOLD RANK. Fix (đúng quy tắc verify: sửa bug, không chỉnh ngưỡng cổng):
tập train P4 = TOÀN BỘ query train-split có ≥1 gold trong corpus 500k, cùng
kiểm soát leakage y hệt prep_train.py (loại qid dev/test, loại trùng TEXT với
5k query đo). Corpus / query đo / cache embedding teacher KHÔNG đổi.

Vì gold hiện diện trong corpus là do reservoir sampling ngẫu nhiên (seed 13),
pool này là mẫu không thiên lệch của phân phối train. Mọi arm P4 dùng cùng
tập này. Hệ quả cần ghi vào report: n_train nhỏ hơn (~8 epoch/8k bước thay vì
~1.7), và so sánh xuyên phase với P3 chỉ còn định tính.

Output: data_p4/ (corpus.jsonl, queries.jsonl, qrels.json, meta.json symlink
sang ../data; train_queries.jsonl + train_qrels.json + train_meta.json mới).
Sau đó: mine.py --data data_p4 --out mine_p4 cho từng teacher.
"""

import argparse
import json
import os
import random
import time

from prep_data import fetch_matching, iter_rows
from prep_train import load_qrels, norm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/home/tensara/opera/data")
    ap.add_argument("--out", default="/home/tensara/opera/data_p4")
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()
    t0 = time.time()

    os.makedirs(args.out, exist_ok=True)
    if os.path.exists(os.path.join(args.out, "train_meta.json")):
        print("[prep-p4] already done", flush=True)
        return

    cids = set()
    with open(os.path.join(args.data, "corpus.jsonl")) as f:
        for line in f:
            cids.add(json.loads(line)["id"])
    print(f"[prep-p4] corpus ids: {len(cids)}", flush=True)

    train_qrels = load_qrels("train")
    if not train_qrels:
        raise SystemExit("[prep-p4] không lấy được qrels train — dừng")
    dev_test = set()
    for sp in ("dev", "test"):
        dev_test |= set(load_qrels(sp))

    eval_ids, eval_texts = set(), set()
    with open(os.path.join(args.data, "queries.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            eval_ids.add(str(r["id"]))
            eval_texts.add(norm(r["text"]))

    pool = sorted(q for q, ds in train_qrels.items()
                  if q not in dev_test and q not in eval_ids
                  and any(d in cids for d in ds))
    print(f"[prep-p4] pool gold-in-corpus (sau loại dev/test/eval-id): {len(pool)}",
          flush=True)

    want = set(pool)
    qfiles = fetch_matching("BeIR/msmarco", "queries", [".parquet", ".jsonl.gz", ".jsonl"])
    qtext = {}
    for r in iter_rows(qfiles, ["_id", "text"]):
        i = str(r["_id"])
        if i in want:
            qtext[i] = r["text"]

    kept, n_text_clash, n_no_text = [], 0, 0
    for i in pool:
        t = qtext.get(i)
        if not t:
            n_no_text += 1
            continue
        if norm(t) in eval_texts:
            n_text_clash += 1
            continue
        kept.append((i, t))
    rng = random.Random(args.seed)
    rng.shuffle(kept)
    print(f"[prep-p4] kept={len(kept)} (loại {n_text_clash} trùng text, "
          f"{n_no_text} không có text)", flush=True)
    if len(kept) < 5000:
        raise SystemExit(f"[prep-p4] pool quá nhỏ ({len(kept)}) — DỪNG phase, "
                         "báo operator")

    with open(os.path.join(args.out, "train_queries.jsonl"), "w") as f:
        for i, t in kept:
            f.write(json.dumps({"id": i, "text": t}) + "\n")
    with open(os.path.join(args.out, "train_qrels.json"), "w") as f:
        json.dump({i: train_qrels[i] for i, _ in kept}, f)

    for fn in ("corpus.jsonl", "queries.jsonl", "qrels.json", "meta.json"):
        dst = os.path.join(args.out, fn)
        if not os.path.exists(dst):
            os.symlink(os.path.join(args.data, fn), dst)

    meta = {
        "why": "P4 gate cần gold-in-corpus; tập 150k cũ chỉ có 6.01%",
        "n_train_queries": len(kept),
        "pool_gold_in_corpus": len(pool),
        "excluded_text_clash": n_text_clash,
        "excluded_no_text": n_no_text,
        "epochs_at_8k_steps_b32": round(8000 * 32 / max(len(kept), 1), 2),
        "seed": args.seed,
        "minutes": round((time.time() - t0) / 60, 1),
    }
    with open(os.path.join(args.out, "train_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print("[prep-p4] DONE " + json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
