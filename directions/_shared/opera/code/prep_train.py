#!/usr/bin/env python
"""
OPERA Phase 2 — Step 0: dựng tập query TRAIN (không đụng 5k dev dùng để đo).

Chỉ lấy TEXT của query train. Không cần qrels để train: B1 là distillation
thuần — loss = KL(q_S ‖ q_T) trên top-50 của teacher, teacher là nhãn duy nhất.
qrels train chỉ dùng để (a) xác định qid nào thực sự thuộc split train và
(b) loại gold ra khỏi candidate set cho đúng chữ "gold-free top-50" của kế hoạch.

Kiểm soát leakage (bắt buộc, xem plan §2.1):
  - loại mọi qid xuất hiện trong qrels dev/test của MS MARCO;
  - loại mọi qid nằm trong data/queries.jsonl (5k query đo);
  - loại theo TEXT chuẩn hoá nữa, vì MS MARCO có query trùng nội dung khác id.

Output:
  data/train_queries.jsonl   {"id","text"}
  data/train_qrels.json      {qid: [docid,...]}  (chỉ để lọc gold khi mine)
  data/train_meta.json
"""

import argparse
import json
import os
import random
import re
import time

from prep_data import fetch_matching, iter_rows, open_maybe_gz

_norm_re = re.compile(r"[^a-z0-9 ]+")


def norm(t):
    return _norm_re.sub(" ", t.lower()).strip()


def load_qrels(split):
    """Trả về {qid: [docid,...]} cho một split của BeIR/msmarco-qrels."""
    try:
        paths = fetch_matching("BeIR/msmarco-qrels", split, [".tsv"])
    except SystemExit:
        print(f"[prep-train] no qrels split '{split}'", flush=True)
        return {}
    out = {}
    for p in paths:
        with open_maybe_gz(p) as f:
            first = f.readline()
            if "query" not in first.lower():
                f.seek(0)
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 3:
                    continue
                qid, did, sc = parts[0], parts[-2], parts[-1]
                try:
                    if int(float(sc)) <= 0:
                        continue
                except ValueError:
                    continue
                out.setdefault(str(qid), []).append(str(did))
    print(f"[prep-train] qrels[{split}] = {len(out)} queries", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/home/tensara/opera/data")
    ap.add_argument("--n-train", type=int, default=150_000)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    t0 = time.time()
    outp = os.path.join(args.data, "train_queries.jsonl")
    if os.path.exists(os.path.join(args.data, "train_meta.json")):
        print("[prep-train] already done", flush=True)
        return

    train_qrels = load_qrels("train")
    if not train_qrels:
        raise SystemExit("[prep-train] không lấy được qrels train — dừng, không đoán split")
    dev_test = set()
    for sp in ("dev", "test"):
        dev_test |= set(load_qrels(sp))

    eval_ids, eval_texts = set(), set()
    with open(os.path.join(args.data, "queries.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            eval_ids.add(str(r["id"]))
            eval_texts.add(norm(r["text"]))
    print(f"[prep-train] eval set: {len(eval_ids)} ids, {len(eval_texts)} texts", flush=True)

    cand = sorted(set(train_qrels) - dev_test - eval_ids)
    rng = random.Random(args.seed)
    rng.shuffle(cand)
    # lấy dư 20% rồi lọc theo text, để sau khi lọc vẫn còn đủ n_train
    want = set(cand[: int(args.n_train * 1.2)])
    print(f"[prep-train] candidate train qids={len(cand)}, fetching text for {len(want)}",
          flush=True)

    qfiles = fetch_matching("BeIR/msmarco", "queries", [".parquet", ".jsonl.gz", ".jsonl"])
    qtext = {}
    for r in iter_rows(qfiles, ["_id", "text"]):
        i = str(r["_id"])
        if i in want:
            qtext[i] = r["text"]

    kept, n_text_clash = [], 0
    for i in cand:
        if len(kept) >= args.n_train:
            break
        t = qtext.get(i)
        if not t:
            continue
        if norm(t) in eval_texts:
            n_text_clash += 1
            continue
        kept.append((i, t))
    print(f"[prep-train] kept={len(kept)} (loại {n_text_clash} do trùng TEXT với tập đo)",
          flush=True)
    if len(kept) < args.n_train * 0.9:
        raise SystemExit(f"[prep-train] chỉ resolve được {len(kept)}/{args.n_train} — dừng")

    with open(outp, "w") as f:
        for i, t in kept:
            f.write(json.dumps({"id": i, "text": t}) + "\n")
    with open(os.path.join(args.data, "train_qrels.json"), "w") as f:
        json.dump({i: train_qrels[i] for i, _ in kept}, f)
    meta = {
        "n_train_queries": len(kept),
        "n_train_qrels_total": len(train_qrels),
        "excluded_dev_test_qids": len(dev_test),
        "excluded_by_text_clash": n_text_clash,
        "eval_queries_held_out": len(eval_ids),
        "seed": args.seed,
        "minutes": round((time.time() - t0) / 60, 1),
    }
    with open(os.path.join(args.data, "train_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print("[prep-train] DONE " + json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
