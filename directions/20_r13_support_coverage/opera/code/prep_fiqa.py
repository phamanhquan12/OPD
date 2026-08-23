#!/usr/bin/env python
"""
OPERA Phase 7 — W3: dựng thư mục dữ liệu FiQA-2018 theo đúng bố cục của `data/`.

Khác `prep_data.py` ở một điểm có chủ ý: **KHÔNG neo gold, KHÔNG sampling**.
Corpus FiQA chính thức chỉ 57.638 doc nên dùng NGUYÊN corpus — nhờ vậy W3 đóng
luôn threat "corpus 500k tự dựng" chứ không chỉ threat "một domain" (plan §7A-W3).

Split: `test` là tập ĐO (giữ sạch, không bao giờ vào train); `train` là query để
distill. Query nào có mặt ở dev/test bị loại khỏi train theo id và theo text đã
chuẩn hoá (cùng quy tắc chống rò rỉ của prep_train.py).

Output (thứ tự dòng = thứ tự hàng ma trận embedding):
  <out>/corpus.jsonl        {"id","text"}
  <out>/queries.jsonl       {"id","text"}   <- test split
  <out>/qrels.json          {qid: {docid: score}}
  <out>/train_queries.jsonl {"id","text"}
  <out>/train_qrels.json    {qid: [docid,...]}
  <out>/meta.json
"""

import argparse
import csv
import json
import os
import re


def norm(t):
    return re.sub(r"\s+", " ", t or "").strip().lower()


def load_qrels(root, split):
    p = os.path.join(root, "qrels", f"{split}.tsv")
    if not os.path.exists(p):
        return {}
    out = {}
    with open(p) as f:
        rd = csv.reader(f, delimiter="\t")
        head = next(rd)
        if head and head[0].lower() not in ("query-id", "qid"):
            f.seek(0)
            rd = csv.reader(f, delimiter="\t")
        for r in rd:
            if len(r) < 3:
                continue
            q, d, s = r[0], r[1], int(float(r[2]))
            if s > 0:
                out.setdefault(q, {})[d] = s
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--beir", default="/home/tensara/projects/opera/beir/fiqa")
    ap.add_argument("--out", default="/home/tensara/projects/opera/data_fiqa")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    corpus_ids, corpus_txt = [], []
    with open(os.path.join(args.beir, "corpus.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            t = ((r.get("title") or "") + " " + (r.get("text") or "")).strip()
            corpus_ids.append(r["_id"])
            corpus_txt.append(t)
    docset = set(corpus_ids)

    qtext = {}
    with open(os.path.join(args.beir, "queries.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            qtext[r["_id"]] = (r.get("text") or "").strip()

    qr = {s: load_qrels(args.beir, s) for s in ("test", "dev", "train")}
    test_q = [q for q in qr["test"] if q in qtext and any(d in docset for d in qr["test"][q])]
    test_q.sort()

    ban_ids = set(qr["test"]) | set(qr["dev"])
    ban_txt = {norm(qtext[q]) for q in ban_ids if q in qtext}
    train_q, clash = [], 0
    for q in sorted(qr["train"]):
        if q in ban_ids or q not in qtext:
            continue
        if norm(qtext[q]) in ban_txt:
            clash += 1
            continue
        if not any(d in docset for d in qr["train"][q]):
            continue
        train_q.append(q)

    with open(os.path.join(args.out, "corpus.jsonl"), "w") as f:
        for i, t in zip(corpus_ids, corpus_txt):
            f.write(json.dumps({"id": i, "text": t}) + "\n")
    with open(os.path.join(args.out, "queries.jsonl"), "w") as f:
        for q in test_q:
            f.write(json.dumps({"id": q, "text": qtext[q]}) + "\n")
    with open(os.path.join(args.out, "qrels.json"), "w") as f:
        json.dump({q: qr["test"][q] for q in test_q}, f)
    with open(os.path.join(args.out, "train_queries.jsonl"), "w") as f:
        for q in train_q:
            f.write(json.dumps({"id": q, "text": qtext[q]}) + "\n")
    with open(os.path.join(args.out, "train_qrels.json"), "w") as f:
        json.dump({q: sorted(qr["train"][q]) for q in train_q}, f)

    meta = {
        "dataset": "fiqa", "corpus_size": len(corpus_ids),
        "n_test_queries": len(test_q), "n_train_queries": len(train_q),
        "n_dev_queries": len(qr["dev"]), "excluded_by_text_clash": clash,
        "gold_first": False, "full_official_corpus": True,
        "mean_gold_per_train_q": round(
            sum(len(qr["train"][q]) for q in train_q) / max(len(train_q), 1), 2),
        # 30k bước × batch 32 trên n_train query = bao nhiêu epoch. P2 chạy 6.4
        # epoch trên 150k query; FiQA nhỏ hơn 27× nên con số này phải in kèm mọi
        # kết quả W3 (kỷ luật khai báo, plan §7A-W3 không tự thấy điều này).
        "epochs_at_30k_steps_b32": round(30000 * 32 / max(len(train_q), 1), 1),
    }
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print("[prep-fiqa] DONE " + json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
