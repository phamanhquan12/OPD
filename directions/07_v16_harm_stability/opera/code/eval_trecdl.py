#!/usr/bin/env python
"""
OPERA Phase 5 — V-P5-0: eval TREC DL 2019/2020 passage (nhãn graded 0–3) trên
corpus MS MARCO ĐẦY ĐỦ 8.84M (plan §Phase 5 BẢN CHỐT 06/08/2026, Bước 0).

Mục đích: kiểm "rank-1 forgetting" đo trên nhãn mỏng MS MARCO (MRR@10, 1 gold)
có sống sót qua nhãn dày không (~160 judgment/query, grade 0–3). Đây là món nợ
V-P4-3 đã predeclare ở Phase 4 nhưng chưa chạy.

Tái dùng hạ tầng msfull:
  - corpus text : $WS/msfull/corpus_full.jsonl (+ corpus_full_ids.json) — đã dựng
  - emb corpus  : cache $WS/msfull/<name>.corpus.npy — CÙNG quy ước tên với
                  eval_msmarco_full.py, nên p3a_init/p3b_init dùng lại được ngay
                  (init không tốn encode 8.8M). Emb do script này TỰ tạo sẽ bị
                  xoá lúc kết thúc trừ khi --keep-emb; emb có sẵn không bao giờ xoá.

Metric: nDCG@10 qua pytrec_eval (ndcg_cut.10 — chuẩn TREC DL); fallback thủ công
(gain tuyến tính = grade, discount 1/log2(rank+1), y hệt trec_eval) nếu thiếu lib
— in rõ đang dùng đường nào. Doc unjudged tính grade 0 theo chuẩn TREC.

Per-query JSON ghi kèm `top1_grade` (grade của doc hạng 1 ở CKPT NÀY) — nhóm
G-strong của phán quyết được định nghĩa từ top1_grade của INIT, tính trong
analyze_trecdl_p5.py, KHÔNG tính ở đây.

Quy tắc phán quyết predeclared nằm ở analyze_trecdl_p5.py — script này chỉ đo.
"""

import argparse
import json
import math
import os
import time
import urllib.request

import numpy as np
from sentence_transformers import SentenceTransformer

from a0 import topk_gpu
from encode import PROMPTS

YEARS = {
    "2019": {
        "queries": "msmarco-test2019-queries.tsv.gz",
        "qrels": "2019qrels-pass.txt",
        "urls": {
            "msmarco-test2019-queries.tsv.gz":
                "https://msmarco.z22.web.core.windows.net/msmarcoranking/msmarco-test2019-queries.tsv.gz",
            "2019qrels-pass.txt": "https://trec.nist.gov/data/deep/2019qrels-pass.txt",
        },
    },
    "2020": {
        "queries": "msmarco-test2020-queries.tsv.gz",
        "qrels": "2020qrels-pass.txt",
        "urls": {
            "msmarco-test2020-queries.tsv.gz":
                "https://msmarco.z22.web.core.windows.net/msmarcoranking/msmarco-test2020-queries.tsv.gz",
            "2020qrels-pass.txt": "https://trec.nist.gov/data/deep/2020qrels-pass.txt",
        },
    },
}
K = 100
NDCG_CUT = 10


def ensure_data(data_dir):
    os.makedirs(data_dir, exist_ok=True)
    for y, spec in YEARS.items():
        for fn, url in spec["urls"].items():
            p = os.path.join(data_dir, fn)
            if not os.path.exists(p):
                print(f"[trecdl] tải {url}", flush=True)
                urllib.request.urlretrieve(url, p)


def load_year(data_dir, year):
    spec = YEARS[year]
    qrels = {}
    with open(os.path.join(data_dir, spec["qrels"])) as f:
        for line in f:
            q, _, d, g = line.split()
            qrels.setdefault(q, {})[d] = int(g)
    import gzip
    qp = os.path.join(data_dir, spec["queries"])
    op = gzip.open(qp, "rt") if qp.endswith(".gz") else open(qp)
    qids, qtexts = [], []
    with op as f:
        for line in f:
            qid, text = line.rstrip("\n").split("\t")
            if qid in qrels:                      # chỉ giữ query đã judged
                qids.append(qid)
                qtexts.append(text)
    assert len(qids) == len(qrels), f"{year}: query tsv thiếu qid có qrels"
    return qids, qtexts, qrels


def ndcg10_manual(ranked_grades, all_grades):
    """trec_eval ndcg_cut: gain tuyến tính, discount 1/log2(rank+1), rank 1-based."""
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(ranked_grades[:NDCG_CUT]))
    ideal = sorted(all_grades, reverse=True)[:NDCG_CUT]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--work", default="/home/tensara/projects/opera/msfull")
    ap.add_argument("--data", default="/home/tensara/projects/opera/data_trecdl")
    ap.add_argument("--out", default="/home/tensara/projects/opera/out_p5")
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--max-seq-length", type=int, default=256)
    ap.add_argument("--chunk", type=int, default=200_000)
    ap.add_argument("--keep-emb", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    device = "cuda"
    t0 = time.time()
    ensure_data(args.data)

    idp = os.path.join(args.work, "corpus_full_ids.json")
    cj = os.path.join(args.work, "corpus_full.jsonl")
    assert os.path.exists(idp) and os.path.exists(cj), \
        "thiếu corpus_full — chạy eval_msmarco_full trước (đã có sẵn trên hgx046)"
    corpus_ids = json.load(open(idp))
    doc2row = {d: i for i, d in enumerate(corpus_ids)}

    qids, qtexts, qyear, qrels = [], [], [], {}
    for y in YEARS:
        yq, yt, yr = load_year(args.data, y)
        qids += yq
        qtexts += yt
        qyear += [y] * len(yq)
        qrels.update(yr)
    n_missing = sum(1 for q in qids for d in qrels[q] if d not in doc2row)
    print(f"[trecdl] queries={len(qids)} (2019: {qyear.count('2019')}, "
          f"2020: {qyear.count('2020')}) | judgment thiếu trong corpus: {n_missing}",
          flush=True)

    # ---------------- encode (cùng quy ước cache với eval_msmarco_full) ----------------
    cfg = PROMPTS.get(args.model_path, {})
    model = SentenceTransformer(args.model_path, trust_remote_code=True).to(device)
    model.max_seq_length = min(args.max_seq_length,
                               model.max_seq_length or args.max_seq_length)
    kw = dict(batch_size=args.batch_size, show_progress_bar=False,
              normalize_embeddings=True, convert_to_numpy=True)
    qp = cfg.get("query_prefix")
    Q = model.encode([qp + t for t in qtexts] if qp else qtexts, **kw).astype(np.float16)

    epath = os.path.join(args.work, f"{args.name}.corpus.npy")
    created_emb = not os.path.exists(epath)
    if not created_emb:
        C = np.load(epath, mmap_mode="r")
        print(f"[trecdl] reuse emb cache {epath}", flush=True)
    else:
        dim = Q.shape[1]
        C = np.lib.format.open_memmap(epath, mode="w+", dtype=np.float16,
                                      shape=(len(corpus_ids), dim))
        dp = cfg.get("doc_prefix")
        te, buf, row = time.time(), [], 0
        with open(cj) as f:
            for line in f:
                buf.append(json.loads(line)["t"])
                if len(buf) == args.chunk:
                    C[row:row + len(buf)] = model.encode(
                        [dp + t for t in buf] if dp else buf, **kw).astype(np.float16)
                    row += len(buf)
                    buf = []
                    print(f"[trecdl] encoded {row}/{len(corpus_ids)} "
                          f"({(time.time()-te)/60:.1f} min)", flush=True)
        if buf:
            C[row:row + len(buf)] = model.encode(
                [dp + t for t in buf] if dp else buf, **kw).astype(np.float16)
        C.flush()
        print(f"[trecdl] encode done {(time.time()-te)/60:.1f} min", flush=True)

    # ---------------- top-100 ----------------
    ids_all = np.empty((len(qids), K), dtype=np.int64)
    for s in range(0, len(qids), 128):
        e = min(s + 128, len(qids))
        _, ii = topk_gpu(C, Q[s:e], K, device, chunk=500_000)
        ids_all[s:e] = ii
    print(f"[trecdl] topk xong {(time.time()-t0)/60:.1f} min", flush=True)

    # ---------------- nDCG@10 ----------------
    run = {q: {corpus_ids[ids_all[i, j]]: float(K - j) for j in range(K)}
           for i, q in enumerate(qids)}
    used = "pytrec_eval"
    try:
        import pytrec_eval
        ev = pytrec_eval.RelevanceEvaluator(qrels, {f"ndcg_cut.{NDCG_CUT}"})
        scores = {q: v[f"ndcg_cut_{NDCG_CUT}"] for q, v in ev.evaluate(run).items()}
    except ImportError:
        used = "manual (gain tuyến tính, khớp trec_eval)"
        scores = {}
        for i, q in enumerate(qids):
            ranked = [qrels[q].get(corpus_ids[j], 0) for j in ids_all[i]]
            scores[q] = ndcg10_manual(ranked, list(qrels[q].values()))
    print(f"[trecdl] nDCG qua: {used}", flush=True)

    perq = {}
    for i, q in enumerate(qids):
        perq[q] = {"ndcg10": float(scores[q]),
                   "top1_grade": int(qrels[q].get(corpus_ids[ids_all[i, 0]], 0)),
                   "year": qyear[i],
                   "top10": [corpus_ids[j] for j in ids_all[i, :10]]}
    with open(os.path.join(args.out, f"trecdl_perq_{args.name}.json"), "w") as f:
        json.dump(perq, f)

    nd = np.array([scores[q] for q in qids])
    y19 = np.array([qyear[i] == "2019" for i in range(len(qids))])
    res = {"name": args.name, "model_path": args.model_path, "scorer": used,
           "n_queries": len(qids),
           "ndcg@10": float(nd.mean()),
           "ndcg@10_2019": float(nd[y19].mean()),
           "ndcg@10_2020": float(nd[~y19].mean()),
           "frac_top1_grade_ge2": float(np.mean(
               [perq[q]["top1_grade"] >= 2 for q in qids])),
           "minutes_total": round((time.time() - t0) / 60, 1)}
    csv_path = os.path.join(args.out, "trecdl_eval.csv")
    import pandas as pd
    df = pd.DataFrame([res])
    if os.path.exists(csv_path):
        df = pd.concat([pd.read_csv(csv_path), df], ignore_index=True)
    df.to_csv(csv_path, index=False)

    if created_emb and not args.keep_emb:
        os.remove(epath)
        print(f"[trecdl] đã xoá emb tự tạo {epath}", flush=True)
    print("[trecdl] DONE " + json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
