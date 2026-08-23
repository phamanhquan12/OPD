#!/usr/bin/env python
"""
OPERA Phase 3 — đánh giá BEIR CHÍNH THỨC (plan §"BẢN CHỐT" mục Đánh giá 2).

SciFact + NFCorpus + FiQA-2018: corpus đầy đủ, qrels test chính thức, harness
`beir` (DenseRetrievalExactSearch, cos_sim). Xuất:
  - dòng aggregate (nDCG@10, R@100) append vào beir_eval.csv
  - per-query nDCG@10 (pytrec_eval) vào beir_perq_<name>_<dataset>.json — cho
    paired bootstrap của G-P3-main/fresh/ood.
"""

import argparse
import json
import os
import time

import pandas as pd

DATASETS = {"scifact": "test", "nfcorpus": "test", "fiqa": "test"}
URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{}.zip"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True, help="thư mục checkpoint hoặc tên HF")
    ap.add_argument("--name", required=True, help="nhãn (arm/tag) ghi vào CSV")
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--data-root", default="/home/tensara/opera/beir")
    ap.add_argument("--out", default="/home/tensara/opera/out_p3")
    ap.add_argument("--batch-size", type=int, default=512)
    args = ap.parse_args()

    import pytrec_eval
    from beir import util
    from beir.datasets.data_loader import GenericDataLoader
    from beir.retrieval import models
    from beir.retrieval.evaluation import EvaluateRetrieval
    from beir.retrieval.search.dense import DenseRetrievalExactSearch as DRES

    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.data_root, exist_ok=True)
    csv_path = os.path.join(args.out, "beir_eval.csv")
    rows = []
    for ds in args.datasets:
        t0 = time.time()
        path = os.path.join(args.data_root, ds)
        if not os.path.exists(os.path.join(path, "corpus.jsonl")):
            path = util.download_and_unzip(URL.format(ds), args.data_root)
        corpus, queries, qrels = GenericDataLoader(data_folder=path).load(
            split=DATASETS.get(ds, "test"))
        model = DRES(models.SentenceBERT(args.model_path),
                     batch_size=args.batch_size, corpus_chunk_size=50_000)
        retriever = EvaluateRetrieval(model, score_function="cos_sim")
        results = retriever.retrieve(corpus, queries)
        ndcg, _map, recall, _p = retriever.evaluate(qrels, results, [10, 100])
        rows.append({"name": args.name, "model_path": args.model_path, "dataset": ds,
                     "n_queries": len(qrels), "n_corpus": len(corpus),
                     "ndcg@10": ndcg["NDCG@10"], "recall@100": recall["Recall@100"],
                     "minutes": round((time.time() - t0) / 60, 1)})
        ev = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut_10", "recall_100"})
        perq = ev.evaluate({q: results.get(q, {}) for q in qrels})
        with open(os.path.join(args.out, f"beir_perq_{args.name}_{ds}.json"), "w") as f:
            json.dump({q: {"ndcg@10": v["ndcg_cut_10"], "recall@100": v["recall_100"]}
                       for q, v in perq.items()}, f)
        print(f"[beir] {args.name} {ds}: nDCG@10={ndcg['NDCG@10']:.4f} "
              f"R@100={recall['Recall@100']:.4f} ({rows[-1]['minutes']} min)", flush=True)

    df_new = pd.DataFrame(rows)
    if os.path.exists(csv_path):
        df_new = pd.concat([pd.read_csv(csv_path), df_new], ignore_index=True)
    df_new.to_csv(csv_path, index=False)
    print("[beir] DONE " + json.dumps(rows), flush=True)


if __name__ == "__main__":
    main()
