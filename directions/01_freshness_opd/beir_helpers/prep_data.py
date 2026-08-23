#!/usr/bin/env python
"""
OPERA Pilot / Phase 1 — Step 1: build the evaluation corpus.

Khác với bản pilot gốc (lấy `subset` passage đầu của stream và `n_queries` query
đầu — hai thứ không liên quan gì tới nhau, nên gold gần như không nằm trong
corpus và không đo được recall): ở đây corpus được **neo theo gold**.

  - Chọn n_queries query dev có ít nhất một positive trong qrels.
  - Đưa TOÀN BỘ gold passage của các query đó vào corpus TRƯỚC.
  - Fill phần còn lại bằng passage ngẫu nhiên (reservoir sampling, seeded).

Hai hệ quả:
  1. Đo được recall@k thật cho từng model -> dịch "student KHÁC teacher" thành
     "student SAI ở đâu", vốn là thứ proposal cần.
  2. Vì gold nằm ở đầu, MỌI prefix của corpus đều chứa đủ gold => cắt được
     50k/200k/500k từ cùng một lần encode để vẽ overlap-vs-corpus-size.

Tải file thô qua huggingface_hub thay vì load_dataset: repo BeIR/* trước đây
dùng loading script (datasets>=3 đã bỏ hỗ trợ) và nay đã được convert sang
parquet — cả hai đường đều làm load_dataset(...) không ổn định giữa các version.
Đọc thẳng parquet bằng pyarrow, stream theo batch nên không nạp 8.8M dòng vào RAM.

Output (thứ tự dòng = thứ tự hàng của ma trận embedding):
  data/corpus.jsonl   {"id","text"}
  data/queries.jsonl  {"id","text"}
  data/qrels.json     {qid: {docid: score}}
  data/meta.json
"""

import argparse
import gzip
import io
import json
import os
import random
import time


def open_maybe_gz(path):
    if path.endswith(".gz"):
        return io.TextIOWrapper(gzip.open(path, "rb"), encoding="utf-8")
    return open(path, encoding="utf-8")


def fetch_matching(repo, must_contain, suffixes):
    """Tải mọi file trong repo có tên chứa `must_contain` và kết thúc bằng một
    trong `suffixes`. Trả về list đường dẫn local (đã sort)."""
    from huggingface_hub import HfApi, hf_hub_download

    files = HfApi().list_repo_files(repo, repo_type="dataset")
    hits = sorted(f for f in files
                  if must_contain in f and any(f.endswith(s) for s in suffixes))
    if not hits:
        raise SystemExit(f"no file matching {must_contain}{suffixes} in {repo}; have {files}")
    out = [hf_hub_download(repo, f, repo_type="dataset") for f in hits]
    print(f"[prep] fetched {repo}: {hits}", flush=True)
    return out


def iter_rows(paths, columns, batch_size=100_000):
    """Duyệt tuần tự nhiều file parquet/jsonl, yield dict theo từng dòng."""
    for p in paths:
        if p.endswith(".parquet"):
            import pyarrow.parquet as pq

            pf = pq.ParquetFile(p)
            avail = set(pf.schema_arrow.names)
            cols = [c for c in columns if c in avail]
            for batch in pf.iter_batches(batch_size=batch_size, columns=cols):
                d = batch.to_pydict()
                n = len(d[cols[0]])
                for i in range(n):
                    yield {c: d[c][i] for c in cols}
        else:
            with open_maybe_gz(p) as f:
                for line in f:
                    yield json.loads(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/home/tensara/opera/data")
    ap.add_argument("--corpus-size", type=int, default=500_000)
    ap.add_argument("--n-queries", type=int, default=5_000)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rng = random.Random(args.seed)
    t0 = time.time()

    # ---------------- qrels (dev) ----------------
    qpaths = fetch_matching("BeIR/msmarco-qrels", "dev", [".tsv"])
    qrels = {}
    with open_maybe_gz(qpaths[0]) as f:
        first = f.readline()
        if "query" not in first.lower():      # không có header -> dòng đầu là dữ liệu
            f.seek(0)
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            qid, did, score = parts[0], parts[-2], parts[-1]
            try:
                sc = int(float(score))
            except ValueError:
                continue
            if sc > 0:
                qrels.setdefault(str(qid), {})[str(did)] = sc
    print(f"[prep] queries with >=1 positive: {len(qrels)}", flush=True)

    qids = sorted(qrels)
    rng.shuffle(qids)
    qids = qids[: args.n_queries]
    gold_ids = set()
    for q in qids:
        gold_ids.update(qrels[q])
    print(f"[prep] selected {len(qids)} queries, {len(gold_ids)} gold passages", flush=True)

    # ---------------- queries ----------------
    qfiles = fetch_matching("BeIR/msmarco", "queries", [".parquet", ".jsonl.gz", ".jsonl"])
    want = set(qids)
    qtext = {}
    for r in iter_rows(qfiles, ["_id", "text"]):
        if str(r["_id"]) in want:
            qtext[str(r["_id"])] = r["text"]
    qids = [q for q in qids if q in qtext]
    print(f"[prep] resolved {len(qids)} query texts", flush=True)
    if not qids:
        raise SystemExit("no query text resolved — id space mismatch")

    # ---------------- corpus: một lượt stream + reservoir sampling ----------------
    cfiles = fetch_matching("BeIR/msmarco", "corpus", [".parquet", ".jsonl.gz", ".jsonl"])
    n_fill = max(0, args.corpus_size - len(gold_ids))
    gold_docs, fill = [], []
    seen_nongold = n_seen = 0
    for r in iter_rows(cfiles, ["_id", "title", "text"]):
        n_seen += 1
        if n_seen % 2_000_000 == 0:
            print(f"[prep]   scanned {n_seen/1e6:.0f}M passages "
                  f"({time.time()-t0:.0f}s)", flush=True)
        txt = ((r.get("title") or "") + " " + (r.get("text") or "")).strip()
        did = str(r["_id"])
        if did in gold_ids:
            gold_docs.append({"id": did, "text": txt})
            continue
        seen_nongold += 1
        if len(fill) < n_fill:
            fill.append({"id": did, "text": txt})
        else:
            j = rng.randrange(seen_nongold)
            if j < n_fill:
                fill[j] = {"id": did, "text": txt}
    print(f"[prep] scanned={n_seen} gold_found={len(gold_docs)}/{len(gold_ids)} "
          f"fill={len(fill)}", flush=True)

    with open(os.path.join(args.out, "corpus.jsonl"), "w") as f:
        for d in gold_docs + fill:            # GOLD FIRST
            f.write(json.dumps(d) + "\n")
    with open(os.path.join(args.out, "queries.jsonl"), "w") as f:
        for q in qids:
            f.write(json.dumps({"id": q, "text": qtext[q]}) + "\n")
    with open(os.path.join(args.out, "qrels.json"), "w") as f:
        json.dump({q: qrels[q] for q in qids}, f)

    meta = {
        "corpus_size": len(gold_docs) + len(fill),
        "n_gold_in_corpus": len(gold_docs),
        "n_queries": len(qids),
        "source_corpus_rows": n_seen,
        "seed": args.seed,
        "gold_first": True,
        "source": "BeIR/msmarco (parquet via huggingface_hub)",
        "build_minutes": round((time.time() - t0) / 60, 1),
    }
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print("[prep] DONE " + json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
