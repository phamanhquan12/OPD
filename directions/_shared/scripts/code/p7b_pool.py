#!/usr/bin/env python
"""
OPERA Phase 7B — B1: dựng POOL candidate đóng băng cho mọi arm (plan §BẢN CHỐT CON 7B).

`P_i` = teacher-mined top-50 (gold-free, đã có sẵn trong mine/) ∪ student-init top-50
(gold-free) ∪ {gold}. Script này chỉ sinh phần CHƯA CÓ: student-init top-50 và cột gold,
xếp thành ma trận chữ nhật 51 cột để `ce_score.py` chấm được nguyên khối.

Vì sao đóng băng tại init: kết quả `stale` của P3 (arm candidate đóng băng giảm revKL
ngang OPERA đầy đủ) cho phép bỏ refresh — pool tính một lần, chi phí tính vào
`retrieval_s` của MỌI arm như nhau nên không arm nào lợi compute.

Output vào <out>/:
  p7b_stu.ids.npy    (nq, 51) int64 — 50 cột student-init gold-free + cột 51 = gold
  p7b_stu.meta.json  — thống kê chồng lấn teacher/student (số mô tả cho report)

Sau script này chạy:
  ce_score.py --cand-ids p7b_stu.ids.npy --queries data/train_queries.jsonl \
              --name p7b_stu --shard i --nshards 2      (rồi --merge)
"""

import argparse
import json
import os
import time

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from a0 import slug
from encode import PROMPTS, read_jsonl
from train_b1 import encode_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-ckpt", required=True)
    ap.add_argument("--teacher", default="Qwen/Qwen3-Embedding-0.6B")
    ap.add_argument("--student", default="sentence-transformers/all-MiniLM-L6-v2",
                    help="chỉ để tra PROMPTS")
    ap.add_argument("--data", default="/home/tensara/projects/opera/data_p4")
    ap.add_argument("--emb", default="/home/tensara/projects/opera/emb")
    ap.add_argument("--mine", default="/home/tensara/projects/opera/mine_p4")
    ap.add_argument("--out", default="/home/tensara/projects/opera/out_p7b")
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--k-extra", type=int, default=64)
    ap.add_argument("--encode-batch", type=int, default=1024)
    ap.add_argument("--max-seq-length", type=int, default=256)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    p_ids = os.path.join(args.out, "p7b_stu.ids.npy")
    if os.path.exists(p_ids):
        print(f"[pool7b] đã có: {p_ids}", flush=True)
        return

    device, k = "cuda", args.k
    t0 = time.time()
    corpus_ids, ctexts = read_jsonl(os.path.join(args.data, "corpus.jsonl"))
    qids_tr, qtexts_tr = read_jsonl(os.path.join(args.data, "train_queries.jsonl"))
    tqrels = json.load(open(os.path.join(args.data, "train_qrels.json")))
    doc2row = {d: i for i, d in enumerate(corpus_ids)}
    tgold = [[doc2row[d] for d in tqrels.get(q, []) if d in doc2row] for q in qids_tr]
    nq = len(qids_tr)

    ts = slug(args.teacher)
    cand_ids = np.load(os.path.join(args.mine, f"{ts}.cand_ids.npy")).astype(np.int64)
    assert cand_ids.shape[0] == nq, "mine/ và train_queries.jsonl lệch hàng"

    # gold chính: theo sim TEACHER cao nhất — Y HỆT quy ước train_p4.py để cột gold
    # của 7B trùng cột gold của baseline P4 (nếu chọn khác thì hai baseline lệch nhau
    # ở một biến ngoài composition).
    Qt = torch.from_numpy(
        np.load(os.path.join(args.mine, f"{ts}.train_q.npy"))).to(device)
    Ct = torch.from_numpy(np.ascontiguousarray(
        np.load(os.path.join(args.emb, f"{ts}.corpus.npy"), mmap_mode="r"))).to(device)
    goldrow = np.full(nq, -1, dtype=np.int64)
    for s in range(0, nq, 4096):
        e = min(s + 4096, nq)
        rows = list(range(s, e))
        mx = max(1, max(len(tgold[i]) for i in rows))
        gm = np.full((e - s, mx), -1, dtype=np.int64)
        for r, i in enumerate(rows):
            gm[r, :len(tgold[i])] = tgold[i]
        qv = Qt[torch.as_tensor(rows, device=device)].float()
        cv = Ct[torch.from_numpy(np.maximum(gm, 0)).to(device)].float()
        sims = torch.einsum("bd,bkd->bk", qv, cv).cpu().numpy()
        sims[gm < 0] = -1e9
        goldrow[s:e] = gm[np.arange(e - s), sims.argmax(1)]
    del Qt, Ct
    torch.cuda.empty_cache()
    has_gold = goldrow >= 0
    print(f"[pool7b] gold trong corpus: {int(has_gold.sum())}/{nq} "
          f"({100*has_gold.mean():.2f}%)", flush=True)

    # ---- student init: encode corpus + train query, lấy top-(k+extra) rồi loại gold ----
    cfg = PROMPTS.get(args.student, {})
    model = SentenceTransformer(args.init_ckpt, trust_remote_code=True)
    model.max_seq_length = min(args.max_seq_length,
                               model.max_seq_length or args.max_seq_length)
    model = model.to(device).eval()
    Cs, _ = encode_all(model, ctexts, args.encode_batch, cfg.get("doc_prefix"),
                       None, "corpus@init")
    Qs, _ = encode_all(model, qtexts_tr, args.encode_batch, cfg.get("query_prefix"),
                       cfg.get("query_prompt_name"), "train-q@init")
    Cg = torch.from_numpy(Cs).to(device)
    Qg = torch.from_numpy(Qs).to(device)

    stu = np.empty((nq, k), dtype=np.int64)
    kk = k + args.k_extra
    for s in range(0, nq, 2048):
        e = min(s + 2048, nq)
        sc = Qg[s:e].float() @ Cg.float().T
        _, ii = torch.topk(sc, kk, dim=1)
        ii = ii.cpu().numpy()
        for r in range(e - s):
            g = set(tgold[s + r])
            keep = [int(j) for j in ii[r] if int(j) not in g]
            assert len(keep) >= k, f"query {s+r}: sau khi loại gold chỉ còn {len(keep)}"
            stu[s + r] = keep[:k]
    del Cg, Qg
    torch.cuda.empty_cache()

    # cột 51 = gold; query không có gold dùng chính student-top1 làm chỗ giữ chỗ và
    # sẽ bị loại khỏi tập train (train_p7b lọc has_gold) — không bao giờ vào loss.
    goldcol = np.where(has_gold, goldrow, stu[:, 0])
    out = np.concatenate([stu, goldcol[:, None]], 1)
    np.save(p_ids, out)

    ov = np.array([len(set(stu[i]) & set(cand_ids[i])) for i in range(0, nq, 37)])
    meta = {
        "n_queries": int(nq), "k": k, "init_ckpt": args.init_ckpt,
        "n_with_gold": int(has_gold.sum()),
        "overlap_student_teacher_mean": float(ov.mean()),
        "overlap_student_teacher_p10_p90": [float(np.percentile(ov, 10)),
                                            float(np.percentile(ov, 90))],
        "disagree_size_mean": float(k - ov.mean()),
        "minutes": round((time.time() - t0) / 60, 2),
    }
    with open(os.path.join(args.out, "p7b_stu.meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    np.save(os.path.join(args.out, "p7b_goldrow.npy"), goldrow)
    print("[pool7b] DONE " + json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
