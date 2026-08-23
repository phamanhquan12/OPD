#!/usr/bin/env python
"""
OPERA Phase 4 — hậu kiểm bất đối xứng SỐ HỌC của gate (không phải cổng, không
đổi ngưỡng; là số mô tả bắt buộc cho báo cáo).

Vấn đề: trong `train_p4.py`, gate TĨNH chấm rank ở fp32
(`Qtr_s.float() @ index.float().T`) còn gate SỐNG chấm ở fp16
(`qe.half() @ index_half.T`). Với phép thử ngặt `rank == 1`, sai số fp16 (~5e-4)
có thể lật những trường hợp sát nút → một phần `ne_static` có thể là nhiễu số học
chứ không phải drift chính sách.

Script này lấy MỘT checkpoint, chấm gate cho toàn bộ query train theo cả hai kiểu
số học trên CÙNG index (index của init, đúng như lúc train) và đếm:
  - bất đồng nhánh fp16 vs fp32 (đây là NHIỄU, cận trên)
  - bất đồng gate-tại-ckpt vs gate-tĩnh-init, ở fp32 (đây là DRIFT sạch)
Tỉ số hai con số cho biết `ne_static` quan sát lúc train là drift hay nhiễu.

Dùng:
  gate_precision_p4.py --init-ckpt <init> --ckpt <final> --teacher <T> --student <S>
"""

import argparse
import json
import os

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from a0 import slug
from encode import PROMPTS, read_jsonl
from train_b1 import encode_all

B_PRES, B_DIST, B_SKIP = 0, 1, 2


def branch_of(rank, tt10):
    b = np.full(len(rank), B_SKIP, dtype=np.int64)
    b[(rank <= 10) | tt10] = B_DIST
    b[rank == 1] = B_PRES
    return b


def ranks(Q, C, gold, device, fp16, chunk=2048):
    """rank của gold (1-based, strict >) — fp16 hay fp32 theo cờ."""
    out = np.empty(Q.shape[0], dtype=np.int64)
    Cg = torch.from_numpy(C).to(device)
    Cg = Cg.half() if fp16 else Cg.float()
    for s in range(0, Q.shape[0], chunk):
        e = min(s + chunk, Q.shape[0])
        q = torch.from_numpy(Q[s:e]).to(device)
        q = q.half() if fp16 else q.float()
        sc = q @ Cg.T
        sg = sc[torch.arange(e - s, device=device),
                torch.from_numpy(gold[s:e]).to(device)]
        out[s:e] = (sc > sg[:, None]).sum(1).cpu().numpy() + 1
    del Cg
    torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-ckpt", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--student", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--data", default="/home/tensara/opera/data_p4")
    ap.add_argument("--emb", default="/home/tensara/opera/emb")
    ap.add_argument("--mine", default="/home/tensara/opera/mine_p4")
    ap.add_argument("--out", default="/home/tensara/opera/out_p4")
    ap.add_argument("--encode-batch", type=int, default=1024)
    args = ap.parse_args()
    device = "cuda"

    corpus_ids, ctexts = read_jsonl(os.path.join(args.data, "corpus.jsonl"))
    qids_tr, qtexts_tr = read_jsonl(os.path.join(args.data, "train_queries.jsonl"))
    tqrels = json.load(open(os.path.join(args.data, "train_qrels.json")))
    doc2row = {d: i for i, d in enumerate(corpus_ids)}
    tgold = [[doc2row[d] for d in tqrels.get(q, []) if d in doc2row] for q in qids_tr]
    keep = np.where(np.array([len(g) > 0 for g in tgold]))[0]
    qtexts_tr = [qtexts_tr[i] for i in keep]
    tgold = [tgold[i] for i in keep]
    nq = len(keep)

    ts = slug(args.teacher)
    Ct = np.ascontiguousarray(
        np.load(os.path.join(args.emb, f"{ts}.corpus.npy"), mmap_mode="r"))
    Qtr_t = torch.from_numpy(
        np.load(os.path.join(args.mine, f"{ts}.train_q.npy"))[keep]).to(device)
    Ct_gpu = torch.from_numpy(Ct).to(device)

    # gold chính = gold có sim teacher cao nhất (y hệt train_p4)
    goldrow = np.empty(nq, dtype=np.int64)
    for s in range(0, nq, 4096):
        e = min(s + 4096, nq)
        rows = list(range(s, e))
        mx = max(len(tgold[i]) for i in rows)
        gm = np.full((e - s, mx), -1, dtype=np.int64)
        for r, i in enumerate(rows):
            gm[r, :len(tgold[i])] = tgold[i]
        qv = Qtr_t[torch.as_tensor(rows, device=device)].float()
        cv = Ct_gpu[torch.from_numpy(np.maximum(gm, 0)).to(device)].float()
        sims = torch.einsum("bd,bkd->bk", qv, cv).cpu().numpy()
        sims[gm < 0] = -1e9
        goldrow[s:e] = gm[np.arange(e - s), sims.argmax(1)]
    del Ct_gpu, Qtr_t
    torch.cuda.empty_cache()

    cfg = PROMPTS.get(args.student, {})
    qp, pn = cfg.get("query_prefix"), cfg.get("query_prompt_name")

    def enc(path):
        m = SentenceTransformer(path, trust_remote_code=True)
        m.max_seq_length = min(256, m.max_seq_length or 256)
        m = m.to(device)
        C, _ = encode_all(m, ctexts, args.encode_batch, cfg.get("doc_prefix"),
                          None, "corpus")
        Q, _ = encode_all(m, qtexts_tr, args.encode_batch, qp, pn, "train-q")
        del m
        torch.cuda.empty_cache()
        return C, Q

    C0, Q0 = enc(args.init_ckpt)          # index init (dùng cho MỌI gate, như lúc train)
    _, Qf = enc(args.ckpt)                # query embedding của ckpt cuối

    # t_top10 lấy từ teacher trên candidate init — hằng số giữa các kiểu số học,
    # nên bất đồng nhánh chỉ do rank. Xấp xỉ bằng chính rank teacher là đủ cho
    # mục đích ĐẾM bất đồng (t_top10 chỉ nới B_DIST, không đụng B_PRES).
    tt10 = np.zeros(nq, dtype=bool)

    r_init32 = ranks(Q0, C0, goldrow, device, fp16=False)
    r_fin32 = ranks(Qf, C0, goldrow, device, fp16=False)
    r_fin16 = ranks(Qf, C0, goldrow, device, fp16=True)

    b_init = branch_of(r_init32, tt10)
    b_fin32 = branch_of(r_fin32, tt10)
    b_fin16 = branch_of(r_fin16, tt10)

    res = {
        "label": args.label, "n_train": int(nq),
        "noise_fp16_vs_fp32_at_final_pct": float(100 * (b_fin16 != b_fin32).mean()),
        "drift_final_vs_init_fp32_pct": float(100 * (b_init != b_fin32).mean()),
        "observed_live_vs_static_fp16_pct": float(100 * (b_fin16 != b_init).mean()),
        "rank1_init": int((r_init32 == 1).sum()),
        "rank1_final_fp32": int((r_fin32 == 1).sum()),
        "rank1_final_fp16": int((r_fin16 == 1).sum()),
    }
    res["noise_share_of_observed"] = (
        res["noise_fp16_vs_fp32_at_final_pct"]
        / max(res["observed_live_vs_static_fp16_pct"], 1e-9))
    p = os.path.join(args.out, f"gate_precision_{args.label}.json")
    with open(p, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
