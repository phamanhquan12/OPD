#!/usr/bin/env python
"""
OPERA Phase 3 — harness chung cho 4 arm (plan §"BẢN CHỐT THỰC THI" 05/08/2026).

  b1cm   : chỉ L_off trên tập mine đóng băng (baseline compute-matched; đồng thời
           là teacher-neighborhood control vì mine = top-50 gold-free của teacher).
  opera  : xen kẽ 1:1 batch L_off / batch L_on. L_on = reverse KL trên top-50
           gold-free do CHÍNH student hiện tại truy xuất — query embedding lấy từ
           forward hiện hành (per-batch), corpus index refresh mỗi lần checkpoint
           (R = ckpt-every = 2000 bước).
  stale  : như opera nhưng candidate on-policy ĐÓNG BĂNG từ student init — tách
           "freshness" khỏi "student-neighborhood". Không refresh.
  masked : như opera nhưng loss chỉ giữ term của candidate có q_T < 1/(2k)
           ("dạy bỏ false positive", từ A0-2).

Mọi arm: cùng init checkpoint, cùng lr HẰNG (không warmup, không decay — predeclared),
cùng tokenize-on-the-fly (chi phí/bước đối xứng giữa các arm), reverse KL, τ loss cố
định theo Phase 1. Gold của query train bị loại khỏi candidate on-policy y hệt quy
tắc mine.py (truy xuất k+extra, loại gold, lấy k).

Ngân sách tách 4 khoản: train / retrieval (chỉ opera+masked) / refresh-encode /
analyze. Công thức compute-matched của plan chỉ tính train + retrieval + refresh.
Encode phục vụ ĐO tại checkpoint được tính vào analyze (cả b1cm cũng phải encode để
đo nên không tính là chi phí phương pháp); riêng với opera/masked, encode tại
checkpoint được TÁI DÙNG làm refresh index — phần đó tính vào refresh, không tính
analyze, để không đếm hai lần và cũng không đếm thiếu.
"""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer

import measure_p2
from a0 import slug
from encode import PROMPTS, read_jsonl
from train_b1 import TAU_PHASE1, embed, encode_all


def sync_time():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.time()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--student", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--arm", required=True, choices=["b1cm", "opera", "stale", "masked"])
    ap.add_argument("--init-ckpt", required=True)
    ap.add_argument("--data", default="/home/tensara/opera/data")
    ap.add_argument("--emb", default="/home/tensara/opera/emb")
    ap.add_argument("--mine", default="/home/tensara/opera/mine")
    ap.add_argument("--out", default="/home/tensara/opera/out_p3")
    ap.add_argument("--ckpt-dir", default="/home/tensara/opera/ckpt")
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--ckpt-every", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--k-extra", type=int, default=8)
    ap.add_argument("--retrieval-forward", default="train", choices=["train", "eval"],
                    help="'train' = hành vi P3 gốc (qe train-mode, dropout bật) — giữ để "
                         "tái lập; 'eval' = forward riêng eval()+no_grad cho retrieval "
                         "(cùng fix với gate P4, xem V-P4-2)")
    ap.add_argument("--max-seq-length", type=int, default=256)
    ap.add_argument("--encode-batch", type=int, default=1024)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    ck_root = os.path.join(args.ckpt_dir, args.tag)
    os.makedirs(ck_root, exist_ok=True)
    device = "cuda"
    torch.manual_seed(13)
    k, B = args.k, args.batch_size
    t_start = time.time()
    budget = {"train_s": 0.0, "retrieval_s": 0.0, "refresh_s": 0.0, "analyze_s": 0.0}

    # ------------------------------------------------ dữ liệu
    corpus_ids, ctexts = read_jsonl(os.path.join(args.data, "corpus.jsonl"))
    qids_ev, qtexts_ev = read_jsonl(os.path.join(args.data, "queries.jsonl"))
    qrels = json.load(open(os.path.join(args.data, "qrels.json")))
    doc2row = {d: i for i, d in enumerate(corpus_ids)}
    gold_rows = [{doc2row[d] for d in qrels.get(q, {}) if d in doc2row} for q in qids_ev]

    qids_tr, qtexts_tr = read_jsonl(os.path.join(args.data, "train_queries.jsonl"))
    tqrels = json.load(open(os.path.join(args.data, "train_qrels.json")))
    tgold = [frozenset(doc2row[d] for d in tqrels.get(q, []) if d in doc2row)
             for q in qids_tr]
    ts = slug(args.teacher)
    cand_ids = np.load(os.path.join(args.mine, f"{ts}.cand_ids.npy"))
    cand_sim = np.load(os.path.join(args.mine, f"{ts}.cand_sim.npy"))
    assert cand_ids.shape[0] == len(qids_tr), "mine/ và train_queries.jsonl lệch nhau"

    tau_t = TAU_PHASE1[args.teacher]
    tau_s = TAU_PHASE1[args.student]
    print(f"[p3] {args.tag}: arm={args.arm} teacher={args.teacher} "
          f"student={args.student} init={args.init_ckpt} steps={args.steps} "
          f"lr={args.lr} tau_T={tau_t:.6f} tau_S={tau_s:.6f}", flush=True)

    # ------------------------------------------------ model (fp32, autocast bf16)
    cfg = PROMPTS.get(args.student, {})
    model = SentenceTransformer(args.init_ckpt, trust_remote_code=True)
    model.max_seq_length = min(args.max_seq_length,
                               model.max_seq_length or args.max_seq_length)
    model = model.to(device)
    for p in model.parameters():
        p.requires_grad_(True)
    model.train()
    tok = model.tokenizer
    q_prefix = cfg.get("query_prefix")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    # ------------------------------------------------ teacher trên GPU (cho L_on)
    Ct_np = np.ascontiguousarray(
        np.load(os.path.join(args.emb, f"{ts}.corpus.npy"), mmap_mode="r"))
    Qt_dev = np.load(os.path.join(args.emb, f"{ts}.queries.npy"))
    need_on = args.arm in ("opera", "stale", "masked")
    if need_on:
        Ct_gpu = torch.from_numpy(Ct_np).to(device)                       # fp16
        Qtr_gpu = torch.from_numpy(
            np.load(os.path.join(args.mine, f"{ts}.train_q.npy"))).to(device)

    # ------------------------------------------------ bộ đo (tái dùng Phase 2)
    t0 = time.time()
    T = measure_p2.prepare_teacher(Ct_np, Qt_dev, gold_rows, k, 200, device, 0.5, 500, 13)
    budget["analyze_s"] += time.time() - t0
    assert abs(T["tau_t"] - tau_t) < 1e-4, "τ_T không tái lập được Phase 1 — dừng"
    print(f"[p3] teacher side ready: tau_T={T['tau_t']:.6f} R@10_T={T['recall10_t']:.4f}",
          flush=True)

    rows_path = os.path.join(args.out, f"{args.tag}_metrics.csv")
    grp_path = os.path.join(args.out, f"{args.tag}_groups.csv")
    rows, groups = [], []
    index_gpu = None            # corpus embedding của student hiện tại, fp16 GPU

    def tokenize(texts):
        return {x: v.to(device, non_blocking=True) for x, v in
                dict(tok(texts, padding=True, truncation=True,
                         max_length=model.max_seq_length,
                         return_tensors="pt")).items()}

    def checkpoint(step, refresh_index):
        nonlocal index_gpu
        t = time.time()
        cd = os.path.join(ck_root, f"step_{step:06d}")
        model.save(cd)
        Cs, dt1 = encode_all(model, ctexts, args.encode_batch,
                             cfg.get("doc_prefix"), None, f"corpus@{step}")
        Qs, dt2 = encode_all(model, qtexts_ev, args.encode_batch,
                             q_prefix, cfg.get("query_prompt_name"), f"queries@{step}")
        # encode corpus: với opera/masked nó LÀ refresh (chi phí phương pháp);
        # với b1cm/stale nó chỉ phục vụ đo (analyze).
        if refresh_index:
            budget["refresh_s"] += dt1
            budget["analyze_s"] += dt2
            index_gpu = torch.from_numpy(Cs).to(device)
        else:
            budget["analyze_s"] += dt1 + dt2
            if index_gpu is None:                       # stale: index init 1 lần
                index_gpu = torch.from_numpy(Cs).to(device)
        ta = time.time()
        row, grp = measure_p2.measure(
            step, args.tag, Cs, Qs, gold_rows, T, k=k, device=device,
            extra={"arm": args.arm, "teacher": args.teacher, "student": args.student,
                   "init_ckpt": args.init_ckpt, "ckpt": cd, "lr": args.lr,
                   **{f"{x}_gpu_hours": round(v / 3600, 4) for x, v in budget.items()}})
        budget["analyze_s"] += time.time() - ta
        rows.append(row)
        groups.extend(grp)
        pd.DataFrame(rows).to_csv(rows_path, index=False)
        pd.DataFrame(groups).to_csv(grp_path, index=False)
        print(measure_p2.fmt(row), flush=True)
        print(f"[ckpt] step={step} overhead={(time.time()-t)/60:.2f} min", flush=True)
        return Cs

    def drop_gold(ids_np, qidx):
        out = np.empty((len(qidx), k), dtype=np.int64)
        for r, qi in enumerate(qidx):
            g = tgold[qi]
            if g:
                keep = [j for j in ids_np[r] if j not in g]
                out[r] = keep[:k]
            else:
                out[r] = ids_np[r][:k]
        return out

    def teacher_sims(qidx, ids_np):
        qv = Qtr_gpu[torch.as_tensor(qidx, device=device)].float()        # (B, dt)
        cv = Ct_gpu[torch.from_numpy(ids_np).to(device)].float()          # (B, k, dt)
        return torch.einsum("bd,bkd->bk", qv, cv)

    # checkpoint 0 = reval của init trên bố cục mới (phải khớp Phase 2)
    Cs0 = checkpoint(0, refresh_index=need_on and args.arm != "stale")
    if args.arm == "stale" and index_gpu is None:
        index_gpu = torch.from_numpy(Cs0).to(device)

    # ---------------- stale: mine on-policy 1 lần từ index init ----------------
    if args.arm == "stale":
        t0 = sync_time()
        Qtr_s, _ = encode_all(model, qtexts_tr, args.encode_batch, q_prefix,
                              cfg.get("query_prompt_name"), "train-q@init")
        Qtr_s = torch.from_numpy(Qtr_s).to(device)
        stale_ids = np.empty((len(qids_tr), k), dtype=np.int64)
        for s in range(0, len(qids_tr), 4096):
            e = min(s + 4096, len(qids_tr))
            sc = (Qtr_s[s:e].float() @ index_gpu.float().T)
            _, ii = torch.topk(sc, k + args.k_extra, dim=1)
            stale_ids[s:e] = drop_gold(ii.cpu().numpy(), list(range(s, e)))
        del Qtr_s
        stale_simT = np.empty((len(qids_tr), k), dtype=np.float32)
        for s in range(0, len(qids_tr), 4096):
            e = min(s + 4096, len(qids_tr))
            stale_simT[s:e] = teacher_sims(list(range(s, e)), stale_ids[s:e]).cpu().numpy()
        budget["retrieval_s"] += sync_time() - t0
        print(f"[p3] stale candidates mined: {stale_ids.shape}", flush=True)

    # ---------------- vòng train ----------------
    rng = np.random.default_rng(13)
    order = rng.permutation(len(qids_tr))
    cursor = 0

    def next_qidx():
        nonlocal order, cursor
        if cursor + B > len(order):
            order = rng.permutation(len(qids_tr))
            cursor = 0
        out = order[cursor:cursor + B]
        cursor += B
        return out

    half_uniform = 1.0 / (2 * k)
    step, t_tr = 0, time.time()
    running, nrun = 0.0, 0
    while step < args.steps:
        step += 1
        qidx = next_qidx()
        on_step = need_on and (step % 2 == 0)
        qs = [(q_prefix + qtexts_tr[i]) if q_prefix else qtexts_tr[i] for i in qidx]
        qf = tokenize(qs)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            qe = embed(model, qf)                                         # (B, d)

        if not on_step:
            ids_np, simT = cand_ids[qidx], torch.from_numpy(
                cand_sim[qidx].astype(np.float32)).to(device)
        elif args.arm == "stale":
            ids_np = stale_ids[qidx]
            simT = torch.from_numpy(stale_simT[qidx]).to(device)
        else:                                   # opera / masked: truy xuất tươi
            tr0 = sync_time()
            with torch.no_grad():
                if args.retrieval_forward == "eval":
                    # fix confound P3: retrieval bằng embedding sạch (không dropout),
                    # loss vẫn dùng qe train-mode như mọi arm khác
                    model.eval()
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        qe_r = embed(model, qf)
                    model.train()
                else:
                    qe_r = qe
                sc = qe_r.detach().half() @ index_gpu.T                   # (B, N)
                _, ii = torch.topk(sc.float(), k + args.k_extra, dim=1)
            ids_np = drop_gold(ii.cpu().numpy(), qidx)
            simT = teacher_sims(qidx, ids_np)
            budget["retrieval_s"] += sync_time() - tr0

        ds = [ctexts[j] for r in range(len(qidx)) for j in ids_np[r]]
        df_ = tokenize(ds)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            de = embed(model, df_).view(len(qidx), k, -1)
            simS = torch.einsum("bd,bkd->bk", qe, de).float()
        logqS = F.log_softmax(simS / tau_s, dim=-1)
        logqT = F.log_softmax(simT / tau_t, dim=-1)
        terms = logqS.exp() * (logqS - logqT)
        if args.arm == "masked" and on_step:
            mask = (logqT.exp() < half_uniform).float()
            loss = (terms * mask).sum(-1).mean()
        else:
            loss = terms.sum(-1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        running += loss.item()
        nrun += 1
        if step % 200 == 0:
            el = time.time() - t_tr
            print(f"[p3] step={step}/{args.steps} loss={running/max(nrun,1):.5f} "
                  f"{step/el:.2f} it/s eta={(args.steps-step)/max(step/el,1e-9)/60:.0f} min",
                  flush=True)
            running, nrun = 0.0, 0
        if step % args.ckpt_every == 0:
            budget["train_s"] += time.time() - t_tr
            checkpoint(step, refresh_index=args.arm in ("opera", "masked"))
            t_tr = time.time()

    if args.steps % args.ckpt_every != 0:
        budget["train_s"] += time.time() - t_tr
        checkpoint(args.steps, refresh_index=False)

    method_s = budget["train_s"] + budget["retrieval_s"] + budget["refresh_s"]
    with open(os.path.join(args.out, f"{args.tag}_budget.json"), "w") as f:
        json.dump({**{x: round(v / 3600, 4) for x, v in budget.items()},
                   "method_gpu_hours": round(method_s / 3600, 4),
                   "wall_hours": round((time.time() - t_start) / 3600, 4),
                   "steps": step, "batch_size": B, "k": k, "lr": args.lr,
                   "arm": args.arm, "tag": args.tag, "init_ckpt": args.init_ckpt,
                   "sec_per_step_train": round(budget["train_s"] / max(step, 1), 4)},
                  f, indent=2)
    print(f"[p3] DONE {args.tag} in {(time.time()-t_start)/3600:.2f} h "
          f"(method={method_s/3600:.2f} GPU-h)", flush=True)


if __name__ == "__main__":
    main()
