#!/usr/bin/env python
"""
OPERA Phase 4 — on-policy supervision routing (plan §Phase 4 BẢN CHỐT 06/08/2026).

  b1cmg        : chỉ L_off trên mine đóng băng, GOLD CHÈN vào candidate list
                 (51 cột). Baseline compute-matched — số bước = 8000 × bù theo
                 budget của route (công thức y hệt P3: steps × method_s/train_s).
  route        : xen kẽ 1:1 L_off / L_on. L_on = candidate ĐÓNG BĂNG từ init
                 (kết quả stale P3 cho phép — không refresh index) ∪ {gold};
                 GATE 4 nhánh tính MỖI batch on-policy bằng query embedding
                 SỐNG chấm trên index init:
                   rank(gold)==1        -> hinge giữ-rank max(0, s(q,d*)-s(q,gold)),
                                           d* = candidate mạnh nhất ≠ gold, m=0
                                           (zero-gradient khi còn rank-1)
                   rank<=10 hoặc        -> reverse KL đầy đủ trên 50 ∪ {gold}
                   (rank>10 & T đặt gold
                    top-10 trong list)
                   còn lại (S✗T✗)       -> bỏ qua (không loss)
  route_static : CÙNG gate + cùng candidate nhưng branch tính MỘT lần từ init
                 rồi đóng băng — "arm stale của gate", phân định chữ on-policy
                 ở tầng routing. Không có retrieval nào trong vòng train.
  route_teach  : Phase 5 Bước 1 (A-P5-1, plan §Phase 5 BẢN CHỐT 06/08/2026) —
                 gate sống Y HỆT route, khác đúng một chỗ: nhánh preserve chạy
                 reverse KL đầy đủ trên 50∪{gold} thay vì hinge m=0. Cô lập
                 "hinge gradient-0" khỏi (nhánh skip, liều 1:1) để biến kết luận
                 §4.4 P4 thành phát hiện nhân quả. Compute ≈ route nên so thẳng
                 với p4e*_b1cmg đã có, không cần b1cmg mới.

Khác P3: quy tắc gold-drop bị BÃI BỎ cho candidate list dùng trong loss —
gold luôn là cột k (cột 51). Candidate 0..49 vẫn gold-free (mine.py / drop_gold)
nên d* của hinge không bao giờ là gold. Query train không có gold trong corpus
bị loại khỏi tập train (log tỉ lệ) — áp dụng CHO MỌI ARM để phân phối train
giống nhau.

Gold khi query có nhiều gold: chọn gold có sim teacher cao nhất (cố định suốt
run, dùng nhất quán cho rank/insert/hinge).

Ngân sách: route không có refresh (index đóng băng). Chi phí init-mine (encode
train query @ init + topk + sim teacher) và gate-retrieval mỗi on-batch tính
vào retrieval_s — đúng vai "chi phí phương pháp".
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

ARMS = ["b1cmg", "route", "route_static", "route_teach"]
B_PRES, B_DIST, B_SKIP = 0, 1, 2   # mã nhánh


def sync_time():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.time()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--student", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--arm", required=True, choices=ARMS)
    ap.add_argument("--init-ckpt", required=True)
    ap.add_argument("--data", default="/home/tensara/opera/data")
    ap.add_argument("--emb", default="/home/tensara/opera/emb")
    ap.add_argument("--mine", default="/home/tensara/opera/mine")
    ap.add_argument("--out", default="/home/tensara/opera/out_p4")
    ap.add_argument("--ckpt-dir", default="/home/tensara/opera/ckpt")
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--ckpt-every", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--k-extra", type=int, default=8)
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
    tgold_all = [[doc2row[d] for d in tqrels.get(q, []) if d in doc2row]
                 for q in qids_tr]
    ts = slug(args.teacher)
    cand_ids_all = np.load(os.path.join(args.mine, f"{ts}.cand_ids.npy"))
    cand_sim_all = np.load(os.path.join(args.mine, f"{ts}.cand_sim.npy"))
    assert cand_ids_all.shape[0] == len(qids_tr), "mine/ và train_queries.jsonl lệch"

    # P4: chỉ train trên query có >=1 gold trong corpus (gold-in-list bắt buộc,
    # áp dụng đồng nhất mọi arm). Log tỉ lệ bị loại.
    has_gold = np.array([len(g) > 0 for g in tgold_all])
    keep = np.where(has_gold)[0]
    print(f"[p4] train queries: {len(qids_tr)} total, {len(keep)} với gold trong "
          f"corpus ({100 * len(keep) / len(qids_tr):.2f}%), loại {len(qids_tr) - len(keep)}",
          flush=True)
    qtexts_tr = [qtexts_tr[i] for i in keep]
    tgold = [tgold_all[i] for i in keep]
    cand_ids = cand_ids_all[keep]
    cand_sim = cand_sim_all[keep]
    nq = len(keep)

    tau_t = TAU_PHASE1[args.teacher]
    tau_s = TAU_PHASE1[args.student]
    print(f"[p4] {args.tag}: arm={args.arm} teacher={args.teacher} "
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

    # ------------------------------------------------ teacher (tạm trú GPU)
    Ct_np = np.ascontiguousarray(
        np.load(os.path.join(args.emb, f"{ts}.corpus.npy"), mmap_mode="r"))
    Qt_dev = np.load(os.path.join(args.emb, f"{ts}.queries.npy"))
    Ct_gpu = torch.from_numpy(Ct_np).to(device)                            # fp16
    Qtr_gpu = torch.from_numpy(
        np.load(os.path.join(args.mine, f"{ts}.train_q.npy"))[keep]).to(device)

    def teacher_sims_rows(qrows, ids_np):
        qv = Qtr_gpu[torch.as_tensor(qrows, device=device)].float()       # (b, dt)
        cv = Ct_gpu[torch.from_numpy(np.asarray(ids_np)).to(device)].float()
        return torch.einsum("bd,bkd->bk", qv, cv)

    # chọn gold chính: sim teacher cao nhất trong các gold-in-corpus
    t0 = sync_time()
    goldrow = np.empty(nq, dtype=np.int64)
    for s in range(0, nq, 4096):
        e = min(s + 4096, nq)
        rows = list(range(s, e))
        mx = max(len(tgold[i]) for i in rows)
        gm = np.full((e - s, mx), -1, dtype=np.int64)
        for r, i in enumerate(rows):
            gm[r, :len(tgold[i])] = tgold[i]
        sims = teacher_sims_rows(rows, np.maximum(gm, 0)).cpu().numpy()
        sims[gm < 0] = -1e9
        goldrow[s:e] = gm[np.arange(e - s), sims.argmax(1)]
    # sim teacher của gold chính (cột 51 của L_off)
    gsimT_off = np.empty(nq, dtype=np.float32)
    for s in range(0, nq, 8192):
        e = min(s + 8192, nq)
        gsimT_off[s:e] = teacher_sims_rows(
            list(range(s, e)), goldrow[s:e, None]).squeeze(1).cpu().numpy()
    budget["retrieval_s"] += sync_time() - t0

    # L_off: mine top-50 (gold-free) + gold = 51 cột — CHO MỌI ARM
    off_ids = np.concatenate([cand_ids.astype(np.int64), goldrow[:, None]], 1)
    off_simT = np.concatenate([cand_sim.astype(np.float32),
                               gsimT_off[:, None]], 1)

    # ------------------------------------------------ bộ đo (tái dùng Phase 2)
    t0 = time.time()
    T = measure_p2.prepare_teacher(Ct_np, Qt_dev, gold_rows, k, 200, device, 0.5, 500, 13)
    budget["analyze_s"] += time.time() - t0
    assert abs(T["tau_t"] - tau_t) < 1e-4, "τ_T không tái lập được Phase 1 — dừng"
    print(f"[p4] teacher side ready: tau_T={T['tau_t']:.6f} "
          f"R@10_T={T['recall10_t']:.4f}", flush=True)

    rows_path = os.path.join(args.out, f"{args.tag}_metrics.csv")
    grp_path = os.path.join(args.out, f"{args.tag}_groups.csv")
    br_path = os.path.join(args.out, f"{args.tag}_branchlog.csv")
    rows, groups, brlog = [], [], []
    index_gpu = None                     # index init của student, fp16, KHÔNG refresh

    def tokenize(texts):
        return {x: v.to(device, non_blocking=True) for x, v in
                dict(tok(texts, padding=True, truncation=True,
                         max_length=model.max_seq_length,
                         return_tensors="pt")).items()}

    def checkpoint(step):
        nonlocal index_gpu
        t = time.time()
        cd = os.path.join(ck_root, f"step_{step:06d}")
        model.save(cd)
        Cs, dt1 = encode_all(model, ctexts, args.encode_batch,
                             cfg.get("doc_prefix"), None, f"corpus@{step}")
        Qs, dt2 = encode_all(model, qtexts_ev, args.encode_batch,
                             q_prefix, cfg.get("query_prompt_name"), f"queries@{step}")
        # P4: không arm nào refresh index — encode chỉ phục vụ đo (analyze)
        budget["analyze_s"] += dt1 + dt2
        if index_gpu is None:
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

    def drop_gold(ids_np, qrows):
        out = np.empty((len(qrows), k), dtype=np.int64)
        for r, qi in enumerate(qrows):
            g = set(tgold[qi])
            keep_ = [j for j in ids_np[r] if j not in g]
            out[r] = keep_[:k]
        return out

    Cs0 = checkpoint(0)
    if index_gpu is None:
        index_gpu = torch.from_numpy(Cs0).to(device)

    need_on = args.arm in ("route", "route_static", "route_teach")
    gold_gpu = torch.from_numpy(goldrow).to(device)

    # -------- init-mine cho L_on + gate tĩnh (một lần, từ init) --------
    if need_on:
        t0 = sync_time()
        Qtr_s, _ = encode_all(model, qtexts_tr, args.encode_batch, q_prefix,
                              cfg.get("query_prompt_name"), "train-q@init")
        Qtr_s = torch.from_numpy(Qtr_s).to(device)
        on_ids = np.empty((nq, k + 1), dtype=np.int64)
        rank_init = np.empty(nq, dtype=np.int64)
        for s in range(0, nq, 2048):
            e = min(s + 2048, nq)
            sc = (Qtr_s[s:e].float() @ index_gpu.float().T)
            _, ii = torch.topk(sc, k + args.k_extra, dim=1)
            on_ids[s:e, :k] = drop_gold(ii.cpu().numpy(), list(range(s, e)))
            sg = sc[torch.arange(e - s, device=device), gold_gpu[s:e]]
            rank_init[s:e] = (sc > sg[:, None]).sum(1).cpu().numpy() + 1
        on_ids[:, k] = goldrow
        del Qtr_s
        on_simT = np.empty((nq, k + 1), dtype=np.float32)
        for s in range(0, nq, 4096):
            e = min(s + 4096, nq)
            on_simT[s:e] = teacher_sims_rows(
                list(range(s, e)), on_ids[s:e]).cpu().numpy()
        budget["retrieval_s"] += sync_time() - t0

        # teacher đặt gold trong top-10 CỦA LIST 51 (tĩnh — candidate đóng băng)
        t_top10 = (on_simT[:, :k] > on_simT[:, k:k + 1]).sum(1) < 10

        def branch_full(rank, tt10):
            b = np.full(len(rank), B_SKIP, dtype=np.int64)
            b[(rank <= 10) | tt10] = B_DIST
            b[rank == 1] = B_PRES
            return b

        branch_static = branch_full(rank_init, t_top10)
        cnt = np.bincount(branch_static, minlength=3)
        print(f"[p4] gate tĩnh @init: preserve={cnt[B_PRES]} ({100*cnt[B_PRES]/nq:.1f}%) "
              f"distill={cnt[B_DIST]} ({100*cnt[B_DIST]/nq:.1f}%) "
              f"skip={cnt[B_SKIP]} ({100*cnt[B_SKIP]/nq:.1f}%) | "
              f"rank1={int((rank_init == 1).sum())} t_top10={int(t_top10.sum())}",
              flush=True)
        t_top10_gpu = torch.from_numpy(t_top10).to(device)
        branch_static_gpu = torch.from_numpy(branch_static).to(device)
        index_half = index_gpu                                     # fp16 (B×N gate)

    # teacher xong việc — giải phóng GPU (mọi sim teacher đã precompute)
    del Ct_gpu, Qtr_gpu
    torch.cuda.empty_cache()

    # ---------------- vòng train ----------------
    rng = np.random.default_rng(13)
    order = rng.permutation(nq)
    cursor = 0

    def next_qidx():
        nonlocal order, cursor
        if cursor + B > len(order):
            order = rng.permutation(nq)
            cursor = 0
        out = order[cursor:cursor + B]
        cursor += B
        return out

    step, t_tr = 0, time.time()
    running, nrun = 0.0, 0
    acc = {"pres": 0, "dist": 0, "skip": 0, "ne_static": 0, "n_on": 0}
    while step < args.steps:
        step += 1
        qidx = next_qidx()
        on_step = need_on and (step % 2 == 0)
        qs = [(q_prefix + qtexts_tr[i]) if q_prefix else qtexts_tr[i] for i in qidx]
        qf = tokenize(qs)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            qe = embed(model, qf)                                         # (B, d)

        if not on_step:
            ids_np = off_ids[qidx]
            simT = torch.from_numpy(off_simT[qidx]).to(device)
            branch = None
        else:
            ids_np = on_ids[qidx]
            simT = torch.from_numpy(on_simT[qidx]).to(device)
            qg = torch.as_tensor(qidx, device=device)
            if args.arm in ("route", "route_teach"):
                # Gate phải chấm bằng policy TRIỂN KHAI: forward RIÊNG ở eval mode.
                # Tái dùng qe của bước train là sai — student có dropout 0.1 nên
                # gate sống sẽ lệch gate tĩnh vì NHIỄU chứ không vì drift, làm
                # G-P4-live đo nhầm "tiêm nhiễu" thành "độ tươi on-policy"
                # (smoke 06/08: ne_static 6.0% ngay ở 200 bước đầu).
                tr0 = sync_time()
                model.eval()
                with torch.no_grad():
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        qe_gate = embed(model, qf)
                    sc = qe_gate.half() @ index_half.T                    # (B, N)
                    sg = sc[torch.arange(len(qidx), device=device), gold_gpu[qg]]
                    rank_live = (sc > sg[:, None]).sum(1) + 1
                model.train()
                budget["retrieval_s"] += sync_time() - tr0
                branch = torch.full((len(qidx),), B_SKIP, dtype=torch.long,
                                    device=device)
                branch[(rank_live <= 10) | t_top10_gpu[qg]] = B_DIST
                branch[rank_live == 1] = B_PRES
                ne = int((branch != branch_static_gpu[qg]).sum())
                acc["ne_static"] += ne
                if acc["n_on"] == 0:      # on-batch ĐẦU TIÊN: gate sống phải ≈ gate tĩnh
                    print(f"[p4] gate-noise check @first on-batch: ne_static="
                          f"{ne}/{len(qidx)} ({100*ne/len(qidx):.1f}%) — >3% là còn "
                          f"nhiễu trong gate, KHÔNG phải drift", flush=True)
            else:                                    # route_static
                branch = branch_static_gpu[qg]

        ds = [ctexts[j] for r in range(len(qidx)) for j in ids_np[r]]
        df_ = tokenize(ds)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            de = embed(model, df_).view(len(qidx), k + 1, -1)
            simS = torch.einsum("bd,bkd->bk", qe, de).float()
        logqS = F.log_softmax(simS / tau_s, dim=-1)
        logqT = F.log_softmax(simT / tau_t, dim=-1)
        revkl = (logqS.exp() * (logqS - logqT)).sum(-1)                   # (B,)
        if branch is None:                            # L_off: revKL mọi hàng
            loss = revkl.mean()
        else:
            pres = (branch == B_PRES)
            dist = (branch == B_DIST)
            if args.arm == "route_teach":
                # A-P5-1: preserve = TIẾP TỤC DẠY (revKL có gold trong list),
                # không đóng băng — khác route đúng một dòng này.
                loss = (revkl * (dist | pres).float()).sum() / len(qidx)
            else:
                hinge = F.relu(simS[:, :k].max(1).values - simS[:, k])
                loss = (revkl * dist.float() + hinge * pres.float()).sum() / len(qidx)
            acc["pres"] += int(pres.sum())
            acc["dist"] += int(dist.sum())
            acc["skip"] += int((branch == B_SKIP).sum())
            acc["n_on"] += len(qidx)
        if not torch.isfinite(loss):
            raise RuntimeError(f"loss không hữu hạn tại step {step} — dừng")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        running += loss.item()
        nrun += 1
        if step % 200 == 0:
            el = time.time() - t_tr
            msg = (f"[p4] step={step}/{args.steps} loss={running/max(nrun,1):.5f} "
                   f"{step/el:.2f} it/s eta={(args.steps-step)/max(step/el,1e-9)/60:.0f} min")
            if need_on and acc["n_on"]:
                n = acc["n_on"]
                msg += (f" | gate: pres={100*acc['pres']/n:.1f}% "
                        f"dist={100*acc['dist']/n:.1f}% skip={100*acc['skip']/n:.1f}%"
                        + (f" ne_static={100*acc['ne_static']/n:.2f}%"
                           if args.arm in ("route", "route_teach") else ""))
                brlog.append({"step": step, "n_on": n, "pres": acc["pres"],
                              "dist": acc["dist"], "skip": acc["skip"],
                              "ne_static": acc["ne_static"]})
                pd.DataFrame(brlog).to_csv(br_path, index=False)
                acc = {x: 0 for x in acc}
            print(msg, flush=True)
            running, nrun = 0.0, 0
        if step % args.ckpt_every == 0:
            budget["train_s"] += time.time() - t_tr
            checkpoint(step)
            t_tr = time.time()

    if args.steps % args.ckpt_every != 0:
        budget["train_s"] += time.time() - t_tr
        checkpoint(args.steps)

    method_s = budget["train_s"] + budget["retrieval_s"] + budget["refresh_s"]
    with open(os.path.join(args.out, f"{args.tag}_budget.json"), "w") as f:
        json.dump({**{x: round(v / 3600, 4) for x, v in budget.items()},
                   "method_gpu_hours": round(method_s / 3600, 4),
                   "wall_hours": round((time.time() - t_start) / 3600, 4),
                   "steps": step, "batch_size": B, "k": k, "lr": args.lr,
                   "arm": args.arm, "tag": args.tag, "init_ckpt": args.init_ckpt,
                   "n_train_gold": nq,
                   "sec_per_step_train": round(budget["train_s"] / max(step, 1), 4)},
                  f, indent=2)
    print(f"[p4] DONE {args.tag} in {(time.time()-t_start)/3600:.2f} h "
          f"(method={method_s/3600:.2f} GPU-h)", flush=True)


if __name__ == "__main__":
    main()
