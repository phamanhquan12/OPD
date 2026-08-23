#!/usr/bin/env python
"""
OPERA Phase 7B — adaptive candidate composition (plan §BẢN CHỐT CON 7B, 08/08/2026).

Khác Phase 4 ở ba điểm, tất cả đã chốt trước khi chạy:
  1. Nhãn mềm là điểm CROSS-ENCODER (bge-reranker-v2-m3), không phải sim teacher
     bi-encoder. Lý do: 7A cho thấy nhãn CE một mình đã +0,92 điểm R@10; nếu baseline
     dùng nhãn bi-encoder thì composition sẽ "thắng" chỉ vì thừa hưởng teacher tốt hơn.
  2. Biến duy nhất giữa các arm là TẬP 50 CỘT CANDIDATE. Trọng số mọi hàng = 1, loss
     là reverse KL trên 51 cột (50 candidate + gold) với cùng τ_CE, cùng bước, cùng lr,
     cùng seed. Không arm nào có nhánh skip hay hinge — bài học P4/P5.
  3. Cổng đọc tại BƯỚC CUỐI của mọi arm, không qua `plateau_step` (audit 7A §9: quy tắc
     plateau chọn đáy cục bộ và lệch 12k bước giữa hai seed).

Năm arm:
  b1cmg_ce      teacher-mined top-50                      (baseline, arm thắng P4)
  strat_ce      50 mỏ neo quantile ĐẦU-CUỐI trên phổ CE   (đối thủ SIGIR'26)
  union_ce      25 teacher-top + 25 student-top, tĩnh      (ablation: composition, no routing)
  compose_ce    routing 4 nhánh theo rank(gold) SỐNG       (toán tử chính)
  compose_ot_ce như compose_ce nhưng hai nhánh giữa dùng mỏ neo TRUNG-ĐIỂM quantile,
                tức nghiệm cực tiểu Wasserstein-1 giữa phân phối điểm CE của tập chọn
                và của pool — bản principled của stratified.

Mọi tập cột được tính TRƯỚC ở init (pool đóng băng theo kết quả `stale` P3) và lưu dưới
dạng CHỈ SỐ CỘT vào pool 101 cột [teacher50 | student50 | gold], nên vòng train chỉ tra
bảng: không có retrieval nào trong vòng train ngoài gate rank(gold) sống của compose_*.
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
from a0 import calibrate_tau, slug
from encode import PROMPTS, read_jsonl
from train_b1 import TAU_PHASE1, embed, encode_all

ARMS = ["b1cmg_ce", "strat_ce", "union_ce", "compose_ce", "compose_ot_ce"]
NT = 50            # cột 0..49  = teacher-mined top-50 (gold-free)
NS = 50            # cột 50..99 = student-init top-50 (gold-free)
CG = 100           # cột 100    = gold


def sync_time():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.time()


def quantile_anchor(order, k, midpoint):
    """Chọn k chỉ số từ `order` (đã sắp theo điểm giảm dần, độ dài n) sao cho phủ đều
    phổ điểm. midpoint=False -> mỏ neo đầu-cuối j/(k-1) (bản stratified quantile-anchor
    của SIGIR'26, luôn giữ cả đỉnh lẫn đáy). midpoint=True -> mỏ neo (2j+1)/(2k), tức
    nghiệm cực tiểu W1 giữa 1 đo empirical k điểm và đo empirical n điểm (bản OT)."""
    n = len(order)
    if n <= k:
        return order
    if midpoint:
        pos = np.floor((2 * np.arange(k) + 1) * n / (2 * k)).astype(np.int64)
    else:
        pos = np.round(np.arange(k) * (n - 1) / (k - 1)).astype(np.int64)
    pos = np.clip(pos, 0, n - 1)
    # khử trùng (khi n ~ k các mỏ neo có thể trùng) bằng cách lấp chỗ trống lân cận
    seen, out = set(), []
    for p in pos:
        while p in seen:
            p = (p + 1) % n
        seen.add(int(p))
        out.append(int(p))
    return order[np.array(out, dtype=np.int64)]


def build_selections(pool_ids, pool_ce, k):
    """Trả về (sel, n_better).

    sel  : dict tên -> (nq, k) int16 CHỈ SỐ CỘT trong pool 101 cột.
    n_better: (nq,) int16 — số ứng viên DUY NHẤT trong pool có điểm CE > điểm CE của
              gold. Dùng để định nghĩa "CE đặt gold ∈ top-10 pool" của nhánh 3; phải
              đếm trên tập DUY NHẤT, nếu đếm cả 100 cột thì doc trùng bị tính hai lần
              và rank của gold bị thổi lên.

    Mọi lựa chọn khử trùng theo id thật (student50 chồng lấn teacher50 rất nhiều) và
    KHÔNG bao giờ chứa cột gold — gold là cột 51 riêng, thêm ở vòng train cho mọi arm.
    """
    nq = pool_ids.shape[0]
    sel = {n: np.empty((nq, k), dtype=np.int16)
           for n in ("teacher", "strat", "union", "disagree", "ot")}
    n_better = np.empty(nq, dtype=np.int16)
    tcols = np.arange(NT, dtype=np.int64)
    sel["teacher"][:] = tcols[None, :].astype(np.int16)
    half = k // 2

    for i in range(nq):
        ids, ce = pool_ids[i], pool_ce[i]
        # cột hợp lệ = teacher50 + phần student50 chưa xuất hiện (giữ nguyên thứ tự rank)
        seen = set(ids[:NT].tolist())
        extra = []
        for j in range(NS):
            d = ids[NT + j]
            if d not in seen:
                seen.add(d)
                extra.append(NT + j)
        uniq = (np.concatenate([tcols, np.array(extra, dtype=np.int64)])
                if extra else tcols)
        n_better[i] = int((ce[uniq] > ce[CG]).sum())

        order = uniq[np.argsort(-ce[uniq], kind="stable")]
        sel["strat"][i] = quantile_anchor(order, k, midpoint=False)
        sel["ot"][i] = quantile_anchor(order, k, midpoint=True)

        # union tĩnh: 25 teacher-top + 25 student-top (phần không trùng; thiếu thì bù
        # bằng teacher tiếp theo để mọi arm luôn đủ đúng k cột)
        st = np.array(extra[:half], dtype=np.int64)
        sel["union"][i] = np.concatenate([tcols[:k - len(st)], st])

        # vùng bất đồng: (student ∖ teacher) theo điểm CE cao nhất + teacher-top
        if extra:
            ex = np.array(extra, dtype=np.int64)
            ex = ex[np.argsort(-ce[ex], kind="stable")][:half]
        else:
            ex = np.zeros(0, dtype=np.int64)
        sel["disagree"][i] = np.concatenate([tcols[:k - len(ex)], ex])

    return sel, n_better


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=ARMS)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--init-ckpt", required=True)
    ap.add_argument("--teacher", default="Qwen/Qwen3-Embedding-0.6B",
                    help="teacher bi-encoder — CHỈ dùng cho bộ đo measure_p2, KHÔNG vào loss")
    ap.add_argument("--student", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--ce-teacher", default="/home/tensara/projects/opera/out_p7b/"
                    "p7b_tea__BAAI_bge-reranker-v2-m3.ce.npy",
                    help="(nq,50) điểm CE trên teacher-mined của data_p4")
    ap.add_argument("--ce-student", default="/home/tensara/projects/opera/out_p7b/"
                    "p7b_stu__BAAI_bge-reranker-v2-m3.ce.npy",
                    help="(nq,51) điểm CE trên student-init top-50 + gold")
    ap.add_argument("--pool", default="/home/tensara/projects/opera/out_p7b/p7b_stu.ids.npy")
    ap.add_argument("--data", default="/home/tensara/projects/opera/data_p4")
    ap.add_argument("--emb", default="/home/tensara/projects/opera/emb")
    ap.add_argument("--mine", default="/home/tensara/projects/opera/mine_p4")
    ap.add_argument("--out", default="/home/tensara/projects/opera/out_p7b")
    ap.add_argument("--ckpt-dir", default="/home/tensara/projects/opera/ckpt")
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--ckpt-every", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--seed", type=int, default=13, help="seed TRAIN; bộ đo luôn 13")
    ap.add_argument("--max-seq-length", type=int, default=256)
    ap.add_argument("--encode-batch", type=int, default=1024)
    ap.add_argument("--sel-cache", default="", help="npz cache của build_selections")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    ck_root = os.path.join(args.ckpt_dir, args.tag)
    os.makedirs(ck_root, exist_ok=True)
    device = "cuda"
    torch.manual_seed(args.seed)
    k, B = args.k, args.batch_size
    t_start = time.time()
    budget = {"train_s": 0.0, "retrieval_s": 0.0, "analyze_s": 0.0}

    # ------------------------------------------------ dữ liệu
    corpus_ids, ctexts = read_jsonl(os.path.join(args.data, "corpus.jsonl"))
    qids_ev, qtexts_ev = read_jsonl(os.path.join(args.data, "queries.jsonl"))
    qrels = json.load(open(os.path.join(args.data, "qrels.json")))
    doc2row = {d: i for i, d in enumerate(corpus_ids)}
    gold_rows = [{doc2row[d] for d in qrels.get(q, {}) if d in doc2row} for q in qids_ev]
    qids_tr, qtexts_tr = read_jsonl(os.path.join(args.data, "train_queries.jsonl"))

    ts = slug(args.teacher)
    t_ids = np.load(os.path.join(args.mine, f"{ts}.cand_ids.npy")).astype(np.int64)
    s_ids = np.load(args.pool).astype(np.int64)                  # (nq, 51)
    ce_t = np.load(args.ce_teacher).astype(np.float32)           # (nq, 50)
    ce_s = np.load(args.ce_student).astype(np.float32)           # (nq, 51)
    goldrow = np.load(os.path.join(os.path.dirname(args.pool), "p7b_goldrow.npy"))
    nq_all = len(qids_tr)
    for nm, a, w in (("t_ids", t_ids, NT), ("s_ids", s_ids, NS + 1),
                     ("ce_t", ce_t, NT), ("ce_s", ce_s, NS + 1)):
        assert a.shape == (nq_all, w), f"{nm} shape {a.shape} != ({nq_all},{w})"

    keep = np.where(goldrow >= 0)[0]
    print(f"[p7b] train queries: {nq_all}, có gold trong corpus {len(keep)} "
          f"({100*len(keep)/nq_all:.2f}%) — chỉ train trên phần này (mọi arm như nhau)",
          flush=True)
    qtexts_tr = [qtexts_tr[i] for i in keep]
    pool_ids = np.concatenate([t_ids[keep], s_ids[keep, :NS], s_ids[keep, NS:]], 1)
    pool_ce = np.concatenate([ce_t[keep], ce_s[keep, :NS], ce_s[keep, NS:]], 1)
    assert pool_ids.shape[1] == CG + 1
    nq = len(keep)
    goldrow = goldrow[keep]
    assert (pool_ids[:, CG] == goldrow).all(), "cột gold của pool lệch p7b_goldrow"

    # ------------------------------------------------ tập cột của từng arm
    t0 = time.time()
    cache = args.sel_cache or os.path.join(args.out, "p7b_sel.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        sel = {n: z[n] for n in z.files if n != "n_better"}
        n_better = z["n_better"]
        print(f"[p7b] nạp selection cache {cache}", flush=True)
    else:
        sel, n_better = build_selections(pool_ids, pool_ce, k)
        np.savez_compressed(cache, n_better=n_better, **sel)
        print(f"[p7b] dựng selection {(time.time()-t0)/60:.1f} min -> {cache}", flush=True)
    # chi phí dựng pool là chi phí PHƯƠNG PHÁP, tính cho mọi arm như nhau
    budget["retrieval_s"] += time.time() - t0

    for n, s in sel.items():
        d = np.array([len(set(pool_ids[i][s[i].astype(np.int64)]))
                      for i in range(0, nq, 997)])
        assert (d == k).all(), f"selection {n} có id trùng lặp (min {d.min()})"

    # ------------------------------------------------ τ_CE (giao thức P1)
    base_cols = sel["teacher"][:500].astype(np.int64)
    base_ce = np.take_along_axis(pool_ce[:500], base_cols, 1)
    base51 = np.concatenate([base_ce, pool_ce[:500, CG:CG + 1]], 1)
    tau_ce = float(calibrate_tau(base51, 0.5 * np.log(k + 1)))
    tau_s = TAU_PHASE1[args.student]
    print(f"[p7b] {args.tag}: arm={args.arm} seed={args.seed} init={args.init_ckpt} "
          f"steps={args.steps} lr={args.lr} tau_CE={tau_ce:.6f} tau_S={tau_s:.6f}",
          flush=True)

    # ------------------------------------------------ model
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

    # ------------------------------------------------ bộ đo (tái dùng Phase 2)
    Ct_np = np.ascontiguousarray(
        np.load(os.path.join(args.emb, f"{ts}.corpus.npy"), mmap_mode="r"))
    Qt_dev = np.load(os.path.join(args.emb, f"{ts}.queries.npy"))
    t0 = time.time()
    T = measure_p2.prepare_teacher(Ct_np, Qt_dev, gold_rows, k, 200, device, 0.5, 500, 13)
    budget["analyze_s"] += time.time() - t0
    assert abs(T["tau_t"] - TAU_PHASE1[args.teacher]) < 1e-4, \
        "τ_T của bộ đo không tái lập Phase 1 — dừng"
    del Ct_np, Qt_dev

    rows_path = os.path.join(args.out, f"{args.tag}_metrics.csv")
    grp_path = os.path.join(args.out, f"{args.tag}_groups.csv")
    br_path = os.path.join(args.out, f"{args.tag}_branchlog.csv")
    rows, groups, brlog = [], [], []
    index_gpu = None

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
        Qs, dt2 = encode_all(model, qtexts_ev, args.encode_batch, q_prefix,
                             cfg.get("query_prompt_name"), f"queries@{step}")
        budget["analyze_s"] += dt1 + dt2
        if index_gpu is None:
            index_gpu = torch.from_numpy(Cs).to(device)
        ta = time.time()
        row, grp = measure_p2.measure(
            step, args.tag, Cs, Qs, gold_rows, T, k=k, device=device,
            extra={"arm": args.arm, "seed": args.seed, "lr": args.lr,
                   "teacher": args.teacher, "student": args.student,
                   "init_ckpt": args.init_ckpt, "ckpt": cd, "tau_ce": tau_ce,
                   "labels": "CE:bge-reranker-v2-m3",
                   **{f"{x}_gpu_hours": round(v / 3600, 4) for x, v in budget.items()}})
        budget["analyze_s"] += time.time() - ta
        rows.append(row)
        groups.extend(grp)
        pd.DataFrame(rows).to_csv(rows_path, index=False)
        pd.DataFrame(groups).to_csv(grp_path, index=False)
        print(measure_p2.fmt(row), flush=True)
        print(f"[ckpt] step={step} overhead={(time.time()-t)/60:.2f} min "
              f"vram={torch.cuda.max_memory_allocated()/2**30:.1f}G", flush=True)
        del Cs, Qs
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    checkpoint(0)

    routed = args.arm in ("compose_ce", "compose_ot_ce")
    gold_gpu = torch.from_numpy(goldrow).to(device)

    # ---- rank(gold) tại init + "CE đặt gold ∈ top-10 pool" (tĩnh) ----
    ce_top10 = n_better < 10
    print(f"[p7b] CE đặt gold ∈ top-10 pool: {100*ce_top10.mean():.1f}% query", flush=True)
    if routed:
        t0 = sync_time()
        Qtr_s, _ = encode_all(model, qtexts_tr, args.encode_batch, q_prefix,
                              cfg.get("query_prompt_name"), "train-q@init")
        Qtr_g = torch.from_numpy(Qtr_s).to(device)
        rank_init = np.empty(nq, dtype=np.int64)
        for s in range(0, nq, 2048):
            e = min(s + 2048, nq)
            sc = Qtr_g[s:e].float() @ index_gpu.float().T
            sg = sc[torch.arange(e - s, device=device), gold_gpu[s:e]]
            rank_init[s:e] = (sc > sg[:, None]).sum(1).cpu().numpy() + 1
        del Qtr_g, Qtr_s
        torch.cuda.empty_cache()
        budget["retrieval_s"] += sync_time() - t0
        b = np.where(rank_init == 1, 0, np.where(rank_init <= 10, 1,
                                                 np.where(ce_top10, 2, 3)))
        cnt = np.bincount(b, minlength=4)
        print("[p7b] phân nhánh @init: rank1={} ({:.1f}%) mid={} ({:.1f}%) "
              "disagree={} ({:.1f}%) SxTx={} ({:.1f}%)".format(
                  *sum(([int(c), 100 * c / nq] for c in cnt), [])), flush=True)
        branch_static = torch.from_numpy(b).to(device)
        ce_top10_gpu = torch.from_numpy(ce_top10).to(device)
        index_half = index_gpu

    # ---- bảng cột theo nhánh (chỉ số cột trong pool) ----
    # compose_ot_ce khác compose_ce ĐÚNG một chỗ: hai nhánh giữa dùng mỏ neo trung-điểm
    # (nghiệm W1) thay cho mỏ neo đầu-cuối. Hai nhánh đầu-cuối giữ teacher-mined.
    if routed:
        mid = sel["ot"] if args.arm == "compose_ot_ce" else sel["strat"]
        dis = sel["ot"] if args.arm == "compose_ot_ce" else sel["disagree"]
        branch_tbl = torch.from_numpy(np.stack(
            [sel["teacher"], mid, dis, sel["teacher"]]).astype(np.int64)).to(device)
        fixed_sel = None
    else:
        key = {"b1cmg_ce": "teacher", "strat_ce": "strat", "union_ce": "union"}[args.arm]
        branch_tbl = None
        fixed_sel = torch.from_numpy(sel[key].astype(np.int64)).to(device)

    pool_ids_gpu = torch.from_numpy(pool_ids).to(device)
    pool_ce_gpu = torch.from_numpy(pool_ce).to(device)

    # ---------------- vòng train ----------------
    rng = np.random.default_rng(args.seed)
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
    acc = {"n": 0, "b0": 0, "b1": 0, "b2": 0, "b3": 0, "ne_static": 0}
    while step < args.steps:
        step += 1
        qidx = next_qidx()
        qg = torch.as_tensor(qidx, device=device)
        qs = [(q_prefix + qtexts_tr[i]) if q_prefix else qtexts_tr[i] for i in qidx]
        qf = tokenize(qs)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            qe = embed(model, qf)

        if routed:
            # gate chấm bằng policy TRIỂN KHAI: forward riêng ở eval mode (bài học P4 —
            # tái dùng qe của bước train làm gate lệch vì dropout, không vì drift)
            tr0 = sync_time()
            model.eval()
            with torch.no_grad():
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    qe_gate = embed(model, qf)
                sc = qe_gate.half() @ index_half.T
                sg = sc[torch.arange(len(qidx), device=device), gold_gpu[qg]]
                rank_live = (sc > sg[:, None]).sum(1) + 1
            model.train()
            budget["retrieval_s"] += sync_time() - tr0
            # nhánh: 0 rank1 · 1 mid · 2 bất đồng (CE tin gold) · 3 S✗T✗
            br = torch.full((len(qidx),), 3, dtype=torch.long, device=device)
            br[ce_top10_gpu[qg]] = 2
            br[rank_live <= 10] = 1
            br[rank_live == 1] = 0
            cols = branch_tbl[br, qg]                              # (B, k)
            ne = int((br != branch_static[qg]).sum())
            acc["ne_static"] += ne
            for j in range(4):
                acc[f"b{j}"] += int((br == j).sum())
            if acc["n"] == 0:
                print(f"[p7b] gate-noise check @batch đầu: ne_static={ne}/{len(qidx)} "
                      f"({100*ne/len(qidx):.1f}%) — >3% là nhiễu gate, không phải drift",
                      flush=True)
        else:
            cols = fixed_sel[qg]
        acc["n"] += len(qidx)

        ids = torch.cat([torch.gather(pool_ids_gpu[qg], 1, cols),
                         pool_ids_gpu[qg, CG:CG + 1]], 1)          # (B, k+1)
        ceb = torch.cat([torch.gather(pool_ce_gpu[qg], 1, cols),
                         pool_ce_gpu[qg, CG:CG + 1]], 1).float()

        ids_np = ids.cpu().numpy()
        ds = [ctexts[int(j)] for r in range(len(qidx)) for j in ids_np[r]]
        df_ = tokenize(ds)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            de = embed(model, df_).view(len(qidx), k + 1, -1)
            simS = torch.einsum("bd,bkd->bk", qe, de).float()
        logqS = F.log_softmax(simS / tau_s, dim=-1)
        logqT = F.log_softmax(ceb / tau_ce, dim=-1)
        loss = (logqS.exp() * (logqS - logqT)).sum(-1).mean()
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
            msg = (f"[p7b] step={step}/{args.steps} loss={running/max(nrun,1):.5f} "
                   f"{step/el:.2f} it/s eta={(args.steps-step)/max(step/el,1e-9)/60:.0f} min")
            if routed:
                n = acc["n"]
                msg += (" | nhánh: rank1={:.1f}% mid={:.1f}% disagree={:.1f}% "
                        "SxTx={:.1f}% ne_static={:.2f}%").format(
                    *[100 * acc[f"b{j}"] / n for j in range(4)],
                    100 * acc["ne_static"] / n)
                brlog.append({"step": step, "n": n,
                              **{f"b{j}": acc[f"b{j}"] for j in range(4)},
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

    method_s = budget["train_s"] + budget["retrieval_s"]
    with open(os.path.join(args.out, f"{args.tag}_budget.json"), "w") as f:
        json.dump({**{x: round(v / 3600, 4) for x, v in budget.items()},
                   "method_gpu_hours": round(method_s / 3600, 4),
                   "wall_hours": round((time.time() - t_start) / 3600, 4),
                   "steps": step, "batch_size": B, "k": k, "lr": args.lr,
                   "arm": args.arm, "tag": args.tag, "seed": args.seed,
                   "init_ckpt": args.init_ckpt, "tau_ce": tau_ce,
                   "n_train_gold": int(nq),
                   "sec_per_step_train": round(budget["train_s"] / max(step, 1), 4)},
                  f, indent=2)
    print(f"[p7b] DONE {args.tag} in {(time.time()-t_start)/3600:.2f} h "
          f"(method={method_s/3600:.2f} GPU-h)", flush=True)


if __name__ == "__main__":
    main()
