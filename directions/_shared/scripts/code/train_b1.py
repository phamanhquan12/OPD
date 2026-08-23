#!/usr/bin/env python
"""
OPERA Phase 2 — B1: distill OFF-POLICY hard-negative, đo dọc theo training.

Loss (plan §2.1):   L_off = KL( q_S ‖ q_T )  trên top-50 gold-free của TEACHER,
tập candidate mine 1 lần từ cache (mine.py) và ĐÓNG BĂNG suốt quá trình train.
Teacher không forward lần nào trong vòng train — sim của teacher đọc từ file.

  q_T = softmax(sim_T / τ_T),  q_S = softmax(sim_S / τ_S)

τ_T, τ_S trong LOSS lấy đúng giá trị calibrate của Phase 1 và giữ cố định. Lý do:
đại lượng mà mọi cổng Phase 2 đọc chính là reverse KL ở nhiệt độ đó; nếu nhiệt độ
train trôi thì "revKL giảm" không phân biệt được với "τ đổi". τ dùng để ĐO thì
vẫn fit lại mỗi checkpoint (plan §2.4) — hai vai trò khác nhau, ghi rõ ở đây để
sau không đọc nhầm.

--loss forward  chạy biến thể KL(q_T ‖ q_S). KHÔNG phải run mang cổng: cổng
Phase 2 đọc trên run reverse đúng như plan §2.1. Biến thể này là số liệu cho
ablation RQ4 của Phase 3, và để kiểm tra B1 không bị chính reverse KL làm yếu đi.

--cand inbatch  chạy B0 (in-batch random, plan §2.1) — 1 run minh hoạ phổ bão hoà.

Mỗi `--ckpt-every` bước: lưu checkpoint, re-encode 500k corpus + 5k dev query
bằng checkpoint đó, chạy measure_p2 (6 nhóm số cho các cổng). Ghi CSV sau MỖI
checkpoint để pod chết giữa chừng vẫn còn dữ liệu.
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
from torch.utils.data import DataLoader, Dataset

import measure_p2
from a0 import slug
from encode import PROMPTS, read_jsonl

TAU_PHASE1 = {                     # results/tau.csv, entropy_frac = 0.5
    "Qwen/Qwen3-Embedding-0.6B": 0.04187908582389392,
    "Qwen/Qwen3-Embedding-4B": 0.04605479724705183,
    "sentence-transformers/all-mpnet-base-v2": 0.05224259756505516,
    "sentence-transformers/all-MiniLM-L6-v2": 0.04841796867549432,
    "BAAI/bge-small-en-v1.5": 0.02817702759057292,
}


class CandDataset(Dataset):
    """Một item = (1 query, k doc candidate, sim_T trên k doc đó)."""

    def __init__(self, qtexts, cand_ids, cand_sim, ctexts, tok, max_seq, q_prefix):
        self.qtexts, self.ids, self.sim = qtexts, cand_ids, cand_sim
        self.ctexts, self.tok, self.max_seq, self.q_prefix = ctexts, tok, max_seq, q_prefix

    def __len__(self):
        return len(self.qtexts)

    def __getitem__(self, i):
        return i

    def collate(self, idx):
        k = self.ids.shape[1]
        qs = [(self.q_prefix + self.qtexts[i]) if self.q_prefix else self.qtexts[i] for i in idx]
        ds = [self.ctexts[j] for i in idx for j in self.ids[i]]
        # dict(...) chứ không giữ BatchEncoding: pin_memory của DataLoader dựng lại
        # Mapping bằng type(data)(...) và BatchEncoding không phải lúc nào cũng
        # nhận được chữ ký đó.
        tk = lambda xs: dict(self.tok(xs, padding=True, truncation=True,  # noqa: E731
                                      max_length=self.max_seq, return_tensors="pt"))
        return (tk(qs), tk(ds), torch.from_numpy(self.sim[idx].astype(np.float32)),
                len(idx), k)


def embed(model, feats):
    return model(feats)["sentence_embedding"]


@torch.no_grad()
def encode_all(model, texts, batch_size, prefix, prompt_name, tag, chunk=100_000):
    model.eval()
    kw = dict(batch_size=batch_size, show_progress_bar=False,
              normalize_embeddings=True, convert_to_numpy=True)
    if prompt_name:
        kw["prompt_name"] = prompt_name
    if prefix:
        texts = [prefix + t for t in texts]
    t0 = time.time()
    parts = []
    for s in range(0, len(texts), chunk):
        parts.append(model.encode(texts[s:s + chunk], **kw).astype(np.float16))
    model.train()
    out = np.concatenate(parts, 0) if len(parts) > 1 else parts[0]
    print(f"[encode-ckpt] {tag}: {len(texts)} in {(time.time()-t0)/60:.2f} min", flush=True)
    return out, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--student", required=True)
    ap.add_argument("--tag", required=True, help="tên run, dùng cho thư mục + CSV")
    ap.add_argument("--data", default="/home/tensara/opera/data")
    ap.add_argument("--emb", default="/home/tensara/opera/emb")
    ap.add_argument("--mine", default="/home/tensara/opera/mine")
    ap.add_argument("--out", default="/home/tensara/opera/out_p2")
    ap.add_argument("--ckpt-dir", default="/home/tensara/opera/ckpt")
    ap.add_argument("--loss", default="reverse", choices=["reverse", "forward"])
    ap.add_argument("--cand", default="hard", choices=["hard", "inbatch"])
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--ckpt-every", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--max-seq-length", type=int, default=256)
    ap.add_argument("--encode-batch", type=int, default=1024)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--keep-ckpt", default="all")
    # Phase 7 W4 (G-P7-var): seed chỉ tác động phần NGẪU NHIÊN CỦA TRAIN
    # (thứ tự batch + dropout mask). rng của bộ đo giữ nguyên 13 vĩnh viễn —
    # nếu để seed chạy vào measure thì "variance theo seed" sẽ trộn nhiễu-đo
    # (tập inbatch, bootstrap) vào nhiễu-train và con số mất nghĩa.
    ap.add_argument("--seed", type=int, default=13, help="seed TRAIN; measure luôn dùng 13")
    # Phase 7 W1b: nhãn mềm của teacher lấy từ file điểm cross-encoder thay cho
    # sim của teacher bi-encoder. Candidate set KHÔNG đổi (vẫn mine/ đóng băng)
    # -> cô lập đúng một biến: nguồn nhãn mềm.
    ap.add_argument("--teacher-scores", default="", help="npy (nq_train, k) điểm CE; rỗng = dùng cand_sim")
    ap.add_argument("--tau-teacher", type=float, default=0.0, help="τ_T dùng trong loss; 0 = lấy TAU_PHASE1")
    # Phase 7 W3 (domain thứ hai): τ_T của Phase 1 fit trên MS MARCO, không áp
    # được sang FiQA. Fit lại bằng ĐÚNG giao thức (H*=0.5·log k, 500 query đầu)
    # tại bước 0 và bỏ assert tái-lập-Phase-1 — assert đó chỉ có nghĩa trong domain cũ.
    ap.add_argument("--tau-fit-teacher", action="store_true",
                    help="lấy τ_T từ fit tại bước 0 thay vì bảng TAU_PHASE1 (domain mới)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    ck_root = os.path.join(args.ckpt_dir, args.tag)
    os.makedirs(ck_root, exist_ok=True)
    device = "cuda"
    torch.manual_seed(args.seed)
    k = args.k
    t_start = time.time()
    budget = {"train_s": 0.0, "encode_s": 0.0, "analyze_s": 0.0}

    # ------------------------------------------------ dữ liệu
    corpus_ids, ctexts = read_jsonl(os.path.join(args.data, "corpus.jsonl"))
    qids_ev, qtexts_ev = read_jsonl(os.path.join(args.data, "queries.jsonl"))
    qrels = json.load(open(os.path.join(args.data, "qrels.json")))
    doc2row = {d: i for i, d in enumerate(corpus_ids)}
    gold_rows = [{doc2row[d] for d in qrels.get(q, {}) if d in doc2row} for q in qids_ev]

    qids_tr, qtexts_tr = read_jsonl(os.path.join(args.data, "train_queries.jsonl"))
    ts = slug(args.teacher)
    cand_ids = np.load(os.path.join(args.mine, f"{ts}.cand_ids.npy"))
    cand_sim = np.load(os.path.join(args.mine, f"{ts}.cand_sim.npy"))
    assert cand_ids.shape[0] == len(qids_tr), "mine/ và train_queries.jsonl lệch nhau"

    if args.cand == "inbatch":
        # B0: gold không có trong corpus với query train -> in-batch = k doc ngẫu nhiên.
        # Teacher sim phải tính lại trên tập đó; lấy từ embedding cache của teacher.
        rngb = np.random.default_rng(13)
        cand_ids = rngb.integers(0, len(corpus_ids), size=cand_ids.shape).astype(np.int32)
        Ct_full = np.load(os.path.join(args.emb, f"{ts}.corpus.npy"), mmap_mode="r")
        Qt_tr = np.load(os.path.join(args.mine, f"{ts}.train_q.npy"))
        from a0 import sims_on_sets
        cand_sim = sims_on_sets(np.ascontiguousarray(Ct_full), Qt_tr, cand_ids, device)
        del Ct_full, Qt_tr

    # ---- W1b: thay nhãn mềm bi-encoder bằng điểm cross-encoder trên CÙNG candidate ----
    if args.teacher_scores:
        ce = np.load(args.teacher_scores).astype(np.float32)
        assert ce.shape == cand_sim.shape, f"CE scores {ce.shape} != cand_sim {cand_sim.shape}"
        cand_sim = ce
        print(f"[train] nhãn mềm = CE scores {args.teacher_scores} "
              f"(min={ce.min():.4f} max={ce.max():.4f} mean={ce.mean():.4f})", flush=True)
        if not args.tau_teacher:
            # τ_CE theo ĐÚNG giao thức P1: H* = 0.5·log k trên 500 hàng đầu của
            # chính tập candidate mà loss sẽ dùng. CE không có "top-k tự nhiên"
            # nên đây là lựa chọn có chủ đích, ghi rõ trong report (plan §7A-W1a).
            from a0 import calibrate_tau
            args.tau_teacher = float(calibrate_tau(ce[:500], 0.5 * np.log(k)))
            print(f"[train] tau_CE fit (H*=0.5·log k): {args.tau_teacher:.6f}", flush=True)

    tau_t_meas = None if args.tau_fit_teacher else TAU_PHASE1[args.teacher]
    tau_t = args.tau_teacher or tau_t_meas     # τ dùng trong LOSS (τ_CE nếu W1b)
    # Student ngoài bảng Phase 1 (cặp mới P6): τ_S sẽ lấy từ measure bước 0 —
    # cùng thủ tục calibrate (H* = 0.5·log k, 500 held-out) như mọi model khác.
    tau_s = TAU_PHASE1.get(args.student)
    print(f"[train] {args.tag}: teacher={args.teacher} student={args.student} "
          f"loss={args.loss} cand={args.cand} "
          f"tau_T={'fit@step0' if tau_t is None else f'{tau_t:.6f}'} "
          f"tau_S={'fit@step0' if tau_s is None else f'{tau_s:.6f}'} "
          f"n_train={len(qids_tr)} k={k}", flush=True)

    # ------------------------------------------------ model
    # KHÁC encode.py: nạp fp32, không bf16. Master weight bf16 + AdamW làm update
    # nhỏ hơn epsilon của bf16 -> student đứng yên và ta sẽ đọc nhầm thành
    # "off-policy không học được gì". Tính toán vẫn bf16 qua autocast.
    cfg = PROMPTS.get(args.student, {})
    model = SentenceTransformer(args.student, trust_remote_code=True)
    model.max_seq_length = min(args.max_seq_length,
                               model.max_seq_length or args.max_seq_length)
    model = model.to(device)
    for p in model.parameters():
        p.requires_grad_(True)
    model.train()
    tok = model.tokenizer

    ds = CandDataset(qtexts_tr, cand_ids, cand_sim, ctexts, tok,
                     model.max_seq_length, cfg.get("query_prefix"))
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
                    num_workers=args.workers, collate_fn=ds.collate,
                    persistent_workers=args.workers > 0, pin_memory=True)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s / max(args.warmup, 1) if s < args.warmup
                        else max(0.0, (args.steps - s) / max(args.steps - args.warmup, 1))))

    # ------------------------------------------------ phần teacher của bộ đo
    t0 = time.time()
    Ct = np.ascontiguousarray(np.load(os.path.join(args.emb, f"{ts}.corpus.npy"), mmap_mode="r"))
    Qt = np.load(os.path.join(args.emb, f"{ts}.queries.npy"))
    T = measure_p2.prepare_teacher(Ct, Qt, gold_rows, k, 200, device, 0.5, 500, 13)
    budget["analyze_s"] += time.time() - t0
    print(f"[train] teacher side ready: tau_T(fit)={T['tau_t']:.6f} "
          f"(Phase1={tau_t_meas}) R@10_T={T['recall10_t']:.4f}", flush=True)
    if tau_t_meas is None:                     # domain mới: τ_T lấy từ fit bước 0
        tau_t_meas = float(T["tau_t"])
        if tau_t is None:
            tau_t = tau_t_meas
            print(f"[train] tau_T fit tại bước 0 (domain mới): {tau_t:.6f}", flush=True)
    else:
        assert abs(T["tau_t"] - tau_t_meas) < 1e-4, "τ_T không tái lập được Phase 1 — dừng"

    rows_path = os.path.join(args.out, f"{args.tag}_metrics.csv")
    grp_path = os.path.join(args.out, f"{args.tag}_groups.csv")
    rows, groups = [], []

    def checkpoint(step):
        t = time.time()
        cd = os.path.join(ck_root, f"step_{step:06d}")
        model.save(cd)
        Cs, dt1 = encode_all(model, ctexts, args.encode_batch,
                             cfg.get("doc_prefix"), None, f"corpus@{step}")
        Qs, dt2 = encode_all(model, qtexts_ev, args.encode_batch,
                             cfg.get("query_prefix"), cfg.get("query_prompt_name"),
                             f"queries@{step}")
        budget["encode_s"] += dt1 + dt2
        ta = time.time()
        row, grp = measure_p2.measure(
            step, args.tag, Cs, Qs, gold_rows, T, k=k, device=device,
            extra={"loss": args.loss, "cand": args.cand, "teacher": args.teacher,
                   "student": args.student, "ckpt": cd, "seed": args.seed,
                   "lr": args.lr, "ce_labels": bool(args.teacher_scores),
                   "train_gpu_hours": round(budget["train_s"] / 3600, 4),
                   "encode_gpu_hours": round(budget["encode_s"] / 3600, 4),
                   "analyze_gpu_hours": round(budget["analyze_s"] / 3600, 4)})
        budget["analyze_s"] += time.time() - ta
        rows.append(row)
        groups.extend(grp)
        pd.DataFrame(rows).to_csv(rows_path, index=False)
        pd.DataFrame(groups).to_csv(grp_path, index=False)
        print(measure_p2.fmt(row), flush=True)
        print(f"[ckpt] step={step} overhead={(time.time()-t)/60:.2f} min "
              f"vram_peak={torch.cuda.max_memory_allocated()/2**30:.1f}G "
              f"reserved={torch.cuda.memory_reserved()/2**30:.1f}G", flush=True)
        del Cs, Qs
        # Phase 7 chạy 3 process/GPU (giới hạn 2 card của operator) -> phải trả
        # lại pool của allocator sau mỗi lần đo, nếu không reserved của bước đo
        # (encode 500k) nằm lì và ba process cộng lại vượt 143 GB.
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    checkpoint(0)                      # điểm gốc: student chưa train = số Phase 1
    if tau_s is None:
        tau_s = float(rows[0]["tau_s"])
        print(f"[train] tau_S fit tại bước 0 (thủ tục Phase 1): {tau_s:.6f}", flush=True)

    step, t_tr = 0, time.time()
    running, nrun = 0.0, 0
    done = False
    while not done:
        for qf, df_, simT, B, kk in dl:
            qf = {x: v.to(device, non_blocking=True) for x, v in qf.items()}
            df_ = {x: v.to(device, non_blocking=True) for x, v in df_.items()}
            simT = simT.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                qe = embed(model, qf)                          # (B, d)
                de = embed(model, df_).view(B, kk, -1)         # (B, k, d)
                simS = torch.einsum("bd,bkd->bk", qe, de).float()
            logqS = F.log_softmax(simS / tau_s, dim=-1)
            logqT = F.log_softmax(simT / tau_t, dim=-1)
            if args.loss == "reverse":
                loss = (logqS.exp() * (logqS - logqT)).sum(-1).mean()
            else:
                loss = (logqT.exp() * (logqT - logqS)).sum(-1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            running += loss.item()
            nrun += 1
            step += 1
            if step % 200 == 0:
                el = time.time() - t_tr
                print(f"[train] step={step}/{args.steps} loss={running/max(nrun,1):.5f} "
                      f"lr={sched.get_last_lr()[0]:.2e} {step/el:.2f} it/s "
                      f"eta={(args.steps-step)/max(step/el,1e-9)/60:.0f} min", flush=True)
                running, nrun = 0.0, 0
            if step % args.ckpt_every == 0:
                budget["train_s"] += time.time() - t_tr
                checkpoint(step)
                t_tr = time.time()
            if step >= args.steps:
                done = True
                break

    budget["train_s"] += time.time() - t_tr
    with open(os.path.join(args.out, f"{args.tag}_budget.json"), "w") as f:
        json.dump({**{x: round(v / 3600, 4) for x, v in budget.items()},
                   "wall_hours": round((time.time() - t_start) / 3600, 4),
                   "steps": step, "batch_size": args.batch_size, "k": k,
                   "n_train_queries": len(qids_tr), "lr": args.lr,
                   "tau_train_T": tau_t, "tau_train_S": tau_s,
                   "seed_train": args.seed, "teacher_scores": args.teacher_scores,
                   "loss": args.loss, "cand": args.cand}, f, indent=2)
    print(f"[train] DONE {args.tag} in {(time.time()-t_start)/3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
