#!/usr/bin/env python
"""
OPERA Pilot / Phase 1 — Step 3: đo hiện tượng.

Trả lời câu 1 và câu 3 của checklist proposal, kèm những control mà nếu thiếu
thì con số overlap KHÔNG diễn giải được.

Đo cái gì
---------
A. Neighborhood overlap |N_A ∩ N_B| / k cho MỌI cặp model, mọi k, mọi corpus size.

   Control bắt buộc — thang đo tham chiếu:
     * teacher-vs-teacher  : hai model MẠNH khác họ overlap bao nhiêu? Nếu cũng
       thấp thì "overlap teacher-student thấp" KHÔNG phải bằng chứng exposure
       bias, nó chỉ là "hai model bất kỳ truy xuất khác nhau". Toàn bộ framing
       của proposal dựa vào việc phân biệt được hai thứ này.
     * student-vs-student  : sàn dưới của thang.
     * recall@k so với qrels: dịch "khác nhau" thành "ai đúng ai sai".

B. Bất đồng teacher/student trên BA phân phối candidate khác nhau:
     on-policy   = top-k của student   (cái OPERA sẽ giám sát)
     hard-off    = top-k của teacher   (control RQ3: khó tương đương, khác phân phối)
     random-off  = k doc ngẫu nhiên    (xấp xỉ in-batch negative của L_off)

   Đây mới là "zero-delta" đúng nghĩa proposal: nếu random-off đã đồng ý sẵn
   (KL ~ 0) trong khi on-policy bất đồng lớn, thì L_off bão hoà và L_on là chỗ
   còn gradient. Nếu hard-off ≈ on-policy thì RQ3 gặp nguy NGAY từ pilot.

Temperature calibration
-----------------------
τ riêng cho từng model, fit sao cho entropy trung bình của softmax trên
**top-k của CHÍNH model đó** đạt cùng mục tiêu H* = c·log k.

Bản pilot gốc fit τ_T trên candidate của student còn τ_S trên candidate của
student => hai model được calibrate trên hai chế độ khác nhau, làm phồng bất
đồng đo được. Ở đây cả hai fit trên chế độ tự nhiên của mình, rồi τ được GIỮ
CỐ ĐỊNH khi áp lên cả ba phân phối candidate — nhờ vậy ba con số so được với nhau.
Kèm sensitivity sweep theo c để chứng minh kết luận không phải artifact calibration.
"""

import argparse
import itertools
import json
import os

import numpy as np
import pandas as pd
import torch


# ---------------------------------------------------------------- utilities

def slug(name):
    return name.replace("/", "__")


def read_jsonl_ids(path):
    ids = []
    with open(path) as f:
        for line in f:
            ids.append(json.loads(line)["id"])
    return ids


def topk_gpu(C, Q, k, device, chunk=100_000):
    """Exact top-k inner product. Embedding đã normalise nên IP = cosine."""
    Qt = torch.from_numpy(Q).to(device).float()
    n = C.shape[0]
    best_v = best_i = None
    for start in range(0, n, chunk):
        Cc = torch.from_numpy(np.ascontiguousarray(C[start:start + chunk])).to(device).float()
        sims = Qt @ Cc.T
        kk = min(k, sims.shape[1])
        v, i = torch.topk(sims, kk, dim=1)
        i = i + start
        del sims, Cc
        if best_v is None:
            best_v, best_i = v, i
        else:
            v = torch.cat([best_v, v], 1)
            i = torch.cat([best_i, i], 1)
            v, sel = torch.topk(v, min(k, v.shape[1]), dim=1)
            best_v, best_i = v, torch.gather(i, 1, sel)
    return best_v.cpu().numpy(), best_i.cpu().numpy().astype(np.int64)


def sims_on_sets(C, Q, ids, device, chunk=512):
    """sim(f(q), f(c)) cho c thuộc tập candidate cho trước. -> (nq, k) float32."""
    out = np.empty(ids.shape, dtype=np.float32)
    for s in range(0, Q.shape[0], chunk):
        e = min(s + chunk, Q.shape[0])
        qs = torch.from_numpy(Q[s:e]).to(device).float()             # (b, d)
        cs = torch.from_numpy(C[ids[s:e].ravel()]).to(device).float()  # (b*k, d)
        cs = cs.view(e - s, ids.shape[1], -1)                         # (b, k, d)
        out[s:e] = torch.einsum("bd,bkd->bk", qs, cs).cpu().numpy()
        del qs, cs
    return out


def softmax_np(x, tau):
    z = x / tau
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def mean_entropy(sims, tau):
    p = softmax_np(sims, tau)
    return float(-(p * np.log(p + 1e-12)).sum(axis=-1).mean())


def calibrate_tau(sims, target_H, lo=1e-4, hi=1e3, iters=60):
    """Entropy tăng đơn điệu theo tau -> binary search. Có kiểm tra bracket."""
    if mean_entropy(sims, hi) < target_H:
        return float("nan")   # ngay cả tau rất lớn cũng không đạt target
    if mean_entropy(sims, lo) > target_H:
        return float("nan")
    for _ in range(iters):
        mid = (lo + hi) / 2
        if mean_entropy(sims, mid) < target_H:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def rankdata_rows(a):
    """Average-rank theo từng hàng (cho Spearman)."""
    order = np.argsort(a, axis=1)
    ranks = np.empty_like(order, dtype=np.float64)
    rows = np.arange(a.shape[0])[:, None]
    ranks[rows, order] = np.arange(a.shape[1])[None, :]
    return ranks


def spearman_rows(x, y):
    rx, ry = rankdata_rows(x), rankdata_rows(y)
    rx = rx - rx.mean(1, keepdims=True)
    ry = ry - ry.mean(1, keepdims=True)
    num = (rx * ry).sum(1)
    den = np.sqrt((rx ** 2).sum(1) * (ry ** 2).sum(1)) + 1e-12
    return num / den


def kl_rows(p, q):
    return (p * (np.log(p + 1e-12) - np.log(q + 1e-12))).sum(1)


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--roles", nargs="+", required=True,
                    help="teacher/student cho từng model, cùng thứ tự với --models")
    ap.add_argument("--data", default="/home/tensara/opera/data")
    ap.add_argument("--emb", default="/home/tensara/opera/emb")
    ap.add_argument("--out", default="/home/tensara/opera/out")
    ap.add_argument("--ks", type=int, nargs="+", default=[10, 50, 200])
    ap.add_argument("--corpus-sizes", type=int, nargs="+", default=[50_000, 200_000, 500_000])
    ap.add_argument("--k-div", type=int, default=50, help="k dùng cho phân tích divergence")
    ap.add_argument("--entropy-frac", type=float, nargs="+", default=[0.5, 0.3, 0.7],
                    help="H* = c·log k; giá trị đầu là chính, phần còn lại là sensitivity")
    ap.add_argument("--held-out", type=int, default=500, help="số query để fit tau")
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    assert len(args.models) == len(args.roles)
    os.makedirs(args.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    role = dict(zip(args.models, args.roles))
    rng = np.random.default_rng(args.seed)

    corpus_ids = read_jsonl_ids(os.path.join(args.data, "corpus.jsonl"))
    query_ids = read_jsonl_ids(os.path.join(args.data, "queries.jsonl"))
    qrels = json.load(open(os.path.join(args.data, "qrels.json")))
    doc2row = {d: i for i, d in enumerate(corpus_ids)}
    gold_rows = [
        {doc2row[d] for d in qrels.get(q, {}) if d in doc2row} for q in query_ids
    ]

    # ---- load embeddings ----
    E = {}
    for m in args.models:
        cp = os.path.join(args.emb, f"{slug(m)}.corpus.npy")
        qp = os.path.join(args.emb, f"{slug(m)}.queries.npy")
        mp = os.path.join(args.emb, f"{slug(m)}.meta.json")
        # meta.json được ghi SAU CÙNG trong encode.py -> dùng làm cờ hoàn tất,
        # tránh đọc phải .npy đang ghi dở của một pod encode còn đang chạy.
        if not (os.path.exists(cp) and os.path.exists(qp) and os.path.exists(mp)):
            print(f"[analyze] SKIP {m}: embeddings incomplete")
            continue
        E[m] = (np.load(cp, mmap_mode="r"), np.load(qp))
        print(f"[analyze] loaded {m}: corpus{E[m][0].shape} queries{E[m][1].shape}")
    models = [m for m in args.models if m in E]
    if len(models) < 2:
        raise SystemExit("cần ít nhất 2 model đã encode")

    n_corpus_full = min(E[m][0].shape[0] for m in models)
    sizes = sorted({min(s, n_corpus_full) for s in args.corpus_sizes})
    kmax = max(max(args.ks), args.k_div)
    n_gold_max = max(len(g) for g in gold_rows)
    print(f"[analyze] corpus={n_corpus_full} sizes={sizes} kmax={kmax} device={device}")

    # ================= A. overlap + recall theo corpus size =================
    overlap_rows, recall_rows = [], []
    topk_cache = {}
    for N in sizes:
        ids_by_model = {}
        for m in models:
            C = np.ascontiguousarray(E[m][0][:N])
            _, ids = topk_gpu(C, E[m][1], kmax, device)
            ids_by_model[m] = ids
            del C
            for k in args.ks:
                if k > kmax:
                    continue
                hit = np.array([
                    len(gold_rows[i] & set(ids[i, :k])) / max(len(gold_rows[i]), 1)
                    for i in range(len(query_ids))
                ])
                recall_rows.append({"corpus_size": N, "model": m, "role": role[m],
                                    "k": k, "recall": float(hit.mean())})
            print(f"[analyze]  N={N} {m}: recall@10={recall_rows[-len(args.ks)]['recall']:.3f}")
        if N == sizes[-1]:
            topk_cache = ids_by_model

        for a, b in itertools.combinations(models, 2):
            ia, ib = ids_by_model[a], ids_by_model[b]
            for k in args.ks:
                ov = np.array([
                    len(set(ia[i, :k]) & set(ib[i, :k])) / k for i in range(len(query_ids))
                ])
                overlap_rows.append({
                    "corpus_size": N, "model_a": a, "model_b": b,
                    "pair_type": "-".join(sorted([role[a], role[b]])),
                    "k": k,
                    "overlap_mean": float(ov.mean()), "overlap_std": float(ov.std()),
                    "overlap_p10": float(np.percentile(ov, 10)),
                    "overlap_p50": float(np.percentile(ov, 50)),
                    "overlap_p90": float(np.percentile(ov, 90)),
                })
        del ids_by_model

    df_ov = pd.DataFrame(overlap_rows)
    df_rec = pd.DataFrame(recall_rows)
    df_ov.to_csv(os.path.join(args.out, "overlap.csv"), index=False)
    df_rec.to_csv(os.path.join(args.out, "recall.csv"), index=False)

    # ---- "promotion": student đẩy lên top cái mà teacher loại ----
    # Đây là bản dịch trực tiếp của lập luận reverse-KL ở §6.3 proposal sang một
    # đại lượng đếm được: bao nhiêu % top-10 của A nằm NGOÀI top-50/200 của B.
    # Nó khác overlap ở chỗ có hướng — và chính hướng đó là thứ nDCG@10 phạt.
    Nfull_ = sizes[-1]
    promo_rows = []
    gold_hit10 = {}
    for m in models:
        ids = topk_cache[m]
        gold_hit10[m] = np.array([len(gold_rows[i] & set(ids[i, :10])) > 0
                                  for i in range(len(query_ids))])
    for a, b in itertools.permutations(models, 2):
        ia, ib = topk_cache[a], topk_cache[b]
        for cut in (50, 200):
            if cut > kmax:
                continue
            frac = np.array([
                len(set(ia[i, :10]) - set(ib[i, :cut])) / 10 for i in range(len(query_ids))
            ])
            promo_rows.append({
                "corpus_size": Nfull_, "promoter": a, "judge": b,
                "promoter_role": role[a], "judge_role": role[b],
                "cut": cut,
                "frac_mean": float(frac.mean()), "frac_p90": float(np.percentile(frac, 90)),
            })
    df_promo = pd.DataFrame(promo_rows)
    df_promo.to_csv(os.path.join(args.out, "promotion.csv"), index=False)

    # ---- overlap có điều kiện: query mà student trượt gold vs bắt được gold ----
    cond_rows = []
    for a, b in itertools.combinations(models, 2):
        ia, ib = topk_cache[a], topk_cache[b]
        ov50 = np.array([len(set(ia[i, :50]) & set(ib[i, :50])) / 50
                         for i in range(len(query_ids))])
        for m, tag in ((a, "a"), (b, "b")):
            hit = gold_hit10[m]
            cond_rows.append({
                "corpus_size": Nfull_, "model_a": a, "model_b": b,
                "pair_type": "-".join(sorted([role[a], role[b]])),
                "conditioned_on": f"{tag}:{m} gold_hit@10",
                "overlap_when_hit": float(ov50[hit].mean()) if hit.any() else float("nan"),
                "overlap_when_miss": float(ov50[~hit].mean()) if (~hit).any() else float("nan"),
                "n_hit": int(hit.sum()), "n_miss": int((~hit).sum()),
            })
    pd.DataFrame(cond_rows).to_csv(os.path.join(args.out, "overlap_conditional.csv"), index=False)

    # ================= B. divergence trên 3 phân phối candidate =================
    N = sizes[-1]
    k = args.k_div
    nq = len(query_ids)
    rand_ids = rng.integers(0, N, size=(nq, k))

    # In-batch off-policy THẬT: {1 positive} ∪ {k-1 random}.
    # Tập "random thuần" KHÔNG phải phân phối của L_off — mọi contrastive/distill
    # in-batch đều có positive trong tập candidate, và chính positive đó là chỗ
    # teacher với student đồng ý sẵn. Bỏ nó đi thì phép đo zero-delta trả lời
    # nhầm câu hỏi (và làm bất đồng trông to giả tạo).
    inbatch_ids = rand_ids.copy()
    for i in range(nq):
        if gold_rows[i]:
            inbatch_ids[i, 0] = min(gold_rows[i])

    # sims của MỌI model trên MỌI tập candidate (candidate là text -> dùng chung được,
    # đây chính là lý do OPERA không phụ thuộc tokenizer)
    cand_sets = {f"top{k}::{m}": topk_cache[m][:, :k] for m in models}
    cand_sets["inbatch(gold+rand)"] = inbatch_ids
    cand_sets["random"] = rand_ids
    sims = {}
    for m in models:
        C = np.ascontiguousarray(E[m][0][:N])
        for cname, cid in cand_sets.items():
            sims[(m, cname)] = sims_on_sets(C, E[m][1], cid, device)
        del C

    div_rows, tau_rows = [], []
    for c in args.entropy_frac:
        target_H = c * np.log(k)
        taus = {m: calibrate_tau(sims[(m, f"top{k}::{m}")][:args.held_out], target_H)
                for m in models}
        for m in models:
            tau_rows.append({"entropy_frac": c, "model": m, "tau": taus[m],
                             "target_H": float(target_H)})
        if any(np.isnan(t) for t in taus.values()):
            print(f"[analyze] WARN: calibration failed at c={c}: {taus}")
            continue

        for a, b in itertools.combinations(models, 2):
            for cname, _ in cand_sets.items():
                pa = softmax_np(sims[(a, cname)], taus[a])
                pb = softmax_np(sims[(b, cname)], taus[b])
                d = np.abs(pa - pb)
                tv = 0.5 * d.sum(1)
                if cname == "random":
                    ctype = "random-off"
                elif cname == "inbatch(gold+rand)":
                    ctype = "inbatch-off"
                elif cname == f"top{k}::{a}":
                    ctype = f"top-of::{role[a]}"
                elif cname == f"top{k}::{b}":
                    ctype = f"top-of::{role[b]}"
                else:
                    ctype = "top-of::other"
                div_rows.append({
                    "entropy_frac": c, "model_a": a, "model_b": b,
                    "pair_type": "-".join(sorted([role[a], role[b]])),
                    "cand_set": cname, "cand_type": ctype,
                    "tv_mean": float(tv.mean()), "tv_p50": float(np.median(tv)),
                    "kl_a_to_b": float(kl_rows(pa, pb).mean()),
                    "kl_b_to_a": float(kl_rows(pb, pa).mean()),
                    "spearman_mean": float(spearman_rows(sims[(a, cname)],
                                                         sims[(b, cname)]).mean()),
                    # độ trải của similarity TRONG tập candidate: τ được fit trên
                    # top-k (trải hẹp) rồi áp sang tập khác (trải rộng) sẽ làm
                    # softmax nhọn hơn -> TV phồng lên. Ghi lại để đọc TV có bối cảnh.
                    "sim_spread_a": float(sims[(a, cname)].std(1).mean()),
                    "sim_spread_b": float(sims[(b, cname)].std(1).mean()),
                    # zero-delta: ngưỡng tương đối theo khối lượng đều 1/k
                    "zero_delta_rel": float((d < 0.1 / k).mean()),
                    # ngưỡng tuyệt đối như bản pilot gốc — giữ để đối chiếu,
                    # nhưng 0.05 >> 1/k=0.02 nên nó gần như luôn ~1.0 (vacuous)
                    "zero_delta_abs005": float((d < 0.05).mean()),
                    "query_agree_rate_tv0.1": float((tv < 0.1).mean()),
                })

    df_div = pd.DataFrame(div_rows)
    df_tau = pd.DataFrame(tau_rows)
    df_div.to_csv(os.path.join(args.out, "divergence.csv"), index=False)
    df_tau.to_csv(os.path.join(args.out, "tau.csv"), index=False)

    # ================= verdict =================
    c0 = args.entropy_frac[0]
    Nfull = sizes[-1]
    kd = args.k_div

    def ov_of(pair_type):
        s = df_ov[(df_ov.k == kd) & (df_ov.corpus_size == Nfull)
                  & (df_ov.pair_type == pair_type)]
        return float(s.overlap_mean.mean()) if len(s) else float("nan")

    ts = ov_of("student-teacher")
    tt = ov_of("teacher-teacher")
    ss = ov_of("student-student")

    d0 = df_div[(df_div.entropy_frac == c0) & (df_div.pair_type == "student-teacher")]
    def tvm(ct):
        s = d0[d0.cand_type == ct]
        return float(s.tv_mean.mean()) if len(s) else float("nan")

    def agree(ct):
        s = d0[d0.cand_type == ct]
        return float(s["query_agree_rate_tv0.1"].mean()) if len(s) else float("nan")

    tv_on, tv_hard = tvm("top-of::student"), tvm("top-of::teacher")
    tv_inb, tv_rand = tvm("inbatch-off"), tvm("random-off")
    # "zero-delta" đúng nghĩa proposal: % query mà trên phân phối candidate của
    # L_off (in-batch), teacher và student đã đồng ý sẵn => gradient ~ 0.
    zero_delta = agree("inbatch-off")

    if np.isnan(ts):
        verdict = "INCONCLUSIVE"
    elif ts > 0.85:
        verdict = "KILL"
    elif ts < 0.60:
        verdict = "GO-phenomenon"
    else:
        verdict = "GRAY-ZONE"

    # Control quyết định: overlap teacher-student có thấp hơn ĐÁNG KỂ so với
    # thang tham chiếu teacher-teacher không? Nếu không, "exposure bias" chỉ là
    # "hai model khác nhau thì truy xuất khác nhau".
    ref_flag = ("student-teacher overlap KHÔNG thấp hơn rõ rệt teacher-teacher "
                "-> low overlap có thể chỉ là bất đồng nền giữa hai model bất kỳ")
    reference_ok = (not np.isnan(tt)) and (ts < tt - 0.10)

    # reverse KL = KL(student ‖ teacher) — chính là thứ L_on của OPERA tối thiểu hoá
    def kl_by_role(cand_type, direction):
        rows = d0[d0.cand_type == cand_type]
        if not len(rows):
            return float("nan")
        vals = []
        for _, r in rows.iterrows():
            s_is_a = role[r.model_a] == "student"
            if direction == "reverse":       # KL(student ‖ teacher)
                vals.append(r.kl_a_to_b if s_is_a else r.kl_b_to_a)
            else:                            # KL(teacher ‖ student)
                vals.append(r.kl_b_to_a if s_is_a else r.kl_a_to_b)
        return float(np.mean(vals))

    promo_s = df_promo[(df_promo.promoter_role == "student")
                       & (df_promo.judge_role == "teacher") & (df_promo.cut == 50)]
    promo_t = df_promo[(df_promo.promoter_role == "teacher")
                       & (df_promo.judge_role == "student") & (df_promo.cut == 50)]

    summary = {
        "corpus_size": Nfull, "n_queries": nq, "k_div": kd,
        "entropy_frac_main": c0,
        "overlap_at_k_div": {"student-teacher": ts, "teacher-teacher": tt,
                             "student-student": ss},
        "divergence_TV": {"on-policy(student top-k)": tv_on,
                          "hard-off(teacher top-k)": tv_hard,
                          "inbatch-off(gold+random)": tv_inb,
                          "random-off(pure random)": tv_rand},
        "zero_delta_rate_on_inbatch": zero_delta,
        "reverse_KL_student_to_teacher": {
            "on-policy(student top-k)": kl_by_role("top-of::student", "reverse"),
            "hard-off(teacher top-k)": kl_by_role("top-of::teacher", "reverse"),
            "inbatch-off(gold+random)": kl_by_role("inbatch-off", "reverse"),
            "random-off": kl_by_role("random-off", "reverse"),
        },
        "forward_KL_teacher_to_student": {
            "on-policy(student top-k)": kl_by_role("top-of::student", "forward"),
            "hard-off(teacher top-k)": kl_by_role("top-of::teacher", "forward"),
            "inbatch-off(gold+random)": kl_by_role("inbatch-off", "forward"),
            "random-off": kl_by_role("random-off", "forward"),
        },
        "promotion_frac_top10_outside_other_top50": {
            "student promotes, teacher rejects": float(promo_s.frac_mean.mean())
            if len(promo_s) else float("nan"),
            "teacher promotes, student rejects": float(promo_t.frac_mean.mean())
            if len(promo_t) else float("nan"),
        },
        "verdict_overlap_gate": verdict,
        "reference_control_passed": bool(reference_ok),
        "reference_control_note": None if reference_ok else ref_flag,
        "rq3_early_warning": bool((not np.isnan(tv_hard)) and (not np.isnan(tv_on))
                                  and tv_hard >= tv_on - 0.02),
        "rq3_note": ("bất đồng trên top-k của teacher ~ bằng trên top-k của student "
                     "-> gain có thể do candidate KHÓ chứ không do on-policy (RQ3)"),
        "models": {m: role[m] for m in models},
    }
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n================ PHASE 1 SUMMARY ================")
    print(json.dumps(summary, indent=2))

    # ---- figures ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
        sub = df_ov[(df_ov.k == kd) & (df_ov.corpus_size == Nfull)]
        lab = [f"{a.split('/')[-1]}\nvs {b.split('/')[-1]}"
               for a, b in zip(sub.model_a, sub.model_b)]
        cols = {"student-teacher": "#c0392b", "teacher-teacher": "#2980b9",
                "student-student": "#27ae60"}
        ax[0].bar(range(len(sub)), sub.overlap_mean,
                  color=[cols.get(t, "#888") for t in sub.pair_type])
        ax[0].set_xticks(range(len(sub)))
        ax[0].set_xticklabels(lab, rotation=60, ha="right", fontsize=6)
        ax[0].set_ylabel(f"overlap@{kd}")
        ax[0].set_title(f"Neighborhood overlap (N={Nfull})")
        ax[0].axhline(0.6, ls="--", c="k", lw=.8)
        ax[0].axhline(0.85, ls="--", c="k", lw=.8)

        for pt, g in df_ov[df_ov.k == kd].groupby("pair_type"):
            gg = g.groupby("corpus_size").overlap_mean.mean()
            ax[1].plot(gg.index, gg.values, marker="o", label=pt, color=cols.get(pt))
        ax[1].set_xscale("log")
        ax[1].set_xlabel("corpus size")
        ax[1].set_ylabel(f"overlap@{kd}")
        ax[1].set_title("Overlap vs corpus size")
        ax[1].legend(fontsize=7)

        dd = df_div[(df_div.entropy_frac == c0) & (df_div.pair_type == "student-teacher")]
        order = ["inbatch-off", "random-off", "top-of::teacher", "top-of::student"]
        vals = [dd[dd.cand_type == o].tv_mean.mean() for o in order]
        ax[2].bar(order, vals, color=["#7f8c8d", "#95a5a6", "#e67e22", "#c0392b"])
        ax[2].set_ylabel("mean TV(q_T, q_S)")
        ax[2].set_title("Teacher-student disagreement by candidate distribution")
        ax[2].tick_params(axis="x", labelrotation=20)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "figure1.png"), dpi=150)
        print(f"[analyze] figure -> {args.out}/figure1.png")
    except Exception as e:  # noqa: BLE001
        print(f"[analyze] plot skipped: {e}")


if __name__ == "__main__":
    main()
