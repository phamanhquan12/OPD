#!/usr/bin/env python
"""
OPERA — Phase A0: ba phép đo miễn phí từ cache Phase 1 (không encode gì mới).

A0-1  Lát cắt lỗi-riêng-của-student.
      Chia query theo (student bắt gold@10?, teacher bắt gold@10?) thành 4 nhóm:
        S-T+  student trượt, teacher bắt   <- LỖI RIÊNG của student
        S+T+  cả hai bắt
        S-T-  cả hai trượt                 <- query khó dùng chung
        S+T-  student bắt, teacher trượt
      Báo cáo overlap@50 / TV / reverse KL / forward KL riêng từng nhóm.
      §4.3 của báo cáo Phase 1 gộp S-T+ với S-T- vào chung "student miss" —
      hai nhóm này kể hai câu chuyện ngược nhau nên con số gộp không đọc được.

A0-2  Khối lượng teacher trên false positive của student.
      FP := doc nằm trong top-10 của student nhưng NGOÀI top-50 của teacher.
      Với mỗi FP, chèn nó vào candidate set của teacher (top-50 của teacher ∪ {FP})
      rồi đọc q_T mà teacher gán cho nó (τ_T giữ nguyên từ Phase 1).
      Đối chứng chiều ngược: doc trong top-10 teacher, ngoài top-50 student -> q_S.
      Đây là phép đo trực tiếp "có tín hiệu giám sát on-policy không":
        q_T ≈ 0  -> teacher thực sự loại, có thứ để dạy.
        q_T đáng kể -> "false positive" là bất đồng chính đáng, giám sát on-policy
                       = ép student bỏ ý kiến riêng chứ không phải sửa lỗi.

A0-3  Phổ bão hoà: TV / reverse KL / % query đồng ý theo độ khó của candidate set
      random -> inbatch(gold+random) -> top-of::teacher -> top-of::student.

Calibration: TÁI LẬP y hệt Phase 1 — τ riêng từng model, fit trên top-k của
CHÍNH model đó, 500 query đầu, H* = c·log k với c = 0.5. Script in lại τ để đối
chiếu với tau.csv của Phase 1; nếu lệch thì mọi so sánh across-phase đều hỏng.
"""

import argparse
import itertools
import json
import os

import numpy as np
import pandas as pd
import torch


# ---------------------------------------------------------------- utilities
# (giữ nguyên chữ ký với analyze.py để hai phase dùng chung định nghĩa)

def slug(name):
    return name.replace("/", "__")


def read_jsonl_ids(path):
    ids = []
    with open(path) as f:
        for line in f:
            ids.append(json.loads(line)["id"])
    return ids


def topk_gpu(C, Q, k, device, chunk=100_000):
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
    out = np.empty(ids.shape, dtype=np.float32)
    for s in range(0, Q.shape[0], chunk):
        e = min(s + chunk, Q.shape[0])
        qs = torch.from_numpy(Q[s:e]).to(device).float()
        cs = torch.from_numpy(C[ids[s:e].ravel()]).to(device).float()
        cs = cs.view(e - s, ids.shape[1], -1)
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
    if mean_entropy(sims, hi) < target_H:
        return float("nan")
    if mean_entropy(sims, lo) > target_H:
        return float("nan")
    for _ in range(iters):
        mid = (lo + hi) / 2
        if mean_entropy(sims, mid) < target_H:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def kl_rows(p, q):
    return (p * (np.log(p + 1e-12) - np.log(q + 1e-12))).sum(1)


def boot_ratio(num, den, rng, n=2000):
    """CI 95% cho tỷ số mean(num)/mean(den), resample ĐỘC LẬP hai nhóm query."""
    if len(num) < 5 or len(den) < 5:
        return float("nan"), float("nan")
    rs = np.empty(n)
    for b in range(n):
        a = num[rng.integers(0, len(num), len(num))].mean()
        c = den[rng.integers(0, len(den), len(den))].mean()
        rs[b] = a / c if c > 0 else np.nan
    return float(np.nanpercentile(rs, 2.5)), float(np.nanpercentile(rs, 97.5))


def q(x, p):
    return float(np.percentile(x, p)) if len(x) else float("nan")


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--roles", nargs="+", required=True)
    ap.add_argument("--data", default="/home/tensara/opera/data")
    ap.add_argument("--emb", default="/home/tensara/opera/emb")
    ap.add_argument("--out", default="/home/tensara/opera/out_a0")
    ap.add_argument("--k", type=int, default=50, help="k của candidate set / overlap")
    ap.add_argument("--entropy-frac", type=float, default=0.5)
    ap.add_argument("--held-out", type=int, default=500)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    assert len(args.models) == len(args.roles)
    os.makedirs(args.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    role = dict(zip(args.models, args.roles))
    rng = np.random.default_rng(args.seed)
    k = args.k
    kmax = max(200, k)

    corpus_ids = read_jsonl_ids(os.path.join(args.data, "corpus.jsonl"))
    query_ids = read_jsonl_ids(os.path.join(args.data, "queries.jsonl"))
    qrels = json.load(open(os.path.join(args.data, "qrels.json")))
    doc2row = {d: i for i, d in enumerate(corpus_ids)}
    gold_rows = [{doc2row[d] for d in qrels.get(qq, {}) if d in doc2row} for qq in query_ids]
    nq = len(query_ids)

    E = {}
    for m in args.models:
        cp = os.path.join(args.emb, f"{slug(m)}.corpus.npy")
        qp = os.path.join(args.emb, f"{slug(m)}.queries.npy")
        mp = os.path.join(args.emb, f"{slug(m)}.meta.json")
        if not (os.path.exists(cp) and os.path.exists(qp) and os.path.exists(mp)):
            print(f"[a0] SKIP {m}: embeddings incomplete")
            continue
        E[m] = (np.load(cp, mmap_mode="r"), np.load(qp))
        print(f"[a0] loaded {m}: corpus{E[m][0].shape} queries{E[m][1].shape}", flush=True)
    models = [m for m in args.models if m in E]
    N = min(E[m][0].shape[0] for m in models)
    teachers = [m for m in models if role[m] == "teacher"]
    students = [m for m in models if role[m] == "student"]
    pairs = [(t, s) for t in teachers for s in students]
    print(f"[a0] N={N} nq={nq} k={k} pairs={len(pairs)} device={device}", flush=True)

    # ---- top-k + gold hit của mọi model ----
    topk = {}
    hit10 = {}
    for m in models:
        C = np.ascontiguousarray(E[m][0][:N])
        _, ids = topk_gpu(C, E[m][1], kmax, device)
        topk[m] = ids
        hit10[m] = np.array([len(gold_rows[i] & set(ids[i, :10])) > 0 for i in range(nq)])
        del C
        print(f"[a0] topk {m}: hit@10={hit10[m].mean():.4f}", flush=True)

    # ---- candidate set + sims + τ (tái lập Phase 1) ----
    rand_ids = rng.integers(0, N, size=(nq, k))
    inbatch_ids = rand_ids.copy()
    for i in range(nq):
        if gold_rows[i]:
            inbatch_ids[i, 0] = min(gold_rows[i])

    cand = {f"top{k}::{m}": topk[m][:, :k] for m in models}
    cand["inbatch(gold+rand)"] = inbatch_ids
    cand["random"] = rand_ids

    sims = {}
    for m in models:
        C = np.ascontiguousarray(E[m][0][:N])
        for cn, ci in cand.items():
            sims[(m, cn)] = sims_on_sets(C, E[m][1], ci, device)
        del C
        print(f"[a0] sims done {m}", flush=True)

    target_H = args.entropy_frac * np.log(k)
    taus = {m: calibrate_tau(sims[(m, f"top{k}::{m}")][:args.held_out], target_H) for m in models}
    print("[a0] tau (đối chiếu với tau.csv Phase 1, entropy_frac=%.1f):" % args.entropy_frac)
    for m in models:
        print(f"       {m}: tau={taus[m]:.6f}", flush=True)
    pd.DataFrame([{"model": m, "tau": taus[m], "entropy_frac": args.entropy_frac,
                   "target_H": float(target_H)} for m in models]).to_csv(
        os.path.join(args.out, "a0_tau.csv"), index=False)

    # =================== A0-1: lát cắt lỗi-riêng-của-student ===================
    GROUPS = [("S-T+", False, True), ("S+T+", True, True),
              ("S-T-", False, False), ("S+T-", True, False)]
    slice_rows = []
    gate_a1 = []
    for t, s in pairs:
        it, is_ = topk[t], topk[s]
        ov = np.array([len(set(it[i, :k]) & set(is_[i, :k])) / k for i in range(nq)])
        per_cand = {}
        for cn in (f"top{k}::{s}", f"top{k}::{t}", "inbatch(gold+rand)"):
            pt = softmax_np(sims[(t, cn)], taus[t])
            ps = softmax_np(sims[(s, cn)], taus[s])
            per_cand[cn] = {
                "tv": 0.5 * np.abs(pt - ps).sum(1),
                "rev": kl_rows(ps, pt),   # KL(student ‖ teacher) — cái L_on tối thiểu hoá
                "fwd": kl_rows(pt, ps),
            }
        masks = {g: (hit10[s] == sh) & (hit10[t] == th) for g, sh, th in GROUPS}
        for g, _, _ in GROUPS:
            mk = masks[g]
            for cn, d in per_cand.items():
                ctype = ("on-policy" if cn == f"top{k}::{s}" else
                         "hard-off" if cn == f"top{k}::{t}" else "inbatch-off")
                slice_rows.append({
                    "teacher": t, "student": s, "group": g, "n": int(mk.sum()),
                    "frac_queries": float(mk.mean()),
                    "cand_set": cn, "cand_type": ctype,
                    "overlap50": float(ov[mk].mean()) if mk.any() else float("nan"),
                    "tv_mean": float(d["tv"][mk].mean()) if mk.any() else float("nan"),
                    "rev_kl": float(d["rev"][mk].mean()) if mk.any() else float("nan"),
                    "fwd_kl": float(d["fwd"][mk].mean()) if mk.any() else float("nan"),
                })
        # cổng G-A1 đọc trên tập on-policy (chính là phân phối OPERA giám sát)
        rv = per_cand[f"top{k}::{s}"]["rev"]
        a, b = rv[masks["S-T+"]], rv[masks["S+T+"]]
        lo, hi = boot_ratio(a, b, rng)
        ratio = float(a.mean() / b.mean()) if len(a) and len(b) and b.mean() > 0 else float("nan")
        gate_a1.append({"teacher": t, "student": s, "n_S-T+": int(len(a)), "n_S+T+": int(len(b)),
                        "rev_kl_S-T+": float(a.mean()) if len(a) else float("nan"),
                        "rev_kl_S+T+": float(b.mean()) if len(b) else float("nan"),
                        "ratio": ratio, "ci_lo": lo, "ci_hi": hi,
                        "pass_1.5x": bool(ratio >= 1.5)})
        print(f"[a0-1] {t.split('/')[-1]} <- {s.split('/')[-1]}: "
              f"revKL(S-T+)={a.mean():.4f} (n={len(a)}) / revKL(S+T+)={b.mean():.4f} "
              f"(n={len(b)}) = {ratio:.3f}x  CI[{lo:.2f},{hi:.2f}]", flush=True)

    pd.DataFrame(slice_rows).to_csv(os.path.join(args.out, "a0_slices.csv"), index=False)
    df_a1 = pd.DataFrame(gate_a1)
    df_a1.to_csv(os.path.join(args.out, "a0_gate_a1.csv"), index=False)

    # =================== A0-2: khối lượng trên false positive ===================
    # q của một doc d khi CHÈN vào candidate set gốc của model judge:
    #   q(d) = exp(sim(d)/τ) / ( Σ_{c ∈ top-k của judge} exp(sim(c)/τ) + exp(sim(d)/τ) )
    # Trừ max theo hàng cho ổn định số học. top-k của judge có sim cao nhất nên
    # max luôn nằm trong đó -> dùng chung một hằng số trừ cho cả hai vế.
    def inserted_mass(judge, promoter, n_top=10):
        """Trả về (mass, sim_raw, margin, mass_promoter) cho mọi (query, doc) mà
        doc ∈ top-n_top của promoter nhưng ∉ top-k của judge."""
        own = sims[(judge, f"top{k}::{judge}")]              # (nq, k) sim của judge trên top-k mình
        tau_j = taus[judge]
        mx = own.max(1, keepdims=True)
        Z = np.exp((own - mx) / tau_j).sum(1)                # (nq,)
        cut = own[:, -1]                                     # sim của doc hạng k của judge
        s_on_p = sims[(judge, f"top{k}::{promoter}")][:, :n_top]   # judge chấm top-n của promoter
        p_on_p = sims[(promoter, f"top{k}::{promoter}")][:, :n_top]  # promoter tự chấm
        tau_p = taus[promoter]
        own_p = sims[(promoter, f"top{k}::{promoter}")]
        mx_p = own_p.max(1, keepdims=True)
        Zp = np.exp((own_p - mx_p) / tau_p).sum(1)

        judge_set = [set(topk[judge][i, :k]) for i in range(nq)]
        pid = topk[promoter][:, :n_top]
        out_m, out_s, out_mg, out_mp, out_q = [], [], [], [], []
        for i in range(nq):
            js = judge_set[i]
            for j in range(n_top):
                if pid[i, j] in js:
                    continue
                e = np.exp((s_on_p[i, j] - mx[i, 0]) / tau_j)
                out_m.append(e / (Z[i] + e))
                out_s.append(s_on_p[i, j])
                out_mg.append(s_on_p[i, j] - cut[i])
                ep = np.exp((p_on_p[i, j] - mx_p[i, 0]) / tau_p)
                out_mp.append(ep / Zp[i])
                out_q.append(i)
        return (np.array(out_m), np.array(out_s), np.array(out_mg),
                np.array(out_mp), np.array(out_q))

    half_uniform = 1.0 / (2 * k)
    fp_rows = []
    gate_a2 = []
    for t, s in pairs:
        for direction, judge, promoter in (("student_FP (judge=teacher)", t, s),
                                           ("teacher_promote (judge=student)", s, t)):
            m_, sr, mg, mp, qi = inserted_mass(judge, promoter)
            row = {
                "teacher": t, "student": s, "direction": direction,
                "judge": judge, "promoter": promoter,
                "n_docs": int(len(m_)),
                "n_queries_with_any": int(len(np.unique(qi))),
                "docs_per_query": float(len(m_) / nq),
                "q_judge_median": q(m_, 50), "q_judge_mean": float(m_.mean()) if len(m_) else float("nan"),
                "q_judge_p25": q(m_, 25), "q_judge_p75": q(m_, 75), "q_judge_p90": q(m_, 90),
                "frac_below_half_uniform": float((m_ < half_uniform).mean()) if len(m_) else float("nan"),
                "frac_below_uniform": float((m_ < 1.0 / k).mean()) if len(m_) else float("nan"),
                "q_promoter_median": q(mp, 50),
                "mass_ratio_promoter_over_judge": float(np.median(mp) / np.median(m_))
                if len(m_) and np.median(m_) > 0 else float("nan"),
                "sim_judge_median": q(sr, 50),
                "margin_vs_judge_rank50_median": q(mg, 50),
                "margin_p90": q(mg, 90),
                "frac_above_judge_rank50": float((mg > 0).mean()) if len(mg) else float("nan"),
            }
            fp_rows.append(row)
            if direction.startswith("student_FP"):
                gate_a2.append({"teacher": t, "student": s,
                                "q_T_median": row["q_judge_median"],
                                "half_uniform": half_uniform,
                                "frac_below_half_uniform": row["frac_below_half_uniform"],
                                "n_docs": row["n_docs"],
                                "pass_median_lt_half_uniform":
                                    bool(row["q_judge_median"] < half_uniform)})
                print(f"[a0-2] {t.split('/')[-1]} judges FP of {s.split('/')[-1]}: "
                      f"n={row['n_docs']} median q_T={row['q_judge_median']:.5f} "
                      f"(half-uniform={half_uniform:.5f}) "
                      f"frac<half={row['frac_below_half_uniform']:.3f} "
                      f"student gives them {row['q_promoter_median']:.5f}", flush=True)

    df_fp = pd.DataFrame(fp_rows)
    df_fp.to_csv(os.path.join(args.out, "a0_falsepos.csv"), index=False)
    df_a2 = pd.DataFrame(gate_a2)
    df_a2.to_csv(os.path.join(args.out, "a0_gate_a2.csv"), index=False)

    # =================== A0-3: phổ bão hoà ===================
    LEVELS = [("random", "random"), ("inbatch(gold+rand)", "inbatch-off"),
              ("__teacher__", "top-of::teacher"), ("__student__", "top-of::student")]
    spec_rows = []
    for t, s in pairs:
        for key, label in LEVELS:
            cn = (f"top{k}::{t}" if key == "__teacher__" else
                  f"top{k}::{s}" if key == "__student__" else key)
            pt = softmax_np(sims[(t, cn)], taus[t])
            ps = softmax_np(sims[(s, cn)], taus[s])
            tv = 0.5 * np.abs(pt - ps).sum(1)
            spec_rows.append({
                "teacher": t, "student": s, "level": label, "cand_set": cn,
                "tv_mean": float(tv.mean()),
                "rev_kl": float(kl_rows(ps, pt).mean()),
                "fwd_kl": float(kl_rows(pt, ps).mean()),
                "agree_rate_tv0.1": float((tv < 0.1).mean()),
                "sim_spread_teacher": float(sims[(t, cn)].std(1).mean()),
                "sim_spread_student": float(sims[(s, cn)].std(1).mean()),
            })
    df_spec = pd.DataFrame(spec_rows)
    df_spec.to_csv(os.path.join(args.out, "a0_spectrum.csv"), index=False)

    # =================== cổng quyết định ===================
    n_a1 = int(df_a1["pass_1.5x"].sum())
    n_a2 = int(df_a2["pass_median_lt_half_uniform"].sum())
    g_a1 = n_a1 >= 5
    g_a2 = n_a2 >= 5
    if g_a1 and g_a2:
        branch = ("MAIN — nhánh chính còn sống, Phase 2 là thí nghiệm quyết định")
    elif g_a1 or g_a2:
        branch = ("PARALLEL — Phase 2 chạy song song nhánh chính và nhánh PIVOT")
    else:
        branch = ("PIVOT — chuyển hẳn sang saturation-aware candidate scheduling "
                  "trước khi tốn GPU train")

    gates = {
        "config": {"N": int(N), "n_queries": nq, "k": k,
                   "entropy_frac": args.entropy_frac,
                   "tau": {m: taus[m] for m in models},
                   "pairs": [[t, s] for t, s in pairs]},
        "G-A1": {
            "criterion": "revKL trên (S-,T+) >= 1.5x revKL trên (S+,T+), on-policy, >=5/6 cặp",
            "n_pass": n_a1, "n_pairs": len(pairs),
            "ratios": {f"{t}|{s}": r for t, s, r in
                       zip(df_a1.teacher, df_a1.student, df_a1.ratio)},
            "passed": bool(g_a1),
        },
        "G-A2": {
            "criterion": f"median q_T trên FP của student < 1/(2k) = {half_uniform}",
            "n_pass": n_a2, "n_pairs": len(pairs),
            "medians": {f"{t}|{s}": v for t, s, v in
                        zip(df_a2.teacher, df_a2.student, df_a2.q_T_median)},
            "passed": bool(g_a2),
        },
        "branch": branch,
    }
    with open(os.path.join(args.out, "a0_gates.json"), "w") as f:
        json.dump(gates, f, indent=2)

    print("\n================ A0 GATES ================")
    print(json.dumps(gates, indent=2))

    # =================== hình ===================
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        order = ["random", "inbatch-off", "top-of::teacher", "top-of::student"]
        fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
        for j, (col, name) in enumerate([("tv_mean", "mean TV(q_T, q_S)"),
                                         ("rev_kl", "reverse KL(q_S ‖ q_T)"),
                                         ("agree_rate_tv0.1", "% query đồng ý (TV<0.1)")]):
            g = df_spec.groupby("level")[col]
            mu = [g.mean()[o] for o in order]
            sd = [g.std()[o] for o in order]
            ax[j].errorbar(range(4), mu, yerr=sd, marker="o", lw=2, capsize=4,
                           color="#c0392b")
            ax[j].set_xticks(range(4))
            ax[j].set_xticklabels(["random\n(diagnostic)", "inbatch\n(gold+rand)",
                                   "top-50 của\nteacher (hard)", "top-50 của\nstudent (on-policy)"],
                                  fontsize=8)
            ax[j].set_ylabel(name)
            ax[j].grid(alpha=.3)
            if col == "rev_kl":
                ax[j].set_yscale("log")
        ax[1].set_title("Phổ bão hoà theo độ khó candidate (trung bình 6 cặp T–S, ±sd)")
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "figure_a0_spectrum.png"), dpi=150)

        fig2, ax2 = plt.subplots(1, 3, figsize=(15, 4.2))
        d1 = pd.DataFrame(slice_rows)
        d1 = d1[d1.cand_type == "on-policy"]
        gorder = ["S+T+", "S-T+", "S+T-", "S-T-"]
        w = 0.13
        for i, (t, s) in enumerate(pairs):
            sub = d1[(d1.teacher == t) & (d1.student == s)].set_index("group")
            lbl = f"{t.split('/')[-1][:14]}←{s.split('/')[-1][:12]}"
            for j, col in enumerate(["rev_kl", "overlap50", "tv_mean"]):
                ax2[j].bar(np.arange(4) + i * w, [sub.loc[g, col] for g in gorder],
                           width=w, label=lbl if j == 0 else None)
        for j, name in enumerate(["reverse KL (on-policy)", "overlap@50", "TV (on-policy)"]):
            ax2[j].set_xticks(np.arange(4) + w * 2.5)
            ax2[j].set_xticklabels(gorder)
            ax2[j].set_ylabel(name)
            ax2[j].grid(alpha=.3, axis="y")
        ax2[0].legend(fontsize=6)
        ax2[1].set_title("A0-1: lát cắt theo (student gold@10, teacher gold@10)")
        fig2.tight_layout()
        fig2.savefig(os.path.join(args.out, "figure_a0_slices.png"), dpi=150)
        print("[a0] figures written")
    except Exception as e:  # noqa: BLE001
        print(f"[a0] plot skipped: {e}")


if __name__ == "__main__":
    main()
