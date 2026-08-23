#!/usr/bin/env python
"""
OPERA Phase 2 — bộ đo chạy tại MỖI checkpoint (plan §2.2), tách riêng để
train_b1.py gọi inline và để chạy lại được độc lập trên một checkpoint bất kỳ.

Sáu nhóm số, ánh xạ 1-1 với cổng đã predeclare ở plan §2.3:

  overlap50_agg                 -> G-P2a   (sanity check, ngưỡng 0.55)
  rev_kl_on_policy              -> G-P2a′  (≥ 0.275 = 50% × 0.5509 tiên nghiệm)
  rev_kl_on_policy / rev_kl_hard-> G-P2b   (≥ 3×)
  rev_kl_slice / rev_kl_agg     -> G-P2c   (tăng theo bước train)
  q_T_over_q_S_gold trên S-T+   -> G-P2d   (> 2.0, tiên nghiệm 6.39)
  n_S-T+, n_S+T-, gold_in_S50   -> ba số mô tả §2.2 mục 4

Quy ước giữ NGUYÊN từ Phase 1/A0 để số đặt cạnh nhau được:
  - k = 50, H* = 0.5·log k, τ fit trên top-k của CHÍNH model đó, 500 query đầu.
  - τ_T cố định (teacher không đổi); τ_S fit LẠI mỗi checkpoint (plan §2.4).
  - tập `inbatch` sinh từ default_rng(13) ở lần tiêu thụ ĐẦU TIÊN — byte-identical
    với Phase 1 và A0.
  - reverse KL = KL(q_S ‖ q_T), chính là thứ `L_on` tối thiểu hoá.
"""

import numpy as np

from a0 import calibrate_tau, kl_rows, softmax_np, sims_on_sets, topk_gpu

GROUPS = [("S-T+", False, True), ("S+T+", True, True),
          ("S-T-", False, False), ("S+T-", True, False)]


def rank_of_gold(ids, gold_rows, kmax):
    r = np.full(len(gold_rows), kmax, dtype=np.int64)
    for i, g in enumerate(gold_rows):
        if not g:
            continue
        for j in range(kmax):
            if ids[i, j] in g:
                r[i] = j
                break
    return r


def recall_at(ids, gold_rows, k):
    return float(np.mean([bool(g & set(ids[i, :k])) for i, g in enumerate(gold_rows)]))


def boot_ratio_paired(a, b, rng, n=2000):
    """CI 95% cho mean(a)/mean(b) khi a,b đo trên CÙNG tập query (resample cặp)."""
    if len(a) < 5:
        return float("nan"), float("nan")
    idx = rng.integers(0, len(a), (n, len(a)))
    rs = a[idx].mean(1) / np.maximum(b[idx].mean(1), 1e-12)
    return float(np.percentile(rs, 2.5)), float(np.percentile(rs, 97.5))


def boot_ratio_indep(a, b, rng, n=2000):
    if len(a) < 5 or len(b) < 5:
        return float("nan"), float("nan")
    ra = a[rng.integers(0, len(a), (n, len(a)))].mean(1)
    rb = b[rng.integers(0, len(b), (n, len(b)))].mean(1)
    return (float(np.percentile(ra / np.maximum(rb, 1e-12), 2.5)),
            float(np.percentile(ra / np.maximum(rb, 1e-12), 97.5)))


def prepare_teacher(Ct, Qt, gold_rows, k, kmax, device, entropy_frac, held_out, seed):
    """Phần chỉ phụ thuộc teacher — tính MỘT lần, dùng lại cho mọi checkpoint."""
    nq = Qt.shape[0]
    _, topk_t = topk_gpu(Ct, Qt, kmax, device)
    hit10_t = np.array([bool(g & set(topk_t[i, :10])) for i, g in enumerate(gold_rows)])
    rg_t = rank_of_gold(topk_t, gold_rows, kmax)
    tt_own = sims_on_sets(Ct, Qt, topk_t[:, :k], device)
    tau_t = calibrate_tau(tt_own[:held_out], entropy_frac * np.log(k))

    rng = np.random.default_rng(seed)          # thứ tự tiêu thụ = Phase 1 / A0
    N = Ct.shape[0]
    inbatch = rng.integers(0, N, size=(nq, k))
    for i, g in enumerate(gold_rows):
        if g:
            inbatch[i, 0] = min(g)
    gid = np.array([min(g) if g else 0 for g in gold_rows]).reshape(-1, 1)
    return {
        "Ct": Ct, "Qt": Qt,
        "topk_t": topk_t, "hit10_t": hit10_t, "rank_gold_t": rg_t,
        "tt_own": tt_own, "tau_t": tau_t, "inbatch": inbatch, "gid": gid,
        "t_inbatch": sims_on_sets(Ct, Qt, inbatch, device),
        "t_gold": sims_on_sets(Ct, Qt, gid, device).ravel(),
        "recall10_t": recall_at(topk_t, gold_rows, 10),
        "overlap_ref_same_family": 0.544, "overlap_ref_cross_family": 0.427,
    }


def measure(step, tag, Cs, Qs, gold_rows, T, k=50, kmax=200, device="cuda",
            entropy_frac=0.5, held_out=500, seed=13, extra=None):
    """Trả về (row, group_rows). Cs/Qs = embedding của student checkpoint."""
    nq = Qs.shape[0]
    rng = np.random.default_rng(seed + 1)      # rng của bootstrap, tách khỏi rng candidate
    topk_t, tau_t = T["topk_t"], T["tau_t"]

    _, topk_s = topk_gpu(Cs, Qs, kmax, device)
    hit10_s = np.array([bool(g & set(topk_s[i, :10])) for i, g in enumerate(gold_rows)])
    rg_s = rank_of_gold(topk_s, gold_rows, kmax)

    ss_own = sims_on_sets(Cs, Qs, topk_s[:, :k], device)        # student trên tập mình
    ts_on_s = sims_on_sets(T["Ct"], T["Qt"], topk_s[:, :k], device)   # teacher chấm tập student
    st_on_t = sims_on_sets(Cs, Qs, topk_t[:, :k], device)       # student chấm tập teacher
    s_inbatch = sims_on_sets(Cs, Qs, T["inbatch"], device)
    s_gold = sims_on_sets(Cs, Qs, T["gid"], device).ravel()

    tau_s = calibrate_tau(ss_own[:held_out], entropy_frac * np.log(k))

    # ---- reverse KL trên 3 mức candidate ----
    def rev(sim_s, sim_t):
        return kl_rows(softmax_np(sim_s, tau_s), softmax_np(sim_t, tau_t))

    rev_on = rev(ss_own, ts_on_s)              # top-of::student_ckpt  -> G-P2a′
    rev_hard = rev(st_on_t, T["tt_own"])       # top-of::teacher       -> G-P2b
    rev_in = rev(s_inbatch, T["t_inbatch"])
    fwd_on = kl_rows(softmax_np(ts_on_s, tau_t), softmax_np(ss_own, tau_s))

    ov = np.array([len(set(topk_t[i, :k]) & set(topk_s[i, :k])) / k for i in range(nq)])

    # ---- q chèn của gold vào candidate set riêng của mỗi model ----
    # Bản LEGACY (giữ nguyên để so xuyên phase với A0/Phase 2): công thức chèn
    # e/(Z+e) giả định gold chưa nằm trong top-k. Khi gold ĐÃ thuộc top-k (đúng
    # điều kiện chọn mẫu của G-P2d) thì gold bị đếm 2 lần ở mẫu số -> q bị nén
    # thành q/(1+q), lệch BẢO THỦ cho tỉ số q_T/q_S. Bản _corr sửa lại: gold đã
    # trong tập thì q = e/Z. Cổng vẫn đọc cột legacy (predeclare); cột _corr đi
    # kèm cho paper. Phát hiện 05/08/2026, ghi trong plan §"BẢN CHỐT" mục Số mô tả.
    def inserted_gold(own, sim_g, tau, in_set=None):
        mx = own.max(1, keepdims=True)
        Z = np.exp((own - mx) / tau).sum(1)
        e = np.exp((sim_g - mx[:, 0]) / tau)
        q_add = e / (Z + e)
        if in_set is None:
            return q_add
        return np.where(in_set, e / np.maximum(Z, 1e-12), q_add)

    qg_s = inserted_gold(ss_own, s_gold, tau_s)
    qg_t = inserted_gold(T["tt_own"], T["t_gold"], tau_t)
    gold_in_s = rg_s < k
    qg_s_c = inserted_gold(ss_own, s_gold, tau_s, gold_in_s)
    qg_t_c = inserted_gold(T["tt_own"], T["t_gold"], tau_t, T["rank_gold_t"] < k)

    masks = {g: (hit10_s == sh) & (T["hit10_t"] == th) for g, sh, th in GROUPS}
    m_err = masks["S-T+"]
    both = m_err & gold_in_s

    r_c = float(rev_on[m_err].mean() / rev_on.mean()) if m_err.any() else float("nan")
    c_lo, c_hi = boot_ratio_indep(rev_on[m_err], rev_on, rng)
    r_d = (float(qg_t[both].mean() / qg_s[both].mean())
           if both.any() and qg_s[both].mean() > 0 else float("nan"))
    d_lo, d_hi = boot_ratio_paired(qg_t[both], qg_s[both], rng)

    row = {
        "tag": tag, "step": int(step), "tau_s": float(tau_s), "tau_t": float(tau_t),
        # --- cổng ---
        "overlap50_agg": float(ov.mean()),                        # G-P2a
        "rev_kl_on_policy": float(rev_on.mean()),                 # G-P2a′
        "rev_kl_hard_off": float(rev_hard.mean()),                # G-P2b (mẫu số)
        "ratio_on_over_hard": float(rev_on.mean() / rev_hard.mean()),
        "rev_kl_slice_S-T+": float(rev_on[m_err].mean()) if m_err.any() else float("nan"),
        "ratio_slice_over_agg": r_c, "ratio_slice_ci_lo": c_lo,   # G-P2c
        "ratio_slice_ci_hi": c_hi,
        "q_T_over_q_S_gold_S-T+": r_d, "gate_d_ci_lo": d_lo,      # G-P2d
        "gate_d_ci_hi": d_hi,
        "n_gate_d": int(both.sum()),
        "q_T_over_q_S_gold_S-T+_corr": (float(qg_t_c[both].mean() / qg_s_c[both].mean())
                                        if both.any() and qg_s_c[both].mean() > 0
                                        else float("nan")),
        # --- ba số mô tả §2.2 mục 4 ---
        "n_S-T+": int(masks["S-T+"].sum()), "n_S+T-": int(masks["S+T-"].sum()),
        "benefit_harm_ratio": (float(masks["S-T+"].sum() / max(masks["S+T-"].sum(), 1))),
        "gold_in_student_top50_on_S-T+": (float(gold_in_s[m_err].mean())
                                          if m_err.any() else float("nan")),
        "rev_kl_inbatch_agg": float(rev_in.mean()),
        "rev_kl_inbatch_S-T+": float(rev_in[m_err].mean()) if m_err.any() else float("nan"),
        "rev_kl_inbatch_S+T+": float(rev_in[masks["S+T+"]].mean()),
        # --- sanity ---
        "recall10_student": recall_at(topk_s, gold_rows, 10),
        "recall50_student": recall_at(topk_s, gold_rows, 50),
        "recall10_teacher": T["recall10_t"],
        "fwd_kl_on_policy": float(fwd_on.mean()),
        "q_S_gold_S-T+": float(qg_s[both].mean()) if both.any() else float("nan"),
        "q_T_gold_S-T+": float(qg_t[both].mean()) if both.any() else float("nan"),
        "gold_rank_student_p50_S-T+": (float(np.percentile(rg_s[m_err], 50))
                                       if m_err.any() else float("nan")),
    }
    if extra:
        row.update(extra)

    group_rows = []
    for g, _, _ in GROUPS:
        mk = masks[g]
        gb = mk & gold_in_s
        group_rows.append({
            "tag": tag, "step": int(step), "group": g, "n": int(mk.sum()),
            "frac_queries": float(mk.mean()),
            "overlap50": float(ov[mk].mean()) if mk.any() else float("nan"),
            "rev_kl_on_policy": float(rev_on[mk].mean()) if mk.any() else float("nan"),
            "rev_kl_hard_off": float(rev_hard[mk].mean()) if mk.any() else float("nan"),
            "rev_kl_inbatch": float(rev_in[mk].mean()) if mk.any() else float("nan"),
            "gold_in_student_top50": float(gold_in_s[mk].mean()) if mk.any() else float("nan"),
            "n_gold_in_student_top50": int(gb.sum()),
            "q_S_gold": float(qg_s[gb].mean()) if gb.any() else float("nan"),
            "q_T_gold": float(qg_t[gb].mean()) if gb.any() else float("nan"),
            "q_T_over_q_S_gold": (float(qg_t[gb].mean() / qg_s[gb].mean())
                                  if gb.any() and qg_s[gb].mean() > 0 else float("nan")),
            "q_T_over_q_S_gold_corr": (float(qg_t_c[gb].mean() / qg_s_c[gb].mean())
                                       if gb.any() and qg_s_c[gb].mean() > 0
                                       else float("nan")),
        })
    return row, group_rows


def fmt(row):
    return (f"[measure] {row['tag']} step={row['step']:>6}  "
            f"R@10={row['recall10_student']:.4f}  ov={row['overlap50_agg']:.4f}  "
            f"revKL_on={row['rev_kl_on_policy']:.4f}  revKL_hard={row['rev_kl_hard_off']:.4f}  "
            f"on/hard={row['ratio_on_over_hard']:.2f}x  "
            f"qT/qS(gold|S-T+)={row['q_T_over_q_S_gold_S-T+']:.2f} "
            f"(n={row['n_gate_d']})  slice/agg={row['ratio_slice_over_agg']:.2f}  "
            f"tau_s={row['tau_s']:.5f}")
