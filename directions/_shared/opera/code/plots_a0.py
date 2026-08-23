#!/usr/bin/env python
"""Vẽ lại hình A0 từ CSV đã có (không tính lại gì).

Sửa hai lỗi trình bày của bản hình a0.py sinh ra:
  1. Trục phổ bão hoà: bỏ `random` khỏi trục. Nó KHÔNG phải một mức độ khó —
     TV cao của nó là artifact calibration (τ fit trên top-k có sim trải hẹp,
     áp lên tập random trải rộng => softmax nhọn giả tạo). Để nó trên trục
     tạo hình chữ V đọc ngược ý. Ghi giá trị của nó thành chú thích.
  2. Nhãn legend bị cắt làm Qwen3-0.6B và Qwen3-4B trông giống hệt nhau.
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SHORT = {
    "Qwen/Qwen3-Embedding-0.6B": "Qwen3-0.6B",
    "Qwen/Qwen3-Embedding-4B": "Qwen3-4B",
    "sentence-transformers/all-mpnet-base-v2": "mpnet-base",
    "sentence-transformers/all-MiniLM-L6-v2": "MiniLM-L6",
    "BAAI/bge-small-en-v1.5": "bge-small",
}
sn = lambda m: SHORT.get(m, m.split("/")[-1])  # noqa: E731


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/home/tensara/opera/out_a0")
    args = ap.parse_args()
    o = args.out

    spec = pd.read_csv(os.path.join(o, "a0_spectrum.csv"))
    sl = pd.read_csv(os.path.join(o, "a0_slices.csv"))
    act = pd.read_csv(os.path.join(o, "a0b_actionable.csv"))

    # ---------------- Figure A0-3: phổ bão hoà, 3 mức ----------------
    order = ["inbatch-off", "top-of::teacher", "top-of::student"]
    xlab = ["in-batch\n(gold + 49 random)", "top-50 của teacher\n(hard negative mined)",
            "top-50 của student\n(on-policy)"]
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.4))
    panels = [("tv_mean", "mean TV(q_T, q_S)", False),
              ("rev_kl", "reverse KL(q_S ‖ q_T)", True),
              ("agree_rate_tv0.1", "tỉ lệ query đồng ý (TV < 0.1)", False)]
    for j, (col, name, logy) in enumerate(panels):
        for _, g in spec.groupby(["teacher", "student"]):
            gi = g.set_index("level")
            ax[j].plot(range(3), [gi.loc[l, col] for l in order],
                       color="#bdc3c7", lw=1, marker="o", ms=3, zorder=1)
        mu = [spec[spec.level == l][col].mean() for l in order]
        ax[j].plot(range(3), mu, color="#c0392b", lw=2.5, marker="o", ms=8, zorder=3,
                   label="trung bình 6 cặp T–S")
        for i, v in enumerate(mu):
            ax[j].annotate(f"{v:.3g}", (i, v), textcoords="offset points",
                           xytext=(0, 11), ha="center", fontsize=9, color="#c0392b")
        rnd = spec[spec.level == "random"][col].mean()
        ax[j].axhline(rnd, ls=":", c="#7f8c8d", lw=1.2)
        ax[j].text(2.02, rnd, f" random={rnd:.3g}\n (artifact τ, xem chú thích)",
                   fontsize=6.5, va="center", color="#7f8c8d")
        ax[j].set_xticks(range(3))
        ax[j].set_xticklabels(xlab, fontsize=8)
        ax[j].set_ylabel(name)
        ax[j].grid(alpha=.3)
        if logy:
            ax[j].set_yscale("log")
    ax[0].legend(fontsize=7, loc="upper left")
    fig.suptitle("A0-3 — Phổ bão hoà: bất đồng teacher–student theo độ khó của candidate set "
                 "(N=500k, 5k query, k=50, τ hiệu chỉnh H*=0.5·log k)", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(o, "figure_a0_spectrum.png"), dpi=150)

    # ---------------- Figure A0-1: lát cắt ----------------
    d1 = sl[sl.cand_type == "on-policy"]
    pairs = list(dict.fromkeys(zip(d1.teacher, d1.student)))
    gorder = ["S+T+", "S-T+", "S-T-", "S+T-"]
    gname = ["S✓T✓\ncả hai bắt gold", "S✗T✓\nLỖI RIÊNG student",
             "S✗T✗\nkhó dùng chung", "S✓T✗\nlỗi riêng teacher"]
    fig2, ax2 = plt.subplots(1, 3, figsize=(15, 4.6))
    w = 0.13
    cmap = plt.get_cmap("tab10")
    for i, (t, s) in enumerate(pairs):
        sub = d1[(d1.teacher == t) & (d1.student == s)].set_index("group")
        ac = act[(act.teacher == t) & (act.student == s)].set_index("group")
        for j, col, src in ((0, "rev_kl", sub), (1, "overlap50", sub),
                            (2, "q_T_over_q_S_gold", ac)):
            ax2[j].bar(np.arange(4) + i * w, [src.loc[g, col] for g in gorder],
                       width=w, color=cmap(i),
                       label=f"{sn(t)} ← {sn(s)}" if j == 0 else None)
    ns = [int(d1[d1.group == g].n.mean()) for g in gorder]
    for j, name in enumerate(["reverse KL(q_S ‖ q_T) trên top-50 của student",
                              "overlap@50 (teacher vs student)",
                              "q_T(gold) / q_S(gold)  — hướng của tín hiệu"]):
        ax2[j].set_xticks(np.arange(4) + w * 2.5)
        ax2[j].set_xticklabels([f"{n}\nn≈{k}" for n, k in zip(gname, ns)], fontsize=7.5)
        ax2[j].set_ylabel(name, fontsize=9)
        ax2[j].grid(alpha=.3, axis="y")
    ax2[2].axhline(1.0, ls="--", c="k", lw=1)
    ax2[2].set_yscale("log")
    ax2[2].text(0.02, 1.06, "teacher đúng hơn student ↑", transform=ax2[2].transAxes,
                fontsize=7)
    ax2[0].legend(fontsize=7)
    fig2.suptitle("A0-1 — Lát cắt theo (student bắt gold@10?, teacher bắt gold@10?). "
                  "Bất đồng dồn vào đúng nhóm lỗi riêng của student, và ở đó teacher chỉ đúng chỗ.",
                  fontsize=10)
    fig2.tight_layout(rect=[0, 0, 1, 0.93])
    fig2.savefig(os.path.join(o, "figure_a0_slices.png"), dpi=150)

    # ---------------- Figure A0-2: khối lượng ----------------
    fig3, ax3 = plt.subplots(1, 2, figsize=(11, 4.4))
    for i, (t, s) in enumerate(pairs):
        ac = act[(act.teacher == t) & (act.student == s)].set_index("group")
        ax3[0].bar(np.arange(4) + i * w,
                   [ac.loc[g, "student_mass_outside_teacher_top50"] for g in gorder],
                   width=w, color=cmap(i), label=f"{sn(t)} ← {sn(s)}")
        ax3[1].bar(np.arange(4) + i * w,
                   [ac.loc[g, "gold_in_student_top50"] for g in gorder],
                   width=w, color=cmap(i))
    for j, name in enumerate(["khối lượng q_S đặt lên doc teacher LOẠI khỏi top-50\n"
                              "(= lượng mass L_on phải dịch chuyển)",
                              "tỉ lệ query có gold nằm trong top-50 của student\n"
                              "(= L_on có với tới gold được không)"]):
        ax3[j].set_xticks(np.arange(4) + w * 2.5)
        ax3[j].set_xticklabels(gname, fontsize=7.5)
        ax3[j].set_ylabel(name, fontsize=8.5)
        ax3[j].grid(alpha=.3, axis="y")
    ax3[0].legend(fontsize=7)
    fig3.suptitle("A0-2 — Tín hiệu on-policy có ĐỦ LỚN và có VỚI TỚI được không", fontsize=10)
    fig3.tight_layout(rect=[0, 0, 1, 0.93])
    fig3.savefig(os.path.join(o, "figure_a0_mass.png"), dpi=150)
    print("[plots] ok")


if __name__ == "__main__":
    main()
