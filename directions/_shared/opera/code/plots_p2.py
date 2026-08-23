#!/usr/bin/env python
"""Hình Phase 2 — vẽ từ out_p2/*_metrics.csv, không tính lại gì.

Hình 1 (bắt buộc theo checklist plan mục 5): overlap@50 theo bước train, kèm HAI
đường tham chiếu nằm ngang của Phase 1 — teacher–teacher cùng họ (0.544) và khác
họ (0.427). Ý nghĩa: nếu overlap của student_ckpt leo lên vùng "khác họ" thì phần
thiếu hụt chỉ là mức nền giữa hai model bất kỳ, không còn là "khoảng lệch do
off-policy để lại".

Hình 2: ba mức candidate — thứ nuôi G-P2a′ và G-P2b.
Hình 3: lát cắt lỗi riêng — thứ nuôi G-P2c và G-P2d.
Hình 4: sanity R@10 + kích thước hai nhóm lợi/hại.
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

REF_SAME, REF_CROSS = 0.544, 0.427
# sàn liên-model đo bằng floor_p2.py trên checkpoint plateau của b1_minilm.
# (revKL tới Qwen3-0.6B của một model KHÔNG có quan hệ thầy-trò, trên cùng tập candidate)
FLOOR = {"on_policy": {"same": 0.2730, "cross": 0.5079},
         "hard_off": {"same": 0.2997, "cross": 0.5058}}
NICE = {"b1_minilm": "B1 reverse-KL, hard-neg  (MiniLM) ← RUN MANG CỔNG",
        "b1_bge": "B1 reverse-KL, hard-neg  (bge-small)",
        "b1fwd_minilm": "B1 forward-KL, hard-neg  (MiniLM)",
        "b0_minilm": "B0 random-neg  (MiniLM)"}
COL = {"b1_minilm": "#c0392b", "b1_bge": "#2980b9",
       "b1fwd_minilm": "#e67e22", "b0_minilm": "#7f8c8d"}
STY = {"b1_minilm": "-", "b1_bge": "-", "b1fwd_minilm": "--", "b0_minilm": ":"}


def load(out, tags):
    d = {}
    for t in tags:
        p = os.path.join(out, f"{t}_metrics.csv")
        if os.path.exists(p):
            d[t] = pd.read_csv(p).sort_values("step")
    return d


def floors(ax, which):
    """Hai đường sàn: 'hai model mạnh bất kỳ cách nhau bao xa trên tập candidate này'.
    Không có đường này thì không đọc được phần dư của student là nhiều hay ít."""
    f = FLOOR[which]
    ax.axhline(f["same"], ls="--", c="#27ae60", lw=1.3)
    ax.axhline(f["cross"], ls="--", c="#8e44ad", lw=1.3)
    ax.text(0.01, f["same"], f" sàn CÙNG họ Qwen3-4B ({f['same']:.3f})", va="bottom",
            fontsize=7, c="#27ae60", transform=ax.get_yaxis_transform())
    ax.text(0.01, f["cross"], f" sàn KHÁC họ mpnet ({f['cross']:.3f})", va="bottom",
            fontsize=7, c="#8e44ad", transform=ax.get_yaxis_transform())


def line(ax, d, col, **kw):
    for t, df in d.items():
        ax.plot(df.step, df[col], color=COL.get(t, "k"), ls=STY.get(t, "-"),
                marker="o", ms=3, lw=1.8, label=NICE.get(t, t), **kw)
    ax.grid(alpha=.3)
    ax.set_xlabel("bước train")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/home/tensara/opera/out_p2")
    ap.add_argument("--tags", nargs="+", required=True)
    a = ap.parse_args()
    d = load(a.out, a.tags)
    o = a.out
    # B0 làm R@10 sập 12 điểm và đẩy revKL lên 1.5 -> để chung sẽ nén hết phần
    # thông tin của ba run B1 vào một dải hẹp. B0 chỉ xuất hiện ở hình sanity,
    # nơi chính sự sụp đổ của nó là nội dung.
    db = {t: v for t, v in d.items() if not t.startswith("b0")}

    # ---------------- Hình 1: overlap + 2 đường tham chiếu ----------------
    fig, ax = plt.subplots(figsize=(8, 5))
    line(ax, db, "overlap50_agg")
    ax.axhline(REF_SAME, ls="--", c="#27ae60", lw=1.4)
    ax.axhline(REF_CROSS, ls="--", c="#8e44ad", lw=1.4)
    ax.axhline(0.55, ls="-.", c="k", lw=1.2)
    ax.text(0.01, REF_SAME, " teacher–teacher CÙNG họ (0.544)", va="bottom",
            fontsize=8, c="#27ae60", transform=ax.get_yaxis_transform())
    ax.text(0.01, REF_CROSS, " teacher–teacher KHÁC họ (0.427)", va="bottom",
            fontsize=8, c="#8e44ad", transform=ax.get_yaxis_transform())
    ax.text(0.99, 0.55, "ngưỡng G-P2a = 0.55 ", va="bottom", ha="right",
            fontsize=8, transform=ax.get_yaxis_transform())
    ax.set_ylabel("overlap@50 (student_ckpt ↔ teacher)")
    ax.set_title("Phase 2 — overlap KHÔNG phải proxy cho bất đồng (A0 §2.5);\n"
                 "hình này là sanity check G-P2a, không phải cổng chính", fontsize=10)
    ax.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(os.path.join(o, "figure_p2_overlap.png"), dpi=150)

    # ---------------- Hình 2: revKL ba mức candidate ----------------
    fig2, ax2 = plt.subplots(1, 3, figsize=(15, 4.6))
    line(ax2[0], db, "rev_kl_on_policy")
    floors(ax2[0], "on_policy")
    ax2[0].axhline(0.275, ls="-.", c="k", lw=1.2)
    ax2[0].text(0.99, 0.275, "G-P2a′ ≥ 0.275 ", ha="right", va="bottom", fontsize=8,
                transform=ax2[0].get_yaxis_transform())
    ax2[0].set_ylabel("reverse KL trên top-50 của student_ckpt  (on-policy)")
    line(ax2[1], db, "rev_kl_hard_off")
    floors(ax2[1], "hard_off")
    ax2[1].set_ylabel("reverse KL trên top-50 của teacher  (= chính tập train)")
    line(ax2[2], db, "ratio_on_over_hard")
    ax2[2].axhline(3.0, ls="-.", c="k", lw=1.2)
    ax2[2].text(0.99, 3.0, "G-P2b ≥ 3× ", ha="right", va="bottom", fontsize=8,
                transform=ax2[2].get_yaxis_transform())
    ax2[2].set_ylabel("on-policy / hard-off")
    ax2[2].text(0.03, 0.93, "sau khi trừ sàn cùng-họ: 3.81×\n(MÔ TẢ — G-P2b vẫn TRƯỢT\ntheo ngưỡng thô đã chốt)",
                transform=ax2[2].transAxes, fontsize=7, va="top",
                bbox=dict(fc="#fdf6e3", ec="#b58900", lw=.8))
    ax2[0].legend(fontsize=7.5)
    fig2.suptitle("Phase 2 — bất đồng còn lại sau khi L_off hội tụ: bao nhiêu (G-P2a′) "
                  "và nằm ở đâu (G-P2b)", fontsize=10)
    fig2.tight_layout(rect=[0, 0, 1, 0.93])
    fig2.savefig(os.path.join(o, "figure_p2_revkl.png"), dpi=150)

    # ---------------- Hình 3: lát cắt lỗi riêng ----------------
    fig3, ax3 = plt.subplots(1, 2, figsize=(11, 4.6))
    line(ax3[0], db, "ratio_slice_over_agg")
    ax3[0].axhline(1.0, ls="--", c="k", lw=1)
    ax3[0].set_ylabel("revKL(lát cắt S✗T✓) / revKL(toàn bộ)")
    ax3[0].set_title("G-P2c — bất đồng có dồn về lỗi riêng không?", fontsize=9)
    for t, df in db.items():
        ax3[1].plot(df.step, df["q_T_over_q_S_gold_S-T+"], color=COL.get(t, "k"),
                    ls=STY.get(t, "-"), marker="o", ms=3, lw=1.8, label=NICE.get(t, t))
        ax3[1].fill_between(df.step, df["gate_d_ci_lo"], df["gate_d_ci_hi"],
                            color=COL.get(t, "k"), alpha=.12)
    ax3[1].axhline(2.0, ls="-.", c="k", lw=1.2)
    ax3[1].axhline(1.0, ls="--", c="k", lw=.8)
    ax3[1].text(0.99, 2.0, "G-P2d > 2.0 ", ha="right", va="bottom", fontsize=8,
                transform=ax3[1].get_yaxis_transform())
    ax3[1].set_yscale("log")
    ax3[1].grid(alpha=.3)
    ax3[1].set_xlabel("bước train")
    ax3[1].set_ylabel("q_T(gold) / q_S(gold) trên lát cắt S✗T✓   (CI95 bootstrap)")
    ax3[1].set_title("G-P2d — teacher còn giữ tín hiệu L_off chưa lấy được?", fontsize=9)
    ax3[0].legend(fontsize=7)
    fig3.tight_layout()
    fig3.savefig(os.path.join(o, "figure_p2_slice.png"), dpi=150)

    # ---------------- Hình 4: sanity + lợi/hại ----------------
    fig4, ax4 = plt.subplots(1, 3, figsize=(15, 4.4))
    line(ax4[0], d, "recall10_student")
    r10t = list(d.values())[0]["recall10_teacher"].iloc[0]
    ax4[0].axhline(r10t, ls="--", c="#27ae60", lw=1.4)
    ax4[0].text(0.01, r10t, " teacher", va="bottom", fontsize=8, c="#27ae60",
                transform=ax4[0].get_yaxis_transform())
    ax4[0].set_ylabel("hit-rate@10 trên 5k dev (≥1 gold trong top-10)")
    ax4[0].set_title("sanity plan §2.4: distill phải cải thiện retrieval", fontsize=9)
    for t, df in d.items():
        ax4[1].plot(df.step, df["n_S-T+"], color=COL.get(t, "k"), ls="-",
                    marker="o", ms=3, label=f"{t}: S✗T✓ (lợi)")
        ax4[1].plot(df.step, df["n_S+T-"], color=COL.get(t, "k"), ls=":",
                    marker="s", ms=3, label=f"{t}: S✓T✗ (hại)")
    ax4[1].set_ylabel("số query")
    ax4[1].set_xlabel("bước train")
    ax4[1].grid(alpha=.3)
    ax4[1].set_title("kích thước nhóm lợi vs nhóm hại", fontsize=9)
    ax4[1].legend(fontsize=6)
    line(ax4[2], d, "benefit_harm_ratio")
    ax4[2].axhline(1.0, ls="--", c="k", lw=1)
    ax4[2].set_ylabel("|S✗T✓| / |S✓T✗|")
    ax4[2].set_title("dưới 1.0 = giám sát on-policy hại nhiều hơn lợi", fontsize=9)
    ax4[0].legend(fontsize=7)
    fig4.tight_layout()
    fig4.savefig(os.path.join(o, "figure_p2_sanity.png"), dpi=150)
    print("[plots-p2] ok")


if __name__ == "__main__":
    main()
