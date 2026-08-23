"""H1/H2 collection, teacher-headroom gate, and temperature calibration.

Qrels are used only after a virtual update has been constructed, and only
for H2/headroom scientific evaluation — never inside the OPD loss.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from opera.v12._opera_code import ensure_opera_code
from opera.v12.config import (
    ENTROPY_FRAC,
    H1_EARLY_STEP,
    H1_EPISODES_PER_CKPT,
    H1_HARM_FAIL_UCB,
    H1_HARM_LCB_MIN,
    H1_LATE_STEP,
    H1_LOCAL_SUCCESS_EPS,
    H1_MID_STEP,
    H1_SMOKE_EPISODES,
    H1_SPEARMAN_FAIL_LCB,
    H1_SPEARMAN_PASS_UCB,
    H2_R2_PASS_LCB,
    HEADROOM_K,
    HEADROOM_LCB_MIN,
    V12Config,
)
from opera.v12.data import load_eval_qrels, load_corpus_texts, load_partition
from opera.v12.engine import (
    eval_scores,
    opd_loss,
    pack_slates,
    retrieve_rows,
    slate_diagnostics,
    virtual_branch,
)
from opera.v12.evaluate import binary_ndcg
from opera.v12.index import load_index
from opera.v12.routability import pair_corrections, prop4_resolved, reverse_crossings
from opera.v12.student import make_student
from opera.v12.teacher_cache import make_teacher
from opera.v12.train import load_checkpoint, load_taus
from opera.v12.virtual_optim import make_adamw

ensure_opera_code()
from a0 import calibrate_tau  # noqa: E402


def _bootstrap_mean(x, rng, n=2000):
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if len(x) < 5:
        return float("nan"), float("nan"), float("nan")
    ms = np.empty(n)
    for i in range(n):
        ms[i] = x[rng.integers(0, len(x), len(x))].mean()
    return float(ms.mean()), float(np.percentile(ms, 2.5)), float(np.percentile(ms, 97.5))


def _spearman(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if len(x) < 5:
        return float("nan")
    rx = pd.Series(x).rank().to_numpy()
    ry = pd.Series(y).rank().to_numpy()
    return float(np.corrcoef(rx, ry)[0, 1])


def run_calibrate(cfg: V12Config, held: int = 500) -> dict:
    cfg.ensure_dirs()
    student = make_student(cfg)
    index = load_index(cfg)
    corpus = load_corpus_texts(cfg)
    teacher = make_teacher(cfg, fake=cfg.fake_teacher)
    qids, qtexts = load_partition(cfg, "design")
    n = min(held, len(qids))
    pack = pack_slates(cfg, student, index, corpus, teacher, qids[:n], qtexts[:n])
    hstar = ENTROPY_FRAC * math.log(cfg.k)
    tau_t = float(calibrate_tau(pack.slate.teacher_logits.cpu().numpy(), hstar))
    tau_s = float(calibrate_tau(pack.slate.student_scores0.cpu().numpy(), hstar))
    out = {
        "tau_t": tau_t, "tau_s": tau_s, "h_star": hstar, "entropy_frac": ENTROPY_FRAC,
        "k": cfg.k, "n_held": n, "pair_name": cfg.pair_name,
        "teacher": cfg.teacher, "student": cfg.student,
        "partition": "design", "fake_teacher": cfg.fake_teacher,
    }
    path = cfg.data_dir / f"tau_{cfg.pair_name}.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    teacher.close()
    print(f"[v12-calibrate] tau_t={tau_t:.6f} tau_s={tau_s:.6f} -> {path}", flush=True)
    if cfg.fake_teacher:
        print("[v12-calibrate] WARNING: fake teacher taus are not protocol-valid", flush=True)
    return out


def run_headroom(cfg: V12Config) -> dict:
    """Stage 1: student Top-200 vs teacher rerank of that 200, design qrels."""
    cfg.ensure_dirs()
    student = make_student(cfg)
    index = load_index(cfg)
    corpus = load_corpus_texts(cfg)
    teacher = make_teacher(cfg, fake=cfg.fake_teacher)
    qrels = load_eval_qrels(cfg)
    qids, qtexts = load_partition(cfg, "design")
    labeled = [(q, t) for q, t in zip(qids, qtexts) if q in qrels and qrels[q]]
    if len(labeled) < 50:
        raise SystemExit("design partition has too few labeled queries for headroom")
    qids = [q for q, _ in labeled]
    qtexts = [t for _, t in labeled]
    doc2row = {d: i for i, d in enumerate(index.ids)}
    stu, tea = [], []
    bs = 8
    for s in range(0, len(qids), bs):
        qt, qid = qtexts[s:s + bs], qids[s:s + bs]
        _, scores, rows = retrieve_rows(student, index, qt, HEADROOM_K)
        doc_ids = [[index.ids[int(j)] for j in r] for r in rows]
        doc_texts = corpus.gather(rows)
        tlog = teacher.score_slates(qid, qt, doc_ids, doc_texts)
        for i, q in enumerate(qid):
            gold = {doc2row[d] for d in qrels[q] if d in doc2row}
            ranked_s = rows[i].tolist()
            ranked_t = rows[i][np.argsort(-tlog[i])].tolist()
            stu.append(binary_ndcg(ranked_s, gold, 10))
            tea.append(binary_ndcg(ranked_t, gold, 10))
        print(f"[v12-headroom] {min(s+bs, len(qids))}/{len(qids)}", flush=True)
    stu, tea = np.array(stu), np.array(tea)
    delta = tea - stu
    rng = np.random.default_rng(cfg.seed)
    mean, lo, hi = _bootstrap_mean(delta, rng)
    verdict = "PASS" if lo > HEADROOM_LCB_MIN else ("FAIL" if hi <= 0 else "GRAY")
    out = {
        "n_queries": len(stu),
        "student_ndcg10": float(stu.mean()),
        "teacher_ndcg10": float(tea.mean()),
        "delta_mean": mean, "delta_lcb": lo, "delta_ucb": hi,
        "verdict": verdict, "threshold_lcb": HEADROOM_LCB_MIN,
        "pair_name": cfg.pair_name, "fake_teacher": cfg.fake_teacher,
    }
    path = cfg.run_dir.parent / f"headroom_{cfg.pair_name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    teacher.close()
    print(f"[v12-headroom] {verdict} delta_ndcg10={mean:.4f} [{lo:.4f},{hi:.4f}]", flush=True)
    return out


def _load_student_at_ckpt(cfg: V12Config, ckpt: Path | None):
    student = make_student(cfg)
    opt = make_adamw(student.trainable_parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    step = 0
    if ckpt and ckpt.exists():
        payload = load_checkpoint(ckpt, student, opt)
        step = int(payload["step"])
    return student, opt, step


def collect_h1(cfg: V12Config, ckpt: Path | None, n_episodes: int, tag: str) -> Path:
    tau_t, tau_s = load_taus(cfg)
    student, opt, step = _load_student_at_ckpt(cfg, ckpt)
    index = load_index(cfg)
    corpus = load_corpus_texts(cfg)
    teacher = make_teacher(cfg, fake=cfg.fake_teacher)
    qids, qtexts = load_partition(cfg, "hypothesis_confirm")
    rng = np.random.default_rng(cfg.seed + step)
    rows = []
    for ep in range(n_episodes):
        idx = rng.choice(len(qids), size=cfg.batch_queries, replace=False)
        a = idx[: cfg.split_a]
        b = idx[cfg.split_a:]
        pack_a = pack_slates(cfg, student, index, corpus, teacher,
                             [qids[i] for i in a], [qtexts[i] for i in a])
        pack_b = pack_slates(cfg, student, index, corpus, teacher,
                             [qids[i] for i in b], [qtexts[i] for i in b])
        va = virtual_branch(cfg, student, opt, pack_a, pack_b, tau_s, tau_t)
        vb = virtual_branch(cfg, student, opt, pack_b, pack_a, tau_s, tau_t)
        diag = slate_diagnostics(pack_a, tau_s, tau_t)
        s_after = eval_scores(student, pack_b)  # restored; this is theta_t again
        # crossings must be measured inside the virtual apply; recompute via stored rho only
        rows.append({
            "episode": ep, "ckpt_step": step, "tag": tag,
            "delta_l_local": va["delta_l_local"],
            "rho_ab": va["rho_probe"],
            "rho_ba": vb["rho_probe"],
            "alpha_a": va["alpha_source"],
            "kl": diag["kl_mean"],
            "h_teacher": diag["h_teacher"],
            "h_student": diag["h_student"],
            "margin_teacher": diag["margin_teacher"],
            "margin_student": diag["margin_student"],
            "grad_norm": va["grad_norm"],
            "update_norm": va["update_norm"],
            "n_inversions": diag["n_inversions_mean"],
            "empty_inv_frac": pack_b.slate.empty_inv_frac,
            "local_success": int(va["delta_l_local"] > H1_LOCAL_SUCCESS_EPS),
        })
        if (ep + 1) % 10 == 0:
            print(f"[v12-h1] {tag} ep {ep+1}/{n_episodes} "
                  f"dL={va['delta_l_local']:.5f} rho={va['rho_probe']}", flush=True)
    teacher.close()
    outp = cfg.run_dir.parent / "h1" / f"{tag}.csv"
    outp.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(outp, index=False)
    print(f"[v12-h1] wrote {outp} n={len(rows)}", flush=True)
    return outp


def analyze_h1(paths: list[Path], seed: int = 13) -> dict:
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    ok = df[df["local_success"] == 1]
    rng = np.random.default_rng(seed)
    if len(ok) < 10:
        verdict = "FAIL"
        p_harm = float("nan")
        lo = hi = rs = float("nan")
    else:
        harm = (ok["rho_ab"] < 0).astype(float)
        p_harm, lo, hi = _bootstrap_mean(harm, rng)
        rs = _spearman(ok["delta_l_local"], ok["rho_ab"])
        # bootstrap spearman
        ss = []
        arr_l = ok["delta_l_local"].to_numpy()
        arr_r = ok["rho_ab"].to_numpy()
        for _ in range(1000):
            ii = rng.integers(0, len(ok), len(ok))
            ss.append(_spearman(arr_l[ii], arr_r[ii]))
        rs_lo, rs_hi = float(np.nanpercentile(ss, 2.5)), float(np.nanpercentile(ss, 97.5))
        fail = (hi < H1_HARM_FAIL_UCB) or (rs_lo > H1_SPEARMAN_FAIL_LCB)
        pas = (lo > H1_HARM_LCB_MIN) and (rs_hi < H1_SPEARMAN_PASS_UCB)
        verdict = "FAIL" if fail else ("PASS" if pas else "GRAY")
    out = {
        "n_episodes": int(len(df)),
        "n_local_success": int(len(ok)),
        "p_harm": p_harm if len(ok) >= 10 else float("nan"),
        "p_harm_lcb": lo if len(ok) >= 10 else float("nan"),
        "p_harm_ucb": hi if len(ok) >= 10 else float("nan"),
        "spearman_dL_rho": rs if len(ok) >= 10 else float("nan"),
        "verdict": verdict,
        "rule": "PASS if p_harm LCB>0.05 and Spearman UCB<0.85 among locally successful updates",
    }
    print(f"[v12-h1] {json.dumps(out)}", flush=True)
    return out


def collect_h2(cfg: V12Config, ckpt: Path | None, n_episodes: int, tag: str) -> Path:
    from opera.v12.engine import train_scores
    from opera.v12.routability import boundary_utility, rho_cross
    from opera.v12.virtual_optim import apply_params_, functional_step_from_live, restore_params_

    tau_t, tau_s = load_taus(cfg)
    student, opt, step = _load_student_at_ckpt(cfg, ckpt)
    index = load_index(cfg)
    corpus = load_corpus_texts(cfg)
    teacher = make_teacher(cfg, fake=cfg.fake_teacher)
    qrels = load_eval_qrels(cfg)
    qids, qtexts = load_partition(cfg, "hypothesis_confirm")
    doc2row = {d: i for i, d in enumerate(index.ids)}
    rng = np.random.default_rng(cfg.seed + 1000 + step)
    rows = []
    params = student.trainable_parameters()
    for ep in range(n_episodes):
        idx = rng.choice(len(qids), size=cfg.batch_queries, replace=False)
        a = idx[: cfg.split_a]
        b = idx[cfg.split_a:]
        b_qids = [qids[i] for i in b]
        b_txt = [qtexts[i] for i in b]
        pack_a = pack_slates(cfg, student, index, corpus, teacher,
                             [qids[i] for i in a], [qtexts[i] for i in a])
        pack_b = pack_slates(cfg, student, index, corpus, teacher, b_qids, b_txt)
        _, _, rows0 = retrieve_rows(student, index, b_txt, 10)
        l0 = float(opd_loss(eval_scores(student, pack_a), pack_a, tau_s, tau_t).item())
        u0 = boundary_utility(pack_b.slate.student_scores0.to(params[0].device),
                              pack_b.slate.inversions, cfg.tau_r)
        diag = slate_diagnostics(pack_a, tau_s, tau_t)

        opt.zero_grad(set_to_none=True)
        loss = opd_loss(train_scores(student, pack_a), pack_a, tau_s, tau_t)
        loss.backward()
        raw = [
            p.grad.detach() if p.grad is not None else torch.zeros_like(p.data)
            for p in params
        ]
        grad_norm = float(torch.norm(torch.stack([g.float().norm() for g in raw])).item())
        for p, g in zip(params, raw):
            if p.grad is None:
                p.grad = g
        virt = functional_step_from_live(params, opt, clip_norm=cfg.grad_clip)
        update_norm = float(sum((v - p.data).float().pow(2).sum().item()
                                for p, v in zip(params, virt)) ** 0.5)
        backup = apply_params_(params, virt)
        try:
            s_src = eval_scores(student, pack_a)
            s_prb = eval_scores(student, pack_b)
            l1 = float(opd_loss(s_src, pack_a, tau_s, tau_t).item())
            u1 = boundary_utility(s_prb, pack_b.slate.inversions, cfg.tau_r)
            rho = rho_cross(u1, u0)
            _, _, rows1 = retrieve_rows(student, index, b_txt, 10)
            u_cross = pair_corrections(
                pack_b.slate.student_scores0.to(s_prb.device), s_prb, pack_b.slate.inversions
            )
            rev = reverse_crossings(
                pack_b.slate.student_scores0.to(s_prb.device), s_prb, pack_b.slate.inversions
            )
            resolved = prop4_resolved(s_prb, pack_b.slate.teacher_logits.to(s_prb.device), cfg.n)
            dn, labels = [], []
            for i, q in enumerate(b_qids):
                gold = {doc2row[d] for d in qrels.get(q, []) if d in doc2row}
                if not gold:
                    labels.append("unknown")
                    continue
                dlt = binary_ndcg(rows1[i].tolist(), gold, 10) - binary_ndcg(rows0[i].tolist(), gold, 10)
                dn.append(dlt)
                labels.append("beneficial" if dlt > 0 else ("harmful" if dlt < 0 else "neutral"))
        finally:
            restore_params_(params, backup)
            opt.zero_grad(set_to_none=True)

        rows.append({
            "episode": ep, "ckpt_step": step,
            "delta_l_local": l0 - l1,
            "rho_ab": rho,
            "kl": diag["kl_mean"],
            "h_teacher": diag["h_teacher"],
            "h_student": diag["h_student"],
            "margin_teacher": diag["margin_teacher"],
            "grad_norm": grad_norm,
            "update_norm": update_norm,
            "y_crossing": int(u_cross.sum()),
            "y_reverse": int(rev.sum()),
            "y_resolved": int(resolved.sum()),
            "y_qrel": float(np.mean(dn)) if dn else float("nan"),
            "n_qrel": len(dn),
            "qrel_beneficial": labels.count("beneficial"),
            "qrel_harmful": labels.count("harmful"),
            "qrel_neutral": labels.count("neutral"),
            "qrel_unknown": labels.count("unknown"),
        })
        if (ep + 1) % 10 == 0:
            print(f"[v12-h2] {tag} ep {ep+1}/{n_episodes}", flush=True)
    teacher.close()
    outp = cfg.run_dir.parent / "h2" / f"{tag}.csv"
    outp.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(outp, index=False)
    return outp


def _ols_mse(X, y):
    m = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    X, y = X[m], y[m]
    if len(y) < 10:
        return float("nan")
    Xb = np.concatenate([np.ones((len(X), 1)), X], 1)
    beta, *_ = np.linalg.lstsq(Xb, y, rcond=None)
    pred = Xb @ beta
    return float(np.mean((y - pred) ** 2))


def _heldout_r2_imp(
    df: pd.DataFrame,
    local_cols: list[str],
    ycol: str,
    even: np.ndarray,
    odd: np.ndarray,
) -> tuple[float, float, float, dict]:
    """Fit on even, eval on odd. Local vs local+rho use the *same* row mask
    (finite y, local feats, and rho) so the nested MSE comparison is fair."""
    cols_full = local_cols + ["rho_ab"]
    X_loc_tr = df.loc[even, local_cols].to_numpy(dtype=float)
    X_full_tr = df.loc[even, cols_full].to_numpy(dtype=float)
    y_tr = df.loc[even, ycol].to_numpy(dtype=float)
    X_loc_te = df.loc[odd, local_cols].to_numpy(dtype=float)
    X_full_te = df.loc[odd, cols_full].to_numpy(dtype=float)
    y_te = df.loc[odd, ycol].to_numpy(dtype=float)

    m_tr = np.isfinite(y_tr) & np.all(np.isfinite(X_full_tr), axis=1)
    m_te = np.isfinite(y_te) & np.all(np.isfinite(X_full_te), axis=1)
    meta = {
        "n_train": int(m_tr.sum()),
        "n_test": int(m_te.sum()),
        "n_train_dropped": int((~m_tr).sum()),
        "n_test_dropped": int((~m_te).sum()),
    }
    if m_tr.sum() < 10 or m_te.sum() < 5:
        return float("nan"), float("nan"), float("nan"), meta

    def fit_mse(Xtr, Xte):
        Xb = np.concatenate([np.ones((m_tr.sum(), 1)), Xtr[m_tr]], 1)
        beta, *_ = np.linalg.lstsq(Xb, y_tr[m_tr], rcond=None)
        Xt = np.concatenate([np.ones((m_te.sum(), 1)), Xte[m_te]], 1)
        pred = Xt @ beta
        return float(np.mean((y_te[m_te] - pred) ** 2))

    # X_loc_* is a view of the first local_cols of the finite-checked rows;
    # use the same m_* (which already requires finite rho) for both models.
    mse_loc = fit_mse(X_loc_tr, X_loc_te)
    mse_full = fit_mse(X_full_tr, X_full_te)
    if not (mse_loc > 0 and np.isfinite(mse_loc) and np.isfinite(mse_full)):
        r2 = float("nan")
    else:
        r2 = 1.0 - mse_full / mse_loc
    return mse_loc, mse_full, r2, meta


def _bootstrap_r2_imp(
    df: pd.DataFrame,
    local_cols: list[str],
    ycol: str,
    n_boot: int = 2000,
    seed: int = 13,
) -> tuple[float, float, float]:
    """Episode-level bootstrap of held-out R²_imp. Report-only; does not gate."""
    rng = np.random.default_rng(seed)
    n = len(df)
    if n < 20:
        return float("nan"), float("nan"), float("nan")
    vals = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        sub = df.iloc[idx].reset_index(drop=True)
        even = np.arange(n) % 2 == 0
        odd = ~even
        _, _, r2, _ = _heldout_r2_imp(sub, local_cols, ycol, even, odd)
        vals[i] = r2
    vals = vals[np.isfinite(vals)]
    if len(vals) < 50:
        return float("nan"), float("nan"), float("nan")
    return float(np.mean(vals)), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def analyze_h2(path: Path, bootstrap: int = 2000, seed: int = 13) -> dict:
    """Confirmatory H2 analysis per PREREGISTRATION §8.

    Frozen gate (unchanged by CIs):
      PASS if R²_imp(Y_crossing) > 0.02
      FAIL if R²_imp ≤ 0 on *both* Y_crossing and Y_qrel
      else INCONCLUSIVE (no preregistered GRAY enlargement procedure for H2)
    Bootstrap CIs are report-only.
    """
    df = pd.read_csv(path)
    n = len(df)
    even = np.arange(n) % 2 == 0
    odd = ~even
    local_cols = ["kl", "h_teacher", "h_student", "margin_teacher", "delta_l_local", "update_norm"]

    mse_loc, mse_full, r2, meta_c = _heldout_r2_imp(df, local_cols, "y_crossing", even, odd)
    mse_loc_q, mse_full_q, r2q, meta_q = _heldout_r2_imp(df, local_cols, "y_qrel", even, odd)

    boot_c = _bootstrap_r2_imp(df, local_cols, "y_crossing", n_boot=bootstrap, seed=seed)
    boot_q = _bootstrap_r2_imp(df, local_cols, "y_qrel", n_boot=bootstrap, seed=seed + 1)

    # Strict preregistered trichotomy — no invented 2× PASS bar, no episode fishing.
    if np.isfinite(r2) and r2 > H2_R2_PASS_LCB:
        verdict = "PASS"
    elif (not np.isfinite(r2) or r2 <= 0) and (not np.isfinite(r2q) or r2q <= 0):
        verdict = "FAIL"
    else:
        verdict = "INCONCLUSIVE"

    out = {
        "n": n,
        "mse_local_crossing": mse_loc,
        "mse_rho_crossing": mse_full,
        "r2_improvement_crossing": r2,
        "r2_improvement_crossing_boot_mean": boot_c[0],
        "r2_improvement_crossing_ci95": [boot_c[1], boot_c[2]],
        "r2_improvement_qrel": r2q,
        "r2_improvement_qrel_boot_mean": boot_q[0],
        "r2_improvement_qrel_ci95": [boot_q[1], boot_q[2]],
        "n_train_test_crossing": meta_c,
        "n_train_test_qrel": meta_q,
        "verdict": verdict,
        "gate": {
            "primary": "Y_crossing",
            "pass_threshold": H2_R2_PASS_LCB,
            "fail_rule": "R2_imp <= 0 on both Y_crossing and Y_qrel",
            "gray_procedure": None,
            "note": (
                "No preregistered H2 GRAY enlargement. Crossing miss + qrel success "
                "is INCONCLUSIVE; does not unlock CSR. Bootstrap CIs are report-only."
            ),
        },
        "rule": "PASS if held-out R2_imp(Y_crossing)>0.02; FAIL if both targets <=0; else INCONCLUSIVE",
        "audit": {
            "common_mask_local_vs_rho": True,
            "even_odd_split": "fit even / eval odd by episode index",
            "rho_uses_qrels": False,
            "qrels_enter_as": "y_qrel outcome only (after virtual update)",
        },
    }
    print(f"[v12-h2] {json.dumps(out)}", flush=True)
    return out


def default_h1_ckpts(cfg: V12Config) -> list[tuple[str, Path | None]]:
    root = cfg.run_dir.parent
    vanilla = None
    # look for a vanilla run
    for p in sorted((cfg.root_path / "runs").glob("vanilla_s*/ckpt")):
        vanilla = p
        break
    def ck(step: int) -> Path | None:
        if step == 0:
            return None
        if vanilla is None:
            return None
        c = vanilla / f"step_{step:06d}"
        return c if c.exists() else None
    return [
        ("theta0", None),
        ("early", ck(H1_EARLY_STEP)),
        ("mid", ck(H1_MID_STEP)),
        ("late", ck(H1_LATE_STEP)),
    ]
