"""V16-A: repeated-probe transport decomposition for fixed source OPD updates."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from opera.v12.config import V12Config, H1_EARLY_STEP, H1_LATE_STEP, H1_MID_STEP
from opera.v12.data import load_corpus_texts, load_partition
from opera.v12.engine import (
    eval_scores,
    opd_loss,
    pack_slates,
    train_scores,
)
from opera.v12.hypothesis import _load_student_at_ckpt
from opera.v12.index import load_index
from opera.v12.routability import boundary_utility, rho_cross
from opera.v12.teacher_cache import make_teacher
from opera.v12.train import load_taus
from opera.v12.virtual_optim import (
    apply_params_,
    functional_step_from_live,
    restore_params_,
)
from opera.v16.config import V16Config


def _as_v12(cfg: V16Config) -> V12Config:
    return V12Config(
        root=str(cfg.v12_root_path),
        teacher=cfg.teacher,
        student=cfg.student,
        pair_name=cfg.pair_name,
        k=cfg.k,
        n=cfg.n,
        batch_queries=cfg.batch_queries,
        split_a=cfg.split_a,
        split_b=cfg.batch_queries - cfg.split_a,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        grad_clip=cfg.grad_clip,
        max_seq_length=cfg.max_seq_length,
        teacher_max_length=cfg.teacher_max_length,
        seed=cfg.seed,
        arm="vanilla",
        encode_batch=cfg.encode_batch,
        teacher_batch=cfg.teacher_batch,
        index_device=cfg.index_device,
        compute_device=cfg.device,
        method_tag="v16_reuse",
        fake_teacher=cfg.fake_teacher,
        tau_r=cfg.tau_r,
    )


def _ckpt_path(v12: V12Config, step: int) -> Path | None:
    if step <= 0:
        return None
    p = v12.root_path / "runs" / "vanilla_s13" / "ckpt" / f"step_{step:06d}"
    return p if p.exists() else None


def _virtual_params(student, opt, source, tau_s, tau_t, grad_clip):
    params = [p for p in student.model.parameters() if p.requires_grad]
    opt.zero_grad(set_to_none=True)
    loss = opd_loss(train_scores(student, source), source, tau_s, tau_t)
    loss.backward()
    for p in params:
        if p.grad is None:
            p.grad = torch.zeros_like(p.data)
    virt = functional_step_from_live(params, opt, clip_norm=grad_clip)
    opt.zero_grad(set_to_none=True)
    l0 = float(opd_loss(eval_scores(student, source), source, tau_s, tau_t).item())
    return virt, params, l0


def _one_way_icc(mu: np.ndarray, sigma2: np.ndarray, m: int) -> dict:
    """Random-effects one-way ANOVA ICC for balanced M probes per source."""
    n = len(mu)
    if n < 3 or m < 2:
        return {"var_a": float("nan"), "var_e": float("nan"), "icc": float("nan")}
    grand = float(np.mean(mu))
    ssb = float(m * np.sum((mu - grand) ** 2))
    # SSW from per-source variances: (M-1) * sigma2_i
    ssw = float(np.sum((m - 1) * sigma2))
    dfb, dfw = n - 1, n * (m - 1)
    msb, msw = ssb / dfb, ssw / max(dfw, 1)
    var_e = max(0.0, msw)
    var_a = max(0.0, (msb - msw) / m)
    icc = var_a / (var_a + var_e) if (var_a + var_e) > 0 else float("nan")
    return {
        "var_a": var_a,
        "var_e": var_e,
        "icc": icc,
        "msb": msb,
        "msw": msw,
        "n_sources": n,
        "m_probes": m,
    }


def run_ckpt(
    cfg: V16Config,
    v12: V12Config,
    step: int,
    n_sources: int,
    m_probes: int,
    tag: str,
) -> tuple[Path, Path, dict]:
    ckpt = _ckpt_path(v12, step)
    student, opt, loaded = _load_student_at_ckpt(v12, ckpt)
    assert int(loaded) == step or (step == 0 and int(loaded) == 0)
    tau_t, tau_s = load_taus(v12)
    index = load_index(v12)
    corpus = load_corpus_texts(v12)
    teacher = make_teacher(v12, fake=v12.fake_teacher)
    qids, qtexts = load_partition(v12, "hypothesis_confirm")
    # Dedicated RNG stream so V16 does not collide with V12 H1 episode seeds.
    rng = np.random.default_rng(cfg.seed + 16000 + step)

    pair_rows = []
    src_rows = []
    probe_bs = cfg.batch_queries - cfg.split_a  # 32

    for i in range(n_sources):
        src_idx = rng.choice(len(qids), size=cfg.split_a, replace=False)
        pack_a = pack_slates(
            v12, student, index, corpus, teacher,
            [qids[int(j)] for j in src_idx],
            [qtexts[int(j)] for j in src_idx],
        )
        # Pre-pack M probes at θ (u0)
        probes = []
        for j in range(m_probes):
            pr_idx = rng.choice(len(qids), size=probe_bs, replace=False)
            pack_b = pack_slates(
                v12, student, index, corpus, teacher,
                [qids[int(k)] for k in pr_idx],
                [qtexts[int(k)] for k in pr_idx],
            )
            u0 = boundary_utility(
                pack_b.slate.student_scores0.to(next(student.model.parameters()).device),
                pack_b.slate.inversions,
                cfg.tau_r,
            )
            probes.append((pack_b, u0))

        virt, params, l0 = _virtual_params(
            student, opt, pack_a, tau_s, tau_t, cfg.grad_clip,
        )
        backup = apply_params_(params, virt)
        rhos = []
        try:
            s_src = eval_scores(student, pack_a)
            l1 = float(opd_loss(s_src, pack_a, tau_s, tau_t).item())
            delta_l = l0 - l1
            for j, (pack_b, u0) in enumerate(probes):
                s_prb = eval_scores(student, pack_b)
                u1 = boundary_utility(s_prb, pack_b.slate.inversions, cfg.tau_r)
                rho = rho_cross(u1, u0)
                rhos.append(rho)
                pair_rows.append({
                    "tag": tag,
                    "ckpt_step": step,
                    "source_i": i,
                    "probe_j": j,
                    "rho": rho,
                    "delta_l_local": delta_l,
                    "local_success": int(delta_l > 1e-8),
                })
        finally:
            restore_params_(params, backup)
            opt.zero_grad(set_to_none=True)

        rhos_a = np.asarray(rhos, dtype=np.float64)
        finite = np.isfinite(rhos_a)
        if finite.sum() < 2:
            mu = sigma = pi = float("nan")
            sigma2 = float("nan")
        else:
            r = rhos_a[finite]
            mu = float(r.mean())
            sigma2 = float(r.var(ddof=1)) if len(r) > 1 else 0.0
            sigma = float(np.sqrt(sigma2))
            pi = float((r < 0).mean())
        src_rows.append({
            "tag": tag,
            "ckpt_step": step,
            "source_i": i,
            "mu": mu,
            "sigma": sigma,
            "sigma2": sigma2,
            "pi": pi,
            "n_probes_finite": int(finite.sum()),
            "delta_l_local": float(pair_rows[-1]["delta_l_local"]) if pair_rows else float("nan"),
            "local_success": int(pair_rows[-1]["local_success"]) if pair_rows else 0,
        })
        if (i + 1) % 4 == 0:
            print(
                f"[v16-diagnose] {tag} src {i+1}/{n_sources} "
                f"mu={mu:.5g} sigma={sigma:.5g} pi={pi:.3f}",
                flush=True,
            )

    teacher.close()
    out_dir = cfg.runs_dir / "stage_a_transport"
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs_p = out_dir / f"{tag}_pairs.csv"
    src_p = out_dir / f"{tag}_sources.csv"
    pd.DataFrame(pair_rows).to_csv(pairs_p, index=False)
    sdf = pd.DataFrame(src_rows)
    sdf.to_csv(src_p, index=False)

    ok = sdf[np.isfinite(sdf["mu"]) & (sdf["local_success"] == 1)].copy()
    icc = _one_way_icc(
        ok["mu"].to_numpy(dtype=float),
        ok["sigma2"].to_numpy(dtype=float),
        m_probes,
    )
    # Single-probe H1-style rate from first probe only (j=0) among local successes
    pdf = pd.DataFrame(pair_rows)
    first = pdf[(pdf["probe_j"] == 0) & (pdf["local_success"] == 1)]
    p_neg_one = float((first["rho"] < 0).mean()) if len(first) else float("nan")

    summary = {
        "track": "exploratory",
        "stage": "V16-A",
        "label": "v16a_transport_variance_decomposition",
        "tag": tag,
        "ckpt_step": step,
        "n_sources": n_sources,
        "m_probes": m_probes,
        "n_local_success_sources": int(len(ok)),
        "mean_mu": float(ok["mu"].mean()) if len(ok) else None,
        "frac_mu_neg": float((ok["mu"] < 0).mean()) if len(ok) else None,
        "mean_pi": float(ok["pi"].mean()) if len(ok) else None,
        "mean_sigma": float(ok["sigma"].mean()) if len(ok) else None,
        "p_neg_single_probe_j0": p_neg_one,
        "icc": icc,
        "reading_guide": {
            "outcome1_intrinsic_harm": "frac_mu_neg meaningful and ICC high",
            "outcome2_hetero_positive": "frac_mu_neg~0, mean_mu>0, mean_pi~0.22, ICC low",
            "outcome3_risk": "mean_mu>0 but high sigma heterogeneity",
        },
        "note": (
            "No method. Tests whether harm is a stable property of source updates "
            "vs A–B interaction. V15 Q-OPD remains locked."
        ),
        "prior": {
            "V12_H1": "PASS",
            "V13": "NOT_SUPPORTED",
            "V14": "NULL",
            "V15": "NOT_SUPPORTED",
        },
    }
    sum_path = cfg.reports_dir / f"stage_a_{tag}_summary.json"
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[v16-diagnose] wrote {pairs_p} {src_p}", flush=True)
    print(f"[v16-diagnose] {json.dumps(summary)}", flush=True)
    return pairs_p, src_p, summary


def run_stage_a(
    cfg: V16Config,
    *,
    smoke: bool = False,
    steps: list[int] | None = None,
) -> list[dict]:
    cfg.ensure_dirs()
    v12 = _as_v12(cfg)
    if smoke:
        steps = [H1_MID_STEP]
        n_s, m_p = 32, 16
        tag_prefix = "smoke_mid"
    else:
        steps = steps or [0, H1_EARLY_STEP, H1_MID_STEP, H1_LATE_STEP]
        n_s, m_p = cfg.n_sources, cfg.m_probes
        tag_prefix = "full"

    outs = []
    for step in steps:
        tag = f"{tag_prefix}_step{step:06d}"
        _, _, summary = run_ckpt(cfg, v12, step, n_s, m_p, tag)
        outs.append(summary)
    return outs
