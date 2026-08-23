"""V15-A: source-null component of OPD updates vs observed H1 rho.

Prediction: rho < 0  ==>  h_null < 0.
Exploratory only — no confirmatory gate. Does not train Q-OPD.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from opera.v12.config import V12Config
from opera.v12.data import load_corpus_texts, load_partition
from opera.v12.engine import pack_slates
from opera.v12.hypothesis import _load_student_at_ckpt, default_h1_ckpts
from opera.v12.index import load_index
from opera.v12.teacher_cache import make_teacher
from opera.v12.train import load_taus
from opera.v15.config import V15Config
from opera.v15.quotient import decompose_null


def _as_v12(cfg: V15Config) -> V12Config:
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
        method_tag="v15_reuse",
        fake_teacher=cfg.fake_teacher,
        tau_r=cfg.tau_r,
    )


def find_h1_csvs(v12_root: Path) -> list[Path]:
    h1 = v12_root / "runs" / "h1"
    return sorted(h1.glob("*.csv")) if h1.is_dir() else []


def _resolve_ckpt(v12: V12Config, step: int):
    for t, p in default_h1_ckpts(v12):
        if t == "theta0" and step == 0:
            return None
        if p is not None and f"{step:06d}" in p.name:
            return p
    vanilla = v12.root_path / "runs" / "vanilla_s13" / "ckpt" / f"step_{step:06d}"
    return vanilla if step > 0 and vanilla.exists() else None


def diagnose_csv(cfg: V15Config, h1_csv: Path, max_episodes: int | None = None) -> Path:
    cfg.ensure_dirs()
    v12 = _as_v12(cfg)
    df = pd.read_csv(h1_csv)
    if max_episodes is not None:
        df = df.iloc[:max_episodes].copy()
    tag = Path(h1_csv).stem
    step = int(df["ckpt_step"].iloc[0]) if len(df) else 0
    ckpt = _resolve_ckpt(v12, step)
    student, opt, loaded = _load_student_at_ckpt(v12, ckpt)
    assert int(loaded) == step or (step == 0 and int(loaded) == 0)

    tau_t, tau_s = load_taus(v12)
    index = load_index(v12)
    corpus = load_corpus_texts(v12)
    teacher = make_teacher(v12, fake=v12.fake_teacher)
    qids, qtexts = load_partition(v12, "hypothesis_confirm")
    rng = np.random.default_rng(v12.seed + step)

    rows = []
    for ep in range(len(df)):
        idx = rng.choice(len(qids), size=v12.batch_queries, replace=False)
        a = idx[: v12.split_a]
        b = idx[v12.split_a:]
        pack_a = pack_slates(
            v12, student, index, corpus, teacher,
            [qids[i] for i in a], [qtexts[i] for i in a],
        )
        pack_b = pack_slates(
            v12, student, index, corpus, teacher,
            [qids[i] for i in b], [qtexts[i] for i in b],
        )
        dec = decompose_null(
            student, opt, pack_a, pack_b,
            tau_s=tau_s, tau_t=tau_t, tau_r=cfg.tau_r,
            grad_clip=cfg.grad_clip,
            lambda_dual=cfg.lambda_dual,
            cg_iters=cfg.cg_iters,
        )
        h1 = df.iloc[ep]
        rows.append({
            "label": "v15a_source_null_diagnostic",
            "h1_tag": tag,
            "episode": int(h1["episode"]),
            "ckpt_step": step,
            "rho_ab": float(h1["rho_ab"]),
            "delta_l_local": float(h1["delta_l_local"]),
            "local_success": int(h1.get("local_success", 1)),
            "eta_null": dec.eta_null,
            "h_null": dec.h_null,
            "chi_null": dec.chi_null,
            "opd_norm": dec.opd_norm,
            "eff_norm": dec.eff_norm,
            "null_norm": dec.null_norm,
            "recon_rel_err": dec.recon_rel_err,
            "dual_cg_iters": dec.dual_cg_iters,
            "delta_norm": dec.delta_norm,
            "source_du_opd": dec.source_du_opd,
            "source_du_eff": dec.source_du_eff,
            "source_du_null": dec.source_du_null,
        })
        if (ep + 1) % 5 == 0:
            print(
                f"[v15-diagnose] {tag} ep {ep+1}/{len(df)} "
                f"eta={dec.eta_null:.3f} h_null={dec.h_null:.5g} "
                f"rho={h1['rho_ab']} recon={dec.recon_rel_err:.3g}",
                flush=True,
            )

    teacher.close()
    out_dir = cfg.runs_dir / "stage_a_null"
    out_dir.mkdir(parents=True, exist_ok=True)
    outp = out_dir / f"{tag}_null.csv"
    pd.DataFrame(rows).to_csv(outp, index=False)

    ok = pd.DataFrame(rows)
    neg = ok["rho_ab"] < 0
    pos = ok["rho_ab"] > 0
    summary = {
        "track": "exploratory",
        "stage": "V15-A",
        "label": "v15a_source_null_diagnostic",
        "method_candidate": "Q-OPD",
        "source_h1_csv": str(h1_csv),
        "n": len(ok),
        "prediction": "rho<0 ==> h_null<0",
        "mean_h_null_rho_neg": float(ok.loc[neg, "h_null"].mean()) if neg.any() else None,
        "mean_h_null_rho_pos": float(ok.loc[pos, "h_null"].mean()) if pos.any() else None,
        "frac_h_null_neg_given_rho_neg": float((ok.loc[neg, "h_null"] < 0).mean()) if neg.any() else None,
        "frac_h_null_neg_given_rho_pos": float((ok.loc[pos, "h_null"] < 0).mean()) if pos.any() else None,
        "spearman_h_null_rho": float(ok[["h_null", "rho_ab"]].corr(method="spearman").iloc[0, 1])
        if len(ok) >= 10 else None,
        "mean_eta_null_rho_neg": float(ok.loc[neg, "eta_null"].mean()) if neg.any() else None,
        "mean_eta_null_rho_pos": float(ok.loc[pos, "eta_null"].mean()) if pos.any() else None,
        "mean_source_du_null": float(ok["source_du_null"].mean()),
        "mean_recon_rel_err": float(ok["recon_rel_err"].mean()),
        "note": (
            "Not a training run. If h_null fails to track rho, stop this mechanism. "
            "V13 SCT / V14 realizability remain unsupported/null."
        ),
        "prior_nulls": {"V13_SCT": "NOT_SUPPORTED", "V14_R_param": "NULL"},
        "v12_lock": {"h1": "PASS", "h2": "INCONCLUSIVE", "csr_unlocked": False},
    }
    sum_path = cfg.reports_dir / f"stage_a_{tag}_summary.json"
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[v15-diagnose] wrote {outp}", flush=True)
    print(f"[v15-diagnose] {json.dumps(summary)}", flush=True)
    return outp


def run_stage_a(cfg: V15Config, max_episodes: int | None = None) -> list[Path]:
    csvs = find_h1_csvs(cfg.v12_root_path)
    if not csvs:
        raise FileNotFoundError(f"No H1 CSVs under {cfg.v12_root_path / 'runs' / 'h1'}")
    return [diagnose_csv(cfg, p, max_episodes=max_episodes) for p in csvs]
