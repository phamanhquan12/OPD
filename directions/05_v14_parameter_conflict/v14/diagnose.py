"""V14-A: Shared Parameter Realizability on reconstructed V12 H1 episodes.

Reuses the same seed+ckpt reconstruction as V13-A. Does not alter V12 verdicts.
Does not train SCT. Exploratory only — no confirmatory PASS/FAIL.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from opera.v12.config import V12Config
from opera.v12.data import load_corpus_texts, load_partition
from opera.v12.engine import pack_slates
from opera.v12.hypothesis import _load_student_at_ckpt, default_h1_ckpts
from opera.v12.index import load_index
from opera.v12.teacher_cache import make_teacher
from opera.v13.cone import build_regions
from opera.v13.correction import make_independent_field
from opera.v13.spectrum import spectrum_report
from opera.v14.config import V14Config
from opera.v14.realizability import shared_realizability


def _as_v12(cfg: V14Config) -> V12Config:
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
        method_tag="v14_reuse",
        fake_teacher=cfg.fake_teacher,
    )


def find_h1_csvs(v12_root: Path) -> list[Path]:
    h1 = v12_root / "runs" / "h1"
    if not h1.is_dir():
        return []
    return sorted(h1.glob("*.csv"))


def _resolve_ckpt(v12: V12Config, step: int):
    for t, p in default_h1_ckpts(v12):
        if t == "theta0" and step == 0:
            return None
        if p is not None and f"{step:06d}" in p.name:
            return p
    vanilla = v12.root_path / "runs" / "vanilla_s13" / "ckpt" / f"step_{step:06d}"
    return vanilla if step > 0 and vanilla.exists() else None


def diagnose_csv(
    cfg: V14Config,
    h1_csv: Path,
    max_episodes: int | None = None,
) -> Path:
    cfg.ensure_dirs()
    v12 = _as_v12(cfg)
    df = pd.read_csv(h1_csv)
    if max_episodes is not None:
        df = df.iloc[:max_episodes].copy()
    tag = Path(h1_csv).stem
    step = int(df["ckpt_step"].iloc[0]) if len(df) else 0
    ckpt = _resolve_ckpt(v12, step)
    student, opt, loaded_step = _load_student_at_ckpt(v12, ckpt)
    assert int(loaded_step) == step or (step == 0 and int(loaded_step) == 0)

    index = load_index(v12)
    corpus = load_corpus_texts(v12)
    teacher = make_teacher(v12, fake=v12.fake_teacher)
    qids, qtexts = load_partition(v12, "hypothesis_confirm")
    rng = np.random.default_rng(v12.seed + step)

    rows = []
    for ep in range(len(df)):
        idx = rng.choice(len(qids), size=v12.batch_queries, replace=False)
        a = idx[: v12.split_a]
        pack_a = pack_slates(
            v12, student, index, corpus, teacher,
            [qids[i] for i in a], [qtexts[i] for i in a],
        )
        z = student.encode_queries_eval(pack_a.slate.qtexts)
        regions = build_regions(pack_a.doc_emb, pack_a.slate.teacher_logits, v12.n)
        field = make_independent_field(
            z, regions, cfg.gamma, cfg.lambda_h, max_iters=100, tol=1e-6, lr=0.5,
        )
        spec = spectrum_report(field.delta)
        real = shared_realizability(
            student,
            pack_a.slate.qtexts,
            field.delta,
            lambda_p=cfg.lambda_p,
            cg_iters=cfg.cg_iters,
            param_scope=cfg.param_scope,
        )
        h1 = df.iloc[ep]
        rows.append({
            "label": "v14a_shared_param_realizability",
            "h1_tag": tag,
            "episode": int(h1["episode"]),
            "ckpt_step": step,
            "rho_ab": float(h1["rho_ab"]),
            "delta_l_local": float(h1["delta_l_local"]),
            "local_success": int(h1.get("local_success", 1)),
            "r_param": real.r_param,
            "residual_sq": real.residual_sq,
            "delta_sq": real.delta_sq,
            "cg_iters": real.cg_iters,
            "n_params": real.n_params,
            "param_scope": real.param_scope,
            "effective_rank": spec["effective_rank"],
            "E4": spec["E4"],
            "fro_norm": spec["fro_norm"],
        })
        if (ep + 1) % 5 == 0:
            print(
                f"[v14-diagnose] {tag} ep {ep+1}/{len(df)} "
                f"R_param={real.r_param:.4f} r_eff={spec['effective_rank']:.2f} "
                f"rho={h1['rho_ab']}",
                flush=True,
            )

    teacher.close()
    out_dir = cfg.runs_dir / "stage_a_realizability"
    out_dir.mkdir(parents=True, exist_ok=True)
    outp = out_dir / f"{tag}_realizability.csv"
    pd.DataFrame(rows).to_csv(outp, index=False)

    ok = pd.DataFrame(rows)
    summary = {
        "track": "exploratory",
        "stage": "V14-A",
        "label": "v14a_shared_param_realizability",
        "source_h1_csv": str(h1_csv),
        "n": len(ok),
        "note": (
            "Not a method. Tests whether H1 harm tracks shared parameter "
            "realization residual while output-space r_eff stays flat. "
            "No confirmatory threshold. V13 SCT Stage B remains locked."
        ),
        "mean_R_param_rho_neg": float(ok.loc[ok["rho_ab"] < 0, "r_param"].mean())
        if (ok["rho_ab"] < 0).any() else None,
        "mean_R_param_rho_pos": float(ok.loc[ok["rho_ab"] > 0, "r_param"].mean())
        if (ok["rho_ab"] > 0).any() else None,
        "spearman_R_param_rho": float(
            ok[["r_param", "rho_ab"]].corr(method="spearman").iloc[0, 1]
        ) if len(ok) >= 10 else None,
        "mean_r_eff_rho_neg": float(ok.loc[ok["rho_ab"] < 0, "effective_rank"].mean())
        if (ok["rho_ab"] < 0).any() else None,
        "mean_r_eff_rho_pos": float(ok.loc[ok["rho_ab"] > 0, "effective_rank"].mean())
        if (ok["rho_ab"] > 0).any() else None,
        "v13_lock": {"sct_stage_a": "NOT_SUPPORTED", "stage_b": False},
        "v12_lock": {"h1": "PASS", "h2": "INCONCLUSIVE", "csr_unlocked": False},
    }
    sum_path = cfg.reports_dir / f"stage_a_{tag}_summary.json"
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[v14-diagnose] wrote {outp}", flush=True)
    print(f"[v14-diagnose] {json.dumps(summary)}", flush=True)
    return outp


def run_stage_a(cfg: V14Config, max_episodes: int | None = None) -> list[Path]:
    csvs = find_h1_csvs(cfg.v12_root_path)
    if not csvs:
        raise FileNotFoundError(f"No V12 H1 CSVs under {cfg.v12_root_path / 'runs' / 'h1'}")
    return [diagnose_csv(cfg, p, max_episodes=max_episodes) for p in csvs]
