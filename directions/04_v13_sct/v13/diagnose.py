"""Stage A: reconstruct V12 H1 episode geometry and diagnose correction spectra.

H1 CSVs store ρ / ΔL but not qids or candidates. We regenerate source batches
with the same RNG (seed + ckpt_step) and checkpoints, then compute independent
ΔZ spectral stats. Label: v13_reconstruct_v12_h1_geometry — NOT a V12 H1 rerun.
V12 H1 verdict remains unchanged.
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
from opera.v13.config import V13Config
from opera.v13.correction import make_independent_field
from opera.v13.spectrum import spectrum_report


def _as_v12(cfg: V13Config) -> V12Config:
    """Borrow frozen V12 data/index/teacher paths."""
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
        method_tag="v13_reuse",
        fake_teacher=cfg.fake_teacher,
    )


def find_h1_csvs(v12_root: Path) -> list[Path]:
    h1 = v12_root / "runs" / "h1"
    if not h1.is_dir():
        return []
    return sorted(h1.glob("*.csv"))


def reconstruct_and_diagnose(
    cfg: V13Config,
    h1_csv: Path,
    max_episodes: int | None = None,
) -> Path:
    """For each H1 row, rebuild source slate A and compute independent spectrum."""
    cfg.ensure_dirs()
    v12 = _as_v12(cfg)
    df = pd.read_csv(h1_csv)
    if max_episodes is not None:
        df = df.iloc[:max_episodes].copy()

    tag = Path(h1_csv).stem
    # ckpt_step constant per file in V12 collect
    step = int(df["ckpt_step"].iloc[0]) if len(df) else 0
    ckpt = None
    for t, p in default_h1_ckpts(v12):
        if t == "theta0" and step == 0:
            ckpt = None
            break
        if p is not None and f"{step:06d}" in p.name:
            ckpt = p
            break
    else:
        # fallback: vanilla path
        vanilla = v12.root_path / "runs" / "vanilla_s13" / "ckpt" / f"step_{step:06d}"
        ckpt = vanilla if step > 0 and vanilla.exists() else None

    student, opt, loaded_step = _load_student_at_ckpt(v12, ckpt)
    assert int(loaded_step) == step or (step == 0 and loaded_step == 0), (
        f"ckpt step mismatch csv={step} loaded={loaded_step}"
    )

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
            z, regions, cfg.gamma, cfg.lambda_h,
            max_iters=cfg.solver_max_iters, tol=cfg.solver_tol, lr=cfg.solver_lr,
        )
        spec = spectrum_report(field.delta)
        h1 = df.iloc[ep]
        rows.append({
            "label": "v13_reconstruct_v12_h1_geometry",
            "h1_tag": tag,
            "episode": int(h1["episode"]),
            "ckpt_step": step,
            "rho_ab": float(h1["rho_ab"]),
            "delta_l_local": float(h1["delta_l_local"]),
            "local_success": int(h1.get("local_success", 1)),
            "rho_sign": int(np.sign(float(h1["rho_ab"]))),
            "ranking_residual_before": field.ranking_residual_before,
            "ranking_residual_after": field.ranking_residual_after,
            **spec,
        })
        if (ep + 1) % 10 == 0:
            print(
                f"[v13-diagnose] {tag} ep {ep+1}/{len(df)} "
                f"r_eff={spec['effective_rank']:.3f} rho={h1['rho_ab']}",
                flush=True,
            )

    teacher.close()
    out_dir = cfg.runs_dir / "stage_a_spectrum"
    out_dir.mkdir(parents=True, exist_ok=True)
    outp = out_dir / f"{tag}_spectrum.csv"
    pd.DataFrame(rows).to_csv(outp, index=False)

    # exploratory summary — no confirmatory PASS/FAIL
    ok = pd.DataFrame(rows)
    summary = {
        "track": "exploratory",
        "stage": "V13-A",
        "label": "v13_reconstruct_v12_h1_geometry",
        "source_h1_csv": str(h1_csv),
        "n": len(ok),
        "note": (
            "Not a V12 H1 rerun. V12 H1 verdict unchanged (PASS). "
            "No confirmatory threshold. Method discovery only."
        ),
        "mean_r_eff_rho_neg": float(ok.loc[ok["rho_ab"] < 0, "effective_rank"].mean())
        if (ok["rho_ab"] < 0).any() else None,
        "mean_r_eff_rho_pos": float(ok.loc[ok["rho_ab"] > 0, "effective_rank"].mean())
        if (ok["rho_ab"] > 0).any() else None,
        "mean_E4_rho_neg": float(ok.loc[ok["rho_ab"] < 0, "E4"].mean())
        if (ok["rho_ab"] < 0).any() else None,
        "mean_E4_rho_pos": float(ok.loc[ok["rho_ab"] > 0, "E4"].mean())
        if (ok["rho_ab"] > 0).any() else None,
        "v12_lock": {
            "h1": "PASS",
            "h2": "INCONCLUSIVE",
            "csr_unlocked": False,
            "status_file": "colab_logs/_v12_h2_confirmatory_status.json",
        },
    }
    sum_path = cfg.reports_dir / f"stage_a_{tag}_summary.json"
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[v13-diagnose] wrote {outp}", flush=True)
    print(f"[v13-diagnose] {json.dumps(summary)}", flush=True)
    return outp


def run_stage_a(cfg: V13Config, max_episodes: int | None = None) -> list[Path]:
    csvs = find_h1_csvs(cfg.v12_root_path)
    if not csvs:
        raise FileNotFoundError(
            f"No V12 H1 CSVs under {cfg.v12_root_path / 'runs' / 'h1'}. "
            "Copy/preserve V12 runs; do not recollect as a new H1 verdict."
        )
    return [reconstruct_and_diagnose(cfg, p, max_episodes=max_episodes) for p in csvs]
