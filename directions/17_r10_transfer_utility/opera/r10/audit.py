"""R10 audit: can a relational critic predict cross-query transfer utility?"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from opera.r10.collect import (
    FEATURE_NAMES,
    as_v12,
    collect_ckpt,
    concat_pairs,
    flatten_pairs,
    save_pairs,
    split_utility_queries,
)
from opera.r10.config import (
    AUROC_GO,
    DELTA_VS_BASELINE,
    DELTA_VS_SOURCE,
    R10Config,
    SPEARMAN_GO,
    SPEARMAN_MARGINAL,
)
from opera.r10.critic import (
    apply_std,
    best_scalar,
    eval_predictor,
    fit_gaussian_mlp,
    pair_mask,
    predict_gaussian,
    rel_design,
    ridge_predict,
    scalar_baseline_table,
    src_design,
    standardize_fit,
)
from opera.v12.data import load_partition


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    return x


def _verdict(rel_sp: float, src_sp: float, base_sp: float, rel_auroc: float) -> str:
    if not np.isfinite(rel_sp):
        return "KILL"
    beat_base = np.isfinite(base_sp) and (rel_sp >= base_sp + DELTA_VS_BASELINE)
    beat_src = (not np.isfinite(src_sp)) or (rel_sp >= src_sp + DELTA_VS_SOURCE)
    if rel_sp >= SPEARMAN_GO and beat_base and beat_src and (not np.isfinite(rel_auroc) or rel_auroc >= AUROC_GO):
        return "GO"
    if rel_sp >= SPEARMAN_MARGINAL and (beat_base or rel_sp > (base_sp if np.isfinite(base_sp) else 0.0)):
        return "MARGINAL"
    return "KILL"


def _inner_val_mask(pairs: dict, m_tr: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Hold out 20% of *training sources* for critic early-stopping."""
    src_ids = pairs["src_i"][m_tr]
    uniq = np.unique(src_ids)
    rng = np.random.default_rng(seed + 7)
    uniq = rng.permutation(uniq)
    n_val = max(1, int(round(0.2 * len(uniq))))
    val_src = set(int(s) for s in uniq[:n_val].tolist())
    is_val = np.array([int(s) in val_src for s in src_ids], dtype=bool)
    idx = np.flatnonzero(m_tr)
    fit = np.zeros(m_tr.shape[0], dtype=bool)
    val = np.zeros(m_tr.shape[0], dtype=bool)
    fit[idx[~is_val]] = True
    val[idx[is_val]] = True
    return fit, val


def _fit_eval_split(
    pairs: dict,
    m_tr: np.ndarray,
    m_te: np.ndarray,
    *,
    cfg: R10Config,
    device: torch.device,
    tag: str,
) -> dict:
    y_tr = pairs["rho"][m_tr]
    y_te = pairs["rho"][m_te]
    baselines = scalar_baseline_table(pairs, m_te, FEATURE_NAMES)
    local_keys = set(FEATURE_NAMES) | {"delta_l", "local_du", "ckpt_norm"}
    local_only = {k: v for k, v in baselines.items() if k in local_keys}
    base_name, base_sp = best_scalar(local_only)

    F_tr, F_te = pairs["F_src"][m_tr], pairs["F_src"][m_te]
    ridge_f = ridge_predict(F_tr, y_tr, F_te, ridge=1.0)
    ridge_f_pack = eval_predictor(y_te, ridge_f)

    m_fit, m_val = _inner_val_mask(pairs, m_tr, cfg.seed)
    # fall back if val empty
    if m_val.sum() < 16 or m_fit.sum() < 32:
        m_fit, m_val = m_tr, m_tr

    Xsrc_all = src_design(pairs["z_src"], pairs["F_src"], pairs["ckpt_norm"])
    Xrel_all = rel_design(pairs["z_src"], pairs["z_prb"], pairs["F_src"], pairs["ckpt_norm"])

    def _run(X_all: np.ndarray, name: str) -> dict:
        mu_s, sd_s = standardize_fit(X_all[m_fit])
        Xtr = apply_std(X_all[m_fit], mu_s, sd_s)
        Xva = apply_std(X_all[m_val], mu_s, sd_s)
        Xte = apply_std(X_all[m_te], mu_s, sd_s)
        model, last = fit_gaussian_mlp(
            Xtr, pairs["rho"][m_fit], Xva, pairs["rho"][m_val],
            hidden=cfg.mlp_hidden, steps=cfg.mlp_steps, lr=cfg.mlp_lr,
            seed=cfg.seed, device=device,
        )
        mu, lv = predict_gaussian(model, Xte, device)
        pack = eval_predictor(y_te, mu, lv)
        pack["fit"] = last
        pack["name"] = name
        return pack

    src_pack = _run(Xsrc_all, "source_only")
    rel_pack = _run(Xrel_all, "relational")

    rel_sp = float(rel_pack.get("spearman", float("nan")))
    src_sp = float(src_pack.get("spearman", float("nan")))
    rel_auroc = float(rel_pack.get("auroc", float("nan")))
    verdict = _verdict(rel_sp, src_sp, base_sp, rel_auroc)
    return {
        "tag": tag,
        "n_train": int(m_tr.sum()),
        "n_test": int(m_te.sum()),
        "n_train_finite": int(np.isfinite(y_tr).sum()),
        "n_test_finite": int(np.isfinite(y_te).sum()),
        "harm_rate_test": float(np.mean(y_te < 0)) if y_te.size else float("nan"),
        "rho_mean_test": float(np.nanmean(y_te)) if y_te.size else float("nan"),
        "rho_std_test": float(np.nanstd(y_te)) if y_te.size else float("nan"),
        "baselines": baselines,
        "best_scalar": {"name": base_name, "spearman_abs": base_sp},
        "dot_z": baselines.get("dot_z"),
        "ridge_source_F": ridge_f_pack,
        "source_only": src_pack,
        "relational": rel_pack,
        "delta_rel_minus_source": rel_sp - src_sp if np.isfinite(rel_sp) and np.isfinite(src_sp) else float("nan"),
        "delta_rel_minus_best_scalar": rel_sp - base_sp if np.isfinite(rel_sp) and np.isfinite(base_sp) else float("nan"),
        "verdict": verdict,
    }


def run_audit(cfg: R10Config) -> dict:
    cfg.ensure_dirs()
    v12 = as_v12(cfg)
    qids, qtexts = load_partition(v12, "hypothesis_confirm")
    split = split_utility_queries(qids, qtexts, cfg)
    split_path = cfg.reports_dir / "r10_query_split.json"
    split_path.write_text(json.dumps(_jsonable({
        k: v for k, v in split.items()
        if not k.endswith("_texts")
    }), indent=2), encoding="utf-8")
    print(
        f"[r10] split src {split['n_src_train']}/{split['n_src_test']} "
        f"probe {split['n_probe_train']}/{split['n_probe_test']} "
        f"partition={split['partition']} k={cfg.k}",
        flush=True,
    )

    parts = []
    ckpt_stats = []
    for step in cfg.ckpts():
        print(f"[r10] collecting ckpt={step}", flush=True)
        blob = collect_ckpt(cfg, v12, step, split)
        rho = blob["rho"]
        finite = np.isfinite(rho)
        ckpt_stats.append({
            "ckpt_step": step,
            "n_pairs": int(rho.size),
            "n_finite": int(finite.sum()),
            "harm_rate": float(np.mean(rho[finite] < 0)) if finite.any() else float("nan"),
            "rho_mean": float(np.mean(rho[finite])) if finite.any() else float("nan"),
            "local_success_rate": float(np.mean(blob["local_success"])),
            "mean_delta_l": float(np.nanmean(blob["delta_l"])),
        })
        parts.append(flatten_pairs(blob, split))

    pairs = concat_pairs(parts)
    tag = "smoke" if cfg.smoke else "full"
    npz_path = cfg.runs_dir / f"r10_pairs_{tag}.npz"
    save_pairs(npz_path, pairs, split, FEATURE_NAMES)
    print(f"[r10] saved {npz_path} n={pairs['rho'].shape[0]}", flush=True)

    device = torch.device(cfg.device if torch.cuda.is_available() and cfg.device.startswith("cuda") else "cpu")
    m_tr = pair_mask(pairs, "train", "train")
    m_te = pair_mask(pairs, "test", "test")
    pooled = _fit_eval_split(pairs, m_tr, m_te, cfg=cfg, device=device, tag="pooled_query_disjoint")

    future = None
    ckpts = tuple(int(s) for s in cfg.ckpts())
    if len(ckpts) >= 2:
        past, last = ckpts[:-1], (ckpts[-1],)
        m_tr_f = pair_mask(pairs, "train", "train", past)
        m_te_f = pair_mask(pairs, "test", "test", last)
        if m_tr_f.sum() >= 32 and m_te_f.sum() >= 16:
            future = _fit_eval_split(
                pairs, m_tr_f, m_te_f, cfg=cfg, device=device, tag="leave_future_ckpt",
            )

    # H1 on pooled test: max |spearman| among local uncertainty / teachability
    h1_keys = ("h_teacher", "h_student", "kl", "delta_l")
    h1_vals = {k: pooled["baselines"].get(k, {}).get("spearman_abs", float("nan")) for k in h1_keys}
    h1_max = max((v for v in h1_vals.values() if np.isfinite(v)), default=float("nan"))
    h1 = "PASS" if (np.isfinite(h1_max) and h1_max < SPEARMAN_MARGINAL) else (
        "WEAK" if np.isfinite(h1_max) and h1_max < SPEARMAN_GO else "FAIL"
    )
    d_src = pooled.get("delta_rel_minus_source")
    h2 = "PASS" if pooled["verdict"] in ("GO", "MARGINAL") and np.isfinite(d_src) and float(d_src) >= DELTA_VS_SOURCE else "FAIL"

    summary = {
        "stage": "R10 Transfer-Utility Predictability",
        "no_method": True,
        "not_claimed": [
            "first selective OPD",
            "first uncertainty-aware OPD",
            "first future-aware OPD",
            "first meta-reweighting",
            "first gradient-transfer analysis",
            "first retrieval OPD",
            "first predictive uncertainty in OPD",
        ],
        "object": (
            "ρ_ij = U(q_j; θ_i+) − U(q_j; θ) after a single-query virtual OPD "
            "update. U is teacher-consistent boundary utility. No qrels."
        ),
        "question": (
            "Can a relational critic predict ρ_ij substantially better than "
            "teacher entropy, student entropy, KL, and TA-style teachability?"
        ),
        "k": cfg.k,
        "ckpts": list(ckpts),
        "n_src_train": cfg.n_src_train,
        "n_src_test": cfg.n_src_test,
        "n_probe_train": cfg.n_probe_train,
        "n_probe_test": cfg.n_probe_test,
        "smoke": cfg.smoke,
        "pairs_path": str(npz_path),
        "ckpt_stats": ckpt_stats,
        "thresholds": {
            "spearman_go": SPEARMAN_GO,
            "spearman_marginal": SPEARMAN_MARGINAL,
            "delta_vs_baseline": DELTA_VS_BASELINE,
            "delta_vs_source": DELTA_VS_SOURCE,
            "auroc_go": AUROC_GO,
        },
        "H1_local_uncertainty_insufficient": h1,
        "H1_max_abs_spearman": h1_max,
        "H1_scalars": h1_vals,
        "H2_relational_beats_source": h2,
        "pooled": pooled,
        "leave_future_ckpt": future,
        "poc_verdict": pooled["verdict"],
        "next": {
            "GO": "implement TU-OPD weighting; do not claim occupied 2026 frontiers",
            "MARGINAL": "inspect failure cases before any training loop",
            "KILL": "do not implement TU-OPD; critic cannot beat local selectors",
        }[pooled["verdict"]],
        "git_commit": cfg.git_commit,
    }
    out = cfg.reports_dir / "r10_transfer_utility_summary.json"
    out.write_text(json.dumps(_jsonable(summary), indent=2), encoding="utf-8")
    print(json.dumps(_jsonable({
        "poc_verdict": summary["poc_verdict"],
        "H1": h1,
        "H2": h2,
        "rel_spearman": pooled["relational"].get("spearman"),
        "src_spearman": pooled["source_only"].get("spearman"),
        "best_scalar": pooled["best_scalar"],
        "rel_auroc": pooled["relational"].get("auroc"),
    }), indent=2), flush=True)
    print(f"[r10] wrote {out}", flush=True)
    return summary
