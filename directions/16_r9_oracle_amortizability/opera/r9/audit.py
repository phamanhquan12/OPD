"""R9 audit: can a shared function predict the R5 correction on unseen queries?"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from opera.r1.metrics import headroom_and_C, metric_bundle
from opera.r2.config import R2Config
from opera.r2.decompose import _as_v12 as _r2_as_v12
from opera.r2.decompose import _try_load_r1_block
from opera.r9.config import R9Config
from opera.r9.predictors import (
    fit_linear,
    fit_mean,
    fit_mlp,
    predict_linear,
    predict_mean,
    predict_mlp,
)
from opera.r9.targets import build_oracle_targets, kfold_splits, unit_rows
from opera.v12.index import load_index
from opera.v12.student import make_student

R5_C_AVAILABLE = 0.700
R5_C_FIXED_DOC = 0.703
R6_C_FKL = 0.510
R6_C_RKL = 0.309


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


def _r2cfg(cfg: R9Config) -> R2Config:
    return R2Config(
        root=str(cfg.r1_root_path.parent / "r2"),
        v12_root=str(cfg.v12_root_path),
        r1_root=str(cfg.r1_root_path),
        teacher=cfg.teacher,
        student=cfg.student,
        pair_name=cfg.pair_name,
        max_seq_length=cfg.max_seq_length,
        teacher_max_length=cfg.teacher_max_length,
        seed=cfg.seed,
        device=cfg.device,
        index_device=cfg.index_device,
        encode_batch=cfg.encode_batch,
        teacher_batch=cfg.teacher_batch,
        fake_teacher=cfg.fake_teacher,
        method_tag="r9_reuse",
    )


def _c_pack(scores, T, doc_rows, gold, m_T, m_S0):
    m = metric_bundle(scores, T, doc_rows, gold)
    return {
        "metrics": m,
        "C_topk10": headroom_and_C(
            m_T["topk10_jaccard_vs_T"],
            m["topk10_jaccard_vs_T"],
            m_S0["topk10_jaccard_vs_T"],
        ),
    }


def _encode_z0(student, qtexts, batch: int) -> np.ndarray:
    parts = []
    for s in range(0, len(qtexts), batch):
        parts.append(student.encode_queries_eval(qtexts[s:s + batch]).detach().cpu())
    return torch.cat(parts, 0).float().numpy()


def _cos_rows(A: np.ndarray, B: np.ndarray) -> float:
    na = np.linalg.norm(A, axis=1)
    nb = np.linalg.norm(B, axis=1)
    den = np.clip(na * nb, 1e-12, None)
    return float(np.mean(np.einsum("nd,nd->n", A, B) / den))


def _pack_pred(name, Z, T, V0, Z_star, doc_rows, gold, m_T, m_S0, extra=None):
    pack = _c_pack(Z @ V0.T, T, doc_rows, gold, m_T, m_S0)
    pack_u = _c_pack(unit_rows(Z) @ V0.T, T, doc_rows, gold, m_T, m_S0)
    row = {
        "predictor": name,
        "C": pack["C_topk10"]["C_r"],
        "C_unit": pack_u["C_topk10"]["C_r"],
        "mean_cos_to_z_star": _cos_rows(Z, Z_star),
        "mean_cos_to_z_star_unit": _cos_rows(unit_rows(Z), unit_rows(Z_star)),
    }
    if extra:
        row.update(extra)
    return row


def _read_outcome(c_enc: float | None, c_lin: float, c_mlp: float, c_mean: float) -> str:
    c_best = max(x for x in (c_enc, c_lin, c_mlp, c_mean) if x is not None)
    c_neural = c_enc if c_enc is not None else max(c_lin, c_mlp)
    if c_neural >= 0.45:
        return "REUSABLE_CORRECTION"
    if c_best < 0.10:
        return "QUERY_SPECIFIC"
    return "PARTIAL_AMORTIZATION"


def run_audit(cfg: R9Config) -> dict:
    cfg.ensure_dirs()
    r2 = _r2cfg(cfg)
    v12 = _r2_as_v12(r2)
    block = _try_load_r1_block(r2, v12)
    if block is None:
        raise RuntimeError("R1 block required for R9")

    T, S0 = np.asarray(block.T, dtype=np.float64), np.asarray(block.S, dtype=np.float64)
    gold, doc_rows = block.qrel_rows, block.doc_rows
    m_T = metric_bundle(T, T, doc_rows, gold)
    m_S0 = metric_bundle(S0, T, doc_rows, gold)
    qtexts = list(block.qtexts)
    n = len(qtexts)

    index = load_index(v12)
    V0 = index.doc_emb(doc_rows.reshape(1, -1))[0].cpu().numpy().astype(np.float64)
    student = make_student(v12)
    Z0 = _encode_z0(student, qtexts, cfg.encode_batch).astype(np.float64)
    del student
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    tgt = build_oracle_targets(T, S0, V0, Z0, k=cfg.k, rel_tol=cfg.rel_tol)
    Z_star, D_star = tgt["Z_star"], tgt["D_star"]
    oracle = _pack_pred("oracle_z_star", Z_star, T, V0, Z_star, doc_rows, gold, m_T, m_S0)
    oracle_u = _pack_pred("oracle_z_star_unit", unit_rows(Z_star), T, V0, Z_star, doc_rows, gold, m_T, m_S0)
    print(
        f"[r9] n={n} K={cfg.k} r_eff={tgt['r_eff']} recon_fro={tgt['recon_fro']:.3e} "
        f"C_oracle={oracle['C']:.3f} C_oracle_unit={oracle_u['C']:.3f} "
        f"||z*||={tgt['mean_l2_z_star']:.2f} ||δ*||={tgt['mean_l2_delta']:.2f} "
        f"cos(z*,z0)={tgt['mean_cos_z_star_z0']:.3f}",
        flush=True,
    )
    if abs(oracle["C"] - R5_C_AVAILABLE) > 0.03:
        print(
            f"[r9] WARN C_oracle={oracle['C']:.3f} vs R5 available {R5_C_AVAILABLE}",
            flush=True,
        )

    device = torch.device(cfg.device if torch.cuda.is_available() or cfg.device == "cpu" else "cpu")
    splits = kfold_splits(n, cfg.n_folds, cfg.seed)
    print(
        f"[r9] {cfg.n_folds}-fold OOF train={int(splits[0][0].size)} test={int(splits[0][1].size)}",
        flush=True,
    )

    Z_mean = np.zeros_like(Z0)
    Z_lin = np.zeros_like(Z0)
    Z_mlp = np.zeros_like(Z0)
    Z_enc = np.zeros_like(Z0) if not cfg.skip_encoder else None
    enc_fold_meta = []

    for fi, (tr, te) in enumerate(splits):
        print(f"[r9] fold {fi + 1}/{cfg.n_folds} n_tr={tr.size} n_te={te.size}", flush=True)
        dbar = fit_mean(D_star[tr])
        Z_mean[te] = Z0[te] + predict_mean(te.size, dbar)[: te.size]
        A = fit_linear(Z0[tr], D_star[tr], cfg.ridge)
        Z_lin[te] = Z0[te] + predict_linear(Z0[te], A)
        mlp = fit_mlp(
            Z0[tr], D_star[tr],
            hidden=cfg.mlp_hidden, steps=cfg.mlp_steps, lr=cfg.mlp_lr,
            seed=cfg.seed + fi, device=device,
        )
        Z_mlp[te] = Z0[te] + predict_mlp(mlp, Z0[te], device)
        del mlp
        if not cfg.skip_encoder:
            from opera.r9.encoder import train_encoder_toward_zstar
            Z_all, em = train_encoder_toward_zstar(
                v12, qtexts, Z_star, tr,
                steps=cfg.encoder_steps, lr=cfg.encoder_lr,
                weight_decay=cfg.encoder_wd, batch=cfg.encoder_batch,
                grad_clip=cfg.grad_clip, seed=cfg.seed + fi,
                tag=f"fold{fi + 1}",
            )
            Z_enc[te] = Z_all[te]
            enc_fold_meta.append(em)

    oof_rows = [
        _pack_pred("z0", Z0, T, V0, Z_star, doc_rows, gold, m_T, m_S0),
        _pack_pred("oof_mean_delta", Z_mean, T, V0, Z_star, doc_rows, gold, m_T, m_S0),
        _pack_pred("oof_linear", Z_lin, T, V0, Z_star, doc_rows, gold, m_T, m_S0, {"ridge": cfg.ridge}),
        _pack_pred("oof_mlp", Z_mlp, T, V0, Z_star, doc_rows, gold, m_T, m_S0, {
            "hidden": cfg.mlp_hidden, "steps": cfg.mlp_steps, "lr": cfg.mlp_lr,
        }),
    ]
    if Z_enc is not None:
        oof_rows.append(_pack_pred(
            "oof_minilm_toward_zstar", Z_enc, T, V0, Z_star, doc_rows, gold, m_T, m_S0,
            {"steps": cfg.encoder_steps, "lr": cfg.encoder_lr, "folds": enc_fold_meta},
        ))
    for row in oof_rows:
        print(
            f"[r9] OOF {row['predictor']} C={row['C']:.3f} C_unit={row['C_unit']:.3f} "
            f"cos(z*,·)={row['mean_cos_to_z_star']:.3f}",
            flush=True,
        )

    print("[r9] in-sample ceilings (not the fork)", flush=True)
    dbar_all = fit_mean(D_star)
    A_all = fit_linear(Z0, D_star, cfg.ridge)
    mlp_all = fit_mlp(
        Z0, D_star, hidden=cfg.mlp_hidden, steps=cfg.mlp_steps, lr=cfg.mlp_lr,
        seed=cfg.seed, device=device,
    )
    ceil_rows = [
        _pack_pred("insample_mean_delta", Z0 + predict_mean(n, dbar_all), T, V0, Z_star, doc_rows, gold, m_T, m_S0),
        _pack_pred("insample_linear", Z0 + predict_linear(Z0, A_all), T, V0, Z_star, doc_rows, gold, m_T, m_S0),
        _pack_pred("insample_mlp", Z0 + predict_mlp(mlp_all, Z0, device), T, V0, Z_star, doc_rows, gold, m_T, m_S0),
    ]
    del mlp_all
    if not cfg.skip_encoder:
        from opera.r9.encoder import train_encoder_toward_zstar
        Z_is, em_is = train_encoder_toward_zstar(
            v12, qtexts, Z_star, np.arange(n, dtype=np.int64),
            steps=cfg.encoder_steps, lr=cfg.encoder_lr,
            weight_decay=cfg.encoder_wd, batch=cfg.encoder_batch,
            grad_clip=cfg.grad_clip, seed=cfg.seed, tag="insample",
        )
        ceil_rows.append(_pack_pred(
            "insample_minilm_toward_zstar", Z_is, T, V0, Z_star, doc_rows, gold, m_T, m_S0, em_is,
        ))
    for row in ceil_rows:
        print(
            f"[r9] IN-SAMPLE {row['predictor']} C={row['C']:.3f} C_unit={row['C_unit']:.3f} "
            f"cos(z*,·)={row['mean_cos_to_z_star']:.3f}",
            flush=True,
        )

    def _c(name, rows):
        return next(r["C"] for r in rows if r["predictor"] == name)

    c_mean = _c("oof_mean_delta", oof_rows)
    c_lin = _c("oof_linear", oof_rows)
    c_mlp = _c("oof_mlp", oof_rows)
    c_enc = _c("oof_minilm_toward_zstar", oof_rows) if Z_enc is not None else None
    outcome = _read_outcome(c_enc, c_lin, c_mlp, c_mean)

    out = {
        "track": "exploratory",
        "stage": "R9",
        "label": "oracle_correction_amortizability",
        "no_method": True,
        "object": (
            "How much of the R5 teacher-induced query correction is a reusable "
            "function of the query, rather than a query-specific slate solution?"
        ),
        "primary_oracle": "R5 available obs-centered col(V0) LS at θ0 Top-K",
        "k": cfg.k,
        "n_folds": cfg.n_folds,
        "n_train_per_fold": int(splits[0][0].size),
        "n_test_per_fold": int(splits[0][1].size),
        "oracle": oracle,
        "oracle_unit": oracle_u,
        "target_stats": {
            "recon_fro": tgt["recon_fro"],
            "mean_l2_z_star": tgt["mean_l2_z_star"],
            "mean_l2_delta": tgt["mean_l2_delta"],
            "mean_cos_z_star_z0": tgt["mean_cos_z_star_z0"],
            "r_eff": tgt["r_eff"],
            "obs_mse": tgt["obs_mse"],
        },
        "oof": oof_rows,
        "insample_ceiling": ceil_rows,
        "outcome_label": outcome,
        "interpretation_guide": {
            "REUSABLE_CORRECTION": (
                "A shared function of the query predicts a globally useful "
                "correction on held-out queries. The encoder can generalize "
                "z*; ordinary OPD does not induce it. Feedback-interface failure."
            ),
            "QUERY_SPECIFIC": (
                "Even direct oracle-target training does not transfer z* to "
                "unseen queries. The correction is not a function of query text "
                "alone. Do not go ReFIT / TTT-Embed / BAGEL / test-time query opt."
            ),
            "PARTIAL_AMORTIZATION": (
                "Some reusable structure exists, but far below the 0.70 oracle. "
                "Not yet a foundation for a new teaching interface."
            ),
        },
        "novelty_boundary": (
            "Not a method. Not encoder-to-z* distillation as a product, not "
            "test-time correction, not GP/slate reconstruction, not N-vs-K "
            "budget allocation. R9 only measures amortizability of the R5 target."
        ),
        "not_occupied_solutions": [
            "ReFIT / test-time query-vector optimization",
            "TTT-Embed global/task/query correction states",
            "BAGEL GP relevance from sparse teacher scores",
            "uncertainty-based teacher querying",
        ],
        "reference": {
            "C_oracle_r5_available": R5_C_AVAILABLE,
            "C_fixed_doc": R5_C_FIXED_DOC,
            "C_FKL_freez": R6_C_FKL,
            "C_RKL_freez": R6_C_RKL,
        },
        "skip_encoder": cfg.skip_encoder,
    }
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    path = cfg.reports_dir / "r9_amortizability_summary.json"
    path.write_text(json.dumps(_jsonable(out), indent=2), encoding="utf-8")
    print(f"[r9] wrote {path}", flush=True)
    print(
        f"[r9] C_oracle={oracle['C']:.3f} OOF mean={c_mean:.3f} linear={c_lin:.3f} "
        f"mlp={c_mlp:.3f} encoder={c_enc if c_enc is None else f'{c_enc:.3f}'} → {outcome}",
        flush=True,
    )
    return out
