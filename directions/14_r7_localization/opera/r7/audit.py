"""R7 audit: overlap, free-z L_score, 512-query memorize, neural FKL / score at K=256."""

from __future__ import annotations

import json

import numpy as np
import torch

from opera.r1.block import score_student_block
from opera.r7.common import (
    c_pack,
    jsonable,
    load_block,
    overlap_report,
)
from opera.r7.config import R7Config
from opera.r7.free_z_score import run_free_z_score
from opera.r7.memorize import memorize_block
from opera.r7.train_neural import ckpt_path, make_neural_cfg, run_neural_control
from opera.v12.hypothesis import _load_student_at_ckpt
from opera.v12.index import load_index
from opera.v12.student import make_student
from opera.v12.train import load_taus

R6_C_AVAIL_FIXED_256 = 0.700
R6_C_FREEZ_RKL_256 = 0.309
R6_C_FREEZ_FKL_256 = 0.510
R4_C_NEURAL_RKL_256 = -0.004


def _encode_z0(student, qtexts, batch: int) -> np.ndarray:
    parts = []
    for s in range(0, len(qtexts), batch):
        parts.append(student.encode_queries_eval(qtexts[s:s + batch]).detach().cpu())
    return torch.cat(parts, 0).float().numpy()


def _eval_ckpt(v12, index, block, T, S0, doc_rows, gold, m_T, m_S0, ckpt, tag: str) -> dict:
    if ckpt is None:
        S = S0
        step = 0
    else:
        st, _, step = _load_student_at_ckpt(v12, ckpt)
        print(f"[r7] eval {tag} step={step} from {ckpt}", flush=True)
        S = score_student_block(st, index, list(block.qtexts), doc_rows)
    pack = c_pack(S, T, S0, doc_rows, gold, m_T, m_S0)
    return {
        "tag": tag,
        "step": int(step),
        "C": pack["C_topk10"]["C_r"],
        "M": pack["metrics"]["topk10_jaccard_vs_T"],
        "ckpt": str(ckpt) if ckpt is not None else None,
    }


def run_audit(cfg: R7Config) -> dict:
    cfg.ensure_dirs()
    v12, block = load_block(cfg)
    T, S0 = block.T, block.S
    gold, doc_rows = block.qrel_rows, block.doc_rows
    from opera.r1.metrics import metric_bundle
    m_T = metric_bundle(T, T, doc_rows, gold)
    m_S0 = metric_bundle(S0, T, doc_rows, gold)

    overlap = overlap_report(v12, list(block.qids))
    print(f"[r7] overlap {json.dumps(overlap)}", flush=True)

    index = load_index(v12)
    V0_np = index.doc_emb(doc_rows.reshape(1, -1))[0].cpu().numpy().astype(np.float32)
    student0 = make_student(v12)
    Z0_np = _encode_z0(student0, list(block.qtexts), cfg.encode_batch)
    del student0
    tau_t, tau_s = load_taus(v12)
    device = torch.device(cfg.device if torch.cuda.is_available() or cfg.device == "cpu" else "cpu")

    k = int(cfg.k)
    free_z = run_free_z_score(
        T=T, S0=S0, V0_np=V0_np, Z0_np=Z0_np,
        doc_rows=doc_rows, gold=gold, m_T=m_T, m_S0=m_S0,
        k=k, tau_s=tau_s, tau_t=tau_t, device=device, seed=cfg.seed,
    )

    mem = []
    for loss_name in ("reverse_kl", "forward_kl", "centered_mse"):
        mem.append(memorize_block(
            v12=v12, block=block, index=index, V0_np=V0_np, T=T, S0=S0,
            doc_rows=doc_rows, gold=gold, m_T=m_T, m_S0=m_S0,
            k=k, loss_name=loss_name, steps=cfg.mem_steps, batch=64,
            lr=cfg.lr, weight_decay=cfg.weight_decay, grad_clip=cfg.grad_clip,
            seed=cfg.seed,
        ))

    neural_log = []
    neural_eval = []
    if not cfg.skip_neural:
        for loss_name in ("forward_kl", "centered_mse"):
            neural_log.append(run_neural_control(cfg, loss_name))
            ncfg = make_neural_cfg(cfg, loss_name)
            for step in (0, cfg.checkpoint_every, cfg.train_steps):
                ck = None if step == 0 else ckpt_path(ncfg, step)
                if step > 0 and ck is None:
                    print(f"[r7] missing neural ckpt {ncfg.method_tag} step={step}", flush=True)
                    continue
                ev = _eval_ckpt(
                    v12, index, block, T, S0, doc_rows, gold, m_T, m_S0, ck,
                    tag=ncfg.method_tag,
                )
                ev["loss"] = loss_name
                ev["setup"] = "on_policy_final_train"
                neural_eval.append(ev)
                print(
                    f"[r7] neural {loss_name} step={ev['step']} C={ev['C']:.3f}",
                    flush=True,
                )

        # Re-score existing R4 reverse-KL K=256 student (do not retrain).
        r4_dir = cfg.v12_root_path / "runs" / f"r4_k{k:03d}_s{cfg.seed}"
        r4_ck = r4_dir / "ckpt" / f"step_{cfg.train_steps:06d}"
        if r4_ck.exists():
            ev = _eval_ckpt(
                v12, index, block, T, S0, doc_rows, gold, m_T, m_S0, r4_ck,
                tag="r4_k256_reverse_kl",
            )
            ev["loss"] = "reverse_kl"
            ev["setup"] = "on_policy_final_train"
            neural_eval.append(ev)
            print(f"[r7] neural reverse_kl (R4 reuse) C={ev['C']:.3f}", flush=True)

    c_fkl = next((r["C"] for r in neural_eval if r.get("loss") == "forward_kl" and r["step"] == cfg.train_steps), None)
    c_score = next((r["C"] for r in neural_eval if r.get("loss") == "centered_mse" and r["step"] == cfg.train_steps), None)
    c_mem_rkl = next((r["C"] for r in mem if r["loss"] == "reverse_kl"), None)
    c_free_score = free_z["closed_form_obs_centered_LS"]["C"]

    out = {
        "track": "exploratory",
        "stage": "R7",
        "label": "localization_controls",
        "no_method": True,
        "not_methods": [
            "forward KL retrieval OPD",
            "centered score regression as a training method",
            "query-vector optimization / TOUR / ReFIT",
            "identifiable-subspace distillation (not implemented)",
        ],
        "overlap": overlap,
        "free_z_score_regression": free_z,
        "memorization_on_r1_block": mem,
        "neural_on_final_train": {
            "log": neural_log,
            "eval": neural_eval,
        },
        "reference_r6": {
            "C_available_fixed_256": R6_C_AVAIL_FIXED_256,
            "C_freez_RKL_256": R6_C_FREEZ_RKL_256,
            "C_freez_FKL_256": R6_C_FREEZ_FKL_256,
            "C_neural_RKL_256": R4_C_NEURAL_RKL_256,
        },
        "headline": {
            "held_out": overlap.get("held_out_from_final_train"),
            "C_free_z_score_closed_form": c_free_score,
            "C_mem_RKL_shared_encoder": c_mem_rkl,
            "C_neural_FKL_K256": c_fkl,
            "C_neural_score_K256": c_score,
        },
        "novelty_boundary": (
            "FKL / score regression / memorization are controls, not methods. "
            "Do not name an OPD variant. Identifiable-subspace KD is not implemented."
        ),
    }
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    path = cfg.reports_dir / "r7_controls_summary.json"
    path.write_text(json.dumps(jsonable(out), indent=2), encoding="utf-8")
    print(f"[r7] wrote {path}", flush=True)
    print(f"[r7] headline {json.dumps(jsonable(out['headline']))}", flush=True)
    return out
