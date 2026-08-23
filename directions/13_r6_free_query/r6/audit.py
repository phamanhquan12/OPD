"""R6 audit: C_free-query-KL(K) vs C_available_fixed-doc(K) vs C_student(K)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from opera.r1.metrics import headroom_and_C, metric_bundle
from opera.r2.config import R2Config
from opera.r2.decompose import _as_v12 as _r2_as_v12
from opera.r2.decompose import _try_load_r1_block
from opera.r6.config import K_SWEEP_DEFAULT, R6Config
from opera.r6.optimize import fit_free_query
from opera.v12.index import load_index
from opera.v12.student import make_student
from opera.v12.train import load_taus

# R4/R5 block numbers (Top-10 C vs θ0). Neural student is not retrained here.
R5_C_FREE = 0.957
R5_C_FIXED_DOC = 0.703
R5_C_AVAILABLE_FIXED = {32: 0.226, 64: 0.427, 128: 0.621, 256: 0.700}
R4_C_STUDENT_1000 = {32: -0.009, 64: -0.006, 128: -0.005, 256: -0.004}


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


def _r2cfg(cfg: R6Config) -> R2Config:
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
        method_tag="r6_reuse",
    )


def _c_pack(scores, T, S0, doc_rows, gold, m_T, m_S0):
    m = metric_bundle(scores, T, doc_rows, gold)
    return {
        "metrics": m,
        "C_topk10": headroom_and_C(
            m_T["topk10_jaccard_vs_T"],
            m["topk10_jaccard_vs_T"],
            m_S0["topk10_jaccard_vs_T"],
        ),
    }


def _read_outcome(c_fq256: float, c_av256: float, c_stu256: float) -> str:
    if c_fq256 >= 0.40 and abs(c_stu256) < 0.05:
        return "NEURAL_AMORTIZATION"
    if c_fq256 < 0.15:
        return "OPD_INTERFACE_FAILURE"
    if abs(c_fq256 - c_av256) < 0.10 and c_fq256 >= 0.40:
        return "NEURAL_AMORTIZATION"
    return "PARTIAL_FREE_QUERY"


def _topk_idx(S: np.ndarray, k: int) -> np.ndarray:
    k = int(min(max(k, 1), S.shape[1]))
    return np.argpartition(-S, kth=k - 1, axis=1)[:, :k].astype(np.int64)


def _encode_z0(student, qtexts: list[str], batch: int) -> np.ndarray:
    parts = []
    for s in range(0, len(qtexts), batch):
        parts.append(student.encode_queries_eval(qtexts[s:s + batch]).detach().cpu())
    return torch.cat(parts, 0).float().numpy()


def run_audit(
    cfg: R6Config,
    *,
    ks: tuple[int, ...] = K_SWEEP_DEFAULT,
    primary_only: bool = False,
) -> dict:
    cfg.ensure_dirs()
    r2 = _r2cfg(cfg)
    v12 = _r2_as_v12(r2)
    block = _try_load_r1_block(r2, v12)
    if block is None:
        raise RuntimeError("R1 block required for R6")

    T, S0 = block.T, block.S
    gold, doc_rows = block.qrel_rows, block.doc_rows
    m_T = metric_bundle(T, T, doc_rows, gold)
    m_S0 = metric_bundle(S0, T, doc_rows, gold)

    index = load_index(v12)
    V0_np = index.doc_emb(doc_rows.reshape(1, -1))[0].cpu().numpy().astype(np.float32)
    student = make_student(v12)
    Z0_np = _encode_z0(student, block.qtexts, cfg.encode_batch)
    recon = Z0_np @ V0_np.T
    recon_fro = float(np.linalg.norm(S0 - recon) / (np.linalg.norm(S0) + 1e-12))
    print(
        f"[r6] Z0 {Z0_np.shape} V0 {V0_np.shape} recon_fro vs S0={recon_fro:.4e} "
        f"row_l2={np.linalg.norm(Z0_np, axis=1).mean():.4f}",
        flush=True,
    )

    tau_t, tau_s = load_taus(v12)
    print(f"[r6] V12 taus tau_t={tau_t:.6f} tau_s={tau_s:.6f} (same file as vanilla/R4)", flush=True)

    device = torch.device(cfg.device if torch.cuda.is_available() or cfg.device == "cpu" else "cpu")
    z0 = torch.from_numpy(Z0_np).to(device)
    V0 = torch.from_numpy(V0_np).to(device)
    Tt = torch.from_numpy(np.asarray(T, dtype=np.float32)).to(device)

    primary_rows = []
    control_rows = []
    for K in ks:
        idx = torch.from_numpy(_topk_idx(S0, int(K))).to(device)
        print(f"[r6] K={K} reverse_kl (PRIMARY, unit-sphere)", flush=True)
        fit = fit_free_query(
            z0, V0, Tt, idx,
            loss_name="reverse_kl",
            tau_s=tau_s, tau_t=tau_t,
            lr=cfg.lr, steps=cfg.steps, grad_clip=cfg.grad_clip,
            normalize=True, seed=cfg.seed,
        )
        pack = _c_pack(fit["S"], T, S0, doc_rows, gold, m_T, m_S0)
        c_fq = pack["C_topk10"]["C_r"]
        c_traj = []
        for step_i, Zs in fit.get("snaps") or []:
            Ss = Zs @ V0_np.T
            pc = _c_pack(Ss, T, S0, doc_rows, gold, m_T, m_S0)
            c_traj.append({"step": int(step_i), "C_topk10": pc["C_topk10"]["C_r"]})
        row = {
            "K": int(K),
            "loss": "reverse_kl",
            "role": "primary",
            "normalize": True,
            "C_free_query_KL": c_fq,
            "M_That": pack["metrics"]["topk10_jaccard_vs_T"],
            "C_available_fixed_doc": R5_C_AVAILABLE_FIXED.get(int(K)),
            "C_student_r4_step1000": R4_C_STUDENT_1000.get(int(K)),
            "loss0": fit["loss0"],
            "loss1": fit["loss1"],
            "steps_used": fit["steps_used"],
            "mean_cos_to_init": fit["mean_cos_to_init"],
            "min_cos_to_init": fit["min_cos_to_init"],
            "trajectory": fit["trajectory"],
            "C_trajectory": c_traj,
        }
        primary_rows.append(row)
        print(
            f"[r6] K={K} C_free-query-KL={c_fq:.3f} "
            f"C_avail_fixed={row['C_available_fixed_doc']} "
            f"C_stu={row['C_student_r4_step1000']} "
            f"KL {fit['loss0']:.4f}→{fit['loss1']:.4f} "
            f"cos={fit['mean_cos_to_init']:.3f} steps={fit['steps_used']}",
            flush=True,
        )
        if c_traj:
            last_pts = c_traj[-min(6, len(c_traj)):]
            print(
                "[r6] C_traj " + ", ".join(f"{p['step']}:{p['C_topk10']:.3f}" for p in last_pts),
                flush=True,
            )

        if primary_only:
            continue
        for cname, norm in (("forward_kl", True), ("centered_mse", True)):
            print(f"[r6] K={K} {cname} (CONTROL)", flush=True)
            cfit = fit_free_query(
                z0, V0, Tt, idx,
                loss_name=cname,
                tau_s=tau_s, tau_t=tau_t,
                lr=cfg.lr, steps=cfg.steps, grad_clip=cfg.grad_clip,
                normalize=norm, seed=cfg.seed,
            )
            cpack = _c_pack(cfit["S"], T, S0, doc_rows, gold, m_T, m_S0)
            control_rows.append({
                "K": int(K),
                "loss": cname,
                "role": "control",
                "normalize": norm,
                "C": cpack["C_topk10"]["C_r"],
                "M_That": cpack["metrics"]["topk10_jaccard_vs_T"],
                "loss0": cfit["loss0"],
                "loss1": cfit["loss1"],
                "steps_used": cfit["steps_used"],
                "mean_cos_to_init": cfit["mean_cos_to_init"],
            })
            print(
                f"[r6] K={K} CONTROL {cname} C={cpack['C_topk10']['C_r']:.3f} "
                f"loss {cfit['loss0']:.4f}→{cfit['loss1']:.4f}",
                flush=True,
            )

        if primary_only:
            continue
        if int(K) == 256:
            print("[r6] K=256 reverse_kl unnormalized (CONTROL, extra scale DoF)", flush=True)
            ufit = fit_free_query(
                z0, V0, Tt, idx,
                loss_name="reverse_kl",
                tau_s=tau_s, tau_t=tau_t,
                lr=cfg.lr, steps=cfg.steps, grad_clip=cfg.grad_clip,
                normalize=False, seed=cfg.seed,
            )
            upack = _c_pack(ufit["S"], T, S0, doc_rows, gold, m_T, m_S0)
            control_rows.append({
                "K": 256,
                "loss": "reverse_kl",
                "role": "control",
                "normalize": False,
                "C": upack["C_topk10"]["C_r"],
                "M_That": upack["metrics"]["topk10_jaccard_vs_T"],
                "loss0": ufit["loss0"],
                "loss1": ufit["loss1"],
                "steps_used": ufit["steps_used"],
                "mean_cos_to_init": ufit["mean_cos_to_init"],
            })
            print(
                f"[r6] K=256 CONTROL reverse_kl unnormalized C={upack['C_topk10']['C_r']:.3f}",
                flush=True,
            )

    c_fq256 = next(r["C_free_query_KL"] for r in primary_rows if r["K"] == 256)
    c_av256 = float(R5_C_AVAILABLE_FIXED[256])
    c_stu256 = float(R4_C_STUDENT_1000[256])
    outcome = _read_outcome(c_fq256, c_av256, c_stu256)

    out = {
        "track": "exploratory",
        "stage": "R6",
        "label": "free_query_acquisition_audit",
        "no_method": True,
        "primary_objective": "reverse_KL OPD on frozen θ0 Top-K, unit-sphere z_i",
        "hierarchy": {
            "C_free": R5_C_FREE,
            "C_fixed_doc": R5_C_FIXED_DOC,
            "C_available_fixed_doc_K256": c_av256,
            "C_free_query_KL_K256": c_fq256,
            "C_student_K256": c_stu256,
        },
        "primary": primary_rows,
        "controls": control_rows,
        "init_recon_fro_S0": recon_fro,
        "tau_t": tau_t,
        "tau_s": tau_s,
        "lr": cfg.lr,
        "steps": cfg.steps,
        "M_S0_topk10_jaccard_vs_T": float(m_S0["topk10_jaccard_vs_T"]),
        "outcome_label": outcome,
        "interpretation_guide": {
            "NEURAL_AMORTIZATION": (
                "Reverse-KL can move independent query vectors toward the "
                "available frozen-document target, but the shared neural query "
                "encoder does not amortize those corrections."
            ),
            "OPD_INTERFACE_FAILURE": (
                "Even independently optimized query vectors cannot extract the "
                "available teacher information under ordinary reverse-KL OPD. "
                "The score-distribution interface is the bottleneck."
            ),
            "PARTIAL_FREE_QUERY": (
                "Free-query reverse-KL recovers some but not most of the "
                "fixed-document available target."
            ),
        },
        "novelty_boundary": (
            "Free z_i under reverse KL is a diagnostic, not a method. "
            "Do not ship 'optimize query vectors from reranker feedback' "
            "(TOUR/ReFIT) or encoder-to-oracle regression as the paper method. "
            "R6 only localizes which of the last two arrows is broken."
        ),
    }

    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    fname = "r6_free_query_k256_long.json" if primary_only else "r6_free_query_summary.json"
    sum_path = cfg.reports_dir / fname
    sum_path.write_text(json.dumps(_jsonable(out), indent=2), encoding="utf-8")
    print(f"[r6] wrote {sum_path}", flush=True)
    print(
        f"[r6] PRIMARY C_free-query-KL(256)={c_fq256:.3f} "
        f"C_avail_fixed(256)={c_av256:.3f} C_stu(256)={c_stu256:.3f} → {outcome}",
        flush=True,
    )
    return out
