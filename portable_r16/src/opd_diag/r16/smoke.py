"""Tiny Direct-z smokes. Synthetic path needs torch only; real path needs HF weights."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from opd_diag.index.exact import search_exact
from opd_diag.lifecycle import append_event, atomic_write_json, heartbeat
from opd_diag.provenance import environment_record
from opd_diag.r16.direct_z import refine_z, sphere_logmap
from opd_diag.r16.smoke_texts import SMOKE_DOCS, SMOKE_QUERIES


def pick_device(prefer: str | None = None) -> torch.device:
    if prefer:
        return torch.device(prefer)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def synthetic_direct_z(
    *,
    device: torch.device,
    n: int = 8,
    k: int = 8,
    dim: int = 32,
    steps: int = 5,
    lr: float = 0.05,
    tau_s: float = 0.0131,
    tau_t: float = 0.674,
    seed: int = 13,
) -> dict:
    rng = np.random.default_rng(seed)
    z0 = rng.normal(size=(n, dim)).astype(np.float32)
    z0 /= np.linalg.norm(z0, axis=1, keepdims=True)
    docs = rng.normal(size=(n, k, dim)).astype(np.float32)
    docs /= np.linalg.norm(docs, axis=2, keepdims=True)
    teacher = rng.normal(size=(n, k)).astype(np.float32)
    z_star, hist = refine_z(
        z0,
        torch.from_numpy(docs),
        teacher,
        tau_s,
        tau_t,
        steps=steps,
        lr=lr,
        device=device,
    )
    norms = np.linalg.norm(z_star, axis=1)
    y = sphere_logmap(z0, z_star)
    kl0 = hist[0]["kl_mean"]
    kl1 = hist[-1]["kl_mean"]
    return {
        "mode": "synthetic",
        "device": str(device),
        "n": n,
        "k": k,
        "unit_norm_ok": bool(np.allclose(norms, 1.0, atol=1e-5)),
        "kl_init": kl0,
        "kl_final": kl1,
        "kl_dropped": bool(kl1 <= kl0 + 1e-6),
        "logmap_orthogonal_ok": bool(np.max(np.abs((y * z0).sum(-1))) < 1e-5),
        "hist": hist,
        "opt": "sphere_sgd_bt",
    }


def real_model_direct_z(
    *,
    device: torch.device,
    student_id: str = "BAAI/bge-base-en-v1.5",
    teacher_id: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    k: int = 8,
    steps: int = 5,
    lr: float = 0.05,
    tau_s: float = 0.0131,
    tau_t: float = 0.674,
) -> dict:
    from opd_diag.models import CrossEncoderTeacher, QueryEncoder

    enc = QueryEncoder(student_id, device=str(device))
    teacher = CrossEncoderTeacher(teacher_id, device=str(device))
    z0 = enc.encode_queries(SMOKE_QUERIES)
    d_emb = enc.encode_passages(SMOKE_DOCS)
    idx, _ = search_exact(z0, d_emb, k)
    n, kk = idx.shape
    gathered = d_emb[idx]
    pairs = []
    for qi in range(n):
        for j in range(kk):
            pairs.append((SMOKE_QUERIES[qi], SMOKE_DOCS[int(idx[qi, j])]))
    tch = teacher.score(pairs).reshape(n, kk)
    z_star, hist = refine_z(
        z0,
        torch.from_numpy(gathered),
        tch,
        tau_s,
        tau_t,
        steps=steps,
        lr=lr,
        device=device,
    )
    norms = np.linalg.norm(z_star, axis=1)
    kl0 = hist[0]["kl_mean"]
    kl1 = hist[-1]["kl_mean"]
    return {
        "mode": "real_models",
        "device": str(device),
        "student_id": student_id,
        "teacher_id": teacher_id,
        "n": n,
        "k": int(kk),
        "unit_norm_ok": bool(np.allclose(norms, 1.0, atol=1e-4)),
        "kl_init": kl0,
        "kl_final": kl1,
        "kl_dropped": bool(kl1 <= kl0 + 1e-6),
        "hist": hist,
        "opt": "sphere_sgd_bt",
        "topk": idx.tolist(),
    }


def write_smoke_run(run_dir: Path, payload: dict) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    env = environment_record()
    atomic_write_json(run_dir / "environment.json", env)
    atomic_write_json(run_dir / "smoke.json", payload)
    atomic_write_json(run_dir / "status.json", {
        "run_id": run_dir.name,
        "profile": "smoke",
        "state": "completed" if payload.get("kl_dropped") and payload.get("unit_norm_ok") else "failed",
        "gates": {
            "r16_direct_z": "NOT RUN — UPSTREAM GATE",
            "icrd": "NOT RUN — UPSTREAM GATE",
            "adc_oprd": "NOT RUN — UPSTREAM GATE",
        },
        "note": "smoke only; not a scientific gate",
    })
    append_event(run_dir, {"event": "smoke", "mode": payload.get("mode")})
    heartbeat(run_dir, state="idle")
    return run_dir / "smoke.json"


def dumps(payload: dict) -> str:
    return json.dumps(payload, indent=2, sort_keys=True)
