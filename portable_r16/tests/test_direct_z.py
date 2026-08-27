from __future__ import annotations

import numpy as np
import torch

from opd_diag.r16.direct_z import refine_z, sphere_logmap


def test_unit_norm_and_monotone_kl():
    rng = np.random.default_rng(13)
    b, k, d = 6, 8, 16
    z0 = rng.normal(size=(b, d)).astype(np.float32)
    z0 /= np.linalg.norm(z0, axis=1, keepdims=True)
    docs = rng.normal(size=(b, k, d)).astype(np.float32)
    docs /= np.linalg.norm(docs, axis=2, keepdims=True)
    teacher = rng.normal(size=(b, k)).astype(np.float32)
    z_star, hist = refine_z(
        z0,
        torch.from_numpy(docs),
        teacher,
        tau_s=0.02,
        tau_t=0.7,
        steps=8,
        lr=0.05,
        device=torch.device("cpu"),
    )
    norms = np.linalg.norm(z_star, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)
    assert hist[-1]["kl_mean"] <= hist[0]["kl_mean"] + 1e-6
    y = sphere_logmap(z0, z_star)
    dots = (y * z0).sum(-1)
    assert np.max(np.abs(dots)) < 1e-5
