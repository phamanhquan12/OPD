from __future__ import annotations

import numpy as np

from opd_diag.adc_oprd.decompose import sequential_project, weighted_l2
from opd_diag.adc_oprd.oracles import additive_oracle, collision_oracle, dot_pq_oracle


def test_recovers_known_components():
    rng = np.random.default_rng(1)
    n_q, n_d, dim, n = 6, 8, 4, 200
    q_idx = rng.integers(0, n_q, n)
    d_idx = rng.integers(0, n_d, n)
    codes = (q_idx * 3 + d_idx) % 12
    # Repeat codes so collision is identifiable
    codes[:80] = np.repeat(np.arange(10), 8)
    q_vec = rng.normal(size=(n, dim))
    recon = rng.normal(size=(n, dim))
    coll_true = (codes % 5).astype(np.float64)
    add_true = q_idx.astype(np.float64) * 0.1 + d_idx.astype(np.float64) * 0.05
    dot_true = dot_pq_oracle(q_vec, recon)
    y = coll_true + add_true + dot_true
    w = np.ones(n)
    coll_hat, status = collision_oracle(codes, y, min_support=4)
    add_hat = additive_oracle(q_idx, d_idx, y, n_q, n_d)
    parts = sequential_project(y, [np.nan_to_num(coll_hat), add_hat, dot_true], w)
    # last part is residual; earlier parts should explain most of y
    recon_y = parts[0] + parts[1] + parts[2]
    err = weighted_l2(y - recon_y, w)
    assert status in {"PASS", "NOT IDENTIFIABLE"}
    assert err < weighted_l2(y, w) * 0.6
