from __future__ import annotations

import numpy as np

from opd_diag.icrd.predictors import fit_ridge, predict, r2_score
from opd_diag.icrd.splits import group_folds_by_query_hold_state


def test_recovers_state_signal_shuffled_does_not():
    rng = np.random.default_rng(0)
    n_q, n_s, d = 24, 4, 8
    q = rng.normal(size=(n_q, d))
    cents = rng.normal(size=(n_s, d))
    xs, ys = [], []
    for qi in range(n_q):
        for si in range(n_s):
            xs.append(np.concatenate([q[qi], cents[si]]))
            ys.append(3.0 * cents[si])
    x = np.stack(xs)
    y = np.stack(ys)
    # Hold out queries, keep all states so Y has variance on the test fold.
    n_rows = n_q * n_s
    qid = np.repeat(np.arange(n_q), n_s)
    tr = np.where(qid < 16)[0]
    te = np.where(qid >= 16)[0]
    w = fit_ridge(x[tr], y[tr], l2=1.0)
    r2 = r2_score(y[te], predict(w, x[te]))
    x_wrong = x[te].copy()
    # Wrong-state control: swap the centroid half of the features.
    x_wrong[:, d:] = rng.normal(size=x_wrong[:, d:].shape)
    r2_bad = r2_score(y[te], predict(w, x_wrong))
    assert r2 > 0.5
    assert r2_bad < r2 - 0.3
    # Entire-state holdout helper still partitions as specified.
    a, b = group_folds_by_query_hold_state(n_q, n_s, hold_state=2)
    assert a.size + b.size == n_rows
