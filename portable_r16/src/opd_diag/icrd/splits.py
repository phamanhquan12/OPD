from __future__ import annotations

import numpy as np


def group_folds_by_query_hold_state(
    n_query: int,
    n_state: int,
    hold_state: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Each row is (query, state). Hold out an entire state; group by query."""
    q, s = np.meshgrid(np.arange(n_query), np.arange(n_state), indexing="ij")
    q = q.reshape(-1)
    s = s.reshape(-1)
    test = s == int(hold_state)
    return np.where(~test)[0], np.where(test)[0]
