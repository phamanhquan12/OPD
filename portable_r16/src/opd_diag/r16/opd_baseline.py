"""Minimal Top-32 OPD baseline placeholder. Real checkpoints live on /data."""

from __future__ import annotations

import numpy as np


def frozen_topk_rows(query: np.ndarray, docs: np.ndarray, k: int) -> np.ndarray:
    from opd_diag.index.exact import search_exact
    idx, _ = search_exact(query, docs, k)
    return idx
