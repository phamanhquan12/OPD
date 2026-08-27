from __future__ import annotations

import numpy as np


def hold_queries(q_idx: np.ndarray, hold: np.ndarray) -> np.ndarray:
    return np.isin(q_idx, hold)


def hold_docs(d_idx: np.ndarray, hold: np.ndarray) -> np.ndarray:
    return np.isin(d_idx, hold)


def hold_codes(codes: np.ndarray, hold: np.ndarray) -> np.ndarray:
    return np.isin(codes, hold)
