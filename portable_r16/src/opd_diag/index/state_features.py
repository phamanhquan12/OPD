"""Index-state features. Must not include postings, doc ids/text, or teacher scores."""

from __future__ import annotations

import numpy as np


def pre_posting_features(query: np.ndarray, centroid_vec: np.ndarray) -> np.ndarray:
    """Query + assigned centroid vector. Explicitly aligned identity space."""
    q = np.asarray(query, dtype=np.float32)
    c = np.asarray(centroid_vec, dtype=np.float32)
    if q.ndim == 1:
        q = q[None, :]
        c = c[None, :]
    return np.concatenate([q, c, q * c, (q - c)], axis=-1)


def q_only_features(query: np.ndarray, centroid_vec: np.ndarray) -> np.ndarray:
    """Same width as q+state: centroid slots are zeros. Identical capacity."""
    q = np.asarray(query, dtype=np.float32)
    c = np.asarray(centroid_vec, dtype=np.float32)
    if q.ndim == 1:
        q = q[None, :]
        c = c[None, :]
    z = np.zeros_like(c)
    return np.concatenate([q, z, z, z], axis=-1)
