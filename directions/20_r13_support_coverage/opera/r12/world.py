"""Latent-factor retrieval world. Prefix teachers; prefix student document space."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F


def ndcg_binary(ranked: np.ndarray, gold: np.ndarray, k: int) -> float:
    """ranked, gold: doc indices. Binary nDCG@k."""
    gold_set = set(int(x) for x in gold)
    dcg = 0.0
    for i, d in enumerate(ranked[:k]):
        if int(d) in gold_set:
            dcg += 1.0 / np.log2(i + 2.0)
    n_rel = min(k, len(gold_set))
    idcg = sum(1.0 / np.log2(i + 2.0) for i in range(n_rel))
    return float(dcg / idcg) if idcg > 0 else 0.0


def recall_at(ranked: np.ndarray, gold: np.ndarray, k: int) -> float:
    gold_set = set(int(x) for x in gold)
    if not gold_set:
        return 0.0
    hit = sum(1 for d in ranked[:k] if int(d) in gold_set)
    return hit / len(gold_set)


@dataclass
class World:
    docs: np.ndarray  # (n, r_true)
    q_train: np.ndarray
    q_eval: np.ndarray

    @property
    def r_true(self) -> int:
        return int(self.docs.shape[1])

    @property
    def n_docs(self) -> int:
        return int(self.docs.shape[0])


def make_world(n_docs: int, n_train: int, n_eval: int, r_true: int, rng: np.random.Generator) -> World:
    docs = rng.normal(size=(n_docs, r_true)).astype(np.float64)
    q_train = rng.normal(size=(n_train, r_true)).astype(np.float64)
    q_eval = rng.normal(size=(n_eval, r_true)).astype(np.float64)
    return World(docs=docs, q_train=q_train, q_eval=q_eval)


def true_scores(q: np.ndarray, docs: np.ndarray) -> np.ndarray:
    return docs @ q


def teacher_scores(q: np.ndarray, docs: np.ndarray, r_t: int) -> np.ndarray:
    return docs[:, :r_t] @ q[:r_t]


def gold_topk(q: np.ndarray, docs: np.ndarray, gold_k: int) -> np.ndarray:
    s = true_scores(q, docs)
    return np.argpartition(-s, gold_k - 1)[:gold_k]


def kappa_nu_residual(s: np.ndarray, t: np.ndarray, d_slate: np.ndarray) -> dict:
    """s,t (k,); d_slate (k, r_s). Centered projection onto col(D)."""
    s = np.asarray(s, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    d = np.asarray(d_slate, dtype=np.float64)
    s_c = s - s.mean()
    t_c = t - t.mean()
    r = t_c - s_c
    d_c = d - d.mean(axis=0, keepdims=True)
    k = s.size
    # pairwise novelty
    ii, jj = np.triu_indices(k, 1)
    ds = np.sign(s[ii] - s[jj])
    dt = np.sign(t[ii] - t[jj])
    valid = (ds != 0) & (dt != 0)
    nu = float(np.mean(ds[valid] != dt[valid])) if valid.any() else 0.0
    rn = float(r @ r)
    if rn < 1e-18:
        return {"kappa": 1.0, "nu": nu, "residual2": 0.0, "r2": 0.0}
    x, *_ = np.linalg.lstsq(d_c, r, rcond=1e-6)
    pr = d_c @ x
    prn = float(pr @ pr)
    res = float((r - pr) @ (r - pr))
    return {"kappa": prn / (rn + 1e-12), "nu": nu, "residual2": res, "r2": rn}


def reverse_kl(student: torch.Tensor, teacher: torch.Tensor, tau: float) -> torch.Tensor:
    log_ps = F.log_softmax(student / tau, dim=-1)
    log_pt = F.log_softmax(teacher / tau, dim=-1)
    return (log_ps.exp() * (log_ps - log_pt)).sum(dim=-1).mean()
