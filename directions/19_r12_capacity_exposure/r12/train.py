"""Shared linear query map, frozen prefix documents, reverse-KL OPD on student Top-k."""

from __future__ import annotations

import numpy as np
import torch

from opera.r12.config import R12Config
from opera.r12.world import (
    World,
    kappa_nu_residual,
    ndcg_binary,
    recall_at,
    reverse_kl,
    teacher_scores,
)


def init_A(r_s: int, r_true: int, device: torch.device, seed: int) -> torch.nn.Parameter:
    """Undertrained 1-factor start. Extra student rows begin near zero.

    Identity-on-prefix would already equal the matched teacher, so OPD would
    have nothing to do on compatible cells. All capacities share the same
    first-row start so ΔnDCG is a learning effect, not an init artifact.
    """
    g = torch.Generator()
    g.manual_seed(int(seed) + 1000 * r_s)
    a = 0.02 * torch.randn(r_s, r_true, generator=g)
    a[0, 0] = a[0, 0] + 1.0
    return torch.nn.Parameter(a.to(device))


def retrieve(docs_s: np.ndarray, z: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    s = docs_s @ z
    idx = np.argpartition(-s, kth=k - 1)[:k]
    idx = idx[np.argsort(-s[idx])]
    return idx, s[idx]


def _eval_score_matrix(scores: np.ndarray, gold: np.ndarray, k_rank: int) -> dict:
    """scores (n_eval, n_docs), gold (n_eval, gold_k)."""
    n_eval, n_docs = scores.shape
    ranked = np.argsort(-scores, axis=1)
    ndcgs, r10, r100 = [], [], []
    k100 = min(100, n_docs)
    for i in range(n_eval):
        ndcgs.append(ndcg_binary(ranked[i], gold[i], k_rank))
        r10.append(recall_at(ranked[i], gold[i], 10))
        r100.append(recall_at(ranked[i], gold[i], k100))
    return {
        "ndcg10": float(np.mean(ndcgs)),
        "recall10": float(np.mean(r10)),
        "recall100": float(np.mean(r100)),
    }


def eval_gold(world: World, gold_k: int) -> np.ndarray:
    s = world.q_eval @ world.docs.T
    return np.argpartition(-s, gold_k - 1, axis=1)[:, :gold_k]


@torch.no_grad()
def eval_retrieval(
    A: torch.nn.Parameter,
    world: World,
    r_s: int,
    gold_k: int,
    k_rank: int = 10,
    gold: np.ndarray | None = None,
) -> dict:
    a = A.detach().cpu().numpy().astype(np.float64)
    z = world.q_eval @ a.T
    scores = z @ world.docs[:, :r_s].T
    if gold is None:
        gold = eval_gold(world, gold_k)
    return _eval_score_matrix(scores, gold, k_rank)


@torch.no_grad()
def eval_teacher(
    world: World,
    r_t: int,
    gold_k: int,
    k_rank: int = 10,
    gold: np.ndarray | None = None,
) -> dict:
    scores = world.q_eval[:, :r_t] @ world.docs[:, :r_t].T
    if gold is None:
        gold = eval_gold(world, gold_k)
    out = _eval_score_matrix(scores, gold, k_rank)
    return {"ndcg10": out["ndcg10"], "recall10": out["recall10"]}


def slate_diagnostics(world: World, A: np.ndarray, r_s: int, r_t: int, k: int, n: int = 256) -> dict:
    docs_s = world.docs[:, :r_s]
    rows = []
    qs = world.q_eval[:n]
    for q in qs:
        z = A @ q
        idx, s = retrieve(docs_s, z, k)
        t = teacher_scores(q, world.docs[idx], r_t)
        d_slate = world.docs[idx][:, :r_s]
        rows.append(kappa_nu_residual(s, t, d_slate))
    return {
        "kappa": float(np.mean([r["kappa"] for r in rows])),
        "nu": float(np.mean([r["nu"] for r in rows])),
        "residual2": float(np.mean([r["residual2"] for r in rows])),
        "r2": float(np.mean([r["r2"] for r in rows])),
    }


def train_cell(
    cfg: R12Config,
    world: World,
    r_s: int,
    r_t: int,
    d_on: int,
    device: torch.device,
    gold: np.ndarray | None = None,
    init_seed: int | None = None,
) -> dict:
    docs_t = torch.from_numpy(world.docs.astype(np.float32)).to(device)
    docs_s_t = docs_t[:, :r_s]
    A = init_A(r_s, world.r_true, device, seed=cfg.seed if init_seed is None else init_seed)
    opt = torch.optim.Adam([A], lr=cfg.lr)
    q_train = world.q_train[:d_on]
    init_ret = eval_retrieval(A, world, r_s, cfg.gold_k, gold=gold)
    init_diag = slate_diagnostics(world, A.detach().cpu().numpy().astype(np.float64), r_s, r_t, cfg.k)
    unique = set()

    for i in range(d_on):
        q = torch.from_numpy(q_train[i].astype(np.float32)).to(device)
        z = A @ q
        s_all = docs_s_t @ z
        _, topi = torch.topk(s_all, cfg.k)
        d_idx = topi.detach()
        unique.add((i, tuple(int(x) for x in d_idx.cpu().tolist())))
        s_slate = s_all[d_idx]
        t_slate = (docs_t[d_idx, :r_t] @ q[:r_t]).detach()
        opt.zero_grad(set_to_none=True)
        loss = reverse_kl(s_slate.unsqueeze(0), t_slate.unsqueeze(0), cfg.tau)
        loss.backward()
        opt.step()

    final_ret = eval_retrieval(A, world, r_s, cfg.gold_k, gold=gold)
    final_diag = slate_diagnostics(world, A.detach().cpu().numpy().astype(np.float64), r_s, r_t, cfg.k)
    return {
        "r_s": r_s,
        "r_t": r_t,
        "d_on": d_on,
        "ndcg10_init": init_ret["ndcg10"],
        "ndcg10": final_ret["ndcg10"],
        "delta_ndcg10": final_ret["ndcg10"] - init_ret["ndcg10"],
        "recall10_init": init_ret["recall10"],
        "recall10": final_ret["recall10"],
        "delta_recall10": final_ret["recall10"] - init_ret["recall10"],
        "recall100": final_ret["recall100"],
        "kappa_init": init_diag["kappa"],
        "kappa": final_diag["kappa"],
        "nu_init": init_diag["nu"],
        "nu": final_diag["nu"],
        "residual2_init": init_diag["residual2"],
        "residual2": final_diag["residual2"],
        "r2": final_diag["r2"],
        "d_on_unique": len(unique),
    }
