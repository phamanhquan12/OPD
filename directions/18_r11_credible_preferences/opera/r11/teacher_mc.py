"""Stochastic teacher scoring. Does not add dropout; only uses existing modules."""

from __future__ import annotations

import torch
import torch.nn as nn
import numpy as np

from opera.v12._opera_code import ensure_opera_code
from opera.v12.config import V12Config, slug
from opera.v12.teacher_cache import CachedReranker

ensure_opera_code()
from ce_score import Reranker  # noqa: E402


def dropout_inventory(model: nn.Module) -> dict:
    cfg = getattr(model, "config", None)
    named = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Dropout):
            named.append({"name": name, "p": float(mod.p)})
    cfg_p = {}
    if cfg is not None:
        for key in (
            "hidden_dropout_prob", "attention_probs_dropout_prob",
            "classifier_dropout", "dropout",
        ):
            if hasattr(cfg, key) and getattr(cfg, key) is not None:
                cfg_p[key] = float(getattr(cfg, key))
    ps = [x["p"] for x in named]
    return {
        "n_dropout_modules": len(named),
        "max_p": float(max(ps)) if ps else 0.0,
        "mean_p": float(np.mean(ps)) if ps else 0.0,
        "config": cfg_p,
        "modules": named[:40],
        "nonzero": bool(ps) and max(ps) > 1e-12,
    }


def _score_pairs(reranker: Reranker, pairs: list[tuple[str, str]], train: bool) -> np.ndarray:
    """Same log-odds as Reranker.score, but does not force eval()."""
    reranker.model.train(bool(train))
    if reranker.is_qwen:
        raise RuntimeError("R11 Stage A is MiniLM × bge-reranker-v2-m3 only")
    with torch.no_grad():
        batch = reranker.tok(
            [p[0] for p in pairs], [p[1] for p in pairs],
            padding=True, truncation=True, max_length=reranker.max_length,
            return_tensors="pt",
        ).to(reranker.device)
        out = reranker.model(**batch).logits.float()
        scores = out[:, 0] if out.shape[-1] == 1 else out[:, -1] - out[:, 0]
        return scores.detach().cpu().numpy().astype(np.float32)


class StochasticTeacher:
    """Eval pass (point estimate) + M train()-mode passes. No extra dropout layers."""

    def __init__(self, cfg: V12Config):
        device = cfg.compute_device if torch.cuda.is_available() else "cpu"
        self.cfg = cfg
        self.reranker = Reranker(cfg.teacher, cfg.teacher_max_length, device=device)
        self.inventory = dropout_inventory(self.reranker.model)
        self.n_scored = 0

    def close(self) -> None:
        pass

    def _batched(self, pairs: list[tuple[str, str]], train: bool, seed: int | None) -> np.ndarray:
        if seed is not None:
            torch.manual_seed(int(seed))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(seed))
        out = []
        bs = self.cfg.teacher_batch
        for s in range(0, len(pairs), bs):
            out.append(_score_pairs(self.reranker, pairs[s:s + bs], train=train))
        self.n_scored += len(pairs)
        return np.concatenate(out, 0)

    def score_eval(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        return self._batched(pairs, train=False, seed=None)

    def score_mc(self, pairs: list[tuple[str, str]], seed: int) -> np.ndarray:
        return self._batched(pairs, train=True, seed=seed)


def h0_probe(teacher: StochasticTeacher, pairs: list[tuple[str, str]], m: int, seed: int) -> dict:
    inv = teacher.inventory
    det = teacher.score_eval(pairs)
    draws = np.stack([teacher.score_mc(pairs, seed + 1000 + i) for i in range(m)], 0)
    std = draws.std(axis=0)
    spread = float(np.mean(np.abs(draws - det[None, :])))
    return {
        "dropout": inv,
        "n_pairs": len(pairs),
        "m": m,
        "eval_mean": float(det.mean()),
        "mc_mean": float(draws.mean()),
        "median_std": float(np.median(std)),
        "mean_std": float(std.mean()),
        "max_std": float(std.max()),
        "frac_std_lt_1e-4": float(np.mean(std < 1e-4)),
        "mean_abs_mc_minus_eval": spread,
        "pass_nonzero_dropout": bool(inv["nonzero"]),
        "pass_score_moves": float(np.median(std)) >= 1e-3,
    }
