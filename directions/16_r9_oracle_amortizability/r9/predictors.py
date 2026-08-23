"""Shallow predictors of δ* from z0. Diagnostic, not a method."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def fit_mean(D_tr: np.ndarray) -> np.ndarray:
    return D_tr.mean(axis=0)


def predict_mean(n: int, delta_bar: np.ndarray) -> np.ndarray:
    return np.broadcast_to(delta_bar, (int(n), delta_bar.shape[0])).copy()


def fit_linear(Z0_tr: np.ndarray, D_tr: np.ndarray, ridge: float) -> np.ndarray:
    """A such that [z0, 1] A ≈ δ. A is ((d+1), d)."""
    n, d = Z0_tr.shape
    X = np.hstack([Z0_tr.astype(np.float64), np.ones((n, 1), dtype=np.float64)])
    g = X.T @ X
    g = g + float(ridge) * np.eye(d + 1, dtype=np.float64)
    return np.linalg.solve(g, X.T @ D_tr.astype(np.float64))


def predict_linear(Z0: np.ndarray, A: np.ndarray) -> np.ndarray:
    n = Z0.shape[0]
    X = np.hstack([Z0.astype(np.float64), np.ones((n, 1), dtype=np.float64)])
    return X @ A


class DeltaMLP(nn.Module):
    def __init__(self, d: int, hidden: int, p_drop: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, hidden),
            nn.GELU(),
            nn.Dropout(p_drop),
            nn.Linear(hidden, d),
        )

    def forward(self, z0: torch.Tensor) -> torch.Tensor:
        return self.net(z0)


def fit_mlp(
    Z0_tr: np.ndarray,
    D_tr: np.ndarray,
    *,
    hidden: int,
    steps: int,
    lr: float,
    seed: int,
    device: torch.device,
) -> DeltaMLP:
    torch.manual_seed(int(seed))
    d = int(Z0_tr.shape[1])
    model = DeltaMLP(d, int(hidden)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=float(lr))
    x = torch.from_numpy(Z0_tr.astype(np.float32)).to(device)
    y = torch.from_numpy(D_tr.astype(np.float32)).to(device)
    model.train()
    for _ in range(int(steps)):
        opt.zero_grad(set_to_none=True)
        pred = model(x)
        loss = torch.mean((pred - y) ** 2)
        loss.backward()
        opt.step()
    model.eval()
    return model


@torch.no_grad()
def predict_mlp(model: DeltaMLP, Z0: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    x = torch.from_numpy(Z0.astype(np.float32)).to(device)
    return model(x).detach().cpu().float().numpy().astype(np.float64)
