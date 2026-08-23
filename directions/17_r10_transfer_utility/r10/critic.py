"""Source-only vs relational critics of ρ_ij. Diagnostic, not a controller."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from opera.r10.metrics import (
    best_auroc,
    gaussian_harm_prob,
    harm_pack,
    regression_pack,
    spearman,
)


def pair_mask(pairs: dict, src: str | None, probe: str | None, ckpts: tuple[int, ...] | None = None) -> np.ndarray:
    m = np.isfinite(pairs["rho"])
    if src is not None:
        m &= pairs["src_split"] == src
    if probe is not None:
        m &= pairs["probe_split"] == probe
    if ckpts is not None:
        m &= np.isin(pairs["ckpt_step"], np.asarray(ckpts, dtype=np.int32))
    return m


def ridge_predict(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, ridge: float = 1.0) -> np.ndarray:
    x = np.hstack([X_tr.astype(np.float64), np.ones((X_tr.shape[0], 1))])
    xt = np.hstack([X_te.astype(np.float64), np.ones((X_te.shape[0], 1))])
    g = x.T @ x + float(ridge) * np.eye(x.shape[1], dtype=np.float64)
    w = np.linalg.solve(g, x.T @ y_tr.astype(np.float64))
    return xt @ w


def standardize_fit(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return mu.astype(np.float32), sd.astype(np.float32)


def apply_std(X: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    return ((X - mu) / sd).astype(np.float32)


class GaussianMLP(nn.Module):
    def __init__(self, d_in: int, hidden: int, p_drop: float = 0.1):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(d_in, hidden),
            nn.GELU(),
            nn.Dropout(p_drop),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(p_drop),
        )
        self.mu = nn.Linear(hidden, 1)
        self.log_var = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.backbone(x)
        mu = self.mu(h).squeeze(-1)
        log_var = torch.clamp(self.log_var(h).squeeze(-1), -8.0, 4.0)
        return mu, log_var


def rel_design(z_i: np.ndarray, z_j: np.ndarray, F: np.ndarray, ckpt_norm: np.ndarray) -> np.ndarray:
    cn = ckpt_norm.reshape(-1, 1).astype(np.float32)
    return np.concatenate(
        [z_i, z_j, z_i * z_j, np.abs(z_i - z_j), F, cn],
        axis=1,
    ).astype(np.float32)


def src_design(z_i: np.ndarray, F: np.ndarray, ckpt_norm: np.ndarray) -> np.ndarray:
    cn = ckpt_norm.reshape(-1, 1).astype(np.float32)
    return np.concatenate([z_i, F, cn], axis=1).astype(np.float32)


def fit_gaussian_mlp(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    hidden: int,
    steps: int,
    lr: float,
    seed: int,
    device: torch.device,
) -> tuple[GaussianMLP, dict]:
    torch.manual_seed(int(seed))
    model = GaussianMLP(int(X_tr.shape[1]), int(hidden)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=float(lr), weight_decay=1e-4)
    xt = torch.from_numpy(X_tr.astype(np.float32)).to(device)
    yt = torch.from_numpy(y_tr.astype(np.float32)).to(device)
    xv = torch.from_numpy(X_val.astype(np.float32)).to(device)
    yv = torch.from_numpy(y_val.astype(np.float32)).to(device)
    best_state = None
    best_val = float("inf")
    last = {}
    model.train()
    for step in range(int(steps)):
        opt.zero_grad(set_to_none=True)
        mu, lv = model(xt)
        nll = 0.5 * ((yt - mu) ** 2 / torch.exp(lv) + lv)
        loss = nll.mean()
        loss.backward()
        opt.step()
        if (step + 1) % 50 == 0 or step == 0:
            model.eval()
            with torch.no_grad():
                muv, lvv = model(xv)
                val = float((0.5 * ((yv - muv) ** 2 / torch.exp(lvv) + lvv)).mean().item())
                sp = spearman(yv.cpu().numpy(), muv.cpu().numpy())
            model.train()
            last = {"step": step + 1, "train_nll": float(loss.item()), "val_nll": val, "val_spearman": sp}
            if val < best_val:
                best_val = val
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, last


@torch.no_grad()
def predict_gaussian(model: GaussianMLP, X: np.ndarray, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    x = torch.from_numpy(X.astype(np.float32)).to(device)
    mu, lv = model(x)
    return (
        mu.detach().cpu().float().numpy().astype(np.float64),
        lv.detach().cpu().float().numpy().astype(np.float64),
    )


def scalar_baseline_table(pairs: dict, m_te: np.ndarray, names: tuple[str, ...]) -> dict:
    y = pairs["rho"][m_te]
    harm = (y < 0).astype(np.int32)
    F = pairs["F_src"][m_te]
    extra = {
        "delta_l": pairs["delta_l"][m_te],
        "local_du": pairs["local_du"][m_te],
        "ckpt_norm": pairs["ckpt_norm"][m_te],
        "dot_z": np.sum(pairs["z_src"][m_te] * pairs["z_prb"][m_te], axis=1),
    }
    out = {}
    for i, name in enumerate(names):
        feat = F[:, i]
        auroc_h, sign = best_auroc(harm, feat)
        out[name] = {
            **regression_pack(y, feat),
            "spearman_abs": abs(spearman(y, feat)) if np.isfinite(spearman(y, feat)) else float("nan"),
            **harm_pack(harm, sign * feat),
            "harm_sign": sign,
            "auroc_best_direction": auroc_h,
        }
    for name, feat in extra.items():
        auroc_h, sign = best_auroc(harm, feat)
        out[name] = {
            **regression_pack(y, feat),
            "spearman_abs": abs(spearman(y, feat)) if np.isfinite(spearman(y, feat)) else float("nan"),
            **harm_pack(harm, sign * feat),
            "harm_sign": sign,
            "auroc_best_direction": auroc_h,
        }
    return out


def eval_predictor(y: np.ndarray, mu: np.ndarray, log_var: np.ndarray | None = None) -> dict:
    harm = (y < 0).astype(np.int32)
    pack = regression_pack(y, mu)
    if log_var is None:
        pack.update(harm_pack(harm, -mu))
        return pack
    p = gaussian_harm_prob(mu, log_var)
    pack.update(harm_pack(harm, p, p))
    pack["mean_pred_sigma"] = float(np.mean(np.exp(0.5 * np.clip(log_var, -8, 4))))
    return pack


def best_scalar(baselines: dict) -> tuple[str, float]:
    best_name, best = "none", float("-inf")
    for k, v in baselines.items():
        sp = v.get("spearman_abs", float("nan"))
        if np.isfinite(sp) and sp > best:
            best_name, best = k, float(sp)
    return best_name, best
