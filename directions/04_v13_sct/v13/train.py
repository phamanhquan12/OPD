"""SCT student update (Stage C). First experiments: L = L_SCT only (no KL mix)."""

from __future__ import annotations

from opera.v13.config import V13Config


ARMS = ("vanilla", "independent", "svd", "sct")


def run_train(cfg: V13Config, arm: str) -> None:
    raise SystemExit(
        "V13 SCT training locked: Stage A did not support low-rank sharedness "
        f"(requested arm={arm!r}). See colab_logs/_v13_sct_not_supported.json."
    )
