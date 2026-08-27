from __future__ import annotations

from pathlib import Path

import yaml


def load_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def protocol_path(root: Path) -> Path:
    return root / "configs" / "protocol.yaml"


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]
