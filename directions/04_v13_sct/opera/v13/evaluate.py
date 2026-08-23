"""Evaluation hooks — reuse V12 metrics; no Stage C yet."""

from __future__ import annotations

from opera.v13.config import V13Config


def run_eval(cfg: V13Config) -> None:
    raise NotImplementedError("V13 evaluate deferred until exploratory training exists.")
