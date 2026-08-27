from __future__ import annotations

from opd_diag import AQR_LOCKED, LATENT_R_LOCKED, QWEN_LOCKED

NOT_RUN = "NOT RUN — UPSTREAM GATE"
PASS = "PASS"
FAIL = "FAIL"


def ledger(upstream_ok: bool, this_ok: bool | None) -> str:
    if not upstream_ok:
        return NOT_RUN
    if this_ok is None:
        return NOT_RUN
    return PASS if this_ok else FAIL


def refuse_downstream(gate: str) -> None:
    if gate != PASS:
        raise RuntimeError(
            f"refusing downstream method: upstream gate is {gate!r}. "
            f"AQR_LOCKED={AQR_LOCKED} QWEN_LOCKED={QWEN_LOCKED} LATENT_R_LOCKED={LATENT_R_LOCKED}"
        )
