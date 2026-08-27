from __future__ import annotations

import numpy as np

from opd_diag.r16.direct_z import sphere_logmap


def collect_targets(z0: np.ndarray, z_star: np.ndarray) -> np.ndarray:
    return sphere_logmap(z0, z_star)
