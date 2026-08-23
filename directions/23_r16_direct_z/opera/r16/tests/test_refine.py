"""Direct-z KL should fall on a toy slate. CPU."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from opera.r16.analyze import classify_case, decide
from opera.r16.refine import promotions, refine_z


class RefineTests(unittest.TestCase):
    def test_kl_falls(self):
        rng = np.random.default_rng(0)
        b, k, d = 8, 16, 32
        z0 = rng.normal(size=(b, d)).astype(np.float32)
        z0 /= np.linalg.norm(z0, axis=1, keepdims=True)
        v = rng.normal(size=(b, k, d)).astype(np.float32)
        v /= np.linalg.norm(v, axis=2, keepdims=True)
        t = rng.normal(size=(b, k)).astype(np.float32)
        z, hist, _ = refine_z(
            z0, torch.from_numpy(v), t, 0.05, 0.5,
            steps=20, lr=0.1, device=torch.device("cpu"), log_every=20,
        )
        self.assertLess(hist[-1]["kl_mean"], hist[0]["kl_mean"] - 0.05)
        np.testing.assert_allclose(np.linalg.norm(z, axis=1), 1.0, atol=1e-5)

    def test_kl_falls_peaked_tau_s(self):
        """tau_s=0.0131 made Adam lr=0.1 explode. The oracle must still decrease KL."""
        rng = np.random.default_rng(1)
        b, k, d = 16, 32, 64
        z0 = rng.normal(size=(b, d)).astype(np.float32)
        z0 /= np.linalg.norm(z0, axis=1, keepdims=True)
        v = rng.normal(size=(b, k, d)).astype(np.float32)
        v /= np.linalg.norm(v, axis=2, keepdims=True)
        t = rng.normal(size=(b, k)).astype(np.float32)
        z, hist, _ = refine_z(
            z0, torch.from_numpy(v), t, 0.0131, 0.674,
            steps=30, lr=0.05, device=torch.device("cpu"), log_every=30,
        )
        self.assertLess(hist[-1]["kl_mean"], hist[0]["kl_mean"] - 0.02)
        np.testing.assert_allclose(np.linalg.norm(z, axis=1), 1.0, atol=1e-5)

    def test_promotions(self):
        pre = np.array([[0, 1, 2, 3, 4]])
        post = np.array([[9, 1, 2, 3, 4]])
        d = promotions(pre, post, (2, 5))
        self.assertEqual(d["enter_top2"], 1)


class GateTests(unittest.TestCase):
    def test_case_a(self):
        self.assertEqual(classify_case(0.8, 0.015), "A")

    def test_case_b(self):
        self.assertEqual(classify_case(0.8, 0.003), "B")

    def test_case_c(self):
        self.assertEqual(classify_case(0.05, 0.001), "C")

    def test_kill(self):
        raw = {
            "marco": {
                "delta_zstar_vs_frozen": 0.004,
                "delta_zstar_vs_opd": 0.001,
                "kl0": 1.0,
                "kl_star": 0.2,
                "boot_zstar_minus_frozen": {"ci95_lo": 0.002, "ci95_hi": 0.006},
                "boot_zstar_minus_opd": {"ci95_lo": -0.001, "ci95_hi": 0.003},
            }
        }
        self.assertEqual(decide(raw)["fork"], "KILL_LOCAL_TOP32_PROGRAM")
        self.assertEqual(decide(raw)["case"], "B")

    def test_go(self):
        raw = {
            "marco": {
                "delta_zstar_vs_frozen": 0.016,
                "delta_zstar_vs_opd": 0.012,
                "kl0": 1.0,
                "kl_star": 0.2,
                "boot_zstar_minus_frozen": {"ci95_lo": 0.01, "ci95_hi": 0.02},
                "boot_zstar_minus_opd": {"ci95_lo": 0.006, "ci95_hi": 0.018},
            }
        }
        self.assertEqual(decide(raw)["fork"], "GO_R16_AMORTIZATION")


if __name__ == "__main__":
    unittest.main()
