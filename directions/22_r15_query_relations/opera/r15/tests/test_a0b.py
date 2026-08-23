"""A0b disjoint probes, NN overlap, decile contrast. CPU only."""

from __future__ import annotations

import unittest

import numpy as np

from opera.r15.analyze_a0b import decide_a0b
from opera.r15.metrics import (
    cosine_gram,
    decile_contrast,
    nn_overlap_at_k,
    pick_disjoint_anchors,
    row_zscore,
    shuffle_nn_overlap,
)


class DisjointAnchorTests(unittest.TestCase):
    def test_disjoint(self):
        rows = np.arange(200).reshape(10, 20)
        a, b = pick_disjoint_anchors(rows, 8, 16, 29)
        self.assertEqual(len(a), 8)
        self.assertEqual(len(b), 16)
        self.assertFalse(set(a.tolist()) & set(b.tolist()))


class NeighborTests(unittest.TestCase):
    def test_identical_grams_full_overlap(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(40, 12))
        r = cosine_gram(row_zscore(x))
        self.assertAlmostEqual(nn_overlap_at_k(r, r, 5), 1.0, places=6)

    def test_shuffle_drops_overlap(self):
        rng = np.random.default_rng(1)
        proto = rng.normal(size=(16, 8))
        noise_a = proto + 0.05 * rng.normal(size=proto.shape)
        noise_b = proto + 0.05 * rng.normal(size=proto.shape)
        ra = cosine_gram(row_zscore(noise_a))
        rb = cosine_gram(row_zscore(noise_b))
        d = shuffle_nn_overlap(ra, rb, 5, 40, 2)
        self.assertGreater(d["obs"], d["null_mean"])
        self.assertTrue(d["beats_p95"])


class DecileTests(unittest.TestCase):
    def test_aligned_grams_positive_delta(self):
        rng = np.random.default_rng(3)
        x = rng.normal(size=(50, 10))
        r = cosine_gram(x)
        g = r + 0.01 * rng.normal(size=r.shape)
        g = 0.5 * (g + g.T)
        np.fill_diagonal(g, 1.0)
        d = decile_contrast(r, g, 0.1)
        self.assertGreater(d["delta"], 0.0)


class DecideA0bTests(unittest.TestCase):
    def _raw(self, **kw):
        base = {
            "R_A": {"mean": 0.31, "std": 0.28},
            "R_A_null": {"std": 0.18},
            "rho_crossprobe": 0.45,
            "nn_overlap": {"10": {"obs": 0.22, "null_p95": 0.04, "beats_p95": True}},
            "g_decile": {"delta": 0.08},
            "g_decile_boot": {"excludes_zero": True, "p025": 0.03, "p975": 0.12},
            "rho_RA_G": 0.15,
        }
        base.update(kw)
        return base

    def test_go(self):
        self.assertEqual(decide_a0b(self._raw())["fork"], "GO_R15_A0b")

    def test_kill_probe_specific(self):
        d = decide_a0b(self._raw(rho_crossprobe=0.05))
        self.assertEqual(d["fork"], "KILL_R15_FINAL")
        self.assertTrue(d["q2a_ok"] is False)

    def test_kill_no_gradient(self):
        d = decide_a0b(self._raw(
            g_decile={"delta": -0.01},
            g_decile_boot={"excludes_zero": False, "p025": -0.04, "p975": 0.02},
        ))
        self.assertEqual(d["fork"], "KILL_R15_FINAL")

    def test_park_neighborhoods(self):
        d = decide_a0b(self._raw(nn_overlap={"10": {"obs": 0.03, "null_p95": 0.04, "beats_p95": False}}))
        self.assertEqual(d["fork"], "PARK_R15_A0b")


if __name__ == "__main__":
    unittest.main()
