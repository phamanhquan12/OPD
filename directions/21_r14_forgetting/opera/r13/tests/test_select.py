"""Selector / diversity unit tests. No GPU, no training."""

from __future__ import annotations

import math
import unittest

import numpy as np

from opera.r13.metrics import eight_bin_entropy, eta, sigir_diversity, softmax
from opera.r13.select import (
    head_random_indices,
    minmax,
    qrng,
    random_indices,
    rank_band_indices,
    score_coverage_indices,
    select_indices,
    teacher_stratified_indices,
    topk_indices,
)


class SelectTests(unittest.TestCase):
    def test_head_random_keeps_head(self):
        rng = qrng(13, "q")
        idx = head_random_indices(256, 32, 8, rng)
        self.assertEqual(list(idx[:8]), list(range(8)))
        self.assertEqual(len(idx), 32)
        self.assertEqual(len(set(idx.tolist())), 32)
        self.assertTrue((idx[8:] >= 8).all())

    def test_select_arms_unique(self):
        s = np.linspace(1.0, 0.0, 256)
        rng = qrng(13, "q")
        for arm in ("top32", "random32", "scorecover32", "headrandom", "sc", "rankbands"):
            idx = select_indices(arm, s, 256, 32, 8, rng)
            self.assertEqual(len(idx), 32, arm)
            self.assertEqual(len(set(idx.tolist())), 32, arm)

    def test_scorecover_no_forced_head(self):
        s = np.linspace(1.0, 0.0, 256)
        idx = score_coverage_indices(s, k=32, h=0)
        self.assertEqual(len(idx), 32)
        self.assertNotEqual(list(idx[:8]), list(range(8)))

    def test_sc_keeps_head_and_unique(self):
        s = np.linspace(1.0, 0.0, 256)
        idx = score_coverage_indices(s, k=32, h=8)
        self.assertEqual(len(idx), 32)
        self.assertEqual(len(set(idx.tolist())), 32)
        self.assertEqual(list(idx[:8]), list(range(8)))

    def test_sc_hits_low_score_region(self):
        s = np.linspace(1.0, 0.0, 256)
        idx = score_coverage_indices(s, k=32, h=8)
        self.assertGreater(int(idx.max()), 200)

    def test_rank_bands_span_tail(self):
        rng = qrng(13, "q")
        idx = rank_band_indices(256, 32, rng)
        self.assertEqual(len(idx), 32)
        self.assertTrue((idx >= 96).any())
        self.assertTrue((idx < 8).any())

    def test_oracle_covers_teacher_ends(self):
        t = np.linspace(-2.0, 3.0, 256)
        idx = teacher_stratified_indices(t, 32)
        tilde = minmax(t)[idx]
        self.assertGreater(float(tilde.max() - tilde.min()), 0.9)

    def test_top32_is_prefix(self):
        np.testing.assert_array_equal(topk_indices(256, 32), np.arange(32))

    def test_random_unique(self):
        rng = qrng(13, "q")
        idx = random_indices(256, 32, rng)
        self.assertEqual(len(set(idx.tolist())), 32)

    def test_entropy_uniform_8bin(self):
        t = np.linspace(0.0, 1.0, 800, endpoint=False) + 1e-9
        h = eight_bin_entropy(t)
        self.assertAlmostEqual(h, math.log(8), places=2)

    def test_softmax_mass_outside(self):
        t = np.zeros(256)
        t[0] = 10.0
        p = softmax(t, 1.0)
        self.assertLess(float(p[32:].sum()), 1e-3)

    def test_eta_identity(self):
        self.assertAlmostEqual(eta(1.0, 0.0, 1.0), 1.0)
        self.assertAlmostEqual(eta(0.0, 0.0, 1.0), 0.0)

    def test_cross_yield_inversions(self):
        from opera.r13.metrics import cross_boundary_yield
        r = np.array([0, 1, 40, 80])
        t = np.array([0.0, 0.1, 2.0, -1.0])
        y = cross_boundary_yield(r, t, cut=32)
        self.assertEqual(y["n_head"], 2)
        self.assertEqual(y["n_tail"], 2)
        self.assertEqual(y["N_cross_inv"], 2)

    def test_cross_yield_top32_empty_tail(self):
        from opera.r13.metrics import cross_boundary_yield
        r = np.arange(32)
        t = np.linspace(1.0, 0.0, 32)
        y = cross_boundary_yield(r, t, cut=32)
        self.assertEqual(y["n_tail"], 0)
        self.assertEqual(y["N_cross_inv"], 0)

    def test_sigir_top_is_narrow_when_pool_is_wide(self):
        t = np.linspace(0.0, 1.0, 256)
        d_top = sigir_diversity(t, np.arange(32))
        d_sc = sigir_diversity(t, score_coverage_indices(t, 32, 8))
        self.assertLess(d_top["coverage"], 0.2)
        self.assertGreater(d_sc["coverage"], 0.8)


if __name__ == "__main__":
    unittest.main()
