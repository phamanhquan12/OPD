"""F-hat / agreement / Jaccard definitions. CPU only."""

from __future__ import annotations

import unittest

import numpy as np

from opera.r14.metrics import (
    correction_mask,
    correction_retained,
    f_hat,
    jaccard_and_overlap,
    pair_agreement,
)


class ForgetTests(unittest.TestCase):
    def test_fhat_retained(self):
        self.assertAlmostEqual(f_hat(2.0, 1.0, 1.0), 0.0, places=6)

    def test_fhat_full_reversal(self):
        self.assertAlmostEqual(f_hat(2.0, 1.0, 2.0), 1.0, places=6)

    def test_fhat_worse(self):
        self.assertGreater(f_hat(2.0, 1.0, 2.5), 1.0)

    def test_fhat_no_gain(self):
        self.assertTrue(np.isnan(f_hat(1.0, 1.0, 1.2)))

    def test_jaccard(self):
        old = np.array([[0, 1, 2, 3]])
        new = np.array([[0, 1, 8, 9]])
        d = jaccard_and_overlap(old, new)
        self.assertAlmostEqual(d["jaccard"], 2 / 6)
        self.assertAlmostEqual(d["overlap_at_k"], 0.5)

    def test_correction_retention(self):
        t = np.array([[4.0, 1.0, 0.0]], dtype=np.float32)
        s0 = np.array([[0.0, 3.0, 1.0]], dtype=np.float32)
        s1 = np.array([[3.0, 0.0, 1.0]], dtype=np.float32)
        s2 = np.array([[0.0, 3.0, 1.0]], dtype=np.float32)
        corr = correction_mask(s0, s1, t)
        self.assertTrue(corr.any())
        self.assertAlmostEqual(correction_retained(s1, t, corr), 1.0)
        self.assertLess(correction_retained(s2, t, corr), 1.0)
        self.assertGreater(pair_agreement(s1, t), pair_agreement(s0, t))


if __name__ == "__main__":
    unittest.main()
