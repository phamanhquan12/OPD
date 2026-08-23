"""CKA / signature geometry. CPU only."""

from __future__ import annotations

import unittest

import numpy as np

from opera.r15.metrics import (
    column_shuffle_null,
    cosine_gram,
    linear_cka,
    offdiag,
    pairwise_jaccard,
    pick_anchors,
    row_zscore,
    topk_id_sets,
    triu_spearman,
)


class CkaTests(unittest.TestCase):
    def test_cka_self(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(40, 12))
        self.assertAlmostEqual(linear_cka(x, x), 1.0, places=6)

    def test_cka_orthogonalish(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(80, 16))
        y = rng.normal(size=(80, 8))
        v = linear_cka(x, y)
        self.assertGreater(v, -0.05)
        self.assertLess(v, 0.35)

    def test_cka_affine(self):
        rng = np.random.default_rng(2)
        x = rng.normal(size=(50, 10))
        y = x @ rng.normal(size=(10, 6)) + 3.0
        self.assertGreater(linear_cka(x, y), 0.99)


class SignatureTests(unittest.TestCase):
    def test_row_zscore_cosine_diag(self):
        rng = np.random.default_rng(3)
        t = rng.normal(size=(20, 8))
        r = cosine_gram(row_zscore(t))
        np.testing.assert_allclose(np.diag(r), 1.0, atol=1e-9)

    def test_identical_rows_mean_one(self):
        t = np.tile(np.arange(8, dtype=np.float64), (12, 1))
        r = cosine_gram(row_zscore(t))
        self.assertGreater(float(offdiag(r).mean()), 0.999)

    def test_shuffle_drops_mean(self):
        rng = np.random.default_rng(4)
        proto = rng.normal(size=(8,))
        t = np.stack([proto + 0.05 * rng.normal(size=8) for _ in range(30)])
        r = cosine_gram(row_zscore(t))
        rn = cosine_gram(row_zscore(column_shuffle_null(t, 4)))
        self.assertGreater(float(offdiag(r).mean()), float(offdiag(rn).mean()) + 0.2)

    def test_anchors_student_only(self):
        rows = np.array([[0, 1, 2], [2, 3, 4], [0, 5, 6]])
        a = pick_anchors(rows, 4, 13)
        self.assertEqual(len(a), 4)
        self.assertTrue(set(a.tolist()).issubset({0, 1, 2, 3, 4, 5, 6}))

    def test_jaccard_spearman(self):
        scores = np.array([
            [9, 8, 1, 0],
            [9, 7, 1, 0],
            [0, 1, 8, 9],
        ], dtype=np.float64)
        ids = [["a", "b", "c", "d"]] * 3
        sets = topk_id_sets(scores, ids, 2)
        j = pairwise_jaccard(sets)
        self.assertAlmostEqual(j[0, 1], 1.0)
        self.assertAlmostEqual(j[0, 2], 0.0)
        r = cosine_gram(row_zscore(scores))
        rho = triu_spearman(r, j)
        self.assertGreater(rho, 0.5)


if __name__ == "__main__":
    unittest.main()
