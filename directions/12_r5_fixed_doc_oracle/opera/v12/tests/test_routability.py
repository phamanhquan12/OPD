from __future__ import annotations

import unittest

import numpy as np
import torch

from opera.v12.routability import (
    boundary_utility,
    csr_weights,
    ranking_inversions,
    reverse_kl,
)
from opera.v12.theory import all_propositions


class TestRoutability(unittest.TestCase):
    def test_csr_equal_rho_is_half(self):
        w_a, w_b = csr_weights(0.1, 0.1, tau_rho=0.05)
        self.assertAlmostEqual(w_a, 0.5, places=6)
        self.assertAlmostEqual(w_b, 0.5, places=6)

    def test_csr_prefers_positive_route(self):
        w_a, w_b = csr_weights(0.2, -0.2, tau_rho=0.05)
        self.assertGreater(w_a, w_b)

    def test_utility_bounds(self):
        scores = torch.tensor([[0.2, -0.1, 0.0, 0.05]])
        # force one inversion pair (0,1)
        u = boundary_utility(scores, [[(0, 1)]], tau_r=0.05)
        self.assertTrue(torch.isfinite(u[0]))
        self.assertGreater(float(u[0]), 0.0)
        self.assertLess(float(u[0]), 1.0)

    def test_empty_inversion_is_nan(self):
        scores = torch.zeros(1, 4)
        u = boundary_utility(scores, [[]], tau_r=0.05)
        self.assertTrue(torch.isnan(u[0]))

    def test_inversions_use_teacher_not_qrels(self):
        t = torch.tensor([[5.0, 4.0, 0.0, 1.0]])  # teacher top-2 = {0,1}
        s = torch.tensor([[0.0, 1.0, 5.0, 4.0]])  # student top-2 = {2,3}
        inv = ranking_inversions(t, s, n=2)
        pairs = set(inv[0])
        self.assertTrue(pairs)
        for a, b in pairs:
            self.assertIn(a, {0, 1})
            self.assertIn(b, {2, 3})

    def test_reverse_kl_finite(self):
        s = torch.randn(3, 32)
        t = torch.randn(3, 32)
        kl = reverse_kl(s, t, 0.05, 0.05)
        self.assertEqual(kl.shape, (3,))
        self.assertTrue(torch.isfinite(kl).all())

    def test_frozen_slate_has_no_qrel_field(self):
        from opera.v12.routability import FrozenSlate
        self.assertNotIn("qrel", FrozenSlate.__dataclass_fields__)
        self.assertNotIn("qrels", FrozenSlate.__dataclass_fields__)
        self.assertNotIn("label", FrozenSlate.__dataclass_fields__)


class TestTheory(unittest.TestCase):
    def test_all_propositions(self):
        props = all_propositions()
        self.assertTrue(props["prop1"]["holds"])
        self.assertTrue(props["prop2"]["holds"])
        self.assertTrue(props["prop4"]["holds"])
        self.assertIn("alignment_term_gradR_P_gA", props["prop3"])


if __name__ == "__main__":
    unittest.main()
