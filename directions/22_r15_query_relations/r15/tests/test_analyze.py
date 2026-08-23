"""A0 GO/KILL forks. CPU only."""

from __future__ import annotations

import unittest

from opera.r15.analyze import decide


def _raw(**kw):
    base = {
        "R_T": {"mean": 0.35, "std": 0.18},
        "spearman_local_jaccard": 0.42,
        "spearman_probe_jaccard": 0.55,
        "cka_pre": 0.22,
        "cka_post_mean": 0.28,
        "g_rel_mean": 0.06,
        "kl_pre": 1.05,
        "kl_post_mean": 0.82,
        "post": [{"present": True}],
    }
    base.update(kw)
    return base


class DecideTests(unittest.TestCase):
    def test_go(self):
        self.assertEqual(decide(_raw())["fork"], "GO_R15_A0")

    def test_kill_flat_rt(self):
        d = decide(_raw(**{"R_T": {"mean": 0.98, "std": 0.01}}))
        self.assertEqual(d["fork"], "KILL_R15_A0")
        self.assertTrue(d["structure_dead"])

    def test_kill_already_aligned(self):
        d = decide(_raw(cka_pre=0.81, cka_post_mean=0.84, g_rel_mean=0.03))
        self.assertEqual(d["fork"], "KILL_R15_A0")
        self.assertTrue(d["gap_dead"])

    def test_park_missing_post(self):
        d = decide(_raw(cka_post_mean=None, g_rel_mean=None, kl_post_mean=None, post=[]))
        self.assertEqual(d["fork"], "PARK_R15_A0")

    def test_kill_meaning(self):
        d = decide(_raw(spearman_local_jaccard=0.04, spearman_probe_jaccard=0.80))
        self.assertEqual(d["fork"], "KILL_R15_A0")
        self.assertTrue(d["meaning_dead"])


if __name__ == "__main__":
    unittest.main()
