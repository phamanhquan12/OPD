"""Refuse to ship a training rule that consumes qrels or an SFT term."""

from __future__ import annotations

import unittest
from pathlib import Path

V12 = Path(__file__).resolve().parents[1]


class TestNoLabelTraining(unittest.TestCase):
    def test_opd_loss_has_no_qrels(self):
        src = (V12 / "engine.py").read_text(encoding="utf-8")
        # the OPD loss helper must not mention labels
        start = src.index("def opd_loss")
        chunk = src[start:start + 400]
        self.assertNotIn("qrel", chunk.lower())
        self.assertNotIn("sft", chunk.lower())
        self.assertNotIn("ce_loss", chunk.lower())

    def test_train_loop_does_not_load_qrels(self):
        src = (V12 / "train.py").read_text(encoding="utf-8")
        self.assertNotIn("load_eval_qrels", src)
        self.assertNotIn("contrastive", src.lower())
        self.assertIn("No qrels", src.split("\n")[0] + src.split("\n")[1] + src.split("\n")[2])
