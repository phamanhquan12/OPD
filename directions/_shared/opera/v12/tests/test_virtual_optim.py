"""Virtual AdamW must match a cloned PyTorch AdamW step within the frozen atol."""

from __future__ import annotations

import unittest

import torch
import torch.nn as nn

from opera.v12.config import VIRTUAL_ADAMW_ATOL
from opera.v12.virtual_optim import (
    assert_close,
    clone_adamw_step,
    functional_step_from_live,
    make_adamw,
    max_abs_diff,
)


class TestVirtualAdamW(unittest.TestCase):
    def test_linear_three_steps(self):
        torch.manual_seed(0)
        m = nn.Linear(16, 8)
        opt = make_adamw(list(m.parameters()), lr=1e-5, weight_decay=0.01)
        x = torch.randn(4, 16)
        y = torch.randn(4, 8)
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            loss = ((m(x) - y) ** 2).mean()
            loss.backward()
            func = functional_step_from_live(list(m.parameters()), opt, clip_norm=1.0)
            clone = clone_adamw_step(m, opt, loss, clip_norm=1.0)
            err = max_abs_diff(func, clone)
            self.assertLessEqual(err, VIRTUAL_ADAMW_ATOL, msg=f"max_abs={err}")
            torch.nn.utils.clip_grad_norm_(list(m.parameters()), 1.0)
            opt.step()

    def test_fails_if_disagree(self):
        a = [torch.zeros(3)]
        b = [torch.ones(3)]
        with self.assertRaises(AssertionError):
            assert_close(a, b, atol=1e-8)


if __name__ == "__main__":
    unittest.main()
