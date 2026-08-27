from __future__ import annotations

from opd_diag.metrics import binary_ndcg


def ndcg_at_10(ranks, gold_sets):
    return binary_ndcg(ranks, gold_sets, k=10)
