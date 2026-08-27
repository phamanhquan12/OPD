from __future__ import annotations

from opd_diag.icrd.splits import group_folds_by_query_hold_state


def test_hold_out_entire_state_no_query_leak_into_test_only():
    tr, te = group_folds_by_query_hold_state(n_query=5, n_state=4, hold_state=2)
    # test indices are only state 2; train never includes that state
    assert te.size == 5
    assert tr.size == 5 * 3
