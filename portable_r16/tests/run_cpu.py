"""CPU suite without pytest. python -m opd_diag is not required."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from test_adc_decomposition import test_recovers_known_components
from test_direct_z import test_unit_norm_and_monotone_kl
from test_icrd_leakage import test_hold_out_entire_state_no_query_leak_into_test_only
from test_icrd_synthetic import test_recovers_state_signal_shuffled_does_not
from test_import_isolation import test_help, test_no_sibling_imports
from test_mount_contract import (
    test_no_credentials_in_tree,
    test_paths_with_spaces,
    test_prepare_idempotent,
    test_q_only_same_width_as_q_state,
    test_refuse_overwrite,
)
from test_resume import test_resume_rejects_changed_index_hash
import tempfile
from pathlib import Path as P


def main() -> None:
    test_no_sibling_imports()
    test_help()
    test_unit_norm_and_monotone_kl()
    test_hold_out_entire_state_no_query_leak_into_test_only()
    test_recovers_state_signal_shuffled_does_not()
    test_recovers_known_components()
    test_q_only_same_width_as_q_state()
    test_no_credentials_in_tree()
    with tempfile.TemporaryDirectory() as td:
        td_p = P(td)
        test_resume_rejects_changed_index_hash(td_p)
        test_paths_with_spaces(td_p / "spaced")
        test_prepare_idempotent(td_p / "prep")
        test_refuse_overwrite(td_p / "ow")
    print("CPU_SUITE_OK")


if __name__ == "__main__":
    main()
