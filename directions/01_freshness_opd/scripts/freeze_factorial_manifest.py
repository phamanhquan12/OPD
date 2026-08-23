from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from candidate_opd.shadow_confirmation import sha256_file, sha256_tree

ITEMS = [
    ("protocol", "factorial_age_kd_preregistered_protocol_2026-08-12.md", "file"),
    ("conclusion", "factorial_age_kd_study_conclusion_2026-08-12.md", "file"),
    ("config_factorial_nfcorpus", "configs/factorial_nfcorpus_20260812.json", "file"),
    ("config_factorial_scifact", "configs/factorial_scifact_20260812.json", "file"),
    ("config_support_nfcorpus", "configs/support_nfcorpus_20260812.json", "file"),
    ("config_ann_nfcorpus", "configs/ann_nfcorpus_20260812.json", "file"),
    ("config_lagsweep_e2", "configs/lagsweep_nfcorpus_e2.json", "file"),
    ("config_lagsweep_e3", "configs/lagsweep_nfcorpus_e3.json", "file"),
    ("results_factorial_nfcorpus", "artifacts/factorial_nfcorpus_20260812/results.json", "file"),
    ("results_factorial_scifact", "artifacts/factorial_scifact_20260812/results.json", "file"),
    ("results_support_nfcorpus", "artifacts/support_nfcorpus_20260812/results.json", "file"),
    ("results_ann_nfcorpus", "artifacts/ann_nfcorpus_20260812/results.json", "file"),
    ("results_lagsweep_e2", "artifacts/lagsweep_nfcorpus_e2_20260812/results.json", "file"),
    ("results_lagsweep_e3", "artifacts/lagsweep_nfcorpus_e3_20260812/results.json", "file"),
    ("decisive_analysis", "artifacts/decisive_study_analysis_20260812.json", "file"),
    ("pilot_module", "src/candidate_opd/pilot.py", "file"),
    ("factorial_analysis_module", "src/candidate_opd/factorial_analysis.py", "file"),
    ("ann_module", "src/candidate_opd/ann.py", "file"),
    ("stats_module", "src/candidate_opd/stats.py", "file"),
    ("student_model_tree", "models/ms-marco-MiniLM-L-6-v2", "tree"),
]


def main() -> int:
    records = []
    for name, rel, kind in ITEMS:
        path = ROOT / rel
        digest = sha256_tree(path) if kind == "tree" else sha256_file(path)
        records.append({"name": name, "kind": kind, "path": rel, "sha256": digest})
    manifest = {
        "schema_version": 1,
        "family": "factorial_age_x_kd_20260812",
        "device": "cpu",
        "torch_version_note": "2.13.0+cpu; CPU float32 training; prior GPU pilot used autocast fp16 for encoding only",
        "official_test_accessed": False,
        "official_test_remains_locked": True,
        "independent_retraining": True,
        "frozen_teacher_budget_per_kd_arm_per_seed": 18432,
        "seeds": [13, 17, 23, 29, 31],
        "confirmatory_endpoint": "within-train shadow2 (train qrels only)",
        "artifacts": records,
    }
    out = ROOT / "artifacts/factorial_age_kd_frozen_manifest_20260812.json"
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    sidecar = out.with_suffix(".sha256")
    sidecar.write_text(sha256_file(out) + "\n", encoding="utf-8")
    print("manifest", out)
    print("manifest_sha256", sha256_file(out))
    for r in records:
        print(f"  {r['name']:<28} {r['sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())