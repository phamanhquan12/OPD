from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "small_model_objective_benchmark.py"
PROTOCOL = ROOT / "small_model_objective_benchmark_protocol.md"
WRAPPER = ROOT / "scripts" / "colab_session.sh"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assigned_literal(module: ast.Module, name: str):
    for node in module.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(target, ast.Name) and target.id == name for target in targets):
                value = node.value
                if value is None:
                    raise AssertionError(f"{name} has no value")
                return ast.literal_eval(value)
    raise AssertionError(f"Missing assignment {name}")


def main() -> int:
    source = SCRIPT.read_text(encoding="utf-8")
    compile(source, str(SCRIPT), "exec")
    module = ast.parse(source, filename=str(SCRIPT))
    config = assigned_literal(module, "CONFIG")
    build_id = assigned_literal(module, "BUILD_ID")
    candidate = assigned_literal(module, "CANDIDATE_ARM")
    assert config["build_id"] == build_id
    assert candidate == "certified_only_frontier"
    assert config["protocol"] == "paper1_compact_objective_benchmark_v11_20260816"
    assert config["confirmatory"] is False
    assert config["datasets"] == ["nfcorpus", "scifact"]
    assert config["allowed_qrels"] == "train"
    assert config["student_repo"] == "sentence-transformers/all-MiniLM-L6-v2"
    assert len(config["student_revision"]) == 40
    assert config["teacher_repo"] == "cross-encoder/ms-marco-MiniLM-L6-v2"
    assert len(config["teacher_revision"]) == 40
    assert config["protocol_document_sha256"] == sha256_file(PROTOCOL)
    assert config["candidate_k"] > config["served_n"]
    assert config["seeds"] == [13, 17, 23, 29, 31]
    assert config["arms"] == [
        "supervised_only",
        "static_forward_kl",
        "opd_forward_kl",
        "opd_margin_mse",
        "opd_pair_mse",
        "frontier_certified_opd",
        "certified_only_pair_mse",
        "certified_only_frontier",
    ]
    assert config["kd_arms"] == [
        "static_forward_kl",
        "opd_forward_kl",
        "opd_margin_mse",
        "opd_pair_mse",
        "frontier_certified_opd",
        "certified_only_pair_mse",
        "certified_only_frontier",
    ]
    assert config["projected_arms"] == ["frontier_certified_opd", "certified_only_frontier"]
    assert config["certified_only_arms"] == ["certified_only_pair_mse", "certified_only_frontier"]
    assert set(config["kd_arms"]).issubset(config["arms"])
    assert config["frontier_score_step_eta"] == 1.0
    assert config["frontier_projection_steps"] == 8
    assert config["frontier_projection_lr"] == 0.5
    assert config["frontier_projection_lambda"] == 1.0
    assert config["frontier_projection_proximity"] == 0.01
    assert source.count("def kd_objective(") == 1
    assert "def repaired_supervised_loss(" not in source
    assert "mean_write_rate" in source
    assert "certified_only_arms" in source
    assert "validity_routed_opd" not in source
    assert "kendall_tau" not in source
    for marker in (
        "def kd_objective(",
        "def pair_mse_loss(",
        "def pair_mse_per_query(",
        "def margin_mse_per_query(",
        "def label_concordance_gate(",
        "def certified_teacher_target(",
        "def virtual_pair_mse_landing(",
        "def project_score_displacement(",
        "def crossed_bootstrap(",
        "def teacher_validity(",
        "def select_run_root(",
        '"method_claim_eligible"',
        '"certified_only_frontier"',
        "CANDIDATE_ARM",
        "stopgrad",
        "reduction=\"none\"",
    ):
        assert marker in source, marker
    kd_src = source.split("def kd_objective")[1].split("def frontier_residual_per_query")[0]
    assert "pair_mse_loss(student_f, rewritten)" in kd_src
    assert "ordinary_kd +" not in kd_src
    assert "gate * supervised_i" in source
    assert "gate * kd_i" in source
    wrapper = WRAPPER.read_text(encoding="utf-8")
    assert "run-small)" in wrapper
    assert 'SMALL_BENCHMARK_SCRIPT="${ROOT_DIR}/small_model_objective_benchmark.py"' in wrapper
    assert "--timeout" in wrapper
    protocol_text = PROTOCOL.read_text(encoding="utf-8")
    assert "not Jacobian FPD" in protocol_text or "does not validate Jacobian FPD" in protocol_text
    assert "dev/test qrels" in protocol_text and "are prohibited" in protocol_text
    assert "certified_only_frontier" in protocol_text
    assert "write-enable" in protocol_text
    assert "validity_routed_opd" not in protocol_text
    result = {
        "valid": True,
        "script": str(SCRIPT.relative_to(ROOT)),
        "script_sha256": sha256_file(SCRIPT),
        "protocol": str(PROTOCOL.relative_to(ROOT)),
        "protocol_sha256": sha256_file(PROTOCOL),
        "arms": config["arms"],
        "candidate_arm": candidate,
        "seeds": config["seeds"],
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
