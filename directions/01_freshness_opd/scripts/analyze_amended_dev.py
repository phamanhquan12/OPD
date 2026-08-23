from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _looks_like_test_artifact(path: Path) -> bool:
    for part in path.parts:
        tokens = [token for token in re.split(r"[^a-z0-9]+", part.lower()) if token]
        if "test" in tokens:
            return True
    return False


def _safe_input(path: Path, label: str) -> Path:
    resolved = path.resolve()
    if _looks_like_test_artifact(resolved):
        raise ValueError(f"{label} path appears to be a locked-test artifact: {resolved}")
    return resolved


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run the prospectively amended Candidate-OPD development-only analysis. "
            "This command never loads a dataset or qrels file and rejects non-dev payloads."
        )
    )
    parser.add_argument("results", type=Path, help="Development results JSON")
    parser.add_argument(
        "--invariants",
        type=Path,
        help=(
            "Optional development-only invariant attestation JSON. It must contain "
            "scope=development_only, eval_split=dev, exact_search_passed=true, "
            "provenance_passed=true, leakage_passed=true, and test_data_accessed=false."
        ),
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--replicates", type=int, default=10_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260812)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing this script's amended output; legacy artifacts are never targeted.",
    )
    args = parser.parse_args()

    from candidate_opd.amended_analysis import analyze_amended_development

    results_path = _safe_input(args.results, "Results")
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    invariant_evidence = None
    invariant_path = None
    if args.invariants is not None:
        invariant_path = _safe_input(args.invariants, "Invariant")
        invariant_evidence = json.loads(invariant_path.read_text(encoding="utf-8"))

    analysis = analyze_amended_development(
        payload,
        invariant_evidence=invariant_evidence,
        replicates=args.replicates,
        bootstrap_seed=args.bootstrap_seed,
    )
    analysis["source"] = str(results_path)
    analysis["invariant_source"] = str(invariant_path) if invariant_path else None

    output_path = (
        args.output.resolve()
        if args.output is not None
        else results_path.with_name("amended_dev_analysis.json")
    )
    if _looks_like_test_artifact(output_path):
        raise ValueError(f"Output path appears to target locked-test material: {output_path}")
    if output_path == results_path:
        raise ValueError("Output must not overwrite the input results artifact")
    legacy_analysis_path = results_path.with_name("analysis.json")
    if output_path == legacy_analysis_path:
        raise ValueError(
            "Output must not overwrite the legacy analysis.json artifact; use the "
            "default amended_dev_analysis.json or another new path"
        )
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"Refusing to overwrite existing amended artifact: {output_path}. "
            "Pass --overwrite explicitly or choose a new --output path."
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(analysis, indent=2), encoding="utf-8")
    print(json.dumps(analysis, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
