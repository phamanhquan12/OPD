from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
for supplemental in (
    Path(r"D:\P1-MAS\.venv\Lib\site-packages"),
    Path(r"D:\vietlaw-graphrag\.venv\Lib\site-packages"),
):
    if supplemental.exists():
        sys.path.append(str(supplemental))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify frozen provenance and run the one permitted shadow H2 analysis."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()

    from candidate_opd.shadow_confirmation import (
        ShadowConfig,
        evaluate_frozen_shadow,
    )

    config = ShadowConfig.from_json(args.config)
    _, analysis = evaluate_frozen_shadow(config, manifest_path=args.manifest)
    print(json.dumps(analysis, indent=2))
    return 0 if analysis["decision"] == "h2_supported_on_shadow" else 2


if __name__ == "__main__":
    raise SystemExit(main())
