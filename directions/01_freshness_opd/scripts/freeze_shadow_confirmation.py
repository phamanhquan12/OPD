from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
for supplemental in (Path(r"D:\P1-MAS\.venv\Lib\site-packages"),):
    if supplemental.exists():
        sys.path.append(str(supplemental))
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Freeze the prospective shadow query/checkpoint provenance without metrics."
    )
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()

    from candidate_opd.shadow_confirmation import (
        ShadowConfig,
        freeze_shadow_manifest,
    )

    config = ShadowConfig.from_json(args.config)
    manifest = freeze_shadow_manifest(
        config,
        config_path=args.config,
        source_root=ROOT,
    )
    print(
        json.dumps(
            {
                "frozen": True,
                "metrics_computed": False,
                "official_test_accessed": False,
                "shadow_sha256": manifest["partitions"]["shadow_sha256"],
                "checkpoints": len(manifest["checkpoints"]),
                "output_dir": config.output_dir,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
