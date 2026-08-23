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
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()

    from candidate_opd.pilot import PilotConfig, run_pilot

    config = PilotConfig.from_json(args.config)
    result = run_pilot(config)
    print(
        json.dumps(
            {
                "completed": True,
                "runs": len(result["results"]),
                "output_dir": config.output_dir,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

