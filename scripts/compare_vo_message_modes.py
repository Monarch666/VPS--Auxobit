"""CLI to compare MAVLink ODOMETRY vs VISION_POSITION_SPEED (wire overhead & flight NEES)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from vps.analysis.vio_evaluator import compare_vo_message_modes


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare ODOMETRY vs VISION_POSITION_SPEED offline/bench.")
    parser.add_argument("--csv", default=None, help="Optional recorded flight CSV")
    parser.add_argument("--bin", default=None, help="Optional ArduPilot .bin flight log")
    parser.add_argument("--config", default="config/pi4_imx296.yaml", help="VPS YAML config")
    parser.add_argument("--rate-hz", type=float, default=30.0, help="Target send rate Hz")
    args = parser.parse_args()

    res = compare_vo_message_modes(
        recording_csv=args.csv,
        bin_path=args.bin,
        config_path=args.config,
        rate_hz=args.rate_hz,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

