"""CLI to replay recorded VPS grayscale JPEGs/AVI + telemetry offline and compare against GPS truth."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from vps.analysis.vio_evaluator import replay_recorded_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description="Replay recorded VPS flight frames/CSV offline.")
    parser.add_argument("--csv", required=True, help="Path to flight_YYYYMMDD_HHMMSS.csv recording metadata")
    parser.add_argument("--bin", default=None, help="Optional ArduPilot .bin flight log for GPS truth comparison")
    parser.add_argument("--config", default="config/pi4_imx296.yaml", help="VPS YAML config")
    parser.add_argument("--legacy", action="store_true", help="Evaluate legacy estimator instead of new anchor estimator")
    parser.add_argument("--time-shift-s", type=float, default=None, help="Manual seconds offset (t_bin - t_rec)")
    args = parser.parse_args()

    res = replay_recorded_dataset(
        recording_csv=args.csv,
        bin_path=args.bin,
        config_path=args.config,
        use_new_estimator=not args.legacy,
        time_shift_s=args.time_shift_s,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

