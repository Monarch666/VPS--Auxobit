"""CLI utility to analyze an ArduPilot .bin DataFlash log and enforce field completeness."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vps.analysis.bin_analyzer import analyze_bin_log


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze FC .bin log for VPS evaluation")
    parser.add_argument("bin_file", help="Path to ArduPilot .bin DataFlash file")
    parser.add_argument("--out-dir", default="reports/bin_analysis", help="Directory for plots & JSON summary")
    parser.add_argument("--rc-ch", type=int, default=None, help="Optional RC switch channel index (e.g. 8)")
    parser.add_argument("--strict", action="store_true", help="Exit non-zero if required VPS .bin fields missing")
    args = parser.parse_args(argv)

    res = analyze_bin_log(args.bin_file, out_dir=args.out_dir, rc_switch_channel=args.rc_ch)
    comp = res.completeness
    print(f"BIN: {res.bin_path} (duration={res.duration_s:.1f}s)")
    print(f"Completeness: {'PASS' if comp.is_complete else 'INCOMPLETE'}")
    if comp.missing_messages:
        print(f"  Missing messages: {comp.missing_messages}")
    if comp.missing_nvf_keys:
        print(f"  Missing NVF keys: {comp.missing_nvf_keys}")
    print(
        f"Metrics: EKF_vs_GPS_RMSE={res.gps_vs_ekf_rmse_m:.2f}m | "
        f"VPS_Window_RMSE={res.vps_window_ekf_vs_gps_rmse_m:.2f}m | "
        f"Drift={res.vps_drift_m_per_min:.2f}m/min | Switches={res.switch_events_s}"
    )
    if res.plot_path:
        print(f"Plot saved: {res.plot_path}")

    if args.strict and not comp.is_complete:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

