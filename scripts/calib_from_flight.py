"""Flight-log calibration and EKF frame-alignment automatic checker (`calib_from_flight.py`).

Inspects any ArduPilot `.bin` flight log and outputs:
- Calibration & VIO quality summary (scale, lag/toff, rotation correlation, step histogram)
- Per-switch EKF jump table (logged jump vs simulated EKF-local alignment jump + GPS movement)
- Time series of `(VISP - EKF)` and `(VISP - GPS)` errors + `VPS_SRC / VPS_ALIGN` timeline
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
from pymavlink import mavutil

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from vps.analysis.vio_evaluator import (
    AlignmentReplayResult,
    evaluate_bin_log,
    simulate_ekf_alignment_on_bin,
)
from vps.config import VPSConfig


def _extract_logged_nvf_timeline(bin_path: str | Path) -> Dict[str, List[Tuple[float, float]]]:
    """Read logged `VPS_SRC` and `VPS_ALIGN` NamedValueFloat series from `.bin` if present."""
    conn = mavutil.mavlink_connection(str(bin_path))
    out: Dict[str, List[Tuple[float, float]]] = {"VPS_SRC": [], "VPS_ALIGN": [], "VPS_DRIFT": [], "VPS_YAWJ": []}
    while True:
        msg = conn.recv_match(type=["NVAL"], blocking=False)
        if msg is None:
            break
        nm = str(getattr(msg, "Name", "")).strip("\x00 ")
        if nm in out:
            out[nm].append((float(msg.TimeUS) * 1e-6, float(msg.Value)))
    return out


def _print_alignment_report(res: AlignmentReplayResult, logged_nvf: Dict[str, List[Tuple[float, float]]]) -> None:
    print(f"\n=== EKF Frame-Alignment Check: {Path(res.path).name} ===")
    print(
        f"TotalSwitches={res.total_switches}  "
        f"ToVPS(stat={res.to_vps_stationary_count}): maxLogged={res.to_vps_stationary_max_logged_jump_m:.2f}m -> maxSim={res.to_vps_stationary_max_sim_jump_m:.2f}m (limit<1.5m: {'N/A' if res.total_switches == 0 else ('PASS' if res.to_vps_pass else 'FAIL')}) | "
        f"ToGPS(stat={res.to_gps_stationary_count}): maxLogged={res.to_gps_stationary_max_logged_jump_m:.2f}m -> maxSim={res.to_gps_stationary_max_sim_jump_m:.2f}m (limit<3.0m: {'N/A' if res.total_switches == 0 else ('PASS' if res.to_gps_pass else 'FAIL')})"
    )
    print(
        f"MovingSwitches={res.moving_switch_count}  YawJumps={res.yaw_jumps_detected}  "
        f"OdomGaps={res.sim_odom_gaps}  OVERALL={'NO_SWITCHES_GPS_ONLY' if res.total_switches == 0 else ('PASS' if res.overall_pass else 'FAIL')}"
    )
    print("\nIdx    Time(s)  Switch       Logged(m)  Sim(m)  VISP-EKF  GPSMv(m)  LegDisp(m)  Class     AlnPre  Warn  RstC  Pass")
    for s in res.switches:
        cls_tag = "STAT" if s.stationary_leg else ("MOVE_SW" if not s.stationary_at_switch else "MOVE_LEG")
        print(
            f"{s.index:3d}  {s.t_s:8.2f}  {s.direction:<11s}  {s.logged_jump_m:9.2f}  {s.sim_jump_m:6.2f}  "
            f"{s.visp_minus_ekf_m:8.2f}  {s.gps_move_sw_m:8.2f}  {s.vps_leg_disp_m:10.2f}  "
            f"{cls_tag:<8s}  {'Y' if s.sim_aligned_before_sw else 'N':<6s}  {'Y' if s.drift_warn_fired else 'N':<4s}  "
            f"{s.reset_counter_after:4d}  {'PASS' if s.passed else 'FAIL'}"
        )

    set1_m = res.ekf_src_set == 1
    set3_m = res.ekf_src_set == 3
    print("\nError Time-Series Summary (p50 / p95 / max):")
    for lbl, arr in (
        ("VISP - EKF_local", res.visp_minus_ekf_m),
        ("VISP - GPS_in_EKF", res.visp_minus_gps_m),
        ("SIM_POS - GPS_in_EKF", res.sim_minus_ekf_m),
    ):
        if arr.size == 0:
            continue
        p50, p95, mx = np.percentile(arr, [50.0, 95.0, 100.0])
        s1_p95 = float(np.percentile(arr[set1_m], 95.0)) if np.any(set1_m) else 0.0
        s3_p95 = float(np.percentile(arr[set3_m], 95.0)) if np.any(set3_m) else 0.0
        print(f"  {lbl:<18s}: all=({p50:.2f} / {p95:.2f} / {mx:.2f} m)  Set1_p95={s1_p95:.2f}m  Set3_p95={s3_p95:.2f}m")

    # Error as % of distance travelled (GPS lag-compensated route metrics)
    if res.series_t.size >= 10:
        from vps.analysis.vio_evaluator import _fit_2d_similarity, extract_flight_data

        fl = extract_flight_data(res.path)
        if fl.gps_t.size >= 10:
            gn_c = np.interp(res.series_t + 0.20, fl.gps_t, fl.gps_n)
            ge_c = np.interp(res.series_t + 0.20, fl.gps_t, fl.gps_e)
            cum_dist = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(gn_c), np.diff(ge_c)))])
            mask_d = cum_dist >= 5.0
            if np.any(mask_d):
                pct_visp = 100.0 * res.visp_minus_gps_m[mask_d] / cum_dist[mask_d]
                pct_sim = 100.0 * res.sim_minus_ekf_m[mask_d] / cum_dist[mask_d]
                print(
                    f"\nRoute Error (% of distance travelled >=5m, total={cum_dist[-1]:.1f}m, GPS+0.20s): "
                    f"VISP mean={float(np.mean(pct_visp)):.2f}% max={float(np.max(pct_visp)):.2f}% end={float(pct_visp[-1]):.2f}% | "
                    f"SIM mean={float(np.mean(pct_sim)):.2f}% max={float(np.max(pct_sim)):.2f}% end={float(pct_sim[-1]):.2f}%"
                )
        # Per-segment velocity scale / rotation fit (stationary/Set1 vs Set3)
        if fl.visv_t.size >= 20 and fl.gps_t.size >= 10:
            gvn_v = np.interp(fl.visv_t + 0.20, fl.gps_t, fl.gps_vn)
            gve_v = np.interp(fl.visv_t + 0.20, fl.gps_t, fl.gps_ve)
            src_v = np.round(np.interp(fl.visv_t, res.series_t, res.ekf_src_set)).astype(np.int32)
            print("Per-Segment Best-Fit Scale & Rotation (VISV vs GPS+0.20s):")
            for seg_src in (1, 3):
                m_s = (src_v == seg_src) & (np.hypot(gvn_v, gve_v) >= 0.4)
                if int(np.sum(m_s)) >= 15:
                    rot_d, scl = _fit_2d_similarity(
                        np.column_stack([fl.visv_vx[m_s], fl.visv_vy[m_s]]),
                        np.column_stack([gvn_v[m_s], gve_v[m_s]]),
                    )
                    print(f"  Set {seg_src} (n={int(np.sum(m_s)):4d}): scale={scl:.3f} rot={rot_d:+.2f}deg")

    # Timeline of simulated VPS_SRC / VPS_ALIGN intervals
    print("\nVPS_SRC / VPS_ALIGN Timeline Summary:")
    if res.series_t.size > 0:
        src = res.sim_src_set
        aln = res.sim_aligned.astype(np.int32)
        chg = np.where((np.diff(src) != 0) | (np.diff(aln) != 0))[0] + 1
        bounds = [0, *chg.tolist(), int(res.series_t.size)]
        for a, b in zip(bounds[:-1], bounds[1:]):
            dt = float(res.series_t[b - 1] - res.series_t[a])
            if dt < 0.2 and (b - a) < 5:
                continue
            print(
                f"  t=[{res.series_t[a]:6.1f} .. {res.series_t[b - 1]:6.1f}s] ({dt:5.1f}s) "
                f"VPS_SRC={int(src[a])} VPS_ALIGN={int(aln[a])} maxDrift={float(np.max(res.sim_drift_m[a:b])):.2f}m"
            )
    if logged_nvf["VPS_SRC"] or logged_nvf["VPS_ALIGN"]:
        print(
            f"  Logged NVAL counts in .bin: VPS_SRC={len(logged_nvf['VPS_SRC'])}, "
            f"VPS_ALIGN={len(logged_nvf['VPS_ALIGN'])}, VPS_DRIFT={len(logged_nvf['VPS_DRIFT'])}, VPS_YAWJ={len(logged_nvf['VPS_YAWJ'])}"
        )


def _export_timeseries_csv(
    csv_path: Path,
    res: AlignmentReplayResult,
    logged_nvf: Dict[str, List[Tuple[float, float]]],
) -> None:
    src_log_t = np.array([x[0] for x in logged_nvf["VPS_SRC"]], dtype=np.float64)
    src_log_v = np.array([x[1] for x in logged_nvf["VPS_SRC"]], dtype=np.float64)
    aln_log_t = np.array([x[0] for x in logged_nvf["VPS_ALIGN"]], dtype=np.float64)
    aln_log_v = np.array([x[1] for x in logged_nvf["VPS_ALIGN"]], dtype=np.float64)

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "t_s",
                "ekf_src_set",
                "sim_src_set",
                "sim_aligned",
                "visp_minus_ekf_m",
                "visp_minus_gps_m",
                "sim_minus_ekf_m",
                "sim_drift_m",
                "sim_pos_std_m",
                "sim_reset_counter",
                "logged_vps_src",
                "logged_vps_align",
            ]
        )
        for i in range(res.series_t.size):
            t_i = float(res.series_t[i])
            ls = ""
            la = ""
            if src_log_t.size > 0:
                idx = int(np.searchsorted(src_log_t, t_i, side="right")) - 1
                if idx >= 0 and abs(t_i - float(src_log_t[idx])) < 5.0:
                    ls = f"{int(round(src_log_v[idx]))}"
            if aln_log_t.size > 0:
                idx = int(np.searchsorted(aln_log_t, t_i, side="right")) - 1
                if idx >= 0 and abs(t_i - float(aln_log_t[idx])) < 5.0:
                    la = f"{int(round(aln_log_v[idx]))}"
            writer.writerow(
                [
                    f"{t_i:.3f}",
                    int(res.ekf_src_set[i]),
                    int(res.sim_src_set[i]),
                    int(bool(res.sim_aligned[i])),
                    f"{float(res.visp_minus_ekf_m[i]):.4f}",
                    f"{float(res.visp_minus_gps_m[i]):.4f}",
                    f"{float(res.sim_minus_ekf_m[i]):.4f}",
                    f"{float(res.sim_drift_m[i]):.4f}",
                    f"{float(res.sim_pos_std_m[i]):.4f}",
                    int(res.sim_reset_counter[i]),
                    ls,
                    la,
                ]
            )


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Calibrate/check VIO & EKF frame alignment from flight .bin log(s).")
    parser.add_argument("bins", nargs="+", help="Path(s) to ArduPilot .bin files")
    parser.add_argument("--config", default="config/pi4_imx296.yaml", help="Optional YAML config path")
    parser.add_argument("--csv-out", default="", help="Optional CSV output path for time-series (first/last .bin)")
    parser.add_argument("--json-out", default="", help="Optional JSON output path for alignment + calibration summary")
    parser.add_argument("--check", action="store_true", help="Exit non-zero if alignment jump acceptance fails")
    args = parser.parse_args(argv)

    cfg_p = Path(args.config)
    vcfg = VPSConfig.from_yaml(cfg_p) if cfg_p.is_file() else None
    all_ok = True
    json_results = []
    for idx, bp in enumerate(args.bins):
        eval_rep = evaluate_bin_log(bp)
        align_rep = simulate_ekf_alignment_on_bin(bp, cfg=vcfg)
        logged_nvf = _extract_logged_nvf_timeline(bp)
        print(
            f"\n=== Flight Calibration Summary: {Path(bp).name} ===\n"
            f"Duration={eval_rep.duration_s:.1f}s  MaxH={eval_rep.max_height_m:.1f}m  "
            f"Scale={eval_rep.disp_scale_median:.3f} (err={eval_rep.disp_scale_error_pct:.2f}%)  "
            f"CalTOFF={eval_rep.calibrated_toff_ms:+.1f}ms  MaxStep={eval_rep.step_hist.max_step_m:.3f}m"
        )
        _print_alignment_report(align_rep, logged_nvf)
        all_ok = all_ok and align_rep.overall_pass
        json_results.append(
            {
                "calibration": eval_rep.to_dict(),
                "alignment_replay": align_rep.to_dict(),
            }
        )
        if args.csv_out and idx == len(args.bins) - 1:
            _export_timeseries_csv(Path(args.csv_out), align_rep, logged_nvf)
            print(f"Wrote time-series CSV: {args.csv_out}")

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(json_results, indent=2), encoding="utf-8")
        print(f"Wrote JSON report: {args.json_out}")

    if args.check and not all_ok:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
