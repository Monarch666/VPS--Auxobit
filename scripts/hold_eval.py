"""Spot-hold & braking performance evaluator (`hold_eval.py`) for ArduPilot `.bin` logs.

Finds stick-centred airborne stretches per EKF source set (`Set 1 = GPS`, `Set 3 = VPS`)
and reports true drift vs GPS, EKF-vs-GPS velocity error, vision-vs-EKF velocity error,
controller position error (`PSCN`/`PSCE`), braking distance after stick release, and
PASS/FAIL against targets: hold <= 1.0 m, EKF vel RMS < 0.20 m/s, braking <= 1.5x GPS.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
from pymavlink import mavutil

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from vps.mavlink.frame_alignment import wgs84_delta_ned_m


@dataclass
class HoldStretchReport:
    source_set: int
    source_label: str
    t_start_s: float
    t_end_s: float
    duration_s: float
    max_drift_m: float
    end_drift_m: float
    mean_speed_mps: float
    ekf_vel_err_rms_mps: float
    vis_vel_err_rms_mps: float
    ctrl_pos_err_rms_m: float
    entry_speed_mps: float
    braking_dist_m: float
    hold_pass: bool
    vel_pass: bool


def evaluate_hold_from_bin(
    bin_path: str | Path,
    min_stretch_s: float = 4.0,
    stick_deadband_us: int = 35,
    gps_lag_s: float = 0.20,
) -> Dict[str, object]:
    p = Path(bin_path)
    if not p.is_file():
        raise FileNotFoundError(f"Flight .bin not found: {p}")

    conn = mavutil.mavlink_connection(str(p))
    orgn_lat: Optional[float] = None
    orgn_lon: Optional[float] = None
    gps_rows: List[Tuple[float, float, float, float, float]] = []
    xkf_rows: List[Tuple[float, float, float, float, float, float]] = []
    xkfs_rows: List[Tuple[float, int]] = []
    rc_rows: List[Tuple[float, int, int, int]] = []
    visv_rows: List[Tuple[float, float, float]] = []
    pscn_rows: List[Tuple[float, float]] = []
    psce_rows: List[Tuple[float, float]] = []

    while True:
        msg = conn.recv_match(type=["ORGN", "GPS", "XKF1", "XKFS", "RCIN", "VISV", "PSCN", "PSCE"], blocking=False)
        if msg is None:
            break
        tp = msg.get_type()
        t_s = float(getattr(msg, "TimeUS", 0.0)) * 1e-6
        if tp == "ORGN":
            la, lo = float(getattr(msg, "Lat", 0.0)), float(getattr(msg, "Lng", 0.0))
            if abs(la) > 1e-5 and abs(lo) > 1e-5 and (orgn_lat is None or int(getattr(msg, "Type", 0)) == 1):
                orgn_lat, orgn_lon = la, lo
        elif tp == "GPS" and int(getattr(msg, "I", 0)) == 0 and int(getattr(msg, "Status", 0)) >= 3:
            la, lo = float(msg.Lat), float(msg.Lng)
            if abs(la) > 1e-5 and abs(lo) > 1e-5:
                if orgn_lat is None:
                    orgn_lat, orgn_lon = la, lo
                crs = math.radians(float(msg.GCrs))
                spd = float(msg.Spd)
                gps_rows.append((t_s, la, lo, spd * math.cos(crs), spd * math.sin(crs)))
        elif tp == "XKF1" and int(getattr(msg, "C", 0)) == 0:
            xkf_rows.append((t_s, float(msg.PN), float(msg.PE), max(0.0, -float(msg.PD)), float(msg.VN), float(msg.VE)))
        elif tp == "XKFS" and int(getattr(msg, "C", 0)) == 0:
            xkfs_rows.append((t_s, int(msg.SS)))
        elif tp == "RCIN":
            rc_rows.append((t_s, int(getattr(msg, "C1", 1500)), int(getattr(msg, "C2", 1500)), int(getattr(msg, "C4", 1500))))
        elif tp == "VISV":
            visv_rows.append((t_s, float(msg.VX), float(msg.VY)))
        elif tp == "PSCN":
            pscn_rows.append((t_s, float(getattr(msg, "TPN", 0.0)) - float(getattr(msg, "PN", 0.0))))
        elif tp == "PSCE":
            psce_rows.append((t_s, float(getattr(msg, "TPE", 0.0)) - float(getattr(msg, "PE", 0.0))))

    if not gps_rows or not xkf_rows or not rc_rows:
        raise ValueError(f"Log {p.name} missing required GPS/XKF1/RCIN streams")
    if orgn_lat is None or orgn_lon is None:
        orgn_lat, orgn_lon = gps_rows[0][1], gps_rows[0][2]

    gt = np.array([r[0] for r in gps_rows], dtype=np.float64)
    g_ne = np.array([wgs84_delta_ned_m(r[1], r[2], orgn_lat, orgn_lon) for r in gps_rows], dtype=np.float64)
    gn, ge = g_ne[:, 0], g_ne[:, 1]
    gvn = np.array([r[3] for r in gps_rows], dtype=np.float64)
    gve = np.array([r[4] for r in gps_rows], dtype=np.float64)

    xkf = np.array(xkf_rows, dtype=np.float64)
    xt, xn, xe, xh, xvn, xve = xkf[:, 0], xkf[:, 1], xkf[:, 2], xkf[:, 3], xkf[:, 4], xkf[:, 5]
    rc = np.array(rc_rows, dtype=np.float64)
    rt, rc1, rc2, rc4 = rc[:, 0], rc[:, 1], rc[:, 2], rc[:, 3]

    if xkfs_rows:
        xkfs = np.array(xkfs_rows, dtype=np.float64)
        ss_x = np.round(np.interp(xt, xkfs[:, 0], xkfs[:, 1])).astype(np.int32) + 1
    else:
        ss_x = np.ones(xt.size, dtype=np.int32)

    if visv_rows:
        vv = np.array(visv_rows, dtype=np.float64)
        vt, vvx, vvy = vv[:, 0], vv[:, 1], vv[:, 2]
    else:
        vt, vvx, vvy = np.zeros(0), np.zeros(0), np.zeros(0)

    if pscn_rows and psce_rows:
        pn_a = np.array(pscn_rows, dtype=np.float64)
        pe_a = np.array(psce_rows, dtype=np.float64)
        psc_t = pn_a[:, 0]
        psc_err = np.hypot(pn_a[:, 1], np.interp(psc_t, pe_a[:, 0], pe_a[:, 1]))
    else:
        psc_t, psc_err = np.zeros(0), np.zeros(0)

    # Identify centred airborne samples on Set 1 or Set 3
    c1_x = np.interp(xt, rt, rc1)
    c2_x = np.interp(xt, rt, rc2)
    c4_x = np.interp(xt, rt, rc4)
    centred = (
        (xh >= 2.0)
        & (np.abs(c1_x - 1500.0) <= stick_deadband_us)
        & (np.abs(c2_x - 1500.0) <= stick_deadband_us)
        & (np.abs(c4_x - 1500.0) <= max(45, stick_deadband_us))
        & ((ss_x == 1) | (ss_x == 3))
    )

    stretches: List[HoldStretchReport] = []
    idx = 0
    while idx < xt.size:
        if not centred[idx]:
            idx += 1
            continue
        j = idx + 1
        src = int(ss_x[idx])
        while j < xt.size and centred[j] and int(ss_x[j]) == src:
            j += 1
        dur = float(xt[j - 1] - xt[idx])
        if dur >= min_stretch_s:
            ts = xt[idx:j]
            # Use GPS lag-compensated timestamps for ground-truth velocity/drift
            gn_i = np.interp(ts + gps_lag_s, gt, gn)
            ge_i = np.interp(ts + gps_lag_s, gt, ge)
            gvn_i = np.interp(ts + gps_lag_s, gt, gvn)
            gve_i = np.interp(ts + gps_lag_s, gt, gve)

            # Settle reference 0.5 s after brake peak or use start point
            drift_vec = np.hypot(gn_i - gn_i[0], ge_i - ge_i[0])
            max_drift = float(np.max(drift_vec))
            end_drift = float(drift_vec[-1])
            mean_spd = float(np.mean(np.hypot(gvn_i, gve_i)))
            ekf_verr = float(np.sqrt(np.mean((xvn[idx:j] - gvn_i) ** 2 + (xve[idx:j] - gve_i) ** 2)))

            if vt.size >= 5:
                m_v = (vt >= ts[0]) & (vt <= ts[-1])
                if int(np.sum(m_v)) >= 5:
                    ex_vn = np.interp(vt[m_v], ts, xvn[idx:j])
                    ex_ve = np.interp(vt[m_v], ts, xve[idx:j])
                    vis_verr = float(np.sqrt(np.mean((vvx[m_v] - ex_vn) ** 2 + (vvy[m_v] - ex_ve) ** 2)))
                else:
                    vis_verr = 0.0
            else:
                vis_verr = 0.0

            if psc_t.size >= 5:
                m_p = (psc_t >= ts[0]) & (psc_t <= ts[-1])
                ctrl_rms = float(np.sqrt(np.mean(psc_err[m_p] ** 2))) if np.any(m_p) else 0.0
            else:
                ctrl_rms = 0.0

            entry_spd = float(math.hypot(float(gvn_i[0]), float(gve_i[0])))
            # Braking distance = distance moved while decelerating from entry speed down below 0.35 m/s
            g_spd = np.hypot(gvn_i, gve_i)
            low_idx = np.where(g_spd < 0.35)[0]
            brake_d = float(drift_vec[low_idx[0]]) if low_idx.size > 0 else max_drift

            stretches.append(
                HoldStretchReport(
                    source_set=src,
                    source_label="GPS" if src == 1 else "VPS",
                    t_start_s=float(ts[0]),
                    t_end_s=float(ts[-1]),
                    duration_s=dur,
                    max_drift_m=max_drift,
                    end_drift_m=end_drift,
                    mean_speed_mps=mean_spd,
                    ekf_vel_err_rms_mps=ekf_verr,
                    vis_vel_err_rms_mps=vis_verr,
                    ctrl_pos_err_rms_m=ctrl_rms,
                    entry_speed_mps=entry_spd,
                    braking_dist_m=brake_d,
                    hold_pass=bool(max_drift <= 1.0),
                    vel_pass=bool(ekf_verr < 0.20),
                )
            )
        idx = j

    gps_st = [s for s in stretches if s.source_set == 1]
    vps_st = [s for s in stretches if s.source_set == 3]
    gps_brk_med = float(np.median([s.braking_dist_m for s in gps_st])) if gps_st else 0.0
    vps_brk_med = float(np.median([s.braking_dist_m for s in vps_st])) if vps_st else 0.0
    brake_ratio = (vps_brk_med / gps_brk_med) if gps_brk_med > 0.05 else 1.0

    vps_slow = [s for s in vps_st if s.entry_speed_mps < 0.8]
    summary = {
        "path": str(p),
        "gps_stretches": len(gps_st),
        "vps_stretches": len(vps_st),
        "gps_median_drift_m": round(float(np.median([s.max_drift_m for s in gps_st])), 3) if gps_st else None,
        "vps_median_drift_m": round(float(np.median([s.max_drift_m for s in vps_st])), 3) if vps_st else None,
        "vps_slow_median_drift_m": round(float(np.median([s.max_drift_m for s in vps_slow])), 3) if vps_slow else None,
        "gps_ekf_vel_err_rms_mps": round(float(np.median([s.ekf_vel_err_rms_mps for s in gps_st])), 3) if gps_st else None,
        "vps_ekf_vel_err_rms_mps": round(float(np.median([s.ekf_vel_err_rms_mps for s in vps_st])), 3) if vps_st else None,
        "vps_vis_vel_err_rms_mps": round(float(np.median([s.vis_vel_err_rms_mps for s in vps_st])), 3) if vps_st else None,
        "vps_ctrl_pos_err_rms_m": round(float(np.median([s.ctrl_pos_err_rms_m for s in vps_st])), 3) if vps_st else None,
        "gps_braking_median_m": round(gps_brk_med, 3),
        "vps_braking_median_m": round(vps_brk_med, 3),
        "braking_ratio_vs_gps": round(brake_ratio, 3),
        "pass_hold_lt_1m": bool(vps_slow and max(s.max_drift_m for s in vps_slow) <= 1.0),
        "pass_ekf_vel_lt_0_2": bool(vps_st and float(np.median([s.ekf_vel_err_rms_mps for s in vps_st])) < 0.20),
        "pass_braking_1_5x_gps": bool(brake_ratio <= 1.5),
        "stretches": [asdict(s) for s in stretches],
    }
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate spot-hold & braking performance from .bin logs.")
    ap.add_argument("bins", nargs="+", help="Path(s) to ArduPilot .bin files")
    ap.add_argument("--json-out", default="", help="Optional JSON output path")
    ap.add_argument("--check", action="store_true", help="Exit non-zero if hold/vel/braking checks fail")
    args = ap.parse_args(argv)

    reports = []
    all_pass = True
    for bp in args.bins:
        rep = evaluate_hold_from_bin(bp)
        reports.append(rep)
        all_pass = all_pass and rep["pass_hold_lt_1m"] and rep["pass_ekf_vel_lt_0_2"] and rep["pass_braking_1_5x_gps"]
        print(f"\n=== Spot-Hold Evaluation: {Path(bp).name} ===")
        print(
            f"GPS stretches={rep['gps_stretches']} (medDrift={rep['gps_median_drift_m']}m, ekfVelErr={rep['gps_ekf_vel_err_rms_mps']}m/s, brake={rep['gps_braking_median_m']}m) | "
            f"VPS stretches={rep['vps_stretches']} (medDrift={rep['vps_median_drift_m']}m, slowMed={rep['vps_slow_median_drift_m']}m, "
            f"ekfVelErr={rep['vps_ekf_vel_err_rms_mps']}m/s, visVelErr={rep['vps_vis_vel_err_rms_mps']}m/s, "
            f"ctrlErr={rep['vps_ctrl_pos_err_rms_m']}m, brakeRatio={rep['braking_ratio_vs_gps']}x)"
        )
        print(
            f"Checks: hold<=1m:{'PASS' if rep['pass_hold_lt_1m'] else 'FAIL'}  "
            f"ekfVel<0.2:{'PASS' if rep['pass_ekf_vel_lt_0_2'] else 'FAIL'}  "
            f"brake<=1.5x:{'PASS' if rep['pass_braking_1_5x_gps'] else 'FAIL'}"
        )
        for s in rep["stretches"]:
            print(
                f"  [{s['source_label']}] {s['t_start_s']:6.1f}..{s['t_end_s']:6.1f}s ({s['duration_s']:4.1f}s) "
                f"maxDrf={s['max_drift_m']:5.2f}m endDrf={s['end_drift_m']:5.2f}m spd={s['mean_speed_mps']:4.2f}m/s "
                f"ekfV={s['ekf_vel_err_rms_mps']:4.2f} visV={s['vis_vel_err_rms_mps']:4.2f} ctrl={s['ctrl_pos_err_rms_m']:4.2f}m "
                f"v0={s['entry_speed_mps']:4.2f} brk={s['braking_dist_m']:4.2f}m"
            )

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(reports, indent=2), encoding="utf-8")

    if args.check and not all_pass:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

