"""ArduPilot DataFlash (.bin) verifier for VPS flight and bench validation.

Uses pymavlink DFReader (`mavutil.mavlink_connection`), discovers VISP/VISV/VISO
columns dynamically from `FMT` records, verifies continuity while armed (fails if
VISP/VISV stop or gap for > 1.0 s while armed and reports exact timestamps), checks
EKF variance/failsafe events, NVAL diagnostics, parameters, and motion consistency.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, asdict
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pymavlink import mavutil


@dataclass(frozen=True)
class CheckVerdict:
    """Single PASS/FAIL verification check result."""

    name: str
    passed: bool
    reason: str


@dataclass(frozen=True)
class ArmedContinuityResult:
    """Result of checking VISP/VISV continuity across armed flight intervals."""

    armed_intervals_s: List[Tuple[float, float]]
    max_gap_armed_s: float
    stop_events: List[Dict[str, Any]]
    passed: bool
    reason: str


@dataclass(frozen=True)
class BinVerifyReport:
    """Complete structured report returned by `verify_bin()`."""

    bin_path: str
    passed: bool
    time_range_s: Tuple[float, float]
    duration_s: float
    vis_fmt_fields: Dict[str, List[str]]
    vis_counts: Dict[str, int]
    vis_rates_hz: Dict[str, float]
    armed_continuity: ArmedContinuityResult
    nval_counts: Dict[str, int]
    xkfs_transitions: List[Tuple[float, int]]
    ekf_alert_msgs: List[Tuple[float, str]]
    checks: List[CheckVerdict]
    plot_path: Optional[str] = None


def _pick_field(fields: Sequence[str], candidates: Sequence[str]) -> Optional[str]:
    fset = set(fields)
    for c in candidates:
        if c in fset:
            return c
    return None


def _extract_armed_intervals(
    events: List[Tuple[float, int]],
    stat_armed: List[Tuple[float, int]],
    t_start: float,
    t_end: float,
) -> List[Tuple[float, float]]:
    """Build `[arm_s, disarm_s]` intervals from DataFlash EV or STAT records."""
    intervals: List[Tuple[float, float]] = []
    arm_t: Optional[float] = None
    # ArduPilot EV: 10=ARMED, 15=AUTO_ARMED, 11=DISARMED
    for ts, eid in sorted(events, key=lambda x: x[0]):
        if eid in (10, 15):
            if arm_t is None:
                arm_t = ts
        elif eid == 11:
            if arm_t is not None and ts > arm_t:
                intervals.append((arm_t, ts))
            arm_t = None
    if arm_t is not None and t_end > arm_t:
        intervals.append((arm_t, t_end))

    if intervals:
        # Filter out <0.5s spurious prearm/auto-disarm blips (e.g. battery failsafe disarm at boot)
        long_iv = [(a, b) for (a, b) in intervals if (b - a) >= 0.5]
        if long_iv:
            return long_iv
        return intervals

    if stat_armed:
        cur_start: Optional[float] = None
        for ts, armed in stat_armed:
            if armed and cur_start is None:
                cur_start = ts
            elif not armed and cur_start is not None:
                if (ts - cur_start) >= 0.5:
                    intervals.append((cur_start, ts))
                cur_start = None
        if cur_start is not None and (t_end - cur_start) >= 0.5:
            intervals.append((cur_start, t_end))
    return intervals


def _check_armed_stream_continuity(
    label: str,
    timestamps_s: Sequence[float],
    armed_intervals: Sequence[Tuple[float, float]],
    max_allowed_gap_s: float = 1.0,
) -> Tuple[float, List[Dict[str, Any]]]:
    """Find any gap or early stop > `max_allowed_gap_s` inside armed intervals."""
    ts_arr = np.sort(np.asarray(timestamps_s, dtype=np.float64))
    max_gap = 0.0
    stops: List[Dict[str, Any]] = []

    for arm_s, disarm_s in armed_intervals:
        if len(ts_arr) == 0:
            dur = disarm_s - arm_s
            max_gap = max(max_gap, dur)
            stops.append(
                {
                    "stream": label,
                    "arm_s": round(arm_s, 3),
                    "disarm_s": round(disarm_s, 3),
                    "stop_s": round(arm_s, 3),
                    "resume_s": None,
                    "gap_s": round(dur, 3),
                    "detail": f"{label} never received while armed [{arm_s:.2f}s..{disarm_s:.2f}s]",
                }
            )
            continue

        in_win = ts_arr[(ts_arr >= arm_s) & (ts_arr <= disarm_s)]
        # Also include last sample right before arm_s (<= 0.5s before) to avoid boundary artifact
        pre = ts_arr[(ts_arr < arm_s) & (ts_arr >= arm_s - 0.5)]
        if len(in_win) == 0:
            dur = disarm_s - arm_s
            max_gap = max(max_gap, dur)
            stops.append(
                {
                    "stream": label,
                    "arm_s": round(arm_s, 3),
                    "disarm_s": round(disarm_s, 3),
                    "stop_s": round(arm_s, 3),
                    "resume_s": None,
                    "gap_s": round(dur, 3),
                    "detail": f"{label} absent for entire armed window [{arm_s:.2f}s..{disarm_s:.2f}s] ({dur:.2f}s)",
                }
            )
            continue

        # Startup gap after arming (if no sample right before arming)
        if len(pre) == 0 and (float(in_win[0]) - arm_s) > max_allowed_gap_s:
            gap = float(in_win[0]) - arm_s
            max_gap = max(max_gap, gap)
            stops.append(
                {
                    "stream": label,
                    "arm_s": round(arm_s, 3),
                    "disarm_s": round(disarm_s, 3),
                    "stop_s": round(arm_s, 3),
                    "resume_s": round(float(in_win[0]), 3),
                    "gap_s": round(gap, 3),
                    "detail": f"{label} delayed after arming: start={in_win[0]:.2f}s ({gap:.2f}s after arm@{arm_s:.2f}s)",
                }
            )

        # Internal gaps
        if len(in_win) >= 2:
            diffs = np.diff(in_win)
            idx_max = int(np.argmax(diffs))
            max_gap = max(max_gap, float(diffs[idx_max]))
            for i in np.where(diffs > max_allowed_gap_s)[0]:
                t_stop = float(in_win[int(i)])
                t_res = float(in_win[int(i) + 1])
                gap = t_res - t_stop
                stops.append(
                    {
                        "stream": label,
                        "arm_s": round(arm_s, 3),
                        "disarm_s": round(disarm_s, 3),
                        "stop_s": round(t_stop, 3),
                        "resume_s": round(t_res, 3),
                        "gap_s": round(gap, 3),
                        "detail": f"{label} stopped at {t_stop:.2f}s -> resumed {t_res:.2f}s (gap={gap:.2f}s)",
                    }
                )

        # Tail stop before disarm
        tail_gap = disarm_s - float(in_win[-1])
        max_gap = max(max_gap, tail_gap)
        if tail_gap > max_allowed_gap_s:
            t_stop = float(in_win[-1])
            stops.append(
                {
                    "stream": label,
                    "arm_s": round(arm_s, 3),
                    "disarm_s": round(disarm_s, 3),
                    "stop_s": round(t_stop, 3),
                    "resume_s": None,
                    "gap_s": round(tail_gap, 3),
                    "detail": (
                        f"{label} stopped at {t_stop:.2f}s "
                        f"({t_stop - arm_s:.2f}s after arm@{arm_s:.2f}s, {tail_gap:.2f}s before disarm@{disarm_s:.2f}s)"
                    ),
                }
            )

    return max_gap, stops


def verify_bin(
    bin_path: str | Path,
    out_dir: Optional[str | Path] = None,
    max_armed_gap_s: float = 1.0,
    rc_switch_ch: int = 7,
) -> BinVerifyReport:
    """Verify an ArduPilot `.bin` flight or bench log using pymavlink DFReader."""
    p = Path(bin_path)
    if not p.is_file():
        raise FileNotFoundError(f".bin file not found: {p}")

    mlog = mavutil.mavlink_connection(str(p))

    fmt_fields: Dict[str, List[str]] = {}
    vis_fmt_fields: Dict[str, List[str]] = {}
    vis_records: Dict[str, List[Dict[str, float]]] = {"VISP": [], "VISV": [], "VISO": []}
    nval: Dict[str, List[Tuple[float, float]]] = {}
    events: List[Tuple[float, int]] = []
    stat_armed: List[Tuple[float, int]] = []
    xkfs_transitions: List[Tuple[float, int]] = []
    ekf_alert_msgs: List[Tuple[float, str]] = []
    all_msgs: List[Tuple[float, str]] = []
    rc_sw: List[Tuple[float, float]] = []
    xkf1: List[Tuple[float, float, float, float, float, float]] = []
    parms: Dict[str, float] = {}

    t_min: Optional[float] = None
    t_max: Optional[float] = None
    prev_ss: Optional[int] = None

    while True:
        msg = mlog.recv_match(blocking=False)
        if msg is None:
            break
        mtype = msg.get_type()
        if mtype == "FMT":
            name = str(getattr(msg, "Name", "")).strip()
            cols = [c.strip() for c in str(getattr(msg, "Columns", "")).split(",") if c.strip()]
            fmt_fields[name] = cols
            if name in ("VISP", "VISV", "VISO"):
                vis_fmt_fields[name] = cols
            continue

        us = getattr(msg, "TimeUS", None)
        t_s = float(us) * 1e-6 if us is not None else 0.0
        if us is not None:
            t_min = t_s if t_min is None else min(t_min, t_s)
            t_max = t_s if t_max is None else max(t_max, t_s)

        if mtype in ("VISP", "VISV", "VISO"):
            cols = fmt_fields.get(mtype, [])
            rec: Dict[str, float] = {"TimeUS_s": t_s}
            for c in cols:
                if c != "TimeUS" and hasattr(msg, c):
                    try:
                        rec[c] = float(getattr(msg, c))
                    except (TypeError, ValueError):
                        pass
            vis_records[mtype].append(rec)
        elif mtype in ("NVAL", "NVF"):
            nm = str(getattr(msg, "Name", "")).strip("\x00 ")
            val = float(getattr(msg, "Value", 0.0))
            nval.setdefault(nm, []).append((t_s, val))
        elif mtype == "EV":
            events.append((t_s, int(getattr(msg, "Id", -1))))
        elif mtype == "STAT":
            if hasattr(msg, "Armed"):
                stat_armed.append((t_s, int(getattr(msg, "Armed", 0))))
        elif mtype == "XKFS" and int(getattr(msg, "C", 0)) == 0:
            ss = int(getattr(msg, "SS", 0))
            if prev_ss is None or ss != prev_ss:
                xkfs_transitions.append((t_s, ss))
                prev_ss = ss
        elif mtype == "MSG":
            txt = str(getattr(msg, "Message", "")).strip()
            if txt:
                all_msgs.append((t_s, txt))
                low = txt.lower()
                if "ekf variance" in low or "ekf failsafe" in low or "stopped aiding" in low:
                    ekf_alert_msgs.append((t_s, txt))
        elif mtype == "RCIN":
            col = f"C{int(rc_switch_ch)}"
            if hasattr(msg, col):
                rc_sw.append((t_s, float(getattr(msg, col))))
        elif mtype == "XKF1" and int(getattr(msg, "C", 0)) == 0:
            xkf1.append((t_s, float(msg.VN), float(msg.VE), float(msg.PN), float(msg.PE), -float(msg.PD)))
        elif mtype == "PARM":
            parms[str(getattr(msg, "Name", "")).strip()] = float(getattr(msg, "Value", 0.0))

    t0 = t_min if t_min is not None else 0.0
    t1 = t_max if t_max is not None else t0
    duration_s = max(0.0, t1 - t0)

    vis_counts = {k: len(v) for k, v in vis_records.items()}
    vis_rates_hz: Dict[str, float] = {}
    for k, recs in vis_records.items():
        if len(recs) >= 2:
            span = recs[-1]["TimeUS_s"] - recs[0]["TimeUS_s"]
            vis_rates_hz[k] = round(len(recs) / span, 2) if span > 1e-3 else 0.0
        else:
            vis_rates_hz[k] = 0.0

    checks: List[CheckVerdict] = []

    # Check 1: Vision records present
    total_vis = sum(vis_counts.values())
    checks.append(
        CheckVerdict(
            name="vision_records_present",
            passed=total_vis > 0,
            reason=f"VISP={vis_counts['VISP']}, VISV={vis_counts['VISV']}, VISO={vis_counts['VISO']}",
        )
    )

    # Check 2: Armed continuity — FAIL if VISP or VISV stop for > max_armed_gap_s while armed
    armed_intervals = _extract_armed_intervals(events, stat_armed, t0, t1)
    all_stop_events: List[Dict[str, Any]] = []
    max_armed_gap = 0.0
    if not armed_intervals:
        armed_cont = ArmedContinuityResult(
            armed_intervals_s=[],
            max_gap_armed_s=0.0,
            stop_events=[],
            passed=True,
            reason="Disarmed log (no armed interval > 0.5s found)",
        )
        checks.append(CheckVerdict("armed_vis_continuity", True, armed_cont.reason))
    else:
        # Check whichever of VISP/VISV/VISO streams should run (both VISP and VISV on ArduPilot 4.7+)
        streams_to_check: List[Tuple[str, List[float]]] = []
        if "VISP" in vis_fmt_fields or vis_counts["VISP"] > 0:
            streams_to_check.append(("VISP", [r["TimeUS_s"] for r in vis_records["VISP"]]))
        if "VISV" in vis_fmt_fields or vis_counts["VISV"] > 0:
            streams_to_check.append(("VISV", [r["TimeUS_s"] for r in vis_records["VISV"]]))
        if not streams_to_check:
            streams_to_check.append(("VISO", [r["TimeUS_s"] for r in vis_records["VISO"]]))

        for label, t_list in streams_to_check:
            g, stops = _check_armed_stream_continuity(
                label, t_list, armed_intervals, max_allowed_gap_s=max_armed_gap_s
            )
            max_armed_gap = max(max_armed_gap, g)
            all_stop_events.extend(stops)

        cont_pass = len(all_stop_events) == 0
        if cont_pass:
            cont_reason = (
                f"Continuous while armed across {len(armed_intervals)} interval(s) "
                f"(max gap={max_armed_gap:.3f}s <= {max_armed_gap_s:.1f}s)"
            )
        else:
            cont_reason = "; ".join(s["detail"] for s in all_stop_events[:3])
        armed_cont = ArmedContinuityResult(
            armed_intervals_s=[(round(a, 3), round(b, 3)) for a, b in armed_intervals],
            max_gap_armed_s=round(max_armed_gap, 3),
            stop_events=all_stop_events,
            passed=cont_pass,
            reason=cont_reason,
        )
        checks.append(CheckVerdict("armed_vis_continuity", cont_pass, cont_reason))

    # Check 3: Motion variation in VISP/VISV/VISO (discovered dynamically from FMT)
    motion_ok = False
    motion_reason = "No vision data"
    if vis_records["VISV"]:
        cols_v = vis_fmt_fields.get("VISV", list(vis_records["VISV"][0].keys()))
        fx_v = _pick_field(cols_v, ("VX", "VelX", "vn"))
        fy_v = _pick_field(cols_v, ("VY", "VelY", "ve"))
        if fx_v and fy_v:
            vx = np.array([r.get(fx_v, 0.0) for r in vis_records["VISV"]], dtype=np.float64)
            vy = np.array([r.get(fy_v, 0.0) for r in vis_records["VISV"]], dtype=np.float64)
            std_v = float(math.hypot(np.std(vx), np.std(vy)))
            motion_ok = std_v > 0.02
            motion_reason = f"VISV({fx_v},{fy_v}) std={std_v:.3f} m/s"
    elif vis_records["VISO"]:
        cols_o = vis_fmt_fields.get("VISO", list(vis_records["VISO"][0].keys()))
        dx_c = _pick_field(cols_o, ("PosDX", "PX", "X"))
        dy_c = _pick_field(cols_o, ("PosDY", "PY", "Y"))
        if dx_c and dy_c:
            dx = np.array([r.get(dx_c, 0.0) for r in vis_records["VISO"]], dtype=np.float64)
            dy = np.array([r.get(dy_c, 0.0) for r in vis_records["VISO"]], dtype=np.float64)
            std_d = float(math.hypot(np.std(dx), np.std(dy)))
            motion_ok = std_d > 1e-4
            motion_reason = f"VISO({dx_c},{dy_c}) std={std_d:.4f}"
    checks.append(CheckVerdict("vision_motion_response", motion_ok, motion_reason))

    # Check 4: No EKF variance or EKF failsafe events
    ekf_ok = len(ekf_alert_msgs) == 0
    ekf_reason = (
        "No EKF variance or failsafe messages"
        if ekf_ok
        else "; ".join(f"{t:.2f}s:{txt}" for t, txt in ekf_alert_msgs[:4])
    )
    checks.append(CheckVerdict("no_ekf_variance_or_failsafe", ekf_ok, ekf_reason))

    # Check 5: Parameter audit (EK3_SRC_OPTIONS, VISO_TYPE, SRC3 consistency)
    if parms:
        p_issues: List[str] = []
        if parms.get("VISO_TYPE", 0.0) != 1.0:
            p_issues.append(f"VISO_TYPE={parms.get('VISO_TYPE')}!=1")
        if parms.get("EK3_SRC_OPTIONS", 1.0) != 0.0:
            p_issues.append(f"EK3_SRC_OPTIONS={parms.get('EK3_SRC_OPTIONS')}!=0")
        s3p = parms.get("EK3_SRC3_POSXY", 0.0)
        s3v = parms.get("EK3_SRC3_VELXY", 0.0)
        if s3p != 6.0 and s3v != 6.0:
            p_issues.append(f"EK3_SRC3_POSXY={s3p},VELXY={s3v} has no ExternalNav(6)")
        checks.append(
            CheckVerdict(
                "param_audit",
                len(p_issues) == 0,
                "Params OK" if not p_issues else ", ".join(p_issues),
            )
        )

    nval_counts = {k: len(v) for k, v in sorted(nval.items())}
    plot_path: Optional[str] = None
    if out_dir is not None and (vis_records["VISV"] or xkf1):
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
        if xkf1:
            xa = np.array(xkf1)
            axes[0].plot(xa[:, 0], xa[:, 1], label="XKF1.VN", alpha=0.8)
            axes[0].plot(xa[:, 0], xa[:, 2], label="XKF1.VE", alpha=0.8)
        if vis_records["VISV"]:
            va_t = [r["TimeUS_s"] for r in vis_records["VISV"]]
            va_vx = [r.get("VX", 0.0) for r in vis_records["VISV"]]
            va_vy = [r.get("VY", 0.0) for r in vis_records["VISV"]]
            axes[0].plot(va_t, va_vx, "--", label="VISV.VX", alpha=0.7)
            axes[0].plot(va_t, va_vy, "--", label="VISV.VY", alpha=0.7)
        for st in all_stop_events:
            axes[0].axvline(st["stop_s"], color="red", linestyle=":", label=f"STOP@{st['stop_s']}s")
        axes[0].set_ylabel("Vel (m/s)")
        axes[0].legend(loc="upper right", fontsize=8)
        axes[0].grid(True, alpha=0.3)

        if xkfs_transitions:
            axes[1].step([x[0] for x in xkfs_transitions], [x[1] for x in xkfs_transitions], where="post", label="XKFS.SS")
        if "VPS_LATMS" in nval:
            lt = np.array(nval["VPS_LATMS"])
            axes[1].plot(lt[:, 0], lt[:, 1], label="VPS_LATMS (ms)")
        axes[1].set_xlabel("Log Time (s)")
        axes[1].legend(loc="upper right", fontsize=8)
        axes[1].grid(True, alpha=0.3)
        plt.tight_layout()
        pp = out_p / f"{p.stem}_verify.png"
        fig.savefig(pp, dpi=130)
        plt.close(fig)
        plot_path = str(pp)

    overall_pass = all(c.passed for c in checks)
    return BinVerifyReport(
        bin_path=str(p),
        passed=overall_pass,
        time_range_s=(round(t0, 3), round(t1, 3)),
        duration_s=round(duration_s, 3),
        vis_fmt_fields=vis_fmt_fields,
        vis_counts=vis_counts,
        vis_rates_hz=vis_rates_hz,
        armed_continuity=armed_cont,
        nval_counts=nval_counts,
        xkfs_transitions=[(round(t, 3), ss) for t, ss in xkfs_transitions],
        ekf_alert_msgs=[(round(t, 3), txt) for t, txt in ekf_alert_msgs],
        checks=checks,
        plot_path=plot_path,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Verify ArduPilot .bin flight/bench log for VPS.")
    parser.add_argument("bin_file", help="Path to DataFlash .bin file")
    parser.add_argument("--out-dir", default=None, help="Optional directory for verification PNG plot")
    parser.add_argument("--max-armed-gap-s", type=float, default=1.0, help="Max allowed VISP/VISV gap while armed (s)")
    parser.add_argument("--rc-ch", type=int, default=7, help="RC channel for EKF source set switch (default: 7)")
    parser.add_argument("--json", action="store_true", help="Print JSON summary")
    args = parser.parse_args(argv)

    rep = verify_bin(
        args.bin_file,
        out_dir=args.out_dir,
        max_armed_gap_s=args.max_armed_gap_s,
        rc_switch_ch=args.rc_ch,
    )
    if args.json:
        print(json.dumps(asdict(rep), indent=2))
    else:
        print(f"VERIFY_BIN: {rep.bin_path} | duration={rep.duration_s:.1f}s ({rep.time_range_s[0]:.2f}..{rep.time_range_s[1]:.2f}s)")
        print(f"OVERALL: {'PASS' if rep.passed else 'FAIL'}")
        print(f"  VIS counts={rep.vis_counts} rates_hz={rep.vis_rates_hz}")
        print(f"  Armed intervals={rep.armed_continuity.armed_intervals_s}")
        for st in rep.armed_continuity.stop_events:
            print(f"  [STOP] {st['detail']}")
        for c in rep.checks:
            print(f"  [{'PASS' if c.passed else 'FAIL'}] {c.name}: {c.reason}")
        if rep.plot_path:
            print(f"  Plot: {rep.plot_path}")
    return 0 if rep.passed else 2


if __name__ == "__main__":
    raise SystemExit(main())

