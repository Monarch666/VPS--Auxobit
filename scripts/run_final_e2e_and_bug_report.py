"""Run Final End-to-End Verification across Real Archived Flight Logs, SITL, and .bin Analyzer."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pymavlink.dialects.v20 import ardupilotmega as mavlink2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vps.analysis.bin_analyzer import analyze_bin_log
from vps.app import MinimalVPSApp
from vps.config import VPSConfig
from vps.health.monitor import PiHealthSnapshot
from vps.sim.sitl_harness import compare_options_a_vs_b, export_sitl_run_to_bin


class _WireCaptureMav:
    def __init__(self, out_list: List[Any]) -> None:
        self._out = out_list
        self.enc = mavlink2.MAVLink(None)

    def send(self, msg: Any, force_mavlink1: bool = False) -> None:
        self._out.append(msg)

    def __getattr__(self, name: str) -> Any:
        if name.endswith("_send"):
            enc_fn = getattr(self.enc, name[:-5] + "_encode")

            def _cap(*args: Any, **kwargs: Any) -> None:
                self._out.append(enc_fn(*args, **kwargs))

            return _cap
        return getattr(self.enc, name)


class _WireCaptureConn:
    def __init__(self) -> None:
        self.sent: List[Any] = []
        self.mav = _WireCaptureMav(self.sent)

    def write(self, data: bytes) -> int:
        return len(data)


def replay_real_log_through_full_app(session_dir: Path, label: str) -> Dict[str, Any]:
    """Run full MinimalVPSApp pipeline (Y-plane + VO + HealthGate + MAVLink2Bridge) on archived flight."""
    cfg = VPSConfig.from_yaml("config/pi4_imx296.yaml")
    cfg.camera.proc_width = 480
    cfg.camera.proc_height = 360
    cfg.safety.log_only = False
    cfg.safety.enable_fc_send = True

    app = MinimalVPSApp(cfg, use_multiprocess_capture=False)
    wire = _WireCaptureConn()
    app.bridge.attach_connection_sync(wire)

    rows = list(csv.DictReader(open(session_dir / "telemetry.csv", encoding="utf-8")))
    snap = PiHealthSnapshot(
        timestamp_s=0.0, cpu_temp_c=45.0, throttled_flags=0x0,
        active_flags=[], historical_flags=[], cpu_governor="performance",
        load_1m=0.8, healthy=True, reason="OK",
    )

    fc_n, fc_e, vo_n, vo_e, times, h_vals, odom_errs = [], [], [], [], [], [], []
    fc_dist = 0.0
    prev_ne = None
    non_finite = 0
    airborne_frames = 0
    odom_sent_frames = 0
    status_texts: List[str] = []
    speed_ratios: List[float] = []
    signed_angs: List[float] = []

    fc_n0 = float(rows[0]["fc_pos_n_m"])
    fc_e0 = float(rows[0]["fc_pos_e_m"])
    t_offset_ns = 100_000_000_000

    for idx, r in enumerate(rows):
        rel = r.get("image_rel_path", "")
        if not rel:
            continue
        img_full = cv2.imread(str(session_dir / rel), cv2.IMREAD_GRAYSCALE)
        if img_full is None:
            continue
        y_low = cv2.resize(img_full, (cfg.camera.proc_width, cfg.camera.proc_height), interpolation=cv2.INTER_AREA)

        t_s = float(r["timestamp_s"])
        t_ns = t_offset_ns + int(round(t_s * 1e9))
        h_fc = -float(r["fc_pos_d_m"])
        roll, pitch, yaw = float(r["roll_rad"]), float(r["pitch_rad"]), float(r["yaw_rad"])

        app.bridge.telemetry.update_attitude(float(t_ns) * 1e-9, roll, pitch, yaw)
        app.bridge.telemetry.update_local_position_ned(float(t_ns) * 1e-9, -h_fc)
        lat, lon = float(r["gps_lat_deg"]), float(r["gps_lon_deg"])
        app.bridge.telemetry.update_gps_raw(
            int(float(r.get("gps_fix_type", 3))), lat, lon, float(r.get("gps_alt_m", 550.0)),
            float(r.get("gps_eph_m", 1.0)), int(float(r.get("gps_satellites", 12))),
        )

        before = len(wire.sent)
        est, dec = app.step_once(y_low, t_ns, idx + 1, pi_snapshot=snap)
        new_msgs = wire.sent[before:]

        if h_fc >= cfg.height.min_height_m:
            airborne_frames += 1

        if not (np.all(np.isfinite(est.pos_ned_m)) and np.all(np.isfinite(est.vel_ned_mps))):
            non_finite += 1

        for m in new_msgs:
            if m.get_type() == "ODOMETRY":
                odom_sent_frames += 1
            elif m.get_type() == "STATUSTEXT":
                txt = m.text.decode("ascii", errors="ignore").strip("\x00 ") if isinstance(m.text, bytes) else str(m.text)
                status_texts.append(f"t={t_s:.1f}s: {txt}")

        ne = np.array([float(r["fc_pos_n_m"]), float(r["fc_pos_e_m"])], dtype=np.float64)
        if prev_ne is not None and h_fc >= cfg.height.min_height_m:
            fc_dist += float(np.linalg.norm(ne - prev_ne))
        prev_ne = ne

        rel_fc_n = float(r["fc_pos_n_m"]) - fc_n0
        rel_fc_e = float(r["fc_pos_e_m"]) - fc_e0
        fc_n.append(rel_fc_n)
        fc_e.append(rel_fc_e)
        vo_n.append(float(est.pos_ned_m[0]))
        vo_e.append(float(est.pos_ned_m[1]))
        times.append(t_s - float(rows[0]["timestamp_s"]))
        h_vals.append(h_fc)

        vn_fc, ve_fc = float(r["fc_vel_n_mps"]), float(r["fc_vel_e_mps"])
        fs = math.hypot(vn_fc, ve_fc)
        vs = math.hypot(float(est.vel_ned_mps[0]), float(est.vel_ned_mps[1]))
        if est.valid and fs >= 1.5 and vs >= 0.4 and est.dt_s <= 0.35:
            speed_ratios.append(vs / fs)
            af = math.atan2(ve_fc, vn_fc)
            av = math.atan2(float(est.vel_ned_mps[1]), float(est.vel_ned_mps[0]))
            signed_angs.append(math.degrees(math.atan2(math.sin(av - af), math.cos(av - af))))

    end_err_m = float(math.hypot(vo_n[-1] - fc_n[-1], vo_e[-1] - fc_e[-1]))
    path_errs = np.hypot(np.array(vo_n) - np.array(fc_n), np.array(vo_e) - np.array(fc_e))

    return {
        "label": label,
        "session_dir": str(session_dir),
        "total_frames": len(times),
        "airborne_frames": airborne_frames,
        "odom_sent_frames": odom_sent_frames,
        "nvf_sent": app.diag_scheduler.total_sent,
        "non_finite_outputs": non_finite,
        "fc_path_dist_m": fc_dist,
        "end_err_m": end_err_m,
        "end_err_pct": (100.0 * end_err_m / fc_dist) if fc_dist > 1.0 else 0.0,
        "median_path_err_m": float(np.median(path_errs)),
        "median_speed_ratio": float(np.median(speed_ratios)) if speed_ratios else 0.0,
        "median_signed_heading_deg": float(np.median(signed_angs)) if signed_angs else 0.0,
        "statustext_events": status_texts[:12],
        "traces": {"t": times, "fc_n": fc_n, "fc_e": fc_e, "vo_n": vo_n, "vo_e": vo_e, "h": h_vals},
    }


def main() -> int:
    out_dir = Path("reports/final_e2e")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Replay BOTH latest archived logs through full MinimalVPSApp pipeline
    s_latest = Path(r"E:\VPS\archive\pre_restart_20261205\logs\session_20261204_165946")
    s_4th = Path(r"E:\VPS\archive\pre_restart_20261205\logs\session_20261204_154003")

    res_latest = replay_real_log_through_full_app(s_latest, "5-12-26 1st test (session_20261204_165946)")
    res_4th = replay_real_log_through_full_app(s_4th, "4th test (session_20261204_154003)")

    # Plot both trajectories side-by-side
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, r in zip(axes, (res_4th, res_latest)):
        tr = r["traces"]
        ax.plot(tr["fc_e"], tr["fc_n"], "c-", lw=1.8, label="FC GPS/EKF Truth")
        ax.plot(tr["vo_e"], tr["vo_n"], "g--", lw=1.6, label="Minimal VPS VO")
        ax.set_title(f"{r['label']}\nDist={r['fc_path_dist_m']:.1f}m | EndErr={r['end_err_m']:.2f}m ({r['end_err_pct']:.2f}%)")
        ax.set_xlabel("East (m)")
        ax.set_ylabel("North (m)")
        ax.axis("equal")
        ax.grid(True, alpha=0.3)
        ax.legend()
    fig.tight_layout()
    real_plot = out_dir / "latest_logs_e2e_paths.png"
    fig.savefig(real_plot, dpi=140)
    plt.close(fig)

    # 2. Run SITL Option A vs Option B -> Export SITL Option B .bin -> Run V6 bin analyzer
    sitl_rep = compare_options_a_vs_b()
    sitl_bin = export_sitl_run_to_bin(sitl_rep.option_b, out_dir / "sitl_option_b_e2e.bin")
    bin_sitl_res = analyze_bin_log(sitl_bin, out_dir=out_dir, rc_switch_channel=8)

    # 3. Audit Real Baseline FC .bin (log_36)
    real_bin_res = analyze_bin_log(
        Path(r"E:\VPS\data\flight_logs\log_36_2026-11-21-14-24-24.bin"),
        out_dir=out_dir,
    )

    summary = {
        "latest_log_e2e": {k: v for k, v in res_latest.items() if k != "traces"},
        "fourth_test_e2e": {k: v for k, v in res_4th.items() if k != "traces"},
        "sitl_option_a": {k: v for k, v in sitl_rep.option_a.__dict__.items() if k != "records"},
        "sitl_option_b": {k: v for k, v in sitl_rep.option_b.__dict__.items() if k != "records"},
        "sitl_bin_completeness": bin_sitl_res.completeness.__dict__,
        "sitl_bin_drift_m_per_min": bin_sitl_res.vps_drift_m_per_min,
        "real_baseline_bin_completeness": real_bin_res.completeness.__dict__,
        "real_baseline_bin_key_params": real_bin_res.key_params,
    }
    (out_dir / "final_e2e_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

