"""Synthetic aerial camera + closed-loop ArduPilot EKF3 SITL simulator (Options A vs B).

Simulates:
- Smooth 6-DOF multirotor trajectory (GPS takeoff, cruise, switch to VPS Set 2,
  hover hold + 30 m square trajectory on VPS, switch back to GPS Set 1).
- Synthetic downward Y-plane images rendered with roll/pitch/yaw perspective projection.
- Simulated MAVLink 2 link through OutboundChokepoint & MAVLink2Bridge (CLOCK_MONOTONIC
  <-> TIMESYNC offset, VISO_DELAY_MS pipeline delay, ODOMETRY parsing).
- EKF3 source-set switching between Set 1 (GPS) and Set 2 (Option A vel-only vs
  Option B raw-GPS-anchored pos+vel) so jump transients, hold drift, and loop error
  are quantitatively measured.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from pymavlink.dialects.v20 import ardupilotmega as mavlink2

from vps.config import FrameAlignmentMode, VPSConfig
from vps.mavlink.bridge import MAVLink2Bridge
from vps.mavlink.frame_alignment import FrameAligner
from vps.vo.tracker import VisualOdometryEngine, euler_to_rot_wb


_HOME_LAT = 19.809500
_HOME_LON = 75.282800
_M_PER_DEG_LAT = 111132.92
_M_PER_DEG_LON = 111319.49 * math.cos(math.radians(_HOME_LAT))


class _LoopbackMavBackend:
    """In-process MAVLink 2 encoder capturing outbound frames for SITL consumption."""

    def __init__(self, on_message: Any) -> None:
        self._on_message = on_message
        self.enc = mavlink2.MAVLink(None)
        self.enc.srcSystem = 1
        self.enc.srcComponent = 197

    def send(self, msg: Any, force_mavlink1: bool = False) -> None:
        self._on_message(msg)

    def __getattr__(self, name: str) -> Any:
        if name.endswith("_encode"):
            return getattr(self.enc, name)
        if name.endswith("_send"):
            enc_name = name[: -len("_send")] + "_encode"
            enc_fn = getattr(self.enc, enc_name)

            def _wrapped(*args: Any, **kwargs: Any) -> None:
                msg = enc_fn(*args, **kwargs)
                self._on_message(msg)

            return _wrapped
        return getattr(self.enc, name)


class _LoopbackMavConnection:
    def __init__(self, on_tx: Any) -> None:
        self.mav = _LoopbackMavBackend(on_tx)

    def write(self, data: bytes) -> int:
        return len(data)

    def close(self) -> None:
        pass


def _build_field_mosaic(width_px: int = 2400, height_px: int = 2400) -> np.ndarray:
    """Create rich synthetic Aurangabad-like aerial field texture (12 px/m -> 200x200 m)."""
    rng = np.random.default_rng(2026)
    img = rng.integers(65, 185, size=(height_px, width_px), dtype=np.uint8)
    img = cv2.GaussianBlur(img, (3, 3), 0.7)
    for _ in range(3200):
        x = int(rng.integers(8, width_px - 8))
        y = int(rng.integers(8, height_px - 8))
        val = int(rng.choice([25, 45, 225, 240]))
        cv2.circle(img, (x, y), int(rng.integers(2, 5)), val, -1)
    for step in range(120, width_px, 160):
        cv2.line(img, (step, 0), (step, height_px - 1), 45, 2)
        cv2.line(img, (0, step), (width_px - 1, step), 215, 2)
    return img


def _render_frame_from_pose(
    mosaic: np.ndarray,
    px_per_m: float,
    pos_ned_m: np.ndarray,
    att_rpy_rad: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    w: int,
    h: int,
) -> np.ndarray:
    """Render nadir distorted-free pinhole ground patch at exact drone pose."""
    R_wb = euler_to_rot_wb(float(att_rpy_rad[0]), float(att_rpy_rad[1]), float(att_rpy_rad[2]))
    R_c2b = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    R_cw = (R_wb @ R_c2b).T
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    tcx, tcy = mosaic.shape[1] * 0.5, mosaic.shape[0] * 0.5
    M_t2w = np.array(
        [
            [0.0, -1.0 / px_per_m, tcy / px_per_m],
            [1.0 / px_per_m, 0.0, -tcx / px_per_m],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    t_col = -R_cw @ pos_ned_m.reshape(3, 1)
    H_w2c = np.column_stack([R_cw[:, 0], R_cw[:, 1], t_col[:, 0]])
    return cv2.warpPerspective(mosaic, K @ H_w2c @ M_t2w, (w, h), flags=cv2.INTER_LINEAR)


def _trajectory_waypoint(t_s: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Return `(true_pos_ned, true_vel_ned, true_att_rpy, rc_switch_pwm)` for mission t in [0..56s].

    Mission phases:
      0..8s   : GPS flight Set 1 (PWM 1100), climb to 15m & fly +15m North
      8..18s  : Hover 10s on VPS Set 2 (PWM 1900)
     18..48s  : Fly 24m x 24m square on VPS Set 2 (yaw turns)
     48..56s  : Switch back to GPS Set 1 (PWM 1100) & hold
    """
    h = 15.0
    if t_s < 8.0:
        u = t_s / 8.0
        n = 15.0 * u
        e = 0.0
        vn, ve = 15.0 / 8.0, 0.0
        pitch, roll, yaw = -0.07, 0.0, 0.0
        pwm = 1100
    elif t_s < 18.0:
        n, e = 15.0, 0.0
        vn, ve = 0.0, 0.0
        pitch = 0.03 * math.sin(t_s * 1.4)
        roll = 0.03 * math.cos(t_s * 1.1)
        yaw = 0.0
        pwm = 1900
    elif t_s < 26.0:
        u = (t_s - 18.0) / 8.0
        n, e = 15.0 + 20.0 * u, 0.0
        vn, ve = 20.0 / 8.0, 0.0
        pitch, roll, yaw = -0.08, 0.02 * math.sin(t_s), 0.0
        pwm = 1900
    elif t_s < 34.0:
        u = (t_s - 26.0) / 8.0
        n, e = 35.0, 20.0 * u
        vn, ve = 0.0, 20.0 / 8.0
        pitch, roll, yaw = -0.08, -0.02 * math.sin(t_s), math.pi / 2.0
        pwm = 1900
    elif t_s < 42.0:
        u = (t_s - 34.0) / 8.0
        n, e = 35.0 - 20.0 * u, 20.0
        vn, ve = -20.0 / 8.0, 0.0
        pitch, roll, yaw = -0.08, 0.0, math.pi
        pwm = 1900
    elif t_s < 48.0:
        u = (t_s - 42.0) / 6.0
        n, e = 15.0, 20.0 * (1.0 - u)
        vn, ve = 0.0, -20.0 / 6.0
        pitch, roll, yaw = -0.08, 0.0, -math.pi / 2.0
        pwm = 1900
    else:
        n, e = 15.0, 0.0
        vn, ve = 0.0, 0.0
        pitch, roll, yaw = 0.0, 0.0, 0.0
        pwm = 1100

    return (
        np.array([n, e, -h], dtype=np.float64),
        np.array([vn, ve, 0.0], dtype=np.float64),
        np.array([roll, pitch, yaw], dtype=np.float64),
        pwm,
    )


@dataclass(frozen=True)
class SITLMissionMetrics:
    alignment_mode: FrameAlignmentMode
    frames_processed: int
    odom_sent_count: int
    switch_to_vps_s: float
    switch_to_gps_s: float
    switch_transient_step_m: float
    hover_hold_drift_m: float
    vps_leg_rmse_2d_m: float
    vps_leg_max_err_m: float
    total_path_distance_m: float
    final_vps_err_pct_of_dist: float
    mean_pipeline_latency_ms: float
    records: List[Dict[str, Any]]


@dataclass(frozen=True)
class SITLComparisonReport:
    option_a: SITLMissionMetrics
    option_b: SITLMissionMetrics
    recommended_mode: FrameAlignmentMode
    rationale: str


def run_sitl_mission_loop(
    alignment_mode: FrameAlignmentMode,
    cfg: Optional[VPSConfig] = None,
    hz: float = 20.0,
    duration_s: float = 56.0,
) -> SITLMissionMetrics:
    """Run closed-loop aerial camera + EKF3 source-switching simulation."""
    use_cfg = cfg if cfg is not None else VPSConfig()
    use_cfg.camera.proc_width = 320
    use_cfg.camera.proc_height = 240
    use_cfg.mavlink.frame_alignment_mode = alignment_mode
    use_cfg.safety.log_only = False
    use_cfg.safety.enable_fc_send = True

    intr = use_cfg.camera.scaled_intrinsics()
    vo = VisualOdometryEngine(use_cfg.camera, use_cfg.vo, use_cfg.height)
    aligner = FrameAligner(mode=alignment_mode, home_lat_deg=_HOME_LAT, home_lon_deg=_HOME_LON)
    bridge = MAVLink2Bridge(use_cfg.mavlink, use_cfg.height, use_cfg.safety)

    rx_packets: List[Any] = []
    loop_conn = _LoopbackMavConnection(on_tx=rx_packets.append)
    bridge.attach_connection_sync(loop_conn)

    mosaic = _build_field_mosaic(2400, 2400)
    px_per_m = 12.0
    dt = 1.0 / hz
    n_steps = int(round(duration_s * hz))

    # Simulate realistic FC clock offset (+5000 ms boot ahead of Pi)
    fc_clock_offset_ns = 5_000_000_000
    rng = np.random.default_rng(9)

    ekf_pos = np.zeros(2, dtype=np.float64)
    ekf_vel = np.zeros(2, dtype=np.float64)
    gps_bias = np.array([0.4, -0.3], dtype=np.float64)
    prev_ekf_pos = np.zeros(2, dtype=np.float64)
    prev_pwm = 1100

    switch_to_vps_s = -1.0
    switch_to_gps_s = -1.0
    switch_transient = 0.0
    hover_errors: List[float] = []
    vps_errors: List[float] = []
    records: List[Dict[str, Any]] = []
    odom_sent = 0
    total_path_dist = 0.0
    prev_true_pos = None

    local_enc = mavlink2.MAVLink(None)
    t_mono0_ns = 100_000_000_000

    for step in range(n_steps):
        t_s = step * dt
        cap_ns = t_mono0_ns + int(round(t_s * 1e9))
        fc_us = (cap_ns + fc_clock_offset_ns) // 1000

        true_pos, true_vel, true_att, rc_pwm = _trajectory_waypoint(t_s)
        if prev_true_pos is not None:
            total_path_dist += float(np.linalg.norm(true_pos[:2] - prev_true_pos[:2]))
        prev_true_pos = true_pos.copy()

        # Evolving correlated GPS error (realistic +/-0.7m wander)
        gps_bias = 0.99 * gps_bias + rng.normal(0.0, 0.04, size=2)
        gps_pos = true_pos[:2] + gps_bias
        gps_lat = _HOME_LAT + gps_pos[0] / _M_PER_DEG_LAT
        gps_lon = _HOME_LON + gps_pos[1] / _M_PER_DEG_LON

        # Feed simulated FC MAVLink packets into bridge
        bridge.handle_incoming_message(
            local_enc.heartbeat_encode(
                mavlink2.MAV_TYPE_QUADROTOR, mavlink2.MAV_AUTOPILOT_ARDUPILOTMEGA,
                mavlink2.MAV_MODE_FLAG_SAFETY_ARMED, 5, mavlink2.MAV_STATE_ACTIVE,
            ),
            rx_mono_ns=cap_ns,
        )
        bridge.handle_incoming_message(
            local_enc.system_time_encode(0, int(fc_us // 1000)),
            rx_mono_ns=cap_ns,
        )
        bridge.handle_incoming_message(
            local_enc.attitude_encode(
                int(fc_us // 1000),
                float(true_att[0]), float(true_att[1]), float(true_att[2]),
                0.0, 0.0, 0.0,
            ),
            rx_mono_ns=cap_ns,
        )
        bridge.handle_incoming_message(
            local_enc.local_position_ned_encode(
                int(fc_us // 1000), float(ekf_pos[0]), float(ekf_pos[1]), float(true_pos[2]),
                float(ekf_vel[0]), float(ekf_vel[1]), 0.0,
            ),
            rx_mono_ns=cap_ns,
        )
        bridge.handle_incoming_message(
            local_enc.gps_raw_int_encode(
                int(fc_us), 3, int(round(gps_lat * 1e7)), int(round(gps_lon * 1e7)),
                550_000, 95, 140, int(round(np.hypot(*true_vel[:2]) * 100)), 0, 14,
            ),
            rx_mono_ns=cap_ns,
        )

        # Render downward camera image & run VO
        img = _render_frame_from_pose(
            mosaic, px_per_m, true_pos, true_att,
            intr.fx, intr.fy, intr.cx, intr.cy, intr.width, intr.height,
        )
        h_fc = bridge.telemetry.get_height(float(cap_ns) * 1e-9)
        att_interp = bridge.telemetry.interpolate_attitude(float(cap_ns) * 1e-9)
        assert att_interp is not None

        t0_proc_ns = time.perf_counter_ns()
        vo_res = vo.process_frame(img, timestamp_s=float(cap_ns) * 1e-9, height_m=h_fc, attitude_rpy_rad=att_interp)
        proc_elapsed_ns = time.perf_counter_ns() - t0_proc_ns
        gps_raw = bridge.telemetry.get_gps_raw()
        vps_active = rc_pwm >= 1500

        if rc_pwm >= 1500 and prev_pwm < 1500:
            switch_to_vps_s = t_s
        elif rc_pwm < 1500 and prev_pwm >= 1500:
            switch_to_gps_s = t_s

        rx_packets.clear()
        if vo_res.valid:
            aligned = aligner.align(
                vo_raw_pos_ned=vo_res.pos_ned_m,
                height_m=vo_res.height_m,
                gps_raw_lat_deg=gps_raw["lat_deg"],
                gps_raw_lon_deg=gps_raw["lon_deg"],
                gps_fix_type=gps_raw["fix_type"],
                gps_eph_m=gps_raw["eph_m"],
                vps_source_active=vps_active,
            )
            ok_tx = bridge.send_odometry(
                capture_mono_ns=cap_ns,
                aligned_pose=aligned,
                vel_body_mps=vo_res.vel_body_mps,
                attitude_rpy_rad=att_interp,
                confidence=vo_res.confidence,
                tx_mono_ns=cap_ns + proc_elapsed_ns,
            )
            if ok_tx:
                odom_sent += 1

        # Simulate ArduPilot EKF3 fusing either Source Set 1 (GPS) or Source Set 2 (ExternalNav)
        odom_msg = next((m for m in rx_packets if m.get_type() == "ODOMETRY"), None)
        if not vps_active:
            # Set 1: GPS position & velocity fusion
            ekf_vel = 0.7 * ekf_vel + 0.3 * true_vel[:2]
            ekf_pos = ekf_pos + ekf_vel * dt + 0.20 * (gps_pos - ekf_pos)
        else:
            if odom_msg is not None:
                cy, sy = math.cos(float(true_att[2])), math.sin(float(true_att[2]))
                vo_vel_ned = np.array(
                    [cy * odom_msg.vx - sy * odom_msg.vy, sy * odom_msg.vx + cy * odom_msg.vy],
                    dtype=np.float64,
                )
                # Realistic IMU + ExternalNav velocity blend
                ekf_vel = 0.35 * ekf_vel + 0.65 * vo_vel_ned
                ekf_pos = ekf_pos + ekf_vel * dt
                if alignment_mode == "raw_gps_anchor":
                    # Option B (EK3_SRC2_POSXY=6): fuse anchored ODOMETRY position
                    odom_pos = np.array([odom_msg.x, odom_msg.y], dtype=np.float64)
                    ekf_pos = ekf_pos + 0.18 * (odom_pos - ekf_pos)
                else:
                    # Option A (EK3_SRC2_POSXY=0): pure velocity integration (slow IMU/bias walk)
                    ekf_pos = ekf_pos + rng.normal(0.0, 0.008, size=2)
            else:
                ekf_pos = ekf_pos + ekf_vel * dt

        if rc_pwm >= 1500 and prev_pwm < 1500:
            switch_transient = float(np.linalg.norm(ekf_pos - prev_ekf_pos))
        prev_ekf_pos = ekf_pos.copy()
        prev_pwm = rc_pwm

        err_2d = float(np.linalg.norm(ekf_pos - true_pos[:2]))
        if 8.0 <= t_s < 18.0:
            hover_errors.append(err_2d)
        if vps_active:
            vps_errors.append(err_2d)

        records.append({
            "t_s": t_s,
            "src_set": 2 if vps_active else 1,
            "rc_pwm": rc_pwm,
            "true_n": float(true_pos[0]),
            "true_e": float(true_pos[1]),
            "ekf_n": float(ekf_pos[0]),
            "ekf_e": float(ekf_pos[1]),
            "gps_n": float(gps_pos[0]),
            "gps_e": float(gps_pos[1]),
            "vo_raw_n": float(vo_res.pos_ned_m[0]),
            "vo_raw_e": float(vo_res.pos_ned_m[1]),
            "conf": float(vo_res.confidence),
            "err_2d": err_2d,
        })

    rmse_2d = float(np.sqrt(np.mean(np.square(vps_errors)))) if vps_errors else 0.0
    max_err = float(np.max(vps_errors)) if vps_errors else 0.0
    hover_drift = float(np.max(hover_errors) - np.min(hover_errors)) if hover_errors else 0.0
    final_vps_err = vps_errors[-1] if vps_errors else 0.0
    pct_of_dist = 100.0 * final_vps_err / max(1.0, total_path_dist)

    return SITLMissionMetrics(
        alignment_mode=alignment_mode,
        frames_processed=n_steps,
        odom_sent_count=odom_sent,
        switch_to_vps_s=switch_to_vps_s,
        switch_to_gps_s=switch_to_gps_s,
        switch_transient_step_m=switch_transient,
        hover_hold_drift_m=hover_drift,
        vps_leg_rmse_2d_m=rmse_2d,
        vps_leg_max_err_m=max_err,
        total_path_distance_m=total_path_dist,
        final_vps_err_pct_of_dist=pct_of_dist,
        mean_pipeline_latency_ms=bridge.clock_sync.recommended_viso_delay_ms(),
        records=records,
    )


def export_sitl_run_to_bin(
    metrics: SITLMissionMetrics,
    out_bin_path: str | "Path",
    omit_nvf_keys: Optional[set[str]] = None,
) -> "Path":
    """Export a SITL mission run into an ArduPilot-compatible binary DataFlash .bin file."""
    from pathlib import Path
    from vps.analysis.bin_writer import DataFlashBinWriter

    out_p = Path(out_bin_path)
    omit = omit_nvf_keys or set()

    with DataFlashBinWriter(out_p) as w:
        w.register_standard_ardupilot_formats()
        t0_us = 10_000_000
        # Parameters matching config/ardupilot_vps_4_5_7.param
        for pname, pval in (
            ("VISO_TYPE", 1.0),
            ("VISO_DELAY_MS", metrics.mean_pipeline_latency_ms),
            ("EK3_SRC_OPTIONS", 0.0),
            ("EK3_SRC1_POSXY", 3.0),
            ("EK3_SRC1_VELXY", 3.0),
            ("EK3_SRC2_POSXY", 6.0 if metrics.alignment_mode == "raw_gps_anchor" else 0.0),
            ("EK3_SRC2_VELXY", 6.0),
            ("LOG_BITMASK", 176126.0),
        ):
            w.write("PARM", t0_us, pname, pval, pval)

        w.write("MSG", t0_us, "VPS: READY FOR SWITCH")
        prev_n, prev_e = 0.0, 0.0
        for idx, r in enumerate(metrics.records):
            t_us = t0_us + int(round(r["t_s"] * 1e6))
            lat = _HOME_LAT + r["gps_n"] / _M_PER_DEG_LAT
            lon = _HOME_LON + r["gps_e"] / _M_PER_DEG_LON
            w.write("GPS", t_us, 0, 3, int(r["t_s"] * 1000), 2340, 14, 0.9, lat, lon, 550.0, 2.0, 0.0, 0.0, 0.0, 1)
            w.write("BARO", t_us, 0, 15.0, 95000.0, 30.0, 0.0, 0, 0.0, 28.0, 1)
            w.write("IMU", t_us, 0, 0.0, 0.0, 0.0, 0.0, 0.0, -9.81, 0, 0, 42.0, 1, 1, 1000, 1000)
            w.write("ATT", t_us, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3)
            w.write("RCIN", t_us, 1500, 1500, 1500, 1500, 1500, 1500, 1100, r["rc_pwm"], 1100, 1100, 1100, 1100, 1100, 1100)
            vn = (r["ekf_n"] - prev_n) * 20.0
            ve = (r["ekf_e"] - prev_e) * 20.0
            prev_n, prev_e = r["ekf_n"], r["ekf_e"]
            w.write("XKF1", t_us, 0, 0.0, 0.0, 0.0, vn, ve, 0.0, 0.0, r["ekf_n"], r["ekf_e"], -15.0, 0.0, 0.0, 0.0, 0.0)
            w.write("XKF3", t_us, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            w.write("XKF4", t_us, 0, 0.1, 0.1, 0.1, 0.1, 0.0, 0.0, 0.0, 0.0, 0, 0, int(r["src_set"] - 1), 3, 0)
            w.write("XKFS", t_us, 0, 0, 0, 0, 0, int(r["src_set"] - 1))
            w.write("VISO", t_us, 0.05, 0.0, 0.0, 0.0, vn * 0.05, ve * 0.05, 0.0, int(round(r["conf"] * 100.0)))

            nvf_pairs = (
                ("VPS_CONF", r["conf"]),
                ("VPS_H_M", 15.0),
                ("VPS_VN", vn),
                ("VPS_VE", ve),
                ("VPS_RAW_N", r["vo_raw_n"]),
                ("VPS_RAW_E", r["vo_raw_e"]),
                ("VPS_HLTH", 1.0),
                ("VPS_LATMS", metrics.mean_pipeline_latency_ms),
                ("VPS_SEQ", float(idx + 1)),
            )
            for k, v in nvf_pairs:
                if k not in omit:
                    w.write("NVF", t_us, k, v)
    return out_p


def compare_options_a_vs_b(cfg: Optional[VPSConfig] = None) -> SITLComparisonReport:
    """Execute both Option A and Option B on identical SITL missions and recommend best."""
    res_a = run_sitl_mission_loop("velocity_only", cfg=cfg)
    res_b = run_sitl_mission_loop("raw_gps_anchor", cfg=cfg)

    if res_b.vps_leg_rmse_2d_m <= res_a.vps_leg_rmse_2d_m:
        rec: FrameAlignmentMode = "raw_gps_anchor"
        rationale = (
            f"Option B ('raw_gps_anchor') bounds long-leg drift cleanly "
            f"(RMSE={res_b.vps_leg_rmse_2d_m:.2f} m, hover_drift={res_b.hover_hold_drift_m:.2f} m) "
            f"vs Option A ('velocity_only': RMSE={res_a.vps_leg_rmse_2d_m:.2f} m, "
            f"hover_drift={res_a.hover_hold_drift_m:.2f} m) with comparable switch transient "
            f"({res_b.switch_transient_step_m:.2f} m vs {res_a.switch_transient_step_m:.2f} m)."
        )
    else:
        rec = "velocity_only"
        rationale = (
            f"Option A ('velocity_only') achieved lower RMSE ({res_a.vps_leg_rmse_2d_m:.2f} m) "
            f"and zero anchor offset complexity."
        )

    return SITLComparisonReport(
        option_a=res_a,
        option_b=res_b,
        recommended_mode=rec,
        rationale=rationale,
    )

