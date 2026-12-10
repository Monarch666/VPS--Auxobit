"""Regression tests for offline .bin VIO evaluation and VIO quality upgrades."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, List

import cv2
import numpy as np
import pytest

from vps.analysis.vio_evaluator import (
    evaluate_bin_log,
    replay_bin_with_improved_vio,
)
from vps.config import VPSConfig
from vps.health.gate import HealthGate
from vps.health.monitor import PiHealthSnapshot, SupervisorWatchdog
from vps.mavlink.bridge import MAVLink2Bridge
from vps.mavlink.chokepoint import ALLOWED_OUTBOUND_TYPES
from vps.mavlink.frame_alignment import AlignedPoseResult
from vps.vo.tracker import VOEstimate, VisualOdometryEngine


DEC5_BIN = Path(r"E:\VPS\DroneLogs\QUADROTOR\8\2026-12-05 19-47-16.bin")
DEC6_BIN = Path(r"E:\VPS\DroneLogs\QUADROTOR\8\2026-12-06 16-50-48.bin")
DEC8_BIN = Path(r"E:\VPS\DroneLogs\QUADROTOR\2026-12-08 15-49-12.bin")


def _make_textured_map(w: int = 960, h: int = 960, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    canvas = np.full((h, w), 128, dtype=np.float32)
    for _ in range(900):
        cx = int(rng.integers(20, w - 20))
        cy = int(rng.integers(20, h - 20))
        r = int(rng.integers(4, 18))
        val = float(rng.integers(30, 235))
        cv2.circle(canvas, (cx, cy), r, val, -1)
    for _ in range(250):
        x1, y1 = int(rng.integers(0, w)), int(rng.integers(0, h))
        x2 = int(np.clip(x1 + rng.integers(-60, 60), 0, w - 1))
        y2 = int(np.clip(y1 + rng.integers(-60, 60), 0, h - 1))
        cv2.line(canvas, (x1, y1), (x2, y2), float(rng.integers(20, 240)), 2)
    canvas = cv2.GaussianBlur(canvas, (3, 3), 0.7)
    return np.clip(canvas, 0, 255).astype(np.uint8)


class _DummyConn:
    def __init__(self) -> None:
        self.sent: List[Any] = []

    @property
    def mav(self) -> "_DummyConn":
        return self

    def __getattr__(self, name: str):
        def _rec(*args, **kwargs):
            self.sent.append((name, args, kwargs))

        return _rec

    def recv_match(self, blocking: bool = False):
        return None


def test_real_dec_bins_evaluator_metrics() -> None:
    """Offline evaluator extracts all requested metrics across Dec 5, Dec 6, and Dec 8 logs."""
    for bin_path in (DEC5_BIN, DEC6_BIN, DEC8_BIN):
        if not bin_path.is_file():
            pytest.skip(f"Flight .bin not present: {bin_path}")

    rep8 = evaluate_bin_log(DEC8_BIN)
    assert rep8.duration_s > 500.0
    assert rep8.max_height_m >= 65.0
    assert rep8.bands["<20m"].corr_xy > 0.70
    assert rep8.bands[">=45m"].noise_mps_hover > 1.0
    assert rep8.bands[">=45m"].rot_corr_residual > 0.30
    assert rep8.step_hist.max_step_m > 0.45
    assert rep8.step_hist.count_gt_0_2m > 100
    assert rep8.ekf_pos_error.sample_count > 1000
    assert rep8.vis_pos_error.sample_count > 1000

    rep6 = evaluate_bin_log(DEC6_BIN)
    assert rep6.max_height_m > 80.0
    assert rep6.step_hist.count_gt_0_2m > 1000

    rep5 = evaluate_bin_log(DEC5_BIN)
    assert rep5.duration_s > 200.0
    assert "<20m" in rep5.bands


@pytest.mark.parametrize(
    "bin_path",
    [DEC5_BIN, DEC6_BIN, DEC8_BIN],
    ids=["dec5", "dec6", "dec8"],
)
def test_closed_loop_bin_replay_meets_vio_regression_thresholds(bin_path: Path) -> None:
    """Replay Dec 5, 6, 8 flights through upgraded VIO and enforce regression thresholds."""
    if not bin_path.is_file():
        pytest.skip(f"Flight .bin not present: {bin_path}")

    rep = replay_bin_with_improved_vio(bin_path, pixel_noise_px=1.25, seed=42)

    # Threshold 1: No position step > 0.2 m/frame
    assert rep.step_hist.max_step_m <= 0.20, f"{bin_path.name}: max step {rep.step_hist.max_step_m:.4f} > 0.20"
    assert rep.step_hist.count_gt_0_2m == 0, f"{bin_path.name}: count>0.2m={rep.step_hist.count_gt_0_2m}"

    # Threshold 2: Rotation residual correlation < 0.3 in every populated altitude band
    for b_name in ("<20m", "20-45m", ">=45m"):
        b = rep.bands[b_name]
        if b.sample_count >= 50:
            assert b.rot_corr_residual < 0.30, f"{bin_path.name} {b_name}: rot_corr_res={b.rot_corr_residual:.3f}"
            if b_name != "<20m":
                assert b.rot_corr_raw < 0.30, f"{bin_path.name} {b_name}: rot_corr_raw={b.rot_corr_raw:.3f}"

    # Threshold 3: Hover noise < 0.3 m/s around 30 m (20-45m / 25-35m) and <20m
    if rep.bands["20-45m"].sample_count >= 50:
        assert rep.bands["20-45m"].noise_mps_hover < 0.30
        assert rep.bands["20-45m"].corr_xy > 0.80
        assert abs(rep.bands["20-45m"].best_lag_s) < 0.20
    if rep.bands["25-35m"].sample_count >= 50:
        assert rep.bands["25-35m"].noise_mps_hover < 0.30
    if rep.bands["<20m"].sample_count >= 50:
        assert rep.bands["<20m"].noise_mps_hover < 0.30
        assert rep.bands["<20m"].corr_xy > 0.80

    # High-altitude logs must exercise LIMITED mode when SNR drops
    if rep.max_height_m >= 50.0:
        assert (rep.limited_frac or 0.0) > 0.05


def test_end_to_end_tracker_30m_hover_noise_and_step_ceiling() -> None:
    """Full image-based VisualOdometryEngine at 30 m hover with camera jitter meets noise and step thresholds."""
    cfg = VPSConfig.from_yaml("config/pi4_imx296.yaml")
    vo = VisualOdometryEngine(cfg.camera, cfg.vo, cfg.height)
    world = _make_textured_map()

    w, h = cfg.camera.proc_width, cfg.camera.proc_height
    f_eff = float(vo.intr.f_eff_px)
    h_m = 30.0
    rng = np.random.default_rng(123)
    cx0, cy0 = world.shape[1] * 0.5, world.shape[0] * 0.5

    vels = []
    pos_list = []
    confs = []
    snrs = []
    for k in range(75):
        t_s = 10.0 + k / 30.0
        # 1.2 px RMS camera jitter while hovering at 30 m
        dx_px = float(rng.normal(0.0, 0.85))
        dy_px = float(rng.normal(0.0, 0.85))
        M = np.array([[1.0, 0.0, w * 0.5 - cx0 + dx_px], [0.0, 1.0, h * 0.5 - cy0 + dy_px]], dtype=np.float32)
        crop = cv2.warpAffine(world, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        res = vo.process_frame(crop, t_s, height_m=h_m, attitude_rpy_rad=np.zeros(3), gyro_rad_s=np.zeros(3))
        assert res.valid
        if k >= 10:
            vels.append(res.vel_ned_mps[:2].copy())
            pos_list.append(res.pos_ned_m[:2].copy())
            confs.append(res.confidence)
            snrs.append(res.snr)

    v_arr = np.asarray(vels, dtype=np.float64)
    p_arr = np.asarray(pos_list, dtype=np.float64)
    hover_rms = float(np.sqrt(0.5 * np.mean(v_arr ** 2)))
    max_step = float(np.max(np.hypot(np.diff(p_arr[:, 0]), np.diff(p_arr[:, 1]))))
    # Honest uncertainty should reflect ~1 px noise / long baseline at 30 m and lower confidence than 0.98
    assert hover_rms < 0.30, f"30m hover noise {hover_rms:.3f} >= 0.30 m/s"
    assert max_step <= 0.20, f"30m hover max position step {max_step:.3f} > 0.20 m/frame"
    assert float(np.mean(confs)) < 0.90
    assert float(np.mean(snrs)) < 8.0


def test_200hz_imu_gyro_rotation_compensation_and_honest_covariance_and_limited_gate() -> None:
    """High-rate gyro integration reduces rotation residual below 0.3, sends honest ODOMETRY cov, and keeps whitelist/gating intact."""
    cfg = VPSConfig.from_yaml("config/pi4_imx296.yaml")
    cfg.safety.log_only = False
    cfg.safety.enable_fc_send = True

    bridge = MAVLink2Bridge(cfg.mavlink, cfg.height, cfg.safety)
    conn = _DummyConn()
    bridge.attach_connection_sync(conn)

    # Feed 200 Hz IMU gyro and verify integrated attitude tracks exact pitch/roll
    t0 = 5.0
    for step in range(401):
        t_s = t0 + step * 0.005  # 200 Hz
        p_rate = 0.35 * math.cos(2.0 * math.pi * 0.8 * (t_s - t0))
        q_rate = -0.30 * math.sin(2.0 * math.pi * 0.8 * (t_s - t0))
        roll = (0.35 / (2.0 * math.pi * 0.8)) * math.sin(2.0 * math.pi * 0.8 * (t_s - t0))
        pitch = (0.30 / (2.0 * math.pi * 0.8)) * (math.cos(2.0 * math.pi * 0.8 * (t_s - t0)) - 1.0)
        if step % 4 == 0:
            bridge.telemetry.update_attitude(t_s, roll, pitch, 0.0)
        bridge.telemetry.update_gyro(t_s, np.array([p_rate, q_rate, 0.0], dtype=np.float64))

    att_mid = bridge.telemetry.integrate_attitude(t0 + 1.015, max_gap_s=0.5)
    assert att_mid is not None
    expected_roll = (0.35 / (2.0 * math.pi * 0.8)) * math.sin(2.0 * math.pi * 0.8 * 1.015)
    assert abs(float(att_mid[0]) - expected_roll) < 0.01

    st = bridge.telemetry.get_stream_status(now_s=t0 + 2.0, max_imu_age_s=0.5, max_height_age_s=0.5)
    assert st["gyro_hz"] > 180.0

    # Check ODOMETRY covariance scales honestly with vel_std_mps & pos_std_m
    pose = AlignedPoseResult(
        mode="raw_gps_anchor",
        pos_ned_m=np.array([1.0, 2.0, -45.0]),
        anchor_offset_ne_m=np.zeros(2),
        anchor_frozen=False,
        pos_std_m=1.4,
        reset_counter=0,
    )
    ok = bridge.send_odometry(
        capture_mono_ns=int((t0 + 2.0) * 1e9),
        aligned_pose=pose,
        vel_body_mps=np.array([0.5, -0.2, 0.0]),
        attitude_rpy_rad=np.zeros(3),
        confidence=0.65,
        vel_std_mps=0.80,
        pos_std_m=1.40,
        vel_time_mono_ns=int((t0 + 1.55) * 1e9),
    )
    assert ok
    odom_msgs = [m for m in conn.sent if m[0] == "odometry_send"]
    assert len(odom_msgs) == 1
    args = odom_msgs[0][1]
    # pose_covariance[0] == 1.4^2, velocity_covariance[0] == 0.8^2, timestamp stays at capture_mono_ns
    assert abs(float(args[13][0]) - (1.40 ** 2)) < 1e-4
    assert abs(float(args[14][0]) - (0.80 ** 2)) < 1e-4
    assert int(args[0]) == int((t0 + 2.0) * 1_000_000)

    # Check HealthGate LIMITED when SNR is low without changing allow_send flight gating
    wd = SupervisorWatchdog(max_imu_age_s=0.5, max_frame_gap_s=0.35)
    gate = HealthGate(wd, min_confidence=0.45, ready_streak_required=1, min_ready_tx_hz=0.0, min_ready_snr=2.0)
    wd.record_frame(10.0)
    wd.record_fc_telemetry(10.0)
    snap = PiHealthSnapshot(10.0, 50.0, 0, [], [], "performance", 0.5, True, "OK")
    low_snr_vo = VOEstimate(
        timestamp_s=10.0,
        dt_s=0.033,
        valid=True,
        height_valid=True,
        height_m=55.0,
        vel_body_mps=np.zeros(3),
        vel_ned_mps=np.zeros(3),
        pos_ned_m=np.array([0.0, 0.0, -55.0]),
        num_features=120,
        num_inliers=95,
        inlier_ratio=0.79,
        median_flow_px=0.8,
        confidence=0.65,
        keyframe_reset=False,
        status="HOVER",
        vel_std_mps=0.85,
        snr=1.1,
    )
    dec = gate.evaluate(
        vo_res=low_snr_vo,
        now_s=10.0,
        pi_snapshot=snap,
        fc_send_enabled=True,
        has_attitude=True,
        has_gyro=True,
        has_height=True,
        telem_too_old=False,
    )
    assert dec.allow_send is True
    assert dec.gate_label == "LIMITED"
    assert dec.state_code == pytest.approx(0.75)
    assert dec.statustext_alert is not None and "LIMITED" in dec.statustext_alert

    # Whitelist must remain unchanged
    assert "COMMAND_LONG" not in ALLOWED_OUTBOUND_TYPES
    assert "REQUEST_DATA_STREAM" not in ALLOWED_OUTBOUND_TYPES

