"""Tests for EKF-local frame alignment, source-set detection, yaw jump handling, drift awareness, and Dec 9 replay."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from vps.analysis.vio_evaluator import simulate_ekf_alignment_on_bin
from vps.app import MinimalVPSApp
from vps.camera.capture import MockYBackend
from vps.cli import build_parser, resolve_config
from vps.config import HeightConfig, MAVLinkConfig, VPSConfig
from vps.health.gate import HealthGate
from vps.health.monitor import PiHealthSnapshot, SupervisorWatchdog
from vps.mavlink.bridge import FCTelemetryBuffer
from vps.mavlink.frame_alignment import EKFLocalAligner


def _find_dec9_1303_bin() -> Path:
    candidates = [
        Path("C:/Users/aadar/.gemini/antigravity/brain/570db317-2e8e-4962-88ac-ca80b5425bf1/.user_uploaded/media_1796885410844_dacc692f.bin"),
        Path(__file__).resolve().parent.parent / "logs" / "6_09-12-2026_13-03-50.bin",
    ]
    for p in candidates:
        if p.is_file():
            return p
    return candidates[0]


DEC9_1303_BIN = _find_dec9_1303_bin()


class _TestMav:
    def __init__(self, out_list) -> None:
        self._out = out_list
        from pymavlink.dialects.v20 import ardupilotmega as mavlink2

        self.enc = mavlink2.MAVLink(None)

    def send(self, msg, force_mavlink1=False) -> None:
        self._out.append(msg)

    def __getattr__(self, name):
        if name.endswith("_send"):
            enc_fn = getattr(self.enc, name[:-5] + "_encode")

            def _cap(*args, **kwargs):
                msg = enc_fn(*args, **kwargs)
                self._out.append(msg)

            return _cap
        return getattr(self.enc, name)


class _TestConn:
    def __init__(self) -> None:
        self.sent = []
        self.mav = _TestMav(self.sent)

    def write(self, data: bytes) -> int:
        return len(data)


def test_ekf_aligner_freeze_fast_recovery_and_reset_counter() -> None:
    aligner = EKFLocalAligner(
        fast_tau_s=0.35,
        normal_tau_s=1.5,
        fast_window_s=2.5,
        reset_step_thresh_m=0.50,
        ready_max_delta_m=0.30,
        ready_window_s=2.0,
        drift_floor_m=0.45,
        drift_growth_pct=0.05,
        drift_warn_m=3.0,
    )

    # Set 1 (GPS): VO origin starts 18 m away from EKF local origin (5.0, -3.0)
    raw = np.array([23.0, -3.0, -10.0], dtype=np.float64)
    ekf_ne = (5.0, -3.0)
    for k in range(60):  # 3.0 s at 20 Hz
        res = aligner.align(
            now_s=10.0 + 0.05 * k,
            vo_raw_pos_ned=raw,
            height_m=10.0,
            ekf_local_ne=ekf_ne,
            ekf_local_valid=True,
            vo_healthy=True,
            source_set=1,
        )
    assert res.aligned is True
    assert res.offset_frozen is False
    assert np.allclose(res.pos_ned_m[:2], np.array([5.0, -3.0]), atol=0.1)
    rst_before_vps = res.reset_counter
    assert rst_before_vps == 0  # slow steady tracking must not bump reset counter

    # Switch to Set 3 (VPS): offset must FREEZE completely, even if FC EKF jumps +50 m
    frozen_off = res.offset_ne_m.copy()
    raw_moving = raw.copy()
    for k in range(1, 201):  # fly 100 m north slowly -> expect drift + drift_warn
        raw_moving[0] += 0.50
        res_vps = aligner.align(
            now_s=13.0 + 0.05 * k,
            vo_raw_pos_ned=raw_moving,
            height_m=10.0,
            ekf_local_ne=(999.0, 999.0),  # bogus/loop EKF pos must NEVER affect frozen offset
            ekf_local_valid=True,
            vo_healthy=True,
            source_set=3,
        )
        assert res_vps.offset_frozen is True
        assert np.allclose(res_vps.offset_ne_m, frozen_off, atol=1e-9)
        assert res_vps.reset_counter == rst_before_vps
    assert res_vps.vps_drift_m > 90.0
    assert res_vps.pos_std_m > 3.0
    assert res_vps.drift_warn is True

    # Return to Set 1 (GPS) with a 12 m accumulated VO error -> fast tau + reset_counter++ (>0.50m step)
    ekf_after = (raw_moving[0] + frozen_off[0] + 12.0, raw_moving[1] + frozen_off[1])
    for k in range(1, 30):  # 1.5 s fast recovery
        res_ret = aligner.align(
            now_s=23.0 + 0.05 * k,
            vo_raw_pos_ned=raw_moving,
            height_m=10.0,
            ekf_local_ne=ekf_after,
            ekf_local_valid=True,
            vo_healthy=True,
            source_set=1,
        )
    assert res_ret.offset_frozen is False
    assert res_ret.reset_counter > rst_before_vps
    assert math.hypot(res_ret.pos_ned_m[0] - ekf_after[0], res_ret.pos_ned_m[1] - ekf_after[1]) < 0.8


def test_source_set_priority_debounce_mid_switch_and_yaw_jump() -> None:
    telem = FCTelemetryBuffer(HeightConfig())

    # Only RC7 available at start: middle PWM (1500) -> Set 2 (unsafe / unknown for VPS)
    for k in range(5):
        t = 1.0 + 0.05 * k
        telem.update_rc_channels({7: 1500})
        st = telem.get_source_set_status(t, channel=7, set1_max_pwm=1250, set3_min_pwm=1750, debounce_s=0.15)
    assert st["active_set"] == 2
    assert st["is_safe_known"] is False

    # STATUSTEXT disagrees with RC7 (RC7=1050 GPS, STATUSTEXT="Using EKF Source Set 3") -> trust STATUSTEXT + log disagree
    telem.update_rc_channels({7: 1050})
    telem.update_statustext("Using EKF Source Set 3", t_s=2.0)
    st2 = telem.get_source_set_status(2.05, channel=7, set1_max_pwm=1250, set3_min_pwm=1750, debounce_s=0.15)
    assert st2["active_set"] == 3
    assert st2["origin"] == "STATUSTEXT"
    assert st2["disagree"] is True
    assert st2["log_disagree"] is True

    # Rapid RC7 bounce shorter than debounce_s (0.15 s) must not flip settled Set 1 -> Set 3 until held
    telem2 = FCTelemetryBuffer(HeightConfig())
    telem2.update_rc_channels({7: 1050})
    telem2.get_source_set_status(5.0, channel=7, debounce_s=0.15)
    telem2.get_source_set_status(5.20, channel=7, debounce_s=0.15)
    telem2.update_rc_channels({7: 1950})
    st_bounce = telem2.get_source_set_status(5.25, channel=7, debounce_s=0.15)
    assert st_bounce["active_set"] == 1
    st_held = telem2.get_source_set_status(5.45, channel=7, debounce_s=0.15)
    assert st_held["active_set"] == 3

    # Yaw jump > 10 deg in < 0.5 s AND "emergency yaw reset" STATUSTEXT trigger suppression window
    telem2.update_attitude(6.0, 0.0, 0.0, math.radians(10.0))
    telem2.update_attitude(6.1, 0.0, 0.0, math.radians(28.0))
    supp, cnt, reason = telem2.get_yaw_jump_status(6.2)
    assert supp is True
    assert cnt == 1
    assert "YAW_STEP" in reason
    supp_later, _, _ = telem2.get_yaw_jump_status(8.0)
    assert supp_later is False
    telem2.update_statustext("EKF3 IMU0 emergency yaw reset", t_s=9.0)
    supp2, cnt2, reason2 = telem2.get_yaw_jump_status(9.2)
    assert supp2 is True
    assert cnt2 == 2
    assert "EMERGENCY_YAW_RESET" in reason2


def test_toggle_stress_and_unknown_source_zero_odom_gaps() -> None:
    aligner = EKFLocalAligner()
    telem = FCTelemetryBuffer(HeightConfig())
    wd = SupervisorWatchdog()
    gate = HealthGate(watchdog=wd, min_confidence=0.45, min_ready_tx_hz=0.0)

    # Synthetic 15-second stress scenario:
    # 0..3s: Set 1 stationary (initial align)
    # 3..6s: Rapid 0.2s toggling between RC7=1051 and RC7=1951
    # 6..8s: Middle switch RC7=1500 (Set 2 unsafe)
    # 8..10s: Unknown source (RC7=0 / invalid)
    # 10..12s: Set 1 + yaw jump 25 deg
    # 12..15s: Clean Set 1 recovery + Set 3 hold
    from vps.vo.tracker import VOEstimate

    max_err_set3_m = 0.0
    odom_gaps = 0
    saw_mid_not_ready = False
    saw_mid_align0 = False

    t0 = 100.0
    for step in range(300):  # 15 s at 20 Hz
        t = t0 + 0.05 * step
        rel = 0.05 * step
        yaw_rad = math.radians(25.0) if (10.0 <= rel < 10.5) else 0.0

        if rel < 3.0:
            pwm = 1051
        elif rel < 6.0:
            pwm = 1951 if (int((rel - 3.0) / 0.20) % 2 == 0) else 1051
        elif rel < 8.0:
            pwm = 1500
        elif rel < 10.0:
            pwm = 0
        elif rel < 13.5:
            pwm = 1051
        else:
            pwm = 1951

        true_n = 1.5 * math.sin(0.3 * rel)
        true_e = -2.0 + 0.5 * math.cos(0.2 * rel)
        raw_vo_n = true_n - 12.0 + 0.03 * rel
        raw_vo_e = true_e + 8.5 - 0.02 * rel

        telem.update_rc_channels({7: pwm})
        telem.update_attitude(t, 0.0, 0.0, yaw_rad, gyro_rpy=np.zeros(3))
        telem.update_local_position_ned(t, -15.0, x_n=true_n, y_e=true_e)

        wd.record_frame(t)
        wd.record_fc_telemetry(t)

        lpn_xy, lpn_ok, _ = telem.get_local_position_ned(t)
        src_st = telem.get_source_set_status(t, channel=7, debounce_s=0.15)
        yaw_supp, _, _ = telem.get_yaw_jump_status(t)

        res = aligner.align(
            now_s=t,
            vo_raw_pos_ned=np.array([raw_vo_n, raw_vo_e, -15.0]),
            height_m=15.0,
            ekf_local_ne=lpn_xy,
            ekf_local_valid=lpn_ok,
            vo_healthy=True,
            source_set=int(src_st["active_set"]),
            yaw_jump_active=yaw_supp,
        )
        if not np.all(np.isfinite(res.pos_ned_m)):
            odom_gaps += 1

        vo_dummy = VOEstimate(
            timestamp_s=t,
            dt_s=0.05,
            valid=True,
            height_valid=True,
            height_m=15.0,
            vel_body_mps=np.zeros(3),
            vel_ned_mps=np.zeros(3),
            pos_ned_m=np.array([raw_vo_n, raw_vo_e, -15.0]),
            num_features=120,
            num_inliers=95,
            inlier_ratio=0.79,
            median_flow_px=0.3,
            confidence=0.85,
            keyframe_reset=False,
            status="TRACKING",
            snr=8.0,
            vel_std_mps=0.08,
        )
        dec = gate.evaluate(
            vo_res=vo_dummy,
            now_s=t,
            pi_snapshot=PiHealthSnapshot(t, 45.0, 0, [], [], "performance", 0.5, True, "OK"),
            fc_send_enabled=True,
            has_attitude=True,
            has_gyro=True,
            has_height=True,
            telem_too_old=False,
            height_m=15.0,
            ekf_align_ok=res.aligned,
            ekf_align_reason=res.reason,
            fc_pos_valid=lpn_ok,
            source_set_safe=bool(src_st["is_safe_known"]),
        )

        # Must NEVER drop ODOMETRY stream during Set 2 / unknown / yaw jump after warmup
        if step >= gate.ready_streak_required + 2:
            assert dec.allow_send is True

        if 6.2 <= rel < 8.0:
            saw_mid_align0 = saw_mid_align0 or (not res.aligned)
            saw_mid_not_ready = saw_mid_not_ready or (not dec.vps_ready and dec.gate_label == "ALIGNING")
        if 8.2 <= rel < 10.0:
            assert res.aligned is False
            assert dec.vps_ready is False
        if rel >= 13.7:
            err = math.hypot(res.pos_ned_m[0] - true_n, res.pos_ned_m[1] - true_e)
            max_err_set3_m = max(max_err_set3_m, err)

    assert odom_gaps == 0
    assert saw_mid_align0 is True
    assert saw_mid_not_ready is True
    assert max_err_set3_m < 1.0


def test_app_flag_default_vs_new_alignment_and_zero_gaps() -> None:
    # Base programmatic VPSConfig keeps legacy alignment until opted in; Pi YAML enables production flight pipeline
    cfg_default = VPSConfig()
    assert cfg_default.mavlink.use_new_frame_alignment is False
    cfg_pi = VPSConfig.from_yaml("config/pi4_imx296.yaml")
    assert cfg_pi.mavlink.use_new_frame_alignment is True
    assert cfg_pi.vo.allow_new_estimator_promote is True

    # CLI --use-new-alignment overrides to True
    args = build_parser().parse_args(["--use-new-alignment", "--enable-fc-send"])
    cfg_new = resolve_config(args)
    assert cfg_new.mavlink.use_new_frame_alignment is True

    # Run MinimalVPSApp with use_new_frame_alignment=True through Set 1 + Yaw Jump + verify ODOMETRY has 0 gaps
    cfg_new.camera.proc_width = 320
    cfg_new.camera.proc_height = 240
    cam = MockYBackend(320, 240, fps=25.0, max_frames=30)
    cam.open()
    app = MinimalVPSApp(cfg_new, camera_backend=cam, use_multiprocess_capture=False)
    conn = _TestConn()
    app.bridge.attach_connection_sync(conn)

    snap = PiHealthSnapshot(1.0, 48.0, 0x0, [], [], "performance", 0.5, True, "OK")
    t0 = 100.0
    try:
        for idx in range(25):
            sample = cam.read_y_frame()
            assert sample is not None
            t_s = sample.timestamp_ns * 1e-9
            yaw = math.radians(25.0) if idx >= 18 else 0.0
            app.bridge.telemetry.update_attitude(t_s, 0.0, 0.0, yaw, gyro_rpy=np.zeros(3))
            app.bridge.telemetry.update_gyro(t_s, np.zeros(3))
            app.bridge.telemetry.update_local_position_ned(t_s, -15.0, x_n=10.0, y_e=-5.0)
            app.bridge.telemetry.update_rc_channels({7: 1051})
            app.step_once(sample.y_plane, sample.timestamp_ns, sample.seq, pi_snapshot=snap)
    finally:
        app.stop()

    odom_msgs = [m for m in conn.sent if m.get_type() == "ODOMETRY"]
    st_msgs = [m.text for m in conn.sent if m.get_type() == "STATUSTEXT"]
    assert len(odom_msgs) >= 15
    assert any("YAW JUMP" in txt for txt in st_msgs)


def test_dec9_1303_flight_bin_replay_passes_switch_jump_limits() -> None:
    if not DEC9_1303_BIN.is_file():
        pytest.skip(f"Dec 9 13:03 flight log not present on this host: {DEC9_1303_BIN}")

    rep = simulate_ekf_alignment_on_bin(DEC9_1303_BIN)
    assert rep.total_switches == 21
    assert rep.to_vps_stationary_count == 10
    assert rep.to_gps_stationary_count == 6
    assert rep.moving_switch_count == 5
    assert rep.sim_odom_gaps == 0
    assert rep.yaw_jumps_detected >= 1
    assert rep.to_vps_stationary_max_logged_jump_m > 15.0
    assert rep.to_vps_stationary_max_sim_jump_m < 1.5
    assert rep.to_gps_stationary_max_sim_jump_m < 3.0
    assert rep.overall_pass is True


def test_hover_jitter_does_not_inflate_vps_drift_and_uninit_no_drift_warn() -> None:
    aligner = EKFLocalAligner(drift_warn_m=3.0)
    # Uninitialized Set 3 must not raise misleading DRIFT HIGH warning (vps_drift=0.0m)
    res_uninit = aligner.align(1.0, np.zeros(3), 0.1, None, False, False, source_set=3)
    assert res_uninit.drift_warn is False

    # Initialize on Set 1, switch to Set 3, jitter +/-1.5 cm at 20 Hz for 5 s
    raw = np.array([0.0, 0.0, -15.0], dtype=np.float64)
    for k in range(50):
        aligner.align(2.0 + 0.05 * k, raw, 15.0, (0.0, 0.0), True, True, source_set=1)
    rng = np.random.default_rng(7)
    for k in range(100):
        jit = raw.copy()
        jit[:2] += rng.normal(0.0, 0.012, size=2)
        res_vps = aligner.align(5.0 + 0.05 * k, jit, 15.0, (0.0, 0.0), True, True, source_set=3)
    assert res_vps.vps_drift_m < 0.25


def test_yaw_jump_exit_bumps_odometry_reset_counter() -> None:
    cfg = VPSConfig.from_yaml("config/pi4_imx296.yaml")
    cfg.camera.proc_width = 320
    cfg.camera.proc_height = 240
    cfg.safety.log_only = False
    cfg.safety.enable_fc_send = True
    cam = MockYBackend(320, 240, fps=20.0, max_frames=60)
    cam.open()
    app = MinimalVPSApp(cfg, camera_backend=cam, use_multiprocess_capture=False)
    conn = _TestConn()
    app.bridge.attach_connection_sync(conn)
    snap = PiHealthSnapshot(1.0, 48.0, 0x0, [], [], "performance", 0.5, True, "OK")
    try:
        for idx in range(55):
            s = cam.read_y_frame()
            assert s is not None
            t_s = s.timestamp_ns * 1e-9
            yaw = math.radians(25.0) if idx >= 18 else 0.0
            app.bridge.telemetry.update_attitude(t_s, 0.0, 0.0, yaw, gyro_rpy=np.zeros(3))
            app.bridge.telemetry.update_gyro(t_s, np.zeros(3))
            app.bridge.telemetry.update_local_position_ned(t_s, -15.0, x_n=0.1 * idx, y_e=0.0)
            app.bridge.telemetry.update_rc_channels({7: 1051})
            app.step_once(s.y_plane, s.timestamp_ns, s.seq, pi_snapshot=snap)
    finally:
        app.stop()
    rsts = [int(m.reset_counter) for m in conn.sent if m.get_type() == "ODOMETRY"]
    assert len(rsts) >= 20
    # Must bump reset_counter at least on yaw-jump entry AND yaw-jump exit (>=2 bumps beyond initial)
    assert max(rsts) - min(rsts) >= 2


def test_continuous_set1_slow_gps_wander_does_not_spam_reset_counter() -> None:
    """Cumulative slow drift > reset_step_thresh_m during steady Set 1 tracking must not bump reset_counter."""
    aligner = EKFLocalAligner(
        fast_tau_s=0.35,
        normal_tau_s=1.5,
        fast_window_s=2.5,
        reset_step_thresh_m=0.50,
    )
    t0 = 10.0
    # Warm past fast window (0..4s stationary)
    for i in range(80):
        res = aligner.align(
            now_s=t0 + 0.05 * i,
            vo_raw_pos_ned=np.array([0.0, 0.0, -15.0]),
            height_m=15.0,
            ekf_local_ne=(0.0, 0.0),
            ekf_local_valid=True,
            vo_healthy=True,
            source_set=1,
        )
    assert res.reset_counter == 0

    # Steady Set 1 flight with > 3 m cumulative smooth divergence between raw VO and GPS
    for i in range(80, 380):
        rel = 0.05 * (i - 80)
        res = aligner.align(
            now_s=t0 + 0.05 * i,
            vo_raw_pos_ned=np.array([0.0, 0.0, -15.0]),
            height_m=15.0,
            ekf_local_ne=(0.25 * rel, 0.0),
            ekf_local_valid=True,
            vo_healthy=True,
            source_set=1,
        )
    assert res.reset_counter == 0


def test_pilot_yaw_turn_matching_gyro_not_flagged_and_single_fast_recovery_bump() -> None:
    """Commanded RC4 yaw turns (matching GyrZ) must not falsely fire YAW JUMP,
    uncommanded EKF yaw snaps (GyrZ=0) must still fire, and Set 3->1 7.6m recovery bumps reset_counter once."""
    telem = FCTelemetryBuffer(HeightConfig())
    t0 = 100.0
    yaw = math.radians(336.0)
    gz = math.radians(-74.0)
    for k in range(20):
        t = t0 + 0.033 * k
        if 4 <= k <= 19:
            yaw -= abs(gz) * 0.033
            g_cur = gz
        else:
            g_cur = 0.0
        telem.update_attitude(t, 0.0, 0.0, math.atan2(math.sin(yaw), math.cos(yaw)), gyro_rpy=np.array([0.0, 0.0, g_cur]))
        supp, cnt, _ = telem.get_yaw_jump_status(t)
        assert not supp and cnt == 0

    # Uncommanded EKF snap (+22 deg with zero gyro) must still fire
    telem.update_attitude(t0 + 0.70, 0.0, 0.0, math.atan2(math.sin(yaw + math.radians(22.0)), math.cos(yaw + math.radians(22.0))), gyro_rpy=np.zeros(3))
    supp_bad, cnt_bad, reason_bad = telem.get_yaw_jump_status(t0 + 0.71)
    assert supp_bad is True and cnt_bad == 1 and "YAW_STEP" in reason_bad

    # Fast Set 3 -> Set 1 recovery with 7.6m shift must bump reset_counter once, not on every frame
    aligner = EKFLocalAligner(fast_tau_s=0.35, normal_tau_s=1.5, fast_window_s=2.5, reset_step_thresh_m=0.50)
    for i in range(40):
        aligner.align(now_s=10.0 + 0.033 * i, vo_raw_pos_ned=np.zeros(3), height_m=15.0, ekf_local_ne=(0.0, 0.0), ekf_local_valid=True, vo_healthy=True, source_set=1)
    aligner.align(now_s=11.4, vo_raw_pos_ned=np.zeros(3), height_m=15.0, ekf_local_ne=(0.0, 0.0), ekf_local_valid=True, vo_healthy=True, source_set=3)
    for i in range(90):
        res = aligner.align(now_s=11.5 + 0.033 * i, vo_raw_pos_ned=np.zeros(3), height_m=15.0, ekf_local_ne=(7.6, 0.0), ekf_local_valid=True, vo_healthy=True, source_set=1)
    assert res.reset_counter == 1


def test_fast_recovery_2m_accumulates_cum_delta_and_dedicated_gyro_not_mixed() -> None:
    """A 2.0 m Set 3 -> Set 1 recovery (each EMA step < 0.50 m) must still bump reset_counter once via cum_m,
    and active dedicated IMU gyro must not be mixed with ATTITUDE Euler rates (with stale fallback)."""
    aligner = EKFLocalAligner(fast_tau_s=0.35, normal_tau_s=1.5, fast_window_s=2.5, reset_step_thresh_m=0.50)
    for i in range(40):
        aligner.align(now_s=10.0 + 0.033 * i, vo_raw_pos_ned=np.zeros(3), height_m=15.0, ekf_local_ne=(0.0, 0.0), ekf_local_valid=True, vo_healthy=True, source_set=1)
    aligner.align(now_s=11.4, vo_raw_pos_ned=np.zeros(3), height_m=15.0, ekf_local_ne=(0.0, 0.0), ekf_local_valid=True, vo_healthy=True, source_set=3)
    for i in range(90):
        res = aligner.align(now_s=11.5 + 0.033 * i, vo_raw_pos_ned=np.zeros(3), height_m=15.0, ekf_local_ne=(2.0, 0.0), ekf_local_valid=True, vo_healthy=True, source_set=1)
    assert res.reset_counter == 1

    telem = FCTelemetryBuffer(HeightConfig())
    telem.update_gyro(10.0, np.array([0.1, 0.0, 0.0]))
    telem.update_attitude(10.02, 0.0, 0.0, 0.0, gyro_rpy=np.array([0.9, 0.0, 0.0]))
    g_mid = telem.interpolate_gyro(10.02)
    assert g_mid is not None and abs(float(g_mid[0]) - 0.1) < 1e-6
    assert len(telem._gyro_samples) == 1
    # Once dedicated gyro is stale (> 0.25 s), ATTITUDE gyro takes over seamlessly
    telem.update_attitude(10.40, 0.0, 0.0, 0.0, gyro_rpy=np.array([0.3, 0.0, 0.0]))
    g_fb = telem.interpolate_gyro(10.40)
    assert g_fb is not None and abs(float(g_fb[0]) - 0.3) < 1e-6


def test_ekf_aligner_robust_span_and_hysteresis() -> None:
    """Single GPS outlier must not trip OFF_SHIFT (p95-p05), and aligned state uses 1.4x exit hysteresis."""
    aligner = EKFLocalAligner(ready_max_delta_m=0.50, ready_window_s=2.0)
    # Warm up aligned at 0.0
    for i in range(40):
        res = aligner.align(
            now_s=10.0 + 0.05 * i,
            vo_raw_pos_ned=np.zeros(3),
            height_m=15.0,
            ekf_local_ne=(0.0, 0.0),
            ekf_local_valid=True,
            vo_healthy=True,
            source_set=1,
        )
    assert res.aligned is True and res.reason == "ALIGNED"

    # Inject a single outlier spike into offset history -> p95-p05 ignores it
    aligner._offset_hist.append((12.0, 0.90, 0.0))
    res_spk = aligner.align(
        now_s=12.05,
        vo_raw_pos_ned=np.zeros(3),
        height_m=15.0,
        ekf_local_ne=(0.0, 0.0),
        ekf_local_valid=True,
        vo_healthy=True,
        source_set=1,
    )
    assert res_spk.aligned is True

    # Build a steady 0.60 m spread (between 0.50 enter and 0.70 exit): must STAY aligned via hysteresis
    aligner._offset_hist.clear()
    for i in range(20):
        val = 0.0 if i < 10 else 0.60
        aligner._offset_hist.append((12.1 + 0.05 * i, val, 0.0))
    res_mid = aligner.align(
        now_s=13.10,
        vo_raw_pos_ned=np.zeros(3),
        height_m=15.0,
        ekf_local_ne=(0.30, 0.0),
        ekf_local_valid=True,
        vo_healthy=True,
        source_set=1,
    )
    assert res_mid.aligned is True

    # Exceed 0.70 m exit threshold -> must drop out with >0.70m reason
    aligner._offset_hist.clear()
    for i in range(20):
        val = 0.0 if i < 10 else 0.85
        aligner._offset_hist.append((13.2 + 0.05 * i, val, 0.0))
    res_out = aligner.align(
        now_s=14.20,
        vo_raw_pos_ned=np.zeros(3),
        height_m=15.0,
        ekf_local_ne=(0.40, 0.0),
        ekf_local_valid=True,
        vo_healthy=True,
        source_set=1,
    )
    assert res_out.aligned is False and ">0.70m" in res_out.reason

    # Rounding-tie case (0.703 > 0.70) must print 3 decimals so it never looks like 0.70>0.70m
    aligner.align(
        now_s=14.30,
        vo_raw_pos_ned=np.zeros(3),
        height_m=15.0,
        ekf_local_ne=(0.0, 0.0),
        ekf_local_valid=True,
        vo_healthy=True,
        source_set=1,
    )
    aligner._was_aligned_set1 = True
    aligner._offset_hist.clear()
    for i in range(20):
        val = 0.0 if i < 10 else 0.703
        aligner._offset_hist.append((14.4 + 0.05 * i, val, 0.0))
    res_tie = aligner.align(
        now_s=15.40,
        vo_raw_pos_ned=np.zeros(3),
        height_m=15.0,
        ekf_local_ne=(0.35, 0.0),
        ekf_local_valid=True,
        vo_healthy=True,
        source_set=1,
    )
    assert res_tie.aligned is False and "0.703>0.70m" in res_tie.reason


def test_mag_interference_monitor_and_ground_mag_anomaly() -> None:
    """Detect sustained armed mag norm drop (CompassMot warning) and catch EKF3 ground mag anomaly."""
    telem = FCTelemetryBuffer(HeightConfig())
    # Disarmed ground baseline around 500 mGa
    telem.update_heartbeat(1.0, is_armed=False, custom_mode=2)
    for i in range(15):
        telem.update_mag(1.0 + 0.05 * i, 300.0, 0.0, 400.0)
    st_gnd = telem.get_mag_status(1.8)
    assert st_gnd["has_mag"] is True
    assert abs(st_gnd["gnd_norm"] - 500.0) < 1e-3
    assert st_gnd["interf_active"] is False

    # Armed hover with ~-16% magnetic drop (matching 2026-12-25_15-40-46.bin)
    telem.update_heartbeat(2.0, is_armed=True, custom_mode=5)
    for i in range(40):
        telem.update_mag(2.0 + 0.05 * i, 252.0, 0.0, 336.0)  # norm = 420 (-16%)
    st_air = telem.get_mag_status(4.0)
    assert st_air["interf_active"] is True
    assert st_air["pct_change"] < -12.0

    # Recovery back near baseline (<5%) clears warning
    for i in range(50):
        telem.update_mag(4.05 + 0.05 * i, 297.0, 0.0, 396.0)  # norm = 495 (-1%)
    assert telem.get_mag_status(6.5)["interf_active"] is False

    # ArduPilot 'ground mag anomaly' STATUSTEXT triggers yaw-jump suppression immediately
    telem.update_statustext("EKF3 IMU0 MAG0 ground mag anomaly, yaw re-aligned", t_s=7.0)
    supp, yj_cnt, reason = telem.get_yaw_jump_status(7.1)
    assert yj_cnt >= 1 and supp is True and reason == "MAG_ANOMALY"


def test_health_gate_throttles_src_unsafe_0_repeat_spam() -> None:
    """In pure AltHold (SRC_UNSAFE(0), never ready), repeat alerts wait 30 s instead of 5 s."""
    from types import SimpleNamespace

    wd = SupervisorWatchdog()
    gate = HealthGate(watchdog=wd, min_confidence=0.45, min_ready_tx_hz=20.0, ready_streak_required=1)
    snap = PiHealthSnapshot(
        timestamp_s=10.0,
        cpu_temp_c=42.0,
        throttled_flags=0,
        active_flags=(),
        historical_flags=(),
        cpu_governor="performance",
        load_1m=0.3,
        healthy=True,
        reason="ok",
    )
    vo = SimpleNamespace(valid=True, height_valid=True, height_m=15.0, confidence=0.9, num_inliers=80, snr=8.0, vel_std_mps=0.1, status="ANCHOR_HOVER")
    wd.record_frame(10.0); wd.record_fc_telemetry(10.0)
    d1 = gate.evaluate(
        vo_res=vo, now_s=10.0, pi_snapshot=snap, fc_send_enabled=True,
        has_attitude=True, has_gyro=True, has_height=True, telem_too_old=False,
        att_age_s=0.02, gyro_age_s=0.02, height_age_s=0.05,
        max_imu_age_s=0.5, max_height_age_s=0.5, height_m=15.0,
        min_height_m=2.0, max_height_m=80.0, tx_hz=29.0, tx_count=100,
        ekf_align_ok=False, ekf_align_reason="SRC_UNSAFE(0)", fc_pos_valid=True, source_set_safe=False,
    )
    assert d1.statustext_alert is not None and "SRC_UNSAFE(0)" in d1.statustext_alert
    wd.record_frame(20.0); wd.record_fc_telemetry(20.0)
    d2 = gate.evaluate(
        vo_res=vo, now_s=20.0, pi_snapshot=snap, fc_send_enabled=True,
        has_attitude=True, has_gyro=True, has_height=True, telem_too_old=False,
        att_age_s=0.02, gyro_age_s=0.02, height_age_s=0.05,
        max_imu_age_s=0.5, max_height_age_s=0.5, height_m=15.0,
        min_height_m=2.0, max_height_m=80.0, tx_hz=29.0, tx_count=120,
        ekf_align_ok=False, ekf_align_reason="SRC_UNSAFE(0)", fc_pos_valid=True, source_set_safe=False,
    )
    assert d2.statustext_alert is None
    wd.record_frame(41.0); wd.record_fc_telemetry(41.0)
    d3 = gate.evaluate(
        vo_res=vo, now_s=41.0, pi_snapshot=snap, fc_send_enabled=True,
        has_attitude=True, has_gyro=True, has_height=True, telem_too_old=False,
        att_age_s=0.02, gyro_age_s=0.02, height_age_s=0.05,
        max_imu_age_s=0.5, max_height_age_s=0.5, height_m=15.0,
        min_height_m=2.0, max_height_m=80.0, tx_hz=29.0, tx_count=150,
        ekf_align_ok=False, ekf_align_reason="SRC_UNSAFE(0)", fc_pos_valid=True, source_set_safe=False,
    )
    assert d3.statustext_alert is not None and "SRC_UNSAFE(0)" in d3.statustext_alert


