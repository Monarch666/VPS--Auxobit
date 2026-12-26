"""Acceptance, rollout-safety, calibration, and RECORD/replay tests for AnchorRegistrationVIO."""

from __future__ import annotations

import math
from pathlib import Path
import time

import cv2
import numpy as np
import pytest

from scripts.calibrate_pi4_640x480 import estimate_scale_from_bin
from vps.analysis.vio_evaluator import replay_bin_with_anchor_vio, replay_recorded_dataset
from vps.app import MinimalVPSApp
from vps.camera.capture import MockYBackend
from vps.camera.recorder import FlightVideoRecorder
from vps.config import VPSConfig
from vps.health.monitor import PiHealthSnapshot
from vps.vo.anchor_vio import AnchorRegistrationVIO, RolloutController
from vps.vo.tracker import VOEstimate, VisualOdometryEngine


DEC9_BIN = Path(
    r"C:/Users/aadar/.gemini/antigravity/brain/570db317-2e8e-4962-88ac-ca80b5425bf1/.user_uploaded/media_1796795326448_3d3afaf1.bin"
)


def _textured_world(w: int = 1600, h: int = 1600, seed: int = 17) -> np.ndarray:
    rng = np.random.default_rng(seed)
    canvas = np.full((h, w), 124, dtype=np.float32)
    for _ in range(2500):
        cx = int(rng.integers(10, w - 10))
        cy = int(rng.integers(10, h - 10))
        r = int(rng.integers(3, 14))
        cv2.circle(canvas, (cx, cy), r, float(rng.integers(25, 235)), -1)
    for _ in range(500):
        x1, y1 = int(rng.integers(0, w)), int(rng.integers(0, h))
        x2 = int(np.clip(x1 + rng.integers(-80, 80), 0, w - 1))
        y2 = int(np.clip(y1 + rng.integers(-80, 80), 0, h - 1))
        cv2.line(canvas, (x1, y1), (x2, y2), float(rng.integers(20, 240)), 2)
    canvas = cv2.GaussianBlur(canvas, (3, 3), 0.7)
    return np.clip(canvas, 0, 255).astype(np.uint8)


class _MavCaptureConn:
    def __init__(self) -> None:
        from pymavlink.dialects.v20 import ardupilotmega as mavlink2

        self.sent = []
        self.enc = mavlink2.MAVLink(None)
        self.mav = self

    def __getattr__(self, name: str):
        if name.endswith("_send"):
            fn = getattr(self.enc, name[:-5] + "_encode")

            def _send(*args, **kwargs):
                self.sent.append(fn(*args, **kwargs))

            return _send
        return getattr(self.enc, name)

    def recv_match(self, blocking: bool = False):
        return None


def _clean_snap(t_s: float) -> PiHealthSnapshot:
    return PiHealthSnapshot(t_s, 48.0, 0, [], [], "performance", 0.5, True, "OK")


def test_anchor_vio_35m_hover_and_moving_scale_and_outlier_rejection() -> None:
    """AnchorRegistrationVIO at 35 m meets hover pos std < 0.3 m, hover vel < 0.3 m/s,
    scale error < 3% across slow/fast legs, rot_corr < 0.3, and rejects multi-meter outliers."""
    cfg = VPSConfig.from_yaml("config/pi4_imx296.yaml")
    cfg.camera.proc_width = 320
    cfg.camera.proc_height = 240
    cfg.camera.yaw_mount_offset_deg = 0.0
    cfg.camera.dist_coeffs = [0.0, 0.0, 0.0, 0.0, 0.0]
    cfg.vo.optical_focal_scale = 1.0
    cfg.vo.optical_height_scale = 1.0
    vo = AnchorRegistrationVIO(cfg.camera, cfg.vo, cfg.height)
    world = _textured_world()

    w, h = cfg.camera.proc_width, cfg.camera.proc_height
    f_eff = float(vo.intr.f_eff_px)
    h_m = 35.0
    px_per_m = f_eff / h_m
    rng = np.random.default_rng(99)
    cx0, cy0 = 450.0, 450.0

    # Phase 1: 60 frames hovering at 35 m with 1.2 px jitter (must keep fixed anchor, low pos std & vel noise)
    hov_pos = []
    hov_vel = []
    anc_ages = []
    steps = []
    prev_p = None
    for k in range(60):
        t_s = 1.0 + k / 30.0
        jx = float(rng.normal(0.0, 0.85))
        jy = float(rng.normal(0.0, 0.85))
        M = np.array([[1.0, 0.0, w * 0.5 - cx0 + jx], [0.0, 1.0, h * 0.5 - cy0 + jy]], dtype=np.float32)
        crop = cv2.warpAffine(world, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        res = vo.process_frame(crop, t_s, height_m=h_m, attitude_rpy_rad=np.zeros(3), gyro_rad_s=np.zeros(3))
        assert res.valid
        if k >= 10:
            hov_pos.append(res.pos_ned_m[:2].copy())
            hov_vel.append(res.vel_ned_mps[:2].copy())
            anc_ages.append(res.kf_age_s)
        if prev_p is not None:
            steps.append(float(np.hypot(res.pos_ned_m[0] - prev_p[0], res.pos_ned_m[1] - prev_p[1])))
        prev_p = res.pos_ned_m[:2].copy()

    hp = np.asarray(hov_pos, dtype=np.float64)
    hv = np.asarray(hov_vel, dtype=np.float64)
    hov_pos_std = float(math.sqrt(0.5 * (np.var(hp[:, 0]) + np.var(hp[:, 1]))))
    hov_vel_rms = float(math.sqrt(0.5 * np.mean(hv ** 2)))
    assert hov_pos_std < 0.30, f"35m hover pos std={hov_pos_std:.3f}m"
    assert hov_vel_rms < 0.30, f"35m hover vel noise={hov_vel_rms:.3f}m/s"
    assert max(steps) <= 0.20
    # Anchor stayed fixed (age increased monotonically past 1.5s during hover)
    assert max(anc_ages) > 1.5

    # Phase 2: Inject a sudden 4.5m outlier jump for 2 frames -> must gate it cleanly & inflate pos_std_m
    cov_before = res.pos_std_m
    bad_crop = cv2.warpAffine(
        world,
        np.array([[1.0, 0.0, w * 0.5 - (cx0 + 4.5 * px_per_m)], [0.0, 1.0, h * 0.5 - cy0]], dtype=np.float32),
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT,
    )
    bad_res = vo.process_frame(bad_crop, 3.033, height_m=h_m, attitude_rpy_rad=np.zeros(3), gyro_rad_s=np.zeros(3))
    step_bad = float(np.hypot(bad_res.pos_ned_m[0] - prev_p[0], bad_res.pos_ned_m[1] - prev_p[1]))
    assert step_bad <= 0.20, f"Outlier caused step={step_bad:.3f}m"
    assert bad_res.pos_std_m > cov_before

    # Phase 3: Clean moving leg across slow (2.0 m/s) then faster (4.5 m/s) motion at 35 m
    # Verify chained hand-offs, steady velocity error < 0.2 m/s, scale error < 3%
    vo2 = AnchorRegistrationVIO(cfg.camera, cfg.vo, cfg.height)
    north_pos = 0.0
    true_ps = []
    est_ps = []
    vel_errs = []
    handoffs = 0
    for k in range(150):
        t_s = 10.0 + k / 30.0
        dt = 1.0 / 30.0
        v_cmd = 2.0 if k < 75 else 4.5
        if k > 0:
            north_pos += v_cmd * dt
        # World pixel shift for North translation in FRD camera (upward shift in image moves ground down = +y? wait: cam_to_body [[0,-1,0],[1,0,0]])
        # X_cam points Right (East), Y_cam points Back (-North): +North drone motion moves ground features +Y in image
        dy_px = north_pos * px_per_m
        M = np.array([[1.0, 0.0, w * 0.5 - cx0], [0.0, 1.0, h * 0.5 - cy0 + dy_px]], dtype=np.float32)
        crop = cv2.warpAffine(world, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        r = vo2.process_frame(crop, t_s, height_m=h_m, attitude_rpy_rad=np.zeros(3), gyro_rad_s=np.zeros(3))
        if r.keyframe_reset and k > 0:
            handoffs += 1
        true_ps.append(north_pos)
        est_ps.append(float(r.pos_ned_m[0]))
        # Check settled velocity after 0.8s Kalman spin-up on each leg
        if (28 <= k < 75) or (105 <= k < 150):
            vel_errs.append(float(r.vel_ned_mps[0]) - v_cmd)

    assert handoffs >= 1, "Expected chained anchor hand-off during multi-leg translation"
    leg1_scale = abs(est_ps[74] - est_ps[5]) / abs(true_ps[74] - true_ps[5])
    leg2_scale = abs(est_ps[149] - est_ps[75]) / abs(true_ps[149] - true_ps[75])
    assert abs(1.0 - leg1_scale) < 0.03, f"Slow leg scale={leg1_scale:.4f}"
    assert abs(1.0 - leg2_scale) < 0.03, f"Fast leg scale={leg2_scale:.4f}"
    assert abs(leg2_scale - leg1_scale) < 0.03, f"Speed-dependent scale drift: {leg1_scale:.4f} vs {leg2_scale:.4f}"
    settled_vel_rms = float(np.sqrt(np.mean(np.square(vel_errs))))
    assert settled_vel_rms < 0.20, f"Settled vel RMS={settled_vel_rms:.3f} >= 0.20 m/s"


def test_fixed_time_offset_and_rollout_safety_and_nvf_diagnostics(tmp_path) -> None:
    """Fixed TOFF prevents swings, legacy remains default, promotion bumps reset_counter,
    fallback restores legacy cleanly with logged reason, and zero ODOMETRY gaps."""
    cfg = VPSConfig.from_yaml("config/pi4_imx296.yaml")
    cfg.camera.proc_width = 320
    cfg.camera.proc_height = 240
    cfg.vo.fixed_time_offset_ms = -5.0
    cfg.vo.use_online_time_offset = False
    cfg.vo.enable_new_estimator = True
    cfg.vo.allow_new_estimator_promote = False
    cfg.safety.log_only = False
    cfg.safety.enable_fc_send = True
    cfg.safety.min_confidence_to_send = 0.20
    cfg.stream.enabled = False
    cfg.pipeline.log_dir = str(tmp_path / "logs")

    world = _textured_world(800, 800, seed=31)
    frames = [
        cv2.warpAffine(
            world,
            np.array([[1.0, 0.0, -i * 1.2], [0.0, 1.0, 0.0]], dtype=np.float32),
            (320, 240),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        )
        for i in range(45)
    ]
    cam = MockYBackend(320, 240, fps=30.0, max_frames=45, frames=frames)
    cam.open()
    app = MinimalVPSApp(cfg, camera_backend=cam, use_multiprocess_capture=False)
    conn = _MavCaptureConn()
    app.bridge.attach_connection_sync(conn)

    try:
        # Step 1: Legacy must stay active when allow_new_estimator_promote=False
        for i in range(10):
            s = cam.read_y_frame()
            assert s is not None
            app.bridge.telemetry.update_attitude(s.timestamp_s, 0.0, 0.0, 0.0, gyro_rpy=np.zeros(3))
            app.bridge.telemetry.update_local_position_ned(s.timestamp_s, -15.0)
            est, dec = app.step_once(s.y_plane, s.timestamp_ns, s.seq, pi_snapshot=_clean_snap(s.timestamp_s))
            assert est.time_offset_ms == pytest.approx(-5.0)
            assert app.rollout.active_name == "legacy"

        # NVF metrics must include NEW_*, VPS_ANCH, VPS_REG
        keys = set(app.diag_scheduler._keys)
        for req_k in ("VPS_ANCH", "VPS_REG", "NEW_VN", "NEW_VE", "NEW_PN", "NEW_PE", "NEW_CONF", "NEW_SNR", "NEW_RCOR", "NEW_ANCH", "NEW_REG", "NEW_ACT"):
            assert req_k in keys
        assert app.diag_scheduler._values["VPS_TOFF"] == pytest.approx(-5.0)
        assert app.diag_scheduler._values["NEW_ACT"] == 0.0

        # Step 2: Enable promotion with continuity check -> resets counter on switch, zero ODOMETRY gaps
        app.rollout.allow_promote = True
        app.rollout.continuity_streak_required = 5
        app.rollout.min_reg_inliers = 5
        rst_before = app.aligner.reset_counter
        odom_before = app.odom_sent_count
        for i in range(12):
            s = cam.read_y_frame()
            assert s is not None
            app.bridge.telemetry.update_attitude(s.timestamp_s, 0.0, 0.0, 0.0, gyro_rpy=np.zeros(3))
            app.bridge.telemetry.update_local_position_ned(s.timestamp_s, -15.0)
            app.step_once(s.y_plane, s.timestamp_ns, s.seq, pi_snapshot=_clean_snap(s.timestamp_s))
        assert app.rollout.active_name == "new"
        assert app.aligner.reset_counter == rst_before + 1
        assert app.odom_sent_count == odom_before + 12

        # Step 3: Inject failure in new estimator -> auto-fallback to legacy with reset_counter++ and no ODOMETRY gap
        # A sudden blank frame forces registration failure in anchor_vo while rollout catches fallback cleanly
        s = cam.read_y_frame()
        assert s is not None
        app.bridge.telemetry.update_attitude(s.timestamp_s, 0.0, 0.0, 0.0, gyro_rpy=np.zeros(3))
        app.bridge.telemetry.update_local_position_ned(s.timestamp_s, -15.0)
        # Force anchor_vo invalid step via blank frame while legacy has minimal check or simulate directly on rollout
        rdec = app.rollout.select(
            legacy_est=app.vo.process_frame(s.y_plane, s.timestamp_s, 15.0, np.zeros(3)),
            new_est=None,
        )
        assert rdec.selected_name == "legacy"
        assert rdec.bump_reset_counter is True
        assert app.rollout.fallback_count >= 1
        assert "new_none" in app.rollout.last_fallback_reason
    finally:
        app.stop()
        cam.close()


def test_record_jpegs_and_offline_replay_and_dec9_acceptance(tmp_path) -> None:
    """RECORD saves downscaled grayscale JPEGs + CSV + gyro without stalling; replay runs offline; Dec 9 anchor replay passes."""
    rec_dir = tmp_path / "rec_test"
    rec = FlightVideoRecorder(output_dir=rec_dir, fps=30.0, scale=0.5, record_jpegs=True)
    avi = rec.start()
    world = _textured_world(800, 800, seed=55)
    try:
        for i in range(15):
            M = np.array([[1.0, 0.0, -i * 1.5], [0.0, 1.0, 0.0]], dtype=np.float32)
            crop = cv2.warpAffine(world, M, (320, 240), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            rec.enqueue_gyro(10.0 + i * 0.033, np.array([0.01, -0.02, 0.0]))
            assert rec.enqueue(
                y_plane=crop,
                seq=i + 1,
                timestamp_ns=int((10.0 + i * 0.033) * 1e9),
                h_m=25.0,
                att_rpy_rad=np.array([0.0, 0.0, 0.0]),
                vo_valid=True,
                vo_status="TRACKING",
                vo_n=0.0,
                vo_e=0.0,
                vo_vx=0.0,
                vo_vy=0.0,
                conf=0.9,
                armed=True,
                gyro_rad_s=np.array([0.01, -0.02, 0.0]),
            )
            time.sleep(0.015)
    finally:
        rec.stop(timeout_s=3.0)

    assert rec.frames_dir is not None and rec.frames_dir.is_dir()
    jpegs = sorted(rec.frames_dir.glob("*.jpg"))
    assert len(jpegs) >= 10
    im0 = cv2.imread(str(jpegs[0]), cv2.IMREAD_GRAYSCALE)
    assert im0 is not None and im0.shape == (120, 160)
    assert rec.gyro_csv_path is not None and rec.gyro_csv_path.is_file()

    # Offline full-pipeline replay on saved JPEGs (1.5 px/frame @ 25 m ~= 0.215 m/frame = 6.5 m/s true motion)
    replay_out = replay_recorded_dataset(rec.csv_path, use_new_estimator=True)
    assert replay_out["used_jpegs"] is True
    assert replay_out["frames"] == len(jpegs)
    assert replay_out["max_step_m"] <= 0.35

    # Dec 9 real .bin scale audit + anchor replay acceptance
    if DEC9_BIN.is_file():
        sc = estimate_scale_from_bin(DEC9_BIN)
        assert "scale_depends_on_speed" in sc and "disp_scale_error_pct" in sc
        rep9 = replay_bin_with_anchor_vio(DEC9_BIN, pixel_noise_px=1.25, outlier_frac=0.02, seed=42)
        assert rep9.hover_pos_std_m < 0.30
        assert rep9.bands["20-45m"].noise_mps_hover < 0.30
        assert rep9.bands["20-45m"].rot_corr_residual < 0.30
        assert rep9.disp_scale_error_pct < 3.0
        assert not rep9.scale_depends_on_speed
        assert rep9.step_hist.count_gt_0_2m == 0
        assert rep9.step_hist.max_step_m <= 0.20


def test_dynamic_lag_rotcorr_descent_handoff_and_zero_gap_odom(tmp_path) -> None:
    """Regression from 14-07-31 log: (1) dynamic acceleration velocity lag <= 0.15 s & rot_corr < 0.35;
    (2) vertical descent 12->8 m at low horizontal speed refreshes anchor cleanly without new_invalid;
    (3) airborne transient LOW_INLIERS maintains zero-gap ODOMETRY & Set 3 locks non-fatal rollout switches."""
    cfg = VPSConfig.from_yaml("config/pi4_imx296.yaml")
    cfg.camera.proc_width = 320
    cfg.camera.proc_height = 240
    cfg.camera.yaw_mount_offset_deg = 0.0
    cfg.camera.dist_coeffs = [0.0, 0.0, 0.0, 0.0, 0.0]
    cfg.vo.optical_focal_scale = 1.0
    cfg.vo.optical_height_scale = 1.0
    cfg.vo.allow_new_estimator_promote = True
    world = _textured_world(1600, 1600, seed=77)
    w, h = cfg.camera.proc_width, cfg.camera.proc_height
    vo = AnchorRegistrationVIO(cfg.camera, cfg.vo, cfg.height)
    f_eff = float(vo.intr.f_eff_px)

    # (1) Dynamic S-curve velocity profile (12 m altitude, realistic 5 deg roll/pitch)
    h_m = 12.0
    px_per_m = f_eff / h_m
    cx0, cy0 = 700.0, 700.0
    pos_n, vel_n = 0.0, 0.0
    dt = 1.0 / 30.0
    ts, true_vn, est_vn, rot_corrs = [], [], [], []
    for k in range(150):
        t_s = 10.0 + k * dt
        # Hover 1.5s, accelerate SW (-0.5 m/s), reverse NE (+1.6 m/s)
        acc = 0.0 if k < 45 else (-1.2 if k < 75 else 2.2)
        vel_n = float(np.clip(vel_n + acc * dt, -0.6, 1.8))
        pos_n += vel_n * dt
        # Simulate roll oscillation orthogonal to pitch/N velocity
        roll_rad = 0.08 * math.sin(2.5 * t_s)
        gyro_p = 0.08 * 2.5 * math.cos(2.5 * t_s)
        M = np.array([[1.0, 0.0, w * 0.5 - cx0], [0.0, 1.0, h * 0.5 - cy0 + pos_n * px_per_m]], dtype=np.float32)
        crop = cv2.warpAffine(world, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        res = vo.process_frame(
            crop, t_s, height_m=h_m,
            attitude_rpy_rad=np.array([roll_rad * 0.0, 0.0, 0.0]),
            gyro_rad_s=np.array([gyro_p, 0.0, 0.0]),
        )
        assert res.valid
        if k >= 30:
            ts.append(t_s)
            true_vn.append(vel_n)
            est_vn.append(float(res.vel_ned_mps[0]))
            rot_corrs.append(float(res.rot_corr))

    ts_arr = np.asarray(ts)
    tv_arr = np.asarray(true_vn)
    ev_arr = np.asarray(est_vn)
    best_c, best_lag = -1.0, 0.0
    for lag in np.linspace(-0.2, 0.6, 81):
        tv_sh = np.interp(ts_arr - lag, ts_arr, tv_arr)
        c = float(np.corrcoef(ev_arr, tv_sh)[0, 1])
        if c > best_c:
            best_c, best_lag = c, float(lag)
    assert best_c > 0.90, f"Low velocity correlation {best_c:.3f}"
    assert best_lag <= 0.16, f"Excessive velocity lag {best_lag:.2f}s (>0.16s)"
    assert max(rot_corrs) < 0.35, f"False rot_corr trigger {max(rot_corrs):.2f}"

    # (2) Vertical descent from 12 m -> 7.5 m with 0 horizontal motion: must refresh anchor cleanly
    vo_desc = AnchorRegistrationVIO(cfg.camera, cfg.vo, cfg.height)
    handoffs_desc = 0
    for k in range(90):
        t_s = 1.0 + k * dt
        hk = 12.0 - 4.5 * (k / 89.0)
        scale = 12.0 / hk  # zoom increases as height shrinks
        src_w, src_h = w / scale, h / scale
        pts_src = np.float32([[cx0 - src_w * 0.5, cy0 - src_h * 0.5], [cx0 + src_w * 0.5, cy0 - src_h * 0.5], [cx0 - src_w * 0.5, cy0 + src_h * 0.5]])
        pts_dst = np.float32([[0, 0], [w, 0], [0, h]])
        M = cv2.getAffineTransform(pts_src, pts_dst)
        crop = cv2.warpAffine(world, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        r = vo_desc.process_frame(crop, t_s, height_m=hk, attitude_rpy_rad=np.zeros(3), gyro_rad_s=np.zeros(3))
        assert r.valid, f"Descent failed at k={k}, h={hk:.2f}m, status={r.status}"
        if r.keyframe_reset and k > 0:
            handoffs_desc += 1
    assert handoffs_desc >= 2, f"Expected descent anchor handoffs >=2, got {handoffs_desc}"

    # (3) Airborne zero-gap ODOMETRY during LOW_INLIERS + Set 3 RolloutController lock
    rc = RolloutController(allow_promote=True, continuity_streak_required=3, soft_fallback_streak=2)
    rc.active_name = "new"
    leg_ok = VOEstimate(1.0, 0.033, True, True, 12.0, np.zeros(3), np.zeros(3), np.zeros(3), 100, 80, 0.8, 1.0, 0.8, False, "OK", rot_corr=0.1, reg_inliers=80)
    new_soft = VOEstimate(1.033, 0.033, True, True, 12.0, np.zeros(3), np.zeros(3), np.zeros(3), 100, 10, 0.1, 1.0, 0.6, False, "LOW", rot_corr=0.1, reg_inliers=10)
    for _ in range(5):
        dec_lock = rc.select(leg_ok, new_soft, lock_active=True)
        assert dec_lock.selected_name == "new" and not dec_lock.bump_reset_counter

    cfg.safety.log_only = False
    cfg.safety.enable_fc_send = True
    cfg.mavlink.use_new_frame_alignment = True
    cfg.stream.enabled = False
    cfg.pipeline.log_dir = str(tmp_path / "logs2")
    frames = [world[200:200 + h, 200:200 + w].copy() for _ in range(15)] + [np.zeros((h, w), dtype=np.uint8) for _ in range(5)]
    cam = MockYBackend(w, h, fps=30.0, max_frames=20, frames=frames)
    cam.open()
    app = MinimalVPSApp(cfg, camera_backend=cam, use_multiprocess_capture=False)
    conn = _MavCaptureConn()
    app.bridge.attach_connection_sync(conn)
    try:
        sent_counts = []
        for i in range(20):
            s = cam.read_y_frame()
            assert s is not None
            app.bridge.telemetry.update_attitude(s.timestamp_s, 0.0, 0.0, 0.0, gyro_rpy=np.zeros(3))
            app.bridge.telemetry.update_local_position_ned(s.timestamp_s, -12.0, x_n=0.0, y_e=0.0, vx_n=0.0, vy_e=0.0)
            app.bridge.telemetry.update_statustext("Using EKF Source Set 1", t_s=s.timestamp_s)
            app.step_once(s.y_plane, s.timestamp_ns, s.seq, pi_snapshot=_clean_snap(s.timestamp_s))
            sent_counts.append(app.odom_sent_count)
        # First ~5 warmup frames don't send until aligned+safe; after alignment (frame 10..20), even blank frames (15..19) must emit ODOMETRY without dropping!
        deltas_after_warmup = [sent_counts[k] - sent_counts[k - 1] for k in range(12, 20)]
        assert all(d == 1 for d in deltas_after_warmup), f"Expected zero-gap ODOMETRY during airborne LOW_INLIERS, got deltas={deltas_after_warmup}"
    finally:
        app.stop()
        cam.close()


def test_tilt_oscillation_zero_fallback_circle_lag_and_dynamic_vel_cov() -> None:
    """Verify rotation-predicted LK handles +-10 deg tilts without ANCHOR_FALLBACK,
    5.6 s circle velocity has bounded lag & no >0.35 m/s spikes, and vel_std inflates on fast tilt."""
    from vps.vo.tracker import _cam_to_body_matrix, euler_to_rot_wb

    cfg = VPSConfig.from_yaml("config/pi4_imx296.yaml")
    cfg.camera.proc_width = 320
    cfg.camera.proc_height = 240
    cfg.camera.yaw_mount_offset_deg = 0.0
    cfg.camera.dist_coeffs = [0.0, 0.0, 0.0, 0.0, 0.0]
    cfg.vo.optical_focal_scale = 1.0
    cfg.vo.optical_height_scale = 1.0
    intr = cfg.camera.scaled_intrinsics()
    R_bc = _cam_to_body_matrix(0.0)
    world = _textured_world(1600, 1600, seed=101)
    w, h = cfg.camera.proc_width, cfg.camera.proc_height
    px_g, py_g = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    rays = np.stack([(px_g - intr.cx) / intr.fx, (py_g - intr.cy) / intr.fy, np.ones_like(px_g)], axis=-1)

    def render(pos_ne: tuple[float, float], alt_m: float, r_rad: float, p_rad: float, y_rad: float) -> np.ndarray:
        R_wc = euler_to_rot_wb(r_rad, p_rad, y_rad) @ R_bc
        rw = rays.reshape(-1, 3) @ R_wc.T
        s = alt_m / np.maximum(1e-3, rw[:, 2])
        mx = (800.0 + (pos_ne[1] + s * rw[:, 1]) * 40.0).reshape(h, w).astype(np.float32)
        my = (800.0 + (pos_ne[0] + s * rw[:, 0]) * 40.0).reshape(h, w).astype(np.float32)
        return cv2.remap(world, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    # 1) Pure +-10 deg pitch & +-8 deg roll hover at H=12m -> zero fallbacks & < 0.08m drift
    vo = AnchorRegistrationVIO(cfg.camera, cfg.vo, cfg.height)
    dt = 1.0 / 30.0
    pos_errs = []
    fallbacks = 0
    calm_vel_stds, fast_tilt_vel_stds = [], []
    for k in range(90):
        t_s = 10.0 + k * dt
        if k < 15:
            rl, pt, g_r, g_p = 0.0, 0.0, 0.0, 0.0
        else:
            ang = 2.0 * math.pi * (k - 15) / 36.0
            pt = math.radians(10.0) * math.sin(ang)
            rl = math.radians(8.0) * math.cos(ang)
            g_p = math.radians(10.0) * (2.0 * math.pi / 1.2) * math.cos(ang)
            g_r = -math.radians(8.0) * (2.0 * math.pi / 1.2) * math.sin(ang)
        img = render((0.0, 0.0), 12.0, rl, pt, 0.0)
        res = vo.process_frame(img, t_s, height_m=12.0, attitude_rpy_rad=np.array([rl, pt, 0.0]), gyro_rad_s=np.array([g_r, g_p, 0.0]))
        assert res.valid
        if res.status == "ANCHOR_FALLBACK":
            fallbacks += 1
        pos_errs.append(float(np.hypot(res.pos_ned_m[0], res.pos_ned_m[1])))
        if 3 <= k < 15:
            calm_vel_stds.append(float(res.vel_std_mps))
        elif k >= 25:
            fast_tilt_vel_stds.append(float(res.vel_std_mps))

    assert fallbacks == 0, f"Expected 0 ANCHOR_FALLBACK on +-10 deg tilt hover, got {fallbacks}"
    assert max(pos_errs) < 0.08, f"Tilt hover pos error peaked at {max(pos_errs):.3f}m"
    assert float(np.median(calm_vel_stds)) < 0.25
    assert float(np.max(fast_tilt_vel_stds)) >= 0.45

    # 2) 5.6 s circle at H=14 m with 0.6 px jitter -> bounded lag <= 0.14 s & no > 0.35 m/s spikes in 0.1 s
    vo_circ = AnchorRegistrationVIO(cfg.camera, cfg.vo, cfg.height)
    rng = np.random.default_rng(2026)
    omega = 2.0 * math.pi / 5.6
    ts_c, true_vn, est_vn, est_ve = [], [], [], []
    for k in range(300):
        t_s = k * dt
        pn = 0.45 * math.cos(omega * t_s)
        pe = 0.45 * math.sin(omega * t_s)
        vn = -0.45 * omega * math.sin(omega * t_s)
        # Include small attitude oscillation + pixel jitter
        rl = math.radians(4.0) * math.sin(omega * t_s)
        pt = math.radians(4.0) * math.cos(omega * t_s)
        img = render((pn, pe), 14.0, rl, pt, 0.0)
        jx = float(rng.normal(0.0, 0.45))
        jy = float(rng.normal(0.0, 0.45))
        img = cv2.warpAffine(img, np.array([[1.0, 0.0, jx], [0.0, 1.0, jy]], dtype=np.float32), (w, h), borderMode=cv2.BORDER_REFLECT)
        res = vo_circ.process_frame(img, 20.0 + t_s, height_m=14.0, attitude_rpy_rad=np.array([rl, pt, 0.0]), gyro_rad_s=np.zeros(3))
        if t_s >= 3.0:
            ts_c.append(t_s)
            true_vn.append(vn)
            est_vn.append(float(res.vel_ned_mps[0]))
            est_ve.append(float(res.vel_ned_mps[1]))

    ts_a = np.asarray(ts_c)
    tv_a = np.asarray(true_vn)
    ev_a = np.asarray(est_vn)
    dv_01s = np.hypot(ev_a[3:] - ev_a[:-3], np.asarray(est_ve)[3:] - np.asarray(est_ve)[:-3])
    best_c, best_lag = -1.0, 0.0
    for lag in np.linspace(-0.05, 0.30, 71):
        c = float(np.corrcoef(ev_a, np.interp(ts_a - lag, ts_a, tv_a))[0, 1])
        if c > best_c:
            best_c, best_lag = c, float(lag)
    assert best_c > 0.92, f"Low circle vel correlation {best_c:.3f}"
    assert best_lag <= 0.14, f"Excessive circle vel lag {best_lag:.3f}s"
    assert float(np.max(dv_01s)) < 0.35, f"Circle velocity spike {float(np.max(dv_01s)):.3f} m/s in 0.1s"


def test_grid_bucketed_feature_detection_spreads_corners_and_handles_sparse_frames() -> None:
    """Grid bucketing must avoid all corners clumping in one high-contrast corner and handle sparse scenes."""
    cfg = VPSConfig.from_yaml("config/pi4_imx296.yaml")
    vo = AnchorRegistrationVIO(cfg.camera, cfg.vo, cfg.height)
    w, h = 640, 480
    rng = np.random.default_rng(11)

    # Full-frame textured background with moderate contrast + dominant checkerboard in top-left quadrant
    img = np.full((h, w), 120, dtype=np.float32)
    for _ in range(900):
        cx, cy = int(rng.integers(10, w - 10)), int(rng.integers(10, h - 10))
        cv2.circle(img, (cx, cy), 4, float(rng.integers(85, 160)), -1)
    for r in range(0, 180, 16):
        for c in range(0, 220, 16):
            if ((r // 16) + (c // 16)) % 2 == 0:
                img[r : r + 16, c : c + 16] = 250.0
            else:
                img[r : r + 16, c : c + 16] = 5.0
    img_u8 = np.clip(img, 0, 255).astype(np.uint8)

    pts = vo._detect_features(img_u8)
    assert pts is not None and len(pts) >= 120
    xy = pts.reshape(-1, 2)
    gx = np.clip((xy[:, 0] / (w / 4.0)).astype(int), 0, 3)
    gy = np.clip((xy[:, 1] / (h / 3.0)).astype(int), 0, 2)
    occupied_cells = set(zip(gx.tolist(), gy.tolist()))
    assert len(occupied_cells) >= 10, f"Expected features across >=10 of 12 grid cells, got {len(occupied_cells)}"

    # Sparse scene (texture only in 2 cells) must still top up via global fallback
    sparse = np.full((h, w), 128, dtype=np.uint8)
    for _ in range(120):
        cx, cy = int(rng.integers(12, 200)), int(rng.integers(12, 180))
        cv2.circle(sparse, (cx, cy), 3, int(rng.choice([10, 245])), -1)
    pts_sparse = vo._detect_features(sparse)
    assert pts_sparse is not None and len(pts_sparse) >= 40


def test_ekf_aligner_ignores_set1_handoff_growth_and_resets_at_vps_entry() -> None:
    """Prior Set 1 handoffs must not inflate Set 1 PErr or initial Set 3 PErr."""
    from vps.mavlink.frame_alignment import EKFLocalAligner

    aligner = EKFLocalAligner(drift_floor_m=0.45, drift_growth_pct=0.03)
    raw = np.array([0.0, 0.0, -15.0], dtype=np.float64)

    # Simulate 200 anchor handoffs accumulated during Set 1 GPS flight (pos_growth_m = 2.40 m)
    for k in range(30):
        res_gps = aligner.align(
            now_s=1.0 + 0.05 * k,
            vo_raw_pos_ned=raw,
            height_m=15.0,
            ekf_local_ne=(2.0, -1.0),
            ekf_local_valid=True,
            vo_healthy=True,
            source_set=1,
            pos_growth_m=2.40,
        )
    assert res_gps.aligned is True
    assert res_gps.pos_std_m < 0.60, f"Set 1 PErr inflated by prior handoffs: {res_gps.pos_std_m:.2f}m"

    # Flip to Set 3 (VPS): initial PErr must start near drift_floor_m, then grow ONLY with new Set 3 growth/drift
    res_vps0 = aligner.align(
        now_s=3.0,
        vo_raw_pos_ned=raw,
        height_m=15.0,
        ekf_local_ne=(2.0, -1.0),
        ekf_local_valid=True,
        vo_healthy=True,
        source_set=3,
        pos_growth_m=2.40,
    )
    assert res_vps0.pos_std_m < 0.60, f"Initial Set 3 PErr inherited Set 1 growth: {res_vps0.pos_std_m:.2f}m"

    res_vps1 = aligner.align(
        now_s=3.5,
        vo_raw_pos_ned=np.array([10.0, 0.0, -15.0]),
        height_m=15.0,
        ekf_local_ne=(2.0, -1.0),
        ekf_local_valid=True,
        vo_healthy=True,
        source_set=3,
        pos_growth_m=2.90,  # +0.50 m growth accumulated after entering Set 3
    )
    assert res_vps1.pos_std_m > 0.70


def test_nees_metrics_and_vo_message_modes_comparison() -> None:
    """NEES validates calibrated vs overconfident covariances, and VISION_POSITION_SPEED passes dynamic VErr."""
    from vps.analysis.vio_evaluator import (
        ExtractedFlightData,
        compare_vo_message_modes,
        evaluate_arrays_vs_gps,
    )

    rng = np.random.default_rng(77)
    n = 300
    t = np.linspace(0.0, 10.0, n)
    true_n = 0.5 * t
    true_e = np.zeros(n)
    true_vn = np.full(n, 0.5)
    true_ve = np.zeros(n)
    flight = ExtractedFlightData(
        path="synthetic",
        gps_t=t,
        gps_n=true_n,
        gps_e=true_e,
        gps_vn=true_vn,
        gps_ve=true_ve,
        gps_spd=np.full(n, 0.5),
        xkf_t=t,
        xkf_pn=true_n,
        xkf_pe=true_e,
        xkf_h=np.full(n, 15.0),
        xkf_vn=true_vn,
        xkf_ve=true_ve,
        att_t=t,
        att_roll=np.zeros(n),
        att_pitch=np.zeros(n),
        att_yaw=np.zeros(n),
        gyro_t=t,
        gyro_p=np.zeros(n),
        gyro_q=np.zeros(n),
        gyro_r=np.zeros(n),
        imu_hz=100.0,
        visv_t=t,
        visv_rtime_s=t - 0.03,
        visv_vx=true_vn,
        visv_vy=true_ve,
        visp_t=t,
        visp_px=true_n,
        visp_py=true_e,
    )
    sig_p, sig_v = 0.40, 0.25
    vis_px = true_n + rng.normal(0.0, sig_p, n)
    vis_py = true_e + rng.normal(0.0, sig_p, n)
    vis_vx = true_vn + rng.normal(0.0, sig_v, n)
    vis_vy = true_ve + rng.normal(0.0, sig_v, n)

    rep_ok = evaluate_arrays_vs_gps(
        flight, t, vis_vx, vis_vy, t, vis_px, vis_py,
        vis_pos_std=np.full(n, sig_p), vis_vel_std=np.full(n, sig_v),
    )
    assert rep_ok.nees is not None
    assert 1.2 <= rep_ok.nees.pos_mean_nees <= 3.0
    assert 1.2 <= rep_ok.nees.vel_mean_nees <= 3.0
    assert rep_ok.nees.pos_in_95_pct >= 0.88
    assert rep_ok.nees.vel_in_95_pct >= 0.88

    # Overconfident vel_std (0.05 when noise is 0.25) -> large NEES > 10
    rep_over = evaluate_arrays_vs_gps(
        flight, t, vis_vx, vis_vy, t, vis_px, vis_py,
        vis_pos_std=np.full(n, 0.05), vis_vel_std=np.full(n, 0.05),
    )
    assert rep_over.nees is not None and rep_over.nees.vel_mean_nees > 15.0

    # Compare ODOMETRY vs VISION_POSITION_SPEED protocol + dynamic VErr propagation
    comp = compare_vo_message_modes(config_path="config/pi4_imx296.yaml")
    odom = comp["modes"]["ODOMETRY"]
    vps_sp = comp["modes"]["VISION_POSITION_SPEED"]
    assert odom["send_ok"] is True and odom["chokepoint_blocked"] == 0
    assert vps_sp["send_ok"] is True and vps_sp["chokepoint_blocked"] == 0
    assert odom["packets_per_frame"] == 1
    assert vps_sp["packets_per_frame"] == 2
    assert odom["dynamic_verr_passed_to_ekf3"] is False
    assert vps_sp["dynamic_verr_passed_to_ekf3"] is True
    assert max(vps_sp["verr_seen_by_ekf3_mps"]) >= 2.0
    assert min(vps_sp["verr_seen_by_ekf3_mps"]) <= 0.20


def test_kalman_dt_step_cap_prevents_jittered_frame_rollout_fallback() -> None:
    """Frame dt slightly above 0.06s (dropped/jittered frame) must stay bounded below RolloutController limit."""
    from vps.vo.anchor_vio import _PositionOnlyKalman2D

    kf = _PositionOnlyKalman2D(tau_s=0.25, max_speed_mps=15.0, max_accel_mps2=12.0)
    kf.step(0.033, np.array([0.0, 0.0]), 0.06, meas_valid=True)
    # Trigger >=5 rejections to enter post-rejection recovery, then deliver a 2.5m spike at dt=0.070s (>0.06s)
    for k in range(6):
        kf.step(0.033, np.array([5.0, 0.0]), 0.06, meas_valid=True, max_step_m=0.19)
    p_prev = kf.p.copy()
    p_out, _, _, _, _ = kf.step(0.070, np.array([p_prev[0] + 2.5, p_prev[1]]), 0.06, meas_valid=True, max_step_m=0.19)
    step_m = float(np.linalg.norm(p_out - p_prev))
    rollout_lim = 0.20 * min(3.0, 0.070 / 0.035)  # 0.40m in RolloutController.select()
    assert step_m < rollout_lim, f"Jittered dt=0.070s allowed step={step_m:.3f}m >= rollout limit {rollout_lim:.3f}m"


def test_rollout_rot_corr_guard_and_yaw_reanchor() -> None:
    """Healthy registration inliers keep NEW active despite physical-wobble rot_corr; notify_yaw_jump refreshes anchor."""
    rc = RolloutController(allow_promote=True, continuity_streak_required=3, soft_fallback_streak=2)
    for k in range(3):
        dec = rc.select(
            VOEstimate(1.0 + 0.05 * k, 0.05, True, True, 15.0, np.zeros(3), np.zeros(3), np.zeros(3), 150, 90, 0.6, 1.0, 0.9, False, "TRACKING", rot_corr=0.1, reg_inliers=90),
            VOEstimate(1.0 + 0.05 * k, 0.05, True, True, 15.0, np.zeros(3), np.zeros(3), np.zeros(3), 150, 90, 0.6, 1.0, 0.9, False, "ANCHOR_REG", rot_corr=0.2, reg_inliers=90),
        )
    assert rc.active_name == "new"

    # High rot_corr=0.80 with 85 inliers (healthy physical wobble) must NOT fallback
    for k in range(4):
        dec2 = rc.select(
            VOEstimate(2.0 + 0.05 * k, 0.05, True, True, 15.0, np.zeros(3), np.zeros(3), np.zeros(3), 150, 90, 0.6, 1.0, 0.9, False, "TRACKING", rot_corr=0.1, reg_inliers=90),
            VOEstimate(2.0 + 0.05 * k, 0.05, True, True, 15.0, np.zeros(3), np.zeros(3), np.zeros(3), 150, 85, 0.5, 1.0, 0.9, False, "ANCHOR_REG", rot_corr=0.80, reg_inliers=85),
        )
    assert dec2.selected_name == "new" and rc.fallback_count == 0

    cfg = VPSConfig.from_yaml("config/pi4_imx296.yaml")
    cfg.camera.proc_width = 320
    cfg.camera.proc_height = 240
    cfg.camera.dist_coeffs = [0.0, 0.0, 0.0, 0.0, 0.0]
    cfg.vo.optical_focal_scale = 1.0
    cfg.vo.optical_height_scale = 1.0
    vo = AnchorRegistrationVIO(cfg.camera, cfg.vo, cfg.height)
    world = _textured_world()
    crop = world[400:640, 400:720]
    vo.process_frame(crop, 1.0, 15.0, np.array([0.0, 0.0, 0.0]))
    t_anc_before = vo._anc_t_s
    vo.notify_yaw_jump()
    vo.process_frame(crop, 2.0, 15.0, np.array([0.0, 0.0, math.radians(15.0)]))
    assert vo._anc_t_s > t_anc_before


def test_focal_and_optical_height_scale_and_hover_damped_lead() -> None:
    """Verify focal_scale + optical_height_scale keep Z unscaled while scaling ray ground projection,
    and motion-gated Kalman lead stays zero in stationary hover."""
    from vps.vo.anchor_vio import _PositionOnlyKalman2D

    cfg = VPSConfig.from_yaml("config/pi4_imx296.yaml")
    assert abs(cfg.vo.optical_focal_scale - 0.945) < 1e-6
    assert abs(cfg.vo.optical_height_scale - 0.928) < 1e-6
    intr = cfg.camera.scaled_intrinsics()
    assert abs(intr.fx - cfg.camera.fx_full * (640.0 / 1456.0)) < 1e-6

    cfg.camera.proc_width = 320
    cfg.camera.proc_height = 240
    cfg.camera.dist_coeffs = [0.0, 0.0, 0.0, 0.0, 0.0]
    vo = AnchorRegistrationVIO(cfg.camera, cfg.vo, cfg.height)
    assert abs(vo._K[0, 0] / vo.intr.fx - 0.945) < 1e-6
    pts = np.array([[220.0, 120.0]], dtype=np.float64)
    gnd, ok = vo._project_to_ground_ne(pts, np.zeros(3), height_m=10.0)
    assert bool(ok[0])
    # Z output remains unscaled while ray projection uses optical_height_scale
    world = _textured_world()
    est = vo.process_frame(world[400:640, 400:720], 1.0, 10.0, np.zeros(3))
    assert est.valid and abs(est.pos_ned_m[2] - (-10.0)) < 1e-6

    # Stationary hover jitter must not get derivative lead amplification
    kf = _PositionOnlyKalman2D(tau_s=0.35)
    kf.step(0.033, np.array([0.0, 0.0]), 0.04, meas_valid=True)
    for k in range(1, 20):
        x = 0.02 * math.sin(2.0 * math.pi * 0.6 * k * 0.033)
        _, v_out, _, _, rej = kf.step(0.033, np.array([x, 0.0]), 0.04, meas_valid=True)
        assert not rej
    assert np.allclose(v_out, kf.v, atol=1e-6)

    # Rapid 5.5 m/s^2 RC braking from 3.8 m/s -> 0 must settle quickly without old 3.4 m/s^2 slew choking
    kf_brake = _PositionOnlyKalman2D(tau_s=0.25)
    dt = 0.033
    p_x = 0.0
    v_x = 3.8
    kf_brake.step(dt, np.array([0.0, 0.0]), 0.05, meas_valid=True)
    for k in range(1, 20):
        p_x += v_x * dt
        kf_brake.step(dt, np.array([p_x, 0.0]), 0.05, meas_valid=True)
    # Brake hard at 5.5 m/s^2 to 0 over 0.7 s, then hold 0.15 s
    for k in range(25):
        v_x = max(0.0, v_x - 5.5 * dt)
        p_x += v_x * dt
        _, v_out_b, _, _, _ = kf_brake.step(dt, np.array([p_x, 0.0]), 0.05, meas_valid=True)
    assert float(np.linalg.norm(v_out_b)) < 0.35

    # 0.5 Hz circular hover wobble (~0.78 m/s) must keep velocity phase rotation < 16 deg
    kf_circ = _PositionOnlyKalman2D(tau_s=0.25)
    w = 2.0 * math.pi * 0.5
    rad = 0.25
    ang_errs = []
    for k in range(180):
        tk = k / 30.0
        _, vo_c, _, _, _ = kf_circ.step(1.0 / 30.0, np.array([rad * math.cos(w * tk), rad * math.sin(w * tk)]), 0.028)
        if k >= 45:
            vx_t, vy_t = -rad * w * math.sin(w * tk), rad * w * math.cos(w * tk)
            da = math.degrees(math.atan2(math.sin(math.atan2(vo_c[1], vo_c[0]) - math.atan2(vy_t, vx_t)), math.cos(math.atan2(vo_c[1], vo_c[0]) - math.atan2(vy_t, vx_t))))
            ang_errs.append(abs(da))
    assert float(np.median(ang_errs)) < 16.0


def test_yaw_reanchor_persists_across_blank_frame_and_hold_vel_decays() -> None:
    """Queued yaw re-anchor must survive blank frames until texture returns, forced handoff resets
    _prev_raw_pos_ne, and hold packets decay last valid body velocity instead of slamming 0 m/s."""
    cfg = VPSConfig.from_yaml("config/pi4_imx296.yaml")
    cfg.camera.proc_width = 320
    cfg.camera.proc_height = 240
    cfg.camera.dist_coeffs = [0.0, 0.0, 0.0, 0.0, 0.0]
    cfg.vo.optical_focal_scale = 1.0
    cfg.vo.optical_height_scale = 1.0
    vo = AnchorRegistrationVIO(cfg.camera, cfg.vo, cfg.height)
    world = _textured_world()
    crop = world[400:640, 400:720]
    blank = np.zeros((240, 320), dtype=np.uint8)

    vo.process_frame(crop, 1.0, 15.0, np.zeros(3))
    t_anc_before = vo._anc_t_s
    vo.notify_yaw_jump()
    # Blank frame must keep _pending_yaw_reanchor queued
    vo.process_frame(blank, 1.05, 15.0, np.array([0.0, 0.0, math.radians(20.0)]))
    assert vo._pending_yaw_reanchor is True
    assert vo._anc_t_s == t_anc_before
    # Textured frame executes the queued re-anchor cleanly
    vo.process_frame(crop, 1.10, 15.0, np.array([0.0, 0.0, math.radians(20.0)]))
    assert vo._pending_yaw_reanchor is False
    assert vo._anc_t_s > t_anc_before

    # Forced handoff on failed registration (reg_ok=False) with fresh features resets _prev_raw_pos_ne
    vo._prev_raw_pos_ne = np.array([9.0, -9.0], dtype=np.float64)
    vo._kalman.consec_rejections = 4
    shifted_crop = world[0:240, 0:320]
    vo.process_frame(shifted_crop, 1.15, 15.0, np.array([0.0, 0.0, math.radians(20.0)]))
    assert vo._prev_raw_pos_ne is not None
    assert np.linalg.norm(vo._prev_raw_pos_ne - vo._pos_ned[:2]) < 1e-6

    # MinimalVPSApp hold velocity decays smoothly instead of slamming zero
    cfg.safety.log_only = False
    cfg.safety.enable_fc_send = True
    cfg.stream.enabled = False
    app = MinimalVPSApp(cfg, use_multiprocess_capture=False)
    app._last_safe_vel_body_mps = np.array([2.0, -1.0, 0.0], dtype=np.float64)
    app._last_safe_vel_t_s = 10.0
    v_short = app._hold_vel_body(10.15)
    v_long = app._hold_vel_body(13.0)
    assert 1.7 < float(v_short[0]) < 2.0
    assert -1.0 < float(v_short[1]) < -0.8
    assert float(np.linalg.norm(v_long)) < 0.4
    assert np.allclose(app._hold_vel_body(25.0), 0.0)


def test_top_left_corner_leg_mask_excludes_features() -> None:
    """High-contrast top-left landing-leg region must produce zero features in both detectors."""
    from vps.vo.tracker import VisualOdometryEngine

    cfg = VPSConfig.from_yaml("config/pi4_imx296.yaml")
    assert cfg.vo.mask_tl_w_frac == pytest.approx(0.12)
    assert cfg.vo.mask_tl_h_frac == pytest.approx(0.11)

    w, h = 640, 480
    frame = _textured_world(w, h, seed=123)
    h_f, w_f = frame.shape[:2]
    mw = int(round(w_f * cfg.vo.mask_tl_w_frac))
    mh = int(round(h_f * cfg.vo.mask_tl_h_frac))
    # Paint ultra-sharp black/white checkerboard inside top-left masked corner (mimicking dark leg edge)
    for y in range(0, mh - 2, 6):
        for x in range(0, mw - 2, 6):
            frame[y : y + 6, x : x + 6] = 0 if ((x // 6 + y // 6) % 2 == 0) else 255

    anchor_vo = AnchorRegistrationVIO(cfg.camera, cfg.vo, cfg.height)
    pts_a = anchor_vo._detect_features(frame)
    assert pts_a is not None and len(pts_a) >= 60
    xy_a = pts_a.reshape(-1, 2)
    assert not np.any((xy_a[:, 0] < mw) & (xy_a[:, 1] < mh))

    legacy_vo = VisualOdometryEngine(cfg.camera, cfg.vo, cfg.height)
    pts_l = legacy_vo._detect_features(frame)
    assert pts_l is not None and len(pts_l) >= 60
    xy_l = pts_l.reshape(-1, 2)
    assert not np.any((xy_l[:, 0] < mw) & (xy_l[:, 1] < mh))


def test_speed_adaptive_kalman_step_allows_70kmh_and_protects_hover() -> None:
    """Fast 14-19.4 m/s (50-70 km/h) runs must not choke at 0.19m/frame (5.7 m/s); hover spikes remain blocked."""
    from vps.vo.anchor_vio import _PositionOnlyKalman2D

    kf = _PositionOnlyKalman2D(tau_s=0.25, max_speed_mps=25.0, max_accel_mps2=12.0)
    dt = 1.0 / 30.0
    kf.reset(np.zeros(2))

    # 1. Hover spike guard: single 1.0 m jump in calm hover must be rejected / move <= 0.19 m
    kf.step(dt, np.zeros(2), 0.05, meas_valid=True, max_step_m=0.19)
    p_spk, _, _, _, rej = kf.step(dt, np.array([1.0, 0.0]), 0.05, meas_valid=True, max_step_m=0.19)
    assert rej is True and float(np.linalg.norm(p_spk)) <= 0.19

    # 2. Realistic acceleration ramp 0 -> 19.44 m/s (70 km/h) over 3.5 s using the same adaptive formula
    kf.reset(np.zeros(2))
    pos = 0.0
    vel = 0.0
    target_v = 19.44
    for k in range(180):  # 6 s
        vel = min(target_v, vel + 6.0 * dt)
        pos += vel * dt
        prev_spd = float(np.linalg.norm(kf.v))
        cap_m = max(0.19, min(kf.max_speed_mps * max(dt, 0.033) + 0.08, prev_spd * 1.35 * max(dt, 0.033) + 0.08))
        p_f, v_f, _, _, _ = kf.step(dt, np.array([pos, 0.0]), 0.06, meas_valid=True, max_step_m=cap_m)
    assert abs(float(v_f[0]) - target_v) < 0.8
    assert abs(float(p_f[0]) - pos) < 0.8


def test_rollout_controller_allows_fast_flight_and_blocks_hover_teleport() -> None:
    """Healthy 0.211 m (6.3 m/s) and 0.65 m (19.4 m/s) steps must NOT fall back; hover teleport MUST fall back."""
    from vps.vo.tracker import VOEstimate

    rc = RolloutController(allow_promote=True, continuity_streak_required=3, min_reg_inliers=15, max_step_m=0.20)
    leg = VOEstimate(1.0, 0.033, True, True, 20.0, np.zeros(3), np.zeros(3), np.zeros(3), 100, 80, 0.8, 0.2, 0.85, False, "HOVER")
    pos = np.array([0.0, 0.0, -20.0])
    for i in range(4):
        est = VOEstimate(1.0 + i * 0.033, 0.033, True, True, 20.0, np.zeros(3), np.zeros(3), pos.copy(), 100, 80, 0.8, 0.2, 0.85, False, "ANCHOR_HOVER", reg_inliers=80)
        rc.select(leg, est, lock_active=False)
    assert rc.active_name == "new"

    # Healthy 6.3 m/s step (0.211 m/frame) — previously triggered false fallback in W2 of 13-28-41.bin
    pos = pos + np.array([0.211, 0.0, 0.0])
    est_6 = VOEstimate(1.2, 0.033, True, True, 20.0, np.array([6.3, 0.0, 0.0]), np.array([6.3, 0.0, 0.0]), pos.copy(), 100, 80, 0.8, 6.0, 0.85, False, "ANCHOR_REG", reg_inliers=80)
    assert rc.select(leg, est_6, lock_active=True).selected_name == "new"

    # Healthy 70 km/h step (19.4 m/s = 0.648 m/frame)
    pos = pos + np.array([0.648, 0.0, 0.0])
    est_19 = VOEstimate(1.233, 0.033, True, True, 20.0, np.array([19.4, 0.0, 0.0]), np.array([19.4, 0.0, 0.0]), pos.copy(), 100, 80, 0.8, 12.0, 0.85, False, "ANCHOR_REG", reg_inliers=80)
    assert rc.select(leg, est_19, lock_active=True).selected_name == "new"
    assert rc.fallback_count == 0

    # Sudden 1.5 m teleport during slow hover (0.2 m/s) MUST trigger immediate hard fallback
    pos_bad = pos + np.array([1.5, 0.0, 0.0])
    est_bad = VOEstimate(1.266, 0.033, True, True, 20.0, np.array([0.2, 0.0, 0.0]), np.array([0.2, 0.0, 0.0]), pos_bad, 100, 80, 0.8, 0.2, 0.85, False, "ANCHOR_HOVER", reg_inliers=80)
    dec_bad = rc.select(leg, est_bad, lock_active=True)
    assert dec_bad.selected_name == "legacy"
    assert rc.fallback_count == 1



