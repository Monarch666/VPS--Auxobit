"""Tests for W4 velocity quality/lag, ODOMETRY quality mapping, W6 loop closure, and loop_eval."""

from __future__ import annotations

import math
from pathlib import Path
import time

import cv2
import numpy as np
import pytest

from scripts.loop_eval import evaluate_loop_closure_dataset
from vps.app import MinimalVPSApp
from vps.camera.capture import MockYBackend
from vps.camera.recorder import FlightVideoRecorder
from vps.config import VPSConfig
from vps.health.monitor import PiHealthSnapshot
from vps.mavlink.bridge import MAVLink2Bridge
from vps.mavlink.frame_alignment import AlignedPoseResult
from vps.vo.anchor_vio import AnchorRegistrationVIO
from vps.vo.loop_closure import (
    LC_REJ_LOW_TEXTURE,
    LC_REJ_PLAUSIBILITY,
    LC_REJ_YAW_LOCK,
    AsyncLoopClosureRunner,
    LoopClosureEngine,
    solve_pose_graph_2d,
)


def _rich_world(w: int = 1200, h: int = 1200, seed: int = 31) -> np.ndarray:
    rng = np.random.default_rng(seed)
    canvas = np.full((h, w), 128, dtype=np.float32)
    for _ in range(3000):
        cx = int(rng.integers(10, w - 10))
        cy = int(rng.integers(10, h - 10))
        r = int(rng.integers(3, 12))
        cv2.circle(canvas, (cx, cy), r, float(rng.integers(15, 245)), -1)
    for _ in range(700):
        x1, y1 = int(rng.integers(0, w)), int(rng.integers(0, h))
        x2 = int(np.clip(x1 + rng.integers(-60, 60), 0, w - 1))
        y2 = int(np.clip(y1 + rng.integers(-60, 60), 0, h - 1))
        cv2.line(canvas, (x1, y1), (x2, y2), float(rng.integers(10, 245)), 2)
    canvas = cv2.GaussianBlur(canvas, (3, 3), 0.7)
    return np.clip(canvas, 0, 255).astype(np.uint8)


def _sample_downward_view(
    world: np.ndarray,
    drone_n_m: float,
    drone_e_m: float,
    yaw_rad: float,
    height_m: float,
    f_eff_px: float,
    w: int = 320,
    h: int = 240,
    world_px_per_m: float = 10.0,
) -> np.ndarray:
    """Render an aerial view matching tracker `_cam_to_body_matrix` + `_project_to_ground_ne`."""
    cx0, cy0 = 0.5 * world.shape[1], 0.5 * world.shape[0]
    # World center under drone in world pixels (+N = up = -row_world, +E = right = +col_world)
    wx = cx0 + drone_e_m * world_px_per_m
    wy = cy0 - drone_n_m * world_px_per_m
    px_per_m_cam = f_eff_px / height_m
    scale = px_per_m_cam / world_px_per_m  # cam px per world px

    # Rotate world relative to drone nose (CW by yaw)
    M = cv2.getRotationMatrix2D((wx, wy), math.degrees(yaw_rad), scale)
    M[0, 2] += 0.5 * w - wx
    M[1, 2] += 0.5 * h - wy
    return cv2.warpAffine(world, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def test_pose_graph_2d_and_loop_closure_yaw_height_invariance() -> None:
    # 1. Pose graph solver pulls drifted end node back consistently with loop edge
    odom = [np.array([0.0, 0.0]), np.array([10.0, 0.0]), np.array([10.0, 10.0]), np.array([0.0, 10.0]), np.array([2.5, -1.5])]
    loops = [(0, 4, np.array([0.2, 0.1]), 12.0)]
    opt = solve_pose_graph_2d(odom, loops)
    assert np.linalg.norm(opt[-1] - np.array([0.2, 0.1])) < 0.8

    # 2. LoopClosureEngine closes loop across +75 deg yaw and +25% height change with 0 false positives
    world = _rich_world()
    f_eff = 240.0
    lc = LoopClosureEngine(
        max_keyframes=30,
        max_orb_features=300,
        kf_min_dist_m=3.0,
        kf_min_dt_s=2.0,
        min_time_gap_s=10.0,
        min_path_gap_m=12.0,
        height_tol_frac=0.35,
        min_inliers=25,
        min_inlier_ratio=0.45,
        consistency_radius_m=1.2,
    )

    # Low-texture uniform frame must be cleanly rejected
    blank = np.full((240, 320), 120, dtype=np.uint8)
    r_blank = lc.process_frame(blank, 1.0, np.zeros(2), 0.0, 15.0, f_eff, 0.5, np.zeros(2))
    assert r_blank.accepted is False
    assert r_blank.lc_rej == LC_REJ_LOW_TEXTURE

    # Seed takeoff keyframes at (0,0) and walk a 32m loop returning near takeoff with artificial drift
    loop_pts = [
        (2.0, 0.0, 0.0, 0.0, 14.0),
        (4.0, 5.0, 0.0, 0.05, 14.2),
        (6.0, 10.0, 0.0, 0.1, 14.5),
        (8.0, 10.0, 5.0, 0.3, 14.8),
        (10.0, 10.0, 10.0, 0.5, 15.0),
        (12.0, 5.0, 10.0, 0.7, 15.2),
        (14.0, 0.0, 10.0, 0.9, 15.5),
        (16.0, 0.0, 5.0, 1.0, 15.5),
    ]
    for ts, n_m, e_m, y_r, hm in loop_pts:
        img = _sample_downward_view(world, n_m, e_m, y_r, hm, f_eff)
        lc.process_frame(img, ts, np.array([n_m, e_m]), y_r, hm, f_eff, 0.5, np.zeros(2), drift_sigma_m=3.0)

    # Add unrelated distant frame -> must NOT falsely close loop on takeoff
    far_img = _sample_downward_view(world, -35.0, -35.0, 0.2, 15.0, f_eff)
    r_far = lc.process_frame(far_img, 20.0, np.array([-35.0, -35.0]), 0.2, 15.0, f_eff, 1.0, np.zeros(2), drift_sigma_m=2.0)
    assert r_far.accepted is False

    # Return near takeoff (true pose=(0.5, -0.3), estimated drifted pose=(2.7, -1.8), yaw=+75 deg, H=17.5 m)
    true_ne = np.array([0.5, -0.3])
    est_drifted = np.array([2.7, -1.8])  # drift = -2.2N, +1.5E -> expected correction ~ [-2.2, +1.5]
    ret_yaw = math.radians(75.0)
    ret_h = 17.5
    ret_img = _sample_downward_view(world, float(true_ne[0]), float(true_ne[1]), ret_yaw, ret_h, f_eff)

    # Locked during active yaw jump
    r_yawlock = lc.process_frame(
        ret_img, 25.0, est_drifted, ret_yaw, ret_h, f_eff, 1.5, np.zeros(2), yaw_jump_active=True, drift_sigma_m=3.0
    )
    assert r_yawlock.accepted is False
    assert r_yawlock.lc_rej == LC_REJ_YAW_LOCK

    # Plausibility rejects absurdly small drift_sigma vs big jump? Test with 3 consecutive detections -> 2-of-3 accepts!
    accepted_res = None
    for k in range(3):
        res_ret = lc.process_frame(
            ret_img,
            27.0 + 0.5 * k,
            est_drifted + np.array([0.05 * k, 0.0]),
            ret_yaw,
            ret_h,
            f_eff,
            1.5,
            np.zeros(2),
            yaw_jump_active=False,
            drift_sigma_m=4.0,
        )
        if res_ret.accepted:
            accepted_res = res_ret
    assert accepted_res is not None
    corrected_ne = est_drifted + accepted_res.correction_ne
    err_before = float(np.linalg.norm(est_drifted - true_ne))
    err_after = float(np.linalg.norm(corrected_ne - true_ne))
    assert err_after < 0.8 < err_before
    assert accepted_res.takeoff_reloc_err_m >= 0.0


def test_async_lc_slew_shadow_and_odometry_quality_mapping() -> None:
    runner_shadow = AsyncLoopClosureRunner(max_rate_hz=10.0, slew_rate_mps=0.30, apply_correction=False, use_subprocess=False)
    runner_shadow.start()
    try:
        runner_shadow._target_corr = np.array([3.0, 0.0])
        c0, _ = runner_shadow.step(None, 1.0, np.zeros(2), 0.0, 15.0, 240.0, 0.5, np.zeros(2))
        c1, _ = runner_shadow.step(None, 2.0, np.zeros(2), 0.0, 15.0, 240.0, 0.5, np.zeros(2))
        assert np.allclose(c0, 0.0) and np.allclose(c1, 0.0)  # shadow never alters pose
    finally:
        runner_shadow.stop()

    runner_apply = AsyncLoopClosureRunner(max_rate_hz=10.0, slew_rate_mps=0.30, apply_correction=True, use_subprocess=False)
    runner_apply.start()
    try:
        runner_apply._target_corr = np.array([3.0, 0.0])
        runner_apply.step(None, 1.0, np.zeros(2), 0.0, 15.0, 240.0, 0.5, np.zeros(2))
        c_step, _ = runner_apply.step(None, 2.0, np.zeros(2), 0.0, 15.0, 240.0, 0.5, np.zeros(2), yaw_jump_active=False)
        assert c_step[0] == pytest.approx(0.30, abs=0.05)  # slewed cleanly <= 0.30 m/s
        # Frozen during yaw jump
        c_lock, _ = runner_apply.step(None, 3.0, np.zeros(2), 0.0, 15.0, 240.0, 0.5, np.zeros(2), yaw_jump_active=True)
        assert c_lock[0] == pytest.approx(c_step[0], abs=1e-6)
    finally:
        runner_apply.stop()

    # Check ArduPilot 4.7.2 ODOMETRY.quality scaling with vel_std_mps
    cfg = VPSConfig.from_yaml("config/pi4_imx296.yaml")
    cfg.safety.log_only = False
    cfg.safety.enable_fc_send = True
    bridge = MAVLink2Bridge(cfg.mavlink, cfg.height, cfg.safety)

    sent = []

    class _Conn:
        class _Mav:
            def __init__(self) -> None:
                from pymavlink.dialects.v20 import ardupilotmega as m2
                self.enc = m2.MAVLink(None)
            def __getattr__(self, name):
                if name.endswith("_send"):
                    fn = getattr(self.enc, name[:-5] + "_encode")
                    return lambda *a, **kw: sent.append(fn(*a, **kw))
                return getattr(self.enc, name)
        def __init__(self) -> None:
            self.mav = self._Mav()
        def write(self, data: bytes) -> int:
            return len(data)

    bridge.attach_connection_sync(_Conn())
    pose = AlignedPoseResult("raw_gps_anchor", np.array([0.0, 0.0, -15.0]), np.zeros(2), False, 0.4, 0)
    bridge.send_odometry(1_000_000_000, pose, np.zeros(3), np.zeros(3), confidence=0.95, vel_std_mps=0.15, pos_std_m=0.4)
    bridge.send_odometry(1_050_000_000, pose, np.zeros(3), np.zeros(3), confidence=0.95, vel_std_mps=0.80, pos_std_m=0.4)
    bridge.send_odometry(1_100_000_000, pose, np.zeros(3), np.zeros(3), confidence=0.05, vel_std_mps=5.0, pos_std_m=20.0)
    assert sent[0].quality >= 90
    assert 20 <= sent[1].quality < sent[0].quality
    assert sent[2].quality == 1


def test_app_end_to_end_with_anchor_ekf_align_and_loop_eval(tmp_path) -> None:
    cfg = VPSConfig.from_yaml("config/pi4_imx296.yaml")
    cfg.camera.proc_width = 320
    cfg.camera.proc_height = 240
    cfg.safety.log_only = False
    cfg.safety.enable_fc_send = True
    cfg.mavlink.use_new_frame_alignment = True
    cfg.vo.allow_new_estimator_promote = True
    cfg.vo.enable_loop_closure = True
    cfg.vo.loop_closure_apply = True
    cfg.vo.lc_use_subprocess = False
    cfg.vo.lc_min_inliers = 20

    world = _rich_world(900, 900, seed=11)
    frames = [_sample_downward_view(world, 0.0, 0.0, 0.0, 15.0, 220.0) for _ in range(30)]
    cam = MockYBackend(320, 240, fps=30.0, max_frames=30, frames=frames)
    cam.open()
    app = MinimalVPSApp(cfg, camera_backend=cam, use_multiprocess_capture=False)
    app.rollout.continuity_streak_required = 5

    class _Con:
        class _M:
            def __init__(self, lst) -> None:
                from pymavlink.dialects.v20 import ardupilotmega as m2
                self.enc = m2.MAVLink(None)
                self.lst = lst
            def __getattr__(self, name):
                if name.endswith("_send"):
                    fn = getattr(self.enc, name[:-5] + "_encode")
                    return lambda *a, **kw: self.lst.append(fn(*a, **kw))
                return getattr(self.enc, name)
        def __init__(self) -> None:
            self.sent = []
            self.mav = self._M(self.sent)
        def write(self, data: bytes) -> int:
            return len(data)

    conn = _Con()
    app.bridge.attach_connection_sync(conn)
    snap = PiHealthSnapshot(1.0, 48.0, 0x0, [], [], "performance", 0.5, True, "OK")
    try:
        for i in range(25):
            s = cam.read_y_frame()
            assert s is not None
            t_s = s.timestamp_ns * 1e-9
            app.bridge.telemetry.update_attitude(t_s, 0.0, 0.0, 0.0, gyro_rpy=np.zeros(3))
            app.bridge.telemetry.update_gyro(t_s, np.zeros(3))
            app.bridge.telemetry.update_local_position_ned(t_s, -15.0, x_n=2.0, y_e=-1.0, vx_n=0.0, vy_e=0.0)
            app.bridge.telemetry.update_rc_channels({7: 1051})
            est, _ = app.step_once(s.y_plane, s.timestamp_ns, s.seq, pi_snapshot=snap)
            assert est.vel_std_mps >= 0.15
    finally:
        app.stop()

    assert app.rollout.active_name == "new"
    for k in ("VPS_VELLAG", "VPS_HOLD", "LC_N", "LC_INL", "LC_ERR", "LC_REJ", "VPS_SRC", "VPS_ALIGN"):
        assert k in app.diag_scheduler._keys
    odom_msgs = [m for m in conn.sent if m.get_type() == "ODOMETRY"]
    assert len(odom_msgs) >= 15

    # Verify loop_eval.py script helper works cleanly on a recorded JPEG dataset
    rec_dir = tmp_path / "rec_lc"
    rec = FlightVideoRecorder(output_dir=rec_dir, fps=30.0, scale=0.5, record_jpegs=True)
    rec.start()
    try:
        for k in range(12):
            rec.enqueue(
                y_plane=frames[k],
                seq=k + 1,
                timestamp_ns=int((10.0 + k * 0.2) * 1e9),
                h_m=15.0,
                att_rpy_rad=np.zeros(3),
                vo_valid=True,
                vo_status="ANCHOR_HOVER",
                vo_n=0.0,
                vo_e=0.0,
                vo_vx=0.0,
                vo_vy=0.0,
                conf=0.9,
                armed=True,
                gyro_rad_s=np.zeros(3),
            )
            time.sleep(0.01)
    finally:
        rec.stop(timeout_s=2.0)

    ev = evaluate_loop_closure_dataset(rec.csv_path)
    assert ev["pass"] is True
    assert ev["false_positives"] == 0


def test_rollout_chatter_hysteresis_and_lc_set3_only_gate() -> None:
    from vps.vo.anchor_vio import RolloutController
    from vps.vo.tracker import VOEstimate

    rc = RolloutController(allow_promote=True, continuity_streak_required=3, min_reg_inliers=15, soft_fallback_streak=8)
    good = VOEstimate(1.0, 0.033, True, True, 12.0, np.zeros(3), np.zeros(3), np.zeros(3), 100, 60, 0.6, 0.2, 0.85, False, "ANCHOR_HOVER", reg_inliers=60, rot_corr=0.20)
    leg = VOEstimate(1.0, 0.033, True, True, 12.0, np.zeros(3), np.zeros(3), np.zeros(3), 100, 60, 0.6, 0.2, 0.85, False, "HOVER")
    for _ in range(4):
        d = rc.select(leg, good)
    assert rc.active_name == "new"

    # Transient single/short soft dips (reg_inliers=14 < 15 or rot_corr=0.49 < 0.60) MUST NOT chatter back to legacy
    dip_inl = VOEstimate(1.1, 0.033, True, True, 12.0, np.zeros(3), np.zeros(3), np.zeros(3), 100, 14, 0.14, 0.2, 0.70, False, "ANCHOR_HOVER", reg_inliers=14, rot_corr=0.49)
    for _ in range(5):
        d = rc.select(leg, dip_inl)
        assert d.selected_name == "new"
    assert rc.fallback_count == 0

    # Sustained soft failure (>= 8 frames) triggers safe fallback
    for _ in range(4):
        d = rc.select(leg, dip_inl)
    assert rc.active_name == "legacy"
    assert rc.fallback_count == 1

    # can_apply=False (Set 1 / Set 0) blocks LC offset slew even when apply_correction=True
    runner = AsyncLoopClosureRunner(max_rate_hz=10.0, slew_rate_mps=0.30, apply_correction=True, use_subprocess=False)
    runner.start()
    try:
        runner._target_corr = np.array([2.0, 0.0])
        c_blocked, _ = runner.step(None, 2.0, np.zeros(2), 0.0, 12.0, 240.0, 0.5, np.zeros(2), can_apply=False)
        assert np.allclose(c_blocked, 0.0)
    finally:
        runner.stop()


def test_loop_closure_uncompensated_compass_drift_rotation_fix() -> None:
    """When FC compass drifts +30 deg between KF and revisit, fitted affine R must keep translation accurate."""
    world = _rich_world()
    f_eff = 240.0
    lc = LoopClosureEngine(
        max_keyframes=20,
        max_orb_features=300,
        kf_min_dist_m=3.0,
        kf_min_dt_s=2.0,
        min_time_gap_s=10.0,
        min_path_gap_m=10.0,
        height_tol_frac=0.35,
        min_inliers=25,
        min_inlier_ratio=0.45,
        consistency_radius_m=1.2,
    )
    # Seed KF at (0, 0) with true yaw 0 deg and move away > 10 m
    for ts, n_m, e_m in [(1.0, 0.0, 0.0), (4.0, 6.0, 0.0), (7.0, 12.0, 0.0)]:
        img = _sample_downward_view(world, n_m, e_m, 0.0, 15.0, f_eff)
        lc.process_frame(img, ts, np.array([n_m, e_m]), 0.0, 15.0, f_eff, 0.5, np.zeros(2), drift_sigma_m=4.0)

    # Revisit true pose (1.8, -1.2) while estimated pose drifted to (3.5, -2.5) AND FC compass bent by +30 deg!
    true_ne = np.array([1.8, -1.2])
    est_drifted = np.array([3.5, -2.5])
    true_yaw = 0.0
    reported_yaw_drifted = math.radians(30.0)
    ret_img = _sample_downward_view(world, float(true_ne[0]), float(true_ne[1]), true_yaw, 15.0, f_eff)

    accepted_res = None
    for k in range(3):
        r = lc.process_frame(
            ret_img,
            20.0 + 0.5 * k,
            est_drifted,
            reported_yaw_drifted,
            15.0,
            f_eff,
            1.5,
            np.zeros(2),
            drift_sigma_m=4.0,
        )
        if r.accepted:
            accepted_res = r
    assert accepted_res is not None
    err_after = float(np.linalg.norm((est_drifted + accepted_res.correction_ne) - true_ne))
    assert err_after < 0.8


def test_loop_closure_hazy_low_std_clahe_and_corner_mask() -> None:
    """Hazy frames (raw std ~8.5 with strong gradient) must match via CLAHE while ignoring top-left leg."""
    world = _rich_world()
    f_eff = 240.0
    # Simulate milky central haze: compress contrast into [110, 155] (raw std ~ 8-9)
    hazy_world = np.clip(132.0 + (world.astype(np.float32) - 128.0) * 0.18, 0, 255).astype(np.uint8)
    lc = LoopClosureEngine(
        max_keyframes=20,
        max_orb_features=300,
        kf_min_dist_m=3.0,
        kf_min_dt_s=2.0,
        min_time_gap_s=10.0,
        min_path_gap_m=10.0,
        min_inliers=25,
        min_inlier_ratio=0.45,
        patch_size=200,
        use_clahe=True,
        mask_tl_w_frac=0.12,
        mask_tl_h_frac=0.11,
    )
    blank = np.full((240, 320), 125, dtype=np.uint8)
    assert lc.process_frame(blank, 0.5, np.zeros(2), 0.0, 15.0, f_eff, 0.5, np.zeros(2)).lc_rej == LC_REJ_LOW_TEXTURE

    for ts, n_m in [(1.0, 0.0), (4.0, 6.0), (7.0, 12.0)]:
        img = _sample_downward_view(hazy_world, n_m, 0.0, 0.0, 15.0, f_eff)
        lc.process_frame(img, ts, np.array([n_m, 0.0]), 0.0, 15.0, f_eff, 0.5, np.zeros(2), drift_sigma_m=4.0)

    ret = _sample_downward_view(hazy_world, 0.4, -0.3, 0.0, 15.0, f_eff)
    # Paint dark landing-leg patch in top-left corner of revisit frame
    ret[:28, :40] = 0
    acc = None
    for k in range(3):
        r = lc.process_frame(ret, 20.0 + 0.5 * k, np.array([1.2, -0.8]), 0.0, 15.0, f_eff, 1.5, np.zeros(2), drift_sigma_m=4.0)
        if r.accepted:
            acc = r
    assert acc is not None and acc.lc_inl >= 25



