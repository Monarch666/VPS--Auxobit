"""Unit and real-flight replay tests for Milestone V3 Visual Odometry Engine."""

import csv
import math
from pathlib import Path
import cv2
import numpy as np
import pytest

from vps.config import VPSConfig
from vps.vo.tracker import VOEstimate, VisualOdometryEngine, euler_to_rot_wb


def _build_ground_texture(w_m: float = 80.0, h_m: float = 80.0, px_per_m: float = 20.0) -> np.ndarray:
    """Create a rich textured aerial field image at known metric scale."""
    pw, ph = int(w_m * px_per_m), int(h_m * px_per_m)
    rng = np.random.default_rng(77)
    tex = rng.integers(60, 195, size=(ph, pw), dtype=np.uint8)
    tex = cv2.GaussianBlur(tex, (3, 3), 0.7)
    for _ in range(900):
        cx = int(rng.integers(10, pw - 10))
        cy = int(rng.integers(10, ph - 10))
        val = int(rng.choice([25, 235]))
        cv2.circle(tex, (cx, cy), int(rng.integers(2, 6)), val, -1)
    # Add lines/field borders
    for x in range(100, pw, 180):
        cv2.line(tex, (x, 0), (x, ph - 1), 40, 2)
    for y in range(100, ph, 180):
        cv2.line(tex, (0, y), (pw - 1, y), 215, 2)
    return tex


def _render_nadir_view(
    tex: np.ndarray,
    px_per_m: float,
    cam_pos_ned_m: np.ndarray,
    att_rpy_rad: np.ndarray,
    intr_fx: float,
    intr_fy: float,
    intr_cx: float,
    intr_cy: float,
    out_w: int,
    out_h: int,
) -> np.ndarray:
    """Render an exact pinhole nadir view of flat ground z=0 from drone pose in NED."""
    R_wb = euler_to_rot_wb(float(att_rpy_rad[0]), float(att_rpy_rad[1]), float(att_rpy_rad[2]))
    R_c2b = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    R_wc = R_wb @ R_c2b
    K = np.array([[intr_fx, 0.0, intr_cx], [0.0, intr_fy, intr_cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    K_inv = np.linalg.inv(K)

    # Pixel (u, v) -> ray in world -> intersect z_ned = 0
    # P_world = C + t * d_w, where P_world[2] = 0 -> t = -C[2] / d_w[2]
    us, vs = np.meshgrid(np.arange(out_w, dtype=np.float64), np.arange(out_h, dtype=np.float64))
    # Instead use exact homography mapping camera pixels -> ground (N, E) -> tex (tx, ty)
    # p_cam = R_wc^T ( [N, E, 0]^T - C ), so [u,v,1]^T ~ K * R_wc^T * [r_n | r_e | -C_center_term]
    R_cw = R_wc.T
    # Shift ground center so NED (0,0) maps to texture center
    tex_cx = tex.shape[1] * 0.5
    tex_cy = tex.shape[0] * 0.5
    # Ground plane: N = -(ty - tex_cy)/px_per_m, E = (tx - tex_cx)/px_per_m, D = 0
    # So [N, E, 0]^T = M_t2w @ [tx, ty, 1]^T
    M_t2w = np.array(
        [
            [0.0, -1.0 / px_per_m, tex_cy / px_per_m],
            [1.0 / px_per_m, 0.0, -tex_cx / px_per_m],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    t_col = -R_cw @ cam_pos_ned_m.reshape(3, 1)
    H_w2c = np.column_stack([R_cw[:, 0], R_cw[:, 1], t_col[:, 0]])
    H_tex_to_img = K @ H_w2c @ M_t2w
    return cv2.warpPerspective(tex, H_tex_to_img, (out_w, out_h), flags=cv2.INTER_LINEAR)


def test_vo_metric_translation_accuracy_including_yawed_flight() -> None:
    cfg = VPSConfig.from_yaml("config/pi4_imx296.yaml")
    cfg.camera.proc_width = 480
    cfg.camera.proc_height = 360
    cfg.camera.yaw_mount_offset_deg = 0.0
    cfg.camera.dist_coeffs = [0.0, 0.0, 0.0, 0.0, 0.0]
    cfg.vo.optical_focal_scale = 1.0
    cfg.vo.optical_height_scale = 1.0
    intr = cfg.camera.scaled_intrinsics()
    vo = VisualOdometryEngine(camera_cfg=cfg.camera, vo_cfg=cfg.vo, height_cfg=cfg.height)

    tex = _build_ground_texture(100.0, 100.0, px_per_m=16.0)
    h_agl = 15.0
    dt = 1.0 / 25.0

    # Leg 1: move North +8.0 m facing North (yaw=0); Leg 2: yaw +90 deg East and move +6.0 m East
    n_steps_1 = 50
    n_steps_2 = 40
    est_list = []
    t = 10.0

    for i in range(n_steps_1 + n_steps_2):
        if i < n_steps_1:
            frac = i / float(max(1, n_steps_1 - 1))
            pos = np.array([8.0 * frac, 0.0, -h_agl], dtype=np.float64)
            att = np.array([0.0, -0.05, 0.0], dtype=np.float64)
        else:
            frac = (i - n_steps_1) / float(max(1, n_steps_2 - 1))
            pos = np.array([8.0, 6.0 * frac, -h_agl], dtype=np.float64)
            att = np.array([0.0, -0.05, math.pi / 2.0], dtype=np.float64)

        img = _render_nadir_view(
            tex, 16.0, pos, att, intr.fx, intr.fy, intr.cx, intr.cy, intr.width, intr.height
        )
        t += dt
        res = vo.process_frame(img, timestamp_s=t, height_m=h_agl, attitude_rpy_rad=att)
        est_list.append((pos, res))

    final_true, final_vo = est_list[-1]
    assert final_vo.valid is True
    assert final_vo.confidence > 0.65
    err_2d = float(np.hypot(final_vo.pos_ned_m[0] - final_true[0], final_vo.pos_ned_m[1] - final_true[1]))
    assert err_2d < 1.0  # < 10% over 14m multi-leg trajectory with 90 deg turn


def test_vo_hover_outputs_near_zero_velocity_with_high_confidence() -> None:
    cfg = VPSConfig.from_yaml("config/pi4_imx296.yaml")
    cfg.camera.proc_width = 480
    cfg.camera.proc_height = 360
    cfg.camera.dist_coeffs = [0.0, 0.0, 0.0, 0.0, 0.0]
    cfg.vo.optical_focal_scale = 1.0
    cfg.vo.optical_height_scale = 1.0
    intr = cfg.camera.scaled_intrinsics()
    vo = VisualOdometryEngine(camera_cfg=cfg.camera, vo_cfg=cfg.vo, height_cfg=cfg.height)

    tex = _build_ground_texture(60.0, 60.0, px_per_m=16.0)
    pos = np.array([0.0, 0.0, -10.0], dtype=np.float64)
    att = np.array([0.02, -0.01, 0.3], dtype=np.float64)
    img = _render_nadir_view(
        tex, 16.0, pos, att, intr.fx, intr.fy, intr.cx, intr.cy, intr.width, intr.height
    )

    t = 5.0
    for i in range(60):
        t += 0.04
        res = vo.process_frame(img, timestamp_s=t, height_m=10.0, attitude_rpy_rad=att)

    assert res.valid is True
    assert res.status == "HOVER"
    assert res.confidence > 0.75
    assert float(np.hypot(res.vel_ned_mps[0], res.vel_ned_mps[1])) < 0.01
    assert float(np.hypot(res.pos_ned_m[0], res.pos_ned_m[1])) < 0.05


def test_vo_tilt_derotation_cancels_pure_rotation_flow() -> None:
    cfg = VPSConfig.from_yaml("config/pi4_imx296.yaml")
    cfg.camera.proc_width = 480
    cfg.camera.proc_height = 360
    cfg.camera.yaw_mount_offset_deg = 0.0
    cfg.camera.dist_coeffs = [0.0, 0.0, 0.0, 0.0, 0.0]
    cfg.vo.optical_focal_scale = 1.0
    cfg.vo.optical_height_scale = 1.0
    intr = cfg.camera.scaled_intrinsics()
    vo = VisualOdometryEngine(camera_cfg=cfg.camera, vo_cfg=cfg.vo, height_cfg=cfg.height)

    tex = _build_ground_texture(80.0, 80.0, px_per_m=16.0)
    pos = np.array([0.0, 0.0, -12.0], dtype=np.float64)

    t = 1.0
    max_fake_pos = 0.0
    max_fake_vel = 0.0
    for i in range(45):
        roll = 0.14 * math.sin(i * 0.25)   # +/- 8 deg roll oscillation
        pitch = 0.12 * math.cos(i * 0.20)  # +/- 7 deg pitch oscillation
        att = np.array([roll, pitch, 0.1 * math.sin(i * 0.1)], dtype=np.float64)
        img = _render_nadir_view(
            tex, 16.0, pos, att, intr.fx, intr.fy, intr.cx, intr.cy, intr.width, intr.height
        )
        t += 0.04
        res = vo.process_frame(img, timestamp_s=t, height_m=12.0, attitude_rpy_rad=att)
        max_fake_pos = max(max_fake_pos, float(np.hypot(res.pos_ned_m[0], res.pos_ned_m[1])))
        if i >= 2:
            max_fake_vel = max(max_fake_vel, float(np.hypot(res.vel_ned_mps[0], res.vel_ned_mps[1])))

    # Pure +-8deg hover oscillation at 12m (>2m naive flow!) stays bounded by de-rotation
    assert max_fake_pos < 0.35
    assert max_fake_vel < 0.35


def test_vo_height_bounds_fail_closed_without_nans() -> None:
    cfg = VPSConfig.from_yaml("config/pi4_imx296.yaml")
    cfg.camera.proc_width = 320
    cfg.camera.proc_height = 240
    vo = VisualOdometryEngine(camera_cfg=cfg.camera, vo_cfg=cfg.vo, height_cfg=cfg.height)

    rng = np.random.default_rng(5)
    img = rng.integers(40, 220, size=(240, 320), dtype=np.uint8)

    for bad_h in (None, 0.5, 1.99, 85.0, float("nan")):
        res = vo.process_frame(img, timestamp_s=2.0, height_m=bad_h, attitude_rpy_rad=np.zeros(3))
        assert res.valid is False
        assert res.height_valid is False
        assert res.confidence == 0.0
        assert np.all(np.isfinite(res.pos_ned_m))
        assert np.all(np.isfinite(res.vel_ned_mps))


def test_vo_replay_on_latest_archived_flight_log() -> None:
    """Replay latest real flight session_20261204_165946 resized to 480x360 Y-plane."""
    sdir = Path(r"E:\VPS\archive\pre_restart_20261205\logs\session_20261204_165946")
    csv_path = sdir / "telemetry.csv"
    if not csv_path.is_file():
        pytest.skip("Archived latest flight log not available")

    cfg = VPSConfig.from_yaml("config/pi4_imx296.yaml")
    cfg.camera.proc_width = 480
    cfg.camera.proc_height = 360
    cfg.camera.yaw_mount_offset_deg = 0.0  # Archived Dec 04 airframe mounted at 0 deg
    vo = VisualOdometryEngine(camera_cfg=cfg.camera, vo_cfg=cfg.vo, height_cfg=cfg.height)

    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    speed_ratios = []
    signed_angle_errs_deg = []
    smoothed_angle_errs_deg = []
    v_ema = np.zeros(2, dtype=np.float64)
    airborne_frames = 0
    valid_count = 0

    for r in rows:
        rel_img = r.get("image_rel_path", "")
        if not rel_img:
            continue
        img_full = cv2.imread(str(sdir / rel_img), cv2.IMREAD_GRAYSCALE)
        if img_full is None:
            continue
        # Simulate Pi 4 ISP low-res Y stream
        y_low = cv2.resize(img_full, (cfg.camera.proc_width, cfg.camera.proc_height), interpolation=cv2.INTER_AREA)

        t_s = float(r["timestamp_s"])
        h_fc = -float(r["fc_pos_d_m"])
        if h_fc >= cfg.height.min_height_m:
            airborne_frames += 1
        att = np.array([float(r["roll_rad"]), float(r["pitch_rad"]), float(r["yaw_rad"])], dtype=np.float64)
        gyro = np.array([float(r["gyro_x_rad_s"]), float(r["gyro_y_rad_s"]), float(r["gyro_z_rad_s"])], dtype=np.float64)

        res = vo.process_frame(y_low, timestamp_s=t_s, height_m=h_fc, attitude_rpy_rad=att, gyro_rad_s=gyro)
        assert np.all(np.isfinite(res.pos_ned_m))
        assert np.all(np.isfinite(res.vel_ned_mps))

        if res.valid:
            valid_count += 1
            v_ema = 0.55 * v_ema + 0.45 * res.vel_ned_mps[:2]
            fc_vn = float(r["fc_vel_n_mps"])
            fc_ve = float(r["fc_vel_e_mps"])
            fc_spd = math.hypot(fc_vn, fc_ve)
            vo_spd = math.hypot(float(res.vel_ned_mps[0]), float(res.vel_ned_mps[1]))
            ema_spd = math.hypot(float(v_ema[0]), float(v_ema[1]))
            if fc_spd >= 1.5 and vo_spd >= 0.4 and res.dt_s <= 0.35:
                speed_ratios.append(vo_spd / fc_spd)
                a_fc = math.atan2(fc_ve, fc_vn)
                a_vo = math.atan2(float(res.vel_ned_mps[1]), float(res.vel_ned_mps[0]))
                a_ema = math.atan2(float(v_ema[1]), float(v_ema[0]))
                signed_angle_errs_deg.append(math.degrees(math.atan2(math.sin(a_vo - a_fc), math.cos(a_vo - a_fc))))
                if ema_spd >= 0.4:
                    smoothed_angle_errs_deg.append(
                        abs(math.degrees(math.atan2(math.sin(a_ema - a_fc), math.cos(a_ema - a_fc))))
                    )

    # >=95% of airborne frames above min_height_m must track cleanly without dropping out
    assert valid_count >= int(0.95 * airborne_frames)
    assert len(smoothed_angle_errs_deg) >= 200
    assert abs(float(np.median(signed_angle_errs_deg))) < 5.0
    # Old 7 Hz log has ~260ms ATTITUDE lag causing ~12.8 deg median turn-step jitter
    assert float(np.median(smoothed_angle_errs_deg)) < 15.0
    med_ratio = float(np.median(speed_ratios))
    assert 0.65 <= med_ratio <= 1.25, f"Median speed ratio out of bounds: {med_ratio:.2f}"


def test_vo_full_loop_4th_test_under_five_percent_error() -> None:
    """Verify full 650 m flight loop (session_20261204_154003) stays under 5% accumulated error."""
    sdir = Path(r"E:\VPS\archive\pre_restart_20261205\logs\session_20261204_154003")
    csv_path = sdir / "telemetry.csv"
    if not csv_path.is_file():
        pytest.skip("Archived 4th test log not available")

    cfg = VPSConfig.from_yaml("config/pi4_imx296.yaml")
    cfg.camera.proc_width = 480
    cfg.camera.proc_height = 360
    cfg.camera.yaw_mount_offset_deg = 0.0  # Archived Dec 04 airframe mounted at 0 deg
    vo = VisualOdometryEngine(camera_cfg=cfg.camera, vo_cfg=cfg.vo, height_cfg=cfg.height)

    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    fc_dist = 0.0
    prev_ne = None
    last_res = None

    for r in rows:
        rel_img = r.get("image_rel_path", "")
        if not rel_img:
            continue
        img_full = cv2.imread(str(sdir / rel_img), cv2.IMREAD_GRAYSCALE)
        if img_full is None:
            continue
        y_low = cv2.resize(img_full, (cfg.camera.proc_width, cfg.camera.proc_height), interpolation=cv2.INTER_AREA)
        h_fc = -float(r["fc_pos_d_m"])
        ne = np.array([float(r["fc_pos_n_m"]), float(r["fc_pos_e_m"])], dtype=np.float64)
        if prev_ne is not None and h_fc >= cfg.height.min_height_m:
            fc_dist += float(np.linalg.norm(ne - prev_ne))
        prev_ne = ne
        last_res = vo.process_frame(
            y_low,
            timestamp_s=float(r["timestamp_s"]),
            height_m=h_fc,
            attitude_rpy_rad=np.array(
                [float(r["roll_rad"]), float(r["pitch_rad"]), float(r["yaw_rad"])],
                dtype=np.float64,
            ),
        )

    assert last_res is not None
    assert fc_dist > 500.0
    fc_end = np.array(
        [float(rows[-1]["fc_pos_n_m"]) - float(rows[0]["fc_pos_n_m"]),
         float(rows[-1]["fc_pos_e_m"]) - float(rows[0]["fc_pos_e_m"])],
        dtype=np.float64,
    )
    end_err_m = float(np.linalg.norm(last_res.pos_ned_m[:2] - fc_end))
    pct_err = 100.0 * end_err_m / fc_dist
    assert pct_err < 5.0, f"Accumulated loop error {pct_err:.2f}% exceeds 5% limit"


def test_vo_height_dropout_and_jump_never_produce_velocity_spikes() -> None:
    """Mid-flight height loss (None) or sudden step jump must reset cleanly without velocity spikes."""
    cfg = VPSConfig.from_yaml("config/pi4_imx296.yaml")
    cfg.camera.proc_width = 320
    cfg.camera.proc_height = 240
    vo = VisualOdometryEngine(camera_cfg=cfg.camera, vo_cfg=cfg.vo, height_cfg=cfg.height)

    rng = np.random.default_rng(7)
    base = np.zeros((240, 320), dtype=np.uint8)
    for _ in range(80):
        x, y = int(rng.integers(20, 300)), int(rng.integers(20, 220))
        cv2.circle(base, (x, y), 4, int(rng.integers(140, 255)), -1)

    att = np.zeros(3, dtype=np.float64)
    r0 = vo.process_frame(base, timestamp_s=1.0, height_m=7.7, attitude_rpy_rad=att, ignore_height_bounds=True)
    assert r0.height_valid is True
    r1 = vo.process_frame(base, timestamp_s=1.033, height_m=7.7, attitude_rpy_rad=att, ignore_height_bounds=True)
    assert r1.valid is True

    # Simulate mid-flight FC height stream dropping to None even in unrestricted mode
    r_lost = vo.process_frame(base, timestamp_s=1.066, height_m=None, attitude_rpy_rad=att, ignore_height_bounds=True)
    assert r_lost.valid is False
    assert r_lost.status == "HEIGHT_LOST_RESET"
    assert float(np.linalg.norm(r_lost.vel_ned_mps)) == 0.0

    # Recover at 7.7m, then simulate sudden impossible single-frame height jump to 2.0m
    vo.process_frame(base, timestamp_s=1.100, height_m=7.7, attitude_rpy_rad=att, ignore_height_bounds=True)
    r_jump = vo.process_frame(base, timestamp_s=1.133, height_m=2.0, attitude_rpy_rad=att, ignore_height_bounds=True)
    assert r_jump.valid is False
    assert r_jump.status == "HEIGHT_JUMP_RESET"
    assert float(np.linalg.norm(r_jump.vel_ned_mps)) == 0.0


def test_vo_stage_timing_and_adaptive_load_shedding() -> None:
    """Verify per-stage timings are populated and adaptive load shedding shrinks work under tight budget."""
    cfg = VPSConfig.from_yaml("config/pi4_imx296.yaml")
    cfg.camera.proc_width = 640
    cfg.camera.proc_height = 480
    vo = VisualOdometryEngine(camera_cfg=cfg.camera, vo_cfg=cfg.vo, height_cfg=cfg.height)
    vo._vo_budget_ms = 0.01  # Force budget exceedance on every frame to exercise level 0 -> 1 -> 2

    rng = np.random.default_rng(11)
    img = np.zeros((480, 640), dtype=np.uint8)
    for _ in range(120):
        cv2.circle(img, (int(rng.integers(30, 610)), int(rng.integers(30, 450))), 5, 220, -1)

    att = np.zeros(3, dtype=np.float64)
    r0 = vo.process_frame(img, timestamp_s=1.0, height_m=5.0, attitude_rpy_rad=att)
    assert r0.vo_ms > 0.0 and r0.detect_ms >= 0.0
    r1 = vo.process_frame(img, timestamp_s=2.6, height_m=5.0, attitude_rpy_rad=att)
    assert r1.lk_ms >= 0.0 and r1.proj_ms >= 0.0
    assert vo._load_level == 1
    r2 = vo.process_frame(img, timestamp_s=4.2, height_m=5.0, attitude_rpy_rad=att)
    assert vo._load_level == 2
    # Step once at level 2 -> triggers 0.5x downscale cleanly with SCALE_SWITCH_RESET
    r3 = vo.process_frame(img, timestamp_s=4.25, height_m=5.0, attitude_rpy_rad=att)
    assert r3.load_level == 2
    assert r3.active_scale == 0.5
    assert r3.status == "SCALE_SWITCH_RESET"
    r4 = vo.process_frame(img, timestamp_s=4.30, height_m=5.0, attitude_rpy_rad=att)
    assert r4.valid is True
    assert np.all(np.isfinite(r4.vel_ned_mps))


def test_vo_velocity_sliding_window_attenuates_30hz_jitter() -> None:
    """Verify ~100 ms sliding window + EMA attenuates 30 Hz alternating step noise while preserving motion."""
    cfg = VPSConfig.from_yaml("config/pi4_imx296.yaml")
    vo = VisualOdometryEngine(camera_cfg=cfg.camera, vo_cfg=cfg.vo, height_cfg=cfg.height)
    dt = 1.0 / 30.0

    # Simulate true 1.0 m/s North drift corrupted by +-0.08 m alternating 1-frame step jitter (~4.8 m/s p-p)
    peak_out_e = 0.0
    v_n_samples = []
    prev_n, prev_e = 0.0, 0.0
    for k in range(25):
        t = 10.0 + (k + 1) * dt
        jitter_e = 0.08 if (k % 2 == 0) else -0.08
        pos_n = 1.0 * ((k + 1) * dt)
        pos_e = jitter_e
        vel = vo._compute_smoothed_vel_ned(
            t, pos_n, pos_e, dt, pos_n - prev_n, pos_e - prev_e, is_hover=False
        )
        prev_n, prev_e = pos_n, pos_e
        if k >= 5:
            v_n_samples.append(float(vel[0]))
            peak_out_e = max(peak_out_e, abs(float(vel[1])))

    # Raw 1-frame differentiation gives 0.16 / 0.033 = 4.8 m/s; smoothed window stays much smaller
    assert abs(float(np.median(v_n_samples)) - 1.0) < 0.05
    assert peak_out_e < 1.25


def test_vo_high_altitude_does_not_trip_false_speed_spike_reset() -> None:
    """At ~95m altitude, 2px single-frame jitter (~16 m/s) must not trigger false SPEED_SPIKE_RESET."""
    cfg = VPSConfig.from_yaml("config/pi4_imx296.yaml")
    vo = VisualOdometryEngine(camera_cfg=cfg.camera, vo_cfg=cfg.vo, height_cfg=cfg.height)
    intr = cfg.camera.scaled_intrinsics()
    tex = _build_ground_texture(120.0, 120.0, px_per_m=8.0)
    pos = np.array([0.0, 0.0, -95.0], dtype=np.float64)
    img0 = _render_nadir_view(tex, 8.0, pos, np.zeros(3), intr.fx, intr.fy, intr.cx, intr.cy, intr.width, intr.height)
    # 2 px horizontal image shift at 95m corresponds to ~0.51 m (~15.5 m/s over 33 ms)
    pos1 = np.array([0.52, 0.0, -95.0], dtype=np.float64)
    img1 = _render_nadir_view(tex, 8.0, pos1, np.zeros(3), intr.fx, intr.fy, intr.cx, intr.cy, intr.width, intr.height)

    r0 = vo.process_frame(img0, timestamp_s=1.0, height_m=95.0, attitude_rpy_rad=np.zeros(3), ignore_height_bounds=True)
    assert r0.height_valid is True
    r1 = vo.process_frame(img1, timestamp_s=1.033, height_m=95.0, attitude_rpy_rad=np.zeros(3), ignore_height_bounds=True)
    assert r1.valid is True
    assert not r1.status.startswith("SPEED_SPIKE_RESET")
    # Small hover sway (2 px) after 2.5s must retain same keyframe anchor rather than random-walking
    r2 = vo.process_frame(img1, timestamp_s=3.5, height_m=95.0, attitude_rpy_rad=np.zeros(3), ignore_height_bounds=True)
    assert r2.valid is True and r2.keyframe_reset is False



