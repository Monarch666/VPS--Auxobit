"""Downward monocular Visual Odometry via undistorted 3D ray-ground orthorectification.

Design notes:
- Uses ONLY FC-supplied height H (never estimates height from vision).
- Orthorectifies matched Shi-Tomasi + Pyr-LK points onto the horizontal NED
  ground plane via calibrated intrinsics (`K`, `dist_coeffs`) and FC attitude
  (`roll, pitch, yaw`), eliminating tilt foreshortening and radial climb bias.
- Keyframe-anchored integration avoids hover drift from frame-to-frame quantization.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import logging
import math
import time
from typing import Deque, Optional, Tuple

import cv2
import numpy as np

from vps.config import CameraConfig, HeightConfig, ScaledIntrinsics, VOConfig

logger = logging.getLogger("VPS.VO")


def euler_to_rot_wb(roll_rad: float, pitch_rad: float, yaw_rad: float) -> np.ndarray:
    """Compute Body-to-World(NED) rotation matrix (intrinsic Z-Y-X / yaw-pitch-roll)."""
    cr, sr = math.cos(roll_rad), math.sin(roll_rad)
    cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
    cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def _cam_to_body_matrix(yaw_mount_offset_deg: float = 0.0) -> np.ndarray:
    """3x3 matrix mapping camera frame to drone Body FRD frame."""
    base = np.array(
        [
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    if abs(yaw_mount_offset_deg) < 1e-6:
        return base
    th = math.radians(yaw_mount_offset_deg)
    c, s = math.cos(th), math.sin(th)
    rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ base


@dataclass(frozen=True)
class VOEstimate:
    """Output state of one Visual Odometry update step."""

    timestamp_s: float
    dt_s: float
    valid: bool
    height_valid: bool
    height_m: float
    vel_body_mps: np.ndarray  # (3,) [vx, vy, 0] FRD
    vel_ned_mps: np.ndarray   # (3,) [vn, ve, 0] NED
    pos_ned_m: np.ndarray     # (3,) [pn, pe, -H] raw integrated VO position
    num_features: int
    num_inliers: int
    inlier_ratio: float
    median_flow_px: float
    confidence: float
    keyframe_reset: bool
    status: str
    vo_ms: float = 0.0
    detect_ms: float = 0.0
    lk_ms: float = 0.0
    proj_ms: float = 0.0
    load_level: int = 0
    active_scale: float = 1.0
    vel_timestamp_s: float = 0.0
    baseline_dt_s: float = 0.0
    vel_std_mps: float = 0.25
    pos_growth_m: float = 0.0
    snr: float = 5.0
    pixel_noise_px: float = 0.5
    rot_corr: float = 0.0
    time_offset_ms: float = 0.0
    kf_age_s: float = 0.0
    kf_dist_m: float = 0.0
    pos_std_m: float = 0.50
    reg_inliers: int = 0
    hold_error_cm: float = 0.0
    vel_lag_ms: float = 0.0


class _PosVelKalman2D:
    """Decoupled 2D North/East constant-velocity Kalman filter with step-jump clamping."""

    def __init__(self, q_accel_mps2: float = 3.2) -> None:
        self.q_accel2 = float(q_accel_mps2) ** 2
        self.initialized = False
        self.p = np.zeros(2, dtype=np.float64)
        self.v = np.zeros(2, dtype=np.float64)
        # Shared 2x2 covariance for [pos, vel] per axis
        self.cov = np.diag([0.05, 0.25]).astype(np.float64)

    def reset(self, pos_ne: Optional[np.ndarray] = None) -> None:
        self.initialized = pos_ne is not None
        self.p = np.array(pos_ne[:2], dtype=np.float64) if pos_ne is not None else np.zeros(2, dtype=np.float64)
        self.v = np.zeros(2, dtype=np.float64)
        self.cov = np.diag([0.05, 0.25]).astype(np.float64)

    def step(
        self,
        dt_s: float,
        z_pos_ne: np.ndarray,
        sigma_pos_m: float,
        z_vel_ne: np.ndarray,
        sigma_vel_mps: float,
        is_hover: bool = False,
        max_frame_step_m: float = 0.19,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Predict and fuse position + baseline velocity; clamp unphysical per-frame jumps."""
        zp = np.asarray(z_pos_ne[:2], dtype=np.float64)
        zv = np.asarray(z_vel_ne[:2], dtype=np.float64)
        if not self.initialized:
            self.initialized = True
            self.p = zp.copy()
            self.v = zv.copy()
            return self.p.copy(), self.v.copy()

        dt = float(np.clip(dt_s, 1e-3, 0.5))
        prev_p = self.p.copy()

        # 1. Predict
        p_pred = self.p + self.v * dt
        v_pred = self.v
        F = np.array([[1.0, dt], [0.0, 1.0]], dtype=np.float64)
        Q = self.q_accel2 * np.array(
            [[0.25 * dt ** 4, 0.5 * dt ** 3], [0.5 * dt ** 3, dt ** 2]],
            dtype=np.float64,
        )
        cov = F @ self.cov @ F.T + Q

        # 2. Position update (with innovation gate so raw ray spikes don't yank position)
        rp = float(max(0.02, sigma_pos_m)) ** 2
        sp = float(cov[0, 0] + rp)
        innov_p = zp - p_pred
        innov_norm = float(np.linalg.norm(innov_p))
        gate_m = max(0.35, 3.0 * math.sqrt(sp))
        if innov_norm > gate_m:
            innov_p = innov_p * (gate_m / innov_norm)
            rp_eff = rp * 4.0
        else:
            rp_eff = rp
        s_p = float(cov[0, 0] + rp_eff)
        kp = cov[:, 0] / max(1e-9, s_p)
        p_upd = p_pred + kp[0] * innov_p
        v_upd = v_pred + kp[1] * innov_p
        cov = cov - np.outer(kp, cov[0, :])

        # 3. Velocity update
        rv = float(max(0.03, sigma_vel_mps)) ** 2
        s_v = float(cov[1, 1] + rv)
        kv = cov[:, 1] / max(1e-9, s_v)
        innov_v = zv - v_upd
        p_upd = p_upd + kv[0] * innov_v
        v_upd = v_upd + kv[1] * innov_v
        cov = cov - np.outer(kv, cov[1, :])

        # Enforce hard per-frame jump ceiling at high rate (~30 Hz), while preserving genuine fast motion at low rate
        dp = p_upd - prev_p
        step_m = float(np.linalg.norm(dp))
        v_spd = float(np.linalg.norm(v_upd))
        if v_spd <= 6.0 and dt <= 0.06:
            cap_m = float(max_frame_step_m)
        else:
            cap_m = max(
                float(max_frame_step_m),
                min(25.0 * dt + 0.06, v_spd * 1.25 * dt + 0.06),
            )
        if is_hover:
            cap_m = min(cap_m, 0.06)
            v_upd = v_upd * 0.25
        if step_m > cap_m and step_m > 1e-9:
            p_upd = prev_p + dp * (cap_m / step_m)

        self.p = p_upd
        self.v = v_upd
        self.cov = 0.5 * (cov + cov.T)
        return self.p.copy(), self.v.copy()


class _OnlineTimeOffsetEstimator:
    """Estimates camera-to-IMU latency offset online from high-pass optical vs gyro rates."""

    def __init__(self, max_offset_s: float = 0.060) -> None:
        self.max_offset_s = float(max_offset_s)
        self.offset_s: float = 0.0
        self._buf: Deque[Tuple[float, float, float, float, float]] = deque(maxlen=180)
        self._last_update_s: float = -1e9

    def reset(self) -> None:
        self.offset_s = 0.0
        self._buf.clear()
        self._last_update_s = -1e9

    def update(
        self,
        t_s: float,
        vel_body_x: float,
        vel_body_y: float,
        height_m: float,
        gyro_rad_s: Optional[np.ndarray],
    ) -> float:
        if gyro_rad_s is None or len(gyro_rad_s) < 2 or height_m < 1.0:
            return self.offset_s
        gx, gy = float(gyro_rad_s[0]), float(gyro_rad_s[1])
        if not (math.isfinite(gx) and math.isfinite(gy)):
            return self.offset_s
        # Apparent residual angular rate in body axes (vel_body_x ~ -H*q, vel_body_y ~ +H*p)
        ax_res = -float(vel_body_x) / max(1.0, float(height_m))
        ay_res = float(vel_body_y) / max(1.0, float(height_m))
        self._buf.append((float(t_s), ax_res, ay_res, gy, gx))

        if len(self._buf) < 45 or (t_s - self._last_update_s) < 0.5:
            return self.offset_s
        self._last_update_s = float(t_s)

        arr = np.asarray(self._buf, dtype=np.float64)
        ts = arr[:, 0]
        # Only estimate when sufficient roll/pitch excitation exists
        if float(np.std(arr[:, 3])) < 0.04 and float(np.std(arr[:, 4])) < 0.04:
            return self.offset_s

        # High-pass remove slow linear motion trend (>0.5s mean)
        rx = arr[:, 1] - float(np.mean(arr[:, 1]))
        ry = arr[:, 2] - float(np.mean(arr[:, 2]))
        gq = arr[:, 3] - float(np.mean(arr[:, 3]))
        gp = arr[:, 4] - float(np.mean(arr[:, 4]))

        # Lagged cross-correlation between residual normalized flow and angular rate/accel
        # picks out residual timing skew between camera frames and FC IMU attitude
        best_lag = 0.0
        best_score = 1e18
        lags = np.linspace(-self.max_offset_s, self.max_offset_s, 33)
        dt_arr = np.maximum(1e-3, np.diff(ts, prepend=ts[0] - 0.033))
        dgq = np.gradient(gq, ts)
        dgp = np.gradient(gp, ts)
        for lag in lags:
            gq_s = np.interp(ts + lag, ts, gq)
            gp_s = np.interp(ts + lag, ts, gp)
            dgq_s = np.interp(ts + lag, ts, dgq)
            dgp_s = np.interp(ts + lag, ts, dgp)
            res_x = rx - float(lag) * dgq_s - 0.02 * gq_s
            res_y = ry - float(lag) * dgp_s - 0.02 * gp_s
            c_q = abs(float(np.corrcoef(res_x, gq_s)[0, 1])) if (np.std(res_x) > 1e-5 and np.std(gq_s) > 1e-5) else 0.0
            c_p = abs(float(np.corrcoef(res_y, gp_s)[0, 1])) if (np.std(res_y) > 1e-5 and np.std(gp_s) > 1e-5) else 0.0
            score = (c_q + c_p) + 0.05 * float(np.mean(res_x ** 2 + res_y ** 2)) + 0.01 * float(lag ** 2)
            if score < best_score:
                best_score = score
                best_lag = float(lag)

        self.offset_s = float(np.clip(0.85 * self.offset_s + 0.15 * best_lag, -self.max_offset_s, self.max_offset_s))
        return self.offset_s


class VisualOdometryEngine:
    """Keyframe-anchored downward optical-flow VO with sparse 3D ray orthorectification."""

    def __init__(
        self,
        camera_cfg: Optional[CameraConfig] = None,
        vo_cfg: Optional[VOConfig] = None,
        height_cfg: Optional[HeightConfig] = None,
        intrinsics_override: Optional[ScaledIntrinsics] = None,
    ) -> None:
        self.cam_cfg = camera_cfg if camera_cfg is not None else CameraConfig()
        self.vo_cfg = vo_cfg if vo_cfg is not None else VOConfig()
        self.height_cfg = height_cfg if height_cfg is not None else HeightConfig()
        self.intr = (
            intrinsics_override
            if intrinsics_override is not None
            else self.cam_cfg.scaled_intrinsics()
        )

        opt_f = float(getattr(self.vo_cfg, "optical_focal_scale", 1.0))
        self._opt_f = opt_f
        self._K = np.array(
            [
                [self.intr.fx * opt_f, 0.0, self.intr.cx],
                [0.0, self.intr.fy * opt_f, self.intr.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        self._dist = np.array(self.intr.dist_coeffs, dtype=np.float64)
        self._R_c2b = _cam_to_body_matrix(self.cam_cfg.yaw_mount_offset_deg)

        self._lk_params = dict(
            winSize=(self.vo_cfg.lk_win_size, self.vo_cfg.lk_win_size),
            maxLevel=self.vo_cfg.lk_max_level,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 25, 0.03),
        )

        # Keyframe anchor state
        self._kf_gray: Optional[np.ndarray] = None
        self._kf_pts: Optional[np.ndarray] = None
        self._kf_att_rpy: Optional[np.ndarray] = None
        self._kf_h_m: float = 0.0
        self._kf_t_s: float = 0.0
        self._kf_pos_ned: np.ndarray = np.zeros(3, dtype=np.float64)

        # Previous step state for velocity calculation
        self._prev_gray: Optional[np.ndarray] = None
        self._prev_t_s: float = 0.0
        self._prev_pos_ned: np.ndarray = np.zeros(3, dtype=np.float64)
        self._pos_ned: np.ndarray = np.zeros(3, dtype=np.float64)
        self._last_vel_ned: np.ndarray = np.zeros(3, dtype=np.float64)
        self._pos_history: Deque[Tuple[float, float, float]] = deque(maxlen=120)
        self._vel_ema_ned: np.ndarray = np.zeros(3, dtype=np.float64)
        self._kalman = _PosVelKalman2D()
        self._time_sync_est = _OnlineTimeOffsetEstimator()
        self._rot_hist: Deque[Tuple[float, float, float, float]] = deque(maxlen=90)
        self._rot_corr: float = 0.0
        self._sigma_px: float = 0.45
        self._kf_dist_m: float = 0.0
        self._frame_counter: int = 0
        self._ever_had_finite_height: bool = False
        self._max_valid_speed_mps: float = 25.0
        # Adaptive vibration/CPU load-shedding state (0=full, 1=reduced features, 2=downscaled+reduced)
        self._load_level: int = 0
        self._active_scale: float = 1.0
        self._ema_vo_ms: float = 0.0
        self._vo_budget_ms: float = max(12.0, 700.0 / max(10.0, float(self.cam_cfg.fps)))
        self._last_level_change_s: float = -1e9
        self._last_stage_ms: dict[str, float] = {"vo_ms": 0.0, "detect_ms": 0.0, "lk_ms": 0.0, "proj_ms": 0.0}

    @property
    def time_offset_s(self) -> float:
        """Current camera-to-IMU time offset in seconds (fixed calibrated default)."""
        if bool(getattr(self.vo_cfg, "use_online_time_offset", False)):
            return float(self._time_sync_est.offset_s)
        return float(getattr(self.vo_cfg, "fixed_time_offset_ms", 0.0)) * 1e-3

    @property
    def time_offset_ms(self) -> float:
        """Current camera-to-IMU time offset in milliseconds."""
        return float(self.time_offset_s * 1000.0)

    def reset(self, initial_pos_ned_m: Optional[np.ndarray] = None) -> None:
        """Reset integrated trajectory and force a fresh keyframe on next frame."""
        p0 = (
            np.array(initial_pos_ned_m, dtype=np.float64).reshape(3)
            if initial_pos_ned_m is not None
            else np.zeros(3, dtype=np.float64)
        )
        self._kf_gray = None
        self._kf_pts = None
        self._kf_att_rpy = None
        self._kf_h_m = 0.0
        self._kf_t_s = 0.0
        self._kf_pos_ned = p0.copy()
        self._prev_gray = None
        self._prev_t_s = 0.0
        self._prev_pos_ned = p0.copy()
        self._pos_ned = p0.copy()
        self._last_vel_ned = np.zeros(3, dtype=np.float64)
        self._pos_history.clear()
        self._vel_ema_ned = np.zeros(3, dtype=np.float64)
        self._kalman.reset(p0)
        self._time_sync_est.reset()
        self._rot_hist.clear()
        self._rot_corr = 0.0
        self._sigma_px = 0.45
        self._kf_dist_m = 0.0
        self._ever_had_finite_height = False
        self._load_level = 0
        self._active_scale = 1.0
        self._ema_vo_ms = 0.0
        self._last_level_change_s = -1e9

    def _active_budget_params(self, img_w: int, img_h: int) -> Tuple[float, int, dict, int]:
        """Return `(scale, max_features, lk_params, min_dist_px)` for current adaptive load level."""
        if self._load_level <= 0:
            scale = 1.0
            max_feat = int(self.vo_cfg.max_features)
            lk_lvl = int(self.vo_cfg.lk_max_level)
        elif self._load_level == 1:
            scale = 1.0
            max_feat = max(40, int(round(self.vo_cfg.max_features * 0.55)))
            lk_lvl = min(int(self.vo_cfg.lk_max_level), 2)
        else:
            scale = 0.5 if (img_w >= 400 and img_h >= 300) else 1.0
            max_feat = max(35, int(round(self.vo_cfg.max_features * 0.40)))
            lk_lvl = min(int(self.vo_cfg.lk_max_level), 2)

        win_sz = int(self.vo_cfg.lk_win_size)
        if scale < 1.0:
            win_sz = max(9, int(round(win_sz * 0.75)) | 1)
        lk_params = dict(
            winSize=(win_sz, win_sz),
            maxLevel=lk_lvl,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 25, 0.03),
        )
        min_dist = max(6, int(round(self.vo_cfg.shi_tomasi_min_dist_px * scale)))
        return scale, max_feat, lk_params, min_dist

    def _prepare_work_image(self, y_plane: np.ndarray, scale: float) -> np.ndarray:
        if scale >= 0.99:
            return y_plane
        h, w = y_plane.shape[:2]
        nw = max(160, int(round(w * scale)))
        nh = max(120, int(round(h * scale)))
        return cv2.resize(y_plane, (nw, nh), interpolation=cv2.INTER_AREA)

    def _update_load_shedding(self, t_s: float, vo_ms: float) -> bool:
        """Adjust `_load_level` using EMA VO latency with hysteresis; return True if level changed."""
        self._ema_vo_ms = float(vo_ms) if self._ema_vo_ms <= 0.0 else (0.75 * self._ema_vo_ms + 0.25 * float(vo_ms))
        if self._last_level_change_s < 0.0:
            self._last_level_change_s = t_s
            return False
        if (t_s - self._last_level_change_s) < 1.5:
            return False
        if self._ema_vo_ms > self._vo_budget_ms and self._load_level < 2:
            self._load_level += 1
            self._last_level_change_s = t_s
            logger.warning(
                "VO adaptive load shed UP -> level=%d (ema_vo=%.1fms > budget=%.1fms)",
                self._load_level,
                self._ema_vo_ms,
                self._vo_budget_ms,
            )
            return True
        if (
            self._load_level > 0
            and self._ema_vo_ms < (0.55 * self._vo_budget_ms)
            and (t_s - self._last_level_change_s) >= 5.0
        ):
            self._load_level -= 1
            self._last_level_change_s = t_s
            logger.info(
                "VO adaptive load recover DOWN -> level=%d (ema_vo=%.1fms)",
                self._load_level,
                self._ema_vo_ms,
            )
            return True
        return False

    def _detect_features(
        self,
        gray: np.ndarray,
        max_features: Optional[int] = None,
        min_distance: Optional[int] = None,
    ) -> Optional[np.ndarray]:
        wf = float(getattr(self.vo_cfg, "mask_tl_w_frac", 0.0))
        hf = float(getattr(self.vo_cfg, "mask_tl_h_frac", 0.0))
        feat_mask: Optional[np.ndarray] = None
        if wf > 0.0 and hf > 0.0:
            h_img, w_img = gray.shape[:2]
            mw = int(round(w_img * wf))
            mh = int(round(h_img * hf))
            if mw > 0 and mh > 0:
                feat_mask = np.full((h_img, w_img), 255, dtype=np.uint8)
                feat_mask[:mh, :mw] = 0
        return cv2.goodFeaturesToTrack(
            gray,
            maxCorners=int(self.vo_cfg.max_features if max_features is None else max_features),
            qualityLevel=self.vo_cfg.shi_tomasi_quality,
            minDistance=int(self.vo_cfg.shi_tomasi_min_dist_px if min_distance is None else min_distance),
            mask=feat_mask,
        )

    def _project_pixels_to_ground_ned(
        self,
        pts_px: np.ndarray,
        att_rpy: np.ndarray,
        height_m: float,
        scale: float = 1.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Project undistorted pixel rays onto flat Z_ned=0 ground relative to camera nadir."""
        K_use = self._K
        if scale < 0.99:
            K_use = np.array(
                [
                    [self.intr.fx * self._opt_f * scale, 0.0, self.intr.cx * scale],
                    [0.0, self.intr.fy * self._opt_f * scale, self.intr.cy * scale],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
        norm_xy = cv2.undistortPoints(
            pts_px.reshape(-1, 1, 2).astype(np.float64),
            K_use,
            self._dist,
        ).reshape(-1, 2)
        rays_cam = np.column_stack([norm_xy, np.ones(len(norm_xy), dtype=np.float64)])
        R_wc = euler_to_rot_wb(float(att_rpy[0]), float(att_rpy[1]), float(att_rpy[2])) @ self._R_c2b
        rays_ned = (R_wc @ rays_cam.T).T
        down = rays_ned[:, 2]
        valid = down > 0.15
        h_proj = float(height_m) * float(getattr(self.vo_cfg, "optical_height_scale", 1.0))
        gnd_scale = h_proj / np.maximum(0.15, down)
        ground_ne = np.column_stack([rays_ned[:, 0] * gnd_scale, rays_ned[:, 1] * gnd_scale])
        return ground_ne, valid

    def _consensus_ground_translation(
        self,
        d_ne: np.ndarray,
        height_m: float,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """Reject outlier motion vectors in metric ground space via median + MAD gating."""
        tol_m = max(
            0.05,
            self.vo_cfg.ransac_reproj_thresh_px * (float(height_m) / self.intr.f_eff_px),
        )
        center = np.median(d_ne, axis=0)
        dist = np.linalg.norm(d_ne - center, axis=1)
        mad = float(np.median(dist))
        gate = max(tol_m, 2.5 * mad)
        inliers = dist <= gate

        if np.sum(inliers) >= self.vo_cfg.min_inliers:
            # Refine center on first-pass inliers to eliminate skewed-outlier pull
            center = np.median(d_ne[inliers], axis=0)
            dist = np.linalg.norm(d_ne - center, axis=1)
            mad = float(np.median(dist[inliers]))
            gate = max(tol_m, 2.5 * mad)
            inliers = dist <= gate

        if np.sum(inliers) >= 4:
            center = np.median(d_ne[inliers], axis=0)
        return center, inliers, mad

    def _invalid_estimate(
        self,
        timestamp_s: float,
        dt_s: float,
        height_valid: bool,
        height_m: float,
        status: str,
        num_features: int = 0,
        keyframe_reset: bool = False,
        vo_ms: float = 0.0,
        detect_ms: float = 0.0,
        lk_ms: float = 0.0,
        proj_ms: float = 0.0,
    ) -> VOEstimate:
        return VOEstimate(
            timestamp_s=float(timestamp_s),
            dt_s=float(dt_s),
            valid=False,
            height_valid=bool(height_valid),
            height_m=float(height_m) if np.isfinite(height_m) else 0.0,
            vel_body_mps=np.zeros(3, dtype=np.float64),
            vel_ned_mps=np.zeros(3, dtype=np.float64),
            pos_ned_m=self._pos_ned.copy(),
            num_features=int(num_features),
            num_inliers=0,
            inlier_ratio=0.0,
            median_flow_px=0.0,
            confidence=0.0,
            keyframe_reset=bool(keyframe_reset),
            status=status,
            vo_ms=float(vo_ms),
            detect_ms=float(detect_ms),
            lk_ms=float(lk_ms),
            proj_ms=float(proj_ms),
            load_level=int(self._load_level),
            active_scale=float(self._active_scale),
            vel_timestamp_s=float(timestamp_s),
            baseline_dt_s=float(dt_s),
            vel_std_mps=5.0,
            pos_growth_m=0.0,
            snr=0.0,
            pixel_noise_px=float(self._sigma_px),
            rot_corr=float(self._rot_corr),
            time_offset_ms=float(self.time_offset_ms),
        )

    def _set_keyframe(
        self,
        gray: np.ndarray,
        pts: Optional[np.ndarray],
        att_rpy: np.ndarray,
        height_m: float,
        timestamp_s: float,
        pos_ned: np.ndarray,
        preserve_vel_history: bool = False,
    ) -> None:
        self._kf_gray = gray.copy()
        self._kf_pts = pts if (pts is not None and len(pts) > 0) else self._detect_features(gray)
        self._kf_att_rpy = att_rpy.copy()
        self._kf_h_m = float(height_m)
        self._kf_t_s = float(timestamp_s)
        self._kf_pos_ned = pos_ned.copy()
        self._kf_dist_m = 0.0
        if not preserve_vel_history:
            self._pos_history.clear()
            self._vel_ema_ned = np.zeros(3, dtype=np.float64)

    def _compute_adaptive_vel_ned(
        self,
        t_s: float,
        pos_n: float,
        pos_e: float,
        dt_prev: float,
        step_dn: float,
        step_de: float,
        is_hover: bool,
        height_m: float = 15.0,
    ) -> Tuple[np.ndarray, float, float, float, float]:
        """Compute altitude-adaptive baseline velocity timestamped at baseline midpoint.

        Returns `(vel_ned, vel_timestamp_s, baseline_dt_s, vel_std_mps, disp_px)`.
        """
        self._pos_history.append((t_s, pos_n, pos_e))
        h_eff = max(1.0, float(height_m))
        px_per_m = float(self.intr.f_eff_px) / h_eff
        sigma_px = max(0.25, float(self._sigma_px))

        if is_hover:
            self._vel_ema_ned = np.zeros(3, dtype=np.float64)
            # In static hover, effective baseline spans recent stable history up to altitude cap
            max_base_s = float(np.clip(0.15 + 0.025 * h_eff, 0.30, 1.80))
            base_ref = self._pos_history[0]
            for item in self._pos_history:
                if (t_s - item[0]) <= max_base_s:
                    base_ref = item
                    break
            dt_hov = max(dt_prev, t_s - base_ref[0], 1e-3)
            vel_std = float(np.clip(sigma_px * h_eff / (self.intr.f_eff_px * dt_hov), 0.02, 5.0))
            t_mid = 0.5 * (base_ref[0] + t_s)
            return np.zeros(3, dtype=np.float64), t_mid, dt_hov, vel_std, 0.0

        # 1. Short-baseline estimate (~65-110 ms or 1 frame fallback) for fast maneuvers
        short_ref: Optional[Tuple[float, float, float]] = None
        best_s_err = 1e9
        for item in self._pos_history:
            dt_w = t_s - item[0]
            if 0.04 <= dt_w <= 0.16:
                err = abs(dt_w - 0.085)
                if err < best_s_err:
                    best_s_err = err
                    short_ref = item

        if short_ref is not None:
            dt_short = max(1e-3, t_s - short_ref[0])
            v_short = np.array([(pos_n - short_ref[1]) / dt_short, (pos_e - short_ref[2]) / dt_short], dtype=np.float64)
            t_mid_short = 0.5 * (short_ref[0] + t_s)
            disp_short_px = float(np.hypot(pos_n - short_ref[1], pos_e - short_ref[2])) * px_per_m
        else:
            dt_short = max(1e-3, dt_prev)
            v_short = np.array([step_dn / dt_short, step_de / dt_short], dtype=np.float64)
            t_mid_short = t_s - 0.5 * dt_short
            disp_short_px = float(np.hypot(step_dn, step_de)) * px_per_m
        sigma_v_short = max(0.03, sigma_px / max(1e-3, px_per_m * dt_short))

        # 2. Altitude-adaptive long baseline targeting >= ~9 px displacement (up to altitude cap)
        target_disp_px = 9.0
        max_base_s = float(np.clip(0.15 + 0.025 * h_eff, 0.30, 1.80))
        long_ref: Optional[Tuple[float, float, float]] = None
        fallback_ref: Optional[Tuple[float, float, float]] = None
        for item in reversed(self._pos_history):
            dt_w = t_s - item[0]
            if dt_w > max_base_s:
                break
            if dt_w >= dt_short:
                fallback_ref = item
                disp_px_cand = float(np.hypot(pos_n - item[1], pos_e - item[2])) * px_per_m
                if disp_px_cand >= target_disp_px:
                    long_ref = item
                    break
        if long_ref is None:
            long_ref = fallback_ref

        if long_ref is not None:
            dt_long = max(1e-3, t_s - long_ref[0])
            v_long = np.array([(pos_n - long_ref[1]) / dt_long, (pos_e - long_ref[2]) / dt_long], dtype=np.float64)
            t_mid_long = 0.5 * (long_ref[0] + t_s)
            disp_long_px = float(np.hypot(pos_n - long_ref[1], pos_e - long_ref[2])) * px_per_m
        else:
            dt_long = dt_short
            v_long = v_short
            t_mid_long = t_mid_short
            disp_long_px = disp_short_px
        sigma_v_long = max(0.03, sigma_px / max(1e-3, px_per_m * dt_long))

        # 3. Blend short + long by inverse-variance confidence, boosting short during real accelerations
        inv_s = 1.0 / (sigma_v_short ** 2 + 1e-6)
        inv_l = 1.0 / (sigma_v_long ** 2 + 1e-6)
        w_short = inv_s / (inv_s + inv_l)
        innov_ms = float(np.linalg.norm(v_short - v_long))
        if disp_short_px >= 6.0 and innov_ms > max(0.40, 2.0 * sigma_v_short):
            w_short = max(w_short, 0.78)

        vel_2d = w_short * v_short + (1.0 - w_short) * v_long
        t_mid = w_short * t_mid_short + (1.0 - w_short) * t_mid_long
        eff_dt = w_short * dt_short + (1.0 - w_short) * dt_long
        eff_disp_px = max(disp_short_px, disp_long_px)
        vel_std = float(np.clip(sigma_px / max(1e-3, px_per_m * eff_dt), 0.03, 10.0))

        vel_3d = np.array([float(vel_2d[0]), float(vel_2d[1]), 0.0], dtype=np.float64)
        self._vel_ema_ned = vel_3d.copy()
        return vel_3d, t_mid, eff_dt, vel_std, eff_disp_px

    def _compute_smoothed_vel_ned(
        self,
        t_s: float,
        pos_n: float,
        pos_e: float,
        dt_prev: float,
        step_dn: float,
        step_de: float,
        is_hover: bool,
        height_m: float = 15.0,
    ) -> np.ndarray:
        """Backward-compatible wrapper returning 3D NED velocity from adaptive baseline."""
        vel, _, _, _, _ = self._compute_adaptive_vel_ned(
            t_s, pos_n, pos_e, dt_prev, step_dn, step_de, is_hover, height_m=height_m
        )
        return vel

    def process_frame(
        self,
        y_plane: np.ndarray,
        timestamp_s: float,
        height_m: Optional[float],
        attitude_rpy_rad: np.ndarray,
        gyro_rad_s: Optional[np.ndarray] = None,
        ignore_height_bounds: bool = False,
    ) -> VOEstimate:
        """Track Y-plane frame against keyframe and update metric VO state."""
        if y_plane.ndim != 2 or y_plane.dtype != np.uint8:
            raise ValueError("y_plane must be a 2D uint8 grayscale image")

        t_vo0 = time.perf_counter()
        detect_ms = 0.0
        lk_ms = 0.0
        proj_ms = 0.0
        t_s = float(timestamp_s)
        att = np.asarray(attitude_rpy_rad, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(att)):
            return self._invalid_estimate(t_s, 0.0, False, 0.0, "INVALID_ATTITUDE")

        img_h, img_w = y_plane.shape[:2]
        active_scale, active_max_feat, active_lk_params, active_min_dist = self._active_budget_params(img_w, img_h)
        scale_changed = abs(active_scale - self._active_scale) > 1e-4
        self._active_scale = active_scale
        work_img = self._prepare_work_image(y_plane, active_scale)

        raw_h_valid = height_m is not None and np.isfinite(float(height_m))
        dt_prev = (t_s - self._prev_t_s) if self._prev_t_s > 0.0 else 0.0
        if raw_h_valid:
            self._ever_had_finite_height = True

        if ignore_height_bounds:
            if not raw_h_valid and self._ever_had_finite_height:
                # Never fabricate fake 1.0m scale after FC height drops out mid-flight
                if self._kf_gray is not None:
                    self._set_keyframe(work_img, None, att, max(0.3, self._kf_h_m), t_s, self._pos_ned)
                self._prev_gray = work_img.copy()
                self._prev_t_s = t_s
                return self._invalid_estimate(
                    t_s, dt_prev, False, 0.0, "HEIGHT_LOST_RESET", keyframe_reset=True,
                    vo_ms=(time.perf_counter() - t_vo0) * 1000.0,
                )
            h_ok = True
            h_val = max(0.3, float(height_m)) if raw_h_valid else 1.0
        else:
            h_ok = (
                raw_h_valid
                and self.height_cfg.min_height_m <= float(height_m) <= self.height_cfg.max_height_m
            )
            h_val = float(height_m) if raw_h_valid else 0.0

        if self._kf_gray is None or self._kf_att_rpy is None or scale_changed:
            td0 = time.perf_counter()
            pts0 = self._detect_features(work_img, max_features=active_max_feat, min_distance=active_min_dist)
            detect_ms = (time.perf_counter() - td0) * 1000.0
            n0 = int(len(pts0)) if pts0 is not None else 0
            if h_ok:
                self._pos_ned[2] = -h_val
            self._set_keyframe(work_img, pts0, att, h_val, t_s, self._pos_ned)
            self._prev_gray = work_img.copy()
            self._prev_t_s = t_s
            self._prev_pos_ned = self._pos_ned.copy()
            vo_ms = (time.perf_counter() - t_vo0) * 1000.0
            self._update_load_shedding(t_s, vo_ms)
            return VOEstimate(
                timestamp_s=t_s,
                dt_s=0.0,
                valid=bool(h_ok and n0 >= self.vo_cfg.min_inliers),
                height_valid=bool(h_ok),
                height_m=h_val,
                vel_body_mps=np.zeros(3, dtype=np.float64),
                vel_ned_mps=np.zeros(3, dtype=np.float64),
                pos_ned_m=self._pos_ned.copy(),
                num_features=n0,
                num_inliers=n0,
                inlier_ratio=1.0 if n0 > 0 else 0.0,
                median_flow_px=0.0,
                confidence=0.6 if (h_ok and n0 >= self.vo_cfg.min_inliers) else 0.0,
                keyframe_reset=True,
                status="SCALE_SWITCH_RESET" if scale_changed else ("KEYFRAME_INIT" if h_ok else "HEIGHT_OUT_OF_RANGE"),
                vo_ms=vo_ms,
                detect_ms=detect_ms,
                load_level=int(self._load_level),
                active_scale=float(self._active_scale),
                time_offset_ms=float(self.time_offset_ms),
                reg_inliers=int(n0),
            )

        self._frame_counter += 1
        if dt_prev <= 1e-4:
            return self._invalid_estimate(t_s, dt_prev, h_ok, h_val, "NON_MONOTONIC_DT")

        if not h_ok:
            if dt_prev > 0.5:
                self._set_keyframe(work_img, None, att, h_val, t_s, self._pos_ned)
            self._prev_gray = work_img.copy()
            self._prev_t_s = t_s
            return self._invalid_estimate(
                t_s, dt_prev, False, h_val, "HEIGHT_OUT_OF_RANGE",
                vo_ms=(time.perf_counter() - t_vo0) * 1000.0,
            )

        # Refresh keyframe height if previous init happened before valid height
        if not ignore_height_bounds and self._kf_h_m < self.height_cfg.min_height_m:
            pts_new = self._detect_features(work_img, max_features=active_max_feat, min_distance=active_min_dist)
            self._set_keyframe(work_img, pts_new, att, h_val, t_s, self._pos_ned)
            self._prev_gray = work_img.copy()
            self._prev_t_s = t_s
            self._prev_pos_ned = self._pos_ned.copy()
            return self._invalid_estimate(
                t_s, dt_prev, True, h_val, "HEIGHT_RECOVERY_RESET", keyframe_reset=True,
                vo_ms=(time.perf_counter() - t_vo0) * 1000.0,
            )

        # Guard against single-step height discontinuities corrupting ray projection
        if (
            dt_prev > 0.0
            and dt_prev < 0.5
            and self._kf_h_m > 0.0
            and abs(h_val - self._kf_h_m) > max(2.5, 0.6 * max(h_val, self._kf_h_m))
        ):
            pts_new = self._detect_features(work_img, max_features=active_max_feat, min_distance=active_min_dist)
            self._set_keyframe(work_img, pts_new, att, h_val, t_s, self._pos_ned)
            self._prev_gray = work_img.copy()
            self._prev_t_s = t_s
            self._prev_pos_ned = self._pos_ned.copy()
            return self._invalid_estimate(
                t_s, dt_prev, True, h_val, "HEIGHT_JUMP_RESET", keyframe_reset=True,
                vo_ms=(time.perf_counter() - t_vo0) * 1000.0,
            )

        # 1. Track keyframe points -> current frame with forward-backward LK check
        kf_pts = self._kf_pts
        n_kf = int(len(kf_pts)) if kf_pts is not None else 0
        if kf_pts is None or n_kf < self.vo_cfg.min_inliers:
            td0 = time.perf_counter()
            pts_new = self._detect_features(work_img, max_features=active_max_feat, min_distance=active_min_dist)
            detect_ms = (time.perf_counter() - td0) * 1000.0
            self._set_keyframe(work_img, pts_new, att, h_val, t_s, self._pos_ned)
            self._prev_gray = work_img.copy()
            self._prev_t_s = t_s
            self._prev_pos_ned = self._pos_ned.copy()
            return self._invalid_estimate(
                t_s, dt_prev, True, h_val, "LOW_FEATURES_RESET", num_features=n_kf, keyframe_reset=True,
                vo_ms=(time.perf_counter() - t_vo0) * 1000.0, detect_ms=detect_ms,
            )

        tlk0 = time.perf_counter()
        p1, st_fwd, _ = cv2.calcOpticalFlowPyrLK(self._kf_gray, work_img, kf_pts, None, **active_lk_params)
        p0r, st_bwd, _ = cv2.calcOpticalFlowPyrLK(work_img, self._kf_gray, p1, None, **active_lk_params)
        lk_ms = (time.perf_counter() - tlk0) * 1000.0
        if p1 is None or p0r is None or st_fwd is None or st_bwd is None:
            td0 = time.perf_counter()
            pts_new = self._detect_features(work_img, max_features=active_max_feat, min_distance=active_min_dist)
            detect_ms += (time.perf_counter() - td0) * 1000.0
            self._set_keyframe(work_img, pts_new, att, h_val, t_s, self._pos_ned)
            self._prev_gray = work_img.copy()
            self._prev_t_s = t_s
            self._prev_pos_ned = self._pos_ned.copy()
            return self._invalid_estimate(
                t_s, dt_prev, True, h_val, "LK_FAILED_RESET", num_features=n_kf, keyframe_reset=True,
                vo_ms=(time.perf_counter() - t_vo0) * 1000.0, detect_ms=detect_ms, lk_ms=lk_ms,
            )

        fb_err = np.linalg.norm((kf_pts - p0r).reshape(-1, 2), axis=1)
        fb_ok = (st_fwd.ravel() == 1) & (st_bwd.ravel() == 1) & (fb_err <= self.vo_cfg.fb_max_error_px)
        p0_fb = kf_pts.reshape(-1, 2)[fb_ok].astype(np.float64)
        p1_fb = p1.reshape(-1, 2)[fb_ok].astype(np.float64)

        if len(p0_fb) < self.vo_cfg.min_inliers:
            td0 = time.perf_counter()
            pts_new = self._detect_features(work_img, max_features=active_max_feat, min_distance=active_min_dist)
            detect_ms += (time.perf_counter() - td0) * 1000.0
            self._set_keyframe(work_img, pts_new, att, h_val, t_s, self._pos_ned)
            self._prev_gray = work_img.copy()
            self._prev_t_s = t_s
            self._prev_pos_ned = self._pos_ned.copy()
            vo_ms = (time.perf_counter() - t_vo0) * 1000.0
            self._update_load_shedding(t_s, vo_ms)
            return self._invalid_estimate(
                t_s,
                dt_prev,
                True,
                h_val,
                f"LOW_FB_INLIERS({len(p0_fb)})",
                num_features=n_kf,
                keyframe_reset=True,
                vo_ms=vo_ms,
                detect_ms=detect_ms,
                lk_ms=lk_ms,
            )

        # 2. Orthorectify both sets of corners onto horizontal NED ground plane
        tp0 = time.perf_counter()
        gnd0, ray_ok0 = self._project_pixels_to_ground_ned(p0_fb, self._kf_att_rpy, self._kf_h_m, scale=active_scale)
        gnd1, ray_ok1 = self._project_pixels_to_ground_ned(p1_fb, att, h_val, scale=active_scale)
        ray_ok = ray_ok0 & ray_ok1
        if int(np.sum(ray_ok)) < self.vo_cfg.min_inliers:
            proj_ms = (time.perf_counter() - tp0) * 1000.0
            pts_new = self._detect_features(work_img, max_features=active_max_feat, min_distance=active_min_dist)
            self._set_keyframe(work_img, pts_new, att, h_val, t_s, self._pos_ned)
            self._prev_gray = work_img.copy()
            self._prev_t_s = t_s
            self._prev_pos_ned = self._pos_ned.copy()
            return self._invalid_estimate(
                t_s, dt_prev, True, h_val, "INVALID_GROUND_RAYS", num_features=n_kf, keyframe_reset=True,
                vo_ms=(time.perf_counter() - t_vo0) * 1000.0, detect_ms=detect_ms, lk_ms=lk_ms, proj_ms=proj_ms,
            )

        d_ne_all = gnd0[ray_ok] - gnd1[ray_ok]
        dpos_ned, inl_mask, mad_m = self._consensus_ground_translation(d_ne_all, h_val)
        proj_ms = (time.perf_counter() - tp0) * 1000.0
        num_inliers = int(np.sum(inl_mask))
        inlier_ratio = float(num_inliers / max(1, len(d_ne_all)))
        mad_px = mad_m * (self.intr.f_eff_px / max(0.5, h_val))
        self._sigma_px = float(np.clip(0.85 * self._sigma_px + 0.15 * max(0.28, mad_px * 1.4826), 0.28, 3.0))

        if num_inliers < self.vo_cfg.min_inliers or inlier_ratio < self.vo_cfg.min_inlier_ratio:
            td0 = time.perf_counter()
            pts_new = self._detect_features(work_img, max_features=active_max_feat, min_distance=active_min_dist)
            detect_ms += (time.perf_counter() - td0) * 1000.0
            self._set_keyframe(work_img, pts_new, att, h_val, t_s, self._pos_ned)
            self._prev_gray = work_img.copy()
            self._prev_t_s = t_s
            self._prev_pos_ned = self._pos_ned.copy()
            vo_ms = (time.perf_counter() - t_vo0) * 1000.0
            self._update_load_shedding(t_s, vo_ms)
            return self._invalid_estimate(
                t_s,
                dt_prev,
                True,
                h_val,
                f"LOW_GROUND_INLIERS({num_inliers}/{len(d_ne_all)})",
                num_features=n_kf,
                keyframe_reset=True,
                vo_ms=vo_ms,
                detect_ms=detect_ms,
                lk_ms=lk_ms,
                proj_ms=proj_ms,
            )

        disp_kf_m = float(np.hypot(dpos_ned[0], dpos_ned[1]))
        flow_kf_px = disp_kf_m * (self.intr.f_eff_px / max(0.5, h_val))

        new_pos_ned = np.array(
            [
                float(self._kf_pos_ned[0] + dpos_ned[0]),
                float(self._kf_pos_ned[1] + dpos_ned[1]),
                -h_val,
            ],
            dtype=np.float64,
        )

        # 3. Step sanity check + sliding-window smoothed velocity
        step_d_ned = new_pos_ned[:2] - self._prev_pos_ned[:2]
        step_m = float(np.hypot(step_d_ned[0], step_d_ned[1]))
        step_px = step_m * (self.intr.f_eff_px / max(0.5, h_val))
        is_hover = (step_px < self.vo_cfg.hover_zero_flow_px) and (
            flow_kf_px < max(0.5, 2.0 * self.vo_cfg.hover_zero_flow_px)
        )
        # Allow higher apparent single-frame m/s at high altitude (e.g. 95m -> 0.25 m/px) before resetting.
        px_jitter_cap_mps = (3.5 * h_val / max(1.0, self.intr.f_eff_px)) / max(dt_prev, 0.02)
        step_speed_limit_mps = max(self._max_valid_speed_mps, px_jitter_cap_mps)
        speed_mps = float(math.hypot(step_d_ned[0] / dt_prev, step_d_ned[1] / dt_prev))
        if not is_hover and speed_mps > step_speed_limit_mps:
            td0 = time.perf_counter()
            pts_new = self._detect_features(work_img, max_features=active_max_feat, min_distance=active_min_dist)
            detect_ms += (time.perf_counter() - td0) * 1000.0
            self._set_keyframe(work_img, pts_new, att, h_val, t_s, self._prev_pos_ned)
            self._pos_ned = self._prev_pos_ned.copy()
            self._prev_gray = work_img.copy()
            self._prev_t_s = t_s
            vo_ms = (time.perf_counter() - t_vo0) * 1000.0
            self._update_load_shedding(t_s, vo_ms)
            return self._invalid_estimate(
                t_s,
                dt_prev,
                True,
                h_val,
                f"SPEED_SPIKE_RESET({speed_mps:.1f}mps)",
                num_features=n_kf,
                keyframe_reset=True,
                vo_ms=vo_ms,
                detect_ms=detect_ms,
                lk_ms=lk_ms,
                proj_ms=proj_ms,
            )
        vel_ned_raw, vel_ts_s, baseline_dt_s, vel_std_mps, eff_disp_px = self._compute_adaptive_vel_ned(
            t_s,
            float(new_pos_ned[0]),
            float(new_pos_ned[1]),
            dt_prev,
            float(step_d_ned[0]),
            float(step_d_ned[1]),
            is_hover,
            height_m=h_val,
        )

        # Kalman filter smoothing on [pos_n, pos_e, vel_n, vel_e] to prevent step jumps
        sigma_pos_step = max(0.03, (self._sigma_px * h_val) / max(1.0, self.intr.f_eff_px))
        kf_p, kf_v = self._kalman.step(
            dt_s=dt_prev,
            z_pos_ne=new_pos_ned[:2],
            sigma_pos_m=sigma_pos_step,
            z_vel_ne=vel_ned_raw[:2],
            sigma_vel_mps=vel_std_mps,
            is_hover=is_hover,
        )
        filtered_pos_ned = np.array([float(kf_p[0]), float(kf_p[1]), -h_val], dtype=np.float64)
        # Keep keyframe-anchored velocity baseline response crisp; filter position spikes cleanly
        vel_ned = vel_ned_raw
        self._kf_dist_m += float(np.hypot(filtered_pos_ned[0] - self._pos_ned[0], filtered_pos_ned[1] - self._pos_ned[1]))

        yaw1 = float(att[2])
        cy1, sy1 = math.cos(yaw1), math.sin(yaw1)
        vel_body = np.array(
            [
                cy1 * vel_ned[0] + sy1 * vel_ned[1],
                -sy1 * vel_ned[0] + cy1 * vel_ned[1],
                0.0,
            ],
            dtype=np.float64,
        )

        # Fixed calibrated time offset by default (avoid noisy -60..+58ms online swings)
        if bool(getattr(self.vo_cfg, "use_online_time_offset", False)):
            self._time_sync_est.update(t_s, float(vel_body[0]), float(vel_body[1]), h_val, gyro_rad_s)
        else:
            self._time_sync_est.offset_s = float(getattr(self.vo_cfg, "fixed_time_offset_ms", 0.0)) * 1e-3
        if gyro_rad_s is not None and len(gyro_rad_s) >= 2 and np.all(np.isfinite(gyro_rad_s[:2])):
            self._rot_hist.append((float(vel_body[0]), float(vel_body[1]), float(gyro_rad_s[1]), float(gyro_rad_s[0])))
            if len(self._rot_hist) >= 20:
                rh = np.asarray(self._rot_hist, dtype=np.float64)
                c_p = abs(float(np.corrcoef(rh[:, 0], rh[:, 2])[0, 1])) if (np.std(rh[:, 0]) > 1e-4 and np.std(rh[:, 2]) > 1e-3) else 0.0
                c_r = abs(float(np.corrcoef(rh[:, 1], rh[:, 3])[0, 1])) if (np.std(rh[:, 1]) > 1e-4 and np.std(rh[:, 3]) > 1e-3) else 0.0
                self._rot_corr = float(max(c_p, c_r))

        # 4. Honest uncertainty, SNR, and SNR-aware confidence score (lower at altitude & slow motion)
        disp_px_snr = max(float(eff_disp_px), float(flow_kf_px))
        snr = float(disp_px_snr / max(0.25, self._sigma_px))
        c_inliers = min(1.0, float(num_inliers) / 40.0)
        c_ratio = min(1.0, inlier_ratio / 0.8)
        c_vel_prec = math.exp(-((vel_std_mps / 0.35) ** 2))
        if is_hover and h_val <= 18.0 and vel_std_mps < 0.12:
            c_snr = 0.85
        else:
            c_snr = float(np.clip(snr / 8.0, 0.15, 1.0))
        slow_factor = max(0.0, 1.0 - min(1.0, disp_px_snr / 8.0))
        c_alt_slow = max(0.55, 1.0 - max(0.0, h_val - 15.0) * 0.006 * (0.4 + 0.6 * slow_factor))
        c_rot = max(0.25, 1.0 - max(0.0, self._rot_corr - 0.25))
        c_gyro = 1.0
        if gyro_rad_s is not None and len(gyro_rad_s) >= 2:
            tilt_rate = float(math.hypot(float(gyro_rad_s[0]), float(gyro_rad_s[1])))
            if tilt_rate > 1.5:
                c_gyro = max(0.25, 1.0 - (tilt_rate - 1.5) / 3.0)
        conf = float(np.clip((0.28 * c_inliers + 0.18 * c_ratio + 0.39 * c_vel_prec * c_snr + 0.15 * c_rot * c_gyro) * c_alt_slow, 0.0, 1.0))

        self._pos_ned = filtered_pos_ned
        self._last_vel_ned = vel_ned
        self._prev_gray = work_img.copy()
        self._prev_t_s = t_s
        self._prev_pos_ned = new_pos_ned.copy()

        # 5. Keyframe advancement check (keep same keyframe while hovering to prevent random-walk drift)
        kf_age = t_s - self._kf_t_s
        need_new_kf = (
            num_inliers < int(active_max_feat * self.vo_cfg.keyframe_min_features_frac)
            or flow_kf_px >= self.vo_cfg.keyframe_max_flow_px
            or (kf_age >= 8.0 and flow_kf_px >= max(10.0, 0.5 * self.vo_cfg.keyframe_max_flow_px))
        )
        kf_reset = False
        if need_new_kf:
            td0 = time.perf_counter()
            fresh_pts = self._detect_features(work_img, max_features=active_max_feat, min_distance=active_min_dist)
            detect_ms += (time.perf_counter() - td0) * 1000.0
            if fresh_pts is not None and len(fresh_pts) >= self.vo_cfg.min_inliers:
                self._set_keyframe(work_img, fresh_pts, att, h_val, t_s, filtered_pos_ned, preserve_vel_history=True)
                kf_reset = True

        pos_growth_m = 0.02 * self._kf_dist_m + 0.015 * max(0.0, kf_age)
        vo_ms = (time.perf_counter() - t_vo0) * 1000.0
        self._update_load_shedding(t_s, vo_ms)
        self._last_stage_ms = {
            "vo_ms": float(vo_ms),
            "detect_ms": float(detect_ms),
            "lk_ms": float(lk_ms),
            "proj_ms": float(proj_ms),
        }

        return VOEstimate(
            timestamp_s=t_s,
            dt_s=dt_prev,
            valid=True,
            height_valid=True,
            height_m=h_val,
            vel_body_mps=vel_body,
            vel_ned_mps=vel_ned,
            pos_ned_m=filtered_pos_ned.copy(),
            num_features=n_kf,
            num_inliers=num_inliers,
            inlier_ratio=inlier_ratio,
            median_flow_px=flow_kf_px,
            confidence=conf,
            keyframe_reset=kf_reset,
            status="HOVER" if is_hover else "TRACKING",
            vo_ms=float(vo_ms),
            detect_ms=float(detect_ms),
            lk_ms=float(lk_ms),
            proj_ms=float(proj_ms),
            load_level=int(self._load_level),
            active_scale=float(self._active_scale),
            vel_timestamp_s=float(vel_ts_s),
            baseline_dt_s=float(baseline_dt_s),
            vel_std_mps=float(vel_std_mps),
            pos_growth_m=float(pos_growth_m),
            snr=float(snr),
            pixel_noise_px=float(self._sigma_px),
            rot_corr=float(self._rot_corr),
            time_offset_ms=float(self.time_offset_ms),
            kf_age_s=float(kf_age),
            kf_dist_m=float(self._kf_dist_m),
            pos_std_m=float(0.45 + pos_growth_m),
            reg_inliers=int(num_inliers),
        )
