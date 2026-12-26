"""Reference-keyframe (anchor) VIO estimator with position-only Kalman velocity and safe rollout."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import time
from typing import Deque, Optional, Tuple

import cv2
import numpy as np

from vps.config import CameraConfig, HeightConfig, VOConfig
from vps.vo.tracker import VOEstimate, _cam_to_body_matrix, euler_to_rot_wb


class _PositionOnlyKalman2D:
    """2D constant-velocity Kalman filter driven solely by anchor-registered position.

    Produces smooth velocity with configurable characteristic response while
    avoiding sharp Q-cliff velocity spikes, and physically rejects position
    outliers by falling back to prediction with expanded covariance.
    """

    def __init__(
        self,
        tau_s: float = 0.32,
        max_speed_mps: float = 25.0,
        max_accel_mps2: float = 12.0,
    ) -> None:
        self.tau_s = float(np.clip(tau_s, 0.15, 1.25))
        self.max_speed_mps = float(max(2.0, max_speed_mps))
        self.max_accel_mps2 = float(max(2.0, max_accel_mps2))
        self.initialized = False
        self.p = np.zeros(2, dtype=np.float64)
        self.v = np.zeros(2, dtype=np.float64)
        self.P = np.diag([0.20, 0.30]).astype(np.float64)
        self.last_outlier_rejected = False
        self.consec_rejections = 0
        self._innov_ema = np.zeros(2, dtype=np.float64)
        self._a_lp = np.zeros(2, dtype=np.float64)
        self._v_out_prev = np.zeros(2, dtype=np.float64)

    def reset(self, pos_ne: Optional[np.ndarray] = None) -> None:
        self.initialized = pos_ne is not None
        self.p = np.array(pos_ne[:2], dtype=np.float64) if pos_ne is not None else np.zeros(2, dtype=np.float64)
        self.v = np.zeros(2, dtype=np.float64)
        self.P = np.diag([0.20, 0.30]).astype(np.float64)
        self.last_outlier_rejected = False
        self.consec_rejections = 0
        self._innov_ema = np.zeros(2, dtype=np.float64)
        self._a_lp = np.zeros(2, dtype=np.float64)
        self._v_out_prev = np.zeros(2, dtype=np.float64)

    def step(
        self,
        dt_s: float,
        z_pos_ne: Optional[np.ndarray],
        sigma_pos_m: float,
        meas_valid: bool = True,
        max_step_m: float = 0.19,
    ) -> Tuple[np.ndarray, np.ndarray, float, float, bool]:
        """Predict and optionally fuse position. Returns `(pos, vel, pos_std, vel_std, rejected)`."""
        if not self.initialized:
            if z_pos_ne is not None and meas_valid and np.all(np.isfinite(z_pos_ne[:2])):
                self.initialized = True
                self.p = np.array(z_pos_ne[:2], dtype=np.float64)
                self.v = np.zeros(2, dtype=np.float64)
                self._a_lp = np.zeros(2, dtype=np.float64)
                self._v_out_prev = np.zeros(2, dtype=np.float64)
                return self.p.copy(), self.v.copy(), max(0.08, sigma_pos_m), 0.25, False
            return self.p.copy(), self.v.copy(), 1.5, 1.0, not meas_valid

        dt = float(np.clip(dt_s, 1e-3, 0.5))
        prev_p = self.p.copy()
        prev_v = self.v.copy()
        speed_prev = float(np.linalg.norm(prev_v))

        # Smooth, bounded process acceleration noise (avoids single-frame 28x Q cliff spikes)
        sigma_p = float(max(0.025, sigma_pos_m))
        p_pred_pre = self.p + prev_v * dt
        if z_pos_ne is not None and meas_valid and np.all(np.isfinite(z_pos_ne[:2])):
            innov_vec_pre = np.asarray(z_pos_ne[:2], dtype=np.float64) - p_pred_pre
            if float(np.linalg.norm(innov_vec_pre)) <= max(0.35, 3.0 * sigma_p):
                self._innov_ema = 0.72 * self._innov_ema + 0.28 * innov_vec_pre
        innov_persist_m = float(np.linalg.norm(self._innov_ema))
        motion_drive = max(0.0, speed_prev - 0.50) + 6.0 * max(0.0, innov_persist_m - 1.75 * sigma_p)
        alt_scale = math.sqrt(max(0.5, sigma_p / 0.035))
        base_q = float(np.clip((0.78 + 0.27 / max(0.20, self.tau_s)) * alt_scale, 0.85, 3.0))
        q_a = float(np.clip(base_q + 4.5 * motion_drive, base_q, 16.0))
        q2 = q_a * q_a
        F = np.array([[1.0, dt], [0.0, 1.0]], dtype=np.float64)
        Q = q2 * np.array([[0.25 * dt ** 4, 0.5 * dt ** 3], [0.5 * dt ** 3, dt ** 2]], dtype=np.float64)

        p_pred = self.p + self.v * dt
        v_pred = self.v * math.exp(-dt / 12.0)
        cov = F @ self.P @ F.T + Q

        rejected = False
        if z_pos_ne is None or not meas_valid or not np.all(np.isfinite(z_pos_ne[:2])):
            rejected = True
        else:
            zp = np.asarray(z_pos_ne[:2], dtype=np.float64)
            step_raw = float(np.linalg.norm(zp - prev_p))
            r_p = sigma_p * sigma_p
            s_p = float(cov[0, 0] + r_p)
            innov = zp - p_pred
            innov_m = float(np.linalg.norm(innov))
            gate_m = max(0.35, 3.5 * math.sqrt(s_p) + 0.5 * self.max_accel_mps2 * (dt ** 2))
            phys_step_lim = self.max_speed_mps * max(dt, 0.033) + 3.0 * sigma_p

            if (step_raw > phys_step_lim or innov_m > gate_m) and self.consec_rejections < 5:
                rejected = True
            else:
                if self.consec_rejections >= 5 and step_raw <= phys_step_lim:
                    cov[0, 0] = max(float(cov[0, 0]), r_p * 4.0)
                    cov[1, 1] = max(float(cov[1, 1]), 1.5)
                    s_p = float(cov[0, 0] + r_p)
                k = cov[:, 0] / max(1e-9, s_p)
                p_upd = p_pred + k[0] * innov
                v_upd = v_pred + k[1] * innov
                cov = cov - np.outer(k, cov[0, :])
                dp = p_upd - prev_p
                dnorm = float(np.linalg.norm(dp))
                eff_step_lim = float(max_step_m) * max(1.0, min(2.5, dt / 0.035))
                if dnorm > eff_step_lim and dnorm > 1e-9:
                    p_upd = prev_p + dp * (eff_step_lim / dnorm)
                self.p = p_upd
                self.v = v_upd
                self.P = 0.5 * (cov + cov.T)
                self.consec_rejections = 0

        if rejected:
            self.consec_rejections += 1
            dp_pred = p_pred - prev_p
            dnorm = float(np.linalg.norm(dp_pred))
            eff_step_lim = float(max_step_m) * max(1.0, min(2.5, dt / 0.035))
            if dnorm > eff_step_lim and dnorm > 1e-9:
                p_pred = prev_p + dp_pred * (eff_step_lim / dnorm)
            self.p = p_pred
            self.v = v_pred * 0.90
            cov[0, 0] += min(4.0, 0.08 * self.consec_rejections)
            cov[1, 1] += min(4.0, 0.15 * self.consec_rejections)
            self.P = 0.5 * (cov + cov.T)

        # Motion-gated acceleration lead (0 s during calm hover < 0.25 m/s to prevent 0.4-1.0 Hz amplification,
        # ramping smoothly to 0.125 s during maneuvers and 0.5 Hz oscillations to cut phase lag);
        # adaptive output slew limit: 3.4 m/s^2 in low-speed hover/circles (rejects pixel jitter spikes >0.35 m/s in 0.1s),
        # expanding smoothly to min(10.0, max_accel) during fast RC maneuvers/braking.
        a_lp_cap = min(5.0, self.max_accel_mps2)
        a_inst = np.clip((self.v - prev_v) / max(0.015, dt), -a_lp_cap, a_lp_cap)
        alpha_a = dt / (0.045 + dt)
        self._a_lp = (1.0 - alpha_a) * self._a_lp + alpha_a * a_inst
        if rejected:
            lead_s = 0.0
        else:
            spd_blend = float(np.clip((float(np.linalg.norm(self.v)) - 0.25) / 0.20, 0.0, 1.0))
            innov_blend = float(np.clip((innov_persist_m - 0.04) / 0.06, 0.0, 1.0))
            lead_s = 0.125 * max(spd_blend, innov_blend)
        v_raw = self.v + lead_s * self._a_lp
        dv = v_raw - self._v_out_prev
        dv_norm = float(np.linalg.norm(dv))
        hi_dyn_blend = float(
            np.clip(
                max(
                    (float(np.linalg.norm(self.v)) - 0.90) / 0.90,
                    (float(np.linalg.norm(self._v_out_prev)) - 0.90) / 0.90,
                    (innov_persist_m - 0.10) / 0.10,
                ),
                0.0,
                1.0,
            )
        )
        slew_rate = 3.4 + hi_dyn_blend * (self.max_accel_mps2 - 3.4)
        max_dv = slew_rate * max(0.015, dt)
        if dv_norm > max_dv and dv_norm > 1e-9:
            v_out = self._v_out_prev + dv * (max_dv / dv_norm)
        else:
            v_out = v_raw.copy()
        self._v_out_prev = v_out.copy()

        self.last_outlier_rejected = rejected
        pos_std = float(np.clip(math.sqrt(max(1e-4, self.P[0, 0])) + (0.25 if rejected else 0.0), 0.06, 15.0))
        vel_std = float(np.clip(math.sqrt(max(1e-4, self.P[1, 1])) + (0.35 if rejected else 0.0), 0.05, 10.0))
        return self.p.copy(), v_out, pos_std, vel_std, rejected


class AnchorRegistrationVIO:
    """Reference-keyframe (anchor) registration VIO running alongside legacy VO.

    Registers each de-rotated frame against a fixed reference keyframe using
    RANSAC affine/similarity consensus in undistorted ground space. Holds the
    anchor fixed while overlap > ~60% and registration inliers stay high,
    chaining hand-offs only when moving.
    """

    def __init__(
        self,
        camera_cfg: Optional[CameraConfig] = None,
        vo_cfg: Optional[VOConfig] = None,
        height_cfg: Optional[HeightConfig] = None,
    ) -> None:
        self.cam_cfg = camera_cfg if camera_cfg is not None else CameraConfig()
        self.vo_cfg = vo_cfg if vo_cfg is not None else VOConfig()
        self.height_cfg = height_cfg if height_cfg is not None else HeightConfig()
        self.intr = self.cam_cfg.scaled_intrinsics()
        opt_f = float(getattr(self.vo_cfg, "optical_focal_scale", 1.0))
        self._opt_f = opt_f
        self._f_eff_px = float(self.intr.f_eff_px) * opt_f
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
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )

        # Anchor state
        self._anc_gray: Optional[np.ndarray] = None
        self._anc_pts: Optional[np.ndarray] = None
        self._anc_gnd_ne: Optional[np.ndarray] = None
        self._anc_rays_ned: Optional[np.ndarray] = None
        self._anc_att: Optional[np.ndarray] = None
        self._anc_h_m: float = 0.0
        self._anc_t_s: float = 0.0
        self._anc_pos_ne: np.ndarray = np.zeros(2, dtype=np.float64)
        self._anc_span_wh: Tuple[float, float] = (1.0, 1.0)
        self._handoff_count: int = 0

        # Filter + history
        self._kalman = _PositionOnlyKalman2D(
            tau_s=float(getattr(self.vo_cfg, "anchor_vel_kalman_tau_s", 0.25)),
            max_speed_mps=float(getattr(self.vo_cfg, "anchor_max_speed_mps", 25.0)),
            max_accel_mps2=float(getattr(self.vo_cfg, "anchor_max_accel_mps2", 12.0)),
        )
        self._prev_t_s: float = 0.0
        self._pos_ned: np.ndarray = np.zeros(3, dtype=np.float64)
        self._vel_ned: np.ndarray = np.zeros(3, dtype=np.float64)
        self._sigma_px: float = 0.45
        self._rot_hist: Deque[Tuple[float, float, float, float]] = deque(maxlen=90)
        self._rot_corr: float = 0.0
        self._last_good_d_ne: np.ndarray = np.zeros(2, dtype=np.float64)
        self._prev_raw_pos_ne: Optional[np.ndarray] = None
        self._rot_vel_body_ema: np.ndarray = np.zeros(2, dtype=np.float64)
        self._prev_vel_ne: np.ndarray = np.zeros(2, dtype=np.float64)
        self._prev_accel_mps2: float = 0.0
        self._pending_yaw_reanchor: bool = False

    def reset(self, pos_ned: Optional[np.ndarray] = None) -> None:
        p0 = np.array(pos_ned, dtype=np.float64).reshape(3) if pos_ned is not None else np.zeros(3, dtype=np.float64)
        self._anc_gray = None
        self._anc_pts = None
        self._anc_gnd_ne = None
        self._anc_rays_ned = None
        self._anc_att = None
        self._anc_h_m = 0.0
        self._anc_t_s = 0.0
        self._anc_pos_ne = p0[:2].copy()
        self._handoff_count = 0
        self._kalman.reset(p0[:2])
        self._prev_t_s = 0.0
        self._pos_ned = p0.copy()
        self._vel_ned = np.zeros(3, dtype=np.float64)
        self._prev_vel_ne = np.zeros(2, dtype=np.float64)
        self._prev_accel_mps2 = 0.0
        self._sigma_px = 0.45
        self._rot_hist.clear()
        self._rot_corr = 0.0
        self._last_good_d_ne = np.zeros(2, dtype=np.float64)
        self._prev_raw_pos_ne = p0[:2].copy()
        self._rot_vel_body_ema = np.zeros(2, dtype=np.float64)
        self._pending_yaw_reanchor = False

    def reset_drift_growth(self) -> None:
        """Reset accumulated anchor handoff counter when world frame re-aligns in Set 1 GPS."""
        self._handoff_count = 0

    def notify_yaw_jump(self) -> None:
        """Queue clean keyframe re-anchoring after an FC yaw jump without resetting pose."""
        self._pending_yaw_reanchor = True

    def _build_feature_mask(self, h_img: int, w_img: int) -> Optional[np.ndarray]:
        """Build static uint8 exclusion mask (0 = ignored, 255 = active) for top-left drone leg."""
        wf = float(getattr(self.vo_cfg, "mask_tl_w_frac", 0.0))
        hf = float(getattr(self.vo_cfg, "mask_tl_h_frac", 0.0))
        if wf <= 0.0 or hf <= 0.0:
            return None
        mw = int(round(w_img * wf))
        mh = int(round(h_img * hf))
        if mw <= 0 or mh <= 0:
            return None
        mask = np.full((h_img, w_img), 255, dtype=np.uint8)
        mask[:mh, :mw] = 0
        return mask

    def _detect_features(self, gray: np.ndarray) -> Optional[np.ndarray]:
        """Detect evenly distributed Shi-Tomasi corners across spatial grid buckets."""
        max_corners = int(self.vo_cfg.max_features)
        q_level = float(self.vo_cfg.shi_tomasi_quality)
        min_dist = int(self.vo_cfg.shi_tomasi_min_dist_px)
        cols = max(1, int(getattr(self.vo_cfg, "anchor_grid_cols", 4)))
        rows = max(1, int(getattr(self.vo_cfg, "anchor_grid_rows", 3)))

        h_img, w_img = gray.shape[:2]
        feat_mask = self._build_feature_mask(h_img, w_img)
        if (cols * rows <= 1) or w_img < 64 or h_img < 64:
            return cv2.goodFeaturesToTrack(
                gray,
                maxCorners=max_corners,
                qualityLevel=q_level,
                minDistance=min_dist,
                mask=feat_mask,
            )

        margin = 4
        x_edges = np.linspace(margin, max(margin + 1, w_img - margin), cols + 1, dtype=np.int32)
        y_edges = np.linspace(margin, max(margin + 1, h_img - margin), rows + 1, dtype=np.int32)
        n_cells = cols * rows
        per_cell = max(4, int(math.ceil(max_corners / float(n_cells))) + 2)

        buckets: List[List[Tuple[float, float]]] = []
        for r in range(rows):
            y0, y1 = int(y_edges[r]), int(y_edges[r + 1])
            if y1 - y0 < 12:
                continue
            for c in range(cols):
                x0, x1 = int(x_edges[c]), int(x_edges[c + 1])
                if x1 - x0 < 12:
                    continue
                tile = gray[y0:y1, x0:x1]
                tile_mask = feat_mask[y0:y1, x0:x1] if feat_mask is not None else None
                if tile_mask is not None and not np.any(tile_mask):
                    continue
                pts_cell = cv2.goodFeaturesToTrack(
                    tile,
                    maxCorners=per_cell,
                    qualityLevel=q_level,
                    minDistance=min_dist,
                    mask=tile_mask,
                )
                if pts_cell is not None and len(pts_cell) > 0:
                    xy = pts_cell.reshape(-1, 2)
                    buckets.append([(float(p[0] + x0), float(p[1] + y0)) for p in xy])

        selected: List[Tuple[float, float]] = []
        min_d2 = float(max(1, min_dist) ** 2)

        def _try_add(px: float, py: float) -> bool:
            if not (4.0 <= px <= w_img - 5.0 and 4.0 <= py <= h_img - 5.0):
                return False
            if feat_mask is not None and feat_mask[int(round(py)), int(round(px))] == 0:
                return False
            for sx, sy in selected:
                dx = px - sx
                dy = py - sy
                if (dx * dx + dy * dy) < min_d2:
                    return False
            selected.append((px, py))
            return True

        # Round-robin across occupied cells so every textured sector stays represented
        if buckets:
            max_b = max(len(b) for b in buckets)
            for idx in range(max_b):
                if len(selected) >= max_corners:
                    break
                for b in buckets:
                    if idx < len(b):
                        _try_add(b[idx][0], b[idx][1])
                        if len(selected) >= max_corners:
                            break

        # Top up globally on sparse / low-texture frames where few cells had corners
        min_target = min(max_corners, max(int(self.vo_cfg.min_features_detect), max_corners // 2))
        if len(selected) < min_target:
            pts_global = cv2.goodFeaturesToTrack(
                gray,
                maxCorners=max_corners,
                qualityLevel=q_level,
                minDistance=min_dist,
                mask=feat_mask,
            )
            if pts_global is not None and len(pts_global) > 0:
                for p in pts_global.reshape(-1, 2):
                    _try_add(float(p[0]), float(p[1]))
                    if len(selected) >= max_corners:
                        break

        if not selected:
            return None
        return np.asarray(selected, dtype=np.float32).reshape(-1, 1, 2)

    def _pixels_to_rays_ned(self, pts_px: np.ndarray, att_rpy: np.ndarray) -> np.ndarray:
        """Undistort image pixels and rotate normalized camera rays into NED world frame."""
        norm_xy = cv2.undistortPoints(
            pts_px.reshape(-1, 1, 2).astype(np.float64),
            self._K,
            self._dist,
        ).reshape(-1, 2)
        rays_cam = np.column_stack([norm_xy, np.ones(len(norm_xy), dtype=np.float64)])
        R_wc = euler_to_rot_wb(float(att_rpy[0]), float(att_rpy[1]), float(att_rpy[2])) @ self._R_c2b
        return (R_wc @ rays_cam.T).T

    def _project_to_ground_ne(
        self,
        pts_px: np.ndarray,
        att_rpy: np.ndarray,
        height_m: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Apply calibrated focal length & distortion via undistortPoints and de-rotate to flat NED."""
        rays_ned = self._pixels_to_rays_ned(pts_px, att_rpy)
        down = rays_ned[:, 2]
        valid = down > 0.15
        h_proj = float(height_m) * float(getattr(self.vo_cfg, "optical_height_scale", 1.0))
        gnd_scale = h_proj / np.maximum(0.15, down)
        return np.column_stack([rays_ned[:, 0] * gnd_scale, rays_ned[:, 1] * gnd_scale]), valid

    def _predict_anchor_pixels(self, att_rpy: np.ndarray, w_img: int, h_img: int) -> np.ndarray:
        """Predict where anchor points fall in current frame from pure camera rotation."""
        assert self._anc_pts is not None
        pred_pts = self._anc_pts.copy()
        if self._anc_rays_ned is None or len(self._anc_rays_ned) != len(self._anc_pts):
            return pred_pts
        R_wc_cur = euler_to_rot_wb(float(att_rpy[0]), float(att_rpy[1]), float(att_rpy[2])) @ self._R_c2b
        rays_cam_cur = (R_wc_cur.T @ self._anc_rays_ned.T).T
        z_ok = rays_cam_cur[:, 2] > 0.15
        if np.any(z_ok):
            norm_cur = rays_cam_cur[z_ok, :2] / rays_cam_cur[z_ok, 2:3]
            pts3d = np.column_stack([norm_cur, np.ones(len(norm_cur), dtype=np.float64)]).reshape(-1, 1, 3)
            proj_px, _ = cv2.projectPoints(
                pts3d,
                np.zeros(3, dtype=np.float64),
                np.zeros(3, dtype=np.float64),
                self._K,
                self._dist,
            )
            px_2d = proj_px.reshape(-1, 2)
            px_2d[:, 0] = np.clip(px_2d[:, 0], -float(w_img), 2.0 * float(w_img))
            px_2d[:, 1] = np.clip(px_2d[:, 1], -float(h_img), 2.0 * float(h_img))
            pred_pts[z_ok] = px_2d.reshape(-1, 1, 2).astype(np.float32)
        return pred_pts

    def _set_anchor(
        self,
        gray: np.ndarray,
        pts: Optional[np.ndarray],
        att_rpy: np.ndarray,
        height_m: float,
        t_s: float,
        anchor_pos_ne: np.ndarray,
    ) -> int:
        if pts is None or len(pts) < self.vo_cfg.min_inliers:
            pts = self._detect_features(gray)
        self._anc_gray = gray.copy()
        self._anc_att = att_rpy.copy()
        self._anc_h_m = float(height_m)
        self._anc_t_s = float(t_s)
        self._anc_pos_ne = np.array(anchor_pos_ne[:2], dtype=np.float64)
        self._last_good_d_ne = np.zeros(2, dtype=np.float64)

        if pts is None or len(pts) == 0:
            self._anc_pts = None
            self._anc_gnd_ne = None
            self._anc_rays_ned = None
            return 0

        rays_ned = self._pixels_to_rays_ned(pts.reshape(-1, 2), att_rpy)
        down = rays_ned[:, 2]
        valid = down > 0.15
        h_proj = max(0.3, float(height_m)) * float(getattr(self.vo_cfg, "optical_height_scale", 1.0))
        gnd_scale = h_proj / np.maximum(0.15, down)
        gnd_ne = np.column_stack([rays_ned[:, 0] * gnd_scale, rays_ned[:, 1] * gnd_scale])
        pts_v = pts.reshape(-1, 1, 2)[valid]
        self._anc_pts = pts_v
        self._anc_gnd_ne = gnd_ne[valid]
        self._anc_rays_ned = rays_ned[valid]
        if len(pts_v) >= 4:
            xy = pts_v.reshape(-1, 2)
            span_w = max(40.0, float(np.ptp(xy[:, 0])))
            span_h = max(40.0, float(np.ptp(xy[:, 1])))
            self._anc_span_wh = (span_w, span_h)
        else:
            self._anc_span_wh = (float(gray.shape[1]), float(gray.shape[0]))
        return int(len(pts_v))

    def _register_to_anchor(
        self,
        cur_gray: np.ndarray,
        att_rpy: np.ndarray,
        height_m: float,
    ) -> Tuple[bool, np.ndarray, int, float, float, float]:
        """Track anchor points -> cur_gray with rotation prediction, and register via RANSAC similarity.

        Returns `(ok, disp_ne_from_anchor, reg_inliers, overlap, residual_px, flow_px)`.
        """
        if self._anc_gray is None or self._anc_pts is None or self._anc_gnd_ne is None or len(self._anc_pts) < 4:
            return False, np.zeros(2, dtype=np.float64), 0, 0.0, 2.0, 0.0

        h_img, w_img = cur_gray.shape[:2]
        pred_pts = self._predict_anchor_pixels(att_rpy, w_img, h_img)
        p1, st1, _ = cv2.calcOpticalFlowPyrLK(
            self._anc_gray,
            cur_gray,
            self._anc_pts,
            pred_pts,
            flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
            **self._lk_params,
        )
        if p1 is None or st1 is None:
            return False, np.zeros(2, dtype=np.float64), 0, 0.0, 2.0, 0.0
        p0_init = self._anc_pts.copy()
        p0_rec, st2, _ = cv2.calcOpticalFlowPyrLK(
            cur_gray,
            self._anc_gray,
            p1,
            p0_init,
            flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
            **self._lk_params,
        )
        if p0_rec is None or st2 is None:
            return False, np.zeros(2, dtype=np.float64), 0, 0.0, 2.0, 0.0

        fb_err = np.linalg.norm(
            self._anc_pts.reshape(-1, 2) - p0_rec.reshape(-1, 2),
            axis=1,
        )
        pts1_2d = p1.reshape(-1, 2)
        in_bounds = (
            (pts1_2d[:, 0] >= 4.0)
            & (pts1_2d[:, 0] <= w_img - 5.0)
            & (pts1_2d[:, 1] >= 4.0)
            & (pts1_2d[:, 1] <= h_img - 5.0)
        )
        ok_lk = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb_err <= self.vo_cfg.fb_max_error_px) & in_bounds
        if int(np.sum(ok_lk)) < self.vo_cfg.min_inliers:
            return False, np.zeros(2, dtype=np.float64), int(np.sum(ok_lk)), 0.0, 2.0, 0.0

        anc_gnd = self._anc_gnd_ne[ok_lk]
        cur_pts_ok = pts1_2d[ok_lk]
        cur_gnd, valid_ray = self._project_to_ground_ne(cur_pts_ok, att_rpy, max(0.3, height_m))
        if int(np.sum(valid_ray)) < self.vo_cfg.min_inliers:
            return False, np.zeros(2, dtype=np.float64), int(np.sum(valid_ray)), 0.0, 2.0, 0.0

        anc_gnd = anc_gnd[valid_ray]
        cur_gnd = cur_gnd[valid_ray]
        cur_px = cur_pts_ok[valid_ray]

        # Motion of vehicle relative to ground = anc_gnd - cur_gnd (since stationary feature has p_cur - p_anc = -d_drone)
        # Slightly widen RANSAC tolerance under aggressive tilt (>10 deg) / vibration (up to 1.5x at >=30 deg)
        tilt_deg = math.degrees(math.hypot(float(att_rpy[0]), float(att_rpy[1])))
        tilt_mul = 1.0 + 0.50 * float(np.clip((tilt_deg - 10.0) / 20.0, 0.0, 1.0))
        tol_m = max(0.05, self.vo_cfg.ransac_reproj_thresh_px * tilt_mul * (max(0.5, height_m) / max(1.0, self._f_eff_px)))
        M, inl_mask = cv2.estimateAffinePartial2D(
            cur_gnd.reshape(-1, 1, 2).astype(np.float32),
            anc_gnd.reshape(-1, 1, 2).astype(np.float32),
            method=cv2.RANSAC,
            ransacReprojThreshold=float(tol_m),
            maxIters=250,
            confidence=0.995,
            refineIters=15,
        )
        if M is None or inl_mask is None:
            # Fallback median+MAD consensus if affine fit degenerates
            d_all = anc_gnd - cur_gnd
            med = np.median(d_all, axis=0)
            res = np.linalg.norm(d_all - med, axis=1)
            inl = res <= max(tol_m, 2.5 * float(np.median(res)))
            n_inl = int(np.sum(inl))
            if n_inl < self.vo_cfg.min_inliers:
                return False, np.zeros(2, dtype=np.float64), n_inl, 0.0, 2.0, 0.0
            d_ne = np.median(d_all[inl], axis=0)
            mad_m = float(np.median(res[inl]))
            inl_px = cur_px[inl]
        else:
            inl = inl_mask.ravel().astype(bool)
            n_inl = int(np.sum(inl))
            # Check fitted affine scale ~ 1.0 (reject degenerate fits)
            fit_scale = float(math.hypot(float(M[0, 0]), float(M[1, 0])))
            if n_inl < self.vo_cfg.min_inliers or not (0.80 <= fit_scale <= 1.25):
                return False, np.zeros(2, dtype=np.float64), n_inl, 0.0, 2.0, 0.0
            d_vecs = anc_gnd[inl] - cur_gnd[inl]
            # Robust Huber-like trimmed mean (sub-pixel center of inlier displacements)
            med = np.median(d_vecs, axis=0)
            errs = np.linalg.norm(d_vecs - med, axis=1)
            mad_m = float(np.median(errs))
            tight = errs <= max(tol_m, 2.2 * mad_m)
            d_ne = np.mean(d_vecs[tight], axis=0) if int(np.sum(tight)) >= 4 else med
            inl_px = cur_px[inl]

        res_px = float(np.clip(mad_m * 1.4826 * (self._f_eff_px / max(0.5, height_m)), 0.25, 3.0))
        flow_px = float(np.hypot(d_ne[0], d_ne[1]) * (self._f_eff_px / max(0.5, height_m)))

        # Compute spatial overlap relative to anchor frame
        surv_frac = float(n_inl) / max(1.0, float(len(self._anc_pts)))
        if len(inl_px) >= 4:
            cur_w = float(np.ptp(inl_px[:, 0]))
            cur_h = float(np.ptp(inl_px[:, 1]))
            area_frac = min(1.0, (cur_w * cur_h) / max(1.0, self._anc_span_wh[0] * self._anc_span_wh[1]))
            # Translation shift also eats into frame overlap roughly as (1 - |dx|/W)*(1 - |dy|/H)
            mean_anc_px = np.mean(self._anc_pts.reshape(-1, 2), axis=0)
            mean_cur_px = np.mean(inl_px, axis=0)
            shift_x = abs(float(mean_cur_px[0] - mean_anc_px[0])) / max(1.0, float(w_img))
            shift_y = abs(float(mean_cur_px[1] - mean_anc_px[1])) / max(1.0, float(h_img))
            geom_overlap = max(0.0, (1.0 - shift_x) * (1.0 - shift_y))
            min_reg_inl = int(getattr(self.vo_cfg, "anchor_min_inliers", 25))
            if surv_frac >= 0.30 and n_inl >= min_reg_inl and area_frac >= 0.35:
                overlap = float(np.clip(geom_overlap, 0.0, 1.0))
            else:
                overlap = float(np.clip(min(geom_overlap, 0.5 * surv_frac + 0.5 * area_frac), 0.0, 1.0))
        else:
            overlap = float(surv_frac)

        return True, np.asarray(d_ne, dtype=np.float64), n_inl, overlap, res_px, flow_px

    def process_frame(
        self,
        y_plane: np.ndarray,
        timestamp_s: float,
        height_m: Optional[float],
        attitude_rpy_rad: np.ndarray,
        gyro_rad_s: Optional[np.ndarray] = None,
        ignore_height_bounds: bool = False,
    ) -> VOEstimate:
        """Process one Y-plane frame through fixed-anchor registration + position-Kalman filter."""
        t0 = time.perf_counter()
        t_s = float(timestamp_s)
        att = np.asarray(attitude_rpy_rad, dtype=np.float64).reshape(3)
        dt_prev = (t_s - self._prev_t_s) if self._prev_t_s > 0.0 else 0.033
        h_raw_ok = height_m is not None and math.isfinite(float(height_m))
        if ignore_height_bounds:
            h_ok = True
            h_val = max(0.3, float(height_m)) if h_raw_ok else 1.0
        else:
            h_ok = h_raw_ok and (self.height_cfg.min_height_m <= float(height_m) <= self.height_cfg.max_height_m)
            h_val = float(height_m) if h_raw_ok else 0.0

        fixed_toff_ms = float(getattr(self.vo_cfg, "fixed_time_offset_ms", 0.0))

        if not np.all(np.isfinite(att)):
            return VOEstimate(
                timestamp_s=t_s,
                dt_s=dt_prev,
                valid=False,
                height_valid=bool(h_ok),
                height_m=h_val,
                vel_body_mps=np.zeros(3, dtype=np.float64),
                vel_ned_mps=np.zeros(3, dtype=np.float64),
                pos_ned_m=self._pos_ned.copy(),
                num_features=0,
                num_inliers=0,
                inlier_ratio=0.0,
                median_flow_px=0.0,
                confidence=0.0,
                keyframe_reset=False,
                status="NEW_INVALID_ATT",
                time_offset_ms=fixed_toff_ms,
                pos_std_m=5.0,
                reg_inliers=0,
            )

        if self._anc_gray is None or self._anc_att is None:
            pts0 = self._detect_features(y_plane)
            n0 = self._set_anchor(y_plane, pts0, att, max(0.3, h_val), t_s, self._anc_pos_ne)
            if h_ok:
                self._pos_ned[2] = -h_val
            self._kalman.reset(self._anc_pos_ne)
            self._prev_t_s = t_s
            vo_ms = (time.perf_counter() - t0) * 1000.0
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
                confidence=0.60 if n0 >= self.vo_cfg.min_inliers else 0.0,
                keyframe_reset=True,
                status="ANCHOR_INIT",
                vo_ms=float(vo_ms),
                vel_timestamp_s=t_s,
                vel_std_mps=0.30,
                pos_growth_m=0.0,
                snr=5.0,
                pixel_noise_px=self._sigma_px,
                rot_corr=0.0,
                time_offset_ms=fixed_toff_ms,
                kf_age_s=0.0,
                pos_std_m=0.35,
                reg_inliers=n0,
            )

        if not h_ok:
            p_f, v_f, pos_std, vel_std, _ = self._kalman.step(dt_prev, None, 1.0, meas_valid=False)
            self._prev_t_s = t_s
            self._pos_ned = np.array([float(p_f[0]), float(p_f[1]), 0.0], dtype=np.float64)
            return VOEstimate(
                timestamp_s=t_s,
                dt_s=dt_prev,
                valid=False,
                height_valid=False,
                height_m=h_val,
                vel_body_mps=np.zeros(3, dtype=np.float64),
                vel_ned_mps=np.zeros(3, dtype=np.float64),
                pos_ned_m=self._pos_ned.copy(),
                num_features=int(len(self._anc_pts)) if self._anc_pts is not None else 0,
                num_inliers=0,
                inlier_ratio=0.0,
                median_flow_px=0.0,
                confidence=0.0,
                keyframe_reset=False,
                status="HEIGHT_INVALID",
                vo_ms=float((time.perf_counter() - t0) * 1000.0),
                vel_timestamp_s=t_s,
                vel_std_mps=vel_std,
                pos_std_m=pos_std,
                time_offset_ms=fixed_toff_ms,
                kf_age_s=max(0.0, t_s - self._anc_t_s),
                reg_inliers=0,
            )

        if self._pending_yaw_reanchor:
            pts_yaw = self._detect_features(y_plane)
            if pts_yaw is not None and len(pts_yaw) >= self.vo_cfg.min_inliers:
                self._pending_yaw_reanchor = False
                self._set_anchor(y_plane, pts_yaw, att, h_val, t_s, self._pos_ned[:2])
                self._prev_raw_pos_ne = self._pos_ned[:2].copy()

        reg_ok, d_ne, n_inl, overlap, res_px, flow_px = self._register_to_anchor(y_plane, att, h_val)
        n_anc = int(len(self._anc_pts)) if self._anc_pts is not None else 0
        self._sigma_px = float(np.clip(0.85 * self._sigma_px + 0.15 * res_px, 0.25, 3.0))

        raw_pos_ne = (self._anc_pos_ne + d_ne) if reg_ok else None
        anc_age_s = max(0.0, t_s - self._anc_t_s)

        # Local frame-to-frame registration noise goes to KF (never pollute velocity gain with handoff/age drift!)
        ray_floor_m = (0.70 * max(0.5, h_val)) / max(1.0, self._f_eff_px)
        sigma_pos_local = max(
            ray_floor_m,
            (self._sigma_px * max(0.5, h_val)) / (max(1.0, self._f_eff_px) * math.sqrt(max(2.0, float(n_inl) / 10.0))),
        )
        # Speed-adaptive per-frame step cap: stays strictly at 0.19 m in hover/slow flight
        # (rejects pixel glitches <= 5.7 m/s), while scaling smoothly up to max_speed_mps (25 m/s)
        # so fast 40-70 km/h runs never choke the Kalman filter (fixes 2026-12-26_12-02-29.bin).
        prev_spd_est = float(np.linalg.norm(self._kalman.v))
        max_step_adapt_m = max(
            0.19,
            min(
                self._kalman.max_speed_mps * max(dt_prev, 0.033) + 0.08,
                prev_spd_est * 1.35 * max(dt_prev, 0.033) + 0.08,
            ),
        )
        p_f, v_f, pos_std, vel_std, rejected = self._kalman.step(
            dt_s=dt_prev,
            z_pos_ne=raw_pos_ne,
            sigma_pos_m=float(sigma_pos_local),
            meas_valid=reg_ok,
            max_step_m=max_step_adapt_m,
        )
        # Honest global position covariance includes hand-off & anchor age growth
        pos_std = float(np.clip(pos_std + 0.012 * self._handoff_count + 0.004 * min(30.0, anc_age_s), 0.06, 15.0))
        # Compute hover residual BEFORE overwriting _last_good_d_ne
        is_hover = float(math.hypot(float(v_f[0]), float(v_f[1]))) < 0.25 and flow_px < 2.0
        hold_error_cm = (
            float(100.0 * math.hypot(float(d_ne[0] - (p_f[0] - self._anc_pos_ne[0])), float(d_ne[1] - (p_f[1] - self._anc_pos_ne[1]))))
            if (is_hover and reg_ok)
            else 0.0
        )
        raw_vel_ne = v_f.copy()
        if reg_ok and not rejected and raw_pos_ne is not None:
            if self._prev_raw_pos_ne is not None and dt_prev > 0.005:
                raw_vel_ne = (raw_pos_ne - self._prev_raw_pos_ne) / dt_prev
            self._prev_raw_pos_ne = raw_pos_ne.copy()
            self._last_good_d_ne = d_ne.copy()

        self._pos_ned = np.array([float(p_f[0]), float(p_f[1]), -h_val], dtype=np.float64)
        accel_mps2 = float(np.linalg.norm(v_f - self._prev_vel_ne)) / max(0.015, dt_prev) if self._prev_t_s > 0.0 else 0.0
        self._prev_accel_mps2 = 0.7 * self._prev_accel_mps2 + 0.3 * min(20.0, accel_mps2)
        self._prev_vel_ne = v_f.copy()
        self._vel_ned = np.array([float(v_f[0]), float(v_f[1]), 0.0], dtype=np.float64)
        self._prev_t_s = t_s

        # Convert filtered NED velocity -> body FRD
        yaw1 = float(att[2])
        cy1, sy1 = math.cos(yaw1), math.sin(yaw1)
        vel_body = np.array(
            [
                cy1 * float(v_f[0]) + sy1 * float(v_f[1]),
                -sy1 * float(v_f[0]) + cy1 * float(v_f[1]),
                0.0,
            ],
            dtype=np.float64,
        )
        raw_vel_body_x = cy1 * float(raw_vel_ne[0]) + sy1 * float(raw_vel_ne[1])
        raw_vel_body_y = -sy1 * float(raw_vel_ne[0]) + cy1 * float(raw_vel_ne[1])
        self._rot_vel_body_ema = 0.55 * self._rot_vel_body_ema + 0.45 * np.array([raw_vel_body_x, raw_vel_body_y], dtype=np.float64)

        # Rolling pitch/roll-rate correlation on zero-lag body velocity (avoids KF phase-shift false alarms)
        if gyro_rad_s is not None and len(gyro_rad_s) >= 2 and np.all(np.isfinite(gyro_rad_s[:2])):
            self._rot_hist.append((float(self._rot_vel_body_ema[0]), float(self._rot_vel_body_ema[1]), float(gyro_rad_s[1]), float(gyro_rad_s[0])))
            if len(self._rot_hist) >= 20:
                rh = np.asarray(self._rot_hist, dtype=np.float64)
                # High-pass remove slow linear velocity trend so steady motion doesn't masquerade as tilt rate
                vx_hp = rh[:, 0] - float(np.mean(rh[:, 0]))
                vy_hp = rh[:, 1] - float(np.mean(rh[:, 1]))
                gq = rh[:, 2] - float(np.mean(rh[:, 2]))
                gp = rh[:, 3] - float(np.mean(rh[:, 3]))
                c_p = abs(float(np.corrcoef(vx_hp, gq)[0, 1])) if (np.std(vx_hp) > 0.025 and np.std(gq) > 0.015) else 0.0
                c_r = abs(float(np.corrcoef(vy_hp, gp)[0, 1])) if (np.std(vy_hp) > 0.025 and np.std(gp) > 0.015) else 0.0
                self._rot_corr = float(max(c_p, c_r))

        # Keep anchor fixed in hover while overlap > ~60% & inliers high; hand over on motion, vertical zoom (>=12% H), or low inliers
        min_ov = float(getattr(self.vo_cfg, "anchor_min_overlap", 0.60))
        min_reg_inl = int(getattr(self.vo_cfg, "anchor_min_inliers", 25))
        move_thresh_px = float(getattr(self.vo_cfg, "anchor_handoff_move_px", 4.0))
        speed_now = float(np.hypot(v_f[0], v_f[1]))
        gyro_mag = float(np.linalg.norm(gyro_rad_s[:2])) if (gyro_rad_s is not None and len(gyro_rad_s) >= 2 and np.all(np.isfinite(gyro_rad_s[:2]))) else 0.0
        moving_from_anchor = (flow_px >= move_thresh_px and speed_now >= 0.45) or speed_now >= 0.70
        h_change_frac = abs(h_val - self._anc_h_m) / max(1.0, self._anc_h_m) if self._anc_h_m > 0.0 else 0.0

        kf_reset = False
        need_handoff = (
            (not reg_ok and self._kalman.consec_rejections >= 4)
            or (h_change_frac >= 0.12 and anc_age_s >= 0.5)
            or (n_inl < min_reg_inl and anc_age_s >= 0.5)
            or (moving_from_anchor and overlap <= min_ov)
        )
        if need_handoff:
            fresh_pts = self._detect_features(y_plane)
            if fresh_pts is not None and len(fresh_pts) >= self.vo_cfg.min_inliers:
                anchor_handoff_ne = raw_pos_ne if (reg_ok and not rejected and raw_pos_ne is not None) else self._pos_ned[:2]
                self._set_anchor(y_plane, fresh_pts, att, h_val, t_s, anchor_handoff_ne)
                if not reg_ok or rejected:
                    self._prev_raw_pos_ne = np.array(anchor_handoff_ne[:2], dtype=np.float64)
                self._handoff_count += 1
                kf_reset = True

        # SNR, honest W4 velocity uncertainty (floor 0.15 m/s), hover error (cm), and status
        snr = float(max(0.5, flow_px) / max(0.25, self._sigma_px))
        inlier_ratio = float(n_inl / max(1, n_anc))
        c_reg = min(1.0, float(n_inl) / max(20.0, float(min_reg_inl)))
        c_ov = float(np.clip(overlap / max(0.3, min_ov), 0.1, 1.0))
        c_snr = float(np.clip(snr / 6.0, 0.15, 1.0))
        c_rot = max(0.25, 1.0 - max(0.0, self._rot_corr - 0.25))
        conf = float(np.clip((0.35 * c_reg + 0.25 * c_ov + 0.25 * c_snr + 0.15 * c_rot), 0.0, 1.0))
        if rejected:
            conf *= 0.65

        # W4 honest sigma_v from SNR, inliers, speed, rotation rate/correlation, accel, and height (floor 0.15 m/s).
        # Note: ArduPilot ODOMETRY ignores velocity_covariance and uses VISO_VEL_M_NSE (with quality only gating
        # VISO_QUAL_MIN), whereas VISION_SPEED_ESTIMATE passes velocity covariance directly. Kept here for
        # honest diagnostics, quality gating, and optional VISION_POSITION_SPEED output.
        ray_vel_noise = (self._sigma_px * max(0.5, h_val)) / (max(1.0, self._f_eff_px) * max(0.08, self._kalman.tau_s))
        rot_corr_pen = 1.80 * max(0.0, float(self._rot_corr) - 0.25)
        tilt_rate_pen = 0.65 * max(0.0, gyro_mag - 0.18)
        sigma_v_w4 = float(
            max(
                0.15,
                vel_std,
                ray_vel_noise * (1.0 / max(0.35, c_reg)),
            )
            + 0.04 * speed_now
            + 0.22 * min(gyro_mag, 0.18)
            + tilt_rate_pen
            + rot_corr_pen
            + 0.03 * self._prev_accel_mps2
            + (0.45 if (not reg_ok or rejected) else 0.0)
        )
        vel_std = float(np.clip(sigma_v_w4, 0.15, 5.0))

        status = "ANCHOR_FALLBACK" if rejected else ("ANCHOR_HOVER" if is_hover else "ANCHOR_REG")
        vo_ms = (time.perf_counter() - t0) * 1000.0
        return VOEstimate(
            timestamp_s=t_s,
            dt_s=dt_prev,
            valid=bool(reg_ok or self._kalman.consec_rejections <= 3),
            height_valid=True,
            height_m=h_val,
            vel_body_mps=vel_body,
            vel_ned_mps=self._vel_ned.copy(),
            pos_ned_m=self._pos_ned.copy(),
            num_features=n_anc,
            num_inliers=n_inl,
            inlier_ratio=inlier_ratio,
            median_flow_px=flow_px,
            confidence=conf,
            keyframe_reset=kf_reset,
            status=status,
            vo_ms=float(vo_ms),
            vel_timestamp_s=t_s,
            baseline_dt_s=float(self._kalman.tau_s),
            vel_std_mps=vel_std,
            pos_growth_m=max(0.0, pos_std - 0.35),
            snr=snr,
            pixel_noise_px=float(self._sigma_px),
            rot_corr=float(self._rot_corr),
            time_offset_ms=fixed_toff_ms,
            kf_age_s=anc_age_s,
            kf_dist_m=float(np.hypot(self._pos_ned[0], self._pos_ned[1])),
            pos_std_m=pos_std,
            reg_inliers=n_inl,
            hold_error_cm=hold_error_cm,
            vel_lag_ms=0.0,
        )


@dataclass
class RolloutDecision:
    selected_name: str  # "legacy" or "new"
    selected_est: Optional[VOEstimate]
    bump_reset_counter: bool
    event_reason: Optional[str] = None


class RolloutController:
    """Manages safe parallel shadow execution, continuity gating, and auto-fallback.

    Always keeps the legacy estimator driving FC ODOMETRY by default unless
    `allow_promote=True` AND continuity checks pass. Any switch between
    estimators requests `reset_counter++` so EKF never sees silent alignment jumps.
    """

    def __init__(
        self,
        allow_promote: bool = False,
        continuity_streak_required: int = 15,
        min_reg_inliers: int = 15,
        max_step_m: float = 0.20,
        soft_fallback_streak: int = 8,
    ) -> None:
        self.allow_promote = bool(allow_promote)
        self.continuity_streak_required = int(max(3, continuity_streak_required))
        self.min_reg_inliers = int(max(8, min_reg_inliers))
        self.max_step_m = float(max(0.05, max_step_m))
        self.soft_fallback_streak = int(max(1, soft_fallback_streak))

        self.active_name: str = "legacy"
        self._new_good_streak: int = 0
        self._soft_bad_streak: int = 0
        self._prev_new_pos: Optional[np.ndarray] = None
        self.fallback_count: int = 0
        self.last_fallback_reason: str = ""

    def select(
        self,
        legacy_est: Optional[VOEstimate],
        new_est: Optional[VOEstimate],
        lock_active: bool = False,
    ) -> RolloutDecision:
        """Select estimator output cleanly with hysteresis against single-frame chatter."""
        hard_fail = False
        soft_fail = False
        fail_reason = ""
        if new_est is not None and new_est.valid and new_est.height_valid:
            step_ok = True
            if self._prev_new_pos is not None:
                step_m = float(np.hypot(new_est.pos_ned_m[0] - self._prev_new_pos[0], new_est.pos_ned_m[1] - self._prev_new_pos[1]))
                dt_eff = max(0.033, float(getattr(new_est, "dt_s", 0.033) or 0.033))
                vel_spd = float(np.hypot(float(new_est.vel_ned_mps[0]), float(new_est.vel_ned_mps[1])))
                # Match AnchorRegistrationVIO speed-adaptive cap so fast flight (>6 m/s) never
                # triggers a false NEW->LEGACY fallback (fixes W2 spike in 2026-12-26_13-28-41.bin).
                eff_max_step = max(
                    self.max_step_m * min(3.0, dt_eff / 0.035),
                    min(25.0 * dt_eff + 0.12, vel_spd * 1.45 * dt_eff + 0.12),
                )
                if step_m > eff_max_step:
                    step_ok = False
                    hard_fail = True
                    fail_reason = f"step={step_m:.3f}m>{eff_max_step:.2f}m"
            self._prev_new_pos = new_est.pos_ned_m[:2].copy()
            if not step_ok:
                pass
            elif new_est.reg_inliers < self.min_reg_inliers and new_est.status != "ANCHOR_INIT":
                soft_fail = True
                fail_reason = f"reg_inliers={new_est.reg_inliers}<{self.min_reg_inliers}"
            elif new_est.status == "ANCHOR_FALLBACK":
                soft_fail = True
                fail_reason = "outlier_fallback"
            elif (
                new_est.rot_corr >= 0.75
                and new_est.reg_inliers < max(self.min_reg_inliers, 40)
                and (legacy_est is None or float(legacy_est.rot_corr) + 0.15 < new_est.rot_corr)
            ):
                soft_fail = True
                fail_reason = f"rot_corr={new_est.rot_corr:.2f}"
        else:
            hard_fail = True
            fail_reason = "new_invalid" if new_est is not None else "new_none"
            self._prev_new_pos = None

        new_ok = not (hard_fail or soft_fail)
        if new_ok:
            self._new_good_streak += 1
            self._soft_bad_streak = 0
        else:
            self._new_good_streak = 0
            self._soft_bad_streak = (self._soft_bad_streak + 1) if soft_fail else self.soft_fallback_streak

        if self.active_name == "new":
            # While active in VPS Set 3, suppress non-fatal soft fallbacks to prevent mid-flight 1-2m raw jumps
            should_fallback = hard_fail or (not lock_active and self._soft_bad_streak >= self.soft_fallback_streak)
            if should_fallback and legacy_est is not None and legacy_est.valid:
                self.active_name = "legacy"
                self.fallback_count += 1
                self.last_fallback_reason = fail_reason
                self._soft_bad_streak = 0
                return RolloutDecision(
                    selected_name="legacy",
                    selected_est=legacy_est,
                    bump_reset_counter=True,
                    event_reason=f"NEW->LEGACY fallback ({fail_reason})",
                )
            return RolloutDecision("new", new_est, False, None)

        # Currently on legacy (never promote mid-VPS Set 3)
        continuity_ok = (
            not lock_active
            and self.allow_promote
            and new_ok
            and (self._new_good_streak >= self.continuity_streak_required)
            and (legacy_est is None or legacy_est.valid)
        )
        if continuity_ok and new_est is not None:
            self.active_name = "new"
            return RolloutDecision(
                selected_name="new",
                selected_est=new_est,
                bump_reset_counter=True,
                event_reason=f"LEGACY->NEW promoted (streak={self._new_good_streak}, reg={new_est.reg_inliers})",
            )

        return RolloutDecision("legacy", legacy_est, False, None)
