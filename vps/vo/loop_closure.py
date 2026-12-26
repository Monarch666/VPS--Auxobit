"""W6 Visual Loop Closure, Return-to-Takeoff Relocalization, and 2D Pose Graph Solver.

Runs heavy ORB extraction / matching / 2D Gauss-Newton optimization in a
dedicated non-blocking background worker process (1-5 Hz) so real-time VO on Pi 4
stays >= 25 fps with zero stalls. Operates in SHADOW MODE by default unless
`loop_closure_apply=True`.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import logging
import math
import multiprocessing as mp
import queue
import time
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger("VPS.LoopClosure")

# Reject reason numeric codes for MAVLink LC_REJ logging
LC_REJ_NONE = 0
LC_REJ_LOW_TEXTURE = 1
LC_REJ_NO_CANDIDATE = 2
LC_REJ_LOW_INLIERS = 3
LC_REJ_LOW_RATIO = 4
LC_REJ_TEMPORAL_MISMATCH = 5
LC_REJ_PLAUSIBILITY = 6
LC_REJ_YAW_LOCK = 7


def _extract_north_aligned_orb(
    y_plane: np.ndarray,
    yaw_rad: float,
    height_m: float,
    f_eff_px: float,
    patch_size: int = 200,
    ref_gsd_m_px: float = 0.12,
    max_orb: int = 300,
    orb: Optional[cv2.ORB] = None,
    use_clahe: bool = True,
    clahe: Optional[cv2.CLAHE] = None,
    mask_tl_w_frac: float = 0.0,
    mask_tl_h_frac: float = 0.0,
) -> Tuple[bool, Optional[np.ndarray], Optional[np.ndarray]]:
    """Warp downward frame into a North-aligned, common-GSD grayscale patch and extract ORB.

    Patch axes:
      +x (col) -> East (m = x_px * ref_gsd_m_px)
      -y (row) -> North (m = -y_px * ref_gsd_m_px)
    Returns `(texture_ok, pts_ne_m (N, 2) where [North, East], descriptors (N, 32))`.
    """
    if y_plane is None or y_plane.ndim != 2 or height_m < 0.5 or f_eff_px < 10.0:
        return False, None, None

    h_img, w_img = y_plane.shape[:2]
    cur_gsd = float(height_m) / float(f_eff_px)  # m/px in input image
    scale = float(np.clip(cur_gsd / max(0.02, ref_gsd_m_px), 0.35, 2.8))

    # Rotate by -(yaw_rad + mount_offset) so patch-up (-row) = North and patch-right (+col) = East.
    cx_in, cy_in = 0.5 * w_img, 0.5 * h_img
    c_out = 0.5 * patch_size
    ang_deg = -math.degrees(float(yaw_rad))
    M = cv2.getRotationMatrix2D((cx_in, cy_in), ang_deg, scale)
    M[0, 2] += c_out - cx_in
    M[1, 2] += c_out - cy_in

    patch = cv2.warpAffine(y_plane, M, (patch_size, patch_size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    # Reject uniform / low-texture frames cleanly on RAW patch (before CLAHE).
    # Hazy outdoor frames can have raw_std ~ 9.5 while retaining strong gradients (~23),
    # so keep std floor at 5.0 and let mean_grad < 4.5 block smooth/blurry frames.
    patch_std = float(np.std(patch))
    if patch_std < 5.0:
        return False, None, None
    gx = cv2.Sobel(patch, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(patch, cv2.CV_32F, 0, 1, ksize=3)
    mean_grad = float(np.mean(np.abs(gx) + np.abs(gy)))
    if mean_grad < 4.5:
        return False, None, None

    orb_mask: Optional[np.ndarray] = None
    if mask_tl_w_frac > 0.0 and mask_tl_h_frac > 0.0:
        mw = int(round(w_img * float(mask_tl_w_frac)))
        mh = int(round(h_img * float(mask_tl_h_frac)))
        if mw > 0 and mh > 0:
            src_mask = np.full((h_img, w_img), 255, dtype=np.uint8)
            src_mask[:mh, :mw] = 0
            orb_mask = cv2.warpAffine(
                src_mask,
                M,
                (patch_size, patch_size),
                flags=cv2.INTER_NEAREST,
                borderValue=255,
            )

    orb_patch = patch
    if use_clahe:
        eq = clahe if clahe is not None else cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        orb_patch = eq.apply(patch)

    det = orb if orb is not None else cv2.ORB_create(nfeatures=int(max_orb))
    kps, des = det.detectAndCompute(orb_patch, orb_mask)
    if des is None or kps is None or len(kps) < 12:
        return False, None, None

    kps = kps[:max_orb]
    des = des[:max_orb]
    xy_px = np.array([kp.pt for kp in kps], dtype=np.float32)
    # Convert pixel coords relative to patch center into meters [North, East]
    east_m = (xy_px[:, 0] - c_out) * ref_gsd_m_px
    north_m = -(xy_px[:, 1] - c_out) * ref_gsd_m_px
    pts_ne = np.stack([north_m, east_m], axis=1).astype(np.float32)
    return True, pts_ne, des


def solve_pose_graph_2d(
    odom_poses_ne: List[np.ndarray],
    loop_edges: List[Tuple[int, int, np.ndarray, float]],
    iterations: int = 8,
    anchor_weight: float = 10.0,
    odom_weight: float = 4.0,
) -> List[np.ndarray]:
    """Solve small 2D pose graph (translation nodes + odometry edges + loop edges) via Gauss-Newton.

    Nodes 0 is lightly anchored (`anchor_weight`), adjacent odometry edges keep relative
    displacements consistent, and verified `loop_edges = (i, j, measured_pj_minus_pi, weight)`
    pull the trajectory into global consistency.
    """
    n = len(odom_poses_ne)
    if n == 0 or not loop_edges:
        return [p.copy() for p in odom_poses_ne]

    x = np.vstack([np.asarray(p[:2], dtype=np.float64) for p in odom_poses_ne])  # (n, 2)
    x0 = x.copy()
    odom_deltas = [x0[i + 1] - x0[i] for i in range(n - 1)]

    # Build normal equations H * dx = b independently on N and E (decoupled 2D translation linear-least-squares / GN)
    for _ in range(max(1, iterations)):
        H = np.zeros((n, n), dtype=np.float64)
        b_n = np.zeros(n, dtype=np.float64)
        b_e = np.zeros(n, dtype=np.float64)

        # Anchor node 0 prior
        H[0, 0] += anchor_weight
        b_n[0] += anchor_weight * (x0[0, 0] - x[0, 0])
        b_e[0] += anchor_weight * (x0[0, 1] - x[0, 1])

        # Odometry edges (i -> i+1)
        for i in range(n - 1):
            d = odom_deltas[i]
            err = d - (x[i + 1] - x[i])
            H[i, i] += odom_weight
            H[i + 1, i + 1] += odom_weight
            H[i, i + 1] -= odom_weight
            H[i + 1, i] -= odom_weight
            b_n[i] -= odom_weight * err[0]
            b_n[i + 1] += odom_weight * err[0]
            b_e[i] -= odom_weight * err[1]
            b_e[i + 1] += odom_weight * err[1]

        # Loop edges (i -> j): measured (x[j] - x[i]) ~= rel_ij
        for i, j, rel_ij, w in loop_edges:
            if not (0 <= i < n and 0 <= j < n and i != j):
                continue
            err = np.asarray(rel_ij[:2], dtype=np.float64) - (x[j] - x[i])
            H[i, i] += w
            H[j, j] += w
            H[i, j] -= w
            H[j, i] -= w
            b_n[i] -= w * err[0]
            b_n[j] += w * err[0]
            b_e[i] -= w * err[1]
            b_e[j] += w * err[1]

        # Tiny ridge for strict conditioning
        H[np.diag_indices(n)] += 1e-6
        dn = np.linalg.solve(H, b_n)
        de = np.linalg.solve(H, b_e)
        x[:, 0] += dn
        x[:, 1] += de
        if max(float(np.max(np.abs(dn))), float(np.max(np.abs(de)))) < 1e-4:
            break

    return [x[i].copy() for i in range(n)]


@dataclass
class LoopKeyframe:
    kf_id: int
    t_s: float
    pose_ne: np.ndarray        # Estimated world [N, E] at creation
    yaw_rad: float
    height_m: float
    pos_std_m: float
    offset_ne: np.ndarray      # Alignment offset in effect
    path_dist_m: float
    is_takeoff: bool
    pts_ne_m: np.ndarray       # (M, 2) North/East meters relative to patch center
    des: np.ndarray            # (M, 32) ORB binary descriptors


@dataclass(frozen=True)
class LoopClosureResult:
    accepted: bool
    lc_n: int
    lc_inl: int
    lc_inlier_ratio: float
    lc_err_m: float
    lc_rej: int
    matched_kf_id: int
    correction_ne: np.ndarray         # Suggested global correction [dN, dE] (add to raw/aligned pose)
    takeoff_reloc_err_m: float        # Residual when matched to takeoff keyframe (-1 if N/A)
    reason: str


class LoopClosureEngine:
    """Memory-capped ORB + RANSAC + 2D pose-graph loop closure engine."""

    def __init__(
        self,
        max_keyframes: int = 500,
        max_orb_features: int = 300,
        kf_min_dist_m: float = 4.0,
        kf_min_dt_s: float = 5.0,
        min_time_gap_s: float = 15.0,
        min_path_gap_m: float = 8.0,
        height_tol_frac: float = 0.30,
        min_inliers: int = 40,
        min_inlier_ratio: float = 0.50,
        consistency_radius_m: float = 1.0,
        plausibility_sigma_k: float = 3.0,
        ref_gsd_m_px: float = 0.12,
        patch_size: int = 200,
        use_clahe: bool = True,
        mask_tl_w_frac: float = 0.0,
        mask_tl_h_frac: float = 0.0,
    ) -> None:
        self.max_keyframes = int(max(20, max_keyframes))
        self.max_orb_features = int(max(50, min(500, max_orb_features)))
        self.kf_min_dist_m = float(max(0.5, kf_min_dist_m))
        self.kf_min_dt_s = float(max(0.5, kf_min_dt_s))
        self.min_time_gap_s = float(max(1.0, min_time_gap_s))
        self.min_path_gap_m = float(max(1.0, min_path_gap_m))
        self.height_tol_frac = float(np.clip(height_tol_frac, 0.05, 0.60))
        self.min_inliers = int(max(8, min_inliers))
        self.min_inlier_ratio = float(np.clip(min_inlier_ratio, 0.15, 0.95))
        self.consistency_radius_m = float(max(0.2, consistency_radius_m))
        self.plausibility_sigma_k = float(max(1.5, plausibility_sigma_k))
        self.ref_gsd_m_px = float(max(0.03, ref_gsd_m_px))
        self.patch_size = int(max(96, min(320, patch_size)))
        self.use_clahe = bool(use_clahe)
        self.mask_tl_w_frac = float(max(0.0, min(0.5, mask_tl_w_frac)))
        self.mask_tl_h_frac = float(max(0.0, min(0.5, mask_tl_h_frac)))

        self._orb = cv2.ORB_create(nfeatures=self.max_orb_features)
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)) if self.use_clahe else None
        self._bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        self.keyframes: List[LoopKeyframe] = []
        self._next_kf_id: int = 1
        self._last_kf_pose: Optional[np.ndarray] = None
        self._last_kf_t_s: float = -1e9
        self._total_path_dist_m: float = 0.0
        self._prev_query_pose: Optional[np.ndarray] = None

        self.loop_edges: List[Tuple[int, int, np.ndarray, float]] = []
        self.accepted_count: int = 0
        self.rejected_count: int = 0
        self.false_positive_checks: int = 0
        self._recent_fixes: Deque[Tuple[float, np.ndarray]] = deque(maxlen=3)
        self._global_corr_ne = np.zeros(2, dtype=np.float64)

    def _prune_db_if_needed(self) -> None:
        while len(self.keyframes) > self.max_keyframes:
            # Never prune permanent takeoff keyframes
            drop_idx = next((idx for idx, kf in enumerate(self.keyframes) if not kf.is_takeoff), None)
            if drop_idx is None:
                drop_idx = 0
            self.keyframes.pop(drop_idx)

    def process_frame(
        self,
        y_plane: np.ndarray,
        t_s: float,
        pose_ne: np.ndarray,
        yaw_rad: float,
        height_m: float,
        f_eff_px: float,
        pos_std_m: float,
        offset_ne: np.ndarray,
        yaw_jump_active: bool = False,
        drift_sigma_m: float = 1.5,
    ) -> LoopClosureResult:
        """Attempt loop closure against eligible keyframes and optionally append current keyframe."""
        pose_2 = np.asarray(pose_ne[:2], dtype=np.float64)
        off_2 = np.asarray(offset_ne[:2], dtype=np.float64)

        if self._prev_query_pose is not None:
            step = float(np.linalg.norm(pose_2 - self._prev_query_pose))
            if step < 25.0:
                self._total_path_dist_m += step
        self._prev_query_pose = pose_2.copy()

        tex_ok, pts_ne_m, des = _extract_north_aligned_orb(
            y_plane=y_plane,
            yaw_rad=yaw_rad,
            height_m=height_m,
            f_eff_px=f_eff_px,
            patch_size=self.patch_size,
            ref_gsd_m_px=self.ref_gsd_m_px,
            max_orb=self.max_orb_features,
            orb=self._orb,
            use_clahe=self.use_clahe,
            clahe=self._clahe,
            mask_tl_w_frac=self.mask_tl_w_frac,
            mask_tl_h_frac=self.mask_tl_h_frac,
        )
        if not tex_ok or pts_ne_m is None or des is None:
            return LoopClosureResult(
                accepted=False,
                lc_n=self.accepted_count,
                lc_inl=0,
                lc_inlier_ratio=0.0,
                lc_err_m=float(np.linalg.norm(self._global_corr_ne)),
                lc_rej=LC_REJ_LOW_TEXTURE,
                matched_kf_id=-1,
                correction_ne=self._global_corr_ne.copy(),
                takeoff_reloc_err_m=-1.0,
                reason="LOW_TEXTURE",
            )

        # Insert keyframe if spacing criteria met (and mark takeoff keyframes >= 3 m permanently)
        should_add_kf = False
        if not self.keyframes:
            should_add_kf = True
        else:
            d_last = float(np.linalg.norm(pose_2 - self._last_kf_pose)) if self._last_kf_pose is not None else 999.0
            dt_last = float(t_s) - self._last_kf_t_s
            if d_last >= self.kf_min_dist_m or dt_last >= self.kf_min_dt_s:
                should_add_kf = True

        if should_add_kf:
            has_takeoff = any(k.is_takeoff for k in self.keyframes)
            is_to = (not has_takeoff and 3.0 <= height_m <= 12.0) or (len(self.keyframes) < 3 and height_m >= 3.0)
            kf = LoopKeyframe(
                kf_id=self._next_kf_id,
                t_s=float(t_s),
                pose_ne=pose_2.copy(),
                yaw_rad=float(yaw_rad),
                height_m=float(height_m),
                pos_std_m=float(pos_std_m),
                offset_ne=off_2.copy(),
                path_dist_m=self._total_path_dist_m,
                is_takeoff=is_to,
                pts_ne_m=pts_ne_m.copy(),
                des=des.copy(),
            )
            self._next_kf_id += 1
            self.keyframes.append(kf)
            self._last_kf_pose = pose_2.copy()
            self._last_kf_t_s = float(t_s)
            self._prune_db_if_needed()

        if yaw_jump_active:
            return LoopClosureResult(
                accepted=False,
                lc_n=self.accepted_count,
                lc_inl=0,
                lc_inlier_ratio=0.0,
                lc_err_m=float(np.linalg.norm(self._global_corr_ne)),
                lc_rej=LC_REJ_YAW_LOCK,
                matched_kf_id=-1,
                correction_ne=self._global_corr_ne.copy(),
                takeoff_reloc_err_m=-1.0,
                reason="YAW_JUMP_LOCK",
            )

        # Select candidate keyframes within k*sigma radius, +/-30% height, and minimum time/path gap
        search_r = max(8.0, self.plausibility_sigma_k * max(float(pos_std_m), float(drift_sigma_m), 1.5))
        candidates: List[Tuple[int, float, LoopKeyframe]] = []
        for idx, kf in enumerate(self.keyframes):
            dt_gap = float(t_s) - kf.t_s
            dp_gap = self._total_path_dist_m - kf.path_dist_m
            if dt_gap < self.min_time_gap_s or dp_gap < self.min_path_gap_m:
                continue
            h_diff_frac = abs(float(height_m) - kf.height_m) / max(1.0, kf.height_m)
            if h_diff_frac > self.height_tol_frac:
                continue
            dist_m = float(np.linalg.norm(pose_2 - kf.pose_ne))
            if dist_m <= search_r or (kf.is_takeoff and dist_m <= max(search_r, 12.0)):
                candidates.append((idx, dist_m - (2.0 if kf.is_takeoff else 0.0), kf))

        if not candidates:
            return LoopClosureResult(
                accepted=False,
                lc_n=self.accepted_count,
                lc_inl=0,
                lc_inlier_ratio=0.0,
                lc_err_m=float(np.linalg.norm(self._global_corr_ne)),
                lc_rej=LC_REJ_NO_CANDIDATE,
                matched_kf_id=-1,
                correction_ne=self._global_corr_ne.copy(),
                takeoff_reloc_err_m=-1.0,
                reason="NO_CANDIDATE",
            )

        candidates.sort(key=lambda x: x[1])
        best_inl = 0
        best_rat = 0.0
        best_rej = LC_REJ_LOW_INLIERS
        best_reason = "LOW_INLIERS"

        for cand_idx, _, kf in candidates[:4]:
            matches_knn = self._bf.knnMatch(des, kf.des, k=2)
            good = []
            for pair in matches_knn:
                if len(pair) == 2:
                    m1, m2 = pair
                    if m1.distance < 0.75 * m2.distance:
                        good.append(m1)
            if len(good) < self.min_inliers:
                best_inl = max(best_inl, len(good))
                best_rej = LC_REJ_LOW_INLIERS
                best_reason = f"LOW_GOOD({len(good)}<{self.min_inliers})"
                continue

            cur_m = np.array([pts_ne_m[m.queryIdx] for m in good], dtype=np.float32)
            kf_m = np.array([kf.pts_ne_m[m.trainIdx] for m in good], dtype=np.float32)
            reproj_m = max(0.35, 0.03 * float(height_m))
            M_aff, inl_mask = cv2.estimateAffinePartial2D(
                cur_m.reshape(-1, 1, 2),
                kf_m.reshape(-1, 1, 2),
                method=cv2.RANSAC,
                ransacReprojThreshold=float(reproj_m),
                maxIters=300,
                confidence=0.995,
                refineIters=15,
            )
            if M_aff is None or inl_mask is None:
                continue
            inl = inl_mask.ravel().astype(bool)
            n_inl = int(np.sum(inl))
            inlier_rat = float(n_inl) / max(1.0, float(len(good)))
            fit_scale = float(math.hypot(float(M_aff[0, 0]), float(M_aff[1, 0])))
            if not (0.85 <= fit_scale <= 1.15):
                best_rej = LC_REJ_LOW_RATIO
                best_reason = f"BAD_SCALE({fit_scale:.2f})"
                continue

            best_inl = max(best_inl, n_inl)
            best_rat = max(best_rat, inlier_rat)
            if n_inl < self.min_inliers:
                best_rej = LC_REJ_LOW_INLIERS
                best_reason = f"LOW_INL({n_inl}<{self.min_inliers})"
                continue
            if inlier_rat < self.min_inlier_ratio:
                best_rej = LC_REJ_LOW_RATIO
                best_reason = f"LOW_RAT({inlier_rat:.2f}<{self.min_inlier_ratio:.2f})"
                continue

            # Compute measured drone displacement relative to KF center using fitted affine rotation
            # so slow FC yaw/compass drift between keyframes does not bias translation:
            # Ground feature stationary -> p_kf_m = R * p_cur_m + d_drone_rel_kf
            r_aff = M_aff[:, :2].astype(np.float64)
            d_rel = np.mean(kf_m[inl].astype(np.float64) - (cur_m[inl].astype(np.float64) @ r_aff.T), axis=0)
            measured_pose_ne = kf.pose_ne + d_rel
            corr_raw = measured_pose_ne - pose_2
            corr_norm = float(np.linalg.norm(corr_raw))

            plaus_lim = max(2.0, self.plausibility_sigma_k * max(1.0, float(drift_sigma_m)))
            if corr_norm > plaus_lim:
                best_rej = LC_REJ_PLAUSIBILITY
                best_reason = f"PLAUSIBILITY({corr_norm:.2f}>{plaus_lim:.2f}m)"
                self.rejected_count += 1
                continue

            # 2-of-3 consecutive consistency check within 1.0 m
            self._recent_fixes.append((float(t_s), corr_raw.copy()))
            agree_count = sum(
                1
                for ts_prev, c_prev in self._recent_fixes
                if (float(t_s) - ts_prev) <= 6.0 and float(np.linalg.norm(c_prev - corr_raw)) <= self.consistency_radius_m
            )
            if agree_count < 2:
                best_rej = LC_REJ_TEMPORAL_MISMATCH
                best_reason = f"NEED_2OF3({agree_count}/2)"
                continue

            # Verified Loop Closure! Add loop edge & optimize small 2D pose graph
            cur_idx = len(self.keyframes) - 1
            if cur_idx > cand_idx:
                self.loop_edges.append((cand_idx, cur_idx, d_rel.copy(), 6.0))
                if len(self.loop_edges) > 64:
                    self.loop_edges = self.loop_edges[-64:]
                nodes = [k.pose_ne for k in self.keyframes]
                opt_nodes = solve_pose_graph_2d(nodes, self.loop_edges)
                corr_opt = opt_nodes[-1] - self.keyframes[-1].pose_ne
                if float(np.linalg.norm(corr_opt)) <= plaus_lim:
                    corr_raw = corr_opt

            self.accepted_count += 1
            self._global_corr_ne = corr_raw.copy()
            to_err = corr_norm if kf.is_takeoff else -1.0
            return LoopClosureResult(
                accepted=True,
                lc_n=self.accepted_count,
                lc_inl=n_inl,
                lc_inlier_ratio=inlier_rat,
                lc_err_m=float(np.linalg.norm(corr_raw)),
                lc_rej=LC_REJ_NONE,
                matched_kf_id=kf.kf_id,
                correction_ne=corr_raw.copy(),
                takeoff_reloc_err_m=to_err,
                reason=f"LC_OK(kf={kf.kf_id},inl={n_inl},err={np.linalg.norm(corr_raw):.2f}m)",
            )

        return LoopClosureResult(
            accepted=False,
            lc_n=self.accepted_count,
            lc_inl=best_inl,
            lc_inlier_ratio=best_rat,
            lc_err_m=float(np.linalg.norm(self._global_corr_ne)),
            lc_rej=best_rej,
            matched_kf_id=-1,
            correction_ne=self._global_corr_ne.copy(),
            takeoff_reloc_err_m=-1.0,
            reason=best_reason,
        )


def _lc_worker_main(
    in_q: mp.Queue,
    out_q: mp.Queue,
    engine_kwargs: Dict[str, float],
) -> None:
    """Dedicated background worker process running LoopClosureEngine at 1-5 Hz."""
    engine = LoopClosureEngine(**engine_kwargs)  # type: ignore[arg-type]
    while True:
        item = in_q.get()
        if item is None:
            break
        res = engine.process_frame(**item)
        while not out_q.empty():
            try:
                out_q.get_nowait()
            except queue.Empty:
                break
        try:
            out_q.put_nowait(res)
        except queue.Full:
            pass


class AsyncLoopClosureRunner:
    """Non-blocking wrapper managing a 1-5 Hz background LoopClosure worker + slewed output."""

    def __init__(
        self,
        max_rate_hz: float = 2.5,
        slew_rate_mps: float = 0.30,
        apply_correction: bool = False,
        use_subprocess: bool = True,
        **engine_kwargs: float,
    ) -> None:
        self.min_period_s = 1.0 / max(0.5, float(max_rate_hz))
        self.slew_rate_mps = float(max(0.05, slew_rate_mps))
        self.apply_correction = bool(apply_correction)
        self.use_subprocess = bool(use_subprocess)
        self._engine_kwargs = dict(engine_kwargs)

        self._last_submit_s: float = -1e9
        self._last_step_s: float = -1e9
        self._target_corr = np.zeros(2, dtype=np.float64)
        self._slewed_corr = np.zeros(2, dtype=np.float64)
        self.latest_result = LoopClosureResult(
            accepted=False,
            lc_n=0,
            lc_inl=0,
            lc_inlier_ratio=0.0,
            lc_err_m=0.0,
            lc_rej=LC_REJ_NONE,
            matched_kf_id=-1,
            correction_ne=np.zeros(2, dtype=np.float64),
            takeoff_reloc_err_m=-1.0,
            reason="INIT",
        )

        self._sync_engine: Optional[LoopClosureEngine] = None
        self._proc: Optional[mp.Process] = None
        self._in_q: Optional[mp.Queue] = None
        self._out_q: Optional[mp.Queue] = None

    def start(self) -> None:
        if not self.use_subprocess:
            self._sync_engine = LoopClosureEngine(**self._engine_kwargs)  # type: ignore[arg-type]
            return
        if self._proc is not None and self._proc.is_alive():
            return
        ctx = mp.get_context("spawn" if mp.get_start_method(allow_none=True) != "fork" else "fork")
        self._in_q = ctx.Queue(maxsize=2)
        self._out_q = ctx.Queue(maxsize=2)
        self._proc = ctx.Process(
            target=_lc_worker_main,
            args=(self._in_q, self._out_q, self._engine_kwargs),
            daemon=True,
        )
        self._proc.start()

    def stop(self) -> None:
        if self._proc is not None:
            if self._in_q is not None:
                try:
                    self._in_q.put_nowait(None)
                except Exception:
                    pass
            self._proc.join(timeout=1.5)
            if self._proc.is_alive():
                self._proc.terminate()
                self._proc.join(timeout=0.5)
            self._proc = None
            self._in_q = None
            self._out_q = None

    def step(
        self,
        y_plane: Optional[np.ndarray],
        t_s: float,
        pose_ne: np.ndarray,
        yaw_rad: float,
        height_m: float,
        f_eff_px: float,
        pos_std_m: float,
        offset_ne: np.ndarray,
        yaw_jump_active: bool = False,
        drift_sigma_m: float = 1.5,
        can_apply: bool = True,
    ) -> Tuple[np.ndarray, LoopClosureResult]:
        """Submit frame at <= max_rate_hz, poll completed LC result, and slew correction safely."""
        # Poll completed async result first
        if self._out_q is not None:
            try:
                while not self._out_q.empty():
                    res = self._out_q.get_nowait()
                    self.latest_result = res
                    if res.accepted and not yaw_jump_active:
                        self._target_corr = res.correction_ne.copy()
            except queue.Empty:
                pass

        # Rate-limited non-blocking submission
        if y_plane is not None and (float(t_s) - self._last_submit_s) >= self.min_period_s:
            self._last_submit_s = float(t_s)
            payload = dict(
                y_plane=y_plane.copy(),
                t_s=float(t_s),
                pose_ne=np.asarray(pose_ne[:2], dtype=np.float64).copy(),
                yaw_rad=float(yaw_rad),
                height_m=float(height_m),
                f_eff_px=float(f_eff_px),
                pos_std_m=float(pos_std_m),
                offset_ne=np.asarray(offset_ne[:2], dtype=np.float64).copy(),
                yaw_jump_active=bool(yaw_jump_active),
                drift_sigma_m=float(drift_sigma_m),
            )
            if not self.use_subprocess:
                if self._sync_engine is None:
                    self._sync_engine = LoopClosureEngine(**self._engine_kwargs)  # type: ignore[arg-type]
                res = self._sync_engine.process_frame(**payload)
                self.latest_result = res
                if res.accepted and not yaw_jump_active:
                    self._target_corr = res.correction_ne.copy()
            elif self._in_q is not None:
                try:
                    self._in_q.put_nowait(payload)
                except queue.Full:
                    pass

        # Slew correction smoothly at <= slew_rate_mps (ONLY on Set 3 VPS and never during yaw-jump lock)
        dt = (float(t_s) - self._last_step_s) if self._last_step_s > 0.0 else 0.033
        self._last_step_s = float(t_s)
        if not can_apply:
            self._target_corr = np.zeros(2, dtype=np.float64)
            self._slewed_corr = np.zeros(2, dtype=np.float64)
        elif self.apply_correction and not yaw_jump_active and dt > 0.0:
            dt_eff = min(2.0, dt)
            diff = self._target_corr - self._slewed_corr
            dnorm = float(np.linalg.norm(diff))
            max_step = self.slew_rate_mps * dt_eff
            if dnorm > 1e-6:
                self._slewed_corr = self._slewed_corr + diff * min(1.0, max_step / dnorm)

        applied = self._slewed_corr.copy() if (self.apply_correction and can_apply) else np.zeros(2, dtype=np.float64)
        return applied, self.latest_result
