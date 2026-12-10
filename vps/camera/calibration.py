"""Camera calibration (checkerboard) and 9-zone infinity-focus sharpness inspection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import yaml

import cv2
import numpy as np


@dataclass(frozen=True)
class FocusMetrics:
    """Spatial sharpness metrics across a 3x3 grid for locking focus at infinity."""

    laplacian_var_global: float
    tenengrad_global: float
    min_zone_laplacian_var: float
    zone_laplacian_vars: List[float]
    is_sharp: bool


def inspect_focus_sharpness(
    y_plane: np.ndarray,
    min_global_lap_var: float = 80.0,
    min_zone_lap_var: float = 30.0,
) -> FocusMetrics:
    """Compute Laplacian variance and Tenengrad energy over Y-plane 3x3 zones."""
    if y_plane.ndim != 2 or y_plane.size == 0:
        raise ValueError("inspect_focus_sharpness requires a non-empty 2D Y-plane array")

    lap = cv2.Laplacian(y_plane, cv2.CV_32F, ksize=3)
    gx = cv2.Sobel(y_plane, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(y_plane, cv2.CV_32F, 0, 1, ksize=3)
    ten = float(np.mean(gx * gx + gy * gy))
    glob_lap = float(np.var(lap))

    h, w = y_plane.shape[:2]
    zone_vars: List[float] = []
    for r in range(3):
        y0 = (r * h) // 3
        y1 = ((r + 1) * h) // 3
        for c in range(3):
            x0 = (c * w) // 3
            x1 = ((c + 1) * w) // 3
            patch = lap[y0:y1, x0:x1]
            zone_vars.append(float(np.var(patch)) if patch.size > 0 else 0.0)

    min_z = min(zone_vars) if zone_vars else 0.0
    is_sharp = (glob_lap >= min_global_lap_var) and (min_z >= min_zone_lap_var)
    return FocusMetrics(
        laplacian_var_global=glob_lap,
        tenengrad_global=ten,
        min_zone_laplacian_var=min_z,
        zone_laplacian_vars=zone_vars,
        is_sharp=is_sharp,
    )


def calibrate_from_checkerboard_images(
    images: List[np.ndarray],
    pattern_size: Tuple[int, int] = (9, 6),
    square_size_m: float = 0.025,
) -> Dict[str, Any]:
    """Run OpenCV planar checkerboard calibration on grayscale Y images."""
    if not images:
        raise ValueError("At least one image is required for calibration")

    cols, rows = int(pattern_size[0]), int(pattern_size[1])
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * float(square_size_m)

    objpoints: List[np.ndarray] = []
    imgpoints: List[np.ndarray] = []
    img_shape: Optional[Tuple[int, int]] = None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-4)

    # Prefer saddle-point SB detector across all images (avoids alternating parity pull on slight blur/glare).
    # Only fall back to legacy findChessboardCorners if fewer than 3 views succeed with SB.
    grays = [img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) for img in images]
    for gray in grays:
        h, w = gray.shape[:2]
        img_shape = (w, h)
        found_sb, corners_sb = cv2.findChessboardCornersSB(
            gray, (cols, rows), cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
        )
        if found_sb and corners_sb is not None:
            objpoints.append(objp)
            imgpoints.append(corners_sb)

    if len(objpoints) < 3:
        objpoints.clear()
        imgpoints.clear()
        for gray in grays:
            found, corners = cv2.findChessboardCorners(gray, (cols, rows), None)
            if found and corners is not None:
                refined = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), criteria)
                objpoints.append(objp)
                imgpoints.append(refined)

    if len(objpoints) < 3 or img_shape is None:
        raise ValueError(
            f"Only {len(objpoints)} valid checkerboard views detected (need >= 3)"
        )

    rms, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
        objpoints, imgpoints, img_shape, None, None
    )

    total_err = 0.0
    total_pts = 0
    for obj, im_pt, rv, tv in zip(objpoints, imgpoints, rvecs, tvecs):
        proj, _ = cv2.projectPoints(obj, rv, tv, mtx, dist)
        diff = im_pt.reshape(-1, 2).astype(np.float64) - proj.reshape(-1, 2).astype(np.float64)
        total_err += float(np.sum(diff * diff))
        total_pts += len(obj)

    mean_err = float(np.sqrt(total_err / max(1, total_pts)))
    return {
        "width": int(img_shape[0]),
        "height": int(img_shape[1]),
        "fx": float(mtx[0, 0]),
        "fy": float(mtx[1, 1]),
        "cx": float(mtx[0, 2]),
        "cy": float(mtx[1, 2]),
        "dist_coeffs": [float(x) for x in dist.ravel().tolist()],
        "mean_reprojection_error_px": mean_err,
        "rms_reprojection_error_px": float(rms),
        "num_images_used": len(objpoints),
    }


def save_calibration_yaml(
    calib: Dict[str, Any],
    out_path: str | Path,
    camera_name: str = "Sony_IMX296",
) -> Path:
    """Persist calibrated intrinsics in `config/imx296_calibrated.yaml` schema."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {"camera": {"name": camera_name, **calib}}
    p.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return p
