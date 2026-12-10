#!/usr/bin/env python3
"""Calibrate IMX296 intrinsics at 640x480 on Pi 4 or estimate scale factor from a flight .bin."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vps.camera.calibration import (
    calibrate_from_checkerboard_images,
    inspect_focus_sharpness,
    save_calibration_yaml,
)


def scale_calib_to_sensor(
    calib: Dict[str, Any],
    sensor_width: int = 1456,
    sensor_height: int = 1088,
) -> Dict[str, Any]:
    """Scale calibration intrinsics from processing resolution to native sensor schema."""
    w = int(calib["width"])
    h = int(calib["height"])
    if w <= 0 or h <= 0 or sensor_width <= 0 or sensor_height <= 0:
        raise ValueError("Calibration and sensor dimensions must be positive")
    sx = float(sensor_width) / float(w)
    sy = float(sensor_height) / float(h)
    out = dict(calib)
    out["width"] = int(sensor_width)
    out["height"] = int(sensor_height)
    out["fx"] = float(calib["fx"]) * sx
    out["fy"] = float(calib["fy"]) * sy
    out["cx"] = float(calib["cx"]) * sx
    out["cy"] = float(calib["cy"]) * sy
    out["calibrated_proc_width"] = w
    out["calibrated_proc_height"] = h
    return out


def capture_live_checkerboard_images(
    proc_width: int = 640,
    proc_height: int = 480,
    fps: float = 30.0,
    pattern_size: Tuple[int, int] = (9, 6),
    num_views: int = 15,
    min_interval_s: float = 1.0,
    min_lap_var: float = 40.0,
    timeout_s: float = 120.0,
) -> List[np.ndarray]:
    """Capture crisp 640x480 Y-plane frames with distinct checkerboard poses via Picamera2."""
    import cv2
    from vps.camera.capture import Picamera2YBackend

    cols, rows = int(pattern_size[0]), int(pattern_size[1])
    backend = Picamera2YBackend(
        proc_width=proc_width,
        proc_height=proc_height,
        fps=fps,
    )
    backend.open()
    captured: List[np.ndarray] = []
    last_cap_s = 0.0
    last_center: Optional[np.ndarray] = None
    t_start = time.monotonic()

    try:
        print(
            f"Looking for {cols}x{rows} checkerboard at {proc_width}x{proc_height} "
            f"(target={num_views} views, timeout={timeout_s:.0f}s)..."
        )
        while len(captured) < num_views and (time.monotonic() - t_start) < timeout_s:
            sample = backend.read_y_frame()
            if sample is None:
                continue
            now_s = time.monotonic()
            if (now_s - last_cap_s) < min_interval_s:
                continue

            sharp = inspect_focus_sharpness(sample.y_plane, min_global_lap_var=min_lap_var, min_zone_lap_var=0.0)
            if sharp.laplacian_var_global < min_lap_var:
                continue

            found, corners = cv2.findChessboardCorners(sample.y_plane, (cols, rows), None)
            if not found or corners is None:
                continue

            center = corners.reshape(-1, 2).mean(axis=0)
            if last_center is not None and float(np.linalg.norm(center - last_center)) < 25.0:
                continue

            captured.append(sample.y_plane.copy())
            last_cap_s = now_s
            last_center = center
            print(
                f"  [{len(captured)}/{num_views}] captured view "
                f"(lap_var={sharp.laplacian_var_global:.1f}, center=({center[0]:.0f},{center[1]:.0f}))"
            )
    finally:
        backend.close()

    return captured


def estimate_scale_from_bin(
    bin_path: str | Path,
    min_disp_m: float = 2.5,
    min_alt_m: float = 3.0,
    window_s: float = 6.0,
) -> Dict[str, Any]:
    """Estimate focal-length multiplier fx_new/fx_old by comparing VISP displacements to GPS(Lat,Lng) in a .bin log."""
    from pymavlink import mavutil

    mlog = mavutil.mavlink_connection(str(bin_path))
    gps_rows: List[Tuple[float, float, float, float]] = []
    visp_rows: List[Tuple[float, float, float]] = []
    baro_rows: List[Tuple[float, float]] = []
    imu_rows: List[Tuple[float, float, float]] = []
    visv_rows: List[Tuple[float, float, float]] = []

    while True:
        msg = mlog.recv_match(type=["GPS", "VISP", "VISV", "BARO", "IMU"], blocking=False)
        if msg is None:
            break
        mtype = msg.get_type()
        t_s = float(getattr(msg, "TimeUS", 0)) * 1e-6
        if mtype == "GPS" and int(getattr(msg, "I", 0)) == 0 and int(getattr(msg, "Status", 0)) >= 3:
            lat = float(getattr(msg, "Lat", 0.0))
            lng = float(getattr(msg, "Lng", 0.0))
            spd = float(getattr(msg, "Spd", 0.0))
            gps_rows.append((t_s, lat, lng, spd))
        elif mtype == "VISP":
            px = float(getattr(msg, "PX", 0.0))
            py = float(getattr(msg, "PY", 0.0))
            visp_rows.append((t_s, px, py))
        elif mtype == "VISV":
            vx = float(getattr(msg, "VX", 0.0))
            vy = float(getattr(msg, "VY", 0.0))
            visv_rows.append((t_s, vx, vy))
        elif mtype == "BARO" and int(getattr(msg, "I", 0)) == 0:
            baro_rows.append((t_s, float(getattr(msg, "Alt", 0.0))))
        elif mtype == "IMU" and int(getattr(msg, "I", 0)) == 0:
            imu_rows.append((t_s, float(getattr(msg, "GyrX", 0.0)), float(getattr(msg, "GyrY", 0.0))))

    if len(gps_rows) < 10 or len(visp_rows) < 30 or len(baro_rows) < 10:
        raise ValueError("Log missing required GPS, VISP, or BARO telemetry")

    g_arr = np.asarray(gps_rows, dtype=np.float64)
    p_arr = np.asarray(visp_rows, dtype=np.float64)
    b_arr = np.asarray(baro_rows, dtype=np.float64)

    lat0 = float(g_arr[0, 1])
    lng0 = float(g_arr[0, 2])
    m_per_deg_lat = 111319.5
    m_per_deg_lng = 111319.5 * float(np.cos(np.radians(lat0)))
    g_n = (g_arr[:, 1] - lat0) * m_per_deg_lat
    g_e = (g_arr[:, 2] - lng0) * m_per_deg_lng

    gps_n = np.interp(p_arr[:, 0], g_arr[:, 0], g_n)
    gps_e = np.interp(p_arr[:, 0], g_arr[:, 0], g_e)
    gps_spd = np.interp(p_arr[:, 0], g_arr[:, 0], g_arr[:, 3])
    h_agl = np.interp(p_arr[:, 0], b_arr[:, 0], b_arr[:, 1])

    t = p_arr[:, 0]
    ratios: List[float] = []
    # Pair samples separated by ~window_s to suppress short-term gyro oscillation and GPS lag.
    j = 0
    for i in range(len(t)):
        if h_agl[i] < min_alt_m:
            continue
        while j < len(t) and (t[j] - t[i]) < window_s:
            j += 1
        if j >= len(t):
            break
        if (t[j] - t[i]) > window_s * 1.5 or h_agl[j] < min_alt_m:
            continue
        dg = float(np.hypot(gps_n[j] - gps_n[i], gps_e[j] - gps_e[i]))
        if dg < min_disp_m:
            continue
        dv = float(np.hypot(p_arr[j, 1] - p_arr[i, 1], p_arr[j, 2] - p_arr[i, 2]))
        if dv > 0.2:
            ratios.append(dv / dg)

    if len(ratios) < 10:
        raise ValueError(f"Insufficient displaced flight windows >= {min_disp_m}m (found={len(ratios)})")

    r_arr = np.asarray(ratios, dtype=np.float64)
    f_mult = float(np.median(r_arr))
    p25, p75 = float(np.percentile(r_arr, 25)), float(np.percentile(r_arr, 75))

    result: Dict[str, Any] = {
        "windows": int(len(r_arr)),
        "window_s": float(window_s),
        "recommended_fx_multiplier": f_mult,
        "disp_scale_error_pct": abs(1.0 - f_mult) * 100.0,
        "disp_ratio_iqr": [p25, p75],
    }

    # Per-leg speed-dependence audit
    leg_speeds: List[float] = []
    leg_ratios: List[float] = []
    j = 0
    for i in range(len(t)):
        if h_agl[i] < min_alt_m:
            continue
        while j < len(t) and (t[j] - t[i]) < window_s:
            j += 1
        if j >= len(t) or (t[j] - t[i]) > window_s * 1.5 or h_agl[j] < min_alt_m:
            continue
        dt_l = float(t[j] - t[i])
        dg = float(np.hypot(gps_n[j] - gps_n[i], gps_e[j] - gps_e[i]))
        if dg < min_disp_m or dt_l <= 0.1:
            continue
        dv = float(np.hypot(p_arr[j, 1] - p_arr[i, 1], p_arr[j, 2] - p_arr[i, 2]))
        if dv > 0.2:
            leg_speeds.append(dg / dt_l)
            leg_ratios.append(dv / dg)
    if len(leg_speeds) >= 10:
        sa = np.asarray(leg_speeds, dtype=np.float64)
        ra = np.asarray(leg_ratios, dtype=np.float64)
        sc_corr = float(np.corrcoef(sa, ra)[0, 1]) if (np.std(sa) > 1e-4 and np.std(ra) > 1e-5) else 0.0
        slow_m = sa < 2.5
        fast_m = sa >= 2.5
        slow_med = float(np.median(ra[slow_m])) if np.sum(slow_m) >= 3 else f_mult
        fast_med = float(np.median(ra[fast_m])) if np.sum(fast_m) >= 3 else f_mult
        dep = bool(abs(sc_corr) >= 0.25 or (np.sum(slow_m) >= 3 and np.sum(fast_m) >= 3 and abs(fast_med - slow_med) >= 0.06))
        result["scale_speed_corr"] = round(sc_corr, 4)
        result["scale_slow_median"] = round(slow_med, 4)
        result["scale_fast_median"] = round(fast_med, 4)
        result["scale_depends_on_speed"] = dep

    if len(visv_rows) >= 20 and len(imu_rows) >= 20:
        v_arr = np.asarray(visv_rows, dtype=np.float64)
        i_arr = np.asarray(imu_rows, dtype=np.float64)
        vh = np.interp(v_arr[:, 0], b_arr[:, 0], b_arr[:, 1])
        gspd_v = np.interp(v_arr[:, 0], g_arr[:, 0], g_arr[:, 3])
        gx = np.interp(v_arr[:, 0], i_arr[:, 0], i_arr[:, 1])
        gy = np.interp(v_arr[:, 0], i_arr[:, 0], i_arr[:, 2])
        low_gyro = (vh >= min_alt_m) & (gspd_v >= 1.0) & (np.abs(gx) < 0.06) & (np.abs(gy) < 0.06)
        if np.sum(low_gyro) >= 15:
            v_spd = np.hypot(v_arr[low_gyro, 1], v_arr[low_gyro, 2])
            result["low_gyro_speed_ratio_median"] = float(np.median(v_spd / gspd_v[low_gyro]))
            result["low_gyro_samples"] = int(np.sum(low_gyro))
    return result


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="IMX296 640x480 calibrator & flight .bin scale estimator")
    parser.add_argument("--config", default="config/pi4_imx296.yaml", help="Pi config YAML")
    parser.add_argument("--out", default="config/imx296_calibrated.yaml", help="Output calibration YAML")
    parser.add_argument("--views", type=int, default=15, help="Target live checkerboard captures")
    parser.add_argument("--pattern", default="9x6", help="Inner corners COLSxROWS (default: 9x6)")
    parser.add_argument("--square-mm", type=float, default=25.0, help="Checkerboard square size in mm")
    parser.add_argument("--from-bin", default=None, help="Estimate fx/fy multiplier & speed dependence from ArduPilot .bin log")
    parser.add_argument("--images-dir", default=None, help="Calibrate offline from directory of checkerboard JPEG/PNG images")
    parser.add_argument("--apply", action="store_true", help="Apply estimated --from-bin multiplier to --out YAML")
    args = parser.parse_args(argv)

    if args.images_dir:
        import cv2
        img_dir = Path(args.images_dir)
        files = sorted(list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.jpeg")) + list(img_dir.glob("*.png")))
        images = [cv2.imread(str(f), cv2.IMREAD_GRAYSCALE) for f in files]
        images = [im for im in images if im is not None]
        if not images:
            raise ValueError(f"No readable images found in {img_dir}")
        raw_cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
        cam_cfg = raw_cfg.get("camera", {})
        sens_w = int(cam_cfg.get("sensor_width", 1456))
        sens_h = int(cam_cfg.get("sensor_height", 1088))
        cols_s, rows_s = args.pattern.lower().split("x")
        calib_proc = calibrate_from_checkerboard_images(
            images,
            pattern_size=(int(cols_s), int(rows_s)),
            square_size_m=float(args.square_mm) * 1e-3,
        )
        calib_full = scale_calib_to_sensor(calib_proc, sensor_width=sens_w, sensor_height=sens_h)
        out_path = save_calibration_yaml(calib_full, args.out)
        print(
            f"Calibrated {len(images)} images -> {out_path}: "
            f"fx={calib_full['fx']:.2f} fy={calib_full['fy']:.2f} "
            f"err={calib_full['mean_reprojection_error_px']:.3f}px"
        )
        return 0

    if args.from_bin:
        est = estimate_scale_from_bin(args.from_bin)
        print(json.dumps(est, indent=2))
        if args.apply:
            cal_path = Path(args.out)
            data = yaml.safe_load(cal_path.read_text(encoding="utf-8"))
            cam = data["camera"]
            m = float(est["recommended_fx_multiplier"])
            cam["fx"] = float(cam["fx"]) * m
            cam["fy"] = float(cam["fy"]) * m
            cal_path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
            print(f"Applied multiplier {m:.4f} -> fx={cam['fx']:.2f}, fy={cam['fy']:.2f} in {cal_path}")
        return 0

    cols_s, rows_s = args.pattern.lower().split("x")
    pattern = (int(cols_s), int(rows_s))
    raw_cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    cam_cfg = raw_cfg.get("camera", {})
    proc_w = int(cam_cfg.get("proc_width", 640))
    proc_h = int(cam_cfg.get("proc_height", 480))
    sens_w = int(cam_cfg.get("sensor_width", 1456))
    sens_h = int(cam_cfg.get("sensor_height", 1088))
    fps = float(cam_cfg.get("fps", 30.0))

    images = capture_live_checkerboard_images(
        proc_width=proc_w,
        proc_height=proc_h,
        fps=fps,
        pattern_size=pattern,
        num_views=args.views,
    )
    calib_proc = calibrate_from_checkerboard_images(
        images,
        pattern_size=pattern,
        square_size_m=float(args.square_mm) * 1e-3,
    )
    calib_full = scale_calib_to_sensor(calib_proc, sensor_width=sens_w, sensor_height=sens_h)
    out_path = save_calibration_yaml(calib_full, args.out)
    print(
        f"Saved {proc_w}x{proc_h} calibration (scaled to {sens_w}x{sens_h}) to {out_path}: "
        f"fx={calib_full['fx']:.2f} fy={calib_full['fy']:.2f} "
        f"err={calib_full['mean_reprojection_error_px']:.3f}px"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

