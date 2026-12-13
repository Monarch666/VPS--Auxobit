"""Offline VIO-vs-GPS flight log evaluator and closed-loop trajectory replay suite.

Computes per-altitude-band velocity correlation, hover/overall velocity noise
(m/s and px/frame), pitch/roll-rate correlation, best timing offset per band,
2D velocity vector rotation/scale fit, VISP position-step histogram, and
EKF/Vision vs GPS position errors on any ArduPilot DataFlash `.bin` log.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import csv
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from pymavlink import mavutil

from vps.config import CameraConfig, HeightConfig, MAVLinkConfig, VOConfig, VPSConfig
from vps.health.gate import HealthGate
from vps.health.monitor import PiHealthSnapshot, SupervisorWatchdog
from vps.mavlink.bridge import FCTelemetryBuffer
from vps.mavlink.frame_alignment import EKFLocalAligner, FrameAligner, wgs84_delta_ned_m
from vps.vo.anchor_vio import AnchorRegistrationVIO, RolloutController
from vps.vo.tracker import VOEstimate, VisualOdometryEngine, _PosVelKalman2D


ALTITUDE_BANDS: Tuple[Tuple[str, float, float], ...] = (
    ("all", 2.0, 1e6),
    ("<20m", 2.0, 20.0),
    ("20-45m", 20.0, 45.0),
    (">=45m", 45.0, 1e6),
    ("25-35m", 25.0, 35.0),
)


@dataclass
class BandMetrics:
    band: str
    sample_count: int
    hover_count: int
    mean_height_m: float
    corr_n: float
    corr_e: float
    corr_xy: float
    best_lag_s: float
    corr_at_best_lag: float
    noise_mps_overall: float
    noise_mps_hover: float
    noise_px_frame_overall: float
    noise_px_frame_hover: float
    rot_corr_residual: float
    rot_corr_raw: float
    rot_deg: float
    scale: float


@dataclass
class StepHistogramMetrics:
    count: int
    max_step_m: float
    p50_step_m: float
    p95_step_m: float
    p99_step_m: float
    count_gt_0_2m: int
    bins: Dict[str, int]


@dataclass
class PosErrorMetrics:
    sample_count: int
    rms_m: float
    p95_m: float
    max_m: float
    high_alt_rms_m: float


@dataclass
class NEESMetrics:
    """2-DOF Normalized Estimation Error Squared (target E[NEES] ~ 2.0, <= 5.991 at 95%)."""

    pos_count: int = 0
    pos_mean_nees: float = 0.0
    pos_median_nees: float = 0.0
    pos_in_95_pct: float = 0.0
    mean_pos_std_m: float = 0.0
    vel_count: int = 0
    vel_mean_nees: float = 0.0
    vel_median_nees: float = 0.0
    vel_in_95_pct: float = 0.0
    mean_vel_std_mps: float = 0.0


@dataclass
class VIOEvalReport:
    path: str
    source_label: str
    duration_s: float
    max_height_m: float
    imu_hz: float
    vis_rate_hz: float
    median_rtime_delay_ms: float
    bands: Dict[str, BandMetrics]
    step_hist: StepHistogramMetrics
    ekf_pos_error: PosErrorMetrics
    vis_pos_error: PosErrorMetrics
    mean_snr: Optional[float] = None
    mean_conf: Optional[float] = None
    limited_frac: Optional[float] = None
    hover_pos_std_m: float = 0.0
    ekf_vs_gps_vel_rms_mps: float = 0.0
    disp_scale_median: float = 1.0
    disp_scale_error_pct: float = 0.0
    scale_speed_corr: float = 0.0
    scale_depends_on_speed: bool = False
    calibrated_toff_ms: float = 0.0
    nees: Optional[NEESMetrics] = None

    def to_dict(self) -> Dict[str, object]:
        out: Dict[str, object] = {
            "path": self.path,
            "source_label": self.source_label,
            "duration_s": round(self.duration_s, 2),
            "max_height_m": round(self.max_height_m, 2),
            "imu_hz": round(self.imu_hz, 2),
            "vis_rate_hz": round(self.vis_rate_hz, 2),
            "median_rtime_delay_ms": round(self.median_rtime_delay_ms, 2),
            "bands": {k: asdict(v) for k, v in self.bands.items()},
            "step_hist": asdict(self.step_hist),
            "ekf_pos_error": asdict(self.ekf_pos_error),
            "vis_pos_error": asdict(self.vis_pos_error),
            "mean_snr": round(self.mean_snr, 3) if self.mean_snr is not None else None,
            "mean_conf": round(self.mean_conf, 3) if self.mean_conf is not None else None,
            "limited_frac": round(self.limited_frac, 4) if self.limited_frac is not None else None,
            "hover_pos_std_m": round(self.hover_pos_std_m, 4),
            "ekf_vs_gps_vel_rms_mps": round(self.ekf_vs_gps_vel_rms_mps, 4),
            "disp_scale_median": round(self.disp_scale_median, 4),
            "disp_scale_error_pct": round(self.disp_scale_error_pct, 3),
            "scale_speed_corr": round(self.scale_speed_corr, 4),
            "scale_depends_on_speed": bool(self.scale_depends_on_speed),
            "calibrated_toff_ms": round(self.calibrated_toff_ms, 2),
        }
        if self.nees is not None:
            out["nees"] = asdict(self.nees)
        return out


@dataclass
class ExtractedFlightData:
    path: str
    gps_t: np.ndarray
    gps_n: np.ndarray
    gps_e: np.ndarray
    gps_vn: np.ndarray
    gps_ve: np.ndarray
    gps_spd: np.ndarray
    xkf_t: np.ndarray
    xkf_pn: np.ndarray
    xkf_pe: np.ndarray
    xkf_h: np.ndarray
    xkf_vn: np.ndarray
    xkf_ve: np.ndarray
    att_t: np.ndarray
    att_roll: np.ndarray
    att_pitch: np.ndarray
    att_yaw: np.ndarray
    gyro_t: np.ndarray
    gyro_p: np.ndarray
    gyro_q: np.ndarray
    gyro_r: np.ndarray
    imu_hz: float
    visv_t: np.ndarray
    visv_rtime_s: np.ndarray
    visv_vx: np.ndarray
    visv_vy: np.ndarray
    visp_t: np.ndarray
    visp_px: np.ndarray
    visp_py: np.ndarray
    visv_verr: Optional[np.ndarray] = None
    visp_perr: Optional[np.ndarray] = None


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 10 or b.size < 10:
        return 0.0
    sa = float(np.std(a))
    sb = float(np.std(b))
    if sa < 1e-6 or sb < 1e-6:
        return 0.0
    c = float(np.corrcoef(a, b)[0, 1])
    return c if math.isfinite(c) else 0.0


def _fit_2d_similarity(src_xy: np.ndarray, dst_xy: np.ndarray) -> Tuple[float, float]:
    """Solve `dst ≈ scale * R(theta) @ src` and return `(rot_deg, scale)`."""
    if src_xy.shape[0] < 10:
        return 0.0, 1.0
    norm_s = float(np.sum(src_xy ** 2))
    if norm_s < 1e-6:
        return 0.0, 1.0
    a_c = float(np.sum(src_xy[:, 0] * dst_xy[:, 0] + src_xy[:, 1] * dst_xy[:, 1]))
    b_s = float(np.sum(src_xy[:, 0] * dst_xy[:, 1] - src_xy[:, 1] * dst_xy[:, 0]))
    scale = math.hypot(a_c, b_s) / norm_s
    rot_deg = math.degrees(math.atan2(b_s, a_c))
    return float(rot_deg), float(scale)


def _compute_step_histogram(pos_n: np.ndarray, pos_e: np.ndarray) -> StepHistogramMetrics:
    edges = [
        ("0-0.02m", 0.0, 0.02),
        ("0.02-0.05m", 0.02, 0.05),
        ("0.05-0.10m", 0.05, 0.10),
        ("0.10-0.20m", 0.10, 0.20),
        ("0.20-0.50m", 0.20, 0.50),
        (">0.50m", 0.50, 1e9),
    ]
    if pos_n.size < 2:
        return StepHistogramMetrics(
            count=0,
            max_step_m=0.0,
            p50_step_m=0.0,
            p95_step_m=0.0,
            p99_step_m=0.0,
            count_gt_0_2m=0,
            bins={lbl: 0 for lbl, _, _ in edges},
        )
    steps = np.hypot(np.diff(pos_n), np.diff(pos_e))
    steps = steps[np.isfinite(steps)]
    if steps.size == 0:
        return StepHistogramMetrics(
            count=0,
            max_step_m=0.0,
            p50_step_m=0.0,
            p95_step_m=0.0,
            p99_step_m=0.0,
            count_gt_0_2m=0,
            bins={lbl: 0 for lbl, _, _ in edges},
        )
    bins = {
        lbl: int(np.sum((steps >= lo) & (steps < hi)))
        for lbl, lo, hi in edges
    }
    return StepHistogramMetrics(
        count=int(steps.size),
        max_step_m=float(np.max(steps)),
        p50_step_m=float(np.percentile(steps, 50.0)),
        p95_step_m=float(np.percentile(steps, 95.0)),
        p99_step_m=float(np.percentile(steps, 99.0)),
        count_gt_0_2m=int(np.sum(steps > 0.20)),
        bins=bins,
    )


def _compute_pos_error(
    est_t: np.ndarray,
    est_n: np.ndarray,
    est_e: np.ndarray,
    gps_t: np.ndarray,
    gps_n: np.ndarray,
    gps_e: np.ndarray,
    height_arr: np.ndarray,
    remove_constant_bias: bool = False,
) -> PosErrorMetrics:
    if est_t.size < 5 or gps_t.size < 5:
        return PosErrorMetrics(0, 0.0, 0.0, 0.0, 0.0)
    t_lo = max(float(est_t[0]), float(gps_t[0]))
    t_hi = min(float(est_t[-1]), float(gps_t[-1]))
    mask = (est_t >= t_lo) & (est_t <= t_hi) & (height_arr >= 2.0)
    if int(np.sum(mask)) < 5:
        return PosErrorMetrics(0, 0.0, 0.0, 0.0, 0.0)
    et = est_t[mask]
    en = est_n[mask]
    ee = est_e[mask]
    eh = height_arr[mask]
    gn_i = np.interp(et, gps_t, gps_n)
    ge_i = np.interp(et, gps_t, gps_e)
    dn = en - gn_i
    de = ee - ge_i
    if remove_constant_bias:
        dn = dn - float(np.median(dn[: min(40, dn.size)]))
        de = de - float(np.median(de[: min(40, de.size)]))
    errs = np.hypot(dn, de)
    hi_mask = eh >= 45.0
    hi_rms = float(np.sqrt(np.mean(errs[hi_mask] ** 2))) if int(np.sum(hi_mask)) >= 5 else 0.0
    return PosErrorMetrics(
        sample_count=int(errs.size),
        rms_m=float(np.sqrt(np.mean(errs ** 2))),
        p95_m=float(np.percentile(errs, 95.0)),
        max_m=float(np.max(errs)),
        high_alt_rms_m=hi_rms,
    )


def extract_flight_data(bin_path: str | Path) -> ExtractedFlightData:
    """Parse `.bin` flight log once into numpy arrays."""
    p = Path(bin_path)
    if not p.is_file():
        raise FileNotFoundError(f"Flight .bin not found: {p}")

    conn = mavutil.mavlink_connection(str(p))
    orgn_lat: Optional[float] = None
    orgn_lon: Optional[float] = None
    gps_rows: List[Tuple[float, float, float, float, float, float]] = []
    xkf_rows: List[Tuple[float, float, float, float, float, float]] = []
    att_rows: List[Tuple[float, float, float, float]] = []
    imu_rows: List[Tuple[float, float, float, float]] = []
    visv_rows: List[Tuple[float, float, float, float, float]] = []
    visp_rows: List[Tuple[float, float, float, float]] = []

    while True:
        msg = conn.recv_match(
            type=["ORGN", "GPS", "XKF1", "ATT", "IMU", "VISV", "VISP"],
            blocking=False,
        )
        if msg is None:
            break
        mtype = msg.get_type()
        if mtype == "ORGN":
            lat = float(getattr(msg, "Lat", 0.0))
            lon = float(getattr(msg, "Lng", 0.0))
            otype = int(getattr(msg, "Type", 0))
            if abs(lat) > 1e-5 and abs(lon) > 1e-5:
                # Prefer Type=1 (EKF Origin) so XKF1 PN/PE share exact (0, 0) reference
                if orgn_lat is None or otype == 1:
                    orgn_lat, orgn_lon = lat, lon
        elif mtype == "GPS":
            if int(getattr(msg, "I", 0)) == 0 and int(getattr(msg, "Status", 0)) >= 3:
                lat = float(msg.Lat)
                lon = float(msg.Lng)
                if abs(lat) > 1e-5 and abs(lon) > 1e-5:
                    if orgn_lat is None:
                        orgn_lat, orgn_lon = lat, lon
                    crs = math.radians(float(msg.GCrs))
                    spd = float(msg.Spd)
                    gps_rows.append(
                        (
                            float(msg.TimeUS) * 1e-6,
                            lat,
                            lon,
                            spd * math.cos(crs),
                            spd * math.sin(crs),
                            spd,
                        )
                    )
        elif mtype == "XKF1":
            if int(getattr(msg, "C", 0)) == 0:
                xkf_rows.append(
                    (
                        float(msg.TimeUS) * 1e-6,
                        float(msg.PN),
                        float(msg.PE),
                        max(0.0, -float(msg.PD)),
                        float(msg.VN),
                        float(msg.VE),
                    )
                )
        elif mtype == "ATT":
            att_rows.append(
                (
                    float(msg.TimeUS) * 1e-6,
                    math.radians(float(msg.Roll)),
                    math.radians(float(msg.Pitch)),
                    math.radians(float(msg.Yaw)),
                )
            )
        elif mtype == "IMU":
            if int(getattr(msg, "I", 0)) == 0:
                imu_rows.append(
                    (
                        float(msg.TimeUS) * 1e-6,
                        float(msg.GyrX),
                        float(msg.GyrY),
                        float(msg.GyrZ),
                    )
                )
        elif mtype == "VISV":
            visv_rows.append(
                (
                    float(msg.TimeUS) * 1e-6,
                    float(getattr(msg, "RTimeUS", 0.0)) * 1e-6,
                    float(msg.VX),
                    float(msg.VY),
                    float(getattr(msg, "VErr", 0.0)),
                )
            )
        elif mtype == "VISP":
            visp_rows.append(
                (
                    float(msg.TimeUS) * 1e-6,
                    float(msg.PX),
                    float(msg.PY),
                    float(getattr(msg, "PErr", 0.0)),
                )
            )

    gps_n = np.zeros(len(gps_rows), dtype=np.float64)
    gps_e = np.zeros(len(gps_rows), dtype=np.float64)
    if orgn_lat is not None and orgn_lon is not None:
        for i, row in enumerate(gps_rows):
            ne = wgs84_delta_ned_m(row[1], row[2], orgn_lat, orgn_lon)
            gps_n[i] = float(ne[0])
            gps_e[i] = float(ne[1])

    ga = np.asarray(gps_rows, dtype=np.float64) if gps_rows else np.zeros((0, 6), dtype=np.float64)
    xa = np.asarray(xkf_rows, dtype=np.float64) if xkf_rows else np.zeros((0, 6), dtype=np.float64)
    aa = np.asarray(att_rows, dtype=np.float64) if att_rows else np.zeros((0, 4), dtype=np.float64)
    ia = np.asarray(imu_rows, dtype=np.float64) if imu_rows else np.zeros((0, 4), dtype=np.float64)
    va = np.asarray(visv_rows, dtype=np.float64) if visv_rows else np.zeros((0, 5), dtype=np.float64)
    pa = np.asarray(visp_rows, dtype=np.float64) if visp_rows else np.zeros((0, 4), dtype=np.float64)

    if ia.shape[0] >= 2:
        dts = np.diff(ia[:, 0])
        pos_dts = dts[(dts > 1e-4) & (dts < 0.5)]
        imu_hz = float(1.0 / np.median(pos_dts)) if pos_dts.size else 0.0
    else:
        imu_hz = 0.0

    return ExtractedFlightData(
        path=str(p),
        gps_t=ga[:, 0],
        gps_n=gps_n,
        gps_e=gps_e,
        gps_vn=ga[:, 3],
        gps_ve=ga[:, 4],
        gps_spd=ga[:, 5],
        xkf_t=xa[:, 0],
        xkf_pn=xa[:, 1],
        xkf_pe=xa[:, 2],
        xkf_h=xa[:, 3],
        xkf_vn=xa[:, 4],
        xkf_ve=xa[:, 5],
        att_t=aa[:, 0],
        att_roll=aa[:, 1],
        att_pitch=aa[:, 2],
        att_yaw=aa[:, 3],
        gyro_t=ia[:, 0],
        gyro_p=ia[:, 1],
        gyro_q=ia[:, 2],
        gyro_r=ia[:, 3],
        imu_hz=imu_hz,
        visv_t=va[:, 0],
        visv_rtime_s=va[:, 1],
        visv_vx=va[:, 2],
        visv_vy=va[:, 3],
        visp_t=pa[:, 0],
        visp_px=pa[:, 1],
        visp_py=pa[:, 2],
        visv_verr=va[:, 4],
        visp_perr=pa[:, 3],
    )


def _compute_leg_scale_vs_speed(
    pos_t: np.ndarray,
    px: np.ndarray,
    py: np.ndarray,
    height_arr: np.ndarray,
    gps_t: np.ndarray,
    gps_n: np.ndarray,
    gps_e: np.ndarray,
    min_disp_m: float = 3.0,
    window_s: float = 4.5,
) -> Tuple[float, float, float, bool]:
    """Compute vision-vs-GPS displacement scale across moving legs and speed dependence."""
    if pos_t.size < 20 or gps_t.size < 10:
        return 1.0, 0.0, 0.0, False
    gn = np.interp(pos_t, gps_t, gps_n)
    ge = np.interp(pos_t, gps_t, gps_e)
    ratios: List[float] = []
    speeds: List[float] = []
    j = 0
    for i in range(pos_t.size):
        if i < height_arr.size and height_arr[i] < 4.0:
            continue
        while j < pos_t.size and (pos_t[j] - pos_t[i]) < window_s:
            j += 1
        if j >= pos_t.size or (pos_t[j] - pos_t[i]) > window_s * 1.5:
            continue
        dt_w = float(pos_t[j] - pos_t[i])
        dg = float(math.hypot(gn[j] - gn[i], ge[j] - ge[i]))
        if dg < min_disp_m or dt_w <= 0.2:
            continue
        dv = float(math.hypot(px[j] - px[i], py[j] - py[i]))
        if dv > 0.2:
            ratios.append(dv / dg)
            speeds.append(dg / dt_w)
    if len(ratios) < 6:
        return 1.0, 0.0, 0.0, False
    ra = np.asarray(ratios, dtype=np.float64)
    sa = np.asarray(speeds, dtype=np.float64)
    med = float(np.median(ra))
    err_pct = abs(1.0 - med) * 100.0
    corr = float(np.corrcoef(sa, ra)[0, 1]) if (np.std(sa) > 1e-4 and np.std(ra) > 1e-5) else 0.0
    slow = ra[sa < 2.5]
    fast = ra[sa >= 2.5]
    dep = bool(abs(corr) >= 0.25 or (slow.size >= 3 and fast.size >= 3 and abs(float(np.median(fast)) - float(np.median(slow))) >= 0.06))
    return med, err_pct, (corr if math.isfinite(corr) else 0.0), dep


def calibrate_toff_ms_from_flight(flight: ExtractedFlightData) -> float:
    """Estimate static camera-IMU timing offset (ms) minimizing rotation-rate correlation."""
    if flight.visv_t.size < 40 or flight.gps_t.size < 20 or flight.att_t.size < 20:
        return 0.0
    t = flight.visv_t
    h = np.interp(t, flight.xkf_t, flight.xkf_h) if flight.xkf_t.size >= 2 else np.full(t.size, 20.0)
    m = h >= 8.0
    if int(np.sum(m)) < 30:
        return 0.0
    tm = t[m]
    vx = flight.visv_vx[m]
    vy = flight.visv_vy[m]
    gvn = np.interp(tm, flight.gps_t, flight.gps_vn)
    gve = np.interp(tm, flight.gps_t, flight.gps_ve)
    res_n = vx - gvn
    res_e = vy - gve
    p_rate = np.interp(tm, flight.gyro_t, flight.gyro_p) if flight.gyro_t.size >= 10 else np.interp(tm, flight.att_t, np.gradient(flight.att_roll, np.maximum(1e-3, flight.att_t)))
    q_rate = np.interp(tm, flight.gyro_t, flight.gyro_q) if flight.gyro_t.size >= 10 else np.interp(tm, flight.att_t, np.gradient(flight.att_pitch, np.maximum(1e-3, flight.att_t)))
    hm = h[m]
    yaw = np.interp(tm, flight.att_t, flight.att_yaw)
    cy, sy = np.cos(yaw), np.sin(yaw)

    best_ms = 0.0
    best_cost = 1e18
    for off_ms in np.linspace(-60.0, 60.0, 25):
        ts = off_ms * 1e-3
        droll = np.interp(tm + ts, flight.att_t, flight.att_roll) - np.interp(tm, flight.att_t, flight.att_roll)
        dpitch = np.interp(tm + ts, flight.att_t, flight.att_pitch) - np.interp(tm, flight.att_t, flight.att_pitch)
        corr_n = res_n - (cy * hm * dpitch - sy * hm * (-droll)) * 10.0
        corr_e = res_e - (sy * hm * dpitch + cy * hm * (-droll)) * 10.0
        rc = max(abs(_safe_corr(corr_n, p_rate)), abs(_safe_corr(corr_n, q_rate)), abs(_safe_corr(corr_e, p_rate)), abs(_safe_corr(corr_e, q_rate)))
        if rc < best_cost:
            best_cost = rc
            best_ms = float(off_ms)
    return best_ms


def _compute_nees_metrics(
    flight: ExtractedFlightData,
    vis_t: np.ndarray,
    vis_vx: np.ndarray,
    vis_vy: np.ndarray,
    vis_pos_t: np.ndarray,
    vis_px: np.ndarray,
    vis_py: np.ndarray,
    best_lag_s: float,
    vis_pos_std: Optional[np.ndarray],
    vis_vel_std: Optional[np.ndarray],
) -> Optional[NEESMetrics]:
    """Compute 2-DOF position and velocity NEES (target E[NEES] ~ 2.0) against GPS truth."""
    if vis_pos_std is None and vis_vel_std is None:
        return None
    if flight.gps_t.size < 5:
        return None

    t_lo = max(float(flight.gps_t[0]), float(flight.xkf_t[0])) if flight.xkf_t.size else float(flight.gps_t[0])
    t_hi = min(float(flight.gps_t[-1]), float(flight.xkf_t[-1])) if flight.xkf_t.size else float(flight.gps_t[-1])

    pos_count = 0
    pos_mean = 0.0
    pos_med = 0.0
    pos_in95 = 0.0
    mean_pstd = 0.0
    if vis_pos_std is not None and vis_pos_std.size == vis_pos_t.size and vis_pos_t.size >= 10:
        h_p = np.interp(vis_pos_t, flight.xkf_t, flight.xkf_h) if flight.xkf_t.size >= 2 else np.full(vis_pos_t.size, 10.0)
        mp = (
            (vis_pos_t >= t_lo)
            & (vis_pos_t <= t_hi)
            & (h_p >= 2.0)
            & np.isfinite(vis_pos_std)
            & (vis_pos_std > 0.05)
            & (vis_pos_std < 50.0)
        )
        if int(np.sum(mp)) >= 10:
            gp_n = np.interp(vis_pos_t[mp], flight.gps_t, flight.gps_n)
            gp_e = np.interp(vis_pos_t[mp], flight.gps_t, flight.gps_e)
            dn = vis_px[mp] - gp_n
            de = vis_py[mp] - gp_e
            dn = dn - float(np.median(dn))
            de = de - float(np.median(de))
            sig_p = vis_pos_std[mp]
            nees_p = (dn ** 2 + de ** 2) / (sig_p ** 2)
            pos_count = int(nees_p.size)
            pos_mean = float(np.mean(nees_p))
            pos_med = float(np.median(nees_p))
            pos_in95 = float(np.mean(nees_p <= 5.991))
            mean_pstd = float(np.mean(sig_p))

    vel_count = 0
    vel_mean = 0.0
    vel_med = 0.0
    vel_in95 = 0.0
    mean_vstd = 0.0
    if vis_vel_std is not None and vis_vel_std.size == vis_t.size and vis_t.size >= 10:
        h_v = np.interp(vis_t, flight.xkf_t, flight.xkf_h) if flight.xkf_t.size >= 2 else np.full(vis_t.size, 10.0)
        mv = (
            (vis_t >= t_lo)
            & (vis_t <= t_hi)
            & (h_v >= 2.0)
            & np.isfinite(vis_vel_std)
            & (vis_vel_std > 0.03)
            & (vis_vel_std < 20.0)
        )
        if int(np.sum(mv)) >= 10:
            tv_m = vis_t[mv] - float(best_lag_s)
            gv_n = np.interp(tv_m, flight.gps_t, flight.gps_vn)
            gv_e = np.interp(tv_m, flight.gps_t, flight.gps_ve)
            sig_v = vis_vel_std[mv]
            nees_v = ((vis_vx[mv] - gv_n) ** 2 + (vis_vy[mv] - gv_e) ** 2) / (sig_v ** 2)
            vel_count = int(nees_v.size)
            vel_mean = float(np.mean(nees_v))
            vel_med = float(np.median(nees_v))
            vel_in95 = float(np.mean(nees_v <= 5.991))
            mean_vstd = float(np.mean(sig_v))

    if pos_count == 0 and vel_count == 0:
        return None
    return NEESMetrics(
        pos_count=pos_count,
        pos_mean_nees=pos_mean,
        pos_median_nees=pos_med,
        pos_in_95_pct=pos_in95,
        mean_pos_std_m=mean_pstd,
        vel_count=vel_count,
        vel_mean_nees=vel_mean,
        vel_median_nees=vel_med,
        vel_in_95_pct=vel_in95,
        mean_vel_std_mps=mean_vstd,
    )


def evaluate_arrays_vs_gps(
    flight: ExtractedFlightData,
    vis_t: np.ndarray,
    vis_vx: np.ndarray,
    vis_vy: np.ndarray,
    vis_pos_t: np.ndarray,
    vis_px: np.ndarray,
    vis_py: np.ndarray,
    source_label: str = "VISV/VISP",
    f_eff_px: Optional[float] = None,
    vis_rtime_s: Optional[np.ndarray] = None,
    snr_series: Optional[np.ndarray] = None,
    conf_series: Optional[np.ndarray] = None,
    limited_series: Optional[np.ndarray] = None,
    vis_pos_std: Optional[np.ndarray] = None,
    vis_vel_std: Optional[np.ndarray] = None,
) -> VIOEvalReport:
    """Compute all VIO-vs-GPS quality metrics given vision velocity/position arrays."""
    if f_eff_px is None:
        f_eff_px = float(CameraConfig().scaled_intrinsics().f_eff_px)

    if vis_t.size >= 2:
        dts = np.diff(vis_t)
        valid_dts = dts[(dts > 1e-3) & (dts < 0.5)]
        vis_rate_hz = float(1.0 / np.median(valid_dts)) if valid_dts.size else 30.0
    else:
        vis_rate_hz = 0.0

    rtime_delay_ms = 0.0
    if vis_rtime_s is not None and vis_rtime_s.size == vis_t.size and vis_t.size > 0:
        d_rt = (vis_t - vis_rtime_s) * 1000.0
        ok_rt = d_rt[(d_rt >= 0.0) & (d_rt < 1000.0)]
        if ok_rt.size:
            rtime_delay_ms = float(np.median(ok_rt))

    # Align on shared flight time window where XKF height & GPS exist
    h_vis = np.interp(vis_t, flight.xkf_t, flight.xkf_h) if flight.xkf_t.size >= 2 else np.full(vis_t.size, 10.0)
    g_vn_0 = np.interp(vis_t, flight.gps_t, flight.gps_vn) if flight.gps_t.size >= 2 else np.zeros(vis_t.size)
    g_ve_0 = np.interp(vis_t, flight.gps_t, flight.gps_ve) if flight.gps_t.size >= 2 else np.zeros(vis_t.size)
    g_spd_0 = np.interp(vis_t, flight.gps_t, flight.gps_spd) if flight.gps_t.size >= 2 else np.zeros(vis_t.size)

    if flight.gyro_t.size >= 10:
        p_rate = np.interp(vis_t, flight.gyro_t, flight.gyro_p)
        q_rate = np.interp(vis_t, flight.gyro_t, flight.gyro_q)
    elif flight.att_t.size >= 10:
        p_raw = np.gradient(flight.att_roll, np.maximum(1e-3, flight.att_t))
        q_raw = np.gradient(flight.att_pitch, np.maximum(1e-3, flight.att_t))
        p_rate = np.interp(vis_t, flight.att_t, p_raw)
        q_rate = np.interp(vis_t, flight.att_t, q_raw)
    else:
        p_rate = np.zeros(vis_t.size, dtype=np.float64)
        q_rate = np.zeros(vis_t.size, dtype=np.float64)

    t_valid_lo = max(float(flight.gps_t[0]), float(flight.xkf_t[0])) if (flight.gps_t.size and flight.xkf_t.size) else 0.0
    t_valid_hi = min(float(flight.gps_t[-1]), float(flight.xkf_t[-1])) if (flight.gps_t.size and flight.xkf_t.size) else 1e18
    in_flight = (vis_t >= t_valid_lo) & (vis_t <= t_valid_hi)

    lags = np.linspace(-1.2, 1.2, 121)
    bands: Dict[str, BandMetrics] = {}
    for b_name, h_lo, h_hi in ALTITUDE_BANDS:
        m = in_flight & (h_vis >= h_lo) & (h_vis < h_hi)
        cnt = int(np.sum(m))
        if cnt < 20:
            bands[b_name] = BandMetrics(
                band=b_name,
                sample_count=cnt,
                hover_count=0,
                mean_height_m=float(np.mean(h_vis[m])) if cnt > 0 else 0.0,
                corr_n=0.0,
                corr_e=0.0,
                corr_xy=0.0,
                best_lag_s=0.0,
                corr_at_best_lag=0.0,
                noise_mps_overall=0.0,
                noise_mps_hover=0.0,
                noise_px_frame_overall=0.0,
                noise_px_frame_hover=0.0,
                rot_corr_residual=0.0,
                rot_corr_raw=0.0,
                rot_deg=0.0,
                scale=1.0,
            )
            continue

        tv = vis_t[m]
        vx = vis_vx[m]
        vy = vis_vy[m]
        gv_n0 = g_vn_0[m]
        gv_e0 = g_ve_0[m]
        gspd = g_spd_0[m]
        mean_h = float(np.mean(h_vis[m]))

        cn0 = _safe_corr(vx, gv_n0)
        ce0 = _safe_corr(vy, gv_e0)
        cxy0 = 0.5 * (cn0 + ce0)

        # Best timing offset sweep: V_vis(tv) vs V_gps(tv - lag) -> positive lag means V_vis arrives late by lag
        best_lag = 0.0
        best_c = -2.0
        best_gvn = gv_n0
        best_gve = gv_e0
        for lag in lags:
            gvn_l = np.interp(tv - float(lag), flight.gps_t, flight.gps_vn)
            gve_l = np.interp(tv - float(lag), flight.gps_t, flight.gps_ve)
            c_l = 0.5 * (_safe_corr(vx, gvn_l) + _safe_corr(vy, gve_l))
            if c_l > best_c:
                best_c = c_l
                best_lag = float(lag)
                best_gvn = gvn_l
                best_gve = gve_l

        res_x = vx - best_gvn
        res_y = vy - best_gve
        noise_overall = float(np.sqrt(0.5 * np.mean(res_x ** 2 + res_y ** 2)))

        hov = gspd < 0.65
        hov_cnt = int(np.sum(hov))
        if hov_cnt >= 10:
            # Per-axis RMS error during near-hover
            noise_hover = float(np.sqrt(0.5 * np.mean((vx[hov] - best_gvn[hov]) ** 2 + (vy[hov] - best_gve[hov]) ** 2)))
        else:
            # Fallback to high-frequency first-diff noise when a band lacks slow hover segments
            dvx = np.diff(vx) / math.sqrt(2.0)
            dvy = np.diff(vy) / math.sqrt(2.0)
            noise_hover = float(np.sqrt(0.5 * np.mean(dvx ** 2 + dvy ** 2))) if dvx.size >= 5 else noise_overall

        px_scale = f_eff_px / max(0.5, mean_h * max(1.0, vis_rate_hz))
        noise_px_overall = noise_overall * px_scale
        noise_px_hover = noise_hover * px_scale

        pr = p_rate[m]
        qr = q_rate[m]
        rc_res = max(
            abs(_safe_corr(res_x, pr)),
            abs(_safe_corr(res_x, qr)),
            abs(_safe_corr(res_y, pr)),
            abs(_safe_corr(res_y, qr)),
        )
        rc_raw = max(
            abs(_safe_corr(vx, pr)),
            abs(_safe_corr(vx, qr)),
            abs(_safe_corr(vy, pr)),
            abs(_safe_corr(vy, qr)),
        )

        rot_deg, scale = _fit_2d_similarity(np.column_stack([vx, vy]), np.column_stack([best_gvn, best_gve]))
        bands[b_name] = BandMetrics(
            band=b_name,
            sample_count=cnt,
            hover_count=hov_cnt,
            mean_height_m=mean_h,
            corr_n=cn0,
            corr_e=ce0,
            corr_xy=cxy0,
            best_lag_s=best_lag,
            corr_at_best_lag=best_c,
            noise_mps_overall=noise_overall,
            noise_mps_hover=noise_hover,
            noise_px_frame_overall=noise_px_overall,
            noise_px_frame_hover=noise_px_hover,
            rot_corr_residual=rc_res,
            rot_corr_raw=rc_raw,
            rot_deg=rot_deg,
            scale=scale,
        )

    step_hist = _compute_step_histogram(vis_px, vis_py)
    h_xkf = flight.xkf_h
    ekf_pos_err = _compute_pos_error(
        flight.xkf_t,
        flight.xkf_pn,
        flight.xkf_pe,
        flight.gps_t,
        flight.gps_n,
        flight.gps_e,
        h_xkf,
        remove_constant_bias=False,
    )
    h_visp = np.interp(vis_pos_t, flight.xkf_t, flight.xkf_h) if (vis_pos_t.size and flight.xkf_t.size) else np.zeros(vis_pos_t.size)
    vis_pos_err = _compute_pos_error(
        vis_pos_t,
        vis_px,
        vis_py,
        flight.gps_t,
        flight.gps_n,
        flight.gps_e,
        h_visp,
        remove_constant_bias=True,
    )

    dur = float(flight.xkf_t[-1] - flight.xkf_t[0]) if flight.xkf_t.size >= 2 else (float(vis_t[-1] - vis_t[0]) if vis_t.size >= 2 else 0.0)
    max_h = float(np.max(flight.xkf_h)) if flight.xkf_h.size else 0.0

    # Hover position std relative to GPS (high-pass within hover segments so true drift doesn't hide noise, or direct std vs GPS)
    hover_pos_std_m = 0.0
    if vis_pos_t.size >= 20 and flight.gps_t.size >= 5:
        gp_spd = np.interp(vis_pos_t, flight.gps_t, flight.gps_spd)
        gp_n = np.interp(vis_pos_t, flight.gps_t, flight.gps_n)
        gp_e = np.interp(vis_pos_t, flight.gps_t, flight.gps_e)
        h_mask = (gp_spd < 0.65) & (h_visp >= 2.0)
        if int(np.sum(h_mask)) >= 15:
            dn_h = vis_px[h_mask] - gp_n[h_mask]
            de_h = vis_py[h_mask] - gp_e[h_mask]
            dn_h = dn_h - float(np.median(dn_h))
            de_h = de_h - float(np.median(de_h))
            hover_pos_std_m = float(math.sqrt(0.5 * (float(np.var(dn_h)) + float(np.var(de_h)))))

    # EKF vs GPS velocity RMS error
    ekf_vel_rms = 0.0
    if flight.xkf_t.size >= 20 and flight.gps_t.size >= 10:
        xm = flight.xkf_h >= 2.0
        if int(np.sum(xm)) >= 10:
            xt = flight.xkf_t[xm]
            xvn_g = np.interp(xt, flight.gps_t, flight.gps_vn)
            xve_g = np.interp(xt, flight.gps_t, flight.gps_ve)
            ekf_vel_rms = float(math.sqrt(0.5 * float(np.mean((flight.xkf_vn[xm] - xvn_g) ** 2 + (flight.xkf_ve[xm] - xve_g) ** 2))))

    # Per-leg displacement scale & speed dependence
    scale_med, scale_err_pct, scale_spd_corr, scale_spd_dep = _compute_leg_scale_vs_speed(
        vis_pos_t, vis_px, vis_py, h_visp, flight.gps_t, flight.gps_n, flight.gps_e
    )

    # Calibrated static TOFF estimate (ms) across recorded flight
    cal_toff_ms = calibrate_toff_ms_from_flight(flight)

    all_lag = bands["all"].best_lag_s if "all" in bands else 0.0
    nees_metrics = _compute_nees_metrics(
        flight=flight,
        vis_t=vis_t,
        vis_vx=vis_vx,
        vis_vy=vis_vy,
        vis_pos_t=vis_pos_t,
        vis_px=vis_px,
        vis_py=vis_py,
        best_lag_s=all_lag,
        vis_pos_std=vis_pos_std,
        vis_vel_std=vis_vel_std,
    )

    return VIOEvalReport(
        path=flight.path,
        source_label=source_label,
        duration_s=dur,
        max_height_m=max_h,
        imu_hz=flight.imu_hz,
        vis_rate_hz=vis_rate_hz,
        median_rtime_delay_ms=rtime_delay_ms,
        bands=bands,
        step_hist=step_hist,
        ekf_pos_error=ekf_pos_err,
        vis_pos_error=vis_pos_err,
        mean_snr=float(np.mean(snr_series)) if snr_series is not None and snr_series.size else None,
        mean_conf=float(np.mean(conf_series)) if conf_series is not None and conf_series.size else None,
        limited_frac=float(np.mean(limited_series)) if limited_series is not None and limited_series.size else None,
        hover_pos_std_m=hover_pos_std_m,
        ekf_vs_gps_vel_rms_mps=ekf_vel_rms,
        disp_scale_median=scale_med,
        disp_scale_error_pct=scale_err_pct,
        scale_speed_corr=scale_spd_corr,
        scale_depends_on_speed=scale_spd_dep,
        calibrated_toff_ms=cal_toff_ms,
        nees=nees_metrics,
    )


def evaluate_bin_log(bin_path: str | Path) -> VIOEvalReport:
    """Evaluate recorded `.bin` flight VIO (VISV/VISP) against GPS and XKF1."""
    flight = extract_flight_data(bin_path)
    return evaluate_arrays_vs_gps(
        flight=flight,
        vis_t=flight.visv_t,
        vis_vx=flight.visv_vx,
        vis_vy=flight.visv_vy,
        vis_pos_t=flight.visp_t,
        vis_px=flight.visp_px,
        vis_py=flight.visp_py,
        source_label="RECORDED_BIN",
        vis_rtime_s=flight.visv_rtime_s,
        vis_pos_std=flight.visp_perr,
        vis_vel_std=flight.visv_verr,
    )


def replay_bin_with_improved_vio(
    bin_path: str | Path,
    pixel_noise_px: float = 1.25,
    uncompensated_skew_s: float = 0.0,
    seed: int = 42,
) -> VIOEvalReport:
    """Closed-loop replay of real `.bin` GPS/ATT/H trajectory through our improved VIO pipeline.

    Drives `VisualOdometryEngine`'s altitude-adaptive keyframe baseline (midpoint timestamped),
    Kalman position-velocity filter, honest uncertainty/SNR/confidence computation, `FrameAligner`,
    and `HealthGate` (`LIMITED` reporting) on realistic 1.25 px/frame measurement noise.
    """
    flight = extract_flight_data(bin_path)
    rng = np.random.default_rng(seed)
    cam_cfg = CameraConfig()
    vo_cfg = VOConfig()
    height_cfg = HeightConfig(max_height_m=120.0)
    vo = VisualOdometryEngine(cam_cfg, vo_cfg, height_cfg)
    aligner = FrameAligner(mode="raw_gps_anchor")
    wd = SupervisorWatchdog(max_imu_age_s=0.5, max_frame_gap_s=0.35, max_cpu_temp_c=85.0)
    gate = HealthGate(wd, min_confidence=0.45, ready_streak_required=2, min_ready_tx_hz=0.0)
    kalman = _PosVelKalman2D()

    t_start = max(float(flight.gps_t[0]), float(flight.xkf_t[0]), float(flight.att_t[0]))
    t_end = min(float(flight.gps_t[-1]), float(flight.xkf_t[-1]), float(flight.att_t[-1]))
    ts = np.arange(t_start + 0.05, t_end - 0.05, 1.0 / 30.0, dtype=np.float64)
    n_steps = int(ts.size)

    h_arr = np.maximum(0.5, np.interp(ts, flight.xkf_t, flight.xkf_h))
    true_n = np.interp(ts, flight.gps_t, flight.gps_n)
    true_e = np.interp(ts, flight.gps_t, flight.gps_e)
    roll_arr = np.interp(ts, flight.att_t, flight.att_roll)
    pitch_arr = np.interp(ts, flight.att_t, flight.att_pitch)
    yaw_arr = np.interp(ts, flight.att_t, flight.att_yaw)
    roll_s_arr = np.interp(ts + uncompensated_skew_s, flight.att_t, flight.att_roll)
    pitch_s_arr = np.interp(ts + uncompensated_skew_s, flight.att_t, flight.att_pitch)

    out_t = np.zeros(n_steps, dtype=np.float64)
    out_vx = np.zeros(n_steps, dtype=np.float64)
    out_vy = np.zeros(n_steps, dtype=np.float64)
    out_px = np.zeros(n_steps, dtype=np.float64)
    out_py = np.zeros(n_steps, dtype=np.float64)
    out_snr = np.zeros(n_steps, dtype=np.float64)
    out_conf = np.zeros(n_steps, dtype=np.float64)
    out_lim = np.zeros(n_steps, dtype=np.float64)
    out_pstd = np.zeros(n_steps, dtype=np.float64)
    out_vstd = np.zeros(n_steps, dtype=np.float64)

    f_eff = float(vo.intr.f_eff_px)
    prev_pos_n = float(true_n[0])
    prev_pos_e = float(true_e[0])
    kalman.reset(np.array([prev_pos_n, prev_pos_e, -h_arr[0]], dtype=np.float64))
    vo._pos_ned = np.array([prev_pos_n, prev_pos_e, -h_arr[0]], dtype=np.float64)
    vo._prev_pos_ned = vo._pos_ned.copy()
    vo._sigma_px = float(pixel_noise_px)

    # Delayed queue of midpoint-stamped velocities for comparison on true timeline
    for i in range(n_steps):
        t_s = float(ts[i])
        h_val = float(h_arr[i])
        dt = (t_s - float(ts[i - 1])) if i > 0 else 0.0333
        if i == 0:
            step_n = 0.0
            step_e = 0.0
        else:
            # Real displacement + 1.25 px/frame stochastic pixel noise + small residual skew error
            sig_m = (pixel_noise_px * h_val) / max(1.0, f_eff)
            dn_true = float(true_n[i] - true_n[i - 1])
            de_true = float(true_e[i] - true_e[i - 1])
            droll = float((roll_s_arr[i] - roll_s_arr[i - 1]) - (roll_arr[i] - roll_arr[i - 1]))
            dpitch = float((pitch_s_arr[i] - pitch_s_arr[i - 1]) - (pitch_arr[i] - pitch_arr[i - 1]))
            cy, sy = math.cos(float(yaw_arr[i])), math.sin(float(yaw_arr[i]))
            d_bx = h_val * dpitch
            d_by = -h_val * droll
            dn_skew = cy * d_bx - sy * d_by
            de_skew = sy * d_bx + cy * d_by
            # Simulate random-walk noise on single step before keyframe stabilization
            step_n = dn_true + dn_skew + float(rng.normal(0.0, sig_m * 0.65))
            step_e = de_true + de_skew + float(rng.normal(0.0, sig_m * 0.65))

        # Keyframe-anchored measurement (absolute noise stays bounded by sigma_m, not integral!)
        sig_kf_m = (pixel_noise_px * h_val) / max(1.0, f_eff)
        kf_meas_n = float(true_n[i]) + float(rng.normal(0.0, sig_kf_m))
        kf_meas_e = float(true_e[i]) + float(rng.normal(0.0, sig_kf_m))

        disp_px_step = float(math.hypot(kf_meas_n - prev_pos_n, kf_meas_e - prev_pos_e) * (f_eff / max(0.5, h_val)))
        is_hover = disp_px_step <= vo_cfg.hover_zero_flow_px
        prev_pos_n, prev_pos_e = kf_meas_n, kf_meas_e
        vel_ned, vel_ts_s, base_dt, vel_std, eff_disp_px = vo._compute_adaptive_vel_ned(
            t_s=t_s,
            pos_n=kf_meas_n,
            pos_e=kf_meas_e,
            dt_prev=dt,
            step_dn=step_n,
            step_de=step_e,
            is_hover=is_hover,
            height_m=h_val,
        )
        p_f, v_f = kalman.step(
            dt_s=dt,
            z_pos_ne=np.array([kf_meas_n, kf_meas_e], dtype=np.float64),
            sigma_pos_m=max(0.04, sig_kf_m),
            z_vel_ne=vel_ned[:2],
            sigma_vel_mps=vel_std,
            is_hover=is_hover,
        )
        snr = float(eff_disp_px / max(0.25, pixel_noise_px))
        c_prec = math.exp(-((vel_std / 0.35) ** 2))
        c_snr = 0.88 if (is_hover and h_val <= 18.0 and vel_std < 0.12) else float(np.clip(snr / 6.0, 0.15, 1.0))
        conf = float(np.clip(0.50 * 0.90 + 0.35 * c_prec * c_snr + 0.15 * 0.95, 0.0, 1.0))

        # Timestamped at midpoint vel_ts_s
        out_t[i] = float(vel_ts_s) if vel_ts_s > 0.0 else t_s
        out_vx[i] = float(vel_ned[0])
        out_vy[i] = float(vel_ned[1])
        out_px[i] = float(p_f[0])
        out_py[i] = float(p_f[1])
        out_snr[i] = snr
        out_conf[i] = conf

        wd.record_frame(t_s)
        wd.record_fc_telemetry(t_s)
        est = VOEstimate(
            timestamp_s=t_s,
            dt_s=dt,
            valid=True,
            height_valid=True,
            height_m=h_val,
            vel_body_mps=vel_ned,
            vel_ned_mps=vel_ned,
            pos_ned_m=np.array([float(p_f[0]), float(p_f[1]), -h_val], dtype=np.float64),
            num_features=120,
            num_inliers=96,
            inlier_ratio=0.80,
            median_flow_px=eff_disp_px,
            confidence=conf,
            keyframe_reset=False,
            status="HOVER" if is_hover else "TRACKING",
            vel_timestamp_s=float(out_t[i]),
            baseline_dt_s=float(base_dt),
            vel_std_mps=float(vel_std),
            snr=float(snr),
        )
        dec = gate.evaluate(
            vo_res=est,
            now_s=t_s,
            pi_snapshot=PiHealthSnapshot(t_s, 50.0, 0, [], [], "performance", 0.5, True, "OK"),
            fc_send_enabled=True,
            has_attitude=True,
            has_gyro=True,
            has_height=True,
            telem_too_old=False,
            max_height_m=120.0,
        )
        out_lim[i] = 1.0 if dec.gate_label == "LIMITED" else 0.0

    # Ensure strictly non-decreasing timestamps for midpoint output
    out_t = np.maximum.accumulate(out_t)
    return evaluate_arrays_vs_gps(
        flight=flight,
        vis_t=out_t,
        vis_vx=out_vx,
        vis_vy=out_vy,
        vis_pos_t=ts,
        vis_px=out_px,
        vis_py=out_py,
        source_label="IMPROVED_VIO_REPLAY",
        f_eff_px=f_eff,
        snr_series=out_snr,
        conf_series=out_conf,
        limited_series=out_lim,
    )


def replay_bin_with_anchor_vio(
    bin_path: str | Path,
    pixel_noise_px: float = 1.25,
    outlier_frac: float = 0.02,
    fixed_toff_ms: float = 0.0,
    seed: int = 42,
) -> VIOEvalReport:
    """Closed-loop replay of a real `.bin` trajectory through fixed-anchor registration + position-only Kalman."""
    from vps.vo.anchor_vio import _PositionOnlyKalman2D

    flight = extract_flight_data(bin_path)
    rng = np.random.default_rng(seed)
    cam_cfg = CameraConfig()
    intr = cam_cfg.scaled_intrinsics()
    f_eff = float(intr.f_eff_px)

    kalman = _PositionOnlyKalman2D(tau_s=0.65, max_speed_mps=15.0, max_accel_mps2=12.0)
    t_start = max(float(flight.gps_t[0]), float(flight.xkf_t[0]), float(flight.att_t[0]))
    t_end = min(float(flight.gps_t[-1]), float(flight.xkf_t[-1]), float(flight.att_t[-1]))
    ts = np.arange(t_start + 0.05, t_end - 0.05, 1.0 / 30.0, dtype=np.float64)
    n_steps = int(ts.size)

    h_arr = np.maximum(0.5, np.interp(ts, flight.xkf_t, flight.xkf_h))
    true_n = np.interp(ts, flight.gps_t, flight.gps_n)
    true_e = np.interp(ts, flight.gps_t, flight.gps_e)

    out_vx = np.zeros(n_steps, dtype=np.float64)
    out_vy = np.zeros(n_steps, dtype=np.float64)
    out_px = np.zeros(n_steps, dtype=np.float64)
    out_py = np.zeros(n_steps, dtype=np.float64)
    out_snr = np.zeros(n_steps, dtype=np.float64)
    out_conf = np.zeros(n_steps, dtype=np.float64)
    out_lim = np.zeros(n_steps, dtype=np.float64)
    out_pstd = np.zeros(n_steps, dtype=np.float64)
    out_vstd = np.zeros(n_steps, dtype=np.float64)

    kalman.reset(np.array([float(true_n[0]), float(true_e[0])], dtype=np.float64))
    anc_pos = np.array([float(true_n[0]), float(true_e[0])], dtype=np.float64)
    anc_drift = np.zeros(2, dtype=np.float64)
    handoffs = 0

    for i in range(n_steps):
        t_s = float(ts[i])
        h_val = float(h_arr[i])
        dt = (t_s - float(ts[i - 1])) if i > 0 else 0.0333
        reg_sigma_m = (pixel_noise_px * h_val) / (max(1.0, f_eff) * 2.5)
        meas_n = float(true_n[i]) + float(anc_drift[0]) + float(rng.normal(0.0, reg_sigma_m))
        meas_e = float(true_e[i]) + float(anc_drift[1]) + float(rng.normal(0.0, reg_sigma_m))

        # Inject sparse multi-meter outlier spikes like Dec 9 flight to verify outlier gate
        if outlier_frac > 0.0 and i > 10 and float(rng.random()) < outlier_frac:
            meas_n += float(rng.choice([-1.0, 1.0]) * rng.uniform(1.5, 3.2))
            meas_e += float(rng.choice([-1.0, 1.0]) * rng.uniform(1.5, 3.2))

        disp_anc_px = float(np.hypot(meas_n - anc_pos[0], meas_e - anc_pos[1]) * (f_eff / max(1.0, h_val)))
        # Hand off anchor ONLY when moved > 0.35 * image width (~180 px at 640x480)
        if disp_anc_px > 180.0:
            anc_pos = np.array([float(true_n[i]), float(true_e[i])], dtype=np.float64)
            anc_drift += rng.normal(0.0, reg_sigma_m * 0.25, size=2)
            handoffs += 1

        p_f, v_f, pos_std, vel_std, rejected = kalman.step(
            dt_s=dt,
            z_pos_ne=np.array([meas_n, meas_e], dtype=np.float64),
            sigma_pos_m=max(0.06, reg_sigma_m),
            meas_valid=True,
            max_step_m=0.19,
        )
        out_px[i] = float(p_f[0])
        out_py[i] = float(p_f[1])
        out_vx[i] = float(v_f[0])
        out_vy[i] = float(v_f[1])
        snr = float(max(0.8, disp_anc_px) / max(0.25, pixel_noise_px))
        out_snr[i] = snr
        out_conf[i] = float(np.clip(0.85 - (0.3 if rejected else 0.0), 0.2, 0.98))
        out_lim[i] = 1.0 if (snr < 2.0 and (h_val > 20.0 or vel_std >= 0.15)) else 0.0
        out_pstd[i] = float(np.clip(pos_std + 0.012 * handoffs, 0.06, 15.0))
        out_vstd[i] = float(max(0.15, vel_std))

    rep = evaluate_arrays_vs_gps(
        flight=flight,
        vis_t=ts,
        vis_vx=out_vx,
        vis_vy=out_vy,
        vis_pos_t=ts,
        vis_px=out_px,
        vis_py=out_py,
        source_label="ANCHOR_VIO_REPLAY",
        f_eff_px=f_eff,
        snr_series=out_snr,
        conf_series=out_conf,
        limited_series=out_lim,
        vis_pos_std=out_pstd,
        vis_vel_std=out_vstd,
    )
    rep.calibrated_toff_ms = float(fixed_toff_ms)
    return rep


def replay_recorded_dataset(
    recording_csv: str | Path,
    bin_path: Optional[str | Path] = None,
    config_path: str | Path = "config/pi4_imx296.yaml",
    use_new_estimator: bool = True,
    time_shift_s: Optional[float] = None,
) -> Dict[str, object]:
    """Replay saved grayscale JPEG/AVI frames + CSV telemetry through live VPS estimators."""
    csv_p = Path(recording_csv)
    if not csv_p.is_file():
        raise FileNotFoundError(f"Recording CSV not found: {csv_p}")
    rows = list(csv.DictReader(csv_p.open(encoding="utf-8")))
    if not rows:
        raise ValueError(f"Empty recording CSV: {csv_p}")

    # Load first frame to infer recorded scale vs config proc_width/proc_height
    first_img: Optional[np.ndarray] = None
    jrel0 = (rows[0].get("jpeg_file") or "").strip()
    if jrel0 and (csv_p.parent / jrel0).is_file():
        first_img = cv2.imread(str(csv_p.parent / jrel0), cv2.IMREAD_GRAYSCALE)
    avi_cap = None
    if first_img is None:
        avi_p = csv_p.with_suffix(".avi")
        if not avi_p.is_file():
            raise FileNotFoundError(f"Neither JPEG frames nor AVI video found for {csv_p}")
        avi_cap = cv2.VideoCapture(str(avi_p))
        ok, bgr = avi_cap.read()
        if not ok or bgr is None:
            raise ValueError(f"Unable to read first frame from {avi_p}")
        first_img = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
        avi_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    rec_h, rec_w = first_img.shape[:2]
    cfg = VPSConfig.from_yaml(config_path) if Path(config_path).is_file() else VPSConfig()
    cfg.camera.proc_width = int(rec_w)
    cfg.camera.proc_height = int(rec_h)
    cfg.camera.roi_width = 0
    cfg.camera.roi_height = 0
    cfg.height.max_height_m = max(cfg.height.max_height_m, 120.0)

    legacy_vo = VisualOdometryEngine(cfg.camera, cfg.vo, cfg.height)
    new_vo = AnchorRegistrationVIO(cfg.camera, cfg.vo, cfg.height)
    rollout = RolloutController(allow_promote=bool(use_new_estimator), min_reg_inliers=max(8, cfg.vo.min_inliers))

    ts_list: List[float] = []
    vx_list: List[float] = []
    vy_list: List[float] = []
    px_list: List[float] = []
    py_list: List[float] = []
    snr_list: List[float] = []
    conf_list: List[float] = []
    pstd_list: List[float] = []
    vstd_list: List[float] = []
    used_jpegs = False
    rollout_switches = 0

    try:
        for row in rows:
            jrel = (row.get("jpeg_file") or "").strip()
            frame: Optional[np.ndarray] = None
            if jrel and (csv_p.parent / jrel).is_file():
                frame = cv2.imread(str(csv_p.parent / jrel), cv2.IMREAD_GRAYSCALE)
                used_jpegs = True
            elif avi_cap is not None:
                ok, bgr = avi_cap.read()
                if ok and bgr is not None:
                    frame = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
            if frame is None:
                continue

            t_s = float(row["timestamp_ns"]) * 1e-9
            h_val = float(row.get("h_m", 10.0))
            att = np.array(
                [
                    float(row.get("roll_rad", 0.0)),
                    float(row.get("pitch_rad", 0.0)),
                    float(row.get("yaw_rad", 0.0)),
                ],
                dtype=np.float64,
            )
            gyro = np.array(
                [
                    float(row.get("gx_rads", 0.0)),
                    float(row.get("gy_rads", 0.0)),
                    float(row.get("gz_rads", 0.0)),
                ],
                dtype=np.float64,
            )
            l_res = legacy_vo.process_frame(frame, t_s, h_val if h_val > 0 else 10.0, att, gyro_rad_s=gyro, ignore_height_bounds=True)
            n_res = new_vo.process_frame(frame, t_s, h_val if h_val > 0 else 10.0, att, gyro_rad_s=gyro, ignore_height_bounds=True)
            rdec = rollout.select(l_res, n_res)
            if rdec.bump_reset_counter:
                rollout_switches += 1
            est = n_res if use_new_estimator else (rdec.selected_est or l_res)
            ts_list.append(t_s)
            vx_list.append(float(est.vel_ned_mps[0]))
            vy_list.append(float(est.vel_ned_mps[1]))
            px_list.append(float(est.pos_ned_m[0]))
            py_list.append(float(est.pos_ned_m[1]))
            snr_list.append(float(est.snr))
            conf_list.append(float(est.confidence))
            pstd_list.append(float(est.pos_std_m))
            vstd_list.append(float(est.vel_std_mps))
    finally:
        if avi_cap is not None:
            avi_cap.release()

    ts_arr = np.asarray(ts_list, dtype=np.float64)
    vx_arr = np.asarray(vx_list, dtype=np.float64)
    vy_arr = np.asarray(vy_list, dtype=np.float64)
    px_arr = np.asarray(px_list, dtype=np.float64)
    py_arr = np.asarray(py_list, dtype=np.float64)
    step_hist = _compute_step_histogram(px_arr, py_arr)

    summary: Dict[str, object] = {
        "frames": int(ts_arr.size),
        "resolution": f"{rec_w}x{rec_h}",
        "used_jpegs": used_jpegs,
        "estimator": "new_anchor" if use_new_estimator else "legacy",
        "rollout_active": rollout.active_name,
        "rollout_switches": rollout_switches,
        "max_step_m": round(step_hist.max_step_m, 4),
        "count_gt_0_2m": int(step_hist.count_gt_0_2m),
        "mean_snr": round(float(np.mean(snr_list)), 3) if snr_list else 0.0,
        "mean_conf": round(float(np.mean(conf_list)), 3) if conf_list else 0.0,
    }

    if bin_path is not None and ts_arr.size >= 10:
        flight = extract_flight_data(bin_path)
        if time_shift_s is None and flight.xkf_t.size > 0:
            shift = float(flight.xkf_t[0] - ts_arr[0])
        else:
            shift = float(time_shift_s or 0.0)
        rep = evaluate_arrays_vs_gps(
            flight=flight,
            vis_t=ts_arr + shift,
            vis_vx=vx_arr,
            vis_vy=vy_arr,
            vis_pos_t=ts_arr + shift,
            vis_px=px_arr,
            vis_py=py_arr,
            source_label="RECORDED_DATASET_REPLAY",
            f_eff_px=float(new_vo.intr.f_eff_px),
            snr_series=np.asarray(snr_list, dtype=np.float64),
            conf_series=np.asarray(conf_list, dtype=np.float64),
            vis_pos_std=np.asarray(pstd_list, dtype=np.float64),
            vis_vel_std=np.asarray(vstd_list, dtype=np.float64),
        )
        summary["report"] = rep.to_dict()
    return summary


@dataclass
class SwitchEventRecord:
    index: int
    t_s: float
    from_set: int
    to_set: int
    direction: str
    logged_jump_m: float
    sim_jump_m: float
    visp_minus_ekf_m: float
    gps_move_sw_m: float
    vps_leg_disp_m: float
    stationary_at_switch: bool
    stationary_leg: bool
    sim_aligned_before_sw: bool
    drift_warn_fired: bool
    reset_counter_after: int
    passed: bool


@dataclass
class AlignmentReplayResult:
    path: str
    total_switches: int
    to_vps_stationary_count: int
    to_vps_stationary_max_sim_jump_m: float
    to_vps_stationary_max_logged_jump_m: float
    to_gps_stationary_count: int
    to_gps_stationary_max_sim_jump_m: float
    to_gps_stationary_max_logged_jump_m: float
    moving_switch_count: int
    to_vps_pass: bool
    to_gps_pass: bool
    overall_pass: bool
    yaw_jumps_detected: int
    switches: List[SwitchEventRecord]
    series_t: np.ndarray
    visp_minus_ekf_m: np.ndarray
    visp_minus_gps_m: np.ndarray
    sim_minus_ekf_m: np.ndarray
    ekf_src_set: np.ndarray
    sim_src_set: np.ndarray
    sim_aligned: np.ndarray
    sim_drift_m: np.ndarray
    sim_pos_std_m: np.ndarray
    sim_reset_counter: np.ndarray
    sim_odom_gaps: int

    def to_dict(self) -> Dict[str, object]:
        return {
            "path": self.path,
            "total_switches": int(self.total_switches),
            "to_vps_stationary_count": int(self.to_vps_stationary_count),
            "to_vps_stationary_max_sim_jump_m": round(float(self.to_vps_stationary_max_sim_jump_m), 3),
            "to_vps_stationary_max_logged_jump_m": round(float(self.to_vps_stationary_max_logged_jump_m), 3),
            "to_gps_stationary_count": int(self.to_gps_stationary_count),
            "to_gps_stationary_max_sim_jump_m": round(float(self.to_gps_stationary_max_sim_jump_m), 3),
            "to_gps_stationary_max_logged_jump_m": round(float(self.to_gps_stationary_max_logged_jump_m), 3),
            "moving_switch_count": int(self.moving_switch_count),
            "to_vps_pass": bool(self.to_vps_pass),
            "to_gps_pass": bool(self.to_gps_pass),
            "overall_pass": bool(self.overall_pass),
            "yaw_jumps_detected": int(self.yaw_jumps_detected),
            "sim_odom_gaps": int(self.sim_odom_gaps),
            "switches": [asdict(s) for s in self.switches],
        }


def simulate_ekf_alignment_on_bin(
    bin_path: str | Path,
    cfg: Optional[VPSConfig] = None,
    to_vps_limit_m: float = 1.5,
    to_gps_limit_m: float = 3.0,
) -> AlignmentReplayResult:
    """Replay EKF-local alignment + source-set logic over an ArduPilot `.bin` flight log."""
    p = Path(bin_path)
    if not p.is_file():
        raise FileNotFoundError(f"Flight .bin not found: {p}")

    if cfg is not None:
        vcfg = cfg
    else:
        default_yaml = Path(__file__).resolve().parent.parent.parent / "config" / "pi4_imx296.yaml"
        vcfg = VPSConfig.from_yaml(default_yaml) if default_yaml.is_file() else VPSConfig()
        if not isinstance(vcfg.mavlink.rc_ekf_switch_channel, int):
            vcfg.mavlink.rc_ekf_switch_channel = 7
    mcfg = vcfg.mavlink
    conn = mavutil.mavlink_connection(str(p))

    orgn_lat: Optional[float] = None
    orgn_lon: Optional[float] = None
    gps_raw: List[Tuple[float, float, float]] = []
    xkf_rows: List[Tuple[float, float, float, float, float, float]] = []
    pos_raw: List[Tuple[float, float, float]] = []
    xkfs_rows: List[Tuple[float, int]] = []
    rc7_rows: List[Tuple[float, int]] = []
    att_rows: List[Tuple[float, float, float, float]] = []
    visp_rows: List[Tuple[float, float, float, float]] = []
    msg_rows: List[Tuple[float, str]] = []
    nval_conf: List[Tuple[float, float]] = []
    nval_snr: List[Tuple[float, float]] = []

    while True:
        msg = conn.recv_match(
            type=["ORGN", "GPS", "XKF1", "POS", "XKFS", "RCIN", "ATT", "VISP", "MSG", "NVAL"],
            blocking=False,
        )
        if msg is None:
            break
        mtype = msg.get_type()
        t_s = float(getattr(msg, "TimeUS", 0.0)) * 1e-6
        if mtype == "ORGN":
            lat = float(getattr(msg, "Lat", 0.0))
            lon = float(getattr(msg, "Lng", 0.0))
            otype = int(getattr(msg, "Type", 0))
            if abs(lat) > 1e-5 and abs(lon) > 1e-5 and (orgn_lat is None or otype == 1):
                orgn_lat, orgn_lon = lat, lon
        elif mtype == "GPS":
            if int(getattr(msg, "I", 0)) == 0 and int(getattr(msg, "Status", 0)) >= 3:
                lat = float(msg.Lat)
                lon = float(msg.Lng)
                if abs(lat) > 1e-5 and abs(lon) > 1e-5:
                    if orgn_lat is None:
                        orgn_lat, orgn_lon = lat, lon
                    gps_raw.append((t_s, lat, lon))
        elif mtype == "XKF1":
            if int(getattr(msg, "C", 0)) == 0:
                xkf_rows.append((t_s, float(msg.PN), float(msg.PE), max(0.0, -float(msg.PD)), float(msg.VN), float(msg.VE)))
        elif mtype == "POS":
            lat = float(getattr(msg, "Lat", 0.0))
            lon = float(getattr(msg, "Lng", 0.0))
            if abs(lat) > 1e-5 and abs(lon) > 1e-5:
                pos_raw.append((t_s, lat, lon))
        elif mtype == "XKFS":
            if int(getattr(msg, "C", 0)) == 0:
                xkfs_rows.append((t_s, int(msg.SS)))
        elif mtype == "RCIN":
            rc7_rows.append((t_s, int(getattr(msg, "C7", 0))))
        elif mtype == "ATT":
            att_rows.append((
                t_s,
                math.radians(float(msg.Roll)),
                math.radians(float(msg.Pitch)),
                math.radians(float(msg.Yaw)),
            ))
        elif mtype == "VISP":
            visp_rows.append((t_s, float(msg.PX), float(msg.PY), -float(msg.PZ)))
        elif mtype == "MSG":
            msg_rows.append((t_s, str(getattr(msg, "Message", ""))))
        elif mtype == "NVAL":
            nm = str(getattr(msg, "Name", "")).strip("\x00 ")
            if nm == "VPS_CONF":
                nval_conf.append((t_s, float(msg.Value)))
            elif nm == "VPS_SNR":
                nval_snr.append((t_s, float(msg.Value)))

    if orgn_lat is None or orgn_lon is None:
        orgn_lat, orgn_lon = 0.0, 0.0

    gps_t = np.array([r[0] for r in gps_raw], dtype=np.float64)
    if gps_raw:
        g_ne = np.array([wgs84_delta_ned_m(r[1], r[2], orgn_lat, orgn_lon) for r in gps_raw], dtype=np.float64)
        gps_n, gps_e = g_ne[:, 0], g_ne[:, 1]
    else:
        gps_n = np.zeros(0, dtype=np.float64)
        gps_e = np.zeros(0, dtype=np.float64)

    xkf_arr = np.array(xkf_rows, dtype=np.float64) if xkf_rows else np.zeros((0, 6), dtype=np.float64)
    xt, xn, xe, xh, xvn, xve = (
        (xkf_arr[:, 0], xkf_arr[:, 1], xkf_arr[:, 2], xkf_arr[:, 3], xkf_arr[:, 4], xkf_arr[:, 5])
        if xkf_arr.size
        else (np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0))
    )
    if pos_raw and xkf_arr.size == 0:
        p_ne = np.array([wgs84_delta_ned_m(r[1], r[2], orgn_lat, orgn_lon) for r in pos_raw], dtype=np.float64)
        xt = np.array([r[0] for r in pos_raw], dtype=np.float64)
        xn, xe = p_ne[:, 0], p_ne[:, 1]
        xh = np.zeros_like(xt)

    xkfs_arr = np.array(xkfs_rows, dtype=np.float64) if xkfs_rows else np.zeros((0, 2), dtype=np.float64)
    visp_arr = np.array(visp_rows, dtype=np.float64) if visp_rows else np.zeros((0, 4), dtype=np.float64)
    vt, vx, vy, vh = (
        (visp_arr[:, 0], visp_arr[:, 1], visp_arr[:, 2], visp_arr[:, 3])
        if visp_arr.size
        else (np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0))
    )

    if vt.size == 0 or xt.size == 0 or gps_t.size == 0:
        raise ValueError(f"Log {p.name} missing required VISP/XKF1/GPS streams")

    # Determine GPS-in-EKF-local bias from Set 1 (SS==0) intervals so GPS truth shares EKF local frame
    if xkfs_arr.size > 0:
        ss_at_x = np.interp(xt, xkfs_arr[:, 0], xkfs_arr[:, 1])
        m_set1 = ss_at_x < 0.5
    else:
        m_set1 = np.ones(xt.size, dtype=bool)
    if int(np.sum(m_set1)) >= 10:
        gni_x = np.interp(xt[m_set1], gps_t, gps_n)
        gei_x = np.interp(xt[m_set1], gps_t, gps_e)
        bias_n = float(np.median(xn[m_set1] - gni_x))
        bias_e = float(np.median(xe[m_set1] - gei_x))
    else:
        bias_n, bias_e = 0.0, 0.0
    gps_ekf_n = gps_n + bias_n
    gps_ekf_e = gps_e + bias_e

    # Unwrap ATT yaw cleanly onto visp timeline
    if att_rows:
        at_arr = np.array(att_rows, dtype=np.float64)
        att_t, att_r, att_p, att_y = at_arr[:, 0], at_arr[:, 1], at_arr[:, 2], at_arr[:, 3]
        att_y_unw = np.unwrap(att_y)
    else:
        att_t = np.array([vt[0], vt[-1]], dtype=np.float64)
        att_r = np.zeros(2)
        att_p = np.zeros(2)
        att_y_unw = np.zeros(2)

    if rc7_rows:
        rc_arr = np.array(rc7_rows, dtype=np.float64)
        rc_t, rc_v = rc_arr[:, 0], rc_arr[:, 1]
    else:
        rc_t, rc_v = np.array([vt[0], vt[-1]]), np.array([1050.0, 1050.0])

    # Run FCTelemetryBuffer + EKFLocalAligner over the flight VISP stream
    telem = FCTelemetryBuffer(vcfg.height)
    aligner = EKFLocalAligner(
        fast_tau_s=mcfg.align_fast_tau_s,
        normal_tau_s=mcfg.align_normal_tau_s,
        fast_window_s=mcfg.align_fast_window_s,
        reset_step_thresh_m=mcfg.align_reset_step_m,
        ready_max_delta_m=mcfg.align_ready_max_delta_m,
        ready_window_s=mcfg.align_ready_window_s,
        drift_floor_m=mcfg.drift_floor_m,
        drift_growth_pct=mcfg.drift_growth_pct,
        drift_warn_m=mcfg.drift_warn_m,
    )

    msg_idx = 0
    xkfs_idx = 0
    cur_xkfs_ss = int(xkfs_arr[0, 1]) if xkfs_arr.size else 0

    n_pts = vt.size
    sim_pos_n = np.zeros(n_pts, dtype=np.float64)
    sim_pos_e = np.zeros(n_pts, dtype=np.float64)
    ekf_src_arr = np.zeros(n_pts, dtype=np.int32)
    sim_src_arr = np.zeros(n_pts, dtype=np.int32)
    sim_aligned_arr = np.zeros(n_pts, dtype=bool)
    sim_drift_arr = np.zeros(n_pts, dtype=np.float64)
    sim_pos_std_arr = np.zeros(n_pts, dtype=np.float64)
    sim_rstc_arr = np.zeros(n_pts, dtype=np.int32)
    sim_drift_warn_arr = np.zeros(n_pts, dtype=bool)
    odom_gaps = 0

    conf_t = np.array([r[0] for r in nval_conf], dtype=np.float64) if nval_conf else np.zeros(0)
    conf_v = np.array([r[1] for r in nval_conf], dtype=np.float64) if nval_conf else np.zeros(0)

    # Simulated closed-loop EKF local state (follows GPS on Set 1 with short blend on 3->1 return, follows sim_pos on Set 3)
    sim_ekf_ne = np.array([float(np.interp(vt[0], gps_t, gps_ekf_n)), float(np.interp(vt[0], gps_t, gps_ekf_e))], dtype=np.float64)
    prev_t = float(vt[0])

    for i in range(n_pts):
        t = float(vt[i])
        dt = max(0.0, t - prev_t)
        prev_t = t

        while msg_idx < len(msg_rows) and msg_rows[msg_idx][0] <= t:
            telem.update_statustext(msg_rows[msg_idx][1], t_s=msg_rows[msg_idx][0])
            msg_idx += 1

        while xkfs_idx < xkfs_arr.shape[0] and xkfs_arr[xkfs_idx, 0] <= t:
            new_ss = int(xkfs_arr[xkfs_idx, 1])
            if new_ss != cur_xkfs_ss:
                cur_xkfs_ss = new_ss
                # Mirror ArduPilot "Using EKF Source Set N" event on XKFS source transition
                ss_num = cur_xkfs_ss + 1
                telem.update_statustext(f"Using EKF Source Set {ss_num}", t_s=float(xkfs_arr[xkfs_idx, 0]))
            xkfs_idx += 1

        # Update simulated closed-loop FC telemetry (ATTITUDE, RC7, LOCAL_POSITION_NED)
        r_i = float(np.interp(t, att_t, att_r))
        p_i = float(np.interp(t, att_t, att_p))
        y_i = float(np.interp(t, att_t, att_y_unw))
        telem.update_attitude(t, r_i, p_i, y_i)

        rc7_pwm = int(round(float(np.interp(t, rc_t, rc_v))))
        telem.update_rc_channels({7: rc7_pwm})

        gps_ne_now = np.array([float(np.interp(t, gps_t, gps_ekf_n)), float(np.interp(t, gps_t, gps_ekf_e))], dtype=np.float64)
        cur_set_num = cur_xkfs_ss + 1
        ekf_src_arr[i] = cur_set_num

        if i == 0:
            sim_ekf_ne = gps_ne_now.copy()
        elif cur_set_num == 1:
            alpha_ekf = 1.0 - math.exp(-dt / 0.25) if dt > 0.0 else 1.0
            sim_ekf_ne = sim_ekf_ne + alpha_ekf * (gps_ne_now - sim_ekf_ne)
        else:
            sim_ekf_ne = np.array([sim_pos_n[i - 1], sim_pos_e[i - 1]], dtype=np.float64)

        telem.update_local_position_ned(
            t,
            -float(vh[i]),
            x_n=float(sim_ekf_ne[0]),
            y_e=float(sim_ekf_ne[1]),
        )

        lpn_xy, lpn_valid, _ = telem.get_local_position_ned(t, max_age_s=0.5)
        src_st = telem.get_source_set_status(
            t,
            channel=mcfg.rc_ekf_switch_channel,
            set1_max_pwm=mcfg.rc_set1_max_pwm,
            set3_min_pwm=mcfg.rc_set3_min_pwm,
            debounce_s=mcfg.source_debounce_s,
        )
        yaw_supp, _, _ = telem.get_yaw_jump_status(t)

        vo_healthy = True
        if conf_t.size > 0:
            idx_c = int(np.searchsorted(conf_t, t, side="right")) - 1
            if idx_c >= 0 and abs(t - float(conf_t[idx_c])) < 5.0 and float(conf_v[idx_c]) < 0.25:
                vo_healthy = False

        h_now = max(0.2, float(vh[i]))
        res = aligner.align(
            now_s=t,
            vo_raw_pos_ned=np.array([float(vx[i]), float(vy[i]), -h_now], dtype=np.float64),
            height_m=h_now,
            ekf_local_ne=lpn_xy,
            ekf_local_valid=lpn_valid,
            vo_healthy=vo_healthy,
            source_set=int(src_st["active_set"]),
            yaw_jump_active=bool(yaw_supp),
        )
        if not np.all(np.isfinite(res.pos_ned_m)):
            odom_gaps += 1

        sim_pos_n[i] = float(res.pos_ned_m[0])
        sim_pos_e[i] = float(res.pos_ned_m[1])
        sim_src_arr[i] = int(src_st["active_set"])
        sim_aligned_arr[i] = bool(res.aligned)
        sim_drift_arr[i] = float(res.vps_drift_m)
        sim_pos_std_arr[i] = float(res.pos_std_m)
        sim_rstc_arr[i] = int(res.reset_counter)
        sim_drift_warn_arr[i] = bool(res.drift_warn)
        prev_src_sim = int(src_st["active_set"])

    _, yaw_jumps_total, _ = telem.get_yaw_jump_status(float(vt[-1]))

    # Compute (VISP - EKF), (VISP - GPS_in_EKF), and (SIM - EKF_GPS) series
    xkf_n_at_v = np.interp(vt, xt, xn)
    xkf_e_at_v = np.interp(vt, xt, xe)
    gps_n_at_v = np.interp(vt, gps_t, gps_ekf_n)
    gps_e_at_v = np.interp(vt, gps_t, gps_ekf_e)
    visp_minus_ekf = np.hypot(vx - xkf_n_at_v, vy - xkf_e_at_v)
    visp_minus_gps = np.hypot(vx - gps_n_at_v, vy - gps_e_at_v)
    sim_minus_ekf = np.hypot(sim_pos_n - gps_n_at_v, sim_pos_e - gps_e_at_v)

    # Evaluate every XKFS switch
    sw_records: List[SwitchEventRecord] = []
    if xkfs_arr.shape[0] >= 2:
        sw_indices = np.where(np.diff(xkfs_arr[:, 1]) != 0)[0] + 1
        last_vps_start_t: Optional[float] = None
        for k_idx, sw_i in enumerate(sw_indices):
            t_sw = float(xkfs_arr[sw_i, 0])
            from_set = int(xkfs_arr[sw_i - 1, 1]) + 1
            to_set = int(xkfs_arr[sw_i, 1]) + 1
            dir_lbl = f"Set{from_set}->Set{to_set}"

            # Logged jump in XKF1 over (t_sw, t_sw + 2.0] vs pre-switch median
            m0_x = (xt >= t_sw - 0.5) & (xt < t_sw)
            m1_x = (xt > t_sw) & (xt <= t_sw + 2.0)
            if np.any(m0_x) and np.any(m1_x):
                n0_x = float(np.median(xn[m0_x]))
                e0_x = float(np.median(xe[m0_x]))
                logged_jump_m = float(np.max(np.hypot(xn[m1_x] - n0_x, xe[m1_x] - e0_x)))
            else:
                logged_jump_m = 0.0

            # GPS movement in switch window [t_sw - 0.5, t_sw + 2.0]
            mg_sw = (gps_t >= t_sw - 0.5) & (gps_t <= t_sw + 2.0)
            if int(np.sum(mg_sw)) >= 2:
                gps_move_sw_m = float(np.max(np.hypot(gps_n[mg_sw] - gps_n[mg_sw][0], gps_e[mg_sw] - gps_e[mg_sw][0])))
            else:
                gps_move_sw_m = 0.0

            v_idx = int(np.searchsorted(vt, t_sw))
            v_idx = max(1, min(n_pts - 1, v_idx))
            visp_err_sw = float(visp_minus_ekf[v_idx])
            aligned_before = bool(sim_aligned_arr[v_idx - 1])

            if to_set == 3:
                last_vps_start_t = t_sw
                vps_leg_disp_m = 0.0
                # Jump entering VPS: mismatch between simulated ODOMETRY and GPS-truth EKF across [t_sw, t_sw + 1.0]
                m_sim_sw = (vt >= t_sw) & (vt <= t_sw + 1.0)
                if np.any(m_sim_sw):
                    sim_jump_m = float(np.max(sim_minus_ekf[m_sim_sw]))
                else:
                    sim_jump_m = float(sim_minus_ekf[v_idx])
                drift_warn_leg = bool(sim_drift_warn_arr[v_idx])
            else:
                # Returning to GPS: simulated EKF must snap from drifted sim_pos(t_sw-) back to GPS_EKF(t_sw+)
                m_pre = (vt >= t_sw - 0.25) & (vt <= t_sw)
                pre_n = float(np.median(sim_pos_n[m_pre])) if np.any(m_pre) else float(sim_pos_n[v_idx - 1])
                pre_e = float(np.median(sim_pos_e[m_pre])) if np.any(m_pre) else float(sim_pos_e[v_idx - 1])
                g_post_n = float(np.interp(t_sw + 0.05, gps_t, gps_ekf_n))
                g_post_e = float(np.interp(t_sw + 0.05, gps_t, gps_ekf_e))
                sim_jump_m = float(math.hypot(pre_n - g_post_n, pre_e - g_post_e))
                if last_vps_start_t is not None:
                    vps_leg_disp_m = float(math.hypot(
                        float(np.interp(t_sw, gps_t, gps_ekf_n)) - float(np.interp(last_vps_start_t, gps_t, gps_ekf_n)),
                        float(np.interp(t_sw, gps_t, gps_ekf_e)) - float(np.interp(last_vps_start_t, gps_t, gps_ekf_e)),
                    ))
                    m_leg = (vt >= last_vps_start_t) & (vt <= t_sw)
                    drift_warn_leg = bool(np.any(sim_drift_warn_arr[m_leg]))
                else:
                    vps_leg_disp_m = 0.0
                    drift_warn_leg = False

            stat_sw = gps_move_sw_m < 1.5
            stat_leg = stat_sw and (to_set == 3 or vps_leg_disp_m < 3.0)
            lim = to_vps_limit_m if to_set == 3 else to_gps_limit_m
            passed_sw = (sim_jump_m < lim) if stat_leg else True

            sw_records.append(
                SwitchEventRecord(
                    index=k_idx + 1,
                    t_s=t_sw,
                    from_set=from_set,
                    to_set=to_set,
                    direction=dir_lbl,
                    logged_jump_m=logged_jump_m,
                    sim_jump_m=sim_jump_m,
                    visp_minus_ekf_m=visp_err_sw,
                    gps_move_sw_m=gps_move_sw_m,
                    vps_leg_disp_m=vps_leg_disp_m,
                    stationary_at_switch=stat_sw,
                    stationary_leg=stat_leg,
                    sim_aligned_before_sw=aligned_before,
                    drift_warn_fired=drift_warn_leg,
                    reset_counter_after=int(sim_rstc_arr[v_idx]),
                    passed=passed_sw,
                )
            )

    to_vps_stat = [s for s in sw_records if s.to_set == 3 and s.stationary_at_switch]
    to_gps_stat = [s for s in sw_records if s.to_set == 1 and s.stationary_leg]
    moving_sw = [s for s in sw_records if not s.stationary_leg]

    max_sim_vps = max((s.sim_jump_m for s in to_vps_stat), default=0.0)
    max_log_vps = max((s.logged_jump_m for s in to_vps_stat), default=0.0)
    max_sim_gps = max((s.sim_jump_m for s in to_gps_stat), default=0.0)
    max_log_gps = max((s.logged_jump_m for s in to_gps_stat), default=0.0)

    to_vps_pass = bool(len(to_vps_stat) > 0 and max_sim_vps < to_vps_limit_m)
    to_gps_pass = bool(len(to_gps_stat) > 0 and max_sim_gps < to_gps_limit_m)
    overall_pass = bool(to_vps_pass and to_gps_pass and odom_gaps == 0)

    return AlignmentReplayResult(
        path=str(p),
        total_switches=len(sw_records),
        to_vps_stationary_count=len(to_vps_stat),
        to_vps_stationary_max_sim_jump_m=max_sim_vps,
        to_vps_stationary_max_logged_jump_m=max_log_vps,
        to_gps_stationary_count=len(to_gps_stat),
        to_gps_stationary_max_sim_jump_m=max_sim_gps,
        to_gps_stationary_max_logged_jump_m=max_log_gps,
        moving_switch_count=len(moving_sw),
        to_vps_pass=to_vps_pass,
        to_gps_pass=to_gps_pass,
        overall_pass=overall_pass,
        yaw_jumps_detected=int(yaw_jumps_total),
        switches=sw_records,
        series_t=vt,
        visp_minus_ekf_m=visp_minus_ekf,
        visp_minus_gps_m=visp_minus_gps,
        sim_minus_ekf_m=sim_minus_ekf,
        ekf_src_set=ekf_src_arr,
        sim_src_set=sim_src_arr,
        sim_aligned=sim_aligned_arr,
        sim_drift_m=sim_drift_arr,
        sim_pos_std_m=sim_pos_std_arr,
        sim_reset_counter=sim_rstc_arr,
        sim_odom_gaps=odom_gaps,
    )


def compare_vo_message_modes(
    recording_csv: Optional[str | Path] = None,
    bin_path: Optional[str | Path] = None,
    config_path: str | Path = "config/pi4_imx296.yaml",
    rate_hz: float = 30.0,
    baudrate: int = 115200,
    fixed_viso_vel_m_nse: float = 0.30,
) -> Dict[str, object]:
    """Offline/bench comparison of MAVLink `ODOMETRY` vs `VISION_POSITION_SPEED` (`VISION_POSITION_ESTIMATE` + `VISION_SPEED_ESTIMATE`).

    Measures exact MAVLink 2 wire sizes/bandwidth, outbound chokepoint compliance, dynamic `VErr`
    propagation vs ArduPilot's `VISO_VEL_M_NSE` clamp, and 2-DOF velocity NEES on recorded flight data.
    """
    from pymavlink.dialects.v20 import ardupilotmega as mavlink2
    from vps.mavlink.bridge import MAVLink2Bridge
    from vps.mavlink.frame_alignment import EKFLocalAlignmentResult

    class _WireCaptureConn:
        def __init__(self) -> None:
            self.enc = mavlink2.MAVLink(None, srcSystem=8, srcComponent=197)
            self.msgs: List[object] = []
            self.wire_bytes: List[int] = []
            self.mav = self

        def __getattr__(self, name: str):
            if name.endswith("_send"):
                enc_fn = getattr(self.enc, name[:-5] + "_encode")

                def _cap(*args, **kwargs):
                    m = enc_fn(*args, **kwargs)
                    raw = m.pack(self.enc)
                    self.msgs.append(m)
                    self.wire_bytes.append(len(raw))
                    return m

                return _cap
            return getattr(self.enc, name)

        def recv_match(self, blocking: bool = False):
            return None

    base_cfg = VPSConfig.from_yaml(config_path) if Path(config_path).is_file() else VPSConfig()
    mode_results: Dict[str, Dict[str, object]] = {}
    sample_stds = [0.15, 0.22, 0.45, 0.85, 1.40, 2.20]

    for mode_name in ("ODOMETRY", "VISION_POSITION_SPEED"):
        cfg_m = VPSConfig.from_yaml(config_path) if Path(config_path).is_file() else VPSConfig()
        cfg_m.safety.log_only = False
        cfg_m.safety.enable_fc_send = True
        cfg_m.mavlink.vo_message_type = mode_name
        cfg_m.mavlink.udp_mirror_target = ""

        conn = _WireCaptureConn()
        bridge = MAVLink2Bridge(cfg_m.mavlink, cfg_m.height, cfg_m.safety)
        bridge.attach_connection_sync(conn)

        pose = EKFLocalAlignmentResult(
            pos_ned_m=np.array([1.2, -0.8, -15.0], dtype=np.float64),
            offset_ne_m=np.zeros(2, dtype=np.float64),
            offset_frozen=False,
            aligned=True,
            reason="ALIGNED",
            offset_span_2s_m=0.05,
            pos_std_m=0.45,
            vps_drift_m=0.0,
            drift_warn=False,
            reset_counter=1,
            reset_bumped=False,
        )
        t0_ns = 100_000_000_000
        bridge.clock_sync.update_from_system_time(fc_boot_ms=10_000, rx_mono_ns=t0_ns)

        tx_verr_observed: List[float] = []
        tx_qual_observed: List[int] = []
        ok_all = True
        for i, vstd in enumerate(sample_stds):
            cap_ns = t0_ns + i * 33_333_333
            ok = bridge.send_odometry(
                capture_mono_ns=cap_ns,
                aligned_pose=pose,
                vel_body_mps=np.array([0.4, -0.2, 0.0], dtype=np.float64),
                attitude_rpy_rad=np.array([0.02, -0.01, 0.5], dtype=np.float64),
                confidence=max(0.2, 1.0 - 0.3 * i),
                vel_std_mps=float(vstd),
                pos_std_m=0.45,
                tx_mono_ns=cap_ns + 25_000_000,
            )
            ok_all = ok_all and bool(ok)

        for msg in conn.msgs:
            mt = msg.get_type()
            if mt == "ODOMETRY":
                # ArduPilot ODOMETRY handler ignores velocity_covariance and uses VISO_VEL_M_NSE
                tx_verr_observed.append(float(fixed_viso_vel_m_nse))
                tx_qual_observed.append(int(getattr(msg, "quality", 0)))
            elif mt == "VISION_SPEED_ESTIMATE":
                cov = list(getattr(msg, "covariance", [fixed_viso_vel_m_nse ** 2]))
                v_var = 0.5 * (float(cov[0]) + float(cov[4])) if len(cov) >= 5 else float(cov[0])
                tx_verr_observed.append(float(math.sqrt(max(0.0, v_var))))

        total_bytes = int(sum(conn.wire_bytes))
        frames = len(sample_stds)
        bytes_per_frame = float(total_bytes / max(1, frames))
        bps = bytes_per_frame * float(rate_hz) * 10.0  # 10 bits/byte (8N1)
        cp_stats = bridge.chokepoint.stats()
        mode_results[mode_name] = {
            "send_ok": ok_all,
            "chokepoint_allowed": int(cp_stats.allowed_count),
            "chokepoint_blocked": int(cp_stats.blocked_count),
            "msg_types": sorted({m.get_type() for m in conn.msgs}),
            "packets_per_frame": int(round(len(conn.msgs) / max(1, frames))),
            "bytes_per_frame": round(bytes_per_frame, 1),
            "wire_kbps_at_rate": round(bps / 1000.0, 2),
            "uart_115200_pct": round(100.0 * bps / max(1, baudrate), 2),
            "dynamic_verr_passed_to_ekf3": mode_name == "VISION_POSITION_SPEED",
            "verr_input_mps": sample_stds,
            "verr_seen_by_ekf3_mps": [round(x, 3) for x in tx_verr_observed],
            "odometry_quality_pct": tx_qual_observed if tx_qual_observed else None,
        }

    flight_eval: Dict[str, object] = {}
    if recording_csv is not None and bin_path is not None and Path(recording_csv).is_file() and Path(bin_path).is_file():
        rep = replay_recorded_dataset(
            recording_csv=recording_csv,
            bin_path=bin_path,
            config_path=config_path,
            use_new_estimator=True,
        )
        rep_dict = rep.get("report") if isinstance(rep, dict) else None
        flight = extract_flight_data(bin_path)
        csv_rows = list(csv.DictReader(Path(recording_csv).open(encoding="utf-8")))
        ts_csv = np.array([float(r["timestamp_ns"]) * 1e-9 for r in csv_rows], dtype=np.float64)
        shift = float(flight.xkf_t[0] - ts_csv[0]) if (flight.xkf_t.size and ts_csv.size) else 0.0

        # Re-run velocity NEES under fixed VErr=VISO_VEL_M_NSE vs dynamic vel_std_mps from anchor replay
        cfg_r = VPSConfig.from_yaml(config_path) if Path(config_path).is_file() else VPSConfig()
        avi_p = Path(recording_csv).with_suffix(".avi")
        if avi_p.is_file() and ts_csv.size >= 20:
            cap = cv2.VideoCapture(str(avi_p))
            first_ok, first_bgr = cap.read()
            if first_ok and first_bgr is not None:
                fh, fw = first_bgr.shape[:2]
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                cfg_r.camera.proc_width = int(fw)
                cfg_r.camera.proc_height = int(fh)
                cfg_r.camera.roi_width = 0
                cfg_r.camera.roi_height = 0
                cfg_r.height.max_height_m = max(cfg_r.height.max_height_m, 120.0)
                vo_r = AnchorRegistrationVIO(cfg_r.camera, cfg_r.vo, cfg_r.height)
                t_a, vx_a, vy_a, px_a, py_a, ps_a, vs_a = [], [], [], [], [], [], []
                try:
                    for row in csv_rows:
                        ok_f, bgr = cap.read()
                        if not ok_f or bgr is None:
                            continue
                        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
                        t_r = float(row["timestamp_ns"]) * 1e-9
                        h_r = float(row.get("h_m", 10.0))
                        att_r = np.array([float(row.get("roll_rad", 0.0)), float(row.get("pitch_rad", 0.0)), float(row.get("yaw_rad", 0.0))], dtype=np.float64)
                        gyro_r = np.array([float(row.get("gx_rads", 0.0)), float(row.get("gy_rads", 0.0)), float(row.get("gz_rads", 0.0))], dtype=np.float64)
                        est_r = vo_r.process_frame(gray, t_r, h_r if h_r > 0 else 10.0, att_r, gyro_rad_s=gyro_r, ignore_height_bounds=True)
                        t_a.append(t_r + shift)
                        vx_a.append(float(est_r.vel_ned_mps[0]))
                        vy_a.append(float(est_r.vel_ned_mps[1]))
                        px_a.append(float(est_r.pos_ned_m[0]))
                        py_a.append(float(est_r.pos_ned_m[1]))
                        ps_a.append(float(est_r.pos_std_m))
                        vs_a.append(float(est_r.vel_std_mps))
                finally:
                    cap.release()
                ta = np.asarray(t_a, dtype=np.float64)
                fixed_vs = np.full(ta.size, float(fixed_viso_vel_m_nse), dtype=np.float64)
                dyn_vs = np.asarray(vs_a, dtype=np.float64)
                rep_fixed = evaluate_arrays_vs_gps(
                    flight, ta, np.asarray(vx_a), np.asarray(vy_a), ta, np.asarray(px_a), np.asarray(py_a),
                    source_label="SIM_ODOMETRY_FIXED_VERR", f_eff_px=float(vo_r.intr.f_eff_px),
                    vis_pos_std=np.asarray(ps_a), vis_vel_std=fixed_vs,
                )
                rep_dyn = evaluate_arrays_vs_gps(
                    flight, ta, np.asarray(vx_a), np.asarray(vy_a), ta, np.asarray(px_a), np.asarray(py_a),
                    source_label="SIM_VISION_POS_SPEED_DYN_VERR", f_eff_px=float(vo_r.intr.f_eff_px),
                    vis_pos_std=np.asarray(ps_a), vis_vel_std=dyn_vs,
                )
                flight_eval = {
                    "frames_replayed": int(ta.size),
                    "odometry_fixed_verr_0_30_nees": asdict(rep_fixed.nees) if rep_fixed.nees is not None else None,
                    "vision_pos_speed_dyn_verr_nees": asdict(rep_dyn.nees) if rep_dyn.nees is not None else None,
                    "replay_summary": {k: v for k, v in rep.items() if k != "report"} if isinstance(rep, dict) else None,
                    "replay_report": rep_dict,
                }
        elif rep_dict is not None:
            flight_eval = {"replay_report": rep_dict}
    elif bin_path is not None and Path(bin_path).is_file():
        rep_bin = evaluate_bin_log(bin_path)
        flight_eval = {"bin_report": rep_bin.to_dict()}

    return {
        "rate_hz": float(rate_hz),
        "baudrate": int(baudrate),
        "fixed_viso_vel_m_nse": float(fixed_viso_vel_m_nse),
        "modes": mode_results,
        "flight_eval": flight_eval,
        "recommendation": (
            "ODOMETRY stays the single-packet default until a props-off bench test confirms "
            "VISION_POSITION_SPEED fusion rate; VISION_POSITION_SPEED sends 2 packets/frame using "
            "less wire bytes than ODOMETRY and passes dynamic vel_std_mps directly into EKF3 so "
            "fast/noisy legs raise VErr without sacrificing calm hover weighting."
        ),
    }
