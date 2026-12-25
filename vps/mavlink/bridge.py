"""MAVLink 2 bridge, CLOCK_MONOTONIC time synchronization, FC height/attitude buffer, and ODOMETRY output.

All outbound messages route through `OutboundChokepoint`.
Verified against ArduPilot 4.5.7 MAVLink 2 ExternalNav conventions:
- ODOMETRY frame_id=MAV_FRAME_LOCAL_FRD (20), child_frame_id=MAV_FRAME_BODY_FRD (12)
- Body-frame linear velocities [vx, vy, vz], NED pose [x, y, z], finite covariances
- Height strictly sourced from FC (LOCAL_POSITION_NED / GLOBAL_POSITION_INT), no rangefinder
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import glob
import logging
import math
import os
import re
import socket
import threading
import time
from typing import Any, Deque, Dict, Optional, Tuple

os.environ["MAVLINK20"] = "1"

import numpy as np
from pymavlink import mavutil

mavutil.set_dialect("ardupilotmega")

from vps.camera.capture import monotonic_ns
from vps.config import HeightConfig, MAVLinkConfig, SafetyConfig
from vps.mavlink.chokepoint import ChokepointPolicyError, OutboundChokepoint
from vps.mavlink.frame_alignment import AlignedPoseResult

logger = logging.getLogger("VPS.MAVLinkBridge")


def euler_to_quaternion_wxyz(roll_rad: float, pitch_rad: float, yaw_rad: float) -> Tuple[float, float, float, float]:
    """Convert ZYX Euler angles (rad) to unit quaternion [w, x, y, z]."""
    cr = math.cos(roll_rad * 0.5)
    sr = math.sin(roll_rad * 0.5)
    cp = math.cos(pitch_rad * 0.5)
    sp = math.sin(pitch_rad * 0.5)
    cy = math.cos(yaw_rad * 0.5)
    sy = math.sin(yaw_rad * 0.5)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    return (w / n, x / n, y / n, z / n)


def _quaternion_wxyz_to_euler(w: float, x: float, y: float, z: float) -> Tuple[float, float, float]:
    """Convert unit quaternion [w, x, y, z] to ZYX Euler (roll, pitch, yaw) radians."""
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    sinp = max(-1.0, min(1.0, sinp))
    pitch = math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


def _body_gyro_to_euler_rates(roll: float, pitch: float, gyro: np.ndarray) -> np.ndarray:
    """Map body angular rates [p, q, r] rad/s to ZYX Euler rates [dphi, dtheta, dpsi] rad/s."""
    sr, cr = math.sin(roll), math.cos(roll)
    cp = math.cos(pitch)
    if abs(cp) < 0.1:
        cp = 0.1 if cp >= 0.0 else -0.1
    tp = math.sin(pitch) / cp
    p, q, r = float(gyro[0]), float(gyro[1]), float(gyro[2])
    return np.array(
        [
            p + sr * tp * q + cr * tp * r,
            cr * q - sr * r,
            (sr / cp) * q + (cr / cp) * r,
        ],
        dtype=np.float64,
    )


def _diag_cov6_upper_tri(d0: float, d1: float, d2: float, d3: float, d4: float, d5: float) -> list[float]:
    """Pack diagonal 6x6 variances into 21-element upper-triangular MAVLink covariance."""
    cov = [0.0] * 21
    cov[0] = float(d0)
    cov[6] = float(d1)
    cov[11] = float(d2)
    cov[15] = float(d3)
    cov[18] = float(d4)
    cov[20] = float(d5)
    return cov


class ClockSyncEstimator:
    """Aligns Pi CLOCK_MONOTONIC (ns) to FC clock (us) via TIMESYNC / SYSTEM_TIME."""

    def __init__(self, initial_latency_ms: float = 35.0) -> None:
        self._lock = threading.Lock()
        self._offset_us: Optional[float] = None
        self._min_rtt_us: Optional[float] = None
        self._latency_ms_hist: Deque[float] = deque(maxlen=60)
        self._default_latency_ms = float(initial_latency_ms)
        self._timesync_samples = 0

    def update_from_system_time(self, fc_boot_ms: int, rx_mono_ns: int) -> None:
        """Update coarse offset using FC `SYSTEM_TIME.time_boot_ms`."""
        fc_us = float(fc_boot_ms) * 1000.0
        local_us = float(rx_mono_ns) * 1e-3
        sample_off = fc_us - local_us
        with self._lock:
            if self._offset_us is None:
                self._offset_us = sample_off
            elif self._timesync_samples == 0:
                # Smoothly track SYSTEM_TIME until higher-precision TIMESYNC arrives
                self._offset_us = 0.9 * self._offset_us + 0.1 * sample_off

    def update_from_timesync(self, tc1_ns: int, ts1_ns: int, rx_mono_ns: int) -> Optional[float]:
        """Update fine clock offset from echoed TIMESYNC reply `(tc1_ns, ts1_ns)`.

        Returns measured RTT in milliseconds if accepted, else None.
        """
        if tc1_ns <= 0 or ts1_ns <= 0 or rx_mono_ns <= ts1_ns:
            return None
        rtt_ns = rx_mono_ns - ts1_ns
        rtt_us = float(rtt_ns) * 1e-3
        # Offset: FC time (~tc1_ns/1000 us) minus local midpoint time
        mid_local_us = 0.5 * (float(ts1_ns) + float(rx_mono_ns)) * 1e-3
        fc_us = float(tc1_ns) * 1e-3
        sample_off = fc_us - mid_local_us

        with self._lock:
            if self._min_rtt_us is None or rtt_us < self._min_rtt_us:
                self._min_rtt_us = rtt_us
            # Reject bloated serial queue outliers > 3x min RTT
            if self._min_rtt_us > 0.0 and rtt_us > max(10_000.0, 3.0 * self._min_rtt_us) and self._timesync_samples > 3:
                return None
            alpha = 1.0 if self._offset_us is None else 0.15
            self._offset_us = sample_off if self._offset_us is None else (1.0 - alpha) * self._offset_us + alpha * sample_off
            self._timesync_samples += 1
        return rtt_us * 1e-3

    def record_pipeline_latency(self, capture_mono_ns: int, send_mono_ns: Optional[int] = None) -> float:
        """Record capture-to-send processing delay in ms for VISO_DELAY_MS tuning."""
        tx_ns = monotonic_ns() if send_mono_ns is None else int(send_mono_ns)
        lat_ms = max(0.0, float(tx_ns - int(capture_mono_ns)) * 1e-6)
        with self._lock:
            self._latency_ms_hist.append(lat_ms)
        return lat_ms

    def to_fc_time_us(self, capture_mono_ns: int) -> int:
        """Convert capture `CLOCK_MONOTONIC` timestamp (ns) to FC-aligned `time_usec`."""
        cap_us = float(capture_mono_ns) * 1e-3
        with self._lock:
            off = self._offset_us if self._offset_us is not None else 0.0
        val = int(round(cap_us + off))
        return max(0, val)

    def boot_ms_to_pi_mono_s(self, fc_boot_ms: int, fallback_pi_s: float) -> float:
        """Map FC `time_boot_ms` to Pi monotonic seconds when clock sync is consistent."""
        if fc_boot_ms <= 0:
            return float(fallback_pi_s)
        with self._lock:
            off = self._offset_us
        if off is None:
            return float(fallback_pi_s)
        est_s = ((float(fc_boot_ms) * 1000.0) - off) * 1e-6
        # Guard against unit mismatch or FC reboot jumps before clock_sync re-converges.
        if abs(float(fallback_pi_s) - est_s) > 0.25:
            return float(fallback_pi_s)
        return float(est_s)

    def recommended_viso_delay_ms(self) -> float:
        """Return median measured pipeline latency in milliseconds."""
        with self._lock:
            if not self._latency_ms_hist:
                return self._default_latency_ms
            return float(np.median(list(self._latency_ms_hist)))

    @property
    def is_synced(self) -> bool:
        with self._lock:
            return self._offset_us is not None


@dataclass(frozen=True)
class FCTelemetrySample:
    timestamp_s: float
    attitude_rpy_rad: np.ndarray
    gyro_rad_s: np.ndarray
    height_m: Optional[float]


class FCTelemetryBuffer:
    """Thread-safe interpolated buffer for FC attitude, gyro, height, GPS, and RC."""

    def __init__(self, height_cfg: HeightConfig, max_samples: int = 400) -> None:
        self._height_cfg = height_cfg
        self._lock = threading.Lock()
        self._samples: Deque[FCTelemetrySample] = deque(maxlen=max_samples)
        self._latest_att = np.zeros(3, dtype=np.float64)
        self._latest_att_s: float = -1.0
        self._latest_gyro = np.zeros(3, dtype=np.float64)
        self._latest_gyro_s: float = -1.0
        self._last_dedicated_gyro_s: float = -1e9
        self._gyro_explicitly_missing: bool = False
        self._att_rx_times: Deque[float] = deque(maxlen=120)
        self._gyro_rx_times: Deque[float] = deque(maxlen=500)
        self._height_rx_times: Deque[float] = deque(maxlen=60)
        self._lpn_rx_times: Deque[float] = deque(maxlen=120)
        self._yaw_hist: Deque[Tuple[float, float, float, float]] = deque(maxlen=80)
        self._yaw_jump_count: int = 0
        self._yaw_suppress_until_s: float = -1e9
        self._yaw_jump_reason: str = ""
        self._st_source_set: int = 0
        self._st_source_s: float = -1e9
        self._rc_debounced_set: int = 0
        self._rc_pending_set: int = 0
        self._rc_pending_since_s: float = -1e9
        self._last_src_disagree_s: float = -1e9
        self._gyro_samples: Deque[Tuple[float, np.ndarray]] = deque(maxlen=2400)
        self._gyro_latencies_ms: Deque[float] = deque(maxlen=200)
        self._mag_gnd_samples: Deque[float] = deque(maxlen=120)
        self._mag_gnd_norm: Optional[float] = None
        self._mag_air_ema: Optional[float] = None
        self._mag_interf_pct: float = 0.0
        self._mag_interf_since_s: float = -1e9
        self._mag_interf_active: bool = False
        self._mag_last_seen_s: float = -1e9
        self._latest_local_h_m: Optional[float] = None
        self._latest_local_h_s: float = -1.0
        self._latest_gpi_h_m: Optional[float] = None
        self._latest_gpi_h_s: float = -1.0
        self._latest_rng_h_m: Optional[float] = None
        self._latest_rng_h_s: float = -1.0
        self._fc_origin: Optional[Tuple[float, float]] = None
        self._fc_origin_explicit: bool = False
        self._latest_local_xy: Optional[Tuple[float, float]] = None
        self._latest_local_xy_s: float = -1.0
        self._latest_local_vxy: Optional[Tuple[float, float]] = None
        self._latest_local_vxy_s: float = -1.0
        self._latest_gpi_latlon: Optional[Tuple[float, float]] = None
        self._latest_gpi_latlon_s: float = -1.0

        self._gps_raw: Dict[str, Any] = {
            "fix_type": 0,
            "lat_deg": 0.0,
            "lon_deg": 0.0,
            "alt_m": 0.0,
            "eph_m": 99.0,
            "satellites": 0,
        }
        self._rc_channels: Dict[int, int] = {}
        self._fc_status: Dict[str, Any] = {
            "heartbeat_seen": False,
            "is_armed": False,
            "custom_mode": 0,
            "flight_mode": "UNKNOWN",
            "last_heartbeat_s": -1.0,
            "last_statustext": "",
            "fc_sysid": None,
        }

    @staticmethod
    def _record_rate_tick(times: Deque[float], t_s: float) -> None:
        if not times or t_s > times[-1]:
            times.append(t_s)

    @staticmethod
    def _compute_rate_hz(times: Deque[float], now_s: float, stale_after_s: float = 1.5) -> float:
        if not times or (now_s - times[-1]) > stale_after_s:
            return 0.0
        if len(times) < 2:
            return 0.0
        dt = times[-1] - times[0]
        return float(len(times) - 1) / dt if dt > 1e-4 else 0.0

    def update_attitude(
        self,
        t_s: float,
        roll: float,
        pitch: float,
        yaw: float,
        gyro_rpy: Optional[np.ndarray] = None,
        gyro_present: bool = True,
    ) -> None:
        with self._lock:
            tf = float(t_s)
            if self._samples and tf <= self._samples[-1].timestamp_s:
                tf = self._samples[-1].timestamp_s + 1e-4
            self._latest_att = np.array([float(roll), float(pitch), float(yaw)], dtype=np.float64)
            self._latest_att_s = tf
            self._record_rate_tick(self._att_rx_times, tf)
            has_fresh_dedicated_gyro = (tf - self._last_dedicated_gyro_s) <= 0.25
            if gyro_rpy is not None:
                arr = np.asarray(gyro_rpy, dtype=np.float64).reshape(3)
                if np.all(np.isfinite(arr)):
                    if not has_fresh_dedicated_gyro:
                        self._latest_gyro = arr
                        self._latest_gyro_s = tf
                        self._gyro_explicitly_missing = False
                        self._record_rate_tick(self._gyro_rx_times, tf)
                        if not self._gyro_samples or tf > self._gyro_samples[-1][0]:
                            self._gyro_samples.append((tf, arr.copy()))
                elif not has_fresh_dedicated_gyro:
                    self._gyro_explicitly_missing = True
            elif not gyro_present and not has_fresh_dedicated_gyro:
                self._gyro_explicitly_missing = True
            elif not self._gyro_explicitly_missing and not has_fresh_dedicated_gyro:
                self._latest_gyro_s = tf
                self._record_rate_tick(self._gyro_rx_times, tf)

            # Detect sudden uncommanded EKF yaw jumps (> 10 deg within 0.5 s NOT explained by gyro rotation)
            self._yaw_hist.append((tf, float(yaw), float(roll), float(pitch)))
            while self._yaw_hist and (tf - self._yaw_hist[0][0]) > 0.50:
                self._yaw_hist.popleft()
            if len(self._yaw_hist) >= 2 and tf > self._yaw_suppress_until_s:
                hist_list = list(self._yaw_hist)
                # Candidate comparison points: oldest (~0.5s), midpoint (~0.25s), and immediate previous step
                cand_idxs = sorted({0, len(hist_list) // 2, len(hist_list) - 2})
                gs_tail: Optional[list[Tuple[float, np.ndarray]]] = None
                max_unexplained_deg = 0.0
                for idx in cand_idxs:
                    t0, y0, r0, p0 = hist_list[idx]
                    if t0 >= tf:
                        continue
                    raw_dyaw_deg = abs(math.degrees(math.atan2(math.sin(float(yaw) - y0), math.cos(float(yaw) - y0))))
                    if raw_dyaw_deg <= 10.0:
                        continue
                    if gs_tail is None and not self._gyro_explicitly_missing and len(self._gyro_samples) >= 2:
                        cutoff = float(hist_list[0][0]) - 0.08
                        tail_rev: list[Tuple[float, np.ndarray]] = []
                        for tk, gk in reversed(self._gyro_samples):
                            tail_rev.append((tk, gk))
                            if tk < cutoff and len(tail_rev) >= 2:
                                break
                        tail_rev.reverse()
                        gs_tail = tail_rev
                    has_gyro_span = (
                        gs_tail is not None
                        and len(gs_tail) >= 2
                        and gs_tail[0][0] - 0.05 <= t0
                        and gs_tail[-1][0] + 0.05 >= tf
                    )
                    if has_gyro_span:
                        assert gs_tail is not None
                        pred_rpy = self._integrate_gyro_span_rpy(
                            gs_tail,
                            t0,
                            tf,
                            np.array([r0, p0, y0], dtype=np.float64),
                        )
                        unexp = abs(math.degrees(math.atan2(math.sin(float(yaw) - pred_rpy[2]), math.cos(float(yaw) - pred_rpy[2]))))
                        max_unexplained_deg = max(max_unexplained_deg, unexp)
                    else:
                        max_unexplained_deg = max(max_unexplained_deg, raw_dyaw_deg)
                if max_unexplained_deg > 10.0:
                    self._yaw_jump_count += 1
                    self._yaw_suppress_until_s = tf + 1.5
                    self._yaw_jump_reason = f"YAW_STEP({max_unexplained_deg:.1f}deg)"
            h_cur = self._select_height_locked(tf)
            self._samples.append(
                FCTelemetrySample(
                    timestamp_s=tf,
                    attitude_rpy_rad=self._latest_att.copy(),
                    gyro_rad_s=self._latest_gyro.copy(),
                    height_m=h_cur,
                )
            )

    def update_gyro(self, t_s: float, gyro_rpy: np.ndarray, latency_ms: Optional[float] = None) -> None:
        arr = np.asarray(gyro_rpy, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(arr)):
            return
        with self._lock:
            tf = float(t_s)
            if self._gyro_samples and tf <= self._gyro_samples[-1][0]:
                # Preserve strict monotonic order for trapezoidal integration
                tf = self._gyro_samples[-1][0] + 1e-5
            self._latest_gyro = arr
            self._latest_gyro_s = tf
            self._last_dedicated_gyro_s = tf
            self._gyro_explicitly_missing = False
            self._record_rate_tick(self._gyro_rx_times, tf)
            self._gyro_samples.append((tf, arr.copy()))
            if latency_ms is not None and math.isfinite(float(latency_ms)) and float(latency_ms) >= 0.0:
                self._gyro_latencies_ms.append(float(latency_ms))

    def update_mag(self, t_s: float, xmag: float, ymag: float, zmag: float) -> None:
        """Passively monitor magnetic field norm shift (ground vs armed hover) to flag CompassMot need."""
        if not (math.isfinite(xmag) and math.isfinite(ymag) and math.isfinite(zmag)):
            return
        norm = math.sqrt(float(xmag) * float(xmag) + float(ymag) * float(ymag) + float(zmag) * float(zmag))
        if norm < 50.0 or norm > 2000.0:
            return
        with self._lock:
            tf = float(t_s)
            self._mag_last_seen_s = tf
            armed = bool(self._fc_status.get("is_armed", False))
            if not armed:
                self._mag_gnd_samples.append(norm)
                if len(self._mag_gnd_samples) >= 10:
                    self._mag_gnd_norm = float(np.median(list(self._mag_gnd_samples)))
                self._mag_air_ema = norm
                self._mag_interf_pct = 0.0
                self._mag_interf_since_s = -1e9
                self._mag_interf_active = False
                return
            if self._mag_gnd_norm is None or self._mag_gnd_norm < 50.0:
                return
            if self._mag_air_ema is None:
                self._mag_air_ema = norm
            else:
                self._mag_air_ema = 0.85 * self._mag_air_ema + 0.15 * norm
            pct = 100.0 * (self._mag_air_ema - self._mag_gnd_norm) / self._mag_gnd_norm
            self._mag_interf_pct = float(pct)
            if abs(pct) >= 8.0:
                if self._mag_interf_since_s < 0.0:
                    self._mag_interf_since_s = tf
                elif (tf - self._mag_interf_since_s) >= 1.0:
                    self._mag_interf_active = True
            elif abs(pct) < 5.0:
                self._mag_interf_since_s = -1e9
                self._mag_interf_active = False

    def get_mag_status(self, now_s: float, max_age_s: float = 2.0) -> Dict[str, Any]:
        with self._lock:
            has_mag = self._mag_last_seen_s >= 0.0 and (float(now_s) - self._mag_last_seen_s) <= max_age_s
            return {
                "has_mag": has_mag,
                "gnd_norm": float(self._mag_gnd_norm) if self._mag_gnd_norm is not None else 0.0,
                "cur_norm": float(self._mag_air_ema) if self._mag_air_ema is not None else 0.0,
                "pct_change": float(self._mag_interf_pct) if has_mag else 0.0,
                "interf_active": bool(has_mag and self._mag_interf_active),
            }

    def _maybe_infer_fc_origin_locked(self) -> None:
        """Compute static EKF Origin from paired GLOBAL_POSITION_INT - LOCAL_POSITION_NED."""
        if self._fc_origin_explicit or self._fc_origin is not None:
            return
        if self._latest_local_xy is None or self._latest_gpi_latlon is None:
            return
        if abs(self._latest_local_xy_s - self._latest_gpi_latlon_s) > 0.35:
            return
        gpi_lat, gpi_lon = self._latest_gpi_latlon
        if abs(gpi_lat) <= 1e-6 and abs(gpi_lon) <= 1e-6:
            return
        x_n, y_e = self._latest_local_xy
        cos_lat = max(0.05, math.cos(math.radians(gpi_lat)))
        orig_lat = gpi_lat - math.degrees(x_n / 6378137.0)
        orig_lon = gpi_lon - math.degrees(y_e / (6378137.0 * cos_lat))
        self._fc_origin = (orig_lat, orig_lon)

    def update_fc_origin(self, lat_deg: float, lon_deg: float, explicit: bool = True) -> None:
        if abs(lat_deg) <= 1e-6 and abs(lon_deg) <= 1e-6:
            return
        with self._lock:
            if explicit:
                self._fc_origin_explicit = True
                self._fc_origin = (float(lat_deg), float(lon_deg))
            elif not self._fc_origin_explicit:
                self._fc_origin = (float(lat_deg), float(lon_deg))

    def get_fc_origin(self) -> Optional[Tuple[float, float]]:
        with self._lock:
            return self._fc_origin

    def update_local_position_ned(
        self,
        t_s: float,
        z_down_m: float,
        x_n: Optional[float] = None,
        y_e: Optional[float] = None,
        vx_n: Optional[float] = None,
        vy_e: Optional[float] = None,
    ) -> None:
        with self._lock:
            tf = float(t_s)
            self._latest_local_h_m = -float(z_down_m)
            self._latest_local_h_s = tf
            if x_n is not None and y_e is not None and math.isfinite(float(x_n)) and math.isfinite(float(y_e)):
                self._latest_local_xy = (float(x_n), float(y_e))
                self._latest_local_xy_s = tf
                self._record_rate_tick(self._lpn_rx_times, tf)
                self._maybe_infer_fc_origin_locked()
            if vx_n is not None and vy_e is not None and math.isfinite(float(vx_n)) and math.isfinite(float(vy_e)):
                self._latest_local_vxy = (float(vx_n), float(vy_e))
                self._latest_local_vxy_s = tf
            if self._height_cfg.source != "rangefinder":
                self._record_rate_tick(self._height_rx_times, tf)

    def update_global_position_int(
        self,
        t_s: float,
        relative_alt_mm: int,
        lat_deg: Optional[float] = None,
        lon_deg: Optional[float] = None,
    ) -> None:
        with self._lock:
            tf = float(t_s)
            self._latest_gpi_h_m = float(relative_alt_mm) * 0.001
            self._latest_gpi_h_s = tf
            if (
                lat_deg is not None
                and lon_deg is not None
                and math.isfinite(float(lat_deg))
                and math.isfinite(float(lon_deg))
                and (abs(float(lat_deg)) > 1e-6 or abs(float(lon_deg)) > 1e-6)
            ):
                self._latest_gpi_latlon = (float(lat_deg), float(lon_deg))
                self._latest_gpi_latlon_s = tf
                self._maybe_infer_fc_origin_locked()
            if self._height_cfg.source != "rangefinder":
                self._record_rate_tick(self._height_rx_times, tf)

    def update_distance_sensor(self, t_s: float, current_distance_cm: int) -> None:
        with self._lock:
            if current_distance_cm > 0:
                tf = float(t_s)
                self._latest_rng_h_m = float(current_distance_cm) * 0.01
                self._latest_rng_h_s = tf
                if self._height_cfg.source == "rangefinder":
                    self._record_rate_tick(self._height_rx_times, tf)

    def update_gps_raw(self, fix_type: int, lat_deg: float, lon_deg: float, alt_m: float, eph_m: float, sats: int) -> None:
        with self._lock:
            self._gps_raw = {
                "fix_type": int(fix_type),
                "lat_deg": float(lat_deg),
                "lon_deg": float(lon_deg),
                "alt_m": float(alt_m),
                "eph_m": float(eph_m),
                "satellites": int(sats),
            }

    def update_rc_channels(self, channels: Dict[int, int]) -> None:
        with self._lock:
            self._rc_channels.update(channels)

    def update_heartbeat(
        self,
        t_s: float,
        is_armed: bool,
        custom_mode: int,
        flight_mode: str = "UNKNOWN",
        fc_sysid: Optional[int] = None,
    ) -> None:
        with self._lock:
            self._fc_status["heartbeat_seen"] = True
            self._fc_status["is_armed"] = bool(is_armed)
            self._fc_status["custom_mode"] = int(custom_mode)
            self._fc_status["flight_mode"] = str(flight_mode)
            self._fc_status["last_heartbeat_s"] = float(t_s)
            if fc_sysid is not None and int(fc_sysid) > 0:
                self._fc_status["fc_sysid"] = int(fc_sysid)

    def update_fc_sysid(self, fc_sysid: int) -> None:
        if int(fc_sysid) > 0:
            with self._lock:
                self._fc_status["fc_sysid"] = int(fc_sysid)

    def update_statustext(self, text: str, t_s: Optional[float] = None) -> None:
        ts = time.monotonic() if t_s is None else float(t_s)
        msg = str(text)
        with self._lock:
            self._fc_status["last_statustext"] = msg
            m = re.search(r"Using\s+EKF\s+Source\s+Set\s*(\d+)", msg, flags=re.IGNORECASE)
            if m:
                src_n = int(m.group(1))
                if src_n in (1, 2, 3):
                    self._st_source_set = src_n
                    self._st_source_s = ts
            low_msg = msg.lower()
            if "emergency yaw reset" in low_msg:
                self._yaw_jump_count += 1
                self._yaw_suppress_until_s = max(self._yaw_suppress_until_s, ts + 1.5)
                self._yaw_jump_reason = "EMERGENCY_YAW_RESET"
            elif "ground mag anomaly" in low_msg:
                self._yaw_jump_count += 1
                self._yaw_suppress_until_s = max(self._yaw_suppress_until_s, ts + 1.5)
                self._yaw_jump_reason = "MAG_ANOMALY"

    def _select_height_locked(self, now_s: float) -> Optional[float]:
        max_age = self._height_cfg.max_height_age_s
        if self._height_cfg.source == "rangefinder":
            if self._latest_rng_h_m is not None and (now_s - self._latest_rng_h_s) <= max_age:
                return self._latest_rng_h_m
            return None

        # Default confirmed source: FC EKF/baro altitude (never rangefinder)
        if self._latest_local_h_m is not None and (now_s - self._latest_local_h_s) <= max_age:
            return self._latest_local_h_m
        if self._latest_gpi_h_m is not None and (now_s - self._latest_gpi_h_s) <= max_age:
            return self._latest_gpi_h_m
        return None

    def get_height(self, now_s: float) -> Optional[float]:
        with self._lock:
            return self._select_height_locked(float(now_s))

    def interpolate_attitude(self, t_s: float, max_gap_s: float = 0.25) -> Optional[np.ndarray]:
        """Interpolate FC [roll, pitch, yaw] at capture timestamp with yaw unwrap."""
        with self._lock:
            if not self._samples:
                if self._latest_att_s > 0.0 and abs(t_s - self._latest_att_s) <= max_gap_s:
                    return self._latest_att.copy()
                return None

            arr = list(self._samples)

        if t_s <= arr[0].timestamp_s:
            if (arr[0].timestamp_s - t_s) <= max_gap_s:
                return arr[0].attitude_rpy_rad.copy()
            return None
        if t_s >= arr[-1].timestamp_s:
            if (t_s - arr[-1].timestamp_s) <= max_gap_s:
                return arr[-1].attitude_rpy_rad.copy()
            return None

        # Binary-style scan from newest end (usually frame is near tail)
        for idx in range(len(arr) - 2, -1, -1):
            s0, s1 = arr[idx], arr[idx + 1]
            if s0.timestamp_s <= t_s <= s1.timestamp_s:
                dt = s1.timestamp_s - s0.timestamp_s
                if dt <= 1e-6:
                    return s1.attitude_rpy_rad.copy()
                alpha = (t_s - s0.timestamp_s) / dt
                r0, p0, y0 = s0.attitude_rpy_rad
                r1, p1, y1 = s1.attitude_rpy_rad
                dy = math.atan2(math.sin(y1 - y0), math.cos(y1 - y0))
                return np.array(
                    [r0 + alpha * (r1 - r0), p0 + alpha * (p1 - p0), y0 + alpha * dy],
                    dtype=np.float64,
                )
        return None

    def interpolate_gyro(self, t_s: float, max_gap_s: float = 0.25) -> Optional[np.ndarray]:
        """Return linearly interpolated FC body gyro [gx, gy, gz] rad/s at `t_s`."""
        cutoff = float(t_s) - float(max_gap_s) - 0.15
        with self._lock:
            gs_rev: list[Tuple[float, np.ndarray]] = []
            for tk, gk in reversed(self._gyro_samples):
                gs_rev.append((tk, gk))
                if tk < cutoff and len(gs_rev) >= 2:
                    break
            gs_rev.reverse()
            gs = gs_rev
            lat_g = self._latest_gyro.copy()
            lat_gs = self._latest_gyro_s
        if not gs:
            if lat_gs >= 0.0 and abs(t_s - lat_gs) <= max_gap_s:
                return lat_g
            return None
        if t_s <= gs[0][0]:
            return gs[0][1].copy() if (gs[0][0] - t_s) <= max_gap_s else None
        if t_s >= gs[-1][0]:
            return gs[-1][1].copy() if (t_s - gs[-1][0]) <= max_gap_s else None
        for idx in range(len(gs) - 2, -1, -1):
            t0, g0 = gs[idx]
            t1, g1 = gs[idx + 1]
            if t0 <= t_s <= t1:
                dt = t1 - t0
                if dt <= 1e-6:
                    return g1.copy()
                a = (t_s - t0) / dt
                return (1.0 - a) * g0 + a * g1
        return None

    def _integrate_gyro_span_rpy(
        self,
        gs: list[Tuple[float, np.ndarray]],
        t0: float,
        t1: float,
        start_rpy: np.ndarray,
    ) -> np.ndarray:
        """Integrate body gyro samples between `t0` and `t1` starting at `start_rpy`."""
        rpy = start_rpy.astype(np.float64).copy()
        if abs(t1 - t0) <= 1e-7 or not gs:
            return rpy
        sign = 1.0 if t1 >= t0 else -1.0
        lo, hi = (t0, t1) if t1 >= t0 else (t1, t0)

        def _gyro_at(ts: float) -> np.ndarray:
            if ts <= gs[0][0]:
                return gs[0][1]
            if ts >= gs[-1][0]:
                return gs[-1][1]
            for idx in range(len(gs) - 2, -1, -1):
                ta, ga = gs[idx]
                tb, gb = gs[idx + 1]
                if ta <= ts <= tb:
                    dt = tb - ta
                    return gb if dt <= 1e-6 else ga + ((ts - ta) / dt) * (gb - ga)
            return gs[-1][1]

        mid_rev: list[Tuple[float, np.ndarray]] = []
        for tk, gk in reversed(gs):
            if lo < tk < hi:
                mid_rev.append((tk, gk))
            elif tk <= lo:
                break
        mid_rev.reverse()
        knots: list[Tuple[float, np.ndarray]] = [(lo, _gyro_at(lo)), *mid_rev, (hi, _gyro_at(hi))]
        if sign < 0.0:
            knots.reverse()

        for i in range(len(knots) - 1):
            ta, ga = knots[i]
            tb, gb = knots[i + 1]
            dt = tb - ta  # negative when sign < 0
            g_mid = 0.5 * (ga + gb)
            drpy = _body_gyro_to_euler_rates(float(rpy[0]), float(rpy[1]), g_mid) * dt
            rpy += drpy
        rpy[2] = math.atan2(math.sin(rpy[2]), math.cos(rpy[2]))
        return rpy

    def integrate_attitude(
        self,
        t_s: float,
        max_gap_s: float = 0.25,
        time_offset_s: float = 0.0,
    ) -> Optional[np.ndarray]:
        """Compute attitude at `t_s + time_offset_s` via nearest ATTITUDE + high-rate gyro integration."""
        tq = float(t_s) + float(time_offset_s)
        cutoff = tq - float(max_gap_s) - 0.15
        with self._lock:
            arr_rev: list[FCTelemetrySample] = []
            for s in reversed(self._samples):
                arr_rev.append(s)
                if s.timestamp_s < cutoff and len(arr_rev) >= 2:
                    break
            arr_rev.reverse()
            arr = arr_rev
            gs_rev: list[Tuple[float, np.ndarray]] = []
            for tk, gk in reversed(self._gyro_samples):
                gs_rev.append((tk, gk))
                if tk < cutoff and len(gs_rev) >= 2:
                    break
            gs_rev.reverse()
            gs = gs_rev
        if not arr:
            return self.interpolate_attitude(tq, max_gap_s=max_gap_s)

        # Find nearest ATTITUDE sample within max_gap_s
        best_s = min(arr, key=lambda s: abs(s.timestamp_s - tq))
        gap = abs(tq - best_s.timestamp_s)
        if gap > max_gap_s:
            return None

        # Only use gyro integration if high-rate gyro spans cleanly across the interval
        if len(gs) >= 2 and gs[0][0] - 0.05 <= min(best_s.timestamp_s, tq) and gs[-1][0] + 0.05 >= max(best_s.timestamp_s, tq):
            return self._integrate_gyro_span_rpy(gs, best_s.timestamp_s, tq, best_s.attitude_rpy_rad)
        return self.interpolate_attitude(tq, max_gap_s=max_gap_s)

    def get_integrated_delta_rpy(
        self,
        t0_s: float,
        t1_s: float,
        base_rpy: Optional[np.ndarray] = None,
        time_offset_s: float = 0.0,
    ) -> Optional[np.ndarray]:
        """Integrate gyro delta Euler angles [droll, dpitch, dyaw] over [t0_s, t1_s] + offset."""
        with self._lock:
            gs = list(self._gyro_samples)
            lat_att = self._latest_att.copy()
        if len(gs) < 2:
            return None
        ta = float(t0_s) + float(time_offset_s)
        tb = float(t1_s) + float(time_offset_s)
        if abs(tb - ta) > 0.5:
            return None
        ref = np.asarray(base_rpy, dtype=np.float64).reshape(3) if base_rpy is not None else lat_att
        end_rpy = self._integrate_gyro_span_rpy(gs, ta, tb, ref)
        dy = math.atan2(math.sin(end_rpy[2] - ref[2]), math.cos(end_rpy[2] - ref[2]))
        return np.array([end_rpy[0] - ref[0], end_rpy[1] - ref[1], dy], dtype=np.float64)

    def get_gps_raw(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._gps_raw)

    def get_rc_channel(self, channel: int) -> Optional[int]:
        with self._lock:
            return self._rc_channels.get(int(channel))

    def get_fc_status(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._fc_status)

    def get_local_position_ned(self, now_s: float, max_age_s: float = 0.5) -> Tuple[Optional[Tuple[float, float]], bool, float]:
        """Return `(xy_ne_m, valid, rx_hz)` for FC EKF local NED position."""
        now_f = float(now_s)
        with self._lock:
            xy = self._latest_local_xy
            age = (now_f - self._latest_local_xy_s) if (xy is not None and self._latest_local_xy_s >= 0.0) else float("inf")
            lpn_hz = self._compute_rate_hz(self._lpn_rx_times, now_f)
            valid = bool(xy is not None and age <= max_age_s)
            return xy, valid, lpn_hz

    def get_local_velocity_ned(self, now_s: float, max_age_s: float = 0.5) -> Tuple[Optional[Tuple[float, float]], bool]:
        """Return `(vxy_ne_mps, valid)` for FC EKF local NED velocity."""
        now_f = float(now_s)
        with self._lock:
            vxy = self._latest_local_vxy
            age = (now_f - self._latest_local_vxy_s) if (vxy is not None and self._latest_local_vxy_s >= 0.0) else float("inf")
            return vxy, bool(vxy is not None and age <= max_age_s)

    def get_yaw_jump_status(self, now_s: float) -> Tuple[bool, int, str]:
        """Return `(suppression_active, yaw_jump_count, last_reason)`."""
        now_f = float(now_s)
        with self._lock:
            return (now_f <= self._yaw_suppress_until_s), int(self._yaw_jump_count), str(self._yaw_jump_reason)

    def get_source_set_status(
        self,
        now_s: float,
        channel: Any = 7,
        set1_max_pwm: int = 1250,
        set3_min_pwm: int = 1750,
        debounce_s: float = 0.15,
    ) -> Dict[str, Any]:
        """Determine active EKF source set (1=GPS, 2=middle/unsafe, 3=VPS, 0=unknown)."""
        now_f = float(now_s)
        with self._lock:
            rc_pwm = self._rc_channels.get(int(channel)) if isinstance(channel, int) else None
            rc_raw_set = 0
            if rc_pwm is not None and rc_pwm > 0:
                if int(rc_pwm) <= int(set1_max_pwm):
                    rc_raw_set = 1
                elif int(rc_pwm) >= int(set3_min_pwm):
                    rc_raw_set = 3
                else:
                    rc_raw_set = 2  # Middle position selects Set 2 (no horizontal source -> unknown/unsafe)

            # Debounce rapid RC transitions
            if rc_raw_set == self._rc_debounced_set:
                self._rc_pending_set = rc_raw_set
                self._rc_pending_since_s = now_f
            else:
                if rc_raw_set != self._rc_pending_set:
                    self._rc_pending_set = rc_raw_set
                    self._rc_pending_since_s = now_f
                elif (now_f - self._rc_pending_since_s) >= float(max(0.0, debounce_s)):
                    self._rc_debounced_set = rc_raw_set

            st_set = int(self._st_source_set)
            rc_set = int(self._rc_debounced_set)
            # Trust STATUSTEXT over RC7 when seen; fallback to debounced RC7
            if st_set in (1, 2, 3):
                active_set = st_set
                origin = "STATUSTEXT"
            elif rc_set in (1, 2, 3):
                active_set = rc_set
                origin = "RC7_FALLBACK"
            else:
                active_set = 0
                origin = "UNKNOWN"

            disagree = bool(st_set in (1, 2, 3) and rc_set in (1, 2, 3) and st_set != rc_set)
            disagree_note = False
            if disagree and (now_f - self._last_src_disagree_s) >= 2.0:
                self._last_src_disagree_s = now_f
                disagree_note = True

            return {
                "active_set": active_set,
                "st_set": st_set,
                "rc_set": rc_set,
                "rc_pwm": int(rc_pwm) if rc_pwm is not None else 0,
                "origin": origin,
                "disagree": disagree,
                "log_disagree": disagree_note,
                "is_safe_known": active_set in (1, 3),
            }

    def get_stream_rates_hz(self, now_s: float) -> Dict[str, float]:
        """Return measured incoming FC stream rates (Hz) for ATTITUDE, gyro, and height."""
        now_f = float(now_s)
        with self._lock:
            return {
                "att_hz": self._compute_rate_hz(self._att_rx_times, now_f),
                "gyro_hz": self._compute_rate_hz(self._gyro_rx_times, now_f),
                "height_hz": self._compute_rate_hz(self._height_rx_times, now_f),
                "lpn_hz": self._compute_rate_hz(self._lpn_rx_times, now_f),
            }

    def get_stream_status(
        self,
        now_s: float,
        max_imu_age_s: float,
        max_height_age_s: float,
    ) -> Dict[str, Any]:
        """Return presence, ages (s), staleness, and measured Hz for ATTITUDE, gyro, height."""
        now_f = float(now_s)
        with self._lock:
            has_att = self._latest_att_s >= 0.0
            has_gyro = self._latest_gyro_s >= 0.0
            att_age = (now_f - self._latest_att_s) if has_att else float("inf")
            gyro_age = (now_f - self._latest_gyro_s) if has_gyro else float("inf")
            if self._height_cfg.source == "rangefinder":
                h_ts = self._latest_rng_h_s
            else:
                h_ts = max(self._latest_local_h_s, self._latest_gpi_h_s)
            has_height = h_ts >= 0.0
            height_age = (now_f - h_ts) if has_height else float("inf")

            too_old = (
                (has_att and att_age > max_imu_age_s)
                or (has_gyro and gyro_age > max_imu_age_s)
                or (has_height and height_age > max_height_age_s)
            )
            return {
                "has_att": has_att,
                "has_gyro": has_gyro,
                "has_height": has_height,
                "att_age_s": att_age,
                "gyro_age_s": gyro_age,
                "height_age_s": height_age,
                "telem_too_old": too_old,
                "att_hz": self._compute_rate_hz(self._att_rx_times, now_f),
                "gyro_hz": self._compute_rate_hz(self._gyro_rx_times, now_f),
                "height_hz": self._compute_rate_hz(self._height_rx_times, now_f),
                "lpn_hz": self._compute_rate_hz(self._lpn_rx_times, now_f),
                "gyro_latency_ms": float(np.median(list(self._gyro_latencies_ms))) if self._gyro_latencies_ms else 0.0,
            }


class _UDPMirrorSink:
    """Non-blocking UDP datagram sink for mirroring chokepoint-verified packets to GCS."""

    def __init__(self, host: str, port: int) -> None:
        self._addr = (host, int(port))
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setblocking(False)

    def write(self, data: bytes) -> int:
        try:
            return self._sock.sendto(data, self._addr)
        except OSError:
            return 0

    def close(self) -> None:
        try:
            self._sock.close()
        except OSError:
            pass


class MAVLink2Bridge:
    """MAVLink 2 link manager using single fail-closed OutboundChokepoint."""

    def __init__(
        self,
        mav_cfg: MAVLinkConfig,
        height_cfg: HeightConfig,
        safety_cfg: SafetyConfig,
    ) -> None:
        self.mav_cfg = mav_cfg
        self.height_cfg = height_cfg
        self.safety_cfg = safety_cfg
        self.chokepoint = OutboundChokepoint(
            log_only=safety_cfg.log_only,
            enable_fc_send=safety_cfg.enable_fc_send,
            raise_on_block=True,
        )
        self.clock_sync = ClockSyncEstimator(initial_latency_ms=mav_cfg.pipeline_latency_ms)
        self.telemetry = FCTelemetryBuffer(height_cfg=height_cfg)
        self._conn: Any = None
        self._running = False
        self._recv_thread: Optional[threading.Thread] = None
        self._pending_timesync_ns: Optional[int] = None
        self.mavlink_version: str = str(getattr(mavutil.mavlink, "WIRE_PROTOCOL_VERSION", "2.0"))
        self.detected_fc_sysid: Optional[int] = None
        self._sysid_report_pending: bool = False
        self.last_send_error: str = ""
        self._consec_send_oserrors: int = 0
        self.serial_error_count: int = 0
        self._serial_error_event_pending: bool = False
        self._last_reconnect_log_s: float = -1e9
        self._mirror_sink: Optional[_UDPMirrorSink] = None
        self._mirror_mav: Any = None
        if mav_cfg.udp_mirror_target:
            host, _, port_s = mav_cfg.udp_mirror_target.rpartition(":")
            self._mirror_sink = _UDPMirrorSink(host, int(port_s))
            self._mirror_mav = mavutil.mavlink.MAVLink(
                self._mirror_sink,
                srcSystem=mav_cfg.source_system,
                srcComponent=mav_cfg.source_component,
            )
            logger.info("UDP VIO mirror enabled -> %s:%s", host, port_s)

    @property
    def is_connected(self) -> bool:
        """Return True while an active underlying MAVLink connection is open."""
        return self._conn is not None

    @staticmethod
    def _resolve_serial_device(connection_string: str) -> str:
        """Fallback to re-enumerated `/dev/ttyACM*` or `/dev/ttyUSB*` if USB port moved."""
        if not connection_string.startswith("/dev/") or os.path.exists(connection_string):
            return connection_string
        if "/ttyACM" in connection_string:
            candidates = sorted(glob.glob("/dev/ttyACM*"))
            if candidates:
                return candidates[0]
        elif "/ttyUSB" in connection_string:
            candidates = sorted(glob.glob("/dev/ttyUSB*"))
            if candidates:
                return candidates[0]
        return connection_string

    def _open_mavlink_connection(self) -> Any:
        """Open a genuine MAVLink 2.0 serial/UDP connection verified for ODOMETRY (#331)."""
        os.environ["MAVLINK20"] = "1"
        mavutil.set_dialect("ardupilotmega")
        port_target = self._resolve_serial_device(self.mav_cfg.connection_string)
        if port_target != self.mav_cfg.connection_string:
            logger.warning(
                "Configured serial port %s missing; resolved USB device to %s",
                self.mav_cfg.connection_string,
                port_target,
            )
        raw = mavutil.mavlink_connection(
            port_target,
            baud=self.mav_cfg.baudrate,
            source_system=self.mav_cfg.source_system,
            source_component=self.mav_cfg.source_component,
            dialect="ardupilotmega",
        )
        if not hasattr(raw.mav, "odometry_send"):
            raise RuntimeError("pymavlink opened without MAVLink 2.0 odometry_send support (MAVLINK20=1 required)")
        self.mavlink_version = str(getattr(raw.mav, "WIRE_PROTOCOL_VERSION", "2.0"))
        return self.chokepoint.wrap_connection(raw)

    def adopt_fc_sysid(self, fc_sysid: int) -> bool:
        """Record FC SYSID_THISMAV and align Pi source_system/target_system to match it."""
        sid = int(fc_sysid)
        if sid <= 0:
            return False
        changed = self.detected_fc_sysid != sid or int(self.mav_cfg.source_system) != sid
        self.detected_fc_sysid = sid
        self.telemetry.update_fc_sysid(sid)
        self.mav_cfg.source_system = sid
        self.mav_cfg.target_system = sid
        if self._conn is not None:
            raw_conn = getattr(self._conn, "_raw_conn", self._conn)
            if hasattr(raw_conn, "source_system"):
                raw_conn.source_system = sid
            raw_mav = getattr(raw_conn, "mav", None)
            if raw_mav is not None and hasattr(raw_mav, "srcSystem"):
                raw_mav.srcSystem = sid
        if self._mirror_mav is not None and hasattr(self._mirror_mav, "srcSystem"):
            self._mirror_mav.srcSystem = sid
        if changed:
            self._sysid_report_pending = True
            logger.info(
                "MAVLink v%s active | Detected FC SYSID_THISMAV=%d -> set Pi source_system=%d",
                self.mavlink_version,
                sid,
                sid,
            )
        return changed

    def pop_sysid_status_report(self) -> Optional[str]:
        """Return one-time concise MAVLink version + FC SYSID report for STATUSTEXT."""
        if not self._sysid_report_pending or self.detected_fc_sysid is None:
            return None
        self._sysid_report_pending = False
        return f"VPS: MAV{self.mavlink_version} SYSID={self.detected_fc_sysid} src={self.mav_cfg.source_system}"

    def pop_serial_error_event(self) -> Optional[str]:
        """Return latest serial transport/write error string once when observed."""
        if not self._serial_error_event_pending:
            return None
        self._serial_error_event_pending = False
        return self.last_send_error or "SERIAL_ERROR"

    def mavlink_startup_summary(self) -> str:
        """Return human-readable MAVLink capability & routing self-check string for console."""
        has_331 = bool(self._conn is not None and hasattr(self._conn.mav, "odometry_send"))
        env_v2 = os.environ.get("MAVLINK20", "<unset>")
        return (
            f"MAVLinkSelfCheck: port={self.mav_cfg.connection_string}@{self.mav_cfg.baudrate} | "
            f"MAVLINK20={env_v2} wire_ver={self.mavlink_version} msg331_odom={has_331} | "
            f"src=({self.mav_cfg.source_system}/{self.mav_cfg.source_component})->"
            f"tgt=({self.mav_cfg.target_system}/{self.mav_cfg.target_component}) | "
            f"log_only={self.safety_cfg.log_only} enable_fc_send={self.safety_cfg.enable_fc_send}"
        )

    def connect(self, raw_connection: Optional[Any] = None) -> None:
        """Start MAVLink 2 link (auto-retries missing/disconnected serial/UART ports)."""
        self._running = True
        if raw_connection is not None:
            self._conn = self.chokepoint.wrap_connection(raw_connection)
        else:
            # Open eagerly if already present; otherwise let _recv_loop retry cleanly
            try:
                self._conn = self._open_mavlink_connection()
                logger.info(
                    "Connected MAVLink v%s on %s @ %d baud (initial src_sys=%d, comp=%d)",
                    self.mavlink_version,
                    self.mav_cfg.connection_string,
                    self.mav_cfg.baudrate,
                    self.mav_cfg.source_system,
                    self.mav_cfg.source_component,
                )
            except Exception as exc:
                self._conn = None
                logger.warning(
                    "MAVLink port %s unavailable at startup (%s); retrying in background...",
                    self.mav_cfg.connection_string,
                    exc,
                )
        self._recv_thread = threading.Thread(target=self._recv_loop, daemon=True)
        self._recv_thread.start()

    def attach_connection_sync(self, raw_connection: Any) -> None:
        """Attach a connection synchronously without starting background recv thread (for tests/SITL)."""
        self._conn = self.chokepoint.wrap_connection(raw_connection)

    def close(self) -> None:
        self._running = False
        if self._recv_thread is not None:
            self._recv_thread.join(timeout=1.5)
            self._recv_thread = None
        if self._conn is not None and hasattr(self._conn, "close"):
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None
        if self._mirror_sink is not None:
            self._mirror_sink.close()
            self._mirror_sink = None
            self._mirror_mav = None

    def handle_incoming_message(self, msg: Any, rx_mono_ns: Optional[int] = None) -> None:
        """Process a single inbound MAVLink packet into telemetry/clock buffers."""
        if msg is None:
            return
        t_ns = monotonic_ns() if rx_mono_ns is None else int(rx_mono_ns)
        t_s = float(t_ns) * 1e-9
        mtype = msg.get_type()

        if mtype == "HEARTBEAT":
            base_mode = int(getattr(msg, "base_mode", 0))
            armed = bool(base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)
            cmode = int(getattr(msg, "custom_mode", 0))
            src_sys = int(msg.get_srcSystem()) if hasattr(msg, "get_srcSystem") else 0
            src_comp = int(msg.get_srcComponent()) if hasattr(msg, "get_srcComponent") else 0
            msg_type_enum = int(getattr(msg, "type", 0))
            autopilot_enum = int(getattr(msg, "autopilot", 0))
            is_fc_hb = (
                src_sys > 0
                and src_comp == int(mavutil.mavlink.MAV_COMP_ID_AUTOPILOT1)
                and msg_type_enum != int(mavutil.mavlink.MAV_TYPE_GCS)
                and autopilot_enum != int(mavutil.mavlink.MAV_AUTOPILOT_INVALID)
            )
            if is_fc_hb:
                self.adopt_fc_sysid(src_sys)
                self.telemetry.update_heartbeat(t_s, armed, cmode, fc_sysid=src_sys)
            elif src_comp == 0 and src_sys >= 0:
                # Simple unit test mocks without full srcComponent metadata
                self.telemetry.update_heartbeat(t_s, armed, cmode, fc_sysid=src_sys if src_sys > 0 else None)
        elif mtype == "PARAM_VALUE":
            pid_raw = getattr(msg, "param_id", "")
            pid = pid_raw.decode("ascii", errors="ignore").strip("\x00 ") if isinstance(pid_raw, bytes) else str(pid_raw).strip("\x00 ")
            if pid in ("SYSID_THISMAV", "MAV_SYSID"):
                pval = int(round(float(getattr(msg, "param_value", 0.0))))
                if pval > 0:
                    self.adopt_fc_sysid(pval)
        elif mtype == "ATTITUDE":
            t_att_s = self.clock_sync.boot_ms_to_pi_mono_s(
                int(getattr(msg, "time_boot_ms", 0)),
                t_s,
            )
            has_gyro_fields = all(
                hasattr(msg, fld) and math.isfinite(float(getattr(msg, fld)))
                for fld in ("rollspeed", "pitchspeed", "yawspeed")
            )
            gyro_vec = (
                np.array([float(msg.rollspeed), float(msg.pitchspeed), float(msg.yawspeed)], dtype=np.float64)
                if has_gyro_fields
                else None
            )
            self.telemetry.update_attitude(
                t_att_s,
                float(msg.roll),
                float(msg.pitch),
                float(msg.yaw),
                gyro_rpy=gyro_vec,
                gyro_present=has_gyro_fields,
            )
        elif mtype == "ATTITUDE_QUATERNION":
            t_att_s = self.clock_sync.boot_ms_to_pi_mono_s(
                int(getattr(msg, "time_boot_ms", 0)),
                t_s,
            )
            r, p, y = _quaternion_wxyz_to_euler(
                float(getattr(msg, "q1", 1.0)),
                float(getattr(msg, "q2", 0.0)),
                float(getattr(msg, "q3", 0.0)),
                float(getattr(msg, "q4", 0.0)),
            )
            has_gyro_fields = all(
                hasattr(msg, fld) and math.isfinite(float(getattr(msg, fld)))
                for fld in ("rollspeed", "pitchspeed", "yawspeed")
            )
            gyro_vec = (
                np.array([float(msg.rollspeed), float(msg.pitchspeed), float(msg.yawspeed)], dtype=np.float64)
                if has_gyro_fields
                else None
            )
            self.telemetry.update_attitude(
                t_att_s,
                r,
                p,
                y,
                gyro_rpy=gyro_vec,
                gyro_present=has_gyro_fields,
            )
        elif mtype in ("RAW_IMU", "SCALED_IMU", "SCALED_IMU2", "SCALED_IMU3"):
            if all(hasattr(msg, fld) for fld in ("xgyro", "ygyro", "zgyro")):
                if mtype == "RAW_IMU":
                    tu = int(getattr(msg, "time_usec", 0) or 0)
                    t_imu_s = (
                        self.clock_sync.boot_ms_to_pi_mono_s(tu // 1000, t_s)
                        if 0 < tu < 4_294_967_295_000
                        else t_s
                    )
                else:
                    t_imu_s = self.clock_sync.boot_ms_to_pi_mono_s(
                        int(getattr(msg, "time_boot_ms", 0)),
                        t_s,
                    )
                lat_ms = max(0.0, (t_s - t_imu_s) * 1000.0)
                # MAVLink RAW_IMU / SCALED_IMU gyro units: mrad/s -> rad/s
                self.telemetry.update_gyro(
                    t_imu_s,
                    np.array([float(msg.xgyro), float(msg.ygyro), float(msg.zgyro)], dtype=np.float64) * 1e-3,
                    latency_ms=lat_ms,
                )
                if mtype in ("RAW_IMU", "SCALED_IMU") and all(hasattr(msg, fld) for fld in ("xmag", "ymag", "zmag")):
                    self.telemetry.update_mag(
                        t_imu_s,
                        float(msg.xmag),
                        float(msg.ymag),
                        float(msg.zmag),
                    )
        elif mtype == "LOCAL_POSITION_NED":
            self.telemetry.update_local_position_ned(
                t_s,
                float(msg.z),
                x_n=getattr(msg, "x", None),
                y_e=getattr(msg, "y", None),
                vx_n=getattr(msg, "vx", None),
                vy_e=getattr(msg, "vy", None),
            )
        elif mtype == "GLOBAL_POSITION_INT":
            lat_i = int(getattr(msg, "lat", 0))
            lon_i = int(getattr(msg, "lon", 0))
            self.telemetry.update_global_position_int(
                t_s,
                int(msg.relative_alt),
                lat_deg=(lat_i * 1e-7) if (lat_i != 0 or lon_i != 0) else None,
                lon_deg=(lon_i * 1e-7) if (lat_i != 0 or lon_i != 0) else None,
            )
        elif mtype == "GPS_GLOBAL_ORIGIN":
            lat_i = int(getattr(msg, "latitude", 0))
            lon_i = int(getattr(msg, "longitude", 0))
            if lat_i != 0 or lon_i != 0:
                self.telemetry.update_fc_origin(lat_i * 1e-7, lon_i * 1e-7, explicit=True)
        elif mtype == "HOME_POSITION":
            lat_i = int(getattr(msg, "latitude", 0))
            lon_i = int(getattr(msg, "longitude", 0))
            if lat_i != 0 or lon_i != 0:
                self.telemetry.update_fc_origin(lat_i * 1e-7, lon_i * 1e-7, explicit=False)
        elif mtype == "DISTANCE_SENSOR":
            self.telemetry.update_distance_sensor(t_s, int(getattr(msg, "current_distance", -1)))
        elif mtype == "GPS_RAW_INT":
            eph = float(getattr(msg, "eph", 9999)) * 0.01
            self.telemetry.update_gps_raw(
                int(msg.fix_type),
                float(msg.lat) * 1e-7,
                float(msg.lon) * 1e-7,
                float(msg.alt) * 1e-3,
                eph,
                int(getattr(msg, "satellites_visible", 0)),
            )
        elif mtype == "RC_CHANNELS":
            chans = {i: int(getattr(msg, f"chan{i}_raw", 0)) for i in range(1, 17)}
            self.telemetry.update_rc_channels(chans)
        elif mtype == "SYSTEM_TIME":
            boot_ms = int(getattr(msg, "time_boot_ms", 0))
            if boot_ms > 0:
                self.clock_sync.update_from_system_time(boot_ms, t_ns)
        elif mtype == "TIMESYNC":
            tc1 = int(getattr(msg, "tc1", 0))
            ts1 = int(getattr(msg, "ts1", 0))
            if tc1 > 0 and self._pending_timesync_ns is not None and abs(ts1 - self._pending_timesync_ns) < 10_000:
                self.clock_sync.update_from_timesync(tc1, ts1, t_ns)
        elif mtype == "STATUSTEXT":
            txt = getattr(msg, "text", "")
            self.telemetry.update_statustext(txt, t_s=t_s)

    def _recv_loop(self) -> None:
        while self._running:
            conn = self._conn
            if conn is None:
                try:
                    self._conn = self._open_mavlink_connection()
                    self._consec_send_oserrors = 0
                    self.last_send_error = ""
                    logger.info(
                        "Reconnected MAVLink 2 on %s @ %d baud",
                        self.mav_cfg.connection_string,
                        self.mav_cfg.baudrate,
                    )
                except Exception as exc:
                    now_m = time.monotonic()
                    if (now_m - self._last_reconnect_log_s) >= 10.0:
                        self._last_reconnect_log_s = now_m
                        logger.warning(
                            "MAVLink reconnect failed on %s: %s",
                            self.mav_cfg.connection_string,
                            exc,
                        )
                    time.sleep(1.0)
                continue

            try:
                msg = conn.recv_match(blocking=True, timeout=0.05)
                if msg is not None:
                    self.handle_incoming_message(msg)
            except OSError as exc:
                self.serial_error_count += 1
                self.last_send_error = f"OSError(rx): {exc}"
                self._serial_error_event_pending = True
                logger.warning("MAVLink transport lost (%s); closing and retrying...", exc)
                try:
                    if hasattr(conn, "close"):
                        conn.close()
                except Exception:
                    pass
                self._conn = None
                time.sleep(1.0)
            except Exception as exc:
                logger.debug("MAVLink recv error: %s", exc)
                time.sleep(0.02)

    def _mirror_call(self, method_name: str, *args: Any) -> None:
        """Send non-blocking UDP mirror copy ONLY after FC chokepoint allowed the packet."""
        if self._mirror_mav is None:
            return
        try:
            getattr(self._mirror_mav, method_name)(*args)
        except Exception:
            pass

    def _try_send(self, fn: Any) -> bool:
        try:
            fn()
            self._consec_send_oserrors = 0
            self.last_send_error = ""
            return True
        except ChokepointPolicyError as exc:
            self.last_send_error = str(exc)
            return False
        except OSError as exc:
            self.last_send_error = f"OSError: {exc}"
            self._consec_send_oserrors += 1
            self.serial_error_count += 1
            self._serial_error_event_pending = True
            logger.warning("MAVLink outbound send error (%s)", exc)
            if self._consec_send_oserrors >= 3:
                conn = self._conn
                self._conn = None
                if conn is not None and hasattr(conn, "close"):
                    try:
                        conn.close()
                    except Exception:
                        pass
            return False
        except Exception as exc:
            self.last_send_error = f"{type(exc).__name__}: {exc}"
            logger.error("MAVLink unexpected send failure (%s): %s", type(exc).__name__, exc)
            return False

    def send_heartbeat(self) -> bool:
        """Send companion HEARTBEAT (allowed in every mode, including log_only)."""
        if self._conn is None:
            return False
        return self._try_send(
            lambda: self._conn.mav.heartbeat_send(
                mavutil.mavlink.MAV_TYPE_ONBOARD_CONTROLLER,
                mavutil.mavlink.MAV_AUTOPILOT_INVALID,
                0,
                0,
                mavutil.mavlink.MAV_STATE_ACTIVE,
            )
        )

    def send_timesync_ping(self) -> bool:
        """Send outbound TIMESYNC ping (`tc1=0`, `ts1=CLOCK_MONOTONIC ns`)."""
        if self._conn is None:
            return False
        ts1 = monotonic_ns()
        self._pending_timesync_ns = ts1
        return self._try_send(lambda: self._conn.mav.timesync_send(0, ts1))

    def send_statustext(self, text: str, severity: int = mavutil.mavlink.MAV_SEVERITY_INFO) -> bool:
        """Send 50-char capped STATUSTEXT diagnostic/alert via chokepoint."""
        if self._conn is None:
            return False
        msg_bytes = str(text)[:50].encode("ascii", errors="replace")
        ok = self._try_send(lambda: self._conn.mav.statustext_send(int(severity), msg_bytes))
        if ok:
            self._mirror_call("statustext_send", int(severity), msg_bytes)
        return ok

    def send_named_value_float(self, name: str, value: float, time_boot_ms: Optional[int] = None) -> bool:
        """Send NAMED_VALUE_FLOAT (max 10 char name) for FC DataFlash `NVF` logging."""
        if self._conn is None or not math.isfinite(float(value)):
            return False
        clean_name = str(name)[:10].encode("ascii", errors="replace")
        t_ms = int(self.clock_sync.to_fc_time_us(monotonic_ns()) // 1000) if time_boot_ms is None else int(time_boot_ms)
        t_u32 = t_ms & 0xFFFFFFFF
        f_val = float(value)
        ok = self._try_send(lambda: self._conn.mav.named_value_float_send(t_u32, clean_name, f_val))
        if ok:
            self._mirror_call("named_value_float_send", t_u32, clean_name, f_val)
        return ok

    def send_odometry(
        self,
        capture_mono_ns: int,
        aligned_pose: AlignedPoseResult,
        vel_body_mps: np.ndarray,
        attitude_rpy_rad: np.ndarray,
        confidence: float,
        tx_mono_ns: Optional[int] = None,
        vel_std_mps: Optional[float] = None,
        pos_std_m: Optional[float] = None,
        vel_time_mono_ns: Optional[int] = None,
    ) -> bool:
        """Send ArduPilot-verified MAVLink 2 ODOMETRY (or VISION_* fallback) via chokepoint."""
        if self._conn is None:
            return False

        # Never emit NaNs/Infs over wire
        if (
            not np.all(np.isfinite(aligned_pose.pos_ned_m))
            or not np.all(np.isfinite(vel_body_mps))
            or not np.all(np.isfinite(attitude_rpy_rad))
            or not math.isfinite(float(confidence))
        ):
            logger.error("Refused to send non-finite ODOMETRY values")
            return False

        # Always stamp ODOMETRY at the mid-exposure capture time so ArduPilot EKF never
        # sees stale/out-of-order position packets (>200 ms) from smoothed velocity baselines.
        odom_ts_ns = int(capture_mono_ns)
        time_usec = self.clock_sync.to_fc_time_us(odom_ts_ns)
        conf_clamped = float(np.clip(confidence, 0.01, 1.0))
        if vel_std_mps is not None and math.isfinite(float(vel_std_mps)):
            vel_var = float(max(0.03, float(vel_std_mps)) ** 2)
        else:
            vel_var = (0.25 / max(0.20, conf_clamped)) ** 2
        eff_pos_std = (
            float(pos_std_m)
            if (pos_std_m is not None and math.isfinite(float(pos_std_m)))
            else float(aligned_pose.pos_std_m)
        )
        pos_var = float(max(0.05, eff_pos_std) ** 2)

        q = euler_to_quaternion_wxyz(
            float(attitude_rpy_rad[0]),
            float(attitude_rpy_rad[1]),
            float(attitude_rpy_rad[2]),
        )
        z_var = pos_var if eff_pos_std < 10.0 else 1e4
        pose_cov = _diag_cov6_upper_tri(pos_var, pos_var, z_var, 1e4, 1e4, 1e4)
        vel_cov = _diag_cov6_upper_tri(vel_var, vel_var, 1e4, 1e4, 1e4, 1e4)

        self.clock_sync.record_pipeline_latency(capture_mono_ns, send_mono_ns=tx_mono_ns)

        if self.mav_cfg.vo_message_type == "VISION_POSITION_SPEED":
            v_args = (
                time_usec,
                float(aligned_pose.pos_ned_m[0]),
                float(aligned_pose.pos_ned_m[1]),
                float(aligned_pose.pos_ned_m[2]),
                float(attitude_rpy_rad[0]),
                float(attitude_rpy_rad[1]),
                float(attitude_rpy_rad[2]),
                pose_cov,
                int(aligned_pose.reset_counter),
            )
            ok_p = self._try_send(lambda: self._conn.mav.vision_position_estimate_send(*v_args))
            vel_ned = self._body_to_ned_vel(vel_body_mps, float(attitude_rpy_rad[2]))
            vs_args = (
                time_usec,
                float(vel_ned[0]),
                float(vel_ned[1]),
                float(vel_ned[2]),
                [vel_var, 0.0, 0.0, 0.0, vel_var, 0.0, 0.0, 0.0, 1e4],
                int(aligned_pose.reset_counter),
            )
            ok_v = self._try_send(lambda: self._conn.mav.vision_speed_estimate_send(*vs_args))
            if ok_p:
                self._mirror_call("vision_position_estimate_send", *v_args)
            if ok_v:
                self._mirror_call("vision_speed_estimate_send", *vs_args)
            return ok_p and ok_v

        # NOTE (verified in ArduPilot GCS_Common.cpp / AP_VisualOdom_MAV.cpp):
        # On the MAVLink ODOMETRY path, ArduPilot ignores velocity_covariance and passes
        # vel_err=0 -> EKF3 writeExtNavVelData uses fixed VISO_VEL_M_NSE, while ODOMETRY.quality
        # acts only as a binary >= VISO_QUAL_MIN accept/reject gate (EK3_VIS_VERR_MIN/MAX apply
        # only to VISION_POSITION_DELTA body-frame odom). Encode health/vel_std into quality
        # (1..100) for VISO_QUAL_MIN gating and logging; use VISION_POSITION_SPEED if per-msg
        # velocity covariance weighting is desired.
        if conf_clamped <= 0.05 or (vel_std_mps is not None and math.isfinite(float(vel_std_mps)) and float(vel_std_mps) >= 4.0):
            quality_pct = 1
        elif vel_std_mps is not None and math.isfinite(float(vel_std_mps)):
            q_vel = float(np.clip(1.0 - (max(0.15, float(vel_std_mps)) - 0.15) / 0.85, 0.10, 1.0))
            quality_pct = int(np.clip(round(100.0 * min(conf_clamped, 0.4 * conf_clamped + 0.6 * q_vel)), 1, 100))
        else:
            quality_pct = int(np.clip(round(conf_clamped * 100.0), 1, 100))
        odom_args = (
            time_usec,
            mavutil.mavlink.MAV_FRAME_LOCAL_FRD,
            mavutil.mavlink.MAV_FRAME_BODY_FRD,
            float(aligned_pose.pos_ned_m[0]),
            float(aligned_pose.pos_ned_m[1]),
            float(aligned_pose.pos_ned_m[2]),
            list(q),
            float(vel_body_mps[0]),
            float(vel_body_mps[1]),
            float(vel_body_mps[2]),
            0.0,
            0.0,
            0.0,
            pose_cov,
            vel_cov,
            int(aligned_pose.reset_counter),
            mavutil.mavlink.MAV_ESTIMATOR_TYPE_VIO,
            quality_pct,
        )
        ok = self._try_send(lambda: self._conn.mav.odometry_send(*odom_args))
        if ok:
            self._mirror_call("odometry_send", *odom_args)
        return ok

    @staticmethod
    def _body_to_ned_vel(vel_body: np.ndarray, yaw_rad: float) -> np.ndarray:
        cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
        return np.array(
            [
                cy * float(vel_body[0]) - sy * float(vel_body[1]),
                sy * float(vel_body[0]) + cy * float(vel_body[1]),
                float(vel_body[2]),
            ],
            dtype=np.float64,
        )

