"""Frame alignment between local VO origin and ArduPilot EKF Local NED frame.

Reference Frame Note (ArduPilot EKF3):
The ODOMETRY `MAV_FRAME_LOCAL_FRD` position is fused in the Flight Controller's
**EKF local frame (origin = EKF origin / `LOCAL_POSITION_NED` / `XKF1 PN, PE`)**,
NOT the GPS Home position (`HOME_POSITION`) or unaligned raw GPS coordinates.
Updating `offset = EKF_local_ne - raw_vo_ne` only while EKF Source Set 1 (GPS)
is active—and freezing `offset` immediately on Set 3 (ExternalNav/VPS)—prevents
both EKF-vs-GPS frame mismatch jumps at switch time and closed-loop drift feedback.

Legacy strategies kept intact for rollout parity:
- Option A ('velocity_only'): EK3_SRC2_POSXY=0, EK3_SRC2_VELXY=6.
- Option B ('raw_gps_anchor'): legacy raw GPS anchor alignment.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Deque, Optional, Tuple

import numpy as np

from vps.config import FrameAlignmentMode


_EARTH_RADIUS_M = 6378137.0


def wgs84_delta_ned_m(
    lat_deg: float,
    lon_deg: float,
    origin_lat_deg: float,
    origin_lon_deg: float,
) -> np.ndarray:
    """Flat-earth local NED [N, E] meters from WGS84 lat/lon relative to home origin."""
    dlat = math.radians(float(lat_deg) - float(origin_lat_deg))
    dlon = math.radians(float(lon_deg) - float(origin_lon_deg))
    lat0_rad = math.radians(float(origin_lat_deg))
    north = dlat * _EARTH_RADIUS_M
    east = dlon * _EARTH_RADIUS_M * math.cos(lat0_rad)
    return np.array([north, east], dtype=np.float64)


@dataclass(frozen=True)
class AlignedPoseResult:
    """Frame-aligned pose and covariance parameters ready for MAVLink ODOMETRY."""

    mode: FrameAlignmentMode
    pos_ned_m: np.ndarray        # [x_n, y_e, z_d]
    anchor_offset_ne_m: np.ndarray
    anchor_frozen: bool
    pos_std_m: float
    reset_counter: int


class FrameAligner:
    """Computes aligned EKF-frame pose from raw VO position + raw GPS anchor."""

    def __init__(
        self,
        mode: FrameAlignmentMode = "raw_gps_anchor",
        home_lat_deg: Optional[float] = None,
        home_lon_deg: Optional[float] = None,
    ) -> None:
        self.mode: FrameAlignmentMode = mode
        self._home_lat_deg: Optional[float] = home_lat_deg
        self._home_lon_deg: Optional[float] = home_lon_deg
        self._has_fc_origin: bool = False
        self._anchor_offset_ne = np.zeros(2, dtype=np.float64)
        self._anchor_initialized = False
        self._anchor_frozen = False
        self._reset_counter = 0

    @property
    def reset_counter(self) -> int:
        return self._reset_counter

    @property
    def anchor_frozen(self) -> bool:
        return self._anchor_frozen

    @property
    def anchor_offset_ne(self) -> np.ndarray:
        return self._anchor_offset_ne.copy()

    def set_home_origin(self, lat_deg: float, lon_deg: float) -> None:
        """Record EKF/GPS home origin from raw GPS before flight."""
        if self._home_lat_deg is None and abs(lat_deg) > 1e-6 and abs(lon_deg) > 1e-6:
            self._home_lat_deg = float(lat_deg)
            self._home_lon_deg = float(lon_deg)

    def set_fc_origin(self, lat_deg: float, lon_deg: float) -> None:
        """Lock home origin to FC EKF Origin so GPS and VPS share identical (0, 0) / RTL."""
        if abs(lat_deg) <= 1e-6 and abs(lon_deg) <= 1e-6:
            return
        lat_f, lon_f = float(lat_deg), float(lon_deg)
        if self._has_fc_origin and self._home_lat_deg is not None and self._home_lon_deg is not None:
            if abs(lat_f - self._home_lat_deg) < 1e-8 and abs(lon_f - self._home_lon_deg) < 1e-8:
                return
        if self._anchor_initialized and self._home_lat_deg is not None and self._home_lon_deg is not None:
            # Shift stored offset cleanly so aligned world pose stays continuous while (0,0) snaps to FC origin
            shift = wgs84_delta_ned_m(self._home_lat_deg, self._home_lon_deg, lat_f, lon_f)
            self._anchor_offset_ne = self._anchor_offset_ne + shift
        self._home_lat_deg = lat_f
        self._home_lon_deg = lon_f
        self._has_fc_origin = True

    def bump_reset_counter(self) -> int:
        """Increment external-nav reset counter on VO tracking loss/recovery."""
        self._reset_counter = (self._reset_counter + 1) % 256
        return self._reset_counter

    def freeze_anchor(self) -> None:
        """Freeze anchor offset at the moment ExternalNav (VPS) becomes active."""
        if self._anchor_initialized:
            self._anchor_frozen = True

    def unfreeze_anchor(self) -> None:
        """Allow anchor pre-staging again while operating on Set 1 (GPS)."""
        self._anchor_frozen = False

    def align(
        self,
        vo_raw_pos_ned: np.ndarray,
        height_m: float,
        gps_raw_lat_deg: Optional[float] = None,
        gps_raw_lon_deg: Optional[float] = None,
        gps_fix_type: int = 0,
        gps_eph_m: float = 99.0,
        vps_source_active: Optional[bool] = None,
        pos_growth_m: float = 0.0,
    ) -> AlignedPoseResult:
        """Align raw VO pose for Option A (vel-only) or Option B (raw-GPS anchor)."""
        raw_ne = np.asarray(vo_raw_pos_ned[:2], dtype=np.float64)
        h_val = float(height_m)

        if self.mode == "velocity_only":
            # Option A: Position un-fused (EK3_SRC2_POSXY=0); keep finite zero + huge cov
            return AlignedPoseResult(
                mode=self.mode,
                pos_ned_m=np.array([0.0, 0.0, -h_val], dtype=np.float64),
                anchor_offset_ne_m=np.zeros(2, dtype=np.float64),
                anchor_frozen=True,
                pos_std_m=100.0,
                reset_counter=self._reset_counter,
            )

        # Option B: raw GPS anchor ONLY (never EKF LOCAL_POSITION_NED!)
        if vps_source_active is True:
            self.freeze_anchor()
        elif vps_source_active is False:
            self.unfreeze_anchor()

        has_gps = (
            gps_fix_type >= 3
            and gps_raw_lat_deg is not None
            and gps_raw_lon_deg is not None
            and abs(float(gps_raw_lat_deg)) > 1e-6
            and abs(float(gps_raw_lon_deg)) > 1e-6
            and gps_eph_m <= 5.0
        )

        if has_gps and not self._anchor_frozen:
            assert gps_raw_lat_deg is not None and gps_raw_lon_deg is not None
            if self._home_lat_deg is None or self._home_lon_deg is None:
                self.set_home_origin(float(gps_raw_lat_deg), float(gps_raw_lon_deg))
            assert self._home_lat_deg is not None and self._home_lon_deg is not None
            gps_ne = wgs84_delta_ned_m(
                float(gps_raw_lat_deg),
                float(gps_raw_lon_deg),
                self._home_lat_deg,
                self._home_lon_deg,
            )
            target_off = gps_ne - raw_ne
            if not self._anchor_initialized:
                self._anchor_offset_ne = target_off
                self._anchor_initialized = True
            else:
                # Smooth & step-clamp anchor updates while unfrozen to eliminate 10 Hz GPS step jumps in VISP
                delta = 0.06 * (target_off - self._anchor_offset_ne)
                d_norm = float(np.linalg.norm(delta))
                if d_norm > 0.08:
                    delta = delta * (0.08 / d_norm)
                self._anchor_offset_ne = self._anchor_offset_ne + delta
            # When switch state is unknown (None, no RC specs configured yet),
            # freeze automatically once raw GPS anchor is locked so it never drifts or loops!
            if vps_source_active is None:
                self._anchor_frozen = True

        aligned_ne = raw_ne + self._anchor_offset_ne
        if self._anchor_initialized:
            pos_std = float(math.hypot(0.55, max(0.0, float(pos_growth_m))))
        else:
            pos_std = 50.0
        return AlignedPoseResult(
            mode=self.mode,
            pos_ned_m=np.array([float(aligned_ne[0]), float(aligned_ne[1]), -h_val], dtype=np.float64),
            anchor_offset_ne_m=self._anchor_offset_ne.copy(),
            anchor_frozen=self._anchor_frozen,
            pos_std_m=pos_std,
            reset_counter=self._reset_counter,
        )


@dataclass(frozen=True)
class EKFLocalAlignmentResult:
    """EKF-local frame-aligned pose, stability, drift, and uncertainty metadata."""

    pos_ned_m: np.ndarray
    offset_ne_m: np.ndarray
    offset_frozen: bool
    aligned: bool
    reason: str
    offset_span_2s_m: float
    pos_std_m: float
    vps_drift_m: float
    drift_warn: bool
    reset_counter: int
    reset_bumped: bool


class EKFLocalAligner:
    """Aligns raw vision position to the FC EKF local frame (LOCAL_POSITION_NED).

    - Tracks `offset = EKF_local_ne - raw_vo_ne` ONLY while Source Set 1 (GPS) is
      active and both EKF position and VO tracking are valid.
    - Uses fast low-pass tracking right after returning from VPS to GPS, then a
      steady 1-2 s low-pass time constant.
    - Freezes `offset` immediately on Source Set 3 (VPS) — never feeding EKF
      position back into offset while VPS is active — and accumulates `vps_drift_m`
      and uncertainty with distance travelled since freeze.
    - Increments `reset_counter` ONLY when `offset` changes by more than
      `reset_step_thresh_m` (not for continuous slow tracking).
    """

    def __init__(
        self,
        fast_tau_s: float = 0.35,
        normal_tau_s: float = 1.5,
        fast_window_s: float = 2.5,
        reset_step_thresh_m: float = 0.50,
        ready_max_delta_m: float = 0.30,
        ready_window_s: float = 2.0,
        drift_floor_m: float = 0.45,
        drift_growth_pct: float = 0.03,
        drift_warn_m: float = 3.0,
    ) -> None:
        self.fast_tau_s = float(max(0.05, fast_tau_s))
        self.normal_tau_s = float(max(0.5, normal_tau_s))
        self.fast_window_s = float(max(0.5, fast_window_s))
        self.reset_step_thresh_m = float(max(0.05, reset_step_thresh_m))
        self.ready_max_delta_m = float(max(0.05, ready_max_delta_m))
        self.ready_window_s = float(max(0.5, ready_window_s))
        self.drift_floor_m = float(max(0.10, drift_floor_m))
        self.drift_growth_pct = float(max(0.0, drift_growth_pct))
        self.drift_warn_m = float(max(0.5, drift_warn_m))

        self._offset_ne = np.zeros(2, dtype=np.float64)
        self._initialized = False
        self._frozen = False
        self._was_aligned_at_freeze = False
        self._was_aligned_set1 = False
        self._reset_counter = 0
        self._last_reset_ref_offset = np.zeros(2, dtype=np.float64)
        self._last_t_s: float = -1e9
        self._last_src_set: int = 0
        self._fast_until_s: float = -1e9
        self._fast_recovery_bumped: bool = False
        self._offset_hist: Deque[Tuple[float, float, float]] = deque(maxlen=150)

        self._prev_raw_ne: Optional[np.ndarray] = None
        self._drift_ema_ne: Optional[np.ndarray] = None
        self._vps_drift_m: float = 0.0
        self._pos_growth_base_m: float = 0.0
        self._last_aligned_ne = np.zeros(2, dtype=np.float64)

    @property
    def reset_counter(self) -> int:
        return self._reset_counter

    @property
    def offset_ne(self) -> np.ndarray:
        return self._offset_ne.copy()

    @property
    def offset_frozen(self) -> bool:
        return self._frozen

    @property
    def vps_drift_m(self) -> float:
        return self._vps_drift_m

    def bump_reset_counter(self) -> int:
        self._reset_counter = (self._reset_counter + 1) % 256
        self._last_reset_ref_offset = self._offset_ne.copy()
        return self._reset_counter

    def reseed_on_estimator_switch(
        self,
        now_s: float,
        vo_raw_pos_ned: np.ndarray,
        ekf_local_ne: Optional[Tuple[float, float]],
        ekf_local_valid: bool,
    ) -> None:
        """Re-center alignment offset instantaneously when switching estimators on GPS set so VISP stays continuous."""
        raw_ne = np.asarray(vo_raw_pos_ned[:2], dtype=np.float64)
        if not np.all(np.isfinite(raw_ne)) or self._frozen:
            return
        if ekf_local_valid and ekf_local_ne is not None:
            ekf_ne = np.array([float(ekf_local_ne[0]), float(ekf_local_ne[1])], dtype=np.float64)
            if np.all(np.isfinite(ekf_ne)):
                self._offset_ne = ekf_ne - raw_ne
                self._initialized = True
                self._last_reset_ref_offset = self._offset_ne.copy()
                self._offset_hist.clear()
                self._offset_hist.append((float(now_s), float(self._offset_ne[0]), float(self._offset_ne[1])))
                self._prev_raw_ne = raw_ne.copy()
                self._last_aligned_ne = ekf_ne.copy()

    def align(
        self,
        now_s: float,
        vo_raw_pos_ned: np.ndarray,
        height_m: float,
        ekf_local_ne: Optional[Tuple[float, float]],
        ekf_local_valid: bool,
        vo_healthy: bool,
        source_set: int,
        yaw_jump_active: bool = False,
        pos_growth_m: float = 0.0,
    ) -> EKFLocalAlignmentResult:
        t_s = float(now_s)
        dt = float(np.clip(t_s - self._last_t_s, 1e-3, 0.25)) if self._last_t_s > -1e8 else 0.033
        self._last_t_s = t_s
        raw_ne = np.asarray(vo_raw_pos_ned[:2], dtype=np.float64)
        h_val = float(height_m)

        # Fallback safely if inputs contain non-finite numbers
        if not np.all(np.isfinite(raw_ne)) or not math.isfinite(h_val):
            return EKFLocalAlignmentResult(
                pos_ned_m=np.array([float(self._last_aligned_ne[0]), float(self._last_aligned_ne[1]), -max(0.0, h_val if math.isfinite(h_val) else 0.0)], dtype=np.float64),
                offset_ne_m=self._offset_ne.copy(),
                offset_frozen=True,
                aligned=False,
                reason="RAW_NON_FINITE",
                offset_span_2s_m=99.0,
                pos_std_m=20.0,
                vps_drift_m=self._vps_drift_m,
                drift_warn=False,
                reset_counter=self._reset_counter,
                reset_bumped=False,
            )

        reset_bumped = False
        src = int(source_set)
        ekf_ok = (
            bool(ekf_local_valid)
            and ekf_local_ne is not None
            and math.isfinite(float(ekf_local_ne[0]))
            and math.isfinite(float(ekf_local_ne[1]))
        )

        # Source transitions:
        # - On transition INTO Set 1 (from Set 3 / Set 2 / Unknown): unfreeze + start fast recovery window
        if src == 1 and self._last_src_set in (2, 3):
            self._fast_until_s = t_s + self.fast_window_s
            self._fast_recovery_bumped = False
            self._frozen = False
            self._vps_drift_m = 0.0
        elif src == 3 and self._last_src_set != 3:
            # Entering VPS set -> FREEZE immediately (snap drift & growth baselines)
            self._frozen = True
            self._vps_drift_m = 0.0
            self._pos_growth_base_m = max(0.0, float(pos_growth_m))
            self._prev_raw_ne = raw_ne.copy()
            self._drift_ema_ne = raw_ne.copy()

        # Update offset ONLY on Set 1 (GPS), when both EKF local pos and VO are healthy and no yaw jump
        if src == 1:
            self._frozen = False
            self._vps_drift_m = 0.0
            self._pos_growth_base_m = max(0.0, float(pos_growth_m))
            self._prev_raw_ne = raw_ne.copy()
            self._drift_ema_ne = raw_ne.copy()
            if ekf_ok and vo_healthy and not yaw_jump_active:
                assert ekf_local_ne is not None
                target_off = np.array([float(ekf_local_ne[0]) - float(raw_ne[0]), float(ekf_local_ne[1]) - float(raw_ne[1])], dtype=np.float64)
                if not self._initialized:
                    self._offset_ne = target_off.copy()
                    self._initialized = True
                    self._last_reset_ref_offset = target_off.copy()
                    self._fast_until_s = t_s + self.fast_window_s
                else:
                    tau = self.fast_tau_s if t_s <= self._fast_until_s else self.normal_tau_s
                    alpha = dt / (tau + dt)
                    step_ne = alpha * (target_off - self._offset_ne)
                    self._offset_ne = self._offset_ne + step_ne
                    step_m = float(np.linalg.norm(step_ne))
                    cum_m = float(np.linalg.norm(self._offset_ne - self._last_reset_ref_offset))
                    in_fast = t_s <= self._fast_until_s
                    if (in_fast and (step_m > self.reset_step_thresh_m or cum_m > self.reset_step_thresh_m) and not self._fast_recovery_bumped) or (
                        not in_fast and step_m > self.reset_step_thresh_m
                    ):
                        self.bump_reset_counter()
                        reset_bumped = True
                        if in_fast:
                            self._fast_recovery_bumped = True
                    elif not in_fast:
                        # Advance reference silently only during steady Set 1 tracking (preserve cumulative delta in fast recovery)
                        self._last_reset_ref_offset = self._offset_ne.copy()
                self._offset_hist.append((t_s, float(self._offset_ne[0]), float(self._offset_ne[1])))
        elif src == 3:
            # Strictly FROZEN on VPS set — never read EKF local pos into offset!
            self._frozen = True
            if self._prev_raw_ne is not None and vo_healthy and not yaw_jump_active:
                if self._drift_ema_ne is None:
                    self._drift_ema_ne = self._prev_raw_ne.copy()
                ema_alpha = dt / (0.35 + dt)
                new_ema = self._drift_ema_ne + ema_alpha * (raw_ne - self._drift_ema_ne)
                step_m = float(np.linalg.norm(new_ema - self._drift_ema_ne))
                self._drift_ema_ne = new_ema
                max_phys_m = max(0.25, 15.0 * max(0.01, dt))
                if step_m >= 0.008:
                    self._vps_drift_m += min(step_m, max_phys_m)
            self._prev_raw_ne = raw_ne.copy()
        else:
            # Unknown or Set 2 (middle / no horizontal source): hold last offset, never update, never mark aligned
            self._frozen = True

        # Prune 2 s offset history and check stability
        while self._offset_hist and (t_s - self._offset_hist[0][0]) > self.ready_window_s:
            self._offset_hist.popleft()

        if len(self._offset_hist) >= 10:
            arr_h = np.asarray(self._offset_hist, dtype=np.float64)[:, 1:3]
            span_n = float(np.percentile(arr_h[:, 0], 95) - np.percentile(arr_h[:, 0], 5))
            span_e = float(np.percentile(arr_h[:, 1], 95) - np.percentile(arr_h[:, 1], 5))
            span_2s = float(math.hypot(span_n, span_e))
        elif len(self._offset_hist) >= 2:
            arr_h = np.asarray(self._offset_hist, dtype=np.float64)[:, 1:3]
            span_n = float(np.ptp(arr_h[:, 0]))
            span_e = float(np.ptp(arr_h[:, 1]))
            span_2s = float(math.hypot(span_n, span_e))
        else:
            span_2s = 99.0 if not self._initialized else 0.0

        # Alignment validity & reason string (with hysteresis in Set 1 so GPS noise never flickers READY)
        exit_max_delta_m = self.ready_max_delta_m * 1.40
        if src in (0, 2):
            aligned = False
            self._was_aligned_set1 = False
            reason = f"SRC_UNSAFE({src})"
        elif not self._initialized:
            aligned = False
            self._was_aligned_set1 = False
            reason = "OFF_UNINIT"
        elif yaw_jump_active:
            aligned = False
            self._was_aligned_set1 = False
            reason = "YAW_JUMP_SUPPRESS"
        elif src == 1:
            if not ekf_ok:
                aligned = False
                self._was_aligned_set1 = False
                reason = "FC_POS_INVALID"
            elif not vo_healthy:
                aligned = False
                self._was_aligned_set1 = False
                reason = "VO_UNHEALTHY"
            elif len(self._offset_hist) < 3 or (self._offset_hist[-1][0] - self._offset_hist[0][0]) < min(0.8, 0.4 * self.ready_window_s):
                aligned = False
                self._was_aligned_set1 = False
                reason = f"WARMING({len(self._offset_hist)})"
            elif span_2s > (exit_max_delta_m if self._was_aligned_set1 else self.ready_max_delta_m):
                lim = exit_max_delta_m if self._was_aligned_set1 else self.ready_max_delta_m
                aligned = False
                self._was_aligned_set1 = False
                span_txt = f"{span_2s:.3f}" if f"{span_2s:.2f}" == f"{lim:.2f}" else f"{span_2s:.2f}"
                reason = f"OFF_SHIFT={span_txt}>{lim:.2f}m"
            else:
                aligned = True
                self._was_aligned_set1 = True
                reason = "ALIGNED"
            self._was_aligned_at_freeze = aligned
        else:
            # On Set 3 (VPS), remain aligned if we entered Set 3 aligned; otherwise stay NOT READY
            aligned = self._was_aligned_at_freeze
            reason = "ALIGNED_VPS" if aligned else f"ENTERED_UNALIGNED(span={span_2s:.2f}m)"

        self._last_src_set = src

        aligned_ne = raw_ne + self._offset_ne
        self._last_aligned_ne = aligned_ne.copy()

        # Drift-aware uncertainty combined with ArduPilot EKF3 max(VISO_POS_M_NSE, cov)
        if not self._initialized or src in (0, 2):
            pos_std = 25.0
        elif src == 3:
            net_growth_m = max(0.0, float(pos_growth_m) - self._pos_growth_base_m)
            pos_std = float(math.hypot(self.drift_floor_m, self.drift_growth_pct * self._vps_drift_m + net_growth_m))
        else:
            # Set 1 (GPS active): frame offset continuously removes prior anchor handoff growth
            pos_std = float(math.hypot(self.drift_floor_m, min(2.0, 0.5 * span_2s)))

        drift_warn = bool(src == 3 and self._initialized and pos_std > self.drift_warn_m)

        return EKFLocalAlignmentResult(
            pos_ned_m=np.array([float(aligned_ne[0]), float(aligned_ne[1]), -h_val], dtype=np.float64),
            offset_ne_m=self._offset_ne.copy(),
            offset_frozen=self._frozen,
            aligned=aligned,
            reason=reason,
            offset_span_2s_m=span_2s,
            pos_std_m=pos_std,
            vps_drift_m=self._vps_drift_m,
            drift_warn=drift_warn,
            reset_counter=self._reset_counter,
            reset_bumped=reset_bumped,
        )

