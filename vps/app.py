"""Main Minimal VPS runtime coordinator (Milestone V5 integration)."""

from __future__ import annotations

from collections import deque
import json
import logging
import math
import os
from pathlib import Path
import time
from typing import Any, Deque, Dict, Optional

import numpy as np
from pymavlink import mavutil

from vps.camera.capture import CameraBackend, monotonic_ns
from vps.camera.mjpeg_server import LiveMjpegServer
from vps.camera.recorder import FlightVideoRecorder
from vps.camera.shm_ring import CaptureProcessWorker, SharedFrameReader
from vps.config import VPSConfig
from vps.health.gate import GateCode, GateDecision, HealthGate
from vps.health.monitor import (
    PiHealthSnapshot,
    PiIMUReader,
    SupervisorWatchdog,
    apply_core_affinity,
    sd_notify_ready,
    sd_notify_stopping,
    sd_notify_watchdog,
)
from vps.mavlink.bridge import MAVLink2Bridge
from vps.mavlink.diagnostics import NamedValueFloatScheduler
from vps.mavlink.frame_alignment import (
    AlignedPoseResult,
    EKFLocalAligner,
    EKFLocalAlignmentResult,
    FrameAligner,
)
from vps.vo.anchor_vio import AnchorRegistrationVIO, RolloutController
from vps.vo.loop_closure import AsyncLoopClosureRunner, LoopClosureResult
from vps.vo.tracker import VOEstimate, VisualOdometryEngine

logger = logging.getLogger("VPS.App")


class MinimalVPSApp:
    """Wires capture -> VO -> health gate -> frame alignment -> MAVLink 2 chokepoint."""

    def __init__(
        self,
        cfg: VPSConfig,
        camera_backend: Optional[CameraBackend] = None,
        use_multiprocess_capture: bool = True,
        pi_imu_reader: Optional[PiIMUReader] = None,
    ) -> None:
        self.cfg = cfg
        self.camera_backend = camera_backend
        self.use_multiprocess_capture = bool(use_multiprocess_capture and camera_backend is None)
        self._pi_imu_reader = pi_imu_reader

        self.vo = VisualOdometryEngine(cfg.camera, cfg.vo, cfg.height)
        self.anchor_vo: Optional[AnchorRegistrationVIO] = (
            AnchorRegistrationVIO(cfg.camera, cfg.vo, cfg.height)
            if getattr(cfg.vo, "enable_new_estimator", True)
            else None
        )
        self.rollout = RolloutController(
            allow_promote=bool(getattr(cfg.vo, "allow_new_estimator_promote", False)),
            min_reg_inliers=max(8, int(getattr(cfg.vo, "anchor_min_inliers", 25)) - 10),
        )
        self.aligner = FrameAligner(mode=cfg.mavlink.frame_alignment_mode)
        self.loop_closure: Optional[AsyncLoopClosureRunner] = (
            AsyncLoopClosureRunner(
                max_rate_hz=float(getattr(cfg.vo, "lc_worker_hz", 2.5)),
                slew_rate_mps=float(getattr(cfg.vo, "lc_slew_rate_mps", 0.30)),
                apply_correction=bool(getattr(cfg.vo, "loop_closure_apply", False)),
                use_subprocess=bool(getattr(cfg.vo, "lc_use_subprocess", True) and self.use_multiprocess_capture),
                max_keyframes=int(getattr(cfg.vo, "lc_max_keyframes", 500)),
                max_orb_features=int(getattr(cfg.vo, "lc_max_orb_features", 300)),
                min_inliers=int(getattr(cfg.vo, "lc_min_inliers", 40)),
                min_inlier_ratio=float(getattr(cfg.vo, "lc_min_inlier_ratio", 0.50)),
                patch_size=200,
                use_clahe=True,
                mask_tl_w_frac=float(getattr(cfg.vo, "mask_tl_w_frac", 0.0)),
                mask_tl_h_frac=float(getattr(cfg.vo, "mask_tl_h_frac", 0.0)),
            )
            if getattr(cfg.vo, "enable_loop_closure", True)
            else None
        )
        self._lc_corr_ne: np.ndarray = np.zeros(2, dtype=np.float64)
        self._last_lc_res: Optional[LoopClosureResult] = None
        self._vel_lag_hist: Deque[Tuple[float, float, float, float, float]] = deque(maxlen=90)
        self._est_vel_lag_ms: float = 0.0
        self.ekf_aligner = EKFLocalAligner(
            fast_tau_s=cfg.mavlink.align_fast_tau_s,
            normal_tau_s=cfg.mavlink.align_normal_tau_s,
            fast_window_s=cfg.mavlink.align_fast_window_s,
            reset_step_thresh_m=cfg.mavlink.align_reset_step_m,
            ready_max_delta_m=cfg.mavlink.align_ready_max_delta_m,
            ready_window_s=cfg.mavlink.align_ready_window_s,
            drift_floor_m=cfg.mavlink.drift_floor_m,
            drift_growth_pct=cfg.mavlink.drift_growth_pct,
            drift_warn_m=cfg.mavlink.drift_warn_m,
        )
        self.bridge = MAVLink2Bridge(cfg.mavlink, cfg.height, cfg.safety)
        self.watchdog = SupervisorWatchdog(
            max_cpu_temp_c=cfg.safety.max_cpu_temp_c,
            max_frame_gap_s=cfg.safety.max_frame_gap_s,
            max_imu_age_s=cfg.safety.max_imu_age_s,
            stop_on_throttle_flags=cfg.safety.stop_on_throttle_flags,
            active_throttle_mask=cfg.safety.active_throttle_mask,
        )
        min_ready_tx_hz = min(float(cfg.pipeline.target_vo_hz), float(cfg.mavlink.output_rate_hz)) * 0.80
        self.gate = HealthGate(
            watchdog=self.watchdog,
            min_confidence=cfg.safety.min_confidence_to_send,
            min_ready_tx_hz=min_ready_tx_hz,
        )
        self.diag_scheduler = NamedValueFloatScheduler(max_rate_hz=cfg.mavlink.named_float_rate_hz)

        self._capture_worker: Optional[CaptureProcessWorker] = None
        self._shm_reader: Optional[SharedFrameReader] = None
        self._mjpeg_server: Optional[LiveMjpegServer] = None
        self._flight_recorder: Optional[FlightVideoRecorder] = None
        self._recording_runtime_enabled: bool = False
        self._running = False
        self._last_hb_s = -1e9
        self._last_health_poll_s = -1e9
        self._last_timesync_s = -1e9
        self._last_log_s = -1e9
        self._steps_since_log = 0
        self._last_pi_snap: Optional[PiHealthSnapshot] = None
        self.odom_sent_count = 0
        self._odom_tx_times: Deque[float] = deque(maxlen=60)
        self._last_nav_send_ok: bool = True
        self._bench_armed_aborted = False
        self._last_gate_code: Optional[int] = None
        self._last_gate_reason: str = "INIT"
        self._last_seq: int = 0
        self._last_reset_reason: str = ""
        self._run_started: bool = False
        self._bench_announced: bool = False
        self._boot_announced: bool = False
        self.boot_count: int = 1
        self.startup_reason: str = "first_boot"
        self._fault_reason: str = "running"
        self._alive_counter: int = 0
        self._camera_stall_timeout_s: float = 0.50
        self._last_hist_throttle_flags: int = 0
        self._last_sd_watchdog_s: float = -1e9
        self._synth_t0_s: Optional[float] = None
        self._synth_pos_ned: np.ndarray = np.zeros(3, dtype=np.float64)
        self._cam_dts_ms: Deque[float] = deque(maxlen=60)
        self._prev_cam_ns: Optional[int] = None
        self._cam_jitter_ms: float = 0.0
        self._low_gyro_warned: bool = False
        self._low_lpn_warned: bool = False
        self._last_yaw_jump_count: int = 0
        self._was_yaw_suppressed: bool = False
        self._last_src_disagree_log_s: float = -1e9
        self._last_set2_warn_s: float = -1e9
        self._last_drift_warn_s: float = -1e9
        self._last_mag_warn_s: float = -1e9
        self._hdg_err_ema_deg: float = 0.0
        self._hdg_err_n: int = 0
        self._last_hdg_warn_s: float = -1e9
        self._last_safe_ekf_pose: Optional[EKFLocalAlignmentResult] = None
        self._last_safe_vel_body_mps: np.ndarray = np.zeros(3, dtype=np.float64)
        self._last_safe_vel_t_s: float = -1e9
        self._last_ekf_align_res: Optional[EKFLocalAlignmentResult] = None

    def _hold_vel_body(self, now_s: float) -> np.ndarray:
        """Gently decay last valid BODY_FRD velocity during hold packets (avoids fake 0 m/s braking when VISO_QUAL_MIN=-1)."""
        if self._last_safe_vel_t_s <= -1e8:
            return np.zeros(3, dtype=np.float64)
        dt_hold = max(0.0, float(now_s) - self._last_safe_vel_t_s)
        if dt_hold > 10.0:
            return np.zeros(3, dtype=np.float64)
        return self._last_safe_vel_body_mps * math.exp(-dt_hold / 1.5)

    def _lifecycle_path(self) -> Path:
        return Path(self.cfg.pipeline.log_dir) / "vps_lifecycle.json"

    @staticmethod
    def _read_lifecycle_json(lp: Path) -> dict[str, Any]:
        if not lp.is_file():
            return {}
        try:
            raw = lp.read_text(encoding="utf-8").strip()
            if not raw:
                return {}
            data = json.loads(raw)
            return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError, ValueError):
            return {}

    def _record_lifecycle_start(self) -> None:
        lp = self._lifecycle_path()
        try:
            lp.parent.mkdir(parents=True, exist_ok=True)
            boot_count = 1
            startup_reason = "first_boot"
            prev = self._read_lifecycle_json(lp)
            if prev:
                prev_boot = int(prev.get("boot_count", int(prev.get("restart_count", 0)) + 1))
                boot_count = prev_boot + 1
                if not prev.get("clean_shutdown", True):
                    prev_fault = str(prev.get("fault_reason", "")).strip()
                    if prev_fault in ("", "running", "clean"):
                        startup_reason = "watchdog"
                    else:
                        startup_reason = prev_fault
                    logger.warning(
                        "PROCESS RESTART DETECTED (boot=#%d reason=%s, prev_pid=%s prev_seq=%s prev_txn=%s prev_gate=%s (%s) prev_reset=%s)",
                        boot_count,
                        startup_reason,
                        prev.get("pid"),
                        prev.get("last_seq"),
                        prev.get("last_txn"),
                        prev.get("last_gate"),
                        prev.get("last_gate_reason"),
                        prev.get("last_reset_reason"),
                    )
                else:
                    startup_reason = "clean"
                    logger.info(
                        "Process start (boot=#%d after clean shutdown, prev_txn=%s)",
                        boot_count,
                        prev.get("last_txn"),
                    )
            self.boot_count = boot_count
            self.startup_reason = startup_reason
            self._fault_reason = "running"
            state = {
                "pid": os.getpid(),
                "boot_count": boot_count,
                "restart_count": boot_count - 1,
                "startup_reason": startup_reason,
                "fault_reason": "running",
                "clean_shutdown": False,
                "start_wall_s": round(time.time(), 2),
                "last_seq": 0,
                "last_txn": 0,
                "last_gate": -1,
                "last_gate_reason": "STARTUP",
                "last_reset_reason": "",
            }
            lp.write_text(json.dumps(state, indent=2), encoding="utf-8")
        except Exception as exc:
            logger.warning("Failed to record lifecycle start: %s", exc)

    def _record_fault_reason(self, reason: str) -> None:
        self._fault_reason = str(reason)
        self._record_lifecycle_update(clean_shutdown=False)

    def _record_lifecycle_update(self, clean_shutdown: bool = False) -> None:
        if not self._run_started:
            return
        lp = self._lifecycle_path()
        try:
            lp.parent.mkdir(parents=True, exist_ok=True)
            prev = self._read_lifecycle_json(lp)
            fault_val = "clean" if clean_shutdown else self._fault_reason
            prev.update(
                {
                    "pid": os.getpid(),
                    "boot_count": int(self.boot_count),
                    "restart_count": max(0, int(self.boot_count) - 1),
                    "startup_reason": str(self.startup_reason),
                    "fault_reason": fault_val,
                    "clean_shutdown": bool(clean_shutdown),
                    "updated_wall_s": round(time.time(), 2),
                    "last_seq": int(self._last_seq),
                    "last_txn": int(self.odom_sent_count),
                    "last_gate": int(self._last_gate_code) if self._last_gate_code is not None else -1,
                    "last_gate_reason": str(self._last_gate_reason),
                    "last_reset_reason": str(self._last_reset_reason),
                }
            )
            lp.write_text(json.dumps(prev, indent=2), encoding="utf-8")
        except Exception:
            pass

    def current_nav_tx_hz(self, now_s: float) -> float:
        """Return actual measured rate (Hz) of transmitted ODOMETRY/VISION_* messages."""
        if not self._odom_tx_times or (float(now_s) - self._odom_tx_times[-1]) > 1.5:
            return 0.0
        if len(self._odom_tx_times) < 2:
            return 0.0
        dt = self._odom_tx_times[-1] - self._odom_tx_times[0]
        return float(len(self._odom_tx_times) - 1) / dt if dt > 1e-4 else 0.0

    def _generate_synthetic_vo(
        self,
        now_s: float,
        height_m: Optional[float],
        att_rpy_rad: np.ndarray,
    ) -> VOEstimate:
        """Deterministic slow circular motion pattern for disarmed-only FC reception testing."""
        if self._synth_t0_s is None:
            self._synth_t0_s = float(now_s)
        dt_total = max(0.0, float(now_s) - self._synth_t0_s)
        h_val = float(height_m) if (height_m is not None and math.isfinite(float(height_m))) else 0.0
        h_ok = self.cfg.height.min_height_m <= h_val <= self.cfg.height.max_height_m
        # Slow smooth figure-circle: 0.25 m/s @ ~0.5 rad/s (0.5 m radius)
        omega = 0.5
        speed = 0.25
        vx_n = speed * math.cos(omega * dt_total)
        vy_e = speed * math.sin(omega * dt_total)
        radius = speed / omega
        pos_n = radius * math.sin(omega * dt_total)
        pos_e = radius * (1.0 - math.cos(omega * dt_total))
        self._synth_pos_ned = np.array([pos_n, pos_e, -h_val], dtype=np.float64)

        yaw = float(att_rpy_rad[2])
        cy, sy = math.cos(yaw), math.sin(yaw)
        vx_body = cy * vx_n + sy * vy_e
        vy_body = -sy * vx_n + cy * vy_e
        return VOEstimate(
            timestamp_s=float(now_s),
            dt_s=1.0 / max(1.0, float(self.cfg.pipeline.target_vo_hz)),
            valid=h_ok,
            height_valid=h_ok,
            height_m=h_val,
            vel_body_mps=np.array([vx_body, vy_body, 0.0], dtype=np.float64),
            vel_ned_mps=np.array([vx_n, vy_e, 0.0], dtype=np.float64),
            pos_ned_m=self._synth_pos_ned.copy(),
            num_features=120,
            num_inliers=115,
            inlier_ratio=115.0 / 120.0,
            median_flow_px=2.5,
            confidence=0.95 if h_ok else 0.0,
            keyframe_reset=False,
            status="SYNTHETIC_BENCH" if h_ok else "HEIGHT_OUT_OF_RANGE",
        )

    def step_once(
        self,
        y_plane: Optional[np.ndarray],
        capture_mono_ns: int,
        seq: int,
        pi_snapshot: Optional[PiHealthSnapshot] = None,
    ) -> tuple[VOEstimate, GateDecision]:
        """Execute one synchronous VO -> HealthGate -> MAVLink step (deterministic/testable)."""
        now_s = float(capture_mono_ns) * 1e-9
        self.watchdog.record_frame(now_s)

        # Heartbeat + TIMESYNC housekeeping at 1 Hz
        if (now_s - self._last_hb_s) >= 1.0:
            self.bridge.send_heartbeat()
            self._last_hb_s = now_s
        if (now_s - self._last_timesync_s) >= 1.0:
            self.bridge.send_timesync_ping()
            self._last_timesync_s = now_s

        sysid_note = self.bridge.pop_sysid_status_report()
        if sysid_note:
            self.bridge.send_statustext(sysid_note, severity=mavutil.mavlink.MAV_SEVERITY_INFO)

        ser_err = self.bridge.pop_serial_error_event()
        if ser_err:
            logger.error("MAVLink serial/write error observed: %s", ser_err)
            self._record_fault_reason("serial_error")

        if (
            not self._boot_announced
            and not self.cfg.safety.log_only
            and self.bridge.is_connected
        ):
            self._boot_announced = True
            sev_boot = (
                mavutil.mavlink.MAV_SEVERITY_WARNING
                if self.startup_reason not in ("first_boot", "clean")
                else mavutil.mavlink.MAV_SEVERITY_INFO
            )
            boot_msg = f"VPS BOOT #{self.boot_count}: {self.startup_reason}"[:50]
            self.bridge.send_statustext(boot_msg, severity=sev_boot)

        if pi_snapshot is None and (now_s - self._last_health_poll_s) >= 1.0:
            self._last_pi_snap = self.watchdog.refresh_pi_health(now_s=now_s)
            self._last_health_poll_s = now_s
        use_snap = pi_snapshot if pi_snapshot is not None else self._last_pi_snap
        if use_snap is not None and use_snap.throttled_flags is not None:
            hist_bits = int(use_snap.throttled_flags) & 0xFFFF0000
            if (use_snap.active_flags) or (hist_bits != self._last_hist_throttle_flags):
                self._last_hist_throttle_flags = hist_bits
                logger.warning(
                    "Pi throttle/power flags=0x%x active=%s since_boot=%s",
                    int(use_snap.throttled_flags),
                    use_snap.active_flags,
                    use_snap.historical_flags,
                )

        fc_send_enabled = bool(self.cfg.safety.enable_fc_send and not self.cfg.safety.log_only)
        fc_status = self.bridge.telemetry.get_fc_status()
        bench_fake_h = self.cfg.safety.bench_fake_height_m
        synth_odom = bool(self.cfg.safety.synthetic_odom)
        bench_requested = (bench_fake_h is not None) or synth_odom
        bench_armed_lockout = False
        bench_h_active = False
        if bench_requested:
            if fc_status.get("is_armed", False):
                bench_armed_lockout = True
                if not self._bench_armed_aborted:
                    self._bench_armed_aborted = True
                    logger.error(
                        "BENCH MODE SAFETY LOCKOUT: FC became ARMED (bench_height=%s, synthetic_odom=%s)! Stopping immediately.",
                        bench_fake_h,
                        synth_odom,
                    )
                self._running = False
            elif fc_status.get("heartbeat_seen", False):
                if bench_fake_h is not None:
                    bench_h_active = True
                if not self._bench_announced:
                    self._bench_announced = True
                    b_msg = f"VPS BENCH: h={bench_fake_h} synth={synth_odom} DISARMED"
                    logger.warning("%s", b_msg)
                    self.bridge.send_statustext(b_msg, severity=mavutil.mavlink.MAV_SEVERITY_NOTICE)

        if self._prev_cam_ns is not None and capture_mono_ns > self._prev_cam_ns:
            dt_cam_ms = (capture_mono_ns - self._prev_cam_ns) * 1e-6
            if 2.0 <= dt_cam_ms <= 500.0:
                self._cam_dts_ms.append(float(dt_cam_ms))
                if len(self._cam_dts_ms) >= 5:
                    arr_dt = np.asarray(self._cam_dts_ms, dtype=np.float64)
                    med_dt = float(np.median(arr_dt))
                    self._cam_jitter_ms = float(np.sqrt(np.mean((arr_dt - med_dt) ** 2)))
        self._prev_cam_ns = int(capture_mono_ns)

        stream_st = self.bridge.telemetry.get_stream_status(
            now_s=now_s,
            max_imu_age_s=self.cfg.safety.max_imu_age_s,
            max_height_age_s=self.cfg.height.max_height_age_s,
        )
        lpn_xy, lpn_valid, lpn_hz = self.bridge.telemetry.get_local_position_ned(
            now_s=now_s,
            max_age_s=self.cfg.safety.max_imu_age_s,
        )
        src_st = self.bridge.telemetry.get_source_set_status(
            now_s=now_s,
            channel=self.cfg.mavlink.rc_ekf_switch_channel,
            set1_max_pwm=self.cfg.mavlink.rc_set1_max_pwm,
            set3_min_pwm=self.cfg.mavlink.rc_set3_min_pwm,
            debounce_s=self.cfg.mavlink.source_debounce_s,
        )
        yaw_supp, yaw_jumps, yaw_reason = self.bridge.telemetry.get_yaw_jump_status(now_s=now_s)
        if lpn_hz > 0.2 and lpn_hz < 5.0 and not self._low_lpn_warned:
            self._low_lpn_warned = True
            logger.warning(
                "FC LOCAL_POSITION_NED stream rate is %.1f Hz (< 5 Hz); enable SRx_POSITION on Pi's MAVLink port",
                lpn_hz,
            )
        if src_st.get("log_disagree") and (now_s - self._last_src_disagree_log_s) >= 5.0:
            self._last_src_disagree_log_s = now_s
            logger.warning(
                "Source set disagreement: STATUSTEXT=%d vs RC=%d (pwm=%s) -> trusting STATUSTEXT",
                int(src_st["st_set"]),
                int(src_st["rc_set"]),
                src_st["rc_pwm"],
            )
        if int(src_st["active_set"]) == 2 and (now_s - self._last_set2_warn_s) >= 5.0:
            self._last_set2_warn_s = now_s
            logger.warning("EKF Source Set 2 (middle switch / no horizontal source) detected — unsafe for VPS")
            if self.bridge.is_connected and not self.cfg.safety.log_only:
                self.bridge.send_statustext("VPS: UNSAFE MID SWITCH SET2", severity=mavutil.mavlink.MAV_SEVERITY_WARNING)
        if yaw_jumps > self._last_yaw_jump_count:
            self._last_yaw_jump_count = yaw_jumps
            if self.anchor_vo is not None:
                self.anchor_vo.notify_yaw_jump()
            self.aligner.bump_reset_counter()
            self.ekf_aligner.bump_reset_counter()
            logger.warning(
                "FC yaw jump #%d detected (%s); suppressing VO velocity/position updates briefly",
                yaw_jumps,
                yaw_reason,
            )
            if self.bridge.is_connected and not self.cfg.safety.log_only:
                self.bridge.send_statustext("VPS: YAW JUMP! HOLD/GPS", severity=mavutil.mavlink.MAV_SEVERITY_WARNING)

        mag_st = self.bridge.telemetry.get_mag_status(now_s)
        if mag_st["interf_active"] and bool(fc_status.get("is_armed", False)) and (now_s - self._last_mag_warn_s) >= 15.0:
            self._last_mag_warn_s = now_s
            logger.warning(
                "Compass magnetic interference detected (%+.1f%% vs ground %.0f -> %.0f mGa); set COMPASS_MOTCT=2 and run CompassMot",
                float(mag_st["pct_change"]),
                float(mag_st["gnd_norm"]),
                float(mag_st["cur_norm"]),
            )
            if self.bridge.is_connected and not self.cfg.safety.log_only:
                self.bridge.send_statustext(
                    f"VPS: MAG INTERF {float(mag_st['pct_change']):+.0f}% DO COMPASSMOT"[:50],
                    severity=mavutil.mavlink.MAV_SEVERITY_WARNING,
                )

        gyro_hz_val = float(stream_st.get("gyro_hz", 0.0))
        if gyro_hz_val > 1.0 and gyro_hz_val < 180.0 and not self._low_gyro_warned:
            self._low_gyro_warned = True
            logger.warning(
                "FC IMU gyro stream rate is %.1f Hz (< 180 Hz); configure >= 200 Hz IMU stream on FC port for tight rotation compensation",
                gyro_hz_val,
            )
        has_att = bool(stream_st["has_att"])
        has_gyro = bool(stream_st["has_gyro"])
        has_height = True if bench_h_active else bool(stream_st["has_height"])
        telem_too_old = (
            (has_att and stream_st["att_age_s"] > self.cfg.safety.max_imu_age_s)
            or (has_gyro and stream_st["gyro_age_s"] > self.cfg.safety.max_imu_age_s)
            or (not bench_h_active and has_height and stream_st["height_age_s"] > self.cfg.height.max_height_age_s)
        )

        unrestricted = bool(self.cfg.safety.unrestricted_fc_send)
        t_off_s = float(self.vo.time_offset_s)
        att = self.bridge.telemetry.integrate_attitude(
            now_s,
            max_gap_s=self.cfg.safety.max_imu_age_s,
            time_offset_s=t_off_s,
        )
        gyro_vec = self.bridge.telemetry.interpolate_gyro(now_s + t_off_s, max_gap_s=self.cfg.safety.max_imu_age_s)
        if self._pi_imu_reader is not None:
            pi_imu = self._pi_imu_reader.read_sample(now_s)
            if pi_imu is not None:
                gyro_vec = np.asarray(pi_imu.gyro_rad_s, dtype=np.float64)
        att_eff = att if att is not None else (np.zeros(3, dtype=np.float64) if unrestricted else None)
        h_fc = float(bench_fake_h) if bench_h_active else self.bridge.telemetry.get_height(now_s)
        if att is not None and has_gyro and has_height and not telem_too_old:
            self.watchdog.record_fc_telemetry(now_s)

        vo_res: Optional[VOEstimate] = None
        new_res: Optional[VOEstimate] = None
        if not bench_armed_lockout:
            if synth_odom and fc_status.get("heartbeat_seen", False) and not fc_status.get("is_armed", False):
                if att_eff is not None:
                    vo_res = self._generate_synthetic_vo(now_s=now_s, height_m=h_fc, att_rpy_rad=att_eff)
            elif att_eff is not None and y_plane is not None:
                legacy_res = self.vo.process_frame(
                    y_plane=y_plane,
                    timestamp_s=now_s,
                    height_m=h_fc,
                    attitude_rpy_rad=att_eff,
                    gyro_rad_s=gyro_vec,
                    ignore_height_bounds=unrestricted,
                )
                if self.anchor_vo is not None:
                    new_res = self.anchor_vo.process_frame(
                        y_plane=y_plane,
                        timestamp_s=now_s,
                        height_m=h_fc,
                        attitude_rpy_rad=att_eff,
                        gyro_rad_s=gyro_vec,
                        ignore_height_bounds=unrestricted,
                    )
                roll_dec = self.rollout.select(
                    legacy_res,
                    new_res,
                    lock_active=bool(int(src_st["active_set"]) == 3),
                )
                vo_res = roll_dec.selected_est
                if roll_dec.bump_reset_counter:
                    self.aligner.bump_reset_counter()
                    self.ekf_aligner.bump_reset_counter()
                    if bool(getattr(self.cfg.mavlink, "use_new_frame_alignment", False)) and vo_res is not None and int(src_st["active_set"]) != 3:
                        self.ekf_aligner.reseed_on_estimator_switch(
                            now_s=now_s,
                            vo_raw_pos_ned=vo_res.pos_ned_m,
                            ekf_local_ne=lpn_xy,
                            ekf_local_valid=lpn_valid,
                        )
                if roll_dec.event_reason:
                    logger.warning("Rollout switch: %s", roll_dec.event_reason)
                    self.bridge.send_statustext(f"VPS: {roll_dec.event_reason}"[:50], severity=mavutil.mavlink.MAV_SEVERITY_NOTICE)
                if vo_res is not None and vo_res.keyframe_reset:
                    self._last_reset_reason = f"seq={seq} status={vo_res.status} inl={vo_res.num_inliers}/{vo_res.num_features}"
                    logger.info("VO Keyframe reset: %s", self._last_reset_reason)

        use_new_align = bool(getattr(self.cfg.mavlink, "use_new_frame_alignment", False))
        # On exit from yaw-jump suppression, refresh anchor + reset_counter so ODOMETRY resumes without silent teleports
        if self._was_yaw_suppressed and not yaw_supp:
            if self.anchor_vo is not None:
                self.anchor_vo.notify_yaw_jump()
            self.aligner.bump_reset_counter()
            self.ekf_aligner.bump_reset_counter()
            if use_new_align and vo_res is not None and int(src_st["active_set"]) == 1:
                self.ekf_aligner.reseed_on_estimator_switch(
                    now_s=now_s,
                    vo_raw_pos_ned=vo_res.pos_ned_m,
                    ekf_local_ne=lpn_xy,
                    ekf_local_valid=lpn_valid,
                )
        self._was_yaw_suppressed = bool(yaw_supp)
        # Reset accumulated anchor handoff uncertainty while Set 1 GPS is actively aligning EKF local frame
        if use_new_align and self.anchor_vo is not None and int(src_st["active_set"]) == 1 and lpn_valid and not yaw_supp:
            self.anchor_vo.reset_drift_growth()
        # Always align the SELECTED estimator position so ODOMETRY pos and vel share the same source
        raw_pos_for_ekf = vo_res.pos_ned_m if vo_res is not None else self.vo._pos_ned
        ekf_res = self.ekf_aligner.align(
            now_s=now_s,
            vo_raw_pos_ned=raw_pos_for_ekf,
            height_m=float(vo_res.height_m) if vo_res is not None else (float(h_fc) if h_fc is not None else 0.0),
            ekf_local_ne=lpn_xy,
            ekf_local_valid=lpn_valid,
            vo_healthy=bool(vo_res is not None and vo_res.valid),
            source_set=int(src_st["active_set"]),
            yaw_jump_active=bool(yaw_supp),
            pos_growth_m=float(getattr(vo_res, "pos_growth_m", 0.0)) if vo_res is not None else 0.0,
        )
        if self.loop_closure is not None and y_plane is not None and att_eff is not None and vo_res is not None:
            active_f_eff = (
                float(self.anchor_vo._f_eff_px)
                if (self.rollout.active_name == "new" and self.anchor_vo is not None)
                else float(self.vo.intr.f_eff_px)
            )
            lc_corr, lc_res = self.loop_closure.step(
                y_plane=y_plane,
                t_s=now_s,
                pose_ne=ekf_res.pos_ned_m[:2],
                yaw_rad=float(att_eff[2]) + math.radians(float(self.cfg.camera.yaw_mount_offset_deg)),
                height_m=max(0.5, float(vo_res.height_m)),
                f_eff_px=active_f_eff,
                pos_std_m=float(ekf_res.pos_std_m),
                offset_ne=ekf_res.offset_ne_m,
                yaw_jump_active=bool(yaw_supp),
                drift_sigma_m=float(ekf_res.pos_std_m),
                can_apply=bool(int(src_st["active_set"]) == 3 and not yaw_supp),
            )
            self._lc_corr_ne = lc_corr
            self._last_lc_res = lc_res
            if float(np.linalg.norm(lc_corr)) > 1e-6:
                ekf_res = EKFLocalAlignmentResult(
                    pos_ned_m=np.array(
                        [
                            float(ekf_res.pos_ned_m[0] + lc_corr[0]),
                            float(ekf_res.pos_ned_m[1] + lc_corr[1]),
                            float(ekf_res.pos_ned_m[2]),
                        ],
                        dtype=np.float64,
                    ),
                    offset_ne_m=ekf_res.offset_ne_m + lc_corr,
                    offset_frozen=ekf_res.offset_frozen,
                    aligned=ekf_res.aligned,
                    reason=ekf_res.reason,
                    offset_span_2s_m=ekf_res.offset_span_2s_m,
                    pos_std_m=ekf_res.pos_std_m,
                    vps_drift_m=ekf_res.vps_drift_m,
                    drift_warn=ekf_res.drift_warn,
                    reset_counter=ekf_res.reset_counter,
                    reset_bumped=ekf_res.reset_bumped,
                )
        fc_vxy, fc_vxy_ok = self.bridge.telemetry.get_local_velocity_ned(now_s, max_age_s=0.5)
        if vo_res is not None and fc_vxy_ok and fc_vxy is not None:
            # Set 1 VO-vs-GPS heading-error monitor (detects compass bend before switching to Set 3)
            if int(src_st["active_set"]) == 1 and bool(vo_res.valid):
                fc_spd = math.hypot(float(fc_vxy[0]), float(fc_vxy[1]))
                vo_spd = math.hypot(float(vo_res.vel_ned_mps[0]), float(vo_res.vel_ned_mps[1]))
                if fc_spd >= 1.2 and vo_spd >= 0.8:
                    ang_fc = math.atan2(float(fc_vxy[1]), float(fc_vxy[0]))
                    ang_vo = math.atan2(float(vo_res.vel_ned_mps[1]), float(vo_res.vel_ned_mps[0]))
                    err_deg = math.degrees(math.atan2(math.sin(ang_vo - ang_fc), math.cos(ang_vo - ang_fc)))
                    if self._hdg_err_n == 0:
                        self._hdg_err_ema_deg = err_deg
                    else:
                        self._hdg_err_ema_deg = 0.88 * self._hdg_err_ema_deg + 0.12 * err_deg
                    self._hdg_err_n += 1
                    if (
                        self._hdg_err_n >= 8
                        and abs(self._hdg_err_ema_deg) >= 10.0
                        and (now_s - self._last_hdg_warn_s) >= 15.0
                    ):
                        self._last_hdg_warn_s = now_s
                        hdg_msg = f"VPS: HDG ERR {self._hdg_err_ema_deg:+.0f}deg (CHECK COMPASS)"[:50]
                        logger.warning("%s (samples=%d)", hdg_msg, self._hdg_err_n)
                        if self.bridge.is_connected and not self.cfg.safety.log_only:
                            self.bridge.send_statustext(hdg_msg, severity=mavutil.mavlink.MAV_SEVERITY_WARNING)
            self._vel_lag_hist.append(
                (now_s, float(vo_res.vel_ned_mps[0]), float(vo_res.vel_ned_mps[1]), float(fc_vxy[0]), float(fc_vxy[1]))
            )
            if len(self._vel_lag_hist) >= 30 and (seq % 10 == 0):
                arr_vl = np.asarray(self._vel_lag_hist, dtype=np.float64)
                fc_spds = np.hypot(arr_vl[:, 3], arr_vl[:, 4])
                if np.max(fc_spds) > 0.70 and np.std(arr_vl[:, 3]) > 0.35 and np.std(arr_vl[:, 1]) > 0.35:
                    dt_med = float(np.median(np.diff(arr_vl[:, 0])))
                    if 0.01 <= dt_med <= 0.10:
                        max_k = min(15, int(round(0.45 / dt_med)))
                        best_c, best_k = -1.0, 0
                        for k_sh in range(-max_k, max_k + 1):
                            if k_sh == 0:
                                va, fa = arr_vl[:, 1:3], arr_vl[:, 3:5]
                            elif k_sh > 0:
                                va, fa = arr_vl[k_sh:, 1:3], arr_vl[:-k_sh, 3:5]
                            else:
                                va, fa = arr_vl[:k_sh, 1:3], arr_vl[-k_sh:, 3:5]
                            if len(va) >= 12:
                                cn = float(np.corrcoef(va[:, 0], fa[:, 0])[0, 1]) if (np.std(va[:, 0]) > 0.15 and np.std(fa[:, 0]) > 0.15) else 0.0
                                ce = float(np.corrcoef(va[:, 1], fa[:, 1])[0, 1]) if (np.std(va[:, 1]) > 0.15 and np.std(fa[:, 1]) > 0.15) else 0.0
                                cm = 0.5 * ((cn if math.isfinite(cn) else 0.0) + (ce if math.isfinite(ce) else 0.0))
                                if cm > best_c:
                                    best_c, best_k = cm, k_sh
                        if best_c > 0.65:
                            lag_raw_ms = float(best_k * dt_med * 1000.0)
                            self._est_vel_lag_ms = 0.80 * self._est_vel_lag_ms + 0.20 * lag_raw_ms
        self._last_ekf_align_res = ekf_res
        if ekf_res.drift_warn and (now_s - self._last_drift_warn_s) >= 5.0:
            self._last_drift_warn_s = now_s
            drift_msg = f"VPS: DRIFT HIGH ({ekf_res.pos_std_m:.1f}m) RETURN GPS"[:50]
            logger.warning("%s (vps_drift=%.1fm)", drift_msg, ekf_res.vps_drift_m)
            if use_new_align and self.bridge.is_connected and not self.cfg.safety.log_only:
                self.bridge.send_statustext(drift_msg, severity=mavutil.mavlink.MAV_SEVERITY_WARNING)

        tx_hz_cur = self.current_nav_tx_hz(now_s)
        decision = self.gate.evaluate(
            vo_res=vo_res,
            now_s=now_s,
            pi_snapshot=use_snap,
            fc_send_enabled=fc_send_enabled,
            has_attitude=has_att,
            has_gyro=has_gyro,
            has_height=has_height,
            telem_too_old=telem_too_old,
            att_age_s=float(stream_st["att_age_s"]),
            gyro_age_s=float(stream_st["gyro_age_s"]),
            height_age_s=0.0 if bench_h_active else float(stream_st["height_age_s"]),
            max_imu_age_s=self.cfg.safety.max_imu_age_s,
            max_height_age_s=self.cfg.height.max_height_age_s,
            height_m=h_fc,
            min_height_m=self.cfg.height.min_height_m,
            max_height_m=self.cfg.height.max_height_m,
            bench_armed_lockout=bench_armed_lockout,
            tx_hz=tx_hz_cur,
            tx_count=self.odom_sent_count,
            last_send_ok=self._last_nav_send_ok,
            unrestricted=unrestricted,
            link_connected=self.bridge.is_connected,
            ekf_align_ok=ekf_res.aligned if use_new_align else None,
            ekf_align_reason=ekf_res.reason if use_new_align else "",
            fc_pos_valid=lpn_valid if use_new_align else None,
            source_set_safe=bool(src_st["is_safe_known"]) if use_new_align else None,
        )
        self._last_seq = int(seq)
        self._last_gate_code = int(decision.gate_code)
        self._last_gate_reason = str(decision.reason)
        if decision.bump_reset_counter:
            self.aligner.bump_reset_counter()
            self.ekf_aligner.bump_reset_counter()
        if decision.statustext_alert:
            sev = (
                mavutil.mavlink.MAV_SEVERITY_INFO
                if decision.vps_ready
                else mavutil.mavlink.MAV_SEVERITY_WARNING
            )
            self.bridge.send_statustext(decision.statustext_alert, severity=sev)

        gps_raw = self.bridge.telemetry.get_gps_raw()
        vps_active = self._detect_rc_vps_switch()
        aligned_legacy: Optional[AlignedPoseResult] = None

        tmav0 = time.perf_counter()
        if use_new_align:
            if decision.allow_send and att_eff is not None:
                if yaw_supp or vo_res is None:
                    # Zero-gap ODOMETRY continuity: decay last safe BODY_FRD velocity so VISO_QUAL_MIN=-1 never slams 0 m/s
                    hold_pose = self._last_safe_ekf_pose if self._last_safe_ekf_pose is not None else ekf_res
                    sent_ok = self.bridge.send_odometry(
                        capture_mono_ns=capture_mono_ns,
                        aligned_pose=hold_pose,
                        vel_body_mps=self._hold_vel_body(now_s),
                        attitude_rpy_rad=att_eff,
                        confidence=0.05,
                        vel_std_mps=5.0,
                        pos_std_m=max(20.0, float(ekf_res.pos_std_m)),
                        vel_time_mono_ns=capture_mono_ns,
                    )
                else:
                    vel_ts_s = float(getattr(vo_res, "vel_timestamp_s", 0.0))
                    vel_mono_ns = int(round(vel_ts_s * 1e9)) if vel_ts_s > 0.0 else capture_mono_ns
                    conf_tx = float(vo_res.confidence) if ekf_res.aligned else min(0.25, float(vo_res.confidence))
                    sent_ok = self.bridge.send_odometry(
                        capture_mono_ns=capture_mono_ns,
                        aligned_pose=ekf_res,
                        vel_body_mps=vo_res.vel_body_mps,
                        attitude_rpy_rad=att_eff,
                        confidence=conf_tx,
                        vel_std_mps=float(getattr(vo_res, "vel_std_mps", 0.15)),
                        pos_std_m=float(ekf_res.pos_std_m),
                        vel_time_mono_ns=vel_mono_ns,
                    )
                    if sent_ok and ekf_res.aligned:
                        self._last_safe_ekf_pose = ekf_res
                        if np.all(np.isfinite(vo_res.vel_body_mps)):
                            self._last_safe_vel_body_mps = np.asarray(vo_res.vel_body_mps, dtype=np.float64).copy()
                            self._last_safe_vel_t_s = now_s
                self._last_nav_send_ok = bool(sent_ok)
                if sent_ok:
                    self.odom_sent_count += 1
                    self._odom_tx_times.append(now_s)
                    tx_hz_cur = self.current_nav_tx_hz(now_s)
            elif (
                not self.cfg.safety.log_only
                and fc_send_enabled
                and not bench_armed_lockout
                and att_eff is not None
                and (self._last_safe_ekf_pose is not None or self.odom_sent_count > 0)
                and decision.gate_code in (int(GateCode.LOW_INLIERS), int(GateCode.WARMUP))
                and (h_fc is None or float(h_fc) >= self.cfg.height.min_height_m)
            ):
                # Keep zero-gap ODOMETRY while airborne during transient low-inlier/warmup frames
                # (decay last valid body velocity rather than injecting fake 0 m/s when VISO_QUAL_MIN=-1)
                hold_pose = self._last_safe_ekf_pose if self._last_safe_ekf_pose is not None else ekf_res
                sent_ok = self.bridge.send_odometry(
                    capture_mono_ns=capture_mono_ns,
                    aligned_pose=hold_pose,
                    vel_body_mps=self._hold_vel_body(now_s),
                    attitude_rpy_rad=att_eff,
                    confidence=0.05,
                    vel_std_mps=5.0,
                    pos_std_m=max(20.0, float(ekf_res.pos_std_m)),
                    vel_time_mono_ns=capture_mono_ns,
                )
                self._last_nav_send_ok = bool(sent_ok)
                if sent_ok:
                    self.odom_sent_count += 1
                    self._odom_tx_times.append(now_s)
                    tx_hz_cur = self.current_nav_tx_hz(now_s)
            else:
                self._last_nav_send_ok = bool(self.bridge.is_connected)
        elif decision.allow_send and vo_res is not None and att_eff is not None:
            fc_orig = self.bridge.telemetry.get_fc_origin()
            if fc_orig is not None:
                self.aligner.set_fc_origin(fc_orig[0], fc_orig[1])
            aligned_legacy = self.aligner.align(
                vo_raw_pos_ned=vo_res.pos_ned_m,
                height_m=vo_res.height_m,
                gps_raw_lat_deg=gps_raw["lat_deg"],
                gps_raw_lon_deg=gps_raw["lon_deg"],
                gps_fix_type=gps_raw["fix_type"],
                gps_eph_m=gps_raw["eph_m"],
                vps_source_active=vps_active,
                pos_growth_m=float(getattr(vo_res, "pos_growth_m", 0.0)),
            )
            vel_ts_s = float(getattr(vo_res, "vel_timestamp_s", 0.0))
            vel_mono_ns = int(round(vel_ts_s * 1e9)) if vel_ts_s > 0.0 else capture_mono_ns
            sent_ok = self.bridge.send_odometry(
                capture_mono_ns=capture_mono_ns,
                aligned_pose=aligned_legacy,
                vel_body_mps=vo_res.vel_body_mps,
                attitude_rpy_rad=att_eff,
                confidence=vo_res.confidence,
                vel_std_mps=float(getattr(vo_res, "vel_std_mps", 0.15)),
                pos_std_m=float(aligned_legacy.pos_std_m),
                vel_time_mono_ns=vel_mono_ns,
            )
            self._last_nav_send_ok = bool(sent_ok)
            if sent_ok:
                self.odom_sent_count += 1
                self._odom_tx_times.append(now_s)
                tx_hz_cur = self.current_nav_tx_hz(now_s)
        else:
            self._last_nav_send_ok = bool(self.bridge.is_connected)

        mav_ver_num = 2.0 if "2" in str(self.bridge.mavlink_version) else 1.0
        self._alive_counter = (self._alive_counter + 1) % 10_000_000
        thr_flags_val = (
            float(use_snap.throttled_flags)
            if (use_snap is not None and use_snap.throttled_flags is not None)
            else -1.0
        )

        # Update NVF round-robin scheduler metrics (never emits in log_only=True)
        self.diag_scheduler.update_metrics(
            {
                "VPS_GATE": float(decision.gate_code),
                "VPS_HLTH": decision.state_code,
                "VPS_CONF": float(vo_res.confidence) if vo_res is not None else 0.0,
                "VPS_TXN": float(self.odom_sent_count),
                "VPS_TXHZ": float(tx_hz_cur),
                "VPS_MAV2": float(mav_ver_num),
                "VPS_H_M": float(h_fc) if h_fc is not None else -1.0,
                "VPS_VN": float(vo_res.vel_ned_mps[0]) if vo_res is not None else 0.0,
                "VPS_VE": float(vo_res.vel_ned_mps[1]) if vo_res is not None else 0.0,
                "VPS_FEAT": float(vo_res.num_features) if vo_res is not None else 0.0,
                "VPS_INLR": float(vo_res.num_inliers) if vo_res is not None else 0.0,
                "VPS_INRAT": float(vo_res.inlier_ratio) if vo_res is not None else 0.0,
                "VPS_RAW_N": float(vo_res.pos_ned_m[0]) if vo_res is not None else 0.0,
                "VPS_RAW_E": float(vo_res.pos_ned_m[1]) if vo_res is not None else 0.0,
                "VPS_LATMS": self.bridge.clock_sync.recommended_viso_delay_ms(),
                "VPS_SNR": float(getattr(vo_res, "snr", 0.0)) if vo_res is not None else 0.0,
                "VPS_JIT": float(self._cam_jitter_ms),
                "VPS_GYRHZ": float(gyro_hz_val),
                "VPS_TOFF": float(getattr(vo_res, "time_offset_ms", self.vo.time_offset_ms)) if vo_res is not None else float(self.vo.time_offset_ms),
                "VPS_RCOR": float(getattr(vo_res, "rot_corr", 0.0)) if vo_res is not None else 0.0,
                "VPS_ANCH": float(getattr(vo_res, "kf_age_s", 0.0)) if vo_res is not None else 0.0,
                "VPS_REG": float(getattr(vo_res, "reg_inliers", vo_res.num_inliers if vo_res is not None else 0)) if vo_res is not None else 0.0,
                "NEW_VN": float(new_res.vel_ned_mps[0]) if new_res is not None else 0.0,
                "NEW_VE": float(new_res.vel_ned_mps[1]) if new_res is not None else 0.0,
                "NEW_PN": float(new_res.pos_ned_m[0]) if new_res is not None else 0.0,
                "NEW_PE": float(new_res.pos_ned_m[1]) if new_res is not None else 0.0,
                "NEW_CONF": float(new_res.confidence) if new_res is not None else 0.0,
                "NEW_SNR": float(new_res.snr) if new_res is not None else 0.0,
                "NEW_RCOR": float(new_res.rot_corr) if new_res is not None else 0.0,
                "NEW_ANCH": float(new_res.kf_age_s) if new_res is not None else 0.0,
                "NEW_REG": float(new_res.reg_inliers) if new_res is not None else 0.0,
                "NEW_ACT": 1.0 if self.rollout.active_name == "new" else 0.0,
                "VPS_LPNHZ": float(lpn_hz),
                "VPS_SRC": float(src_st["active_set"]),
                "VPS_RC7": float(src_st["rc_pwm"]) if src_st["rc_pwm"] is not None else -1.0,
                "VPS_OFFN": float(ekf_res.offset_ne_m[0]) if use_new_align else (float(aligned_legacy.anchor_offset_ne_m[0]) if aligned_legacy is not None else float(self.aligner.anchor_offset_ne[0])),
                "VPS_OFFE": float(ekf_res.offset_ne_m[1]) if use_new_align else (float(aligned_legacy.anchor_offset_ne_m[1]) if aligned_legacy is not None else float(self.aligner.anchor_offset_ne[1])),
                "VPS_RSTC": float(ekf_res.reset_counter) if use_new_align else (float(aligned_legacy.reset_counter) if aligned_legacy is not None else float(self.aligner.reset_counter)),
                "VPS_ALIGN": 1.0 if (ekf_res.aligned if use_new_align else bool(aligned_legacy is not None and self.aligner._anchor_initialized)) else 0.0,
                "VPS_DRIFT": float(ekf_res.vps_drift_m) if use_new_align else 0.0,
                "VPS_YAWJ": float(yaw_jumps),
                "VPS_VELLAG": float(self._est_vel_lag_ms),
                "VPS_HOLD": float(getattr(vo_res, "hold_error_cm", 0.0)) if vo_res is not None else 0.0,
                "LC_N": float(self._last_lc_res.lc_n) if self._last_lc_res is not None else 0.0,
                "LC_INL": float(self._last_lc_res.lc_inl) if self._last_lc_res is not None else 0.0,
                "LC_ERR": float(self._last_lc_res.lc_err_m) if self._last_lc_res is not None else 0.0,
                "LC_REJ": float(self._last_lc_res.lc_rej) if self._last_lc_res is not None else 0.0,
                "NEW_ALN": 1.0 if ekf_res.aligned else 0.0,
                "NEW_OFFN": float(ekf_res.offset_ne_m[0]),
                "NEW_OFFE": float(ekf_res.offset_ne_m[1]),
                "NEW_DRF": float(ekf_res.vps_drift_m),
                "NEW_RSTC": float(ekf_res.reset_counter),
                "VPS_TEMP": float(use_snap.cpu_temp_c) if (use_snap and use_snap.cpu_temp_c is not None) else 0.0,
                "VPS_LOAD": float(use_snap.load_1m) if (use_snap and use_snap.load_1m is not None) else 0.0,
                "VPS_SEQ": float(seq),
                "VPS_BOOT": float(self.boot_count),
                "VPS_THR": thr_flags_val,
                "VPS_ALIVE": float(self._alive_counter),
            }
        )
        self.diag_scheduler.emit_due(self.bridge, now_s=now_s)
        mav_ms = (time.perf_counter() - tmav0) * 1000.0

        armed_now = bool(fc_status.get("is_armed", False))
        self._sync_flight_recorder(armed_now)
        if self._flight_recorder is not None:
            if gyro_vec is not None:
                self._flight_recorder.enqueue_gyro(now_s, gyro_vec)
            if y_plane is not None:
                self._flight_recorder.enqueue(
                    y_plane=y_plane,
                    seq=seq,
                    timestamp_ns=capture_mono_ns,
                    h_m=h_fc,
                    att_rpy_rad=att_eff,
                    vo_valid=bool(vo_res.valid) if vo_res is not None else False,
                    vo_status=str(vo_res.status) if vo_res is not None else "NO_ATT",
                    vo_n=float(vo_res.pos_ned_m[0]) if vo_res is not None else 0.0,
                    vo_e=float(vo_res.pos_ned_m[1]) if vo_res is not None else 0.0,
                    vo_vx=float(vo_res.vel_ned_mps[0]) if vo_res is not None else 0.0,
                    vo_vy=float(vo_res.vel_ned_mps[1]) if vo_res is not None else 0.0,
                    conf=float(vo_res.confidence) if vo_res is not None else 0.0,
                    armed=armed_now,
                    gyro_rad_s=gyro_vec,
                )

        if self._mjpeg_server is not None and y_plane is not None:
            h_v_hud = float(h_fc) if h_fc is not None else -1.0
            conf_hud = float(vo_res.confidence) if vo_res is not None else 0.0
            vn_hud = float(vo_res.vel_ned_mps[0]) if vo_res is not None else 0.0
            ve_hud = float(vo_res.vel_ned_mps[1]) if vo_res is not None else 0.0
            temp_hud = float(use_snap.cpu_temp_c) if (use_snap and use_snap.cpu_temp_c is not None) else 0.0
            lat_hud = float(self.bridge.clock_sync.recommended_viso_delay_ms())
            if use_snap is not None and use_snap.throttled_flags is not None:
                tf_i = int(use_snap.throttled_flags)
                if tf_i & 0x1:
                    thr_hud = f"UV_NOW!(0x{tf_i:x})"
                elif tf_i & 0x0F:
                    thr_hud = f"THR_NOW!(0x{tf_i:x})"
                elif tf_i & 0x10000:
                    thr_hud = f"UV_BOOT(0x{tf_i:x})"
                elif tf_i != 0:
                    thr_hud = f"HIST(0x{tf_i:x})"
                else:
                    thr_hud = "OK"
                thr_hex = f"0x{tf_i:x}"
                thr_act = list(use_snap.active_flags)
                thr_boot = list(use_snap.historical_flags)
            else:
                thr_hud = "N/A"
                thr_hex = "n/a"
                thr_act = []
                thr_boot = []
            hud_1 = (
                f"H={h_v_hud:.2f}m Conf={conf_hud:.2f} V=[{vn_hud:+.2f},{ve_hud:+.2f}] "
                f"Gate={decision.gate_label} TX={self.odom_sent_count}({tx_hz_cur:.0f}Hz)"
            )
            hud_2 = (
                f"BOOT#{self.boot_count}({self.startup_reason}) ALIVE={self._alive_counter} "
                f"T={temp_hud:.1f}C THR={thr_hud} Lat={lat_hud:.0f}ms"
            )
            self._mjpeg_server.update_frame(y_plane, hud_text=f"{hud_1}\n{hud_2}")
            self._mjpeg_server.update_status(
                {
                    "boot_count": int(self.boot_count),
                    "startup_reason": str(self.startup_reason),
                    "alive": int(self._alive_counter),
                    "armed": bool(armed_now),
                    "fc_connected": bool(fc_status.get("heartbeat_seen", False)),
                    "gate": str(decision.gate_label),
                    "ready": bool(decision.vps_ready),
                    "txn": int(self.odom_sent_count),
                    "tx_hz": round(float(tx_hz_cur), 1),
                    "lat_ms": round(lat_hud, 1),
                    "snr": round(float(getattr(vo_res, "snr", 0.0)) if vo_res is not None else 0.0, 2),
                    "cam_jit_ms": round(float(self._cam_jitter_ms), 2),
                    "gyro_hz": round(float(gyro_hz_val), 1),
                    "time_offset_ms": round(float(getattr(vo_res, "time_offset_ms", self.vo.time_offset_ms)) if vo_res is not None else float(self.vo.time_offset_ms), 1),
                    "rot_corr": round(float(getattr(vo_res, "rot_corr", 0.0)) if vo_res is not None else 0.0, 3),
                    "lpn_hz": round(float(lpn_hz), 1),
                    "source_set": int(src_st["active_set"]),
                    "ekf_aligned": bool(ekf_res.aligned),
                    "ekf_align_reason": str(ekf_res.reason),
                    "ekf_drift_m": round(float(ekf_res.vps_drift_m), 2),
                    "yaw_jumps": int(yaw_jumps),
                    "mag_pct_change": round(float(mag_st["pct_change"]), 1),
                    "mag_interf_active": bool(mag_st["interf_active"]),
                    "hdg_err_deg": round(float(self._hdg_err_ema_deg), 1) if self._hdg_err_n > 0 else 0.0,
                    "temp_c": round(temp_hud, 1),
                    "throttled_hex": thr_hex,
                    "throttled_active": thr_act,
                    "throttled_boot": thr_boot,
                    "undervolt_now": bool(use_snap and use_snap.throttled_flags is not None and (int(use_snap.throttled_flags) & 0x1)),
                    "undervolt_boot": bool(use_snap and use_snap.throttled_flags is not None and (int(use_snap.throttled_flags) & 0x10000)),
                    "recording_active": self._flight_recorder is not None,
                    **(
                        self._flight_recorder.status_dict()
                        if self._flight_recorder is not None
                        else {"recording_file": "", "recorded_frames": 0, "recording_dropped": 0}
                    ),
                }
            )

        self._steps_since_log += 1
        if (now_s - self._last_log_s) >= 1.0:
            dt_log = max(0.2, now_s - self._last_log_s) if self._last_log_s > 0.0 else 1.0
            fps = float(self._steps_since_log) / dt_log if self._last_log_s > 0.0 else 0.0
            temp_c = float(use_snap.cpu_temp_c) if (use_snap and use_snap.cpu_temp_c is not None) else 0.0
            load_v = float(use_snap.load_1m) if (use_snap and use_snap.load_1m is not None) else 0.0
            lat_ms = float(self.bridge.clock_sync.recommended_viso_delay_ms())
            if use_snap is not None and use_snap.throttled_flags is not None:
                thr_str = (
                    f"0x{int(use_snap.throttled_flags):x}"
                    f"(now={','.join(use_snap.active_flags) or 'ok'},"
                    f"boot={','.join(use_snap.historical_flags) or 'ok'})"
                )
            else:
                thr_str = "n/a"
            st_lbl = vo_res.status if vo_res is not None else "NO_ATT"
            conf_v = float(vo_res.confidence) if vo_res is not None else 0.0
            h_v = float(h_fc) if h_fc is not None else -1.0
            vn = float(vo_res.vel_ned_mps[0]) if vo_res is not None else 0.0
            ve = float(vo_res.vel_ned_mps[1]) if vo_res is not None else 0.0
            vo_ms_v = float(vo_res.vo_ms) if vo_res is not None else 0.0
            det_ms_v = float(vo_res.detect_ms) if vo_res is not None else 0.0
            lk_ms_v = float(vo_res.lk_ms) if vo_res is not None else 0.0
            prj_ms_v = float(vo_res.proj_ms) if vo_res is not None else 0.0
            lvl_v = int(vo_res.load_level) if vo_res is not None else 0
            scl_v = float(vo_res.active_scale) if vo_res is not None else 1.0
            sysid_str = str(self.bridge.detected_fc_sysid) if self.bridge.detected_fc_sysid is not None else "wait"
            bench_tag = (
                " [BENCH_FAKE_H]"
                if bench_h_active
                else (" [BENCH_SYNTH_ODOM]" if synth_odom else (" [BENCH_WAIT_DISARM]" if bench_requested else ""))
            )
            logger.info(
                "Gate=%d(%s) | St=%s | Ready=%s | H=%.2fm%s | Vel=[%.2f,%.2f] | Conf=%.2f SNR=%.1f RCor=%.2f | "
                "VPS_TXN=%d VPS_TXHZ=%.1fHz VPS_MAV2=%.1f VPS_ALIVE=%d | SysID=%s(src=%d) | "
                "FC(att=%.1fHz,gyro=%.1fHz,h=%.1fHz,toff=%.0fms) | %.1fHz(jit=%.1fms) Lat=%.1fms "
                "Stages(vo=%.1f[det=%.1f,lk=%.1f,prj=%.1f],mav=%.1f) Lvl=%d(x%.2f) | "
                "Load=%.2f T=%.1fC Thr=%s",
                decision.gate_code,
                decision.reason,
                st_lbl,
                decision.vps_ready,
                h_v,
                bench_tag,
                vn,
                ve,
                conf_v,
                float(getattr(vo_res, "snr", 0.0)) if vo_res is not None else 0.0,
                float(getattr(vo_res, "rot_corr", 0.0)) if vo_res is not None else 0.0,
                self.odom_sent_count,
                tx_hz_cur,
                mav_ver_num,
                self._alive_counter,
                sysid_str,
                int(self.cfg.mavlink.source_system),
                float(stream_st["att_hz"]),
                float(stream_st["gyro_hz"]),
                float(stream_st["height_hz"]),
                float(getattr(vo_res, "time_offset_ms", self.vo.time_offset_ms)) if vo_res is not None else float(self.vo.time_offset_ms),
                fps,
                float(self._cam_jitter_ms),
                lat_ms,
                vo_ms_v,
                det_ms_v,
                lk_ms_v,
                prj_ms_v,
                mav_ms,
                lvl_v,
                scl_v,
                load_v,
                temp_c,
                thr_str,
            )
            self._last_log_s = now_s
            self._steps_since_log = 0

        if vo_res is None:
            vo_res = VOEstimate(
                timestamp_s=now_s,
                dt_s=0.0,
                valid=False,
                height_valid=bool(h_fc is not None),
                height_m=float(h_fc) if h_fc is not None else 0.0,
                vel_body_mps=np.zeros(3, dtype=np.float64),
                vel_ned_mps=np.zeros(3, dtype=np.float64),
                pos_ned_m=self.vo._pos_ned.copy(),
                num_features=0,
                num_inliers=0,
                inlier_ratio=0.0,
                median_flow_px=0.0,
                confidence=0.0,
                keyframe_reset=False,
                status="NO_FC_ATTITUDE",
            )
        return vo_res, decision

    def _detect_rc_vps_switch(self) -> Optional[bool]:
        """Return True/False if controller RC channel is configured, else None."""
        ch = self.cfg.mavlink.rc_ekf_switch_channel
        hi = self.cfg.mavlink.rc_ekf_switch_high_pwm
        if isinstance(ch, int) and isinstance(hi, (int, float)):
            pwm = self.bridge.telemetry.get_rc_channel(ch)
            if pwm is not None and pwm > 0:
                hi_i = int(hi)
                # For 1900us HIGH endpoints, trigger at >=1800us (ArduPilot Set 3 threshold + RC jitter margin)
                thresh = min(hi_i - 100, 1800) if hi_i >= 1800 else hi_i
                return pwm >= thresh
        return None

    def _maybe_pet_watchdog(self, now_mono_s: Optional[float] = None) -> None:
        now_m = time.monotonic() if now_mono_s is None else float(now_mono_s)
        if (now_m - self._last_sd_watchdog_s) >= 1.0:
            self._last_sd_watchdog_s = now_m
            sd_notify_watchdog(f"gate={self._last_gate_reason} txn={self.odom_sent_count} alive={self._alive_counter}")

    def _sync_flight_recorder(self, armed: bool) -> None:
        if not (self._recording_runtime_enabled and self.cfg.stream.record_flight_video and not self.cfg.safety.synthetic_odom):
            return
        should_record = bool(armed) if self.cfg.stream.record_only_when_armed else True
        if should_record and self._flight_recorder is None:
            self._flight_recorder = FlightVideoRecorder(
                output_dir=self.cfg.stream.recording_dir,
                fps=self.cfg.stream.record_fps,
                scale=self.cfg.stream.record_scale,
                max_files=self.cfg.stream.max_recordings_keep,
                max_total_mb=self.cfg.stream.max_recordings_mb,
                record_jpegs=bool(getattr(self.cfg.stream, "record_jpegs", True)),
                jpeg_quality=int(self.cfg.stream.jpeg_quality),
            )
            self._flight_recorder.start()
        elif not should_record and self._flight_recorder is not None:
            self._flight_recorder.stop()
            self._flight_recorder = None

    def _start_capture_worker(self, max_frames: Optional[int]) -> None:
        if self._shm_reader is not None:
            self._shm_reader.close()
            self._shm_reader = None
        if self._capture_worker is not None:
            self._capture_worker.stop()
            self._capture_worker = None
        self._capture_worker = CaptureProcessWorker(
            proc_width=self.cfg.camera.proc_width,
            proc_height=self.cfg.camera.proc_height,
            fps=self.cfg.camera.fps,
            roi_width=self.cfg.camera.roi_width,
            roi_height=self.cfg.camera.roi_height,
            backend="auto",
            core_id=self.cfg.pipeline.capture_core,
            max_frames=max_frames,
            debug_save_frames=self.cfg.safety.debug_save_frames,
            debug_dir="logs/debug_frames" if self.cfg.safety.debug_save_frames else None,
        )
        shm_name = self._capture_worker.start(ready_timeout_s=12.0)
        self._shm_reader = SharedFrameReader(shm_name)

    def _handle_camera_stall(self, gap_s: float, worker_alive: bool, max_frames: Optional[int], attempt: int) -> None:
        self._record_fault_reason("camera_stall")
        logger.error(
            "CAMERA STALL detected (%.3fs > %.2fs, worker_alive=%s); attempting recovery #%d...",
            gap_s,
            self._camera_stall_timeout_s,
            worker_alive,
            attempt,
        )
        if not self.cfg.safety.log_only and self.bridge.is_connected:
            self.bridge.send_statustext(
                f"VPS ERR: CAM STALL ({gap_s:.2f}s) RECOVER"[:50],
                severity=mavutil.mavlink.MAV_SEVERITY_WARNING,
            )
        if attempt >= 3:
            raise RuntimeError(f"Unrecoverable camera stall ({gap_s:.2f}s without frames)")
        self._start_capture_worker(max_frames=max_frames)

    def run(self, max_frames: Optional[int] = None, connect_mavlink: bool = True) -> None:
        """Start multi-process capture + tracker + MAVLink loop until stopped."""
        apply_core_affinity(self.cfg.pipeline.tracker_core)
        self._run_started = True
        self._record_lifecycle_start()
        if connect_mavlink:
            self.bridge.connect()
        logger.info("%s", self.bridge.mavlink_startup_summary())
        bench_requested = (self.cfg.safety.bench_fake_height_m is not None) or bool(self.cfg.safety.synthetic_odom)
        if bench_requested:
            logger.warning(
                "BENCH MODE ACTIVE: bench_height=%s synthetic_odom=%s (ONLY allowed while FC is DISARMED!)",
                self.cfg.safety.bench_fake_height_m,
                self.cfg.safety.synthetic_odom,
            )
            self.bridge.send_statustext(
                f"VPS BENCH: h={self.cfg.safety.bench_fake_height_m} synth={self.cfg.safety.synthetic_odom}"[:50],
                severity=mavutil.mavlink.MAV_SEVERITY_NOTICE,
            )
        if bench_requested and self.bridge.telemetry.get_fc_status().get("is_armed", False):
            self.bridge.send_statustext("VPS BENCH REFUSED: FC ARMED!", severity=mavutil.mavlink.MAV_SEVERITY_WARNING)
            self.stop()
            raise RuntimeError("Bench mode refused: FC is already ARMED")

        self._running = True
        self._recording_runtime_enabled = True
        if self.loop_closure is not None:
            self.loop_closure.start()
        if self.cfg.stream.enabled and not self.cfg.safety.synthetic_odom:
            self._mjpeg_server = LiveMjpegServer(
                host=self.cfg.stream.host,
                port=self.cfg.stream.port,
                max_fps=self.cfg.stream.max_fps,
                jpeg_quality=self.cfg.stream.jpeg_quality,
                draw_hud_overlay=self.cfg.stream.draw_hud_overlay,
            )
            self._mjpeg_server.start()
        if (
            self.cfg.stream.record_flight_video
            and not self.cfg.stream.record_only_when_armed
            and not self.cfg.safety.synthetic_odom
        ):
            self._sync_flight_recorder(armed=True)
        clean_exit = False
        try:
            sd_notify_ready(f"boot={self.boot_count} reason={self.startup_reason}")
            if self.cfg.safety.synthetic_odom:
                # Independent of camera: run at target_vo_hz without opening camera/CaptureProcessWorker
                period_s = 1.0 / max(1.0, float(self.cfg.pipeline.target_vo_hz))
                seq = 0
                next_t = time.monotonic()
                while self._running:
                    if max_frames is not None and seq >= max_frames:
                        break
                    seq += 1
                    self.step_once(None, monotonic_ns(), seq)
                    self._maybe_pet_watchdog()
                    next_t += period_s
                    sleep_s = next_t - time.monotonic()
                    if sleep_s > 0.0:
                        time.sleep(sleep_s)
                    else:
                        next_t = time.monotonic()
            elif self.use_multiprocess_capture:
                self._start_capture_worker(max_frames=max_frames)
                processed = 0
                got_first_frame = False
                last_frame_mono = time.monotonic()
                consecutive_stalls = 0
                while self._running:
                    if max_frames is not None and processed >= max_frames:
                        break
                    assert self._capture_worker is not None and self._shm_reader is not None
                    self._capture_worker.frame_event.wait(timeout=0.05)
                    self._capture_worker.frame_event.clear()
                    view = self._shm_reader.read_latest(only_if_newer=True)
                    now_m = time.monotonic()
                    self._maybe_pet_watchdog(now_m)
                    if view is None:
                        worker_alive = (
                            self._capture_worker.process is not None and self._capture_worker.process.is_alive()
                        )
                        if max_frames is not None and not worker_alive:
                            break
                        gap_s = now_m - last_frame_mono
                        if (not worker_alive) or (got_first_frame and gap_s > self._camera_stall_timeout_s) or (not got_first_frame and gap_s > 3.0):
                            consecutive_stalls += 1
                            self._handle_camera_stall(gap_s, worker_alive, max_frames, consecutive_stalls)
                            last_frame_mono = time.monotonic()
                            got_first_frame = False
                        continue
                    got_first_frame = True
                    last_frame_mono = now_m
                    consecutive_stalls = 0
                    processed += 1
                    self.step_once(view.y_plane, view.timestamp_ns, view.seq)
                    view = None
            else:
                assert self.camera_backend is not None
                self.camera_backend.open()
                try:
                    processed = 0
                    while self._running:
                        if max_frames is not None and processed >= max_frames:
                            break
                        t_read0 = time.monotonic()
                        sample = self.camera_backend.read_y_frame()
                        read_dt = time.monotonic() - t_read0
                        self._maybe_pet_watchdog()
                        if sample is None:
                            if max_frames is None and read_dt > self._camera_stall_timeout_s:
                                self._record_fault_reason("camera_stall")
                                logger.error("Camera backend stalled/ended (dt=%.3fs); reopening...", read_dt)
                                self.camera_backend.close()
                                self.camera_backend.open()
                                continue
                            break
                        processed += 1
                        self.step_once(sample.y_plane, sample.timestamp_ns, sample.seq)
                finally:
                    self.camera_backend.close()
            clean_exit = True
        except Exception:
            if self._fault_reason in ("", "running"):
                self._record_fault_reason("crash")
            else:
                self._record_lifecycle_update(clean_shutdown=False)
            logger.exception("FATAL unhandled exception in VPS runtime (fault=%s)", self._fault_reason)
            raise
        finally:
            self.stop(clean_shutdown=clean_exit)

    def request_stop(self) -> None:
        """Signal-safe request to exit the run loop cleanly."""
        self._running = False

    def stop(self, clean_shutdown: bool = True) -> None:
        self._running = False
        self._recording_runtime_enabled = False
        sd_notify_stopping()
        self._record_lifecycle_update(clean_shutdown=clean_shutdown)
        if self._flight_recorder is not None:
            self._flight_recorder.stop()
            self._flight_recorder = None
        if self._mjpeg_server is not None:
            self._mjpeg_server.stop()
            self._mjpeg_server = None
        if self._shm_reader is not None:
            self._shm_reader.close()
            self._shm_reader = None
        if self._capture_worker is not None:
            self._capture_worker.stop()
            self._capture_worker = None
        if self.loop_closure is not None:
            self.loop_closure.stop()
        self.bridge.close()

