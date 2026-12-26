"""Typed configuration schema, YAML loader, and intrinsics scaling for minimal VPS."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple
import math
import yaml


HeightSourceType = Literal["fc_ekf", "rangefinder"]
ExternalNavMsgType = Literal["ODOMETRY", "VISION_POSITION_SPEED"]
FrameAlignmentMode = Literal["velocity_only", "raw_gps_anchor"]


@dataclass
class ScaledIntrinsics:
    """Camera intrinsics scaled to the active processing image/ROI."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    dist_coeffs: List[float]
    f_eff_px: float


@dataclass
class CameraConfig:
    """Camera and image-stream parameters (IMX296 global shutter, low-res Y plane)."""

    name: str = "Sony_IMX296"
    sensor_width: int = 1456
    sensor_height: int = 1088
    fps: float = 30.0
    # Processing stream requested from libcamera (YUV420 -> Y plane only)
    proc_width: int = 640
    proc_height: int = 480
    # Optional central ROI crop after stream capture (0 = full proc_width/proc_height)
    roi_width: int = 0
    roi_height: int = 0
    # Calibrated intrinsics at (sensor_width, sensor_height)
    # Scaled by 0.70x from empirical 2026-12-06 flight & replay validation
    fx_full: float = 843.0057044747064
    fy_full: float = 837.4732150816262
    cx_full: float = 727.5100864609414
    cy_full: float = 544.4741322517278
    dist_coeffs: List[float] = field(
        default_factory=lambda: [
            -0.00498359524197387,
            0.010611393349948334,
            1.9471831806163838e-05,
            0.00024398915004734953,
            -0.008734437468420527,
        ]
    )
    hfov_deg: float = 81.6
    vfov_deg: float = 66.0
    # Physical camera mount alignment offset relative to body frame
    yaw_mount_offset_deg: float = 0.0

    def __post_init__(self) -> None:
        if self.sensor_width <= 0 or self.sensor_height <= 0:
            raise ValueError("sensor_width and sensor_height must be > 0")
        if self.proc_width <= 0 or self.proc_height <= 0:
            raise ValueError("proc_width and proc_height must be > 0")
        if self.proc_width > self.sensor_width or self.proc_height > self.sensor_height:
            raise ValueError("proc resolution must not exceed native sensor resolution on Pi 4")
        if self.roi_width < 0 or self.roi_height < 0:
            raise ValueError("roi_width and roi_height must be >= 0")
        if self.roi_width > self.proc_width or self.roi_height > self.proc_height:
            raise ValueError("ROI crop dimensions cannot exceed processing stream dimensions")
        if self.fps <= 0.0 or self.fx_full <= 0.0 or self.fy_full <= 0.0:
            raise ValueError("fps, fx_full, and fy_full must be positive")

    def active_size(self) -> Tuple[int, int]:
        """Return active (width, height) after optional ROI crop."""
        w = self.roi_width if self.roi_width > 0 else self.proc_width
        h = self.roi_height if self.roi_height > 0 else self.proc_height
        return int(w), int(h)

    def scaled_intrinsics(self) -> ScaledIntrinsics:
        """Compute pinhole intrinsics scaled to processing stream + centered ROI."""
        sx = float(self.proc_width) / float(self.sensor_width)
        sy = float(self.proc_height) / float(self.sensor_height)
        fx = self.fx_full * sx
        fy = self.fy_full * sy
        cx = self.cx_full * sx
        cy = self.cy_full * sy

        act_w, act_h = self.active_size()
        roi_x0 = (self.proc_width - act_w) // 2
        roi_y0 = (self.proc_height - act_h) // 2
        cx -= float(roi_x0)
        cy -= float(roi_y0)

        return ScaledIntrinsics(
            width=act_w,
            height=act_h,
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
            dist_coeffs=list(self.dist_coeffs),
            f_eff_px=0.5 * (fx + fy),
        )


@dataclass
class VOConfig:
    """Visual odometry tracking and outlier-rejection settings."""

    max_features: int = 200
    min_features_detect: int = 60
    min_inliers: int = 12
    min_inlier_ratio: float = 0.18
    shi_tomasi_quality: float = 0.01
    shi_tomasi_min_dist_px: int = 12
    lk_win_size: int = 15
    lk_max_level: int = 3
    fb_max_error_px: float = 1.5
    ransac_reproj_thresh_px: float = 2.2
    keyframe_min_features_frac: float = 0.5
    keyframe_max_flow_px: float = 24.0
    hover_zero_flow_px: float = 0.12
    frame_skip: int = 1
    # Fixed calibrated camera-to-IMU offset (ms); online swings disabled by default
    fixed_time_offset_ms: float = 0.0
    use_online_time_offset: bool = False
    # Reference-keyframe anchor estimator & safe parallel rollout (legacy stays active by default)
    enable_new_estimator: bool = True
    allow_new_estimator_promote: bool = False
    anchor_min_overlap: float = 0.60
    anchor_min_inliers: int = 25
    anchor_handoff_move_px: float = 4.0
    anchor_vel_kalman_tau_s: float = 0.25
    anchor_max_speed_mps: float = 25.0
    anchor_max_accel_mps2: float = 12.0
    anchor_grid_cols: int = 4
    anchor_grid_rows: int = 3
    # Optical focal & metric height multipliers applied strictly inside VO ray projection (keeps intrinsics & VISP.PZ pure)
    optical_focal_scale: float = 1.0
    optical_height_scale: float = 1.0
    # Optional static top-left corner exclusion mask (fractions of frame width/height) to ignore landing gear
    mask_tl_w_frac: float = 0.0
    mask_tl_h_frac: float = 0.0
    # Loop closure (W6) & pose-graph slew correction (shadow mode default)
    enable_loop_closure: bool = True
    loop_closure_apply: bool = False
    lc_max_keyframes: int = 500
    lc_max_orb_features: int = 300
    lc_min_inliers: int = 40
    lc_min_inlier_ratio: float = 0.50
    lc_slew_rate_mps: float = 0.30
    lc_worker_hz: float = 2.5
    lc_use_subprocess: bool = True

    def __post_init__(self) -> None:
        if not (50 <= self.max_features <= 400):
            raise ValueError("max_features should be within [50, 400] for Pi 4 CPU budget")
        if self.min_inliers < 4 or self.min_inliers > self.max_features:
            raise ValueError("min_inliers must be in [4, max_features]")
        if not (0.0 < self.min_inlier_ratio <= 1.0):
            raise ValueError("min_inlier_ratio must be in (0, 1]")
        if self.lk_win_size < 7 or self.lk_win_size % 2 == 0:
            raise ValueError("lk_win_size must be an odd integer >= 7")
        if self.frame_skip < 1:
            raise ValueError("frame_skip must be >= 1")
        if self.anchor_grid_cols < 1 or self.anchor_grid_rows < 1:
            raise ValueError("anchor_grid_cols and anchor_grid_rows must be >= 1")
        if not (0.0 <= self.mask_tl_w_frac <= 0.5) or not (0.0 <= self.mask_tl_h_frac <= 0.5):
            raise ValueError("mask_tl_w_frac and mask_tl_h_frac must be in [0.0, 0.5]")
        if self.optical_focal_scale <= 0.0 or self.optical_height_scale <= 0.0:
            raise ValueError("optical_focal_scale and optical_height_scale must be > 0")


@dataclass
class HeightConfig:
    """Metric scale height source (exclusively from FC, never from vision)."""

    source: HeightSourceType = "fc_ekf"  # 'fc_ekf' confirmed (no rangefinder fitted)
    min_height_m: float = 2.0
    max_height_m: float = 80.0
    max_height_age_s: float = 0.5
    flat_ground_assumed: bool = True

    def __post_init__(self) -> None:
        if self.min_height_m < 0.2:
            raise ValueError("min_height_m must be >= 0.2 m")
        if self.max_height_m <= self.min_height_m:
            raise ValueError("max_height_m must exceed min_height_m")
        if self.max_height_age_s <= 0.0:
            raise ValueError("max_height_age_s must be > 0")


@dataclass
class MAVLinkConfig:
    """MAVLink 2 link, clock sync, frame alignment, and controller placeholders."""

    fc_model: str = "MicroAir 405v2"
    ardupilot_version: str = "4.5.7"
    connection_string: str = "/dev/serial0"
    baudrate: int = 921600
    uart_fc_port: str = "SERIAL2"  # TELEM2 on MicroAir 405v2
    source_system: int = 1
    source_component: int = 197  # MAV_COMP_ID_VISUAL_INERTIAL_ODOMETRY
    target_system: int = 1
    target_component: int = 1
    vo_message_type: ExternalNavMsgType = "ODOMETRY"
    frame_alignment_mode: FrameAlignmentMode = "raw_gps_anchor"
    output_rate_hz: float = 30.0
    named_float_rate_hz: float = 25.0
    pipeline_latency_ms: float = 35.0
    udp_mirror_target: str = ""  # Optional "host:port" (e.g. "192.168.1.61:14550") for GCS Mavlink Inspector
    # --- Controller-dependent placeholders (DO NOT GUESS) ---
    rc_protocol: str = "TODO_CONTROLLER"
    rc_ekf_switch_channel: Any = "TODO_CONTROLLER"
    rc_ekf_switch_low_pwm: Any = "TODO_CONTROLLER"
    rc_ekf_switch_high_pwm: Any = "TODO_CONTROLLER"
    # --- EKF-local alignment, source-set detection, drift & yaw jump handling ---
    # Default False = keep legacy FrameAligner active on FC until replay acceptance passes
    use_new_frame_alignment: bool = False
    rc_set1_max_pwm: int = 1250
    rc_set3_min_pwm: int = 1750
    source_debounce_s: float = 0.15
    align_fast_tau_s: float = 0.35
    align_normal_tau_s: float = 1.5
    align_fast_window_s: float = 2.5
    align_reset_step_m: float = 0.50
    align_ready_max_delta_m: float = 0.30
    align_ready_window_s: float = 2.0
    drift_floor_m: float = 0.45
    drift_growth_pct: float = 0.03
    drift_warn_m: float = 3.0
    yaw_jump_deg: float = 10.0
    yaw_jump_window_s: float = 0.5
    yaw_suppress_s: float = 1.5

    def __post_init__(self) -> None:
        if self.baudrate <= 0:
            raise ValueError("baudrate must be > 0")
        if self.output_rate_hz <= 0.0 or self.output_rate_hz > 50.0:
            raise ValueError("output_rate_hz must be in (0, 50]")
        if self.named_float_rate_hz < 0.0 or self.named_float_rate_hz > 30.0:
            raise ValueError("named_float_rate_hz must be in [0, 30]")
        if self.pipeline_latency_ms < 0.0:
            raise ValueError("pipeline_latency_ms must be >= 0")
        if self.udp_mirror_target:
            host, sep, port_s = self.udp_mirror_target.rpartition(":")
            if not sep or not host or not port_s.isdigit() or not (1 <= int(port_s) <= 65535):
                raise ValueError(f"udp_mirror_target must be 'host:port', got {self.udp_mirror_target!r}")


@dataclass
class SafetyConfig:
    """Fail-safe gates and outbound MAVLink protections (OFF by default)."""

    # OFF by default: log_only=True emits ONLY HEARTBEAT.
    log_only: bool = True
    enable_fc_send: bool = False
    debug_save_frames: bool = False
    min_confidence_to_send: float = 0.45
    max_imu_age_s: float = 0.25
    max_frame_gap_s: float = 0.35
    max_cpu_temp_c: float = 80.0
    stop_on_throttle_flags: bool = True
    # Fail-safe thermal/undervoltage bits from vcgencmd get_throttled (bits 0..3 = active)
    active_throttle_mask: int = 0x0F
    # Disarmed-only bench mode flags; MUST remain None / False for real flight
    bench_fake_height_m: Optional[float] = None
    synthetic_odom: bool = False
    # Optional unrestricted stream mode (--unrestricted): bypasses height/confidence/telemetry blocks
    unrestricted_fc_send: bool = False

    def __post_init__(self) -> None:
        if self.log_only and self.enable_fc_send:
            raise ValueError(
                "Invalid safety state: enable_fc_send=True requires log_only=False"
            )
        if not (0.0 < self.min_confidence_to_send <= 1.0):
            raise ValueError("min_confidence_to_send must be in (0, 1]")
        if self.bench_fake_height_m is not None:
            fh = float(self.bench_fake_height_m)
            if not (0.2 <= fh <= 80.0):
                raise ValueError(f"bench_fake_height_m must be in [0.2, 80.0] m, got {fh}")


@dataclass
class PipelineConfig:
    """Pi 4 multiprocessing, core affinity, and OS scheduler budget."""

    target_vo_hz: float = 30.0
    capture_core: Optional[int] = 0
    tracker_core: Optional[int] = 1
    mavlink_core: Optional[int] = 2
    require_performance_governor: bool = True
    log_dir: str = "logs"

    def __post_init__(self) -> None:
        for attr in ("capture_core", "tracker_core", "mavlink_core"):
            val = getattr(self, attr)
            if val is not None and (val < 0 or val > 3):
                raise ValueError(f"{attr} must be in [0, 3] for Raspberry Pi 4 (4 cores)")


@dataclass
class StreamConfig:
    """Wi-Fi live MJPEG camera stream and optional flight video recording config."""

    enabled: bool = True
    host: str = "0.0.0.0"
    port: int = 8080
    max_fps: float = 12.0
    jpeg_quality: int = 70
    draw_hud_overlay: bool = True
    record_flight_video: bool = False
    record_only_when_armed: bool = True
    record_fps: float = 15.0
    record_scale: float = 0.5
    record_jpegs: bool = True
    recording_dir: str = "logs/recordings"
    max_recordings_keep: int = 12
    max_recordings_mb: float = 3072.0

    def __post_init__(self) -> None:
        if not (0 <= self.port <= 65535):
            raise ValueError("stream.port must be in [0, 65535]")
        if self.max_fps <= 0.0 or self.max_fps > 30.0:
            raise ValueError("stream.max_fps must be in (0, 30]")
        if not (20 <= self.jpeg_quality <= 95):
            raise ValueError("stream.jpeg_quality must be in [20, 95]")


@dataclass
class VPSConfig:
    """Top-level configuration bundle for Minimal VPS."""

    camera: CameraConfig = field(default_factory=CameraConfig)
    vo: VOConfig = field(default_factory=VOConfig)
    height: HeightConfig = field(default_factory=HeightConfig)
    mavlink: MAVLinkConfig = field(default_factory=MAVLinkConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)
    stream: StreamConfig = field(default_factory=StreamConfig)

    @classmethod
    def from_yaml(
        cls,
        path: str | Path,
        calibration_override: Optional[str | Path] = None,
    ) -> "VPSConfig":
        """Load typed VPSConfig from YAML file, optionally applying camera calibration."""
        cfg_path = Path(path)
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Config file not found: {cfg_path}")

        raw: Dict[str, Any] = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}

        cam_d = dict(raw.get("camera", {}))
        calib_path = calibration_override or raw.get("calibration_file")
        if calib_path:
            cfile = Path(calib_path)
            if not cfile.is_absolute():
                # Resolve relative to repo root if possible, else config parent
                candidate = cfg_path.parent.parent / cfile
                cfile = candidate if candidate.is_file() else (cfg_path.parent / cfile)
            if cfile.is_file():
                craw = (yaml.safe_load(cfile.read_text(encoding="utf-8")) or {}).get("camera", {})
                if craw:
                    cam_d.setdefault("name", craw.get("name", "Sony_IMX296"))
                    if "width" in craw:
                        cam_d["sensor_width"] = int(craw["width"])
                    if "height" in craw:
                        cam_d["sensor_height"] = int(craw["height"])
                    if "fx" in craw:
                        cam_d["fx_full"] = float(craw["fx"])
                    if "fy" in craw:
                        cam_d["fy_full"] = float(craw["fy"])
                    if "cx" in craw:
                        cam_d["cx_full"] = float(craw["cx"])
                    if "cy" in craw:
                        cam_d["cy_full"] = float(craw["cy"])
                    if "dist_coeffs" in craw:
                        cam_d["dist_coeffs"] = [float(x) for x in craw["dist_coeffs"]]

        return cls(
            camera=CameraConfig(**cam_d),
            vo=VOConfig(**raw.get("vo", {})),
            height=HeightConfig(**raw.get("height", {})),
            mavlink=MAVLinkConfig(**raw.get("mavlink", {})),
            safety=SafetyConfig(**raw.get("safety", {})),
            pipeline=PipelineConfig(**raw.get("pipeline", {})),
            stream=StreamConfig(**raw.get("stream", {})),
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize configuration to a plain dictionary."""
        return asdict(self)

