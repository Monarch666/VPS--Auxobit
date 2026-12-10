"""Unit tests for typed VPS configuration, intrinsics scaling, and CLI safety flags."""

from pathlib import Path
import pytest

from vps.cli import build_parser, main as cli_main, resolve_config
from vps.config import CameraConfig, SafetyConfig, VPSConfig


def test_default_config_is_fail_safe_and_uart_without_rangefinder() -> None:
    cfg = VPSConfig.from_yaml(Path("config/pi4_imx296.yaml"))

    # Safety defaults MUST be OFF by default
    assert cfg.safety.log_only is True
    assert cfg.safety.enable_fc_send is False
    assert cfg.safety.debug_save_frames is False

    # User-confirmed hardware choices
    assert cfg.height.source == "fc_ekf"
    assert cfg.height.min_height_m == 2.0
    assert cfg.height.flat_ground_assumed is True
    assert cfg.mavlink.connection_string == "/dev/ttyACM0"
    assert cfg.mavlink.baudrate == 115200
    assert cfg.mavlink.fc_model == "MicroAir 405v2"
    assert cfg.mavlink.ardupilot_version == "4.5.7"

    # User-confirmed Skydroid H12 Switch A (Channel 7, 2-pos: 1100 GPS / 1900 VPS)
    assert cfg.mavlink.rc_protocol == "Skydroid_H12"
    assert cfg.mavlink.rc_ekf_switch_channel == 7
    assert cfg.mavlink.rc_ekf_switch_low_pwm == 1100
    assert cfg.mavlink.rc_ekf_switch_high_pwm == 1900
    assert cfg.camera.fps >= 30.0
    assert cfg.mavlink.output_rate_hz >= 30.0
    assert cfg.pipeline.target_vo_hz >= 30.0


def test_calibrated_intrinsics_scaling_and_roi() -> None:
    cfg = VPSConfig.from_yaml(Path("config/pi4_imx296.yaml"))
    intr = cfg.camera.scaled_intrinsics()
    sx = 640.0 / 1456.0
    sy = 480.0 / 1088.0

    assert intr.width == 640
    assert intr.height == 480
    assert abs(intr.fx - cfg.camera.fx_full * sx) < 1e-6
    assert abs(intr.fy - cfg.camera.fy_full * sy) < 1e-6
    assert abs(intr.cx - cfg.camera.cx_full * sx) < 1e-6
    assert abs(intr.cy - cfg.camera.cy_full * sy) < 1e-6

    cam_roi = CameraConfig(
        proc_width=640,
        proc_height=480,
        roi_width=400,
        roi_height=300,
        fx_full=1200.0,
        fy_full=1200.0,
        cx_full=728.0,
        cy_full=544.0,
    )
    roi_intr = cam_roi.scaled_intrinsics()
    assert roi_intr.width == 400
    assert roi_intr.height == 300
    # Center should shift by half of (640-400)=120 and (480-300)=90
    assert abs(roi_intr.cx - (728.0 * (640.0 / 1456.0) - 120.0)) < 1e-6
    assert abs(roi_intr.cy - (544.0 * (480.0 / 1088.0) - 90.0)) < 1e-6


def test_safety_rejects_log_only_combined_with_fc_send() -> None:
    with pytest.raises(ValueError):
        SafetyConfig(log_only=True, enable_fc_send=True)


def test_cli_flags_and_check_config() -> None:
    parser = build_parser()

    default_cfg = resolve_config(parser.parse_args(["--config", "config/pi4_imx296.yaml"]))
    assert default_cfg.safety.log_only is True
    assert default_cfg.safety.enable_fc_send is False
    assert default_cfg.safety.debug_save_frames is False

    mon_cfg = resolve_config(parser.parse_args(["--config", "config/pi4_imx296.yaml", "--monitor-only"]))
    assert mon_cfg.safety.log_only is False
    assert mon_cfg.safety.enable_fc_send is False

    live_cfg = resolve_config(parser.parse_args(["--config", "config/pi4_imx296.yaml", "--enable-fc-send"]))
    assert live_cfg.safety.log_only is False
    assert live_cfg.safety.enable_fc_send is True

    assert cli_main(["--config", "config/pi4_imx296.yaml", "--check-config"]) == 0
    with pytest.raises(SystemExit):
        cli_main(["--log-only", "--enable-fc-send"])

