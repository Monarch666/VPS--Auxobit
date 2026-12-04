"""Unit tests for standalone CLI daemon and optional ROS 2 wrapper."""

from pathlib import Path
import pytest

from vps.config import VPSConfig
from vps.main import VPSApplication, parse_arguments
from vps.ros2 import VPSRos2Node, ROS2_AVAILABLE


class TestStandaloneCLI:
    def test_cli_argument_parsing(self, monkeypatch):
        """Verify command line flags parse correctly."""
        test_args = [
            "vps/main.py",
            "--config", "config/default_config.yaml",
            "--connection", "udpin:127.0.0.1:14550",
            "--camera", "mock",
            "--mode", "sitl",
            "--baseline", "0.18",
            "--auto-shutdown-s", "60",
        ]
        monkeypatch.setattr("sys.argv", test_args)
        args = parse_arguments()

        assert args.config == "config/default_config.yaml"
        assert args.connection == "udpin:127.0.0.1:14550"
        assert args.camera == "mock"
        assert args.mode == "sitl"
        assert args.baseline == 0.18
        assert args.auto_shutdown_s == 60.0

    def test_vps_application_lifecycle(self):
        """Verify startup and shutdown cycle of VPSApplication in mock mode."""
        cfg = VPSConfig()
        cfg.camera.device_index = "mock"
        cfg.mavlink.connection_string = "udpin:127.0.0.1:14588"

        app = VPSApplication(config=cfg)
        assert app.start()
        assert app._running
        app.stop()
        assert not app._running

    def test_armed_pre_liftoff_pad_holds_ground_until_climb(self, tmp_path):
        """Verify armed-on-pad holds ZUPT baseline and releases cleanly upon liftoff."""
        import threading
        import time
        import numpy as np
        from vps.mavlink.telemetry_buffer import TelemetrySample

        cfg = VPSConfig(mode="shadow")
        cfg.camera.device_index = "mock"
        cfg.camera.width = 320
        cfg.camera.height = 240
        cfg.logger.output_dir = str(tmp_path / "logs")
        cfg.map.enabled = False
        cfg.mavlink.connection_string = "udpin:127.0.0.1:14599"

        app = VPSApplication(config=cfg)
        t0 = time.monotonic()
        phase = {"armed": True, "baro": 0.0, "vz": 0.0, "idx": 0}
        blank = np.full((240, 320), 120, dtype=np.uint8)

        class SeqCam:
            def start(self):
                return True
            def stop(self):
                pass
            def read_frame(self):
                i = phase["idx"]
                if i >= 12:
                    time.sleep(0.01)
                    return False, None, time.monotonic()
                phase["idx"] += 1
                ts = t0 + i * 0.04
                if i >= 6:
                    phase["baro"] = 2.0 + (i - 6) * 0.4
                    phase["vz"] = -0.8
                app.ring_buffer.add_sample(TelemetrySample(
                    timestamp_s=ts,
                    gyro_rad_s=np.array([0.02, -0.02, 0.01]),
                    attitude_rpy_rad=np.zeros(3),
                    vel_ned_mps=np.array([0.0, 0.0, phase["vz"]]),
                    baro_alt_m=phase["baro"],
                    pos_ned_m=np.array([0.0, 0.0, -phase["baro"]]),
                    accel_mps2=np.array([0.0, 0.0, -9.80665]),
                ))
                return True, blank.copy(), ts

        app.camera = SeqCam()
        app.mavlink_bridge.get_fc_status = lambda: {
            "heartbeat_seen": True,
            "is_armed": True,
            "flight_mode": "ALT_HOLD",
            "battery_voltage_v": 16.0,
            "gps_fix_type": 0,
            "gps_lat_deg": 0.0,
            "gps_lon_deg": 0.0,
            "gps_alt_m": 0.0,
            "gps_eph_m": 99.0,
            "gps_epv_m": 99.0,
            "gps_satellites": 0,
            "rangefinder_dist_m": 0.0,
            "fc_boot_ms": 100,
        }

        assert app.start()
        worker = threading.Thread(target=app.run_autonomous_flight, daemon=True)
        worker.start()
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and phase["idx"] < 12:
            time.sleep(0.02)
        time.sleep(0.15)
        app.stop()
        worker.join(timeout=2.0)

        assert app._flight_lifted_off is True
        assert abs(app.ekf.state.pos_ned_m[2]) > 0.7


class TestROS2Wrapper:
    def test_ros2_import_safety(self):
        """Verify ROS 2 module can be imported without throwing uncaught import errors."""
        import vps.ros2.vps_node as r2
        assert hasattr(r2, "ROS2_AVAILABLE")
        assert hasattr(r2, "VPSRos2Node")

    def test_ros2_runtime_check(self):
        """Verify node raises informative RuntimeError if initialized without ROS 2."""
        if not ROS2_AVAILABLE:
            with pytest.raises(RuntimeError, match="ROS 2 \\(rclpy\\) is not installed"):
                VPSRos2Node()
