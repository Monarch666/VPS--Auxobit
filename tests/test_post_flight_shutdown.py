"""Unit and integration tests for post-flight automatic Raspberry Pi poweroff."""

import threading
import time
import numpy as np
import pytest

from vps.config import VPSConfig
from vps.health.post_flight_shutdown import PostFlightShutdownController
from vps.main import VPSApplication
from vps.mavlink.telemetry_buffer import TelemetrySample


class TestPostFlightShutdownController:
    def test_preflight_ground_wait_never_shuts_down(self):
        """Waiting disarmed on pad for minutes before first takeoff must not trigger poweroff."""
        ctrl = PostFlightShutdownController(delay_after_disarm_s=60.0, min_flight_alt_m=1.5)
        for sec in range(0, 600, 10):
            assert ctrl.update(now_s=float(sec), heartbeat_seen=True, is_armed=False, altitude_m=0.06) is False
        assert ctrl.flight_detected is False
        assert ctrl.remaining_countdown_s(600.0) is None

    def test_brief_bench_arm_check_ignored(self):
        """A quick <10s bench arm without climbing should not arm auto-shutdown."""
        ctrl = PostFlightShutdownController(delay_after_disarm_s=60.0, min_flight_alt_m=1.5, min_armed_duration_s=10.0)
        assert ctrl.update(now_s=10.0, heartbeat_seen=True, is_armed=True, altitude_m=0.1) is False
        assert ctrl.update(now_s=14.0, heartbeat_seen=True, is_armed=True, altitude_m=0.1) is False
        assert ctrl.update(now_s=15.0, heartbeat_seen=True, is_armed=False, altitude_m=0.1) is False
        assert ctrl.update(now_s=120.0, heartbeat_seen=True, is_armed=False, altitude_m=0.1) is False
        assert ctrl.flight_detected is False

    def test_rearm_cancels_countdown_and_triggers_at_60s_after_final_landing(self):
        """Re-arming within 60s resets countdown; staying disarmed for 60s triggers once."""
        calls = []
        ctrl = PostFlightShutdownController(
            delay_after_disarm_s=60.0,
            min_flight_alt_m=1.5,
            poweroff_fn=lambda: calls.append("poweroff") or True,
        )
        # Take off to 12 m
        assert ctrl.update(now_s=100.0, heartbeat_seen=True, is_armed=True, altitude_m=0.1) is False
        assert ctrl.update(now_s=105.0, heartbeat_seen=True, is_armed=True, altitude_m=12.0) is False
        assert ctrl.flight_detected is True

        # Land & disarm at t=200 -> countdown starts
        assert ctrl.update(now_s=200.0, heartbeat_seen=True, is_armed=False, altitude_m=0.1) is False
        assert ctrl.remaining_countdown_s(245.0) == pytest.approx(15.0)

        # Re-arm at t=245 -> timer cancelled immediately
        assert ctrl.update(now_s=245.0, heartbeat_seen=True, is_armed=True, altitude_m=0.1) is False
        assert ctrl.remaining_countdown_s(245.0) is None

        # Second landing & disarm at t=300
        assert ctrl.update(now_s=300.0, heartbeat_seen=True, is_armed=False, altitude_m=0.1) is False
        assert ctrl.update(now_s=359.0, heartbeat_seen=True, is_armed=False, altitude_m=0.1) is False
        assert ctrl.update(now_s=360.0, heartbeat_seen=True, is_armed=False, altitude_m=0.1) is True
        assert ctrl.triggered is True
        # Should never fire twice
        assert ctrl.update(now_s=365.0, heartbeat_seen=True, is_armed=False, altitude_m=0.1) is False

        assert ctrl.trigger_system_poweroff() is True
        assert calls == ["poweroff"]

    def test_non_linux_host_safety_noop(self, monkeypatch):
        """Without a test callback, non-Linux host must safely skip OS poweroff."""
        monkeypatch.setattr("vps.health.post_flight_shutdown.sys.platform", "win32")
        ctrl = PostFlightShutdownController(delay_after_disarm_s=60.0)
        assert ctrl.trigger_system_poweroff() is False

    def test_vps_application_seals_logs_before_auto_shutdown(self, tmp_path):
        """VPSApplication seals telemetry CSV before calling system poweroff."""
        cfg = VPSConfig(mode="shadow")
        cfg.camera.device_index = "mock"
        cfg.mavlink.connection_string = "udpin:127.0.0.1:19991"
        cfg.mavlink.feed_fc_ekf = False
        cfg.logger.output_dir = str(tmp_path / "logs")
        cfg.map.enabled = False
        cfg.vtx.enabled = False

        app = VPSApplication(
            config=cfg,
            phase1_only=True,
            record_session=True,
            save_images=False,
            auto_shutdown_after_flight_s=2.0,
        )

        events = []

        def fake_poweroff():
            # At the moment OS poweroff runs, VPS must already be stopped & CSV closed
            events.append(("poweroff", app._running, app.session_logger is None))
            return True

        app.post_flight_shutdown._poweroff_fn = fake_poweroff

        class ScriptedCam:
            def __init__(self):
                self.idx = 0
                self.t0 = time.monotonic()
                self.armed = False
                self.alt = 0.06

            def start(self):
                return True

            def stop(self):
                pass

            def read_frame(self):
                # 0..4: disarmed preflight (0.5s)
                # 5..14: armed flight at 5m AGL (1.0s)
                # 15..45: landed & disarmed for 3.0s -> triggers at +2.0s
                t = self.t0 + self.idx * 0.1
                if self.idx < 5:
                    self.armed, self.alt = False, 0.06
                elif self.idx < 15:
                    self.armed, self.alt = True, 5.0
                else:
                    self.armed, self.alt = False, 0.06

                app.ring_buffer.add_sample(
                    TelemetrySample(
                        timestamp_s=t,
                        gyro_rad_s=np.zeros(3),
                        attitude_rpy_rad=np.zeros(3),
                        vel_ned_mps=np.zeros(3),
                        baro_alt_m=self.alt,
                        pos_ned_m=np.array([0.0, 0.0, -(self.alt - 0.06)]),
                        accel_mps2=np.array([0.0, 0.0, -9.80665]),
                    )
                )
                frame = np.full((240, 320), 120, dtype=np.uint8)
                self.idx += 1
                time.sleep(0.005)
                return True, frame, t

        cam = ScriptedCam()
        app.camera = cam
        app.mavlink_bridge.get_fc_status = lambda: {
            "heartbeat_seen": True,
            "is_armed": cam.armed,
            "flight_mode": "LOITER" if cam.armed else "STABILIZE",
            "battery_voltage_v": 15.8,
            "gps_fix_type": 3,
            "gps_lat_deg": 19.80955,
            "gps_lon_deg": 75.28280,
            "gps_alt_m": 550.0,
            "gps_eph_m": 1.0,
            "gps_epv_m": 1.2,
            "gps_satellites": 12,
            "rangefinder_dist_m": -1.0,
            "fc_boot_ms": 1000,
        }

        assert app.start()
        csv_path = app.session_logger.csv_path
        worker = threading.Thread(target=app.run_autonomous_flight, daemon=True)
        worker.start()
        worker.join(timeout=10.0)
        assert not worker.is_alive()

        assert events == [("poweroff", False, True)]
        assert csv_path.is_file()
        assert (csv_path.parent / "session_meta.json").is_file()

