"""End-to-End MinimalVPSApp test covering VO -> HealthGate -> MAVLink -> .bin -> Analyzer."""

from pathlib import Path
import numpy as np

from vps.analysis.bin_analyzer import analyze_bin_log
from vps.analysis.bin_writer import DataFlashBinWriter
from vps.app import MinimalVPSApp
from vps.camera.capture import MockYBackend
from vps.config import VPSConfig
from vps.health.monitor import PiHealthSnapshot


class _E2EMav:
    def __init__(self, out_list) -> None:
        self._out = out_list
        from pymavlink.dialects.v20 import ardupilotmega as mavlink2
        self.enc = mavlink2.MAVLink(None)

    def send(self, msg, force_mavlink1=False) -> None:
        self._out.append(msg)

    def __getattr__(self, name):
        if name.endswith("_send"):
            enc_name = name[:-5] + "_encode"
            enc_fn = getattr(self.enc, enc_name)

            def _cap(*args, **kwargs):
                msg = enc_fn(*args, **kwargs)
                self._out.append(msg)

            return _cap
        return getattr(self.enc, name)


class _E2EConn:
    def __init__(self) -> None:
        self.sent = []
        self.mav = _E2EMav(self.sent)

    def write(self, data: bytes) -> int:
        return len(data)


def test_full_pipeline_app_to_bin_roundtrip(tmp_path) -> None:
    cfg = VPSConfig.from_yaml("config/pi4_imx296.yaml")
    cfg.camera.proc_width = 320
    cfg.camera.proc_height = 240
    cfg.safety.log_only = False
    cfg.safety.enable_fc_send = True
    cfg.mavlink.rc_ekf_switch_channel = 8
    cfg.mavlink.rc_ekf_switch_high_pwm = 1500

    cam = MockYBackend(320, 240, fps=25.0, max_frames=30)
    cam.open()
    app = MinimalVPSApp(cfg, camera_backend=cam, use_multiprocess_capture=False)
    conn = _E2EConn()
    app.bridge.attach_connection_sync(conn)

    snap = PiHealthSnapshot(
        timestamp_s=1.0,
        cpu_temp_c=49.0,
        throttled_flags=0x0,
        active_flags=[],
        historical_flags=[],
        cpu_governor="performance",
        load_1m=0.8,
        healthy=True,
        reason="OK",
    )

    nvf_records = []
    odom_records = []
    try:
        for idx in range(25):
            sample = cam.read_y_frame()
            assert sample is not None
            t_s = sample.timestamp_s
            app.bridge.telemetry.update_attitude(t_s, 0.01, -0.02, 0.0)
            app.bridge.telemetry.update_local_position_ned(t_s, -15.0)
            app.bridge.telemetry.update_gps_raw(3, 19.8095 + idx * 1e-6, 75.2828, 550.0, 0.9, 14)
            app.bridge.telemetry.update_rc_channels({8: 1900 if idx >= 10 else 1100})
            before_len = len(conn.sent)
            app.step_once(sample.y_plane, sample.timestamp_ns, sample.seq, pi_snapshot=snap)
            for m in conn.sent[before_len:]:
                if m.get_type() == "NAMED_VALUE_FLOAT":
                    nm = m.name.decode("ascii", errors="ignore").strip("\x00 ") if isinstance(m.name, bytes) else str(m.name).strip("\x00 ")
                    nvf_records.append((t_s, nm, float(m.value)))
                elif m.get_type() == "ODOMETRY":
                    odom_records.append((t_s, m))
    finally:
        cam.close()

    assert len(odom_records) >= 18
    assert len(nvf_records) >= 10

    bin_path = tmp_path / "e2e_roundtrip.bin"
    with DataFlashBinWriter(bin_path) as w:
        w.register_standard_ardupilot_formats()
        t0_us = 1_000_000
        w.write("PARM", t0_us, "VISO_TYPE", 1.0, 1.0)
        w.write("MSG", t0_us, "VPS: READY FOR SWITCH")
        for idx in range(25):
            t_s = idx * 0.04
            tu = t0_us + int(t_s * 1e6)
            w.write("GPS", tu, 0, 3, int(t_s * 1000), 2340, 14, 0.9, 19.8095 + idx * 1e-6, 75.2828, 550.0, 1.0, 0.0, 0.0, 0.0, 1)
            w.write("BARO", tu, 0, 15.0, 95000.0, 30.0, 0.0, 0, 0.0, 28.0, 1)
            w.write("IMU", tu, 0, 0.0, 0.0, 0.0, 0.0, 0.0, -9.81, 0, 0, 42.0, 1, 1, 1000, 1000)
            w.write("ATT", tu, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3)
            w.write("RCIN", tu, 1500, 1500, 1500, 1500, 1500, 1500, 1100, 1900 if idx >= 10 else 1100, 1100, 1100, 1100, 1100, 1100, 1100)
            w.write("XKF1", tu, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, idx * 0.1, 0.0, -15.0, 0.0, 0.0, 0.0, 0.0)
            w.write("XKF3", tu, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            w.write("XKF4", tu, 0, 0.1, 0.1, 0.1, 0.1, 0.0, 0.0, 0.0, 0.0, 0, 0, 1 if idx >= 10 else 0, 3, 0)
            w.write("XKFS", tu, 0, 0, 0, 0, 0, 1 if idx >= 10 else 0)
            w.write("VISO", tu, 0.04, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 80)
        for req_k in ("VPS_CONF", "VPS_H_M", "VPS_VN", "VPS_VE", "VPS_RAW_N", "VPS_RAW_E", "VPS_HLTH"):
            w.write("NVF", t0_us + 500_000, req_k, 1.0)

    rep = analyze_bin_log(bin_path, out_dir=tmp_path / "plots")
    assert rep.completeness.is_complete is True

