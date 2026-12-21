"""Tests for Milestone V5: HealthGate, Ready Indicator, NVF Scheduler, App loop, and .param schema."""

from pathlib import Path
import numpy as np

from vps.app import MinimalVPSApp
from vps.camera.capture import MockYBackend
from vps.config import VPSConfig
from vps.health.gate import GateCode, HealthGate
from vps.health.monitor import PiHealthSnapshot, SupervisorWatchdog
from vps.mavlink.diagnostics import NamedValueFloatScheduler, REQUIRED_NVF_KEYS
from vps.vo.tracker import VOEstimate


def _fake_vo(valid: bool = True, height_valid: bool = True, height_m: float = 12.0, conf: float = 0.85) -> VOEstimate:
    return VOEstimate(
        timestamp_s=10.0,
        dt_s=0.05,
        valid=valid,
        height_valid=height_valid,
        height_m=height_m,
        vel_body_mps=np.array([0.4, -0.1, 0.0]),
        vel_ned_mps=np.array([0.4, -0.1, 0.0]),
        pos_ned_m=np.array([1.2, -0.3, -height_m]),
        num_features=160,
        num_inliers=90,
        inlier_ratio=0.65,
        median_flow_px=4.2,
        confidence=conf,
        keyframe_reset=False,
        status="TRACKING" if valid else "LOW_GROUND_INLIERS",
    )


def _clean_pi_snap(t_s: float) -> PiHealthSnapshot:
    return PiHealthSnapshot(
        timestamp_s=t_s,
        cpu_temp_c=48.0,
        throttled_flags=0x0,
        active_flags=[],
        historical_flags=[],
        cpu_governor="performance",
        load_1m=0.9,
        healthy=True,
        reason="OK",
    )


def test_health_gate_warmup_ready_alert_and_instant_fault_cutoff() -> None:
    wd = SupervisorWatchdog()
    gate = HealthGate(watchdog=wd, min_confidence=0.45, ready_streak_required=4)

    for i in range(4):
        t = 10.0 + i * 0.05
        wd.record_frame(t)
        wd.record_fc_telemetry(t)
        dec = gate.evaluate(_fake_vo(valid=True, conf=0.85), now_s=t, pi_snapshot=_clean_pi_snap(t))
        if i < 3:
            assert dec.allow_send is False
            assert dec.vps_ready is False
            assert dec.state_code == 0.5
        else:
            assert dec.allow_send is True
            assert dec.vps_ready is True
            assert dec.state_code == 1.0
            assert dec.statustext_alert == "VPS: READY FOR SWITCH"

    # Immediate cutoff on low confidence (0 hysteresis on fault!)
    t_bad = 10.25
    wd.record_frame(t_bad)
    wd.record_fc_telemetry(t_bad)
    dec_bad = gate.evaluate(_fake_vo(valid=True, conf=0.20), now_s=t_bad, pi_snapshot=_clean_pi_snap(t_bad))
    assert dec_bad.allow_send is False
    assert dec_bad.vps_ready is False
    assert dec_bad.state_code == 0.0
    assert dec_bad.statustext_alert is not None and "USE GPS" in dec_bad.statustext_alert and len(dec_bad.statustext_alert) <= 50

    # Recovering after outage must signal reset_counter bump on ready re-entry
    bumps = []
    for i in range(4):
        t_rec = 10.30 + i * 0.05
        wd.record_frame(t_rec)
        wd.record_fc_telemetry(t_rec)
        d = gate.evaluate(_fake_vo(valid=True, conf=0.85), now_s=t_rec, pi_snapshot=_clean_pi_snap(t_rec))
        bumps.append(d.bump_reset_counter)
    assert bumps == [False, False, False, True]


def test_named_value_float_scheduler_keys_and_rate_limit() -> None:
    assert all(len(k) <= 10 for k in REQUIRED_NVF_KEYS)
    sched = NamedValueFloatScheduler(max_rate_hz=10.0)
    sched.update_metrics({"VPS_CONF": 0.9, "VPS_BAD_NAN": float("nan")})

    sent_keys = []
    for step in range(46):
        t = step * 0.05  # 20 Hz poll -> scheduler must cap at 10 Hz (~every 2nd tick)
        due = sched.next_due_item(t)
        if due is not None:
            sent_keys.append(due[0])

    # Max 10 Hz over 2.3 seconds -> ~23 packets, cycling cleanly through all REQUIRED_NVF_KEYS
    assert 22 <= len(sent_keys) <= 24
    assert set(REQUIRED_NVF_KEYS).issubset(set(sent_keys))


class _CaptureMav:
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


class _CaptureConn:
    def __init__(self) -> None:
        self.sent = []
        self.mav = _CaptureMav(self.sent)

    def write(self, data: bytes) -> int:
        return len(data)


def test_minimal_vps_app_log_only_vs_active_and_fault_stop() -> None:

    # 1. Default log_only=True MUST emit only HEARTBEAT
    cfg_safe = VPSConfig.from_yaml("config/pi4_imx296.yaml")
    cfg_safe.camera.proc_width = 320
    cfg_safe.camera.proc_height = 240
    app_safe = MinimalVPSApp(cfg_safe, camera_backend=MockYBackend(320, 240, max_frames=8), use_multiprocess_capture=False)
    conn_safe = _CaptureConn()
    app_safe.bridge.attach_connection_sync(conn_safe)
    app_safe.bridge.telemetry.update_attitude(1.0, 0.0, 0.0, 0.0)
    app_safe.bridge.telemetry.update_local_position_ned(1.0, -10.0)
    for i in range(8):
        t_ns = int((1.0 + i * 0.04) * 1e9)
        app_safe.bridge.telemetry.update_attitude(float(t_ns) * 1e-9, 0.0, 0.0, 0.0)
        app_safe.bridge.telemetry.update_local_position_ned(float(t_ns) * 1e-9, -10.0)
        img = np.full((240, 320), 120, dtype=np.uint8)
        app_safe.step_once(img, t_ns, i + 1, pi_snapshot=_clean_pi_snap(float(t_ns) * 1e-9))
    assert all(m.get_type() == "HEARTBEAT" for m in conn_safe.sent)
    assert app_safe.odom_sent_count == 0

    # 2. Active enable_fc_send=True sends READY + ODOMETRY + NVF when healthy, and stops on fault
    cfg_on = VPSConfig.from_yaml("config/pi4_imx296.yaml")
    cfg_on.camera.proc_width = 320
    cfg_on.camera.proc_height = 240
    cfg_on.safety.log_only = False
    cfg_on.safety.enable_fc_send = True

    cam = MockYBackend(320, 240, fps=25.0, max_frames=12)
    cam.open()
    app_on = MinimalVPSApp(cfg_on, camera_backend=cam, use_multiprocess_capture=False)
    conn_on = _CaptureConn()
    app_on.bridge.attach_connection_sync(conn_on)

    try:
        for i in range(10):
            s = cam.read_y_frame()
            assert s is not None
            t_s = s.timestamp_s
            app_on.bridge.telemetry.update_attitude(t_s, 0.0, 0.0, 0.0)
            # Drop height < min_height_m on step 8 & 9 to trigger instant cutoff!
            h_cmd = -10.0 if i < 8 else -0.8
            app_on.bridge.telemetry.update_local_position_ned(t_s, h_cmd)
            app_on.step_once(s.y_plane, s.timestamp_ns, s.seq, pi_snapshot=_clean_pi_snap(t_s))
    finally:
        cam.close()

    types = [m.get_type() for m in conn_on.sent]
    assert "ODOMETRY" in types
    assert "NAMED_VALUE_FLOAT" in types
    assert "STATUSTEXT" in types
    # After step 8 invalid height -> NO additional ODOMETRY sent on steps 8 & 9
    assert app_on.odom_sent_count <= 4  # warmup takes 5 frames (0..4) -> ready on 4..7 (max 4 frames)


def test_ardupilot_param_file_has_verified_keys_and_rc7_switch() -> None:
    txt = Path("config/ardupilot_vps_4_5_7.param").read_text(encoding="utf-8")
    assert "VISO_TYPE,1" in txt
    assert "VISO_ORIENT,0" in txt
    assert "EK3_SRC_OPTIONS,0" in txt
    assert "EK3_SRC1_POSXY,3" in txt
    assert "EK3_SRC2_POSXY,6" in txt
    assert "EK3_SRC2_VELXY,6" in txt
    assert "EK3_SRC2_POSZ,1" in txt
    assert "EK3_SRC2_YAW,1" in txt
    assert "EK3_SRC3_POSXY,6" in txt
    assert "EK3_SRC3_VELXY,6" in txt
    assert "RC7_OPTION,90" in txt
    assert "SERIAL2_PROTOCOL" in txt


def test_vps_gate_codes_txhz_ready_gating_and_rate_limited_statustext() -> None:
    wd = SupervisorWatchdog(max_imu_age_s=0.25, max_frame_gap_s=0.35)
    gate = HealthGate(watchdog=wd, min_confidence=0.45, ready_streak_required=2, min_ready_tx_hz=15.0)
    t = 5.0
    wd.record_frame(t)
    wd.record_fc_telemetry(t)
    snap = _clean_pi_snap(t)
    vo_ok = _fake_vo(valid=True, height_m=10.0, conf=0.9)

    assert gate.evaluate(vo_ok, now_s=t, pi_snapshot=snap, fc_send_enabled=False).gate_code == GateCode.SEND_FLAG_OFF
    assert gate.evaluate(vo_ok, now_s=t, pi_snapshot=snap, has_attitude=False).gate_code == GateCode.NO_FC_ATTITUDE
    assert gate.evaluate(vo_ok, now_s=t, pi_snapshot=snap, has_attitude=True, has_gyro=False).gate_code == GateCode.NO_FC_GYRO
    assert gate.evaluate(vo_ok, now_s=t, pi_snapshot=snap, has_attitude=True, has_gyro=True, has_height=False).gate_code == GateCode.NO_FC_HEIGHT
    assert gate.evaluate(vo_ok, now_s=t, pi_snapshot=snap, has_attitude=True, has_gyro=True, has_height=True, telem_too_old=True).gate_code == GateCode.TELEMETRY_TOO_OLD
    d_low = gate.evaluate(vo_ok, now_s=t, pi_snapshot=snap, height_m=0.04, min_height_m=2.0)
    assert d_low.gate_code == GateCode.HEIGHT_BELOW_MIN
    assert d_low.reason == "HEIGHT_BELOW_MIN 0.04 < 2.00 m"
    assert gate.evaluate(vo_ok, now_s=t, pi_snapshot=snap, height_m=95.0, max_height_m=80.0).reason == "HEIGHT_ABOVE_MAX 95.00 > 80.00 m"
    d_old = gate.evaluate(
        vo_ok,
        now_s=t,
        pi_snapshot=snap,
        has_attitude=True,
        has_gyro=True,
        has_height=True,
        telem_too_old=True,
        att_age_s=0.70,
        gyro_age_s=0.10,
        height_age_s=0.10,
        max_imu_age_s=0.50,
    )
    assert d_old.gate_code == GateCode.TELEMETRY_TOO_OLD
    assert "0.70>0.50s" in d_old.reason
    assert gate.evaluate(_fake_vo(valid=False, conf=0.1), now_s=t, pi_snapshot=snap).gate_code == GateCode.LOW_INLIERS
    assert gate.evaluate(vo_ok, now_s=t, pi_snapshot=snap, bench_armed_lockout=True).gate_code == GateCode.BENCH_ARMED_LOCKOUT
    assert gate.evaluate(vo_ok, now_s=t, pi_snapshot=snap, last_send_ok=False).gate_code == GateCode.SEND_ERROR

    # Missing frame check
    wd_empty = SupervisorWatchdog()
    g_empty = HealthGate(watchdog=wd_empty, min_confidence=0.45, ready_streak_required=2)
    assert g_empty.evaluate(None, now_s=t, pi_snapshot=snap).gate_code == GateCode.NO_FRAMES

    # READY FOR SWITCH MUST stay suppressed until tx_hz >= min_ready_tx_hz and tx_count >= 2
    wd2 = SupervisorWatchdog()
    g2 = HealthGate(watchdog=wd2, min_confidence=0.45, ready_streak_required=2, min_ready_tx_hz=15.0)
    for k in range(3):
        tk = 10.0 + k * 0.05
        wd2.record_frame(tk)
        wd2.record_fc_telemetry(tk)
        d = g2.evaluate(vo_ok, now_s=tk, pi_snapshot=_clean_pi_snap(tk), tx_hz=5.0, tx_count=2)
        assert d.vps_ready is False
        assert d.statustext_alert != "VPS: READY FOR SWITCH"

    t_ok = 10.20
    wd2.record_frame(t_ok)
    wd2.record_fc_telemetry(t_ok)
    d_ready = g2.evaluate(vo_ok, now_s=t_ok, pi_snapshot=_clean_pi_snap(t_ok), tx_hz=20.0, tx_count=5)
    assert d_ready.gate_code == GateCode.OPEN
    assert d_ready.vps_ready is True
    assert d_ready.statustext_alert == "VPS: READY FOR SWITCH"

    # 2 Hz hysteresis: small dip to 23.5 Hz (< 24.0, >= 22.0) must NOT chatter TX_LOW once steady at >= 24 Hz
    wd3 = SupervisorWatchdog()
    g3 = HealthGate(watchdog=wd3, min_confidence=0.45, ready_streak_required=2, min_ready_tx_hz=24.0)
    for k in range(3):
        tk = 20.0 + k * 0.05
        wd3.record_frame(tk)
        wd3.record_fc_telemetry(tk)
        g3.evaluate(vo_ok, now_s=tk, pi_snapshot=_clean_pi_snap(tk), tx_hz=29.0, tx_count=5 + k)
    wd3.record_frame(20.15)
    wd3.record_fc_telemetry(20.15)
    d_dip = g3.evaluate(vo_ok, now_s=20.15, pi_snapshot=_clean_pi_snap(20.15), tx_hz=23.5, tx_count=8)
    assert d_dip.vps_ready is True
    wd3.record_frame(20.20)
    wd3.record_fc_telemetry(20.20)
    d_drop = g3.evaluate(vo_ok, now_s=20.20, pi_snapshot=_clean_pi_snap(20.20), tx_hz=21.0, tx_count=9)
    assert d_drop.vps_ready is False
    assert d_drop.allow_send is True
    assert "TX_LOW" in d_drop.reason
    assert d_drop.statustext_alert is not None and "NOT READY" in d_drop.statustext_alert


def test_sysid_adoption_stream_rates_and_bench_fake_height_armed_lockout(tmp_path) -> None:
    import io
    from pymavlink.dialects.v20 import ardupilotmega as mavlink2

    def _wire_msg(enc, raw_msg):
        raw = raw_msg.pack(enc)
        parser = mavlink2.MAVLink(io.BytesIO())
        parsed = None
        for i in range(len(raw)):
            parsed = parser.parse_char(raw[i : i + 1])
        return parsed

    cfg = VPSConfig.from_yaml("config/pi4_imx296.yaml")
    cfg.camera.proc_width = 320
    cfg.camera.proc_height = 240
    cfg.safety.log_only = False
    cfg.safety.enable_fc_send = True
    cfg.safety.bench_fake_height_m = 4.0
    cfg.pipeline.log_dir = str(tmp_path / "logs")

    cam = MockYBackend(320, 240, fps=25.0, max_frames=20)
    cam.open()
    app = MinimalVPSApp(cfg, camera_backend=cam, use_multiprocess_capture=False)
    conn = _CaptureConn()
    app.bridge.attach_connection_sync(conn)

    # Simulate FC HEARTBEAT with SYSID_THISMAV = 8, DISARMED -> Pi must adopt srcSystem=8
    enc8 = mavlink2.MAVLink(io.BytesIO(), srcSystem=8, srcComponent=mavlink2.MAV_COMP_ID_AUTOPILOT1)
    hb_disarmed = _wire_msg(
        enc8,
        enc8.heartbeat_encode(
            mavlink2.MAV_TYPE_QUADROTOR,
            mavlink2.MAV_AUTOPILOT_ARDUPILOTMEGA,
            0,
            0,
            mavlink2.MAV_STATE_STANDBY,
        ),
    )
    app.bridge.handle_incoming_message(hb_disarmed, rx_mono_ns=1_000_000_000)
    assert app.bridge.detected_fc_sysid == 8
    assert cfg.mavlink.source_system == 8

    try:
        for i in range(8):
            s = cam.read_y_frame()
            assert s is not None
            t_s = s.timestamp_s
            app.bridge.telemetry.update_heartbeat(t_s, is_armed=False, custom_mode=5, fc_sysid=8)
            app.bridge.telemetry.update_attitude(t_s, 0.0, 0.0, 0.0, gyro_rpy=np.array([0.01, -0.01, 0.0]))
            # Notice NO FC height fed -> bench fake height (4.0m) fills height ONLY while disarmed!
            _, dec = app.step_once(s.y_plane, s.timestamp_ns, s.seq, pi_snapshot=_clean_pi_snap(t_s))
        rates = app.bridge.telemetry.get_stream_rates_hz(now_s=s.timestamp_s)
        assert rates["att_hz"] > 15.0
        assert rates["gyro_hz"] > 15.0
        assert rates["height_hz"] == 0.0
        assert dec.gate_code == GateCode.OPEN
        assert app.odom_sent_count >= 2
        nvf_names = {
            (m.name.decode("ascii", errors="ignore").strip("\x00 ") if isinstance(m.name, bytes) else str(m.name).strip("\x00 "))
            for m in conn.sent
            if m.get_type() == "NAMED_VALUE_FLOAT"
        }
        assert "VPS_GATE" in nvf_names
        assert "VPS_TXN" in nvf_names

        # Now ARM the FC! Bench fake height MUST lock out immediately and request loop stop
        sent_before = app.odom_sent_count
        s_arm = cam.read_y_frame()
        assert s_arm is not None
        hb_armed = _wire_msg(
            enc8,
            enc8.heartbeat_encode(
                mavlink2.MAV_TYPE_QUADROTOR,
                mavlink2.MAV_AUTOPILOT_ARDUPILOTMEGA,
                mavlink2.MAV_MODE_FLAG_SAFETY_ARMED,
                5,
                mavlink2.MAV_STATE_ACTIVE,
            ),
        )
        app.bridge.handle_incoming_message(hb_armed, rx_mono_ns=s_arm.timestamp_ns)
        app.bridge.telemetry.update_attitude(s_arm.timestamp_s, 0.0, 0.0, 0.0, gyro_rpy=np.zeros(3))
        _, dec_armed = app.step_once(s_arm.y_plane, s_arm.timestamp_ns, s_arm.seq, pi_snapshot=_clean_pi_snap(s_arm.timestamp_s))
        assert dec_armed.gate_code == GateCode.BENCH_ARMED_LOCKOUT
        assert dec_armed.allow_send is False
        assert app.odom_sent_count == sent_before
        assert app._running is False
    finally:
        cam.close()


def test_bench_mode_cli_and_synthetic_odom_camera_independent(tmp_path) -> None:
    import io
    from pymavlink.dialects.v20 import ardupilotmega as mavlink2
    from vps.cli import build_parser, resolve_config

    parser = build_parser()
    args = parser.parse_args(
        ["--config", "config/pi4_imx296.yaml", "--enable-fc-send", "--bench-height", "3.5", "--synthetic-odom"]
    )
    cfg = resolve_config(args)
    assert cfg.safety.bench_fake_height_m == 3.5
    assert cfg.safety.synthetic_odom is True
    assert cfg.safety.enable_fc_send is True
    cfg.pipeline.log_dir = str(tmp_path / "logs")

    # Test synthetic ODOMETRY without opening any camera backend (y_plane=None)
    app = MinimalVPSApp(cfg, camera_backend=None, use_multiprocess_capture=False)
    conn = _CaptureConn()
    app.bridge.attach_connection_sync(conn)
    enc8 = mavlink2.MAVLink(io.BytesIO(), srcSystem=8, srcComponent=mavlink2.MAV_COMP_ID_AUTOPILOT1)
    hb_raw = enc8.heartbeat_encode(
        mavlink2.MAV_TYPE_QUADROTOR, mavlink2.MAV_AUTOPILOT_ARDUPILOTMEGA, 0, 0, mavlink2.MAV_STATE_STANDBY
    ).pack(enc8)
    p = mavlink2.MAVLink(io.BytesIO())
    hb_msg = [p.parse_char(hb_raw[i : i + 1]) for i in range(len(hb_raw))][-1]
    app.bridge.handle_incoming_message(hb_msg, rx_mono_ns=1_000_000_000)

    snap = _clean_pi_snap(1.0)
    odoms = []
    for k in range(10):
        t_s = 1.0 + k * 0.05
        app.bridge.telemetry.update_heartbeat(t_s, is_armed=False, custom_mode=5, fc_sysid=8)
        app.bridge.telemetry.update_attitude(t_s, 0.0, 0.0, 0.0, gyro_rpy=np.zeros(3))
        before = len(conn.sent)
        vo_est, dec = app.step_once(None, int(t_s * 1e9), k + 1, pi_snapshot=_clean_pi_snap(t_s))
        for m in conn.sent[before:]:
            if m.get_type() == "ODOMETRY":
                odoms.append(m)

    assert len(odoms) >= 4
    # Synthetic slow motion pattern should have non-zero horizontal velocity and ~3.5m height (-3.5 NED z)
    assert any(abs(m.vx) > 0.05 or abs(m.vy) > 0.05 for m in odoms)
    assert all(abs(m.z - (-3.5)) < 1e-4 for m in odoms)
    nvf_keys = {
        (m.name.decode("ascii", errors="ignore").strip("\x00 ") if isinstance(m.name, bytes) else str(m.name).strip("\x00 "))
        for m in conn.sent
        if m.get_type() == "NAMED_VALUE_FLOAT"
    }
    assert {"VPS_TXN", "VPS_TXHZ", "VPS_MAV2", "VPS_GATE"}.issubset(nvf_keys)


def test_unrestricted_mode_sends_odometry_at_ground_height_and_low_conf(tmp_path) -> None:
    from vps.cli import build_parser, resolve_config

    parser = build_parser()
    args = parser.parse_args(["--config", "config/pi4_imx296.yaml", "--enable-fc-send", "--unrestricted"])
    cfg = resolve_config(args)
    assert cfg.safety.unrestricted_fc_send is True
    cfg.camera.proc_width = 320
    cfg.camera.proc_height = 240
    cfg.pipeline.log_dir = str(tmp_path / "logs")

    cam = MockYBackend(320, 240, fps=25.0, max_frames=8)
    cam.open()
    app = MinimalVPSApp(cfg, camera_backend=cam, use_multiprocess_capture=False)
    conn = _CaptureConn()
    app.bridge.attach_connection_sync(conn)

    try:
        for idx in range(5):
            s = cam.read_y_frame()
            assert s is not None
            app.bridge.telemetry.update_attitude(s.timestamp_s, 0.0, 0.0, 0.0, gyro_rpy=np.zeros(3))
            app.bridge.telemetry.update_local_position_ned(s.timestamp_s, 0.25)  # negative/low bench height -0.25m
            _, dec = app.step_once(s.y_plane, s.timestamp_ns, s.seq, pi_snapshot=_clean_pi_snap(s.timestamp_s))
            assert dec.allow_send is True
            assert dec.gate_code == GateCode.OPEN
        assert app.odom_sent_count == 5
    finally:
        cam.close()


def test_disconnected_link_blocks_even_in_unrestricted_and_empty_lifecycle_ok(tmp_path) -> None:
    from vps.cli import build_parser, resolve_config

    log_dir = tmp_path / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    # Pre-create empty 0-byte lifecycle file matching observed Pi state
    (log_dir / "vps_lifecycle.json").write_text("", encoding="utf-8")

    parser = build_parser()
    args = parser.parse_args(["--config", "config/pi4_imx296.yaml", "--enable-fc-send", "--unrestricted"])
    cfg = resolve_config(args)
    cfg.camera.proc_width = 320
    cfg.camera.proc_height = 240
    cfg.pipeline.log_dir = str(log_dir)

    cam = MockYBackend(320, 240, fps=25.0, max_frames=5)
    cam.open()
    app = MinimalVPSApp(cfg, camera_backend=cam, use_multiprocess_capture=False)
    app._run_started = True
    app._record_lifecycle_start()
    try:
        for _ in range(3):
            s = cam.read_y_frame()
            assert s is not None
            _, dec = app.step_once(s.y_plane, s.timestamp_ns, s.seq, pi_snapshot=_clean_pi_snap(s.timestamp_s))
            assert dec.allow_send is False
            assert dec.vps_ready is False
            assert dec.gate_code == GateCode.SEND_ERROR
            assert "LINK_DISCONNECTED" in dec.reason
        app._record_lifecycle_update(clean_shutdown=True)
        saved = (log_dir / "vps_lifecycle.json").read_text(encoding="utf-8")
        assert '"clean_shutdown": true' in saved
    finally:
        cam.close()


def test_ready_heartbeat_reannounces_every_5s_and_boot_thr_alive_emitted(tmp_path) -> None:
    import json
    from vps.cli import build_parser, resolve_config

    wd = SupervisorWatchdog(max_imu_age_s=0.5, max_frame_gap_s=0.35)
    gate = HealthGate(wd, min_confidence=0.4, ready_streak_required=2, ready_heartbeat_s=5.0)
    alerts = []
    for i, t in enumerate([1.0, 1.1, 3.0, 6.2]):
        wd.record_frame(t)
        wd.record_fc_telemetry(t)
        dec = gate.evaluate(_fake_vo(valid=True, conf=0.9), now_s=t, pi_snapshot=_clean_pi_snap(t))
        if dec.statustext_alert:
            alerts.append((t, dec.statustext_alert))
    assert alerts == [(1.1, "VPS: READY FOR SWITCH"), (6.2, "VPS: READY FOR SWITCH")]

    log_dir = tmp_path / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "vps_lifecycle.json").write_text(
        json.dumps({"boot_count": 2, "clean_shutdown": False, "fault_reason": "camera_stall"}),
        encoding="utf-8",
    )
    parser = build_parser()
    args = parser.parse_args(["--config", "config/pi4_imx296.yaml", "--enable-fc-send"])
    cfg = resolve_config(args)
    cfg.camera.proc_width = 320
    cfg.camera.proc_height = 240
    cfg.pipeline.log_dir = str(log_dir)

    cam = MockYBackend(320, 240, fps=25.0, max_frames=30)
    cam.open()
    app = MinimalVPSApp(cfg, camera_backend=cam, use_multiprocess_capture=False)
    conn = _CaptureConn()
    app.bridge.attach_connection_sync(conn)
    app._run_started = True
    app._record_lifecycle_start()
    try:
        assert app.boot_count == 3
        assert app.startup_reason == "camera_stall"
        for _ in range(25):
            s = cam.read_y_frame()
            assert s is not None
            app.bridge.telemetry.update_attitude(s.timestamp_s, 0.0, 0.0, 0.0, gyro_rpy=np.zeros(3))
            app.bridge.telemetry.update_local_position_ned(s.timestamp_s, -10.0)
            app.step_once(s.y_plane, s.timestamp_ns, s.seq, pi_snapshot=_clean_pi_snap(s.timestamp_s))

        statustexts = [
            (m.text.decode("ascii", errors="ignore") if isinstance(m.text, bytes) else str(m.text)).strip("\x00")
            for m in conn.sent
            if m.get_type() == "STATUSTEXT"
        ]
        assert any("VPS BOOT #3: camera_stall" in st for st in statustexts)

        nvf_vals = {}
        for m in conn.sent:
            if m.get_type() == "NAMED_VALUE_FLOAT":
                nm = (m.name.decode("ascii", errors="ignore") if isinstance(m.name, bytes) else str(m.name)).strip("\x00")
                nvf_vals.setdefault(nm, []).append(float(m.value))
        assert nvf_vals.get("VPS_BOOT") == [3.0] or all(v == 3.0 for v in nvf_vals["VPS_BOOT"])
        assert "VPS_THR" in nvf_vals
        assert "VPS_ALIVE" in nvf_vals and nvf_vals["VPS_ALIVE"][-1] >= 1.0
    finally:
        cam.close()


def test_rotating_local_log_captures_exception_traceback(tmp_path) -> None:
    import logging
    from vps.cli import _setup_local_rotating_log

    log_dir = tmp_path / "rot_logs"
    lp = _setup_local_rotating_log(log_dir)
    try:
        try:
            raise ValueError("synthetic crash trace test")
        except ValueError:
            logging.getLogger("VPS.Test").exception("Simulated failure")
        for h in logging.getLogger().handlers:
            h.flush()
        txt = lp.read_text(encoding="utf-8")
        assert "Simulated failure" in txt
        assert "ValueError: synthetic crash trace test" in txt
    finally:
        root = logging.getLogger()
        for h in list(root.handlers):
            if getattr(h, "_vps_rotating_local", False):
                root.removeHandler(h)
                h.close()


