"""Unit and SITL integration tests for Milestone V4 (MAVLink I/O, time sync, frame alignment)."""

import math
import numpy as np
from pymavlink import mavutil
from pymavlink.dialects.v20 import ardupilotmega as mavlink2

from vps.config import HeightConfig, MAVLinkConfig, SafetyConfig
from vps.mavlink.bridge import ClockSyncEstimator, FCTelemetryBuffer, MAVLink2Bridge
from vps.mavlink.frame_alignment import FrameAligner
from vps.sim.sitl_harness import compare_options_a_vs_b


class _CaptureConn:
    def __init__(self) -> None:
        self.sent = []
        self.mav = _CaptureMav(self.sent)

    def write(self, data: bytes) -> int:
        return len(data)


class _CaptureMav:
    def __init__(self, out_list) -> None:
        self._out = out_list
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


def test_clock_sync_system_time_and_timesync_offset() -> None:
    cs = ClockSyncEstimator(initial_latency_ms=30.0)
    assert cs.is_synced is False

    # Pi mono = 100s, FC boot = 5s -> offset = -95s = -95_000_000 us
    cs.update_from_system_time(fc_boot_ms=5000, rx_mono_ns=100_000_000_000)
    assert cs.is_synced is True
    assert abs(cs.to_fc_time_us(101_000_000_000) - 6_000_000) <= 5000

    # Higher precision TIMESYNC echo (RTT = 4ms -> 4_000_000 ns)
    rtt_ms = cs.update_from_timesync(
        tc1_ns=7_002_000_000,
        ts1_ns=102_000_000_000,
        rx_mono_ns=102_004_000_000,
    )
    assert rtt_ms is not None and abs(rtt_ms - 4.0) < 0.1
    cs.record_pipeline_latency(capture_mono_ns=102_000_000_000, send_mono_ns=102_028_000_000)
    assert abs(cs.recommended_viso_delay_ms() - 28.0) < 0.1

    # FC time_boot_ms maps cleanly back to Pi monotonic time despite USB burst arrival jitter
    assert abs(cs.boot_ms_to_pi_mono_s(7000, fallback_pi_s=102.020) - 102.0) < 0.005
    # Out-of-range (>0.25s) FC reboot jump falls back safely to Pi receipt time
    assert abs(cs.boot_ms_to_pi_mono_s(100, fallback_pi_s=102.020) - 102.020) < 1e-9


def test_fc_telemetry_buffer_height_and_yaw_interpolation() -> None:
    buf = FCTelemetryBuffer(HeightConfig(source="fc_ekf", min_height_m=2.0, max_height_m=80.0, max_height_age_s=0.5))

    # Rangefinder updates MUST be ignored when height.source == 'fc_ekf'
    buf.update_distance_sensor(10.0, 999)
    assert buf.get_height(10.0) is None

    buf.update_local_position_ned(10.0, -14.5)
    assert abs(buf.get_height(10.1) - 14.5) < 1e-6
    assert buf.get_height(10.8) is None  # Stale > max_height_age_s

    # Yaw wrap interpolation across +/- pi
    buf.update_attitude(10.0, 0.0, 0.0, math.radians(175.0))
    buf.update_attitude(10.2, 0.0, 0.0, math.radians(-175.0))
    interp = buf.interpolate_attitude(10.1)
    assert interp is not None
    assert abs(abs(math.degrees(interp[2])) - 180.0) < 1e-4


def test_frame_aligner_option_a_vs_option_b_and_no_rc_freeze() -> None:
    align_a = FrameAligner(mode="velocity_only")
    res_a = align_a.align(
        vo_raw_pos_ned=np.array([12.0, -5.0, -15.0]),
        height_m=15.0,
        gps_raw_lat_deg=19.8096,
        gps_raw_lon_deg=75.2829,
        gps_fix_type=3,
        gps_eph_m=1.0,
        vps_source_active=True,
    )
    assert res_a.pos_std_m >= 50.0
    assert np.allclose(res_a.pos_ned_m, [0.0, 0.0, -15.0])

    # Option B: align strictly from RAW GPS origin, freeze once active (and freeze if switch unknown!)
    align_b = FrameAligner(mode="raw_gps_anchor", home_lat_deg=19.809500, home_lon_deg=75.282800)
    res_b1 = align_b.align(
        vo_raw_pos_ned=np.array([2.0, 1.0, -15.0]),
        height_m=15.0,
        gps_raw_lat_deg=19.809590,  # ~10 m North
        gps_raw_lon_deg=75.282800,
        gps_fix_type=3,
        gps_eph_m=1.0,
        vps_source_active=False,  # Set 1 GPS: aligns anchor = 10 - 2 = 8m N
    )
    assert res_b1.anchor_frozen is False
    saved_anchor = res_b1.anchor_offset_ne_m.copy()

    # Flip to Set 2 VPS -> anchor MUST freeze even if GPS later glitches or drifts 50m!
    res_b2 = align_b.align(
        vo_raw_pos_ned=np.array([5.0, 1.0, -15.0]),
        height_m=15.0,
        gps_raw_lat_deg=19.810500,  # large GPS jump ignored when frozen!
        gps_raw_lon_deg=75.282800,
        gps_fix_type=3,
        gps_eph_m=1.0,
        vps_source_active=True,
    )
    assert res_b2.anchor_frozen is True
    assert np.allclose(res_b2.anchor_offset_ne_m, saved_anchor)
    assert np.allclose(res_b2.pos_ned_m[:2], [5.0 + saved_anchor[0], 1.0 + saved_anchor[1]])

    # Even with switch state unknown (None), Option B locks once cleanly without loop feedback
    align_b_nosw = FrameAligner(mode="raw_gps_anchor", home_lat_deg=19.809500, home_lon_deg=75.282800)
    r_unk = align_b_nosw.align(
        vo_raw_pos_ned=np.array([0.0, 0.0, -15.0]),
        height_m=15.0,
        gps_raw_lat_deg=19.809590,
        gps_raw_lon_deg=75.282800,
        gps_fix_type=3,
        gps_eph_m=1.0,
        vps_source_active=None,
    )
    assert r_unk.anchor_frozen is True

    # FC EKF Origin inference (GLOBAL_POSITION_INT - LOCAL_POSITION_NED) & home alignment
    buf_orig = FCTelemetryBuffer(HeightConfig())
    # Drone is 20m North, 10m East of true EKF Origin (19.809500, 75.282800)
    origin_lat, origin_lon = 19.809500, 75.282800
    gpi_lat = origin_lat + math.degrees(20.0 / 6378137.0)
    gpi_lon = origin_lon + math.degrees(10.0 / (6378137.0 * math.cos(math.radians(origin_lat))))
    buf_orig.update_local_position_ned(5.0, -15.0, x_n=20.0, y_e=10.0)
    buf_orig.update_global_position_int(5.05, 15000, lat_deg=gpi_lat, lon_deg=gpi_lon)
    inferred = buf_orig.get_fc_origin()
    assert inferred is not None
    assert abs(inferred[0] - origin_lat) < 1e-6
    assert abs(inferred[1] - origin_lon) < 1e-6

    # FrameAligner starting at shifted provisional GPS home snaps cleanly onto true FC origin
    align_shift = FrameAligner(mode="raw_gps_anchor")
    align_shift.align(
        vo_raw_pos_ned=np.array([0.0, 0.0, -15.0]),
        height_m=15.0,
        gps_raw_lat_deg=origin_lat + math.degrees(5.0 / 6378137.0),
        gps_raw_lon_deg=origin_lon,
        gps_fix_type=3,
        gps_eph_m=1.0,
        vps_source_active=False,
    )
    align_shift.set_fc_origin(origin_lat, origin_lon)
    r_synced = align_shift.align(
        vo_raw_pos_ned=np.array([15.0, 10.0, -15.0]),
        height_m=15.0,
        gps_raw_lat_deg=gpi_lat,
        gps_raw_lon_deg=gpi_lon,
        gps_fix_type=3,
        gps_eph_m=1.0,
        vps_source_active=True,
    )
    assert abs(r_synced.pos_ned_m[0] - 20.0) < 0.05
    assert abs(r_synced.pos_ned_m[1] - 10.0) < 0.05


def test_mavlink2_bridge_odometry_packets_and_safety_gating() -> None:
    conn_safe = _CaptureConn()
    bridge_off = MAVLink2Bridge(
        MAVLinkConfig(),
        HeightConfig(),
        SafetyConfig(log_only=True, enable_fc_send=False),
    )
    bridge_off.attach_connection_sync(conn_safe)
    assert bridge_off.send_heartbeat() is True
    assert bridge_off.send_odometry(
        1_000_000_000,
        FrameAligner("raw_gps_anchor").align(np.zeros(3), 10.0),
        np.zeros(3),
        np.zeros(3),
        0.9,
    ) is False
    assert [m.get_type() for m in conn_safe.sent] == ["HEARTBEAT"]

    conn_on = _CaptureConn()
    bridge_on = MAVLink2Bridge(
        MAVLinkConfig(),
        HeightConfig(),
        SafetyConfig(log_only=False, enable_fc_send=True),
    )
    bridge_on.attach_connection_sync(conn_on)
    aligned = FrameAligner("raw_gps_anchor").align(np.array([1.5, -2.0, -12.0]), 12.0)
    ok = bridge_on.send_odometry(
        capture_mono_ns=2_000_000_000,
        aligned_pose=aligned,
        vel_body_mps=np.array([1.2, -0.3, 0.0]),
        attitude_rpy_rad=np.array([0.01, -0.04, 0.25]),
        confidence=0.88,
    )
    assert ok is True
    msg = conn_on.sent[-1]
    assert msg.get_type() == "ODOMETRY"
    assert msg.frame_id == mavutil.mavlink.MAV_FRAME_LOCAL_FRD
    assert msg.child_frame_id == mavutil.mavlink.MAV_FRAME_BODY_FRD
    assert all(math.isfinite(x) for x in msg.pose_covariance)
    assert all(math.isfinite(x) for x in msg.velocity_covariance)
    assert msg.quality == 88

    # Must refuse NaNs safely
    bad_sent = bridge_on.send_odometry(
        2_100_000_000, aligned, np.array([float("nan"), 0.0, 0.0]), np.zeros(3), 0.9
    )
    assert bad_sent is False


def test_bridge_connect_retries_when_serial_port_missing_and_handles_send_oserror(tmp_path) -> None:
    missing_port = str(tmp_path / "nonexistent_ttyACM0")
    bridge = MAVLink2Bridge(
        MAVLinkConfig(connection_string=missing_port, baudrate=115200),
        HeightConfig(),
        SafetyConfig(log_only=True, enable_fc_send=False),
    )
    # Must NOT raise on missing port at startup; retries in background cleanly
    bridge.connect()
    assert bridge._running is True
    assert bridge.send_heartbeat() is False  # returns False safely while disconnected
    bridge.close()

    # Simulate OSError during send (USB disconnect mid-flight) -> returns False without crashing
    class _BrokenMav:
        def heartbeat_send(self, *args, **kwargs):
            raise OSError("USB device disconnected")

    class _BrokenConn:
        def __init__(self):
            self.mav = _BrokenMav()
        def write(self, data):
            raise OSError("USB device disconnected")

    b2 = MAVLink2Bridge(MAVLinkConfig(), HeightConfig(), SafetyConfig(log_only=True, enable_fc_send=False))
    b2.attach_connection_sync(_BrokenConn())
    assert b2.send_heartbeat() is False


def test_sitl_options_a_vs_b_comparison_smooth_switch_and_under_five_percent() -> None:
    rep = compare_options_a_vs_b()
    a, b = rep.option_a, rep.option_b

    assert a.odom_sent_count > 800
    assert b.odom_sent_count > 800
    assert abs(b.switch_to_vps_s - 8.0) < 0.2
    assert abs(b.switch_to_gps_s - 48.0) < 0.2
    assert b.switch_transient_step_m < 1.5
    assert b.hover_hold_drift_m < 1.0
    assert b.vps_leg_rmse_2d_m < 2.5
    assert b.final_vps_err_pct_of_dist < 5.0
    assert b.vps_leg_rmse_2d_m <= a.vps_leg_rmse_2d_m + 0.5


def test_real_pymavlink_odometry_and_nvf_wire_encode_decode() -> None:
    """Ensure unmocked pymavlink MAVLink2 encoder produces valid 0xFD ODOMETRY (#331) frames."""
    import io
    import os

    os.environ["MAVLINK20"] = "1"
    mavutil.set_dialect("ardupilotmega")

    wire_buf = io.BytesIO()

    class _RealWireConn:
        def __init__(self) -> None:
            self.mav = mavutil.mavlink.MAVLink(wire_buf, srcSystem=1, srcComponent=197)

        def write(self, data: bytes) -> int:
            return wire_buf.write(data)

    bridge = MAVLink2Bridge(
        MAVLinkConfig(),
        HeightConfig(),
        SafetyConfig(log_only=False, enable_fc_send=True),
    )
    bridge.attach_connection_sync(_RealWireConn())

    aligned = FrameAligner("raw_gps_anchor").align(np.array([2.5, -1.5, -10.0]), 10.0)
    assert bridge.send_heartbeat() is True
    assert bridge.send_statustext("VPS: READY FOR SWITCH") is True
    assert bridge.send_named_value_float("VPS_CONF", 0.91) is True
    assert bridge.send_odometry(
        capture_mono_ns=3_000_000_000,
        aligned_pose=aligned,
        vel_body_mps=np.array([0.8, -0.2, 0.0]),
        attitude_rpy_rad=np.array([0.02, -0.03, 0.5]),
        confidence=0.91,
    ) is True

    raw = wire_buf.getvalue()
    assert raw[0] == 0xFD  # MAVLink 2 start-of-frame
    parser = mavutil.mavlink.MAVLink(io.BytesIO())
    decoded = []
    for i in range(len(raw)):
        m = parser.parse_char(raw[i : i + 1])
        if m is not None:
            decoded.append(m)

    types = [m.get_type() for m in decoded]
    assert types == ["HEARTBEAT", "STATUSTEXT", "NAMED_VALUE_FLOAT", "ODOMETRY"]
    odom = decoded[-1]
    assert odom.frame_id == mavutil.mavlink.MAV_FRAME_LOCAL_FRD
    assert odom.child_frame_id == mavutil.mavlink.MAV_FRAME_BODY_FRD
    assert odom.estimator_type == mavutil.mavlink.MAV_ESTIMATOR_TYPE_VIO
    assert odom.quality == 91


def test_udp_mirror_forwards_verified_vio_packets_and_respects_log_only() -> None:
    import io
    import socket

    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.bind(("127.0.0.1", 0))
    rx.settimeout(1.0)
    port = rx.getsockname()[1]

    class _DummyMav:
        def heartbeat_send(self, *args, **kwargs):
            return None

        def statustext_send(self, *args, **kwargs):
            return None

        def named_value_float_send(self, *args, **kwargs):
            return None

        def odometry_send(self, *args, **kwargs):
            return None

    class _DummyConn:
        def __init__(self) -> None:
            self.mav = _DummyMav()

        def write(self, data: bytes) -> int:
            return len(data)

    try:
        # Probe whether sandbox allows local UDP sendto; fall back to in-memory sink if sandboxed
        probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sandbox_blocks_udp = False
        try:
            probe.sendto(b"p", ("127.0.0.1", port))
            rx.recvfrom(64)
        except OSError:
            sandbox_blocks_udp = True
        finally:
            probe.close()

        # 1. log_only=True must NOT send ODOMETRY/NVF/STATUSTEXT to UDP mirror either
        b_safe = MAVLink2Bridge(
            MAVLinkConfig(udp_mirror_target=f"127.0.0.1:{port}"),
            HeightConfig(),
            SafetyConfig(log_only=True, enable_fc_send=False),
        )
        cap_safe = io.BytesIO()
        if sandbox_blocks_udp and b_safe._mirror_mav is not None:
            b_safe._mirror_mav.file = cap_safe
        b_safe.attach_connection_sync(_DummyConn())
        assert b_safe.send_statustext("BLOCKED") is False
        assert b_safe.send_named_value_float("VPS_CONF", 0.5) is False
        b_safe.close()
        assert cap_safe.getvalue() == b""

        # 2. enable_fc_send=True sends STATUSTEXT, NAMED_VALUE_FLOAT, ODOMETRY via mirror
        b_on = MAVLink2Bridge(
            MAVLinkConfig(udp_mirror_target=f"127.0.0.1:{port}"),
            HeightConfig(),
            SafetyConfig(log_only=False, enable_fc_send=True),
        )
        cap_on = io.BytesIO()
        if sandbox_blocks_udp and b_on._mirror_mav is not None:
            b_on._mirror_mav.file = cap_on
        b_on.attach_connection_sync(_DummyConn())
        aligned = FrameAligner("raw_gps_anchor").align(np.array([1.0, 2.0, -5.0]), 5.0)
        assert b_on.send_statustext("VPS: READY FOR SWITCH") is True
        assert b_on.send_named_value_float("VPS_CONF", 0.88) is True
        assert b_on.send_odometry(1_000_000_000, aligned, np.array([0.2, 0.0, 0.0]), np.zeros(3), 0.88) is True
        b_on.close()

        parser = mavutil.mavlink.MAVLink(io.BytesIO())
        seen = []
        if sandbox_blocks_udp:
            raw = cap_on.getvalue()
            for i in range(len(raw)):
                m = parser.parse_char(raw[i : i + 1])
                if m is not None:
                    seen.append(m.get_type())
        else:
            for _ in range(3):
                pkt, _ = rx.recvfrom(4096)
                for i in range(len(pkt)):
                    m = parser.parse_char(pkt[i : i + 1])
                    if m is not None:
                        seen.append(m.get_type())
        assert seen == ["STATUSTEXT", "NAMED_VALUE_FLOAT", "ODOMETRY"]
    finally:
        rx.close()


def test_bridge_resets_conn_after_repeated_oserror_and_tightens_anchored_z_cov() -> None:
    class _BrokenMav:
        def heartbeat_send(self, *args, **kwargs):
            raise OSError("Device is dead")

    class _BrokenConn:
        def __init__(self) -> None:
            self.mav = _BrokenMav()
            self.closed = False

        def close(self) -> None:
            self.closed = True

    b = MAVLink2Bridge(MAVLinkConfig(), HeightConfig(), SafetyConfig(log_only=True, enable_fc_send=False))
    bc = _BrokenConn()
    b.attach_connection_sync(bc)
    assert b.is_connected is True
    assert b.send_heartbeat() is False
    assert b.send_heartbeat() is False
    assert b.is_connected is True
    # Third consecutive outbound OSError drops dead handle so _recv_loop can reopen USB serial
    assert b.send_heartbeat() is False
    assert b.is_connected is False
    assert bc.closed is True

    cap = _CaptureConn()
    b_on = MAVLink2Bridge(MAVLinkConfig(), HeightConfig(), SafetyConfig(log_only=False, enable_fc_send=True))
    b_on.attach_connection_sync(cap)

    align_b = FrameAligner("raw_gps_anchor", home_lat_deg=19.8095, home_lon_deg=75.2828)
    anchored = align_b.align(
        vo_raw_pos_ned=np.array([1.0, 2.0, -5.0]),
        height_m=5.0,
        gps_raw_lat_deg=19.80955,
        gps_raw_lon_deg=75.28280,
        gps_fix_type=3,
        gps_eph_m=0.8,
        vps_source_active=False,
    )
    assert anchored.pos_std_m < 1.0
    assert b_on.send_odometry(1_000_000_000, anchored, np.zeros(3), np.zeros(3), 0.9) is True
    assert cap.sent[-1].pose_covariance[11] < 10.0

    vel_only = FrameAligner("velocity_only").align(np.array([1.0, 2.0, -5.0]), 5.0)
    assert b_on.send_odometry(1_100_000_000, vel_only, np.zeros(3), np.zeros(3), 0.9) is True
    assert cap.sent[-1].pose_covariance[11] == 1e4



