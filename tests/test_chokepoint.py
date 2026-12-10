"""Strict whitelist and bypass-resistance tests for MAVLink OutboundChokepoint."""

from typing import Any, List
import pytest
from pymavlink.dialects.v20 import ardupilotmega as mavlink2

from vps.mavlink.chokepoint import (
    ALLOWED_OUTBOUND_TYPES,
    ChokepointPolicyError,
    OutboundChokepoint,
)


class _DummyMavBackend:
    """Minimal mock mimicking pymavlink MAVLink encoder + connection object."""

    def __init__(self) -> None:
        self.sent_msgs: List[Any] = []
        self.sent_methods: List[str] = []
        self.raw_writes: List[bytes] = []
        self.encoder = mavlink2.MAVLink(None)
        self.encoder.srcSystem = 1
        self.encoder.srcComponent = 197

    def send(self, msg: Any, force_mavlink1: bool = False) -> None:
        self.sent_msgs.append(msg)

    def command_long_send(self, *args: Any, **kwargs: Any) -> None:
        self.sent_methods.append("command_long_send")

    def set_mode_send(self, *args: Any, **kwargs: Any) -> None:
        self.sent_methods.append("set_mode_send")

    def param_set_send(self, *args: Any, **kwargs: Any) -> None:
        self.sent_methods.append("param_set_send")

    def heartbeat_send(self, *args: Any, **kwargs: Any) -> None:
        self.sent_methods.append("heartbeat_send")

    def odometry_send(self, *args: Any, **kwargs: Any) -> None:
        self.sent_methods.append("odometry_send")


class _DummyConn:
    def __init__(self) -> None:
        self.mav = _DummyMavBackend()
        self.raw_writes: List[bytes] = []

    def write(self, data: bytes) -> int:
        self.raw_writes.append(data)
        return len(data)


FORBIDDEN_PACKETS = [
    "COMMAND_LONG",
    "COMMAND_INT",
    "SET_MODE",
    "PARAM_SET",
    "PARAM_REQUEST_LIST",
    "MISSION_ITEM_INT",
    "MISSION_CLEAR_ALL",
    "RC_CHANNELS_OVERRIDE",
    "SET_POSITION_TARGET_LOCAL_NED",
    "SET_ATTITUDE_TARGET",
    "MANUAL_CONTROL",
    "GPS_INPUT",
    "DISTANCE_SENSOR",
]


def test_default_log_only_permits_only_heartbeat() -> None:
    cp = OutboundChokepoint()  # Default: log_only=True, enable_fc_send=False
    assert cp.log_only is True
    assert cp.enable_fc_send is False
    assert cp.assert_allowed("HEARTBEAT") is True

    for msg_type in (
        "ODOMETRY",
        "VISION_POSITION_ESTIMATE",
        "VISION_SPEED_ESTIMATE",
        "STATUSTEXT",
        "NAMED_VALUE_FLOAT",
        "TIMESYNC",
        "SYSTEM_TIME",
        *FORBIDDEN_PACKETS,
    ):
        with pytest.raises(ChokepointPolicyError):
            cp.assert_allowed(msg_type)


def test_monitor_mode_blocks_navigation_but_allows_diagnostics() -> None:
    cp = OutboundChokepoint(log_only=False, enable_fc_send=False)

    for allowed in ("HEARTBEAT", "STATUSTEXT", "NAMED_VALUE_FLOAT", "TIMESYNC", "SYSTEM_TIME"):
        assert cp.assert_allowed(allowed) is True

    for blocked in ("ODOMETRY", "VISION_POSITION_ESTIMATE", "VISION_SPEED_ESTIMATE", *FORBIDDEN_PACKETS):
        with pytest.raises(ChokepointPolicyError):
            cp.assert_allowed(blocked)


def test_active_mode_allows_exact_whitelist_and_rejects_everything_else() -> None:
    cp = OutboundChokepoint(log_only=False, enable_fc_send=True)

    for msg_type in sorted(ALLOWED_OUTBOUND_TYPES):
        assert cp.assert_allowed(msg_type) is True

    for forbidden in FORBIDDEN_PACKETS:
        with pytest.raises(ChokepointPolicyError):
            cp.assert_allowed(forbidden)

    stats = cp.stats()
    assert stats.allowed_count == len(ALLOWED_OUTBOUND_TYPES)
    assert stats.blocked_count == len(FORBIDDEN_PACKETS)


def test_guarded_connection_blocks_proxy_methods_msg_send_and_raw_bytes() -> None:
    cp = OutboundChokepoint(log_only=False, enable_fc_send=True)
    raw = _DummyConn()
    guarded = cp.wrap_connection(raw)

    # Allowed proxy method passes
    guarded.mav.heartbeat_send(2, 8, 0, 0, 3)
    guarded.mav.odometry_send(0, 0, 0, 0, 0, 0, [1.0, 0.0, 0.0, 0.0], 0, 0, 0, [0.0] * 21, [0.0] * 21, 0, 0, 100)
    assert raw.mav.sent_methods == ["heartbeat_send", "odometry_send"]

    # Forbidden proxy methods fail closed BEFORE hitting backend
    with pytest.raises(ChokepointPolicyError):
        guarded.mav.command_long_send(1, 1, 400, 0, 1, 0, 0, 0, 0, 0, 0)
    with pytest.raises(ChokepointPolicyError):
        guarded.mav.set_mode_send(1, 1, 0)
    with pytest.raises(ChokepointPolicyError):
        guarded.mav.param_set_send(1, 1, b"VISO_TYPE", 1.0, 6)
    assert len(raw.mav.sent_methods) == 2

    # Direct message object sends
    enc = mavlink2.MAVLink(None)
    cmd_msg = enc.command_long_encode(1, 1, 400, 0, 1, 0, 0, 0, 0, 0, 0)
    hb_msg = enc.heartbeat_encode(2, 8, 0, 0, 3)

    with pytest.raises(ChokepointPolicyError):
        guarded.mav.send(cmd_msg)
    with pytest.raises(ChokepointPolicyError):
        guarded.send(cmd_msg)
    guarded.mav.send(hb_msg)
    assert len(raw.mav.sent_msgs) == 1

    # Raw wire byte smuggling test: packed COMMAND_LONG bytes must be caught!
    cmd_bytes = cmd_msg.pack(enc)
    hb_bytes = hb_msg.pack(enc)
    with pytest.raises(ChokepointPolicyError):
        guarded.write(cmd_bytes)
    with pytest.raises(ChokepointPolicyError):
        guarded.write(b"raw_unparsed_junk")

    assert guarded.write(hb_bytes) == len(hb_bytes)
    assert len(raw.raw_writes) == 1

