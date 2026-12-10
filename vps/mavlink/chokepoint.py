"""Single outbound MAVLink 2 chokepoint enforcing strict message whitelisting.

Safety policy (fail-closed):
1. Hard whitelist (`ALLOWED_OUTBOUND_TYPES`): ONLY HEARTBEAT, ODOMETRY,
   VISION_POSITION_ESTIMATE, VISION_SPEED_ESTIMATE, STATUSTEXT,
   NAMED_VALUE_FLOAT, TIMESYNC, and SYSTEM_TIME can ever leave this process.
   Commands, mode changes, PARAM_SET, mission uploads, and RC overrides are
   unconditionally forbidden.
2. Sending VO navigation (`ODOMETRY` / `VISION_*`) is OFF by default and requires
   explicit `enable_fc_send=True` (and `log_only=False`).
3. In default `log_only=True` mode, ONLY `HEARTBEAT` may be transmitted.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import threading
from typing import Any, Callable, FrozenSet, Optional

from pymavlink.dialects.v20 import ardupilotmega as mavlink2

logger = logging.getLogger("VPS.MAVLinkChokepoint")

NAV_OUTBOUND_TYPES: FrozenSet[str] = frozenset(
    {
        "ODOMETRY",
        "VISION_POSITION_ESTIMATE",
        "VISION_SPEED_ESTIMATE",
    }
)

LOG_ONLY_OUTBOUND_TYPES: FrozenSet[str] = frozenset({"HEARTBEAT"})

MONITOR_OUTBOUND_TYPES: FrozenSet[str] = frozenset(
    {
        "HEARTBEAT",
        "STATUSTEXT",
        "NAMED_VALUE_FLOAT",
        "TIMESYNC",
        "SYSTEM_TIME",
    }
)

ALLOWED_OUTBOUND_TYPES: FrozenSet[str] = MONITOR_OUTBOUND_TYPES | NAV_OUTBOUND_TYPES


class ChokepointPolicyError(PermissionError):
    """Raised whenever code attempts to transmit a blocked or forbidden MAVLink packet."""


@dataclass
class ChokepointStats:
    """Counters for allowed and blocked outbound MAVLink transmissions."""

    allowed_count: int = 0
    blocked_count: int = 0
    last_blocked_type: str = ""
    last_blocked_reason: str = ""


class OutboundChokepoint:
    """Single outbound MAVLink validator and dispatcher.

    Every outbound message (object, `<msg>_send` call, or raw packet bytes)
    must pass `assert_allowed()` before touching the underlying serial/UDP link.
    """

    def __init__(
        self,
        log_only: bool = True,
        enable_fc_send: bool = False,
        raise_on_block: bool = True,
    ) -> None:
        if log_only and enable_fc_send:
            raise ValueError("enable_fc_send=True cannot be combined with log_only=True")
        self._log_only = bool(log_only)
        self._enable_fc_send = bool(enable_fc_send)
        self._raise_on_block = bool(raise_on_block)
        self._lock = threading.Lock()
        self._stats = ChokepointStats()
        self._parser = mavlink2.MAVLink(None)
        self._parser.robust_parsing = True

    @property
    def log_only(self) -> bool:
        return self._log_only

    @property
    def enable_fc_send(self) -> bool:
        return self._enable_fc_send

    def active_allowlist(self) -> FrozenSet[str]:
        """Return the active whitelist for the current operating mode."""
        if self._log_only:
            return LOG_ONLY_OUTBOUND_TYPES
        if not self._enable_fc_send:
            return MONITOR_OUTBOUND_TYPES
        return ALLOWED_OUTBOUND_TYPES

    def is_type_allowed(self, msg_type: str) -> bool:
        """Check whether a normalized MAVLink message name may be sent."""
        norm = msg_type.strip().upper()
        if norm not in ALLOWED_OUTBOUND_TYPES:
            return False
        return norm in self.active_allowlist()

    def _record_block(self, msg_type: str, reason: str) -> None:
        with self._lock:
            self._stats.blocked_count += 1
            self._stats.last_blocked_type = msg_type
            self._stats.last_blocked_reason = reason
        logger.error("Blocked outbound MAVLink %s: %s", msg_type, reason)
        if self._raise_on_block:
            raise ChokepointPolicyError(f"Outbound MAVLink '{msg_type}' blocked: {reason}")

    def _record_allow(self) -> None:
        with self._lock:
            self._stats.allowed_count += 1

    def assert_allowed(self, msg_type: str) -> bool:
        """Validate `msg_type` against hard whitelist and current safety flags."""
        norm = str(msg_type).strip().upper()
        if norm not in ALLOWED_OUTBOUND_TYPES:
            self._record_block(norm, "outside hard outbound whitelist")
            return False
        if norm not in self.active_allowlist():
            mode_name = "log_only" if self._log_only else "fc_send_disabled"
            self._record_block(norm, f"blocked in {mode_name} mode")
            return False
        self._record_allow()
        return True

    def send_message(self, mav_obj: Any, msg: Any) -> bool:
        """Validate a constructed MAVLink message and transmit via `mav_obj.send`."""
        msg_type = str(msg.get_type()).upper()
        if not self.assert_allowed(msg_type):
            return False
        mav_obj.send(msg)
        return True

    def validate_raw_bytes(self, payload: bytes) -> Optional[str]:
        """Inspect raw serialized MAVLink bytes and ensure packet type is allowed."""
        parsed_msgs = []
        for b in bytes(payload):
            m = self._parser.parse_char(bytes([b]))
            if m is not None:
                parsed_msgs.append(m)

        if not parsed_msgs:
            # Fail closed on partial or unparseable raw writes to prevent smuggling
            self._record_block("RAW_UNPARSED", "raw unparsed write rejected at chokepoint")
            return None

        last_type: Optional[str] = None
        for m in parsed_msgs:
            mtype = str(m.get_type()).upper()
            if mtype == "BAD_DATA":
                self._record_block("BAD_DATA", "corrupted raw frame rejected at chokepoint")
                return None
            if not self.assert_allowed(mtype):
                return None
            last_type = mtype
        return last_type

    def wrap_connection(self, raw_conn: Any) -> "GuardedMavConnection":
        """Wrap a pymavlink connection so ALL outbound sends pass this chokepoint."""
        return GuardedMavConnection(raw_conn=raw_conn, chokepoint=self)

    def stats(self) -> ChokepointStats:
        """Return a snapshot copy of outbound statistics."""
        with self._lock:
            return ChokepointStats(
                allowed_count=self._stats.allowed_count,
                blocked_count=self._stats.blocked_count,
                last_blocked_type=self._stats.last_blocked_type,
                last_blocked_reason=self._stats.last_blocked_reason,
            )


class GuardedMavProxy:
    """Proxy wrapping `conn.mav` to intercept `send(...)` and `*_send(...)` calls."""

    def __init__(self, raw_mav: Any, chokepoint: OutboundChokepoint) -> None:
        self._raw_mav = raw_mav
        self._chokepoint = chokepoint

    def send(self, mavmsg: Any, force_mavlink1: bool = False) -> Any:
        msg_type = str(mavmsg.get_type()).upper()
        if not self._chokepoint.assert_allowed(msg_type):
            return None
        return self._raw_mav.send(mavmsg, force_mavlink1=force_mavlink1)

    def __getattr__(self, name: str) -> Any:
        if name.endswith("_send"):
            msg_type = name[: -len("_send")].upper()

            def _guarded_sender(*args: Any, **kwargs: Any) -> Any:
                if not self._chokepoint.assert_allowed(msg_type):
                    return None
                target: Callable[..., Any] = getattr(self._raw_mav, name)
                return target(*args, **kwargs)

            return _guarded_sender
        return getattr(self._raw_mav, name)


class GuardedMavConnection:
    """Proxy wrapping a pymavlink connection with fail-closed outbound controls.

    Inbound reads (`recv_match`, `wait_heartbeat`, etc.) pass through unchanged,
    while every outbound vector (`mav.*_send`, `mav.send`, `write`, `send`) is
    verified by `OutboundChokepoint`.
    """

    def __init__(self, raw_conn: Any, chokepoint: OutboundChokepoint) -> None:
        self._raw_conn = raw_conn
        self._chokepoint = chokepoint
        raw_mav = getattr(raw_conn, "mav", None)
        self.mav: Optional[GuardedMavProxy] = (
            GuardedMavProxy(raw_mav, chokepoint) if raw_mav is not None else None
        )

    def write(self, data: bytes) -> Any:
        if self._chokepoint.validate_raw_bytes(data) is None:
            return 0
        return self._raw_conn.write(data)

    def send(self, mavmsg: Any, force_mavlink1: bool = False) -> Any:
        if self.mav is not None:
            return self.mav.send(mavmsg, force_mavlink1=force_mavlink1)
        msg_type = str(mavmsg.get_type()).upper()
        if not self._chokepoint.assert_allowed(msg_type):
            return None
        return self._raw_conn.send(mavmsg, force_mavlink1=force_mavlink1)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._raw_conn, name)

