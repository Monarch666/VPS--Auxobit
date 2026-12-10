"""Raspberry Pi 4 thermal/undervoltage telemetry, CPU affinity, and fail-safe watchdog."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import socket
import subprocess
import time
from typing import Dict, List, Optional


# Standard Raspberry Pi firmware `vcgencmd get_throttled` bit definitions
_THROTTLE_BITS: Dict[int, str] = {
    0: "UNDERVOLTAGE_NOW",
    1: "ARM_FREQ_CAPPED_NOW",
    2: "THROTTLED_NOW",
    3: "SOFT_TEMP_LIMIT_NOW",
    16: "UNDERVOLTAGE_OCCURRED",
    17: "ARM_FREQ_CAPPED_OCCURRED",
    18: "THROTTLED_OCCURRED",
    19: "SOFT_TEMP_LIMIT_OCCURRED",
}


@dataclass(frozen=True)
class PiHealthSnapshot:
    """Single point-in-time health snapshot of the Pi 4 companion computer."""

    timestamp_s: float
    cpu_temp_c: Optional[float]
    throttled_flags: Optional[int]
    active_flags: List[str]
    historical_flags: List[str]
    cpu_governor: Optional[str]
    load_1m: Optional[float]
    healthy: bool
    reason: str


def decode_throttled_flags(flags: int) -> Dict[str, List[str]]:
    """Decode `vcgencmd get_throttled` hex bitmask into active and historical events."""
    active: List[str] = []
    historical: List[str] = []
    for bit, name in _THROTTLE_BITS.items():
        if flags & (1 << bit):
            if bit < 16:
                active.append(name)
            else:
                historical.append(name)
    return {"active": active, "historical": historical}


def read_cpu_temp_c() -> Optional[float]:
    """Read Linux SoC temperature in Celsius, or None on non-Pi/Windows hosts."""
    thermal = Path("/sys/class/thermal/thermal_zone0/temp")
    if not thermal.is_file():
        return None
    try:
        return float(thermal.read_text(encoding="utf-8").strip()) / 1000.0
    except (OSError, ValueError):
        return None


def read_throttled_flags() -> Optional[int]:
    """Run `vcgencmd get_throttled` and return parsed integer bitmask, or None."""
    try:
        proc = subprocess.run(
            ["vcgencmd", "get_throttled"],
            capture_output=True,
            text=True,
            timeout=1.0,
            check=False,
        )
        if proc.returncode != 0:
            return None
        out = proc.stdout.strip()
        if "=" in out:
            out = out.split("=", 1)[1].strip()
        return int(out, 16)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def read_cpu_governor(cpu_idx: int = 0) -> Optional[str]:
    """Read Linux cpufreq scaling_governor, or None if unavailable."""
    gov = Path(f"/sys/devices/system/cpu/cpu{cpu_idx}/cpufreq/scaling_governor")
    if not gov.is_file():
        return None
    try:
        return gov.read_text(encoding="utf-8").strip()
    except OSError:
        return None


def read_load_1m() -> Optional[float]:
    """Read 1-minute system load average when supported by OS."""
    if hasattr(os, "getloadavg"):
        try:
            return float(os.getloadavg()[0])
        except OSError:
            return None
    return None


def apply_core_affinity(core_id: Optional[int]) -> bool:
    """Pin the current process to a single CPU core when supported by OS."""
    if core_id is None or not hasattr(os, "sched_setaffinity"):
        return False
    try:
        os.sched_setaffinity(0, {int(core_id)})
        return True
    except (OSError, ValueError):
        return False


def sample_pi_health(
    max_cpu_temp_c: float = 80.0,
    stop_on_throttle_flags: bool = True,
    active_throttle_mask: int = 0x0F,
    now_s: Optional[float] = None,
) -> PiHealthSnapshot:
    """Collect a Pi 4 companion health snapshot and evaluate fail-safe gate."""
    ts = time.monotonic() if now_s is None else float(now_s)
    temp = read_cpu_temp_c()
    flags = read_throttled_flags()
    gov = read_cpu_governor()
    load_1m = read_load_1m()

    decoded = decode_throttled_flags(flags) if flags is not None else {"active": [], "historical": []}
    healthy = True
    reasons: List[str] = []

    if temp is not None and temp >= float(max_cpu_temp_c):
        healthy = False
        reasons.append(f"HIGH_CPU_TEMP({temp:.1f}C>={max_cpu_temp_c:.1f}C)")

    if stop_on_throttle_flags and flags is not None and (flags & active_throttle_mask) != 0:
        healthy = False
        reasons.append(f"THROTTLED(0x{flags:x}:{','.join(decoded['active'])})")

    return PiHealthSnapshot(
        timestamp_s=ts,
        cpu_temp_c=temp,
        throttled_flags=flags,
        active_flags=decoded["active"],
        historical_flags=decoded["historical"],
        cpu_governor=gov,
        load_1m=load_1m,
        healthy=healthy,
        reason=";".join(reasons) if reasons else "OK",
    )


class SupervisorWatchdog:
    """Monitors Pi thermal/power health and stream freshness to gate VO output."""

    def __init__(
        self,
        max_cpu_temp_c: float = 80.0,
        max_frame_gap_s: float = 0.35,
        max_imu_age_s: float = 0.25,
        stop_on_throttle_flags: bool = True,
        active_throttle_mask: int = 0x0F,
    ) -> None:
        self.max_cpu_temp_c = float(max_cpu_temp_c)
        self.max_frame_gap_s = float(max_frame_gap_s)
        self.max_imu_age_s = float(max_imu_age_s)
        self.stop_on_throttle_flags = bool(stop_on_throttle_flags)
        self.active_throttle_mask = int(active_throttle_mask)
        self._last_frame_s: Optional[float] = None
        self._last_fc_telem_s: Optional[float] = None
        self._last_pi_health: Optional[PiHealthSnapshot] = None

    def record_frame(self, now_s: Optional[float] = None) -> None:
        self._last_frame_s = time.monotonic() if now_s is None else float(now_s)

    def record_fc_telemetry(self, now_s: Optional[float] = None) -> None:
        self._last_fc_telem_s = time.monotonic() if now_s is None else float(now_s)

    def evaluate(
        self,
        now_s: Optional[float] = None,
        pi_snapshot: Optional[PiHealthSnapshot] = None,
    ) -> tuple[bool, str]:
        """Return `(ok_to_output_vo, reason)`. Fails closed until streams are live."""
        now = time.monotonic() if now_s is None else float(now_s)
        reasons: List[str] = []

        if self._last_frame_s is None:
            reasons.append("NO_CAMERA_FRAME")
        elif (now - self._last_frame_s) > self.max_frame_gap_s:
            reasons.append(f"CAMERA_STALE({now - self._last_frame_s:.2f}s)")

        if self._last_fc_telem_s is None:
            reasons.append("NO_FC_TELEMETRY")
        elif (now - self._last_fc_telem_s) > self.max_imu_age_s:
            reasons.append(f"FC_TELEM_STALE({now - self._last_fc_telem_s:.2f}s)")

        snap = pi_snapshot if pi_snapshot is not None else self._last_pi_health
        if snap is not None and not snap.healthy:
            reasons.append(snap.reason)

        if reasons:
            return False, ";".join(reasons)
        return True, "OK"

    def refresh_pi_health(self, now_s: Optional[float] = None) -> PiHealthSnapshot:
        """Poll local Pi 4 sensors and cache snapshot."""
        snap = sample_pi_health(
            max_cpu_temp_c=self.max_cpu_temp_c,
            stop_on_throttle_flags=self.stop_on_throttle_flags,
            active_throttle_mask=self.active_throttle_mask,
            now_s=now_s,
        )
        self._last_pi_health = snap
        return snap


def sd_notify(state: str, sock_path: Optional[str] = None) -> bool:
    """Send a systemd `sd_notify` datagram (no-op outside Linux/systemd)."""
    addr_str = sock_path if sock_path is not None else os.environ.get("NOTIFY_SOCKET", "")
    if not addr_str or not hasattr(socket, "AF_UNIX"):
        return False
    addr: str | bytes = b"\x00" + addr_str[1:].encode("utf-8") if addr_str.startswith("@") else addr_str
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
            sock.settimeout(0.5)
            sock.sendto(state.encode("utf-8"), addr)
        return True
    except OSError:
        return False


def sd_notify_ready(status_msg: Optional[str] = None) -> bool:
    payload = f"READY=1\nSTATUS={status_msg}" if status_msg else "READY=1"
    return sd_notify(payload)


def sd_notify_watchdog(status_msg: Optional[str] = None) -> bool:
    payload = f"WATCHDOG=1\nSTATUS={status_msg}" if status_msg else "WATCHDOG=1"
    return sd_notify(payload)


def sd_notify_stopping(status_msg: Optional[str] = None) -> bool:
    payload = f"STOPPING=1\nSTATUS={status_msg}" if status_msg else "STOPPING=1"
    return sd_notify(payload)


@dataclass(frozen=True)
class PiIMUSample:
    """Optional high-rate companion-side IMU gyro sample (FRD body rates rad/s)."""

    timestamp_s: float
    gyro_rad_s: tuple[float, float, float]


class PiIMUReader:
    """Interface for an optional local Pi SPI/I2C IMU (e.g. ICM-42688-P) if mounted."""

    def read_sample(self, now_s: float) -> Optional[PiIMUSample]:  # pragma: no cover - hardware hook
        return None

    def close(self) -> None:
        return None



