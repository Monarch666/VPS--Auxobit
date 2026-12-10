"""Round-robin NAMED_VALUE_FLOAT diagnostics scheduler for FC .bin DataFlash logging.

All metric names are strictly <= 10 ASCII characters per MAVLink specification
and transmitted at a capped aggregate rate (~10-20 Hz) to avoid flooding UART/DataFlash.
"""

from __future__ import annotations

from collections import OrderedDict
import math
from typing import Dict, List, Optional, Tuple


REQUIRED_NVF_KEYS: Tuple[str, ...] = (
    "VPS_GATE",   # Numeric gate block reason (0=open; >0=specific block code)
    "VPS_HLTH",   # 1.0=READY, 0.5=WARMUP/NOT_READY, 0.0=UNHEALTHY
    "VPS_CONF",   # Composite confidence (0..1)
    "VPS_TXN",    # Cumulative count of ODOMETRY/VISION_* packets actually sent
    "VPS_TXHZ",   # Measured TX rate (Hz) of ODOMETRY/VISION_* packets
    "VPS_MAV2",   # Active MAVLink protocol version flag (2.0 or 1.0)
    "VPS_H_M",    # Height from FC (or disarmed bench fake height) used for scale (m)
    "VPS_VN",     # VO North velocity (m/s)
    "VPS_VE",     # VO East velocity (m/s)
    "VPS_FEAT",   # Detected features count
    "VPS_INLR",   # Geometric inliers count
    "VPS_INRAT",  # Inlier ratio (0..1)
    "VPS_RAW_N",  # Raw VO integrated North before anchor (m)
    "VPS_RAW_E",  # Raw VO integrated East before anchor (m)
    "VPS_LATMS",  # Pipeline latency (ms)
    "VPS_TEMP",   # Pi 4 CPU temperature (C)
    "VPS_LOAD",   # Pi 4 1-min load average
    "VPS_SEQ",    # Monotonic VO frame sequence counter
    "VPS_BOOT",   # Monotonic process boot/restart counter
    "VPS_THR",    # vcgencmd get_throttled raw flags (-1 if unavailable)
    "VPS_ALIVE",  # Monotonic loop liveness heartbeat counter
)

# Extended telemetry keys emitted alongside REQUIRED_NVF_KEYS when live metrics are supplied
EXTENDED_NVF_KEYS: Tuple[str, ...] = (
    "VPS_SNR",    # Expected pixel displacement / empirical pixel noise
    "VPS_JIT",    # Camera frame timestamp interval jitter (ms)
    "VPS_GYRHZ",  # Measured incoming FC gyro/IMU sample rate (Hz)
    "VPS_TOFF",   # Active camera-to-IMU time offset in use (ms)
    "VPS_RCOR",   # Rolling correlation between VO velocity and pitch/roll rate
    "VPS_ANCH",   # Active anchor/keyframe age (s)
    "VPS_REG",    # Registration inlier count on active estimator
    # EKF-local frame alignment, source-set, drift & yaw-jump telemetry
    "VPS_LPNHZ",  # LOCAL_POSITION_NED arrival rate (Hz)
    "VPS_SRC",    # Detected EKF source set (1=GPS, 2=mid/unsafe, 3=VPS, 0=unknown)
    "VPS_RC7",    # Latest RC7 PWM (us)
    "VPS_OFFN",   # Active frame alignment offset North (m)
    "VPS_OFFE",   # Active frame alignment offset East (m)
    "VPS_RSTC",   # Active ODOMETRY reset_counter
    "VPS_ALIGN",  # 1.0 = frame aligned & stable, 0.0 = aligning / unknown
    "VPS_DRIFT",  # Distance travelled since offset frozen on VPS set (m)
    "VPS_YAWJ",   # Cumulative FC yaw-jump events detected
    "VPS_VELLAG", # Estimated velocity lag vs FC velocity (ms)
    "VPS_HOLD",   # Hover registration residual when nearly stationary (cm)
    # Loop closure diagnostics (W6 shadow / active)
    "LC_N",       # Accepted loop closure count
    "LC_INL",     # Latest loop closure matched inliers
    "LC_ERR",     # Latest loop closure correction norm (m)
    "LC_REJ",     # Latest loop closure reject reason code (0=none)
    # Parallel shadow rollout diagnostics for new reference-anchor + EKF alignment
    "NEW_VN",
    "NEW_VE",
    "NEW_PN",
    "NEW_PE",
    "NEW_CONF",
    "NEW_SNR",
    "NEW_RCOR",
    "NEW_ANCH",
    "NEW_REG",
    "NEW_ACT",
    "NEW_ALN",
    "NEW_OFFN",
    "NEW_OFFE",
    "NEW_DRF",
    "NEW_RSTC",
)


for _k in REQUIRED_NVF_KEYS + EXTENDED_NVF_KEYS:
    assert len(_k) <= 10, f"MAVLink NAMED_VALUE_FLOAT key exceeds 10 chars: {_k}"


class NamedValueFloatScheduler:
    """Rate-limited round-robin dispatcher sending 1-2 NAMED_VALUE_FLOAT packets per tick."""

    def __init__(self, max_rate_hz: float = 15.0) -> None:
        self.max_rate_hz = float(max(0.0, max_rate_hz))
        self._min_period_s = (1.0 / self.max_rate_hz) if self.max_rate_hz > 0.0 else float("inf")
        self._values: "OrderedDict[str, float]" = OrderedDict((k, 0.0) for k in REQUIRED_NVF_KEYS)
        self._keys: List[str] = list(REQUIRED_NVF_KEYS)
        self._cursor: int = 0
        self._last_tx_s: float = -1e9
        self.total_sent: int = 0

    def update_metrics(self, metrics: Dict[str, float]) -> None:
        """Update cached diagnostic floats (skipping non-finite values safely)."""
        for k, v in metrics.items():
            key = str(k)[:10]
            fv = float(v)
            if math.isfinite(fv):
                self._values[key] = fv
                if key not in self._keys:
                    self._keys.append(key)

    def next_due_item(self, now_s: float) -> Optional[Tuple[str, float]]:
        """Return `(name, value)` if scheduler rate budget permits sending now."""
        if self.max_rate_hz <= 0.0 or not self._keys:
            return None
        if (float(now_s) - self._last_tx_s) < (self._min_period_s - 1e-4):
            return None

        key = self._keys[self._cursor % len(self._keys)]
        self._cursor = (self._cursor + 1) % len(self._keys)
        self._last_tx_s = float(now_s)
        return key, float(self._values[key])

    def emit_due(self, bridge: object, now_s: float) -> Optional[str]:
        """Transmit next scheduled NAMED_VALUE_FLOAT via `bridge.send_named_value_float`."""
        due = self.next_due_item(now_s)
        if due is None:
            return None
        name, val = due
        ok = bridge.send_named_value_float(name, val)  # type: ignore[attr-defined]
        if ok:
            self.total_sent += 1
            return name
        return None
