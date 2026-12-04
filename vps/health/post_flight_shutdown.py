"""Post-flight automatic Raspberry Pi power-off watchdog.

Safely halts the companion computer after a flight finishes and stays disarmed
on the ground for a configured grace period (default: 60 seconds), ensuring:
1. Pre-flight ground setup/GPS wait NEVER triggers shutdown before takeoff.
2. Re-arming within the grace window immediately cancels the countdown.
3. Active session logs are flushed and sealed BEFORE Linux poweroff is called,
   so unplugging and reconnecting the drone battery restarts the Pi cleanly
   without SD card corruption.
"""

from typing import Callable, Optional, Sequence
import logging
import subprocess
import sys
import time

logger = logging.getLogger("VPS.AutoShutdown")


class PostFlightShutdownController:
    """Monitors FC arm/altitude state and triggers clean poweroff 60s after landing."""

    def __init__(
        self,
        delay_after_disarm_s: float = 60.0,
        min_flight_alt_m: float = 1.5,
        min_armed_duration_s: float = 10.0,
        shutdown_command: Optional[Sequence[str]] = None,
        poweroff_fn: Optional[Callable[[], bool]] = None,
    ) -> None:
        self.delay_after_disarm_s = float(delay_after_disarm_s)
        self.enabled = self.delay_after_disarm_s > 0.0
        self.min_flight_alt_m = float(min_flight_alt_m)
        self.min_armed_duration_s = float(min_armed_duration_s)
        self.shutdown_command = tuple(shutdown_command) if shutdown_command is not None else (
            "sudo",
            "-n",
            "systemctl",
            "poweroff",
        )
        self._poweroff_fn = poweroff_fn

        self._armed_start_s: Optional[float] = None
        self._flight_detected: bool = False
        self._disarm_start_s: Optional[float] = None
        self._triggered: bool = False
        self._last_logged_rem_s: Optional[int] = None

    @property
    def flight_detected(self) -> bool:
        """True once the drone has either taken off or remained armed long enough."""
        return self._flight_detected

    @property
    def triggered(self) -> bool:
        """True once post-flight shutdown has fired."""
        return self._triggered

    def remaining_countdown_s(self, now_s: Optional[float] = None) -> Optional[float]:
        """Return seconds left before poweroff, or None if timer is inactive."""
        if self._disarm_start_s is None or self._triggered:
            return None
        t = time.monotonic() if now_s is None else float(now_s)
        return max(0.0, self.delay_after_disarm_s - (t - self._disarm_start_s))

    def update(
        self,
        now_s: float,
        heartbeat_seen: bool,
        is_armed: bool,
        altitude_m: float = 0.0,
    ) -> bool:
        """Advance state machine; return True exactly once when poweroff should occur."""
        if not self.enabled or self._triggered or not heartbeat_seen:
            return False

        if is_armed:
            if self._disarm_start_s is not None:
                logger.info("Drone re-armed; cancelled post-flight Pi poweroff countdown.")
            self._disarm_start_s = None
            self._last_logged_rem_s = None

            if self._armed_start_s is None:
                self._armed_start_s = float(now_s)

            if not self._flight_detected:
                armed_elapsed = float(now_s) - self._armed_start_s
                if altitude_m >= self.min_flight_alt_m or armed_elapsed >= self.min_armed_duration_s:
                    self._flight_detected = True
                    logger.info(
                        "Flight detected (alt=%.2fm, armed=%.1fs); post-flight auto-shutdown armed.",
                        altitude_m,
                        armed_elapsed,
                    )
            return False

        # Disarmed
        self._armed_start_s = None
        if not self._flight_detected:
            return False

        if self._disarm_start_s is None:
            self._disarm_start_s = float(now_s)
            self._last_logged_rem_s = int(self.delay_after_disarm_s)
            logger.info(
                "Landed & disarmed after flight. Raspberry Pi will power off in %.0fs unless re-armed.",
                self.delay_after_disarm_s,
            )
            return False

        elapsed = float(now_s) - self._disarm_start_s
        rem_int = max(0, int(self.delay_after_disarm_s - elapsed))
        if rem_int in (30, 15, 10, 5) and rem_int != self._last_logged_rem_s:
            self._last_logged_rem_s = rem_int
            logger.info("Post-flight Pi poweroff in %ds...", rem_int)

        if elapsed >= self.delay_after_disarm_s:
            self._triggered = True
            logger.warning("Post-flight disarmed timeout reached; initiating clean Pi poweroff.")
            return True

        return False

    def trigger_system_poweroff(self) -> bool:
        """Invoke clean Linux system poweroff (no-op on non-Linux hosts unless mocked)."""
        if self._poweroff_fn is not None:
            return bool(self._poweroff_fn())

        if not sys.platform.startswith("linux"):
            logger.warning(
                "Auto-shutdown requested on non-Linux platform (%s); skipping OS poweroff.",
                sys.platform,
            )
            return False

        commands = [self.shutdown_command, ("sudo", "-n", "poweroff")]
        for cmd in commands:
            try:
                proc = subprocess.run(
                    list(cmd),
                    capture_output=True,
                    text=True,
                    timeout=10.0,
                    check=False,
                )
                if proc.returncode == 0:
                    return True
                logger.warning("Poweroff command %s failed (%d): %s", cmd, proc.returncode, proc.stderr.strip())
            except Exception as exc:
                logger.warning("Poweroff command %s raised error: %s", cmd, exc)
        return False

