#!/usr/bin/env python3
"""Automatic field power-off supervisor for Raspberry Pi 5 VPS companion.

Rules:
1. Post-flight auto-shutdown:
   Once the flight controller has been ARMED and then DISARMED (after landing),
   if it is not armed again within 60 seconds (and no SSH session is active),
   cleanly power off the Raspberry Pi.
2. No-SSH idle auto-shutdown:
   While an SSH session is connected, keep the Pi running indefinitely.
   If no SSH session is connected and the drone is not armed, wait 5 minutes
   (300 seconds) and then cleanly power off the Raspberry Pi.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import logging
from pathlib import Path
import subprocess
import sys
import time
from typing import Optional
import urllib.request

logger = logging.getLogger("VPS.AutoPoweroff")

POST_DISARM_TIMEOUT_S = 60.0
NO_SSH_IDLE_TIMEOUT_S = 300.0
POLL_INTERVAL_S = 2.0
STATUS_URL = "http://127.0.0.1:8080/status.json"


@dataclass
class PoweroffDecision:
    """Result of evaluating one supervisor tick."""

    should_poweroff: bool
    reason: str
    countdown_s: Optional[float]


class AutoPoweroffStateMachine:
    """Deterministic state machine governing post-flight and no-SSH poweroff."""

    def __init__(
        self,
        post_disarm_timeout_s: float = POST_DISARM_TIMEOUT_S,
        no_ssh_idle_timeout_s: float = NO_SSH_IDLE_TIMEOUT_S,
    ) -> None:
        self.post_disarm_timeout_s = float(post_disarm_timeout_s)
        self.no_ssh_idle_timeout_s = float(no_ssh_idle_timeout_s)

        self.ever_armed: bool = False
        self.armed_now: bool = False
        self.post_disarm_start_s: Optional[float] = None
        self.no_ssh_idle_start_s: Optional[float] = None
        self.triggered: bool = False

    def step(
        self,
        now_s: float,
        ssh_connected: bool,
        fc_connected: Optional[bool],
        armed: Optional[bool],
    ) -> PoweroffDecision:
        """Advance state machine by one poll sample and return poweroff decision."""
        if self.triggered:
            return PoweroffDecision(True, "ALREADY_TRIGGERED", 0.0)

        # Never power off while armed; reset both timers cleanly.
        if armed is True:
            self.ever_armed = True
            self.armed_now = True
            self.post_disarm_start_s = None
            self.no_ssh_idle_start_s = None
            return PoweroffDecision(False, "FC_ARMED", None)

        # Track normal landing transition (armed True -> confirmed disarmed on live FC).
        if self.armed_now and fc_connected is True and armed is False:
            self.armed_now = False
            self.post_disarm_start_s = now_s
        elif armed is False and fc_connected is True:
            self.armed_now = False
            if self.ever_armed and self.post_disarm_start_s is None:
                self.post_disarm_start_s = now_s
        elif fc_connected is False and self.armed_now:
            # Guard against momentary FC USB drop mid-flight: do not arm the 60s disarm timer.
            self.armed_now = False

        # While any SSH session is connected, keep the Pi alive indefinitely.
        if ssh_connected:
            self.no_ssh_idle_start_s = None
            if self.post_disarm_start_s is not None:
                self.post_disarm_start_s = now_s
            return PoweroffDecision(False, "SSH_CONNECTED", None)

        # No SSH connected: check post-flight 60s disarm timeout first if flight occurred.
        if self.ever_armed and self.post_disarm_start_s is not None:
            elapsed_disarm = now_s - self.post_disarm_start_s
            rem_disarm = max(0.0, self.post_disarm_timeout_s - elapsed_disarm)
            if elapsed_disarm >= self.post_disarm_timeout_s:
                self.triggered = True
                return PoweroffDecision(True, "POST_FLIGHT_DISARM_TIMEOUT", 0.0)
            return PoweroffDecision(False, "POST_FLIGHT_DISARM_WAIT", rem_disarm)

        # Otherwise enforce 5-minute no-SSH idle timeout.
        if self.no_ssh_idle_start_s is None:
            self.no_ssh_idle_start_s = now_s
        elapsed_idle = now_s - self.no_ssh_idle_start_s
        rem_idle = max(0.0, self.no_ssh_idle_timeout_s - elapsed_idle)
        if elapsed_idle >= self.no_ssh_idle_timeout_s:
            self.triggered = True
            return PoweroffDecision(True, "NO_SSH_IDLE_TIMEOUT", 0.0)
        return PoweroffDecision(False, "NO_SSH_IDLE_WAIT", rem_idle)


def has_active_ssh_session() -> bool:
    """Return True if any established TCP connection exists on SSH port 22."""
    for proc_path in ("/proc/net/tcp", "/proc/net/tcp6"):
        p = Path(proc_path)
        if not p.is_file():
            continue
        try:
            lines = p.read_text(encoding="ascii", errors="ignore").splitlines()[1:]
        except OSError:
            continue
        for line in lines:
            parts = line.split()
            if len(parts) < 4:
                continue
            local_addr, state = parts[1], parts[3]
            if local_addr.endswith(":0016") and state == "01":
                return True
    return False


def poll_vps_status(url: str = STATUS_URL, timeout_s: float = 1.5) -> tuple[Optional[bool], Optional[bool]]:
    """Read (fc_connected, armed) from live VPS status endpoint; (None, None) on unavailable."""
    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if not isinstance(data, dict):
            return None, None
        fc_conn = data.get("fc_connected")
        armed = data.get("armed")
        return (
            bool(fc_conn) if fc_conn is not None else None,
            bool(armed) if armed is not None else None,
        )
    except Exception:
        return None, None


def execute_clean_poweroff(dry_run: bool = False) -> None:
    """Flush filesystems cleanly and request system poweroff."""
    logger.warning("Executing clean system poweroff (dry_run=%s)...", dry_run)
    if dry_run:
        return
    subprocess.run(["sync"], check=False)
    subprocess.run(["systemctl", "poweroff"], check=False)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Auto-poweroff supervisor for VPS Raspberry Pi 5.")
    parser.add_argument("--post-disarm-s", type=float, default=POST_DISARM_TIMEOUT_S)
    parser.add_argument("--no-ssh-idle-s", type=float, default=NO_SSH_IDLE_TIMEOUT_S)
    parser.add_argument("--poll-s", type=float, default=POLL_INTERVAL_S)
    parser.add_argument("--status-url", default=STATUS_URL)
    parser.add_argument("--dry-run", action="store_true", help="Log shutdown without calling systemctl poweroff.")
    parser.add_argument("--once", action="store_true", help="Run a single evaluation cycle and exit.")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    sm = AutoPoweroffStateMachine(
        post_disarm_timeout_s=args.post_disarm_s,
        no_ssh_idle_timeout_s=args.no_ssh_idle_s,
    )
    logger.info(
        "Started vps-autopower (post_disarm=%.0fs, no_ssh_idle=%.0fs, dry_run=%s)",
        args.post_disarm_s,
        args.no_ssh_idle_s,
        args.dry_run,
    )

    last_log_s = -1e9
    last_reason = ""
    while True:
        now_s = time.monotonic()
        ssh_on = has_active_ssh_session()
        fc_conn, armed = poll_vps_status(url=args.status_url)
        dec = sm.step(now_s=now_s, ssh_connected=ssh_on, fc_connected=fc_conn, armed=armed)

        if dec.reason != last_reason or (now_s - last_log_s) >= 15.0 or dec.should_poweroff:
            rem_txt = f"{dec.countdown_s:.0f}s" if dec.countdown_s is not None else "n/a"
            logger.info(
                "state=%s rem=%s | ssh=%s fc=%s armed=%s ever_armed=%s",
                dec.reason,
                rem_txt,
                ssh_on,
                fc_conn,
                armed,
                sm.ever_armed,
            )
            last_reason = dec.reason
            last_log_s = now_s

        if dec.should_poweroff:
            execute_clean_poweroff(dry_run=args.dry_run)
            return 0
        if args.once:
            return 0
        time.sleep(max(0.5, float(args.poll_s)))


if __name__ == "__main__":
    sys.exit(main())
