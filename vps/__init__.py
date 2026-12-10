"""Minimal Visual Odometry System (VPS) for Raspberry Pi 4 + ArduPilot."""

import os

# pymavlink defaults to MAVLink 1.0 unless MAVLINK20=1 AND dialect is reloaded;
# ODOMETRY (#331) only exists in MAVLink 2.0.
os.environ["MAVLINK20"] = "1"
from pymavlink import mavutil as _mavutil

_mavutil.set_dialect("ardupilotmega")

__version__ = "2.0.0-v1"

