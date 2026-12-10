"""Closed-loop aerial camera & ArduPilot EKF3 SITL simulation utilities."""

from .sitl_harness import (
    SITLMissionMetrics,
    SITLComparisonReport,
    compare_options_a_vs_b,
    export_sitl_run_to_bin,
    run_sitl_mission_loop,
)

__all__ = [
    "SITLComparisonReport",
    "SITLMissionMetrics",
    "compare_options_a_vs_b",
    "export_sitl_run_to_bin",
    "run_sitl_mission_loop",
]

