"""Unit and smoke tests for Pi 4 health monitor, supervisor watchdog, and V1 benchmark."""

from scripts.benchmark_pi4 import run_benchmark_suite
from vps.health.monitor import (
    PiHealthSnapshot,
    SupervisorWatchdog,
    decode_throttled_flags,
)


def test_throttled_flag_decoding() -> None:
    clean = decode_throttled_flags(0x0)
    assert clean == {"active": [], "historical": []}

    hist_only = decode_throttled_flags(0x50000)
    assert hist_only["active"] == []
    assert "UNDERVOLTAGE_OCCURRED" in hist_only["historical"]
    assert "THROTTLED_OCCURRED" in hist_only["historical"]

    active_bad = decode_throttled_flags(0x50005)
    assert "UNDERVOLTAGE_NOW" in active_bad["active"]
    assert "THROTTLED_NOW" in active_bad["active"]


def test_supervisor_watchdog_fails_closed_on_faults() -> None:
    wd = SupervisorWatchdog(max_cpu_temp_c=80.0, max_frame_gap_s=0.35, max_imu_age_s=0.25)

    # Initial startup with no streams -> fail closed
    ok, reason = wd.evaluate(now_s=10.0)
    assert ok is False
    assert "NO_CAMERA_FRAME" in reason
    assert "NO_FC_TELEMETRY" in reason

    # Both streams fresh + clean Pi health -> OK
    wd.record_frame(10.0)
    wd.record_fc_telemetry(10.0)
    clean_snap = PiHealthSnapshot(
        timestamp_s=10.0,
        cpu_temp_c=52.0,
        throttled_flags=0x0,
        active_flags=[],
        historical_flags=[],
        cpu_governor="performance",
        load_1m=0.8,
        healthy=True,
        reason="OK",
    )
    ok, reason = wd.evaluate(now_s=10.1, pi_snapshot=clean_snap)
    assert ok is True
    assert reason == "OK"

    # Undervoltage/throttle event immediately disables VO output
    bad_snap = PiHealthSnapshot(
        timestamp_s=10.2,
        cpu_temp_c=82.5,
        throttled_flags=0x50001,
        active_flags=["UNDERVOLTAGE_NOW"],
        historical_flags=["UNDERVOLTAGE_OCCURRED", "THROTTLED_OCCURRED"],
        cpu_governor="ondemand",
        load_1m=2.1,
        healthy=False,
        reason="HIGH_CPU_TEMP(82.5C>=80.0C);THROTTLED(0x50001:UNDERVOLTAGE_NOW)",
    )
    ok, reason = wd.evaluate(now_s=10.2, pi_snapshot=bad_snap)
    assert ok is False
    assert "UNDERVOLTAGE_NOW" in reason

    # Camera frame stall triggers safe stop even with clean Pi health
    ok, reason = wd.evaluate(now_s=10.6, pi_snapshot=clean_snap)
    assert ok is False
    assert "CAMERA_STALE" in reason


def test_v1_synthetic_benchmark_harness_smoke() -> None:
    report = run_benchmark_suite(
        resolutions=[(320, 240)],
        feature_caps=[150],
        num_frames=20,
        synthetic=True,
        pin_core=None,
    )
    assert report["source"] == "SYNTHETIC_DEV"
    assert len(report["cases"]) == 1
    c = report["cases"][0]
    assert c["frames_measured"] == 19
    assert c["mean_total_ms"] > 0.0
    assert c["sustainable_hz_mean"] > 0.0
    assert c["mean_inliers"] >= 10.0

