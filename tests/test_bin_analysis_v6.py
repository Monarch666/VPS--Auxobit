"""Tests for Milestone V6: ArduPilot .bin completeness check and analyzer plots."""

from pathlib import Path
import pytest

from scripts.check_bench_fc_bin import check_bench_fc_bin, main as bench_bin_main
from vps.analysis.bin_analyzer import analyze_bin_log
from vps.sim.sitl_harness import export_sitl_run_to_bin, run_sitl_mission_loop


def test_real_fc_baseline_bin_fails_completeness_without_viso_and_nvf(tmp_path) -> None:
    """Completeness validator MUST fail on baseline pre-VPS FC log missing VISO/NVF."""
    fc_log = Path(r"E:\VPS\data\flight_logs\log_36_2026-11-21-14-24-24.bin")
    if not fc_log.is_file():
        pytest.skip("Baseline FC .bin log not present")

    res = analyze_bin_log(fc_log, out_dir=tmp_path)
    assert res.completeness.is_complete is False
    assert "VISO" in res.completeness.missing_messages
    assert "NVF" in res.completeness.missing_messages
    assert res.completeness.message_counts["GPS"] > 0
    assert res.completeness.message_counts["XKF1"] > 0
    assert res.completeness.message_counts["XKFS"] > 0
    assert res.completeness.message_counts["RCIN"] > 0


def test_sitl_bin_completeness_pass_and_analysis_metrics(tmp_path) -> None:
    metrics = run_sitl_mission_loop("raw_gps_anchor", duration_s=56.0)
    bin_file = export_sitl_run_to_bin(metrics, tmp_path / "sitl_vps.bin")

    res = analyze_bin_log(bin_file, out_dir=tmp_path / "out", rc_switch_channel=8)
    assert res.completeness.is_complete is True
    assert res.completeness.missing_messages == []
    assert res.completeness.missing_nvf_keys == []
    assert len(res.switch_events_s) == 2
    assert abs(res.switch_events_s[0][0] - 8.0) < 0.2 and res.switch_events_s[0][1] == 1
    assert abs(res.switch_events_s[1][0] - 48.0) < 0.2 and res.switch_events_s[1][1] == 0
    assert res.gps_vs_ekf_rmse_m < 1.5
    assert res.vps_drift_m_per_min < 2.0
    assert res.plot_path is not None and Path(res.plot_path).is_file()
    assert res.summary_json_path is not None and Path(res.summary_json_path).is_file()


def test_bin_completeness_fails_if_single_required_nvf_key_missing(tmp_path) -> None:
    metrics = run_sitl_mission_loop("raw_gps_anchor", duration_s=12.0)
    bad_bin = export_sitl_run_to_bin(
        metrics,
        tmp_path / "sitl_missing_nvf.bin",
        omit_nvf_keys={"VPS_RAW_N"},
    )
    res = analyze_bin_log(bad_bin)
    assert res.completeness.is_complete is False
    assert res.completeness.missing_nvf_keys == ["VPS_RAW_N"]


def test_bench_fc_bin_checker_fails_without_vis_and_passes_with_viso(tmp_path) -> None:
    # 1. Real baseline .bin without VISO/VISP/VISV MUST fail (rc=2)
    fc_log = Path(r"E:\VPS\data\flight_logs\log_36_2026-11-21-14-24-24.bin")
    if fc_log.is_file():
        r_fail = check_bench_fc_bin(fc_log)
        assert r_fail.passed is False
        assert r_fail.total_vis_records == 0
        assert bench_bin_main([str(fc_log)]) == 2

    # 2. Valid SITL/bench .bin WITH VISO records MUST pass (rc=0)
    metrics = run_sitl_mission_loop("raw_gps_anchor", duration_s=10.0)
    ok_bin = export_sitl_run_to_bin(metrics, tmp_path / "bench_ok.bin")
    r_ok = check_bench_fc_bin(ok_bin)
    assert r_ok.passed is True
    assert r_ok.viso_count > 0
    assert bench_bin_main([str(ok_bin)]) == 0

