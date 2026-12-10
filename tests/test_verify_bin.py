"""Tests for DataFlash `.bin` verifier (`verify_bin.py`)."""

from __future__ import annotations

from pathlib import Path

from verify_bin import verify_bin, main as verify_main
from vps.analysis.bin_writer import DataFlashBinWriter


def _write_minimal_bin(path: Path, vis_stop_at_s: float | None = None, src3_velxy: float = 6.0) -> Path:
    with DataFlashBinWriter(path) as w:
        w.register_format("PARM", "QNf", "TimeUS,Name,Value")
        w.register_format("EV", "QB", "TimeUS,Id")
        w.register_format("VISP", "QffffB", "TimeUS,PX,PY,PZ,PErr,Q")
        w.register_format("VISV", "QffffB", "TimeUS,VX,VY,VZ,VErr,Q")
        w.register_format("XKFS", "QBB", "TimeUS,C,SS")
        w.register_format("MSG", "QZ", "TimeUS,Message")

        w.write("PARM", 1_000_000, "VISO_TYPE", 1.0)
        w.write("PARM", 1_000_000, "EK3_SRC_OPTIONS", 0.0)
        w.write("PARM", 1_000_000, "EK3_SRC3_POSXY", 0.0)
        w.write("PARM", 1_000_000, "EK3_SRC3_VELXY", src3_velxy)

        w.write("EV", 5_000_000, 10)   # ARMED at 5.0 s
        w.write("XKFS", 5_000_000, 0, 0)
        for k in range(250):           # 5.0 s .. 17.5 s @ 20 Hz
            t_s = 5.0 + k * 0.05
            if vis_stop_at_s is not None and t_s > vis_stop_at_s:
                continue
            t_us = int(round(t_s * 1e6))
            w.write("VISP", t_us, 0.1 * k, -0.05 * k, -5.0, 0.5, 100)
            w.write("VISV", t_us, 0.5 + 0.1 * (k % 5), -0.2, 0.0, 0.3, 100)
        w.write("EV", 17_500_000, 11)  # DISARMED at 17.5 s
    return path


def test_verify_bin_fails_on_armed_vis_stop_and_reports_exact_time(tmp_path) -> None:
    bad = _write_minimal_bin(tmp_path / "stopped.bin", vis_stop_at_s=10.5)
    rep = verify_bin(bad)
    assert rep.passed is False
    assert rep.armed_continuity.passed is False
    assert rep.armed_continuity.max_gap_armed_s > 6.5
    assert any(abs(ev["stop_s"] - 10.5) < 0.1 for ev in rep.armed_continuity.stop_events)
    assert verify_main([str(bad)]) == 2


def test_verify_bin_passes_when_continuous_while_armed(tmp_path) -> None:
    good = _write_minimal_bin(tmp_path / "continuous.bin", vis_stop_at_s=None)
    rep = verify_bin(good)
    assert rep.passed is True
    assert rep.armed_continuity.passed is True
    assert rep.armed_continuity.stop_events == []
    assert verify_main([str(good)]) == 0


def test_verify_bin_catches_real_1249_flight_stop_at_115_38s() -> None:
    real_bin = Path(
        r"C:\Users\aadar\.gemini\antigravity\brain\570db317-2e8e-4962-88ac-ca80b5425bf1\.user_uploaded\media_1796542548730_a80eec87.bin"
    )
    if not real_bin.is_file():
        return
    rep = verify_bin(real_bin)
    assert rep.passed is False
    assert rep.armed_continuity.passed is False
    assert any(abs(ev["stop_s"] - 115.38) < 0.5 for ev in rep.armed_continuity.stop_events)
