"""Bench verification script for FC .bin logs (props OFF, LOG_DISARMED=1).

Checks an ArduPilot DataFlash `.bin` log for real visual-odometry ingestion
records (`VISO`, `VISP`, `VISV`), companion NVF/NVAL diagnostics (`VPS_GATE`,
`VPS_TXN`, `VPS_TXHZ`, `VPS_MAV2`), and key FC parameters (`VISO_TYPE`,
`VISO_ORIENT`, `EK3_SRC2_*`, `EK3_SRC3_*`). Exits with code 2 (FAIL) if ZERO
`VISP`/`VISV`/`VISO` records appear.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Dict, List, Optional

from pymavlink import mavutil


@dataclass(frozen=True)
class BenchBinCheckResult:
    bin_path: str
    viso_count: int
    visp_count: int
    visv_count: int
    nvf_counts: Dict[str, int]
    nvf_latest: Dict[str, float]
    params: Dict[str, float]
    passed: bool
    failure_reasons: List[str]

    @property
    def total_vis_records(self) -> int:
        return self.viso_count + self.visp_count + self.visv_count


def check_bench_fc_bin(bin_path: str | Path) -> BenchBinCheckResult:
    p = Path(bin_path)
    if not p.is_file():
        raise FileNotFoundError(f"FC .bin log not found: {p}")

    mlog = mavutil.mavlink_connection(str(p))
    counts: Dict[str, int] = {"VISO": 0, "VISP": 0, "VISV": 0}
    nvf_counts: Dict[str, int] = {}
    nvf_latest: Dict[str, float] = {}
    params: Dict[str, float] = {}

    wanted = ["VISO", "VISP", "VISV", "NVF", "NVAL", "PARM"]
    while True:
        m = mlog.recv_match(type=wanted, blocking=False)
        if m is None:
            break
        mtype = m.get_type()
        if mtype in counts:
            counts[mtype] += 1
        elif mtype in ("NVF", "NVAL"):
            key = str(getattr(m, "Name", "")).strip("\x00 ")
            nvf_counts[key] = nvf_counts.get(key, 0) + 1
            nvf_latest[key] = float(getattr(m, "Value", 0.0))
        elif mtype == "PARM":
            params[str(getattr(m, "Name", "")).strip()] = float(getattr(m, "Value", 0.0))

    reasons: List[str] = []
    total_vis = counts["VISO"] + counts["VISP"] + counts["VISV"]
    if total_vis == 0:
        reasons.append("NO_VIS_RECORDS: FC .bin contains 0 VISO, 0 VISP, and 0 VISV records")
    if params.get("VISO_TYPE", 0.0) != 1.0:
        reasons.append(f"VISO_TYPE={params.get('VISO_TYPE', 'missing')} (expected 1)")
    if params.get("EK3_SRC2_POSXY", 0.0) == 0.0 and params.get("EK3_SRC2_VELXY", 0.0) == 0.0:
        reasons.append("EK3_SRC2 has no horizontal source (POSXY=0 and VELXY=0)")
    if params.get("EK3_SRC3_POSXY", 0.0) != 6.0 or params.get("EK3_SRC3_VELXY", 0.0) != 6.0:
        reasons.append(
            f"EK3_SRC3 mismatch (POSXY={params.get('EK3_SRC3_POSXY', 'missing')}, "
            f"VELXY={params.get('EK3_SRC3_VELXY', 'missing')}; expected 6, 6)"
        )

    return BenchBinCheckResult(
        bin_path=str(p),
        viso_count=counts["VISO"],
        visp_count=counts["VISP"],
        visv_count=counts["VISV"],
        nvf_counts=nvf_counts,
        nvf_latest=nvf_latest,
        params={
            k: params[k]
            for k in (
                "LOG_DISARMED",
                "VISO_TYPE",
                "VISO_ORIENT",
                "VISO_DELAY_MS",
                "EK3_SRC_OPTIONS",
                "EK3_SRC2_POSXY",
                "EK3_SRC2_VELXY",
                "EK3_SRC3_POSXY",
                "EK3_SRC3_VELXY",
                "RC7_OPTION",
            )
            if k in params
        },
        passed=(total_vis > 0),
        failure_reasons=reasons,
    )


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify FC .bin log contains VISP/VISV/VISO visual odometry records (fails if none appear)."
    )
    parser.add_argument("bin_file", help="Path to ArduPilot DataFlash .bin file")
    args = parser.parse_args(argv)

    res = check_bench_fc_bin(args.bin_file)
    print(f"BENCH BIN CHECK: {res.bin_path}")
    print(
        f"  VO Records -> VISO={res.viso_count}, VISP={res.visp_count}, VISV={res.visv_count} "
        f"(total={res.total_vis_records})"
    )
    print(f"  Key Params -> {res.params}")
    if res.nvf_latest:
        diag_summary = {
            k: res.nvf_latest[k]
            for k in ("VPS_GATE", "VPS_TXN", "VPS_TXHZ", "VPS_MAV2", "VPS_HLTH", "VPS_CONF", "VPS_H_M")
            if k in res.nvf_latest
        }
        print(f"  VPS NVF/NVAL -> counts={sum(res.nvf_counts.values())} latest={diag_summary}")
    if res.failure_reasons:
        print(f"  Warnings/Failures: {res.failure_reasons}")
    print(f"RESULT: {'PASS' if res.passed else 'FAIL'}")
    return 0 if res.passed else 2


if __name__ == "__main__":
    raise SystemExit(main())

