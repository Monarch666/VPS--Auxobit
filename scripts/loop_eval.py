"""Loop-closure offline evaluator (`loop_eval.py`) for recorded datasets + FC `.bin` truth."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
from typing import Dict, List, Optional

import cv2
import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from vps.analysis.vio_evaluator import extract_flight_data
from vps.config import VPSConfig
from vps.mavlink.frame_alignment import wgs84_delta_ned_m
from vps.vo.anchor_vio import AnchorRegistrationVIO
from vps.vo.loop_closure import LoopClosureEngine


def evaluate_loop_closure_dataset(
    recording_csv: str | Path,
    bin_path: Optional[str | Path] = None,
    config_path: str | Path = "config/pi4_imx296.yaml",
    time_shift_s: Optional[float] = None,
) -> Dict[str, object]:
    csv_p = Path(recording_csv)
    if not csv_p.is_file():
        raise FileNotFoundError(f"Recording CSV not found: {csv_p}")
    cfg_p = Path(config_path)
    cfg = VPSConfig.from_yaml(cfg_p) if cfg_p.is_file() else VPSConfig()

    with csv_p.open("r", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError(f"Recording CSV {csv_p} is empty")

    sample_frame = None
    for row in rows:
        jrel = (row.get("jpeg_file") or "").strip()
        if jrel and (csv_p.parent / jrel).is_file():
            sample_frame = cv2.imread(str(csv_p.parent / jrel), cv2.IMREAD_GRAYSCALE)
            break
    if sample_frame is None:
        raise ValueError(f"No recorded JPEG frames found relative to {csv_p}")

    cfg.camera.proc_height, cfg.camera.proc_width = int(sample_frame.shape[0]), int(sample_frame.shape[1])
    vo = AnchorRegistrationVIO(cfg.camera, cfg.vo, cfg.height)
    lc = LoopClosureEngine(
        max_keyframes=int(cfg.vo.lc_max_keyframes),
        max_orb_features=int(cfg.vo.lc_max_orb_features),
        min_inliers=int(cfg.vo.lc_min_inliers),
        min_inlier_ratio=float(cfg.vo.lc_min_inlier_ratio),
    )

    flight = extract_flight_data(bin_path) if bin_path is not None else None
    t0_rec = float(rows[0]["timestamp_ns"]) * 1e-9
    shift = (float(flight.xkf_t[0] - t0_rec) if (flight is not None and flight.xkf_t.size > 0) else 0.0) if time_shift_s is None else float(time_shift_s)

    candidates = 0
    accepted = 0
    rejected_by_reason: Dict[str, int] = {}
    false_positives = 0
    closures: List[Dict[str, object]] = []
    takeoff_reloc: List[Dict[str, object]] = []

    offset_ne = np.zeros(2, dtype=np.float64)
    for idx, row in enumerate(rows):
        jrel = (row.get("jpeg_file") or "").strip()
        if not jrel or not (csv_p.parent / jrel).is_file():
            continue
        frame = cv2.imread(str(csv_p.parent / jrel), cv2.IMREAD_GRAYSCALE)
        if frame is None:
            continue
        t_s = float(row["timestamp_ns"]) * 1e-9
        h_val = float(row.get("h_m", 15.0))
        att = np.array(
            [float(row.get("roll_rad", 0.0)), float(row.get("pitch_rad", 0.0)), float(row.get("yaw_rad", 0.0))],
            dtype=np.float64,
        )
        est = vo.process_frame(frame, t_s, h_val if h_val > 0 else 15.0, att, ignore_height_bounds=True)

        if flight is not None and flight.gps_t.size > 0:
            t_b = t_s + shift
            gn = float(np.interp(t_b, flight.gps_t, flight.gps_n))
            ge = float(np.interp(t_b, flight.gps_t, flight.gps_e))
            if idx == 0:
                offset_ne = np.array([gn, ge], dtype=np.float64) - est.pos_ned_m[:2]

        pose_ne = est.pos_ned_m[:2] + offset_ne
        res = lc.process_frame(
            y_plane=frame,
            t_s=t_s,
            pose_ne=pose_ne,
            yaw_rad=float(att[2]),
            height_m=max(0.5, float(est.height_m)),
            f_eff_px=float(vo.intr.f_eff_px),
            pos_std_m=float(est.pos_std_m),
            offset_ne=offset_ne,
        )
        if res.lc_rej != 2:  # not NO_CANDIDATE
            candidates += 1
        if res.accepted:
            accepted += 1
            after_ne = pose_ne + res.correction_ne
            err_before = None
            err_after = None
            improved = True
            if flight is not None and flight.gps_t.size > 0:
                t_b = t_s + shift
                gn = float(np.interp(t_b, flight.gps_t, flight.gps_n))
                ge = float(np.interp(t_b, flight.gps_t, flight.gps_e))
                err_before = float(math.hypot(float(pose_ne[0] - gn), float(pose_ne[1] - ge)))
                err_after = float(math.hypot(float(after_ne[0] - gn), float(after_ne[1] - ge)))
                improved = err_after <= err_before
                if not improved:
                    false_positives += 1
            rec = {
                "t_s": round(t_s, 2),
                "kf_id": int(res.matched_kf_id),
                "inliers": int(res.lc_inl),
                "corr_m": round(float(res.lc_err_m), 3),
                "err_before_m": round(err_before, 3) if err_before is not None else None,
                "err_after_m": round(err_after, 3) if err_after is not None else None,
                "improved": bool(improved),
                "takeoff_reloc_err_m": round(float(res.takeoff_reloc_err_m), 3),
            }
            closures.append(rec)
            if res.takeoff_reloc_err_m >= 0.0:
                takeoff_reloc.append(rec)
        else:
            rejected_by_reason[res.reason] = rejected_by_reason.get(res.reason, 0) + 1

    return {
        "recording_csv": str(csv_p),
        "bin_path": str(bin_path) if bin_path else None,
        "keyframes": len(lc.keyframes),
        "candidates": candidates,
        "accepted": accepted,
        "false_positives": false_positives,
        "rejected_by_reason": rejected_by_reason,
        "closures": closures,
        "takeoff_relocalization": takeoff_reloc,
        "pass": bool(false_positives == 0),
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate W6 loop closure in shadow mode on recorded datasets.")
    ap.add_argument("--csv", required=True, help="Path to recorded flight_YYYYMMDD_HHMMSS.csv")
    ap.add_argument("--bin", default=None, help="Optional ArduPilot .bin for GPS ground truth error-before/after")
    ap.add_argument("--config", default="config/pi4_imx296.yaml", help="Config YAML")
    ap.add_argument("--json-out", default="", help="Optional JSON output path")
    args = ap.parse_args(argv)

    rep = evaluate_loop_closure_dataset(args.csv, bin_path=args.bin, config_path=args.config)
    print(json.dumps(rep, indent=2))
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return 0 if rep["pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())

