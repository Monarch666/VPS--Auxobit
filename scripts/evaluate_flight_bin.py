"""CLI tool to evaluate ArduPilot `.bin` VIO logs vs GPS and run improved VIO replay."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from vps.analysis.vio_evaluator import (
    VIOEvalReport,
    evaluate_bin_log,
    replay_bin_with_anchor_vio,
    replay_bin_with_improved_vio,
)


def _print_report(rep: VIOEvalReport) -> None:
    print(f"\n=== {rep.source_label}: {Path(rep.path).name} ===")
    print(
        f"Duration={rep.duration_s:.1f}s  MaxH={rep.max_height_m:.1f}m  "
        f"IMU={rep.imu_hz:.1f}Hz  VIS={rep.vis_rate_hz:.1f}Hz  "
        f"RTime_delay={rep.median_rtime_delay_ms:.1f}ms"
    )
    if rep.mean_snr is not None:
        print(
            f"Quality: mean_SNR={rep.mean_snr:.2f}  mean_CONF={rep.mean_conf:.3f}  "
            f"LIMITED_frac={100.0 * (rep.limited_frac or 0.0):.1f}%"
        )
    print("Band      N   meanH  corrXY  bestLag(s) corr@Lag  hov(m/s) hov(px/f) ovr(m/s)  rotCorrR rotCorrRaw  rot(deg) scale")
    for b_name in ("all", "<20m", "20-45m", ">=45m", "25-35m"):
        b = rep.bands.get(b_name)
        if b is None or b.sample_count == 0:
            continue
        print(
            f"{b.band:<8s} {b.sample_count:5d} {b.mean_height_m:5.1f}  "
            f"{b.corr_xy:6.3f}  {b.best_lag_s:+8.2f}   {b.corr_at_best_lag:7.3f}  "
            f"{b.noise_mps_hover:8.3f}  {b.noise_px_frame_hover:8.3f} {b.noise_mps_overall:8.3f}   "
            f"{b.rot_corr_residual:8.3f} {b.rot_corr_raw:9.3f}  {b.rot_deg:+7.2f}  {b.scale:5.3f}"
        )
    sh = rep.step_hist
    print(
        f"PosSteps (n={sh.count}): max={sh.max_step_m:.4f}m p95={sh.p95_step_m:.4f}m "
        f"p99={sh.p99_step_m:.4f}m count>0.2m={sh.count_gt_0_2m} bins={sh.bins}"
    )
    print(
        f"PosErr vs GPS: EKF rms={rep.ekf_pos_error.rms_m:.2f}m (>=45m={rep.ekf_pos_error.high_alt_rms_m:.2f}m, max={rep.ekf_pos_error.max_m:.2f}m) | "
        f"VIS rms={rep.vis_pos_error.rms_m:.2f}m (>=45m={rep.vis_pos_error.high_alt_rms_m:.2f}m, max={rep.vis_pos_error.max_m:.2f}m)"
    )
    print(
        f"Acceptance: hovPosStd={rep.hover_pos_std_m:.3f}m  EKF_velRMS={rep.ekf_vs_gps_vel_rms_mps:.3f}m/s  "
        f"legScale={rep.disp_scale_median:.3f} (err={rep.disp_scale_error_pct:.2f}%, spdDep={rep.scale_depends_on_speed} r={rep.scale_speed_corr:.3f})  "
        f"calTOFF={rep.calibrated_toff_ms:+.1f}ms"
    )
    if rep.nees is not None:
        print(
            f"NEES (2-DOF target~2.0, 95%<=5.99): "
            f"posMean={rep.nees.pos_mean_nees:.2f} (med={rep.nees.pos_median_nees:.2f}, in95={100.0 * rep.nees.pos_in_95_pct:.1f}%, PErr={rep.nees.mean_pos_std_m:.2f}m, n={rep.nees.pos_count}) | "
            f"velMean={rep.nees.vel_mean_nees:.2f} (med={rep.nees.vel_median_nees:.2f}, in95={100.0 * rep.nees.vel_in_95_pct:.1f}%, VErr={rep.nees.mean_vel_std_mps:.2f}m/s, n={rep.nees.vel_count})"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate flight .bin VIO quality vs GPS.")
    parser.add_argument("bins", nargs="+", help="Path(s) to ArduPilot .bin files")
    parser.add_argument("--replay", action="store_true", help="Also run closed-loop replay through improved legacy VIO")
    parser.add_argument("--anchor-replay", action="store_true", help="Also run closed-loop replay through new reference-anchor VIO")
    parser.add_argument("--pixel-noise-px", type=float, default=1.25, help="Replay pixel noise sigma (px/frame)")
    parser.add_argument("--json-out", default="", help="Optional path to dump JSON metrics")
    args = parser.parse_args()

    out = []
    for bp in args.bins:
        raw_rep = evaluate_bin_log(bp)
        _print_report(raw_rep)
        out.append(raw_rep.to_dict())
        if args.replay:
            rep_new = replay_bin_with_improved_vio(bp, pixel_noise_px=args.pixel_noise_px)
            _print_report(rep_new)
            out.append(rep_new.to_dict())
        if args.anchor_replay:
            rep_anc = replay_bin_with_anchor_vio(bp, pixel_noise_px=args.pixel_noise_px)
            _print_report(rep_anc)
            out.append(rep_anc.to_dict())

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

