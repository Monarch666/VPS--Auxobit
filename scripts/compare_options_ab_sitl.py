"""Run V4 SITL comparison between Option A (velocity_only) and Option B (raw_gps_anchor)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vps.sim.sitl_harness import compare_options_a_vs_b


def main() -> int:
    rep = compare_options_a_vs_b()
    a, b = rep.option_a, rep.option_b

    out_dir = Path("reports")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save visual comparison plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))

    na = [r["true_n"] for r in b.records]
    ea = [r["true_e"] for r in b.records]
    ga = [r["gps_n"] for r in b.records]
    ge = [r["gps_e"] for r in b.records]
    ax1.plot(ea, na, "k-", lw=2.0, label="Ground Truth")
    ax1.plot(ge, ga, "c:", lw=1.2, label="Raw GPS (noisy)")
    ax1.plot([r["ekf_e"] for r in a.records], [r["ekf_n"] for r in a.records], "b--", lw=1.6, label="Option A (Vel-Only)")
    ax1.plot([r["ekf_e"] for r in b.records], [r["ekf_n"] for r in b.records], "g-", lw=1.8, label="Option B (Raw-GPS Anchor)")
    ax1.set_title("SITL Top-Down Trajectory (GPS -> VPS -> GPS)")
    ax1.set_xlabel("East (m)")
    ax1.set_ylabel("North (m)")
    ax1.axis("equal")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ta = [r["t_s"] for r in a.records]
    ax2.plot(ta, [r["err_2d"] for r in a.records], "b--", lw=1.6, label=f"Option A RMSE={a.vps_leg_rmse_2d_m:.2f}m")
    ax2.plot(ta, [r["err_2d"] for r in b.records], "g-", lw=1.8, label=f"Option B RMSE={b.vps_leg_rmse_2d_m:.2f}m")
    ax2.axvline(a.switch_to_vps_s, color="orange", linestyle="--", label=f"Switch->VPS ({a.switch_to_vps_s:.1f}s)")
    ax2.axvline(a.switch_to_gps_s, color="purple", linestyle=":", label=f"Switch->GPS ({a.switch_to_gps_s:.1f}s)")
    ax2.set_title("2D EKF Position Error vs Time")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("2D Error (m)")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    fig.tight_layout()
    plot_path = out_dir / "v4_options_ab_sitl.png"
    fig.savefig(plot_path, dpi=140)
    plt.close(fig)

    summary = {
        "recommended_mode": rep.recommended_mode,
        "rationale": rep.rationale,
        "option_a": {k: v for k, v in a.__dict__.items() if k != "records"},
        "option_b": {k: v for k, v in b.__dict__.items() if k != "records"},
        "plot": str(plot_path),
    }
    json_path = out_dir / "v4_options_ab_sitl.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== SITL Option A vs Option B Comparison ===")
    print(f"Option A (velocity_only)  : RMSE={a.vps_leg_rmse_2d_m:.3f}m MaxErr={a.vps_leg_max_err_m:.3f}m HoverDrift={a.hover_hold_drift_m:.3f}m SwitchStep={a.switch_transient_step_m:.3f}m FinalErrPct={a.final_vps_err_pct_of_dist:.2f}%")
    print(f"Option B (raw_gps_anchor) : RMSE={b.vps_leg_rmse_2d_m:.3f}m MaxErr={b.vps_leg_max_err_m:.3f}m HoverDrift={b.hover_hold_drift_m:.3f}m SwitchStep={b.switch_transient_step_m:.3f}m FinalErrPct={b.final_vps_err_pct_of_dist:.2f}%")
    print(f"Recommended: {rep.recommended_mode}")
    print(f"Plot saved: {plot_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

