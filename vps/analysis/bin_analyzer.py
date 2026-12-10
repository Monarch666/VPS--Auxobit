"""ArduPilot DataFlash (.bin) parser, completeness validator, and visual report generator."""

from __future__ import annotations

from dataclasses import dataclass, asdict
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from pymavlink import mavutil

from vps.mavlink.diagnostics import REQUIRED_NVF_KEYS


REQUIRED_BIN_SCHEMAS: Dict[str, Tuple[str, ...]] = {
    "GPS": ("TimeUS", "Lat", "Lng", "Alt"),
    "BARO": ("TimeUS", "Alt"),
    "IMU": ("TimeUS", "GyrX", "AccX"),
    "ATT": ("TimeUS", "Roll", "Pitch", "Yaw"),
    "RCIN": ("TimeUS", "C1"),
    "PARM": ("Name", "Value"),
    "XKF1": ("TimeUS", "PN", "PE", "PD", "VN", "VE"),
    "XKF4": ("TimeUS", "SV", "SP", "SS"),
    "XKFS": ("TimeUS", "SS"),
    "VISO": ("TimeUS", "dt", "PosDX", "PosDY"),
    "NVF": ("TimeUS", "Name", "Value"),
    "MSG": ("TimeUS", "Message"),
}

CORE_NVF_KEYS: Tuple[str, ...] = (
    "VPS_CONF",
    "VPS_H_M",
    "VPS_VN",
    "VPS_VE",
    "VPS_RAW_N",
    "VPS_RAW_E",
    "VPS_HLTH",
)

_EARTH_R_M = 6378137.0


@dataclass(frozen=True)
class BinCompletenessReport:
    """Result of verifying required ArduPilot DataFlash messages, columns, and NVF keys."""

    is_complete: bool
    missing_messages: List[str]
    missing_fields: Dict[str, List[str]]
    missing_nvf_keys: List[str]
    message_counts: Dict[str, int]


@dataclass(frozen=True)
class BinAnalysisResult:
    """Summary metrics and artifact paths computed solely from FC .bin log."""

    bin_path: str
    completeness: BinCompletenessReport
    duration_s: float
    switch_events_s: List[Tuple[float, int]]
    vps_window_duration_s: float
    gps_vs_ekf_rmse_m: float
    vps_raw_vs_gps_rmse_m: float
    vps_window_ekf_vs_gps_rmse_m: float
    vps_drift_m_per_min: float
    max_ekf_height_m: float
    mean_confidence: float
    confidence_error_corr: float
    key_params: Dict[str, float]
    statustext_messages: List[str]
    plot_path: Optional[str]
    summary_json_path: Optional[str]


def _gps_to_local_ne(lat: np.ndarray, lon: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    if len(lat) == 0:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)
    lat0 = float(lat[0])
    lon0 = float(lon[0])
    n = np.radians(lat - lat0) * _EARTH_R_M
    e = np.radians(lon - lon0) * _EARTH_R_M * math.cos(math.radians(lat0))
    return n, e


def analyze_bin_log(
    bin_path: str | Path,
    out_dir: Optional[str | Path] = None,
    require_all_nvf_keys: bool = False,
    rc_switch_channel: Optional[int] = None,
) -> BinAnalysisResult:
    """Read an ArduPilot .bin DataFlash file via DFReader, validate schema, and compute metrics/plots."""
    p = Path(bin_path)
    if not p.is_file():
        raise FileNotFoundError(f"FC .bin log not found: {p}")

    mlog = mavutil.mavlink_connection(str(p))

    fmt_columns: Dict[str, set[str]] = {}
    counts: Dict[str, int] = {}
    parms: Dict[str, float] = {}
    msgs_txt: List[str] = []

    gps_t, gps_lat, gps_lon = [], [], []
    xkf1_t, xkf1_n, xkf1_e, xkf1_pd = [], [], [], []
    baro_t, baro_alt = [], []
    xkfs_t, xkfs_ss = [], []
    rcin_t, rcin_sw = [], []
    nvf_data: Dict[str, Tuple[List[float], List[float]]] = {}

    wanted = list(REQUIRED_BIN_SCHEMAS.keys()) + ["FMT", "NVAL", "VISP", "VISV"]
    while True:
        m = mlog.recv_match(type=wanted, blocking=False)
        if m is None:
            break
        mtype = m.get_type()
        counts[mtype] = counts.get(mtype, 0) + 1

        if mtype == "FMT":
            cols = {c.strip() for c in str(m.Columns).split(",") if c.strip()}
            fmt_columns[str(m.Name).strip()] = cols
            continue

        t_us = getattr(m, "TimeUS", None)
        t_s = float(t_us) * 1e-6 if t_us is not None else 0.0

        if mtype == "PARM":
            parms[str(m.Name).strip()] = float(m.Value)
        elif mtype == "MSG":
            txt = str(getattr(m, "Message", "")).strip()
            if txt:
                msgs_txt.append(txt)
        elif mtype == "GPS":
            if int(getattr(m, "I", 0)) == 0 and abs(float(m.Lat)) > 1e-5:
                gps_t.append(t_s)
                gps_lat.append(float(m.Lat))
                gps_lon.append(float(m.Lng))
        elif mtype == "XKF1":
            if int(getattr(m, "C", 0)) == 0:
                xkf1_t.append(t_s)
                xkf1_n.append(float(m.PN))
                xkf1_e.append(float(m.PE))
                xkf1_pd.append(float(m.PD))
        elif mtype == "BARO":
            if int(getattr(m, "I", 0)) == 0:
                baro_t.append(t_s)
                baro_alt.append(float(m.Alt))
        elif mtype == "XKFS":
            if int(getattr(m, "C", 0)) == 0:
                xkfs_t.append(t_s)
                xkfs_ss.append(int(m.SS))
        elif mtype == "RCIN" and rc_switch_channel is not None:
            col = f"C{int(rc_switch_channel)}"
            if hasattr(m, col):
                rcin_t.append(t_s)
                rcin_sw.append(float(getattr(m, col)))
        elif mtype in ("NVF", "NVAL"):
            k = str(getattr(m, "Name", "")).strip("\x00 ")
            v = float(getattr(m, "Value", 0.0))
            if k not in nvf_data:
                nvf_data[k] = ([], [])
            nvf_data[k][0].append(t_s)
            nvf_data[k][1].append(v)

    # 1. Schema & field completeness verification (ArduPilot 4.7+ uses NVAL and/or VISP/VISV/VISO)
    nvf_present = counts.get("NVF", 0) or counts.get("NVAL", 0)
    vis_present = counts.get("VISO", 0) + counts.get("VISP", 0) + counts.get("VISV", 0)
    missing_msgs: List[str] = []
    missing_fields: Dict[str, List[str]] = {}
    for msg_name, req_cols in REQUIRED_BIN_SCHEMAS.items():
        if msg_name == "NVF":
            tbl = "NVAL" if counts.get("NVAL", 0) > 0 else "NVF"
            if nvf_present == 0:
                missing_msgs.append("NVF")
            elif tbl in fmt_columns:
                absent = [c for c in req_cols if c not in fmt_columns[tbl]]
                if absent:
                    missing_fields["NVF"] = absent
            continue
        if msg_name == "VISO":
            if vis_present == 0:
                missing_msgs.append("VISO")
            elif counts.get("VISO", 0) > 0 and "VISO" in fmt_columns:
                absent = [c for c in req_cols if c not in fmt_columns["VISO"]]
                if absent:
                    missing_fields["VISO"] = absent
            continue
        if counts.get(msg_name, 0) == 0:
            missing_msgs.append(msg_name)
        elif msg_name in fmt_columns:
            absent = [c for c in req_cols if c not in fmt_columns[msg_name]]
            if absent:
                missing_fields[msg_name] = absent

    expected_nvf = REQUIRED_NVF_KEYS if require_all_nvf_keys else CORE_NVF_KEYS
    missing_nvf = [k for k in expected_nvf if k not in nvf_data]

    completeness = BinCompletenessReport(
        is_complete=(not missing_msgs and not missing_fields and not missing_nvf),
        missing_messages=missing_msgs,
        missing_fields=missing_fields,
        missing_nvf_keys=missing_nvf,
        message_counts={
            k: (nvf_present if k == "NVF" else (vis_present if k == "VISO" else counts.get(k, 0)))
            for k in REQUIRED_BIN_SCHEMAS.keys()
        },
    )

    # Align relative timestamps
    all_t0 = [arr[0] for arr in (gps_t, xkf1_t, baro_t, xkfs_t) if arr]
    t0 = min(all_t0) if all_t0 else 0.0
    all_t1 = [arr[-1] for arr in (gps_t, xkf1_t, baro_t, xkfs_t) if arr]
    t1 = max(all_t1) if all_t1 else t0
    duration_s = max(0.0, t1 - t0)

    gps_t_rel = np.array(gps_t) - t0
    gps_n, gps_e = _gps_to_local_ne(np.array(gps_lat), np.array(gps_lon))
    xkf_t_rel = np.array(xkf1_t) - t0
    xkf_n = np.array(xkf1_n)
    xkf_e = np.array(xkf1_e)
    xkf_h = -np.array(xkf1_pd)

    # Detect exact source-set switch timestamps from XKFS.SS (0=Set1 GPS, 1=Set2, 2=Set3 VPS)
    switch_events: List[Tuple[float, int]] = []
    for i in range(1, len(xkfs_ss)):
        if xkfs_ss[i] != xkfs_ss[i - 1]:
            switch_events.append((float(xkfs_t[i] - t0), int(xkfs_ss[i])))

    # Interpolate GPS onto XKF1 timeline for error comparison
    gps_vs_ekf_rmse = 0.0
    vps_win_ekf_rmse = 0.0
    vps_win_dur = 0.0
    if len(gps_t_rel) >= 2 and len(xkf_t_rel) >= 2:
        g_n_i = np.interp(xkf_t_rel, gps_t_rel, gps_n)
        g_e_i = np.interp(xkf_t_rel, gps_t_rel, gps_e)
        ekf_err = np.hypot(xkf_n - g_n_i, xkf_e - g_e_i)
        gps_vs_ekf_rmse = float(np.sqrt(np.mean(ekf_err ** 2)))

        if xkfs_t and any(s in (1, 2) for s in xkfs_ss):
            ss_arr = np.interp(xkf_t_rel, np.array(xkfs_t) - t0, np.array(xkfs_ss, dtype=np.float64)) >= 0.5
            if np.any(ss_arr):
                vps_win_ekf_rmse = float(np.sqrt(np.mean(ekf_err[ss_arr] ** 2)))
                vps_win_dur = float(np.sum(ss_arr)) * (duration_s / max(1, len(xkf_t_rel)))

    # Raw VPS position error & drift vs GPS
    vps_raw_rmse = 0.0
    vps_drift_m_per_min = 0.0
    conf_vals = np.array(nvf_data["VPS_CONF"][1]) if "VPS_CONF" in nvf_data else np.array([])
    mean_conf = float(np.mean(conf_vals)) if len(conf_vals) else 0.0
    conf_corr = 0.0

    if "VPS_RAW_N" in nvf_data and "VPS_RAW_E" in nvf_data and len(gps_t_rel) >= 2:
        rn_t = np.array(nvf_data["VPS_RAW_N"][0]) - t0
        rn_v = np.array(nvf_data["VPS_RAW_N"][1])
        re_t = np.array(nvf_data["VPS_RAW_E"][0]) - t0
        re_v = np.interp(rn_t, re_t, np.array(nvf_data["VPS_RAW_E"][1]))
        gn_r = np.interp(rn_t, gps_t_rel, gps_n)
        ge_r = np.interp(rn_t, gps_t_rel, gps_e)
        # Align start offsets for path shape error + drift rate
        raw_err = np.hypot((rn_v - rn_v[0]) - (gn_r - gn_r[0]), (re_v - re_v[0]) - (ge_r - ge_r[0]))
        vps_raw_rmse = float(np.sqrt(np.mean(raw_err ** 2)))
        dt_span = max(1e-3, float(rn_t[-1] - rn_t[0]))
        vps_drift_m_per_min = float(raw_err[-1]) / (dt_span / 60.0)

        if len(conf_vals) >= 3:
            c_t = np.array(nvf_data["VPS_CONF"][0]) - t0
            err_at_c = np.interp(c_t, rn_t, raw_err)
            if float(np.std(conf_vals)) > 1e-6 and float(np.std(err_at_c)) > 1e-6:
                conf_corr = float(np.corrcoef(conf_vals, err_at_c)[0, 1])

    key_parm_names = [
        "VISO_TYPE", "VISO_DELAY_MS", "EK3_SRC_OPTIONS",
        "EK3_SRC1_POSXY", "EK3_SRC1_VELXY",
        "EK3_SRC2_POSXY", "EK3_SRC2_VELXY",
        "EK3_SRC3_POSXY", "EK3_SRC3_VELXY",
        "RC7_OPTION", "SERIAL0_PROTOCOL", "SERIAL2_PROTOCOL", "LOG_BITMASK",
    ]
    key_parms = {k: parms[k] for k in key_parm_names if k in parms}

    plot_path_str: Optional[str] = None
    json_path_str: Optional[str] = None
    if out_dir is not None:
        od = Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            plt = None  # type: ignore[assignment]
        if plt is not None:
            fig, axes = plt.subplots(2, 2, figsize=(13, 9))

            # 1. Trajectory: GPS vs EKF vs Raw VPS
            ax = axes[0, 0]
            if len(gps_n):
                ax.plot(gps_e, gps_n, "c--", lw=1.4, label="GPS")
            if len(xkf_n):
                ax.plot(xkf_e, xkf_n, "b-", lw=1.6, label="EKF3 (XKF1)")
            if "VPS_RAW_N" in nvf_data and "VPS_RAW_E" in nvf_data:
                rn = np.array(nvf_data["VPS_RAW_N"][1])
                re = np.interp(nvf_data["VPS_RAW_N"][0], nvf_data["VPS_RAW_E"][0], nvf_data["VPS_RAW_E"][1])
                ax.plot(re, rn, "g:", lw=1.5, label="VPS Raw")
            ax.set_title("2D Path Comparison (.bin)")
            ax.set_xlabel("East (m)")
            ax.set_ylabel("North (m)")
            ax.axis("equal")
            ax.grid(True, alpha=0.3)
            ax.legend()

            # 2. Height & Source-Set Switch Trace
            ax = axes[0, 1]
            if len(xkf_h):
                ax.plot(xkf_t_rel, xkf_h, "b-", label="-XKF1.PD")
            if "VPS_H_M" in nvf_data:
                ax.plot(np.array(nvf_data["VPS_H_M"][0]) - t0, nvf_data["VPS_H_M"][1], "g.", ms=3, label="NVF VPS_H_M")
            for sw_t, sw_s in switch_events:
                ax.axvline(sw_t, color="orange" if sw_s == 1 else "purple", ls="--", label=f"XKFS->Set{sw_s+1} ({sw_t:.1f}s)")
            ax.set_title("Height & EKF Source Switches")
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Height (m)")
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)

            # 3. Position Error Over Time
            ax = axes[1, 0]
            if len(gps_t_rel) >= 2 and len(xkf_t_rel) >= 2:
                ax.plot(xkf_t_rel, ekf_err, "b-", label="EKF vs GPS")
            for sw_t, sw_s in switch_events:
                ax.axvline(sw_t, color="orange" if sw_s == 1 else "purple", ls="--")
            ax.set_title(f"EKF vs GPS Error (Drift: {vps_drift_m_per_min:.2f} m/min)")
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("2D Error (m)")
            ax.grid(True, alpha=0.3)
            ax.legend()

            # 4. Confidence vs Error
            ax = axes[1, 1]
            if len(conf_vals):
                c_t = np.array(nvf_data["VPS_CONF"][0]) - t0
                ax.plot(c_t, conf_vals, "m-", label="NVF VPS_CONF")
            ax.set_title(f"VPS Confidence (Mean={mean_conf:.2f})")
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Confidence [0..1]")
            ax.set_ylim(-0.05, 1.05)
            ax.grid(True, alpha=0.3)
            if ax.get_legend_handles_labels()[0]:
                ax.legend()

            fig.tight_layout()
            pp = od / f"{p.stem}_analysis.png"
            fig.savefig(pp, dpi=130)
            plt.close(fig)
            plot_path_str = str(pp)

        jp = od / f"{p.stem}_summary.json"
        res_obj = BinAnalysisResult(
            bin_path=str(p),
            completeness=completeness,
            duration_s=duration_s,
            switch_events_s=switch_events,
            vps_window_duration_s=vps_win_dur,
            gps_vs_ekf_rmse_m=gps_vs_ekf_rmse,
            vps_raw_vs_gps_rmse_m=vps_raw_rmse,
            vps_window_ekf_vs_gps_rmse_m=vps_win_ekf_rmse,
            vps_drift_m_per_min=vps_drift_m_per_min,
            max_ekf_height_m=float(np.max(xkf_h)) if len(xkf_h) else 0.0,
            mean_confidence=mean_conf,
            confidence_error_corr=conf_corr,
            key_params=key_parms,
            statustext_messages=msgs_txt[:40],
            plot_path=plot_path_str,
            summary_json_path=str(jp),
        )
        jp.write_text(json.dumps(asdict(res_obj), indent=2), encoding="utf-8")
        json_path_str = str(jp)
        return res_obj

    return BinAnalysisResult(
        bin_path=str(p),
        completeness=completeness,
        duration_s=duration_s,
        switch_events_s=switch_events,
        vps_window_duration_s=vps_win_dur,
        gps_vs_ekf_rmse_m=gps_vs_ekf_rmse,
        vps_raw_vs_gps_rmse_m=vps_raw_rmse,
        vps_window_ekf_vs_gps_rmse_m=vps_win_ekf_rmse,
        vps_drift_m_per_min=vps_drift_m_per_min,
        max_ekf_height_m=float(np.max(xkf_h)) if len(xkf_h) else 0.0,
        mean_confidence=mean_conf,
        confidence_error_corr=conf_corr,
        key_params=key_parms,
        statustext_messages=msgs_txt[:40],
        plot_path=plot_path_str,
        summary_json_path=json_path_str,
    )
