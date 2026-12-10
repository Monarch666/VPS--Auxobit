"""Milestone V1 Hardware Benchmark & Compute Budget Harness for Raspberry Pi 4.

Measures real Y-plane capture + Shi-Tomasi + Pyramidal LK (forward-backward) +
RANSAC latency across target low-res configurations so the compute budget is
grounded in measurements rather than assumptions.

Usage on Pi 4 (real camera):
    python scripts/benchmark_pi4.py --frames 300 --pin-core 1

Usage offline / CI (explicitly labeled synthetic ground texture):
    python scripts/benchmark_pi4.py --synthetic --frames 120 --out reports/v1_bench_synthetic.json
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, asdict
import json
from pathlib import Path
import platform
import sys
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vps.health.monitor import (
    apply_core_affinity,
    read_cpu_governor,
    sample_pi_health,
)


@dataclass
class BenchCaseResult:
    width: int
    height: int
    max_features: int
    frames_measured: int
    mean_total_ms: float
    p95_total_ms: float
    max_total_ms: float
    mean_detect_ms: float
    mean_lk_fb_ms: float
    mean_ransac_ms: float
    sustainable_hz_mean: float
    sustainable_hz_p95: float
    mean_inliers: float


def _generate_textured_frame_seq(
    width: int,
    height: int,
    num_frames: int,
    seed: int = 42,
) -> List[np.ndarray]:
    """Build deterministic shifted grayscale field-like images for offline timing."""
    rng = np.random.default_rng(seed)
    big_w, big_h = width + 256, height + 256
    base = rng.integers(55, 200, size=(big_h, big_w), dtype=np.uint8)
    base = cv2.GaussianBlur(base, (3, 3), 0.7)
    # Add high-contrast corner/rock landmarks
    for _ in range(180):
        x = int(rng.integers(10, big_w - 10))
        y = int(rng.integers(10, big_h - 10))
        val = int(rng.choice([25, 235]))
        cv2.circle(base, (x, y), int(rng.integers(2, 5)), val, -1)

    seq: List[np.ndarray] = []
    for i in range(num_frames):
        ox = 40 + int(30 * np.sin(i * 0.08))
        oy = 40 + int(25 * np.cos(i * 0.07))
        seq.append(base[oy : oy + height, ox : ox + width].copy())
    return seq


def _capture_pi_yuv_y_frames(width: int, height: int, num_frames: int) -> Tuple[List[np.ndarray], List[float]]:
    """Capture low-res YUV420 directly via Picamera2 and slice only the Y plane."""
    from picamera2 import Picamera2  # type: ignore

    picam = Picamera2()
    config = picam.create_video_configuration(
        main={"size": (width, height), "format": "YUV420"},
        buffer_count=4,
    )
    picam.configure(config)
    picam.start()
    frames: List[np.ndarray] = []
    cap_ms: List[float] = []
    try:
        # Warm-up 10 frames for AEC/AGC settle
        for _ in range(10):
            _ = picam.capture_array("main")
        for _ in range(num_frames):
            t0 = time.perf_counter()
            yuv = picam.capture_array("main")
            # YUV420 planar buffer has Y in top `height` rows
            y_plane = np.ascontiguousarray(yuv[:height, :width])
            cap_ms.append((time.perf_counter() - t0) * 1000.0)
            frames.append(y_plane)
    finally:
        picam.stop()
        picam.close()
    return frames, cap_ms


def benchmark_vo_kernel(
    frames: List[np.ndarray],
    max_features: int,
    lk_win: int = 15,
    lk_levels: int = 3,
    fb_thresh_px: float = 1.0,
) -> BenchCaseResult:
    """Measure Shi-Tomasi + Bidirectional Pyr-LK + RANSAC latency on grayscale frames."""
    h, w = frames[0].shape[:2]
    lk_params = dict(
        winSize=(lk_win, lk_win),
        maxLevel=lk_levels,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
    )

    total_ms: List[float] = []
    detect_ms: List[float] = []
    lk_ms: List[float] = []
    ransac_ms: List[float] = []
    inlier_counts: List[int] = []

    prev = frames[0]
    p0 = cv2.goodFeaturesToTrack(prev, maxCorners=max_features, qualityLevel=0.01, minDistance=12)

    for idx, cur in enumerate(frames[1:], start=1):
        t_frame0 = time.perf_counter()

        td0 = time.perf_counter()
        # Simulate real keyframe refresh cadence (~every 15 frames) or feature depletion
        if p0 is None or len(p0) < max(30, max_features // 2) or (idx % 15 == 0):
            p0 = cv2.goodFeaturesToTrack(prev, maxCorners=max_features, qualityLevel=0.01, minDistance=12)
        td1 = time.perf_counter()

        tl0 = time.perf_counter()
        if p0 is not None and len(p0) >= 8:
            p1, st_fwd, _ = cv2.calcOpticalFlowPyrLK(prev, cur, p0, None, **lk_params)
            p0r, st_bwd, _ = cv2.calcOpticalFlowPyrLK(cur, prev, p1, None, **lk_params)
            fb_err = np.linalg.norm((p0 - p0r).reshape(-1, 2), axis=1)
            ok = (st_fwd.ravel() == 1) & (st_bwd.ravel() == 1) & (fb_err <= fb_thresh_px)
            pts0 = p0.reshape(-1, 2)[ok]
            pts1 = p1.reshape(-1, 2)[ok]
        else:
            pts0 = np.empty((0, 2), dtype=np.float32)
            pts1 = np.empty((0, 2), dtype=np.float32)
        tl1 = time.perf_counter()

        tr0 = time.perf_counter()
        n_inl = 0
        if len(pts0) >= 6:
            _, inl = cv2.estimateAffinePartial2D(
                pts0, pts1, method=cv2.RANSAC, ransacReprojThreshold=1.5, maxIters=500
            )
            if inl is not None:
                n_inl = int(np.sum(inl))
                p0 = pts1[inl.ravel().astype(bool)].reshape(-1, 1, 2)
            else:
                p0 = None
        else:
            p0 = None
        tr1 = time.perf_counter()

        t_frame1 = time.perf_counter()
        prev = cur

        detect_ms.append((td1 - td0) * 1000.0)
        lk_ms.append((tl1 - tl0) * 1000.0)
        ransac_ms.append((tr1 - tr0) * 1000.0)
        total_ms.append((t_frame1 - t_frame0) * 1000.0)
        inlier_counts.append(n_inl)

    mean_tot = float(np.mean(total_ms))
    p95_tot = float(np.percentile(total_ms, 95))
    max_tot = float(np.max(total_ms))
    return BenchCaseResult(
        width=w,
        height=h,
        max_features=max_features,
        frames_measured=len(total_ms),
        mean_total_ms=mean_tot,
        p95_total_ms=p95_tot,
        max_total_ms=max_tot,
        mean_detect_ms=float(np.mean(detect_ms)),
        mean_lk_fb_ms=float(np.mean(lk_ms)),
        mean_ransac_ms=float(np.mean(ransac_ms)),
        sustainable_hz_mean=(1000.0 / mean_tot) if mean_tot > 0 else 0.0,
        sustainable_hz_p95=(1000.0 / p95_tot) if p95_tot > 0 else 0.0,
        mean_inliers=float(np.mean(inlier_counts)),
    )


def run_benchmark_suite(
    resolutions: List[Tuple[int, int]],
    feature_caps: List[int],
    num_frames: int,
    synthetic: bool = False,
    pin_core: Optional[int] = None,
) -> Dict[str, object]:
    """Execute benchmark sweep across resolutions and feature limits."""
    pinned = apply_core_affinity(pin_core)
    health_start = sample_pi_health()

    results: List[Dict[str, object]] = []
    source_label = "SYNTHETIC_DEV" if synthetic else "PICAMERA2_YUV420_Y"

    for w, h in resolutions:
        cap_ms_mean: Optional[float] = None
        if synthetic:
            frames = _generate_textured_frame_seq(w, h, num_frames)
        else:
            try:
                frames, cap_ms = _capture_pi_yuv_y_frames(w, h, num_frames)
                cap_ms_mean = float(np.mean(cap_ms)) if cap_ms else None
            except Exception as exc:
                raise RuntimeError(
                    f"Real Picamera2 capture failed ({exc}). "
                    f"Run with --synthetic for offline PC/CI testing."
                ) from exc

        for cap in feature_caps:
            res = benchmark_vo_kernel(frames, max_features=cap)
            entry = asdict(res)
            entry["capture_ms_mean"] = cap_ms_mean
            results.append(entry)

    health_end = sample_pi_health()
    return {
        "source": source_label,
        "machine": platform.machine(),
        "system": platform.system(),
        "cpu_count": cv2.getNumberOfCPUs(),
        "pinned_core": pin_core if pinned else None,
        "cpu_governor": read_cpu_governor(0),
        "health_start": asdict(health_start),
        "health_end": asdict(health_end),
        "cases": results,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="V1 Pi 4 Hardware & VO Kernel Benchmark")
    parser.add_argument("--frames", type=int, default=120, help="Frames per resolution")
    parser.add_argument(
        "--resolutions",
        nargs="+",
        default=["640x480", "480x360", "320x240"],
        help="Resolutions formatted as WxH",
    )
    parser.add_argument(
        "--features",
        nargs="+",
        type=int,
        default=[150, 200, 300],
        help="Feature cap values to sweep",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        default=False,
        help="Use deterministic synthetic texture instead of live Picamera2 hardware",
    )
    parser.add_argument("--pin-core", type=int, default=None, help="Pin worker to CPU core ID")
    parser.add_argument("--out", type=str, default=None, help="Optional JSON report path")
    args = parser.parse_args(argv)

    res_list: List[Tuple[int, int]] = []
    for item in args.resolutions:
        w_s, h_s = item.lower().split("x")
        res_list.append((int(w_s), int(h_s)))

    report = run_benchmark_suite(
        resolutions=res_list,
        feature_caps=args.features,
        num_frames=args.frames,
        synthetic=args.synthetic,
        pin_core=args.pin_core,
    )

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(
        f"Benchmark [{report['source']}] machine={report['machine']} "
        f"governor={report['cpu_governor']} throttled={report['health_end']['throttled_flags']}"
    )
    print("Res       | Feat | CapMs | TotalMean | TotalP95 | MaxMs  | Detect | PyrLK_FB | RANSAC | Hz(Mean) | Hz(P95) | Inliers")
    for c in report["cases"]:
        cap_s = f"{c['capture_ms_mean']:>4.1f}" if c.get("capture_ms_mean") is not None else " N/A"
        print(
            f"{c['width']:>3d}x{c['height']:<4d} | {c['max_features']:>4d} | {cap_s:>5s} | "
            f"{c['mean_total_ms']:>7.2f}ms | {c['p95_total_ms']:>6.2f}ms | {c['max_total_ms']:>5.1f}ms | "
            f"{c['mean_detect_ms']:>4.2f}ms | {c['mean_lk_fb_ms']:>6.2f}ms | "
            f"{c['mean_ransac_ms']:>4.2f}ms | {c['sustainable_hz_mean']:>8.1f} | "
            f"{c['sustainable_hz_p95']:>7.1f} | {c['mean_inliers']:>7.1f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

