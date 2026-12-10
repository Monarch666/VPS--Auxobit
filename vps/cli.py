"""CLI entrypoint and safety flag resolution for Minimal VPS."""

from __future__ import annotations

import argparse
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import signal
import sys
import threading
from typing import Optional, Sequence

from vps.config import VPSConfig
from vps.health.monitor import sample_pi_health
from vps.mavlink.chokepoint import OutboundChokepoint


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vps",
        description="Minimal Visual Odometry System (Raspberry Pi 4 + ArduPilot)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/pi4_imx296.yaml",
        help="Path to YAML configuration file (default: config/pi4_imx296.yaml)",
    )
    parser.add_argument(
        "--enable-fc-send",
        action="store_true",
        default=False,
        help="Explicit opt-in to transmit VO ODOMETRY/VISION_* packets to FC (OFF by default).",
    )
    parser.add_argument(
        "--monitor-only",
        action="store_true",
        default=False,
        help="Send HEARTBEAT, TIMESYNC, NAMED_VALUE_FLOAT, STATUSTEXT, but block VO navigation.",
    )
    parser.add_argument(
        "--log-only",
        action="store_true",
        default=False,
        help="Force log-only mode: outbound MAVLink transmits ONLY HEARTBEAT.",
    )
    parser.add_argument(
        "--debug-save-frames",
        action="store_true",
        default=False,
        help="Debug only: enable frame capture dump to disk (OFF by default).",
    )
    parser.add_argument(
        "--check-config",
        action="store_true",
        default=False,
        help="Validate configuration, intrinsics scaling, chokepoint policy, and exit.",
    )
    parser.add_argument(
        "--no-mavlink",
        action="store_true",
        default=False,
        help="Disable MAVLink serial open (for local camera-only bench checks).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional cap on processed frames before clean exit.",
    )
    parser.add_argument(
        "--bench-height",
        "--bench-fake-height",
        dest="bench_height",
        type=float,
        default=None,
        help="BENCH MODE (disarmed FC ONLY): override gate height (m); aborts immediately if FC arms.",
    )
    parser.add_argument(
        "--synthetic-odom",
        action="store_true",
        default=False,
        help="BENCH MODE (disarmed FC ONLY): send slow synthetic ODOMETRY independent of camera.",
    )
    parser.add_argument(
        "--unrestricted",
        action="store_true",
        default=False,
        help="Send ODOMETRY continuously without height/confidence/telemetry blocks (requires --enable-fc-send).",
    )
    parser.add_argument(
        "--record-flight",
        action="store_true",
        default=False,
        help="Enable non-blocking downscaled grayscale JPEG + AVI + gyro/attitude RECORD mode for test flights (OFF by default).",
    )
    parser.add_argument(
        "--promote-new-estimator",
        action="store_true",
        default=False,
        help="Allow safe continuity-gated promotion of the reference-anchor estimator (legacy stays active if continuity fails).",
    )
    parser.add_argument(
        "--use-new-alignment",
        action="store_true",
        default=False,
        help="Enable EKF-local frame alignment (LOCAL_POSITION_NED + Set 1/3 freeze) instead of legacy GPS alignment.",
    )
    return parser


def resolve_config(args: argparse.Namespace) -> VPSConfig:
    """Load config and apply explicit CLI safety overrides (fail-safe precedence)."""
    cfg_path = Path(args.config)
    cfg = VPSConfig.from_yaml(cfg_path) if cfg_path.is_file() else VPSConfig()

    if args.log_only:
        cfg.safety.log_only = True
        cfg.safety.enable_fc_send = False
    elif args.monitor_only:
        cfg.safety.log_only = False
        cfg.safety.enable_fc_send = False
    elif args.enable_fc_send:
        cfg.safety.log_only = False
        cfg.safety.enable_fc_send = True

    if args.debug_save_frames:
        cfg.safety.debug_save_frames = True
    if getattr(args, "bench_height", None) is not None:
        cfg.safety.bench_fake_height_m = float(args.bench_height)
    if getattr(args, "synthetic_odom", False):
        cfg.safety.synthetic_odom = True
    if getattr(args, "unrestricted", False):
        cfg.safety.unrestricted_fc_send = True
    if getattr(args, "record_flight", False):
        cfg.stream.record_flight_video = True
    if getattr(args, "promote_new_estimator", False):
        cfg.vo.allow_new_estimator_promote = True
    if getattr(args, "use_new_alignment", False):
        cfg.mavlink.use_new_frame_alignment = True
    cfg.safety.__post_init__()

    return cfg


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.log_only and args.enable_fc_send:
        parser.error("--log-only and --enable-fc-send are mutually exclusive")

    cfg = resolve_config(args)
    chokepoint = OutboundChokepoint(
        log_only=cfg.safety.log_only,
        enable_fc_send=cfg.safety.enable_fc_send,
    )
    intr = cfg.camera.scaled_intrinsics()
    health = sample_pi_health(
        max_cpu_temp_c=cfg.safety.max_cpu_temp_c,
        stop_on_throttle_flags=cfg.safety.stop_on_throttle_flags,
        active_throttle_mask=cfg.safety.active_throttle_mask,
    )

    if args.check_config:
        print(
            f"CONFIG_OK fc='{cfg.mavlink.fc_model}' fw='{cfg.mavlink.ardupilot_version}' "
            f"port='{cfg.mavlink.connection_string}@{cfg.mavlink.baudrate}' "
            f"proc={intr.width}x{intr.height} fx={intr.fx:.2f} fy={intr.fy:.2f} "
            f"log_only={chokepoint.log_only} enable_fc_send={chokepoint.enable_fc_send} "
            f"allowlist={sorted(chokepoint.active_allowlist())} "
            f"health={health.reason}"
        )
        return 0

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    _setup_local_rotating_log(Path(cfg.pipeline.log_dir))

    from vps.app import MinimalVPSApp

    app = MinimalVPSApp(cfg=cfg)
    signal.signal(signal.SIGINT, lambda *_: app.request_stop())
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, lambda *_: app.request_stop())

    try:
        app.run(max_frames=args.max_frames, connect_mavlink=not args.no_mavlink)
    except Exception:
        logging.getLogger("VPS.CLI").exception("Unhandled fatal exception in VPS")
        return 1
    return 0


def _setup_local_rotating_log(log_dir: Path) -> Path:
    """Configure a compact rotating local log (no frames) with uncaught exception hooks."""
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "vps_local.log"
    root = logging.getLogger()
    if not any(getattr(h, "_vps_rotating_local", False) for h in root.handlers):
        handler = RotatingFileHandler(
            log_path,
            maxBytes=2 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        handler.setLevel(logging.INFO)
        handler.setFormatter(
            logging.Formatter("%(asctime)s.%(msecs)03d [%(levelname)s] %(name)s: %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
        )
        setattr(handler, "_vps_rotating_local", True)
        root.addHandler(handler)

    def _excepthook(exc_type, exc_val, exc_tb) -> None:
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_val, exc_tb)
            return
        logging.getLogger("VPS.Uncaught").critical(
            "Uncaught exception", exc_info=(exc_type, exc_val, exc_tb)
        )

    sys.excepthook = _excepthook
    if hasattr(threading, "excepthook"):
        threading.excepthook = lambda args: _excepthook(args.exc_type, args.exc_value, args.exc_traceback)
    return log_path


if __name__ == "__main__":
    sys.exit(main())

