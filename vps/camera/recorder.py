"""Non-blocking flight video + telemetry recorder for post-flight VO replay on Raspberry Pi."""

from __future__ import annotations

import csv
from datetime import datetime
import logging
from pathlib import Path
import queue
import shutil
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger("VPS.Recorder")


class FlightVideoRecorder:
    """Background-threaded grayscale MJPG .avi + synced .csv flight recorder.

    Disk writes happen solely on a dedicated daemon worker thread fed by a bounded
    queue so capture, VO tracking, and MAVLink 2 loops never stall on SD card I/O.
    """

    def __init__(
        self,
        output_dir: str | Path = "logs/recordings",
        fps: float = 30.0,
        scale: float = 1.0,
        max_files: int = 12,
        max_total_mb: float = 3072.0,
        queue_size: int = 60,
        record_jpegs: bool = True,
        jpeg_quality: int = 80,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.fps = float(max(1.0, fps))
        self.scale = float(min(1.0, max(0.25, scale)))
        self.record_jpegs = bool(record_jpegs)
        self.jpeg_quality = int(min(95, max(30, jpeg_quality)))
        self._min_interval_ns = int((1e9 / self.fps) * 0.90)
        self._last_enqueued_ns: int = -1
        self.max_files = int(max(1, max_files))
        self.max_total_bytes = int(max(32.0, float(max_total_mb)) * 1024 * 1024)
        self._queue: queue.Queue[Optional[Tuple[str, Any, Any]]] = queue.Queue(
            maxsize=max(4, int(queue_size))
        )

        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._avi_path: Optional[Path] = None
        self._csv_path: Optional[Path] = None
        self._frames_dir: Optional[Path] = None
        self._gyro_csv_path: Optional[Path] = None
        self.recorded_frames: int = 0
        self.dropped_frames: int = 0
        self._error: str = ""

    @property
    def avi_path(self) -> Optional[Path]:
        return self._avi_path

    @property
    def csv_path(self) -> Optional[Path]:
        return self._csv_path

    @property
    def frames_dir(self) -> Optional[Path]:
        return self._frames_dir

    @property
    def gyro_csv_path(self) -> Optional[Path]:
        return self._gyro_csv_path

    def _prune_old_recordings(self) -> None:
        """Delete oldest flight_*.avi/.csv pairs to stay within count and byte limits."""
        if not self.output_dir.is_dir():
            return
        avis = sorted(self.output_dir.glob("flight_*.avi"), key=lambda p: p.stat().st_mtime)
        while len(avis) >= self.max_files:
            oldest = avis.pop(0)
            self._remove_pair(oldest)

        def total_size_bytes() -> int:
            return sum(p.stat().st_size for p in self.output_dir.glob("flight_*") if p.is_file())

        while avis and total_size_bytes() > self.max_total_bytes:
            oldest = avis.pop(0)
            self._remove_pair(oldest)

    @staticmethod
    def _remove_pair(avi: Path) -> None:
        for cand in (avi, avi.with_suffix(".csv"), avi.with_name(f"{avi.stem}_gyro.csv")):
            try:
                if cand.is_file():
                    cand.unlink()
            except OSError:
                pass
        fdir = avi.with_name(f"{avi.stem}_frames")
        try:
            if fdir.is_dir():
                shutil.rmtree(fdir, ignore_errors=True)
        except OSError:
            pass

    def start(self) -> Path:
        """Create output directory, prune old files, and start background writer thread."""
        with self._lock:
            if self._running:
                assert self._avi_path is not None
                return self._avi_path
            self.output_dir.mkdir(parents=True, exist_ok=True)
            self._prune_old_recordings()
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            stem = f"flight_{stamp}"
            idx = 1
            while (self.output_dir / f"{stem}.avi").exists():
                idx += 1
                stem = f"flight_{stamp}_{idx}"
            self._avi_path = self.output_dir / f"{stem}.avi"
            self._csv_path = self.output_dir / f"{stem}.csv"
            self._gyro_csv_path = self.output_dir / f"{stem}_gyro.csv"
            self._frames_dir = self.output_dir / f"{stem}_frames"
            if self.record_jpegs:
                self._frames_dir.mkdir(parents=True, exist_ok=True)
            self.recorded_frames = 0
            self.dropped_frames = 0
            self._error = ""
            self._running = True
            self._thread = threading.Thread(
                target=self._writer_loop,
                name="vps-flight-recorder",
                daemon=True,
            )
            self._thread.start()
            logger.info("Flight video recording started -> %s", self._avi_path)
            return self._avi_path

    def enqueue_gyro(self, timestamp_s: float, gyro_rad_s: np.ndarray) -> bool:
        """Non-blocking gyro sample logging onto the same background writer queue."""
        if not self._running:
            return False
        g = np.asarray(gyro_rad_s, dtype=np.float64).reshape(-1)
        if g.size < 3:
            return False
        try:
            self._queue.put_nowait(
                ("gyro", None, (round(float(timestamp_s), 6), round(float(g[0]), 6), round(float(g[1]), 6), round(float(g[2]), 6)))
            )
            return True
        except queue.Full:
            return False

    def enqueue(
        self,
        y_plane: np.ndarray,
        seq: int,
        timestamp_ns: int,
        h_m: Optional[float],
        att_rpy_rad: Optional[np.ndarray],
        vo_valid: bool,
        vo_status: str,
        vo_n: float,
        vo_e: float,
        vo_vx: float,
        vo_vy: float,
        conf: float,
        armed: bool,
        gyro_rad_s: Optional[np.ndarray] = None,
    ) -> bool:
        """Non-blocking frame + telemetry + gyro handoff to writer thread."""
        if not self._running:
            return False
        ts_i = int(timestamp_ns)
        if self._last_enqueued_ns >= 0 and (ts_i - self._last_enqueued_ns) < self._min_interval_ns:
            return False
        self._last_enqueued_ns = ts_i
        r, p, y = (
            (float(att_rpy_rad[0]), float(att_rpy_rad[1]), float(att_rpy_rad[2]))
            if att_rpy_rad is not None
            else (0.0, 0.0, 0.0)
        )
        gx, gy, gz = (
            (float(gyro_rad_s[0]), float(gyro_rad_s[1]), float(gyro_rad_s[2]))
            if gyro_rad_s is not None and len(gyro_rad_s) >= 3
            else (0.0, 0.0, 0.0)
        )
        meta = (
            int(seq),
            int(timestamp_ns),
            round(float(h_m), 3) if h_m is not None else -1.0,
            round(r, 5),
            round(p, 5),
            round(y, 5),
            round(gx, 5),
            round(gy, 5),
            round(gz, 5),
            1 if vo_valid else 0,
            str(vo_status),
            round(float(vo_n), 4),
            round(float(vo_e), 4),
            round(float(vo_vx), 4),
            round(float(vo_vy), 4),
            round(float(conf), 3),
            1 if armed else 0,
        )
        try:
            self._queue.put_nowait(("frame", y_plane.copy(), meta))
            return True
        except queue.Full:
            self.dropped_frames += 1
            return False

    def _open_writer(self, width: int, height: int) -> Tuple[cv2.VideoWriter, bool]:
        assert self._avi_path is not None
        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        w_gray = cv2.VideoWriter(str(self._avi_path), fourcc, self.fps, (width, height), False)
        if w_gray.isOpened():
            return w_gray, False
        w_gray.release()
        w_bgr = cv2.VideoWriter(str(self._avi_path), fourcc, self.fps, (width, height), True)
        return w_bgr, True

    def _writer_loop(self) -> None:
        assert self._csv_path is not None
        writer: Optional[cv2.VideoWriter] = None
        needs_bgr = False
        csv_f = None
        csv_w = None
        gyro_f = None
        gyro_w = None
        try:
            csv_f = self._csv_path.open("w", newline="", encoding="utf-8")
            csv_w = csv.writer(csv_f)
            csv_w.writerow(
                [
                    "frame_idx",
                    "seq",
                    "timestamp_ns",
                    "h_m",
                    "roll_rad",
                    "pitch_rad",
                    "yaw_rad",
                    "gx_rads",
                    "gy_rads",
                    "gz_rads",
                    "vo_valid",
                    "vo_status",
                    "vo_n_m",
                    "vo_e_m",
                    "vo_vx_mps",
                    "vo_vy_mps",
                    "conf",
                    "armed",
                    "jpeg_file",
                ]
            )
            if self._gyro_csv_path is not None:
                gyro_f = self._gyro_csv_path.open("w", newline="", encoding="utf-8")
                gyro_w = csv.writer(gyro_f)
                gyro_w.writerow(["timestamp_s", "gx_rads", "gy_rads", "gz_rads"])
            while True:
                item = self._queue.get()
                if item is None:
                    break
                kind, frame, meta = item
                if kind == "gyro":
                    if gyro_w is not None:
                        gyro_w.writerow(list(meta))
                    continue
                if self.scale < 0.99:
                    oh = max(60, int(round(frame.shape[0] * self.scale)))
                    ow = max(80, int(round(frame.shape[1] * self.scale)))
                    frame = cv2.resize(frame, (ow, oh), interpolation=cv2.INTER_AREA)
                h, w = frame.shape[:2]
                if writer is None:
                    writer, needs_bgr = self._open_writer(w, h)
                    if not writer.isOpened():
                        self._error = f"VideoWriter failed to open {self._avi_path}"
                        logger.error("%s", self._error)
                        break
                out_frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR) if needs_bgr else frame
                writer.write(out_frame)
                idx = self.recorded_frames
                jpeg_rel = ""
                if self.record_jpegs and self._frames_dir is not None:
                    jname = f"f_{idx:06d}_{int(meta[1])}.jpg"
                    jpath = self._frames_dir / jname
                    cv2.imwrite(str(jpath), frame, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
                    jpeg_rel = f"{self._frames_dir.name}/{jname}"
                self.recorded_frames = idx + 1
                csv_w.writerow([idx, *meta, jpeg_rel])
                if (idx + 1) % 150 == 0:
                    csv_f.flush()
                    if gyro_f is not None:
                        gyro_f.flush()
        except Exception as exc:
            self._error = str(exc)
            logger.exception("FlightVideoRecorder writer error: %s", exc)
        finally:
            if writer is not None:
                writer.release()
            for fobj in (csv_f, gyro_f):
                if fobj is not None:
                    try:
                        fobj.flush()
                        fobj.close()
                    except OSError:
                        pass

    def stop(self, timeout_s: float = 3.0) -> None:
        """Signal writer thread to flush queued frames and finalize AVI + CSV files."""
        with self._lock:
            if not self._running and self._thread is None:
                return
            self._running = False
            th = self._thread
            self._thread = None
        # Drain/place sentinel safely
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            try:
                self._queue.put(None, timeout=0.1)
                break
            except queue.Full:
                try:
                    self._queue.get_nowait()
                    self.dropped_frames += 1
                except queue.Empty:
                    pass
        if th is not None:
            th.join(timeout=timeout_s)
        if self._avi_path is not None:
            logger.info(
                "Flight video saved -> %s (%d frames, %d dropped)",
                self._avi_path.name,
                self.recorded_frames,
                self.dropped_frames,
            )

    def status_dict(self) -> Dict[str, Any]:
        return {
            "recording_file": self._avi_path.name if self._avi_path is not None else "",
            "recorded_frames": int(self.recorded_frames),
            "recording_dropped": int(self.dropped_frames),
        }

