"""Low-resolution Y-plane camera capture and monotonic exposure timestamps.

Pi 4 constraint compliance:
- Requests YUV420 directly from libcamera/ISP at `proc_width x proc_height`.
- Slices ONLY the top Y (luma) plane; zero RGB/BGR conversions in Python.
- Reads libcamera `SensorTimestamp` on `CLOCK_MONOTONIC` (ns), adjusted to
  exposure midpoint when `ExposureTime` metadata is available.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Protocol, Tuple
import time

import cv2
import numpy as np


@dataclass(frozen=True)
class FrameSample:
    """Single grayscale Y-plane frame with monotonic timestamp metadata."""

    seq: int
    timestamp_ns: int
    exposure_us: int
    y_plane: np.ndarray
    source: str

    @property
    def timestamp_s(self) -> float:
        return float(self.timestamp_ns) * 1e-9


def monotonic_ns() -> int:
    """Return OS CLOCK_MONOTONIC timestamp in nanoseconds."""
    if hasattr(time, "clock_gettime_ns") and hasattr(time, "CLOCK_MONOTONIC"):
        return int(time.clock_gettime_ns(time.CLOCK_MONOTONIC))
    return int(time.monotonic_ns())


def y_from_yuv420_buffer(
    yuv: np.ndarray,
    proc_width: int,
    proc_height: int,
    roi_width: int = 0,
    roi_height: int = 0,
) -> np.ndarray:
    """Extract contiguous uint8 Y plane (with optional center ROI) from YUV420."""
    if yuv.ndim == 1:
        # Flat byte buffer: assume tight packed Y plane at front
        needed = proc_width * proc_height
        if yuv.size < needed:
            raise ValueError(f"Flat YUV buffer too small: {yuv.size} < {needed}")
        y_view = yuv[:needed].reshape((proc_height, proc_width))
    elif yuv.ndim >= 2:
        if yuv.shape[0] < proc_height or yuv.shape[1] < proc_width:
            raise ValueError(
                f"YUV plane {yuv.shape[:2]} smaller than expected {(proc_height, proc_width)}"
            )
        # Slice handles hardware ISP row-stride padding automatically
        y_view = yuv[:proc_height, :proc_width]
    else:
        raise ValueError(f"Unsupported YUV array ndim={yuv.ndim}")

    if roi_width > 0 or roi_height > 0:
        rw = roi_width if roi_width > 0 else proc_width
        rh = roi_height if roi_height > 0 else proc_height
        if rw > proc_width or rh > proc_height:
            raise ValueError("ROI exceeds processing frame dimensions")
        x0 = (proc_width - rw) // 2
        y0 = (proc_height - rh) // 2
        y_view = y_view[y0 : y0 + rh, x0 : x0 + rw]

    if y_view.dtype != np.uint8:
        y_view = y_view.astype(np.uint8, copy=False)
    return np.ascontiguousarray(y_view)


class CameraBackend(Protocol):
    """Protocol implemented by both real Pi 4 Picamera2 and mock camera backends."""

    @property
    def width(self) -> int: ...

    @property
    def height(self) -> int: ...

    def open(self) -> None: ...

    def read_y_frame(self) -> Optional[FrameSample]: ...

    def close(self) -> None: ...


class Picamera2YBackend:
    """Raspberry Pi 4 Picamera2/libcamera backend delivering low-res Y plane."""

    def __init__(
        self,
        proc_width: int = 640,
        proc_height: int = 480,
        fps: float = 30.0,
        roi_width: int = 0,
        roi_height: int = 0,
        buffer_count: int = 4,
    ) -> None:
        self.proc_width = int(proc_width)
        self.proc_height = int(proc_height)
        self.fps = float(fps)
        self.roi_width = int(roi_width)
        self.roi_height = int(roi_height)
        self.buffer_count = int(buffer_count)
        self._picam = None
        self._seq = 0

    @property
    def width(self) -> int:
        return self.roi_width if self.roi_width > 0 else self.proc_width

    @property
    def height(self) -> int:
        return self.roi_height if self.roi_height > 0 else self.proc_height

    def open(self) -> None:
        from picamera2 import Picamera2  # type: ignore

        picam = Picamera2()
        frame_dur_us = int(round(1_000_000.0 / max(1.0, self.fps)))
        cam_controls: dict = {"FrameDurationLimits": (frame_dur_us, frame_dur_us)}
        try:
            from libcamera import controls as lc_controls  # type: ignore

            if hasattr(lc_controls, "AeExposureModeEnum") and hasattr(lc_controls.AeExposureModeEnum, "Short"):
                cam_controls["AeExposureMode"] = lc_controls.AeExposureModeEnum.Short
        except Exception:
            pass
        cfg = picam.create_video_configuration(
            main={"size": (self.proc_width, self.proc_height), "format": "YUV420"},
            controls=cam_controls,
            buffer_count=self.buffer_count,
        )
        picam.configure(cfg)
        picam.start()
        self._picam = picam
        self._seq = 0

    def read_y_frame(self) -> Optional[FrameSample]:
        if self._picam is None:
            raise RuntimeError("Picamera2YBackend.open() must be called before reading frames")

        req = self._picam.capture_request()
        try:
            meta = req.get_metadata() or {}
            yuv = req.make_array("main")
            y_plane = y_from_yuv420_buffer(
                yuv,
                self.proc_width,
                self.proc_height,
                roi_width=self.roi_width,
                roi_height=self.roi_height,
            )
            exposure_us = int(meta.get("ExposureTime", 0) or 0)
            sensor_ts_ns = meta.get("SensorTimestamp")
            if sensor_ts_ns is not None and int(sensor_ts_ns) > 0:
                # Exposure midpoint on CLOCK_MONOTONIC
                ts_ns = int(sensor_ts_ns) + (exposure_us * 500)
            else:
                ts_ns = monotonic_ns()
        finally:
            req.release()

        self._seq += 1
        return FrameSample(
            seq=self._seq,
            timestamp_ns=ts_ns,
            exposure_us=exposure_us,
            y_plane=y_plane,
            source="picamera2_yuv420_y",
        )

    def close(self) -> None:
        if self._picam is not None:
            try:
                self._picam.stop()
            finally:
                self._picam.close()
                self._picam = None


class MockYBackend:
    """Deterministic grayscale Y-plane frame generator/sequence backend for tests."""

    def __init__(
        self,
        proc_width: int = 640,
        proc_height: int = 480,
        fps: float = 30.0,
        roi_width: int = 0,
        roi_height: int = 0,
        frames: Optional[List[np.ndarray]] = None,
        timestamp_fn: Optional[Callable[[int], int]] = None,
        max_frames: Optional[int] = None,
    ) -> None:
        self.proc_width = int(proc_width)
        self.proc_height = int(proc_height)
        self.fps = float(fps)
        self.roi_width = int(roi_width)
        self.roi_height = int(roi_height)
        self._frames = frames
        self._timestamp_fn = timestamp_fn
        self._max_frames = max_frames
        self._seq = 0
        self._opened = False
        self._t0_ns = 0
        self._canvas: Optional[np.ndarray] = None

    @property
    def width(self) -> int:
        return self.roi_width if self.roi_width > 0 else self.proc_width

    @property
    def height(self) -> int:
        return self.roi_height if self.roi_height > 0 else self.proc_height

    def open(self) -> None:
        self._opened = True
        self._seq = 0
        self._t0_ns = monotonic_ns()
        if self._frames is None:
            rng = np.random.default_rng(123)
            bw, bh = self.proc_width + 200, self.proc_height + 200
            canvas = rng.integers(50, 210, size=(bh, bw), dtype=np.uint8)
            canvas = cv2.GaussianBlur(canvas, (3, 3), 0.7)
            for _ in range(140):
                cx = int(rng.integers(12, bw - 12))
                cy = int(rng.integers(12, bh - 12))
                cv2.circle(canvas, (cx, cy), 3, int(rng.choice([20, 240])), -1)
            self._canvas = canvas

    def read_y_frame(self) -> Optional[FrameSample]:
        if not self._opened:
            raise RuntimeError("MockYBackend.open() must be called before reading frames")
        if self._max_frames is not None and self._seq >= self._max_frames:
            return None

        if self._frames is not None:
            if self._seq >= len(self._frames):
                return None
            raw = self._frames[self._seq]
            y_plane = y_from_yuv420_buffer(
                raw,
                self.proc_width,
                self.proc_height,
                roi_width=self.roi_width,
                roi_height=self.roi_height,
            )
        else:
            assert self._canvas is not None
            ox = 40 + int(25.0 * np.sin(self._seq * 0.1))
            oy = 40 + int(20.0 * np.cos(self._seq * 0.08))
            crop = self._canvas[oy : oy + self.proc_height, ox : ox + self.proc_width]
            y_plane = y_from_yuv420_buffer(
                crop,
                self.proc_width,
                self.proc_height,
                roi_width=self.roi_width,
                roi_height=self.roi_height,
            )

        self._seq += 1
        dt_ns = int(round(1e9 / max(1.0, self.fps)))
        if self._timestamp_fn is not None:
            ts_ns = int(self._timestamp_fn(self._seq))
        else:
            ts_ns = self._t0_ns + self._seq * dt_ns

        return FrameSample(
            seq=self._seq,
            timestamp_ns=ts_ns,
            exposure_us=2500,
            y_plane=y_plane,
            source="mock_y",
        )

    def close(self) -> None:
        self._opened = False


def create_camera_backend(
    backend: str = "auto",
    proc_width: int = 640,
    proc_height: int = 480,
    fps: float = 30.0,
    roi_width: int = 0,
    roi_height: int = 0,
    max_frames: Optional[int] = None,
) -> CameraBackend:
    """Factory creating Picamera2 or Mock backend based on selection."""
    choice = backend.strip().lower()
    if choice == "auto":
        try:
            import picamera2  # noqa: F401
            choice = "picamera2"
        except ImportError:
            choice = "mock"

    if choice == "picamera2":
        return Picamera2YBackend(
            proc_width=proc_width,
            proc_height=proc_height,
            fps=fps,
            roi_width=roi_width,
            roi_height=roi_height,
        )
    if choice == "mock":
        return MockYBackend(
            proc_width=proc_width,
            proc_height=proc_height,
            fps=fps,
            roi_width=roi_width,
            roi_height=roi_height,
            max_frames=max_frames,
        )
    raise ValueError(f"Unsupported camera backend '{backend}'")

