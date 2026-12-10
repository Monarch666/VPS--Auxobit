"""Zero-pickle multiprocessing SharedMemory ring buffer for low-res Y frames."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import multiprocessing as mp
from multiprocessing import shared_memory
from pathlib import Path
import signal
import struct
import time
from typing import Optional

import cv2
import numpy as np

from vps.camera.capture import FrameSample, create_camera_backend
from vps.health.monitor import apply_core_affinity

logger = logging.getLogger("VPS.CaptureSHM")

_GLOBAL_HDR_FMT = "<QIIII"  # latest_seq, latest_slot, num_slots, width, height
_GLOBAL_HDR_SIZE = struct.calcsize(_GLOBAL_HDR_FMT)  # 24 bytes
_SLOT_HDR_FMT = "<QqqII"  # seqlock_gen, frame_seq, timestamp_ns, exposure_us, reserved
_SLOT_HDR_SIZE = struct.calcsize(_SLOT_HDR_FMT)  # 32 bytes


@dataclass(frozen=True)
class SharedFrameView:
    """Snapshot copied safely out of shared memory by the consumer process."""

    seq: int
    timestamp_ns: int
    exposure_us: int
    y_plane: np.ndarray

    @property
    def timestamp_s(self) -> float:
        return float(self.timestamp_ns) * 1e-9


class SharedFrameRing:
    """Owner/writer side of a seqlock-protected SharedMemory ring of Y-plane images."""

    def __init__(self, width: int, height: int, num_slots: int = 4, name: Optional[str] = None) -> None:
        if width <= 0 or height <= 0 or num_slots < 2:
            raise ValueError("SharedFrameRing requires width > 0, height > 0, num_slots >= 2")
        self.width = int(width)
        self.height = int(height)
        self.num_slots = int(num_slots)
        self.frame_bytes = self.width * self.height
        self.slot_stride = _SLOT_HDR_SIZE + self.frame_bytes
        total_bytes = _GLOBAL_HDR_SIZE + self.num_slots * self.slot_stride

        self._shm = shared_memory.SharedMemory(create=True, size=total_bytes, name=name)
        self._buf = self._shm.buf
        # Zero initialize headers so reader immediately sees seq=0
        self._buf[:total_bytes] = b"\x00" * total_bytes
        struct.pack_into(
            _GLOBAL_HDR_FMT,
            self._buf,
            0,
            0,
            0,
            self.num_slots,
            self.width,
            self.height,
        )
        self._closed = False

    @property
    def name(self) -> str:
        return self._shm.name

    def write_frame(self, sample: FrameSample) -> int:
        """Write `FrameSample` into next ring slot using a seqlock guard."""
        if self._closed:
            raise RuntimeError("Cannot write to closed SharedFrameRing")
        if sample.y_plane.shape != (self.height, self.width):
            raise ValueError(
                f"Expected frame {(self.height, self.width)}, got {sample.y_plane.shape}"
            )

        latest_seq, _, _, _, _ = struct.unpack_from(_GLOBAL_HDR_FMT, self._buf, 0)
        next_seq = latest_seq + 1
        slot_idx = (next_seq - 1) % self.num_slots
        slot_off = _GLOBAL_HDR_SIZE + slot_idx * self.slot_stride

        old_gen = struct.unpack_from("<Q", self._buf, slot_off)[0]
        if old_gen % 2 == 1:
            old_gen += 1
        odd_gen = old_gen + 1

        # 1. Mark slot write-in-progress (odd seqlock)
        struct.pack_into("<Q", self._buf, slot_off, odd_gen)
        # 2. Write payload & frame metadata
        payload_off = slot_off + _SLOT_HDR_SIZE
        raw = np.ascontiguousarray(sample.y_plane, dtype=np.uint8).tobytes()
        self._buf[payload_off : payload_off + self.frame_bytes] = raw
        struct.pack_into(
            "<qqII",
            self._buf,
            slot_off + 8,
            int(sample.seq),
            int(sample.timestamp_ns),
            int(sample.exposure_us),
            0,
        )
        # 3. Publish even seqlock + update global latest pointer
        struct.pack_into("<Q", self._buf, slot_off, odd_gen + 1)
        struct.pack_into("<QI", self._buf, 0, next_seq, slot_idx)
        return next_seq

    def close(self, unlink: bool = True) -> None:
        if not self._closed:
            self._closed = True
            self._buf = None
            self._shm.close()
            if unlink:
                try:
                    self._shm.unlink()
                except FileNotFoundError:
                    pass

    def __enter__(self) -> "SharedFrameRing":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close(unlink=True)


class SharedFrameReader:
    """Consumer side attached to an existing `SharedFrameRing`."""

    def __init__(self, shm_name: str) -> None:
        self._shm = shared_memory.SharedMemory(name=shm_name, create=False)
        self._buf = self._shm.buf
        _, _, self.num_slots, self.width, self.height = struct.unpack_from(
            _GLOBAL_HDR_FMT, self._buf, 0
        )
        self.frame_bytes = self.width * self.height
        self.slot_stride = _SLOT_HDR_SIZE + self.frame_bytes
        self._last_seen_seq = 0
        self._closed = False

    def latest_seq(self) -> int:
        if self._closed:
            return 0
        return int(struct.unpack_from("<Q", self._buf, 0)[0])

    def read_latest(
        self,
        only_if_newer: bool = True,
        max_retries: int = 8,
    ) -> Optional[SharedFrameView]:
        """Read latest consistent frame snapshot without locks or pickling."""
        if self._closed:
            return None

        for _ in range(max_retries):
            latest_seq, slot_idx, _, _, _ = struct.unpack_from(_GLOBAL_HDR_FMT, self._buf, 0)
            if latest_seq == 0:
                return None
            if only_if_newer and latest_seq <= self._last_seen_seq:
                return None

            slot_off = _GLOBAL_HDR_SIZE + int(slot_idx) * self.slot_stride
            gen1 = struct.unpack_from("<Q", self._buf, slot_off)[0]
            if gen1 % 2 == 1:
                time.sleep(0)
                continue

            _, frame_seq, ts_ns, exp_us, _ = struct.unpack_from(_SLOT_HDR_FMT, self._buf, slot_off)
            payload_off = slot_off + _SLOT_HDR_SIZE
            raw = bytes(self._buf[payload_off : payload_off + self.frame_bytes])
            gen2 = struct.unpack_from("<Q", self._buf, slot_off)[0]

            if gen1 == gen2 and gen2 % 2 == 0:
                arr = np.frombuffer(raw, dtype=np.uint8).reshape((self.height, self.width)).copy()
                self._last_seen_seq = int(latest_seq)
                return SharedFrameView(
                    seq=int(frame_seq),
                    timestamp_ns=int(ts_ns),
                    exposure_us=int(exp_us),
                    y_plane=arr,
                )
        return None

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._buf = None
            self._shm.close()

    def __enter__(self) -> "SharedFrameReader":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def _capture_worker_main(
    shm_name: str,
    width: int,
    height: int,
    num_slots: int,
    backend_name: str,
    proc_width: int,
    proc_height: int,
    fps: float,
    roi_width: int,
    roi_height: int,
    max_frames: Optional[int],
    core_id: Optional[int],
    debug_save_frames: bool,
    debug_dir: Optional[str],
    debug_max_frames: int,
    stop_event: mp.synchronize.Event,
    ready_event: mp.synchronize.Event,
    frame_event: mp.synchronize.Event,
) -> None:
    """Child process entrypoint: pins core, reads low-res Y stream, fills shared ring."""
    signal.signal(signal.SIGTERM, lambda *_: stop_event.set())
    signal.signal(signal.SIGINT, lambda *_: stop_event.set())
    apply_core_affinity(core_id)
    shm = shared_memory.SharedMemory(name=shm_name, create=False)
    buf = shm.buf
    frame_bytes = width * height
    slot_stride = _SLOT_HDR_SIZE + frame_bytes

    backend = create_camera_backend(
        backend=backend_name,
        proc_width=proc_width,
        proc_height=proc_height,
        fps=fps,
        roi_width=roi_width,
        roi_height=roi_height,
        max_frames=max_frames,
    )
    saved_count = 0
    dbg_path = Path(debug_dir) if (debug_save_frames and debug_dir) else None
    if dbg_path is not None:
        dbg_path.mkdir(parents=True, exist_ok=True)

    try:
        backend.open()
        ready_event.set()
        while not stop_event.is_set():
            sample = backend.read_y_frame()
            if sample is None:
                break

            latest_seq = int(struct.unpack_from("<Q", buf, 0)[0]) + 1
            slot_idx = (latest_seq - 1) % num_slots
            slot_off = _GLOBAL_HDR_SIZE + slot_idx * slot_stride

            old_gen = struct.unpack_from("<Q", buf, slot_off)[0]
            if old_gen % 2 == 1:
                old_gen += 1
            odd_gen = old_gen + 1

            struct.pack_into("<Q", buf, slot_off, odd_gen)
            payload_off = slot_off + _SLOT_HDR_SIZE
            buf[payload_off : payload_off + frame_bytes] = np.ascontiguousarray(
                sample.y_plane, dtype=np.uint8
            ).tobytes()
            struct.pack_into(
                "<qqII",
                buf,
                slot_off + 8,
                int(sample.seq),
                int(sample.timestamp_ns),
                int(sample.exposure_us),
                0,
            )
            struct.pack_into("<Q", buf, slot_off, odd_gen + 1)
            struct.pack_into("<QI", buf, 0, latest_seq, slot_idx)
            frame_event.set()

            if dbg_path is not None and saved_count < debug_max_frames:
                saved_count += 1
                out_file = dbg_path / f"debug_{sample.seq:06d}_{sample.timestamp_ns}.pgm"
                cv2.imwrite(str(out_file), sample.y_plane)
    finally:
        backend.close()
        buf = None
        shm.close()


class CaptureProcessWorker:
    """Manages a dedicated capture child process writing Y-plane frames into SharedMemory."""

    def __init__(
        self,
        proc_width: int = 640,
        proc_height: int = 480,
        fps: float = 30.0,
        roi_width: int = 0,
        roi_height: int = 0,
        num_slots: int = 4,
        backend: str = "auto",
        core_id: Optional[int] = 0,
        max_frames: Optional[int] = None,
        debug_save_frames: bool = False,
        debug_dir: Optional[str | Path] = None,
        debug_max_frames: int = 120,
    ) -> None:
        self.proc_width = int(proc_width)
        self.proc_height = int(proc_height)
        self.roi_width = int(roi_width)
        self.roi_height = int(roi_height)
        self.active_width = self.roi_width if self.roi_width > 0 else self.proc_width
        self.active_height = self.roi_height if self.roi_height > 0 else self.proc_height
        self.fps = float(fps)
        self.num_slots = int(num_slots)
        self.backend = backend
        self.core_id = core_id
        self.max_frames = max_frames
        self.debug_save_frames = bool(debug_save_frames)
        self.debug_dir = str(debug_dir) if debug_dir is not None else None
        self.debug_max_frames = int(debug_max_frames)

        self.ring: Optional[SharedFrameRing] = None
        self.stop_event = mp.Event()
        self.ready_event = mp.Event()
        self.frame_event = mp.Event()
        self.process: Optional[mp.Process] = None

    def start(self, ready_timeout_s: float = 5.0) -> str:
        """Allocate SharedFrameRing, spawn capture process, and wait until ready."""
        if self.ring is not None:
            raise RuntimeError("CaptureProcessWorker already started")
        self.ring = SharedFrameRing(
            width=self.active_width,
            height=self.active_height,
            num_slots=self.num_slots,
        )
        self.stop_event.clear()
        self.ready_event.clear()
        self.frame_event.clear()

        self.process = mp.Process(
            target=_capture_worker_main,
            kwargs={
                "shm_name": self.ring.name,
                "width": self.active_width,
                "height": self.active_height,
                "num_slots": self.num_slots,
                "backend_name": self.backend,
                "proc_width": self.proc_width,
                "proc_height": self.proc_height,
                "fps": self.fps,
                "roi_width": self.roi_width,
                "roi_height": self.roi_height,
                "max_frames": self.max_frames,
                "core_id": self.core_id,
                "debug_save_frames": self.debug_save_frames,
                "debug_dir": self.debug_dir,
                "debug_max_frames": self.debug_max_frames,
                "stop_event": self.stop_event,
                "ready_event": self.ready_event,
                "frame_event": self.frame_event,
            },
            daemon=True,
        )
        self.process.start()
        if not self.ready_event.wait(timeout=ready_timeout_s):
            self.stop()
            raise TimeoutError(f"CaptureProcessWorker did not become ready within {ready_timeout_s}s")
        return self.ring.name

    def stop(self, join_timeout_s: float = 3.0) -> None:
        self.stop_event.set()
        if self.process is not None:
            self.process.join(timeout=join_timeout_s)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(timeout=1.0)
            self.process = None
        if self.ring is not None:
            self.ring.close(unlink=True)
            self.ring = None

