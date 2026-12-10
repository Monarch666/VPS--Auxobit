"""Zero-interference Wi-Fi MJPEG live video streamer for browser and Mission Planner HUD."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import threading
import time
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger("VPS.MjpegStream")

_INDEX_HTML = b"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <title>VPS Live Camera Feed</title>
  <style>
    body { margin: 0; background: #111; color: #eee; font-family: monospace; display: flex; flex-direction: column; align-items: center; justify-content: center; height: 100vh; }
    .health { width: 98vw; max-width: 960px; padding: 8px 12px; margin-bottom: 6px; border-radius: 4px; background: #1b2a1e; color: #b7f5c4; font-size: 13px; box-sizing: border-box; }
    .health.warn { background: #3b2e12; color: #ffd97a; }
    .health.err { background: #4a1515; color: #ffb3b3; font-weight: bold; }
    img { max-width: 98vw; max-height: 82vh; border: 1px solid #333; background: #000; }
    .bar { margin-top: 8px; font-size: 13px; color: #9ecbff; }
  </style>
</head>
<body>
  <div id="health" class="health">Connecting to VPS status...</div>
  <img id="cam" src="/stream.mjpg" alt="VPS Live Video Stream" />
  <div class="bar">Endpoints: <code>/stream.mjpg</code> | <code>/snapshot.jpg</code> | <code>/status.json</code></div>
  <script>
    const cam = document.getElementById('cam');
    const bar = document.getElementById('health');
    let lastAlive = -1;
    let offline = false;
    function reconnectStream() {
      cam.src = '/stream.mjpg?t=' + Date.now();
    }
    cam.onerror = () => { offline = true; setTimeout(reconnectStream, 1000); };
    setInterval(async () => {
      try {
        const r = await fetch('/status.json', { cache: 'no-store' });
        if (!r.ok) throw new Error('HTTP ' + r.status);
        const s = await r.json();
        if (offline) { offline = false; reconnectStream(); }
        const thrNow = (s.throttled_active || []).join(',');
        const thrBoot = (s.throttled_boot || []).join(',');
        const uv = s.undervolt_now ? 'UNDERVOLT NOW!' : (s.undervolt_boot ? 'UV_SINCE_BOOT' : 'PWR_OK');
        bar.textContent = `BOOT#${s.boot_count ?? '?'} (${s.startup_reason ?? '?'}) | ${uv} thr=${s.throttled_hex ?? 'n/a'} (now=${thrNow || 'ok'} boot=${thrBoot || 'ok'}) | T=${s.temp_c ?? '?'}C | TX=${s.tx_hz ?? 0}Hz (n=${s.txn ?? 0}) | Gate=${s.gate ?? '?'} | Lat=${s.lat_ms ?? '?'}ms | ALIVE=${s.alive ?? '?'}`;
        if (s.undervolt_now || (s.throttled_active && s.throttled_active.length > 0)) {
          bar.className = 'health err';
        } else if (s.undervolt_boot || (s.startup_reason && s.startup_reason !== 'first_boot' && s.startup_reason !== 'clean')) {
          bar.className = 'health warn';
        } else {
          bar.className = 'health';
        }
        lastAlive = s.alive;
      } catch (e) {
        offline = true;
        bar.className = 'health err';
        bar.textContent = 'VPS OFFLINE / RESTARTING - auto-reconnecting...';
      }
    }, 1000);
  </script>
</body>
</html>
"""


class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class LiveMjpegServer:
    """Non-blocking MJPEG HTTP server; encodes frames ONLY when a client is connected."""

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = 8080,
        max_fps: float = 12.0,
        jpeg_quality: int = 70,
        draw_hud_overlay: bool = True,
    ) -> None:
        self.host = str(host)
        self.port = int(port)
        self.max_fps = float(max(1.0, max_fps))
        self.jpeg_quality = int(min(95, max(20, jpeg_quality)))
        self.draw_hud_overlay = bool(draw_hud_overlay)

        self._lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_hud: str = ""
        self._latest_status: Dict[str, Any] = {}
        self._latest_seq: int = 0
        self._active_clients: int = 0

        self._server: Optional[_ReusableThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self.bound_port: Optional[int] = None

    def update_status(self, status: Dict[str, Any]) -> None:
        """Update JSON health/power/restart status served at `/status.json`."""
        with self._lock:
            self._latest_status = dict(status)

    def update_frame(self, y_plane: np.ndarray, hud_text: str = "") -> None:
        """Atomically stage latest Y frame; skips even copying when 0 clients are watching."""
        with self._lock:
            if self._active_clients <= 0:
                # Keep one light reference only if none stored yet (helps first snapshot/connect)
                if self._latest_frame is not None:
                    return
            self._latest_frame = y_plane.copy()
            self._latest_hud = str(hud_text)
            self._latest_seq += 1

    def encode_latest_jpeg(self) -> Tuple[Optional[bytes], int]:
        """Encode current staged frame as JPEG bytes outside the VO loop."""
        with self._lock:
            frame = self._latest_frame
            hud = self._latest_hud
            seq = self._latest_seq
        if frame is None:
            return None, seq

        img = frame.copy() if self.draw_hud_overlay else frame
        if self.draw_hud_overlay and hud:
            hud_lines = [ln[:88] for ln in hud.splitlines() if ln][:3]
            if hud_lines:
                band_h = 6 + 18 * len(hud_lines)
                cv2.rectangle(img, (0, 0), (img.shape[1], min(img.shape[0], band_h)), 0, -1)
                for idx, ln in enumerate(hud_lines):
                    cv2.putText(
                        img,
                        ln,
                        (6, 16 + idx * 18),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        255,
                        1,
                        cv2.LINE_AA,
                    )
        ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        if not ok:
            return None, seq
        return enc.tobytes(), seq

    def start(self) -> bool:
        """Start HTTP server in a daemon thread; returns False cleanly on bind error."""
        if self._server is not None:
            return True
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: object) -> None:
                return  # Keep console clean for VPS telemetry logs

            def do_GET(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]
                if path in ("/", "/index.html"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(_INDEX_HTML)))
                    self.end_headers()
                    self.wfile.write(_INDEX_HTML)
                    return

                if path == "/status.json":
                    with parent._lock:
                        payload = json.dumps(parent._latest_status).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Content-Length", str(len(payload)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(payload)
                    return

                if path == "/snapshot.jpg":
                    with parent._lock:
                        parent._active_clients += 1
                    try:
                        jpg, _ = parent.encode_latest_jpeg()
                    finally:
                        with parent._lock:
                            parent._active_clients = max(0, parent._active_clients - 1)
                    if jpg is None:
                        self.send_error(503, "No frame available yet")
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(jpg)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(jpg)
                    return

                if path in ("/stream.mjpg", "/video.mjpg", "/mjpeg"):
                    self.send_response(200)
                    self.send_header("Age", "0")
                    self.send_header("Cache-Control", "no-cache, private")
                    self.send_header("Pragma", "no-cache")
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.end_headers()

                    min_period = 1.0 / parent.max_fps
                    last_tx_t = 0.0
                    last_seq = -1
                    with parent._lock:
                        parent._active_clients += 1
                    try:
                        while parent._server is not None:
                            now = time.monotonic()
                            if (now - last_tx_t) < min_period:
                                time.sleep(min(0.02, min_period - (now - last_tx_t)))
                                continue
                            with parent._lock:
                                cur_seq = parent._latest_seq
                            if cur_seq == last_seq:
                                time.sleep(0.015)
                                continue
                            jpg, seq = parent.encode_latest_jpeg()
                            if jpg is None:
                                time.sleep(0.02)
                                continue
                            last_seq = seq
                            last_tx_t = time.monotonic()
                            hdr = (
                                b"--frame\r\n"
                                b"Content-Type: image/jpeg\r\n"
                                + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                            )
                            self.wfile.write(hdr + jpg + b"\r\n")
                            self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                        pass
                    finally:
                        with parent._lock:
                            parent._active_clients = max(0, parent._active_clients - 1)
                    return

                self.send_error(404, "Not found")

        try:
            self._server = _ReusableThreadingHTTPServer((self.host, self.port), _Handler)
            self.bound_port = int(self._server.server_address[1])
        except OSError as exc:
            logger.warning("MJPEG video stream failed to bind %s:%d (%s)", self.host, self.port, exc)
            self._server = None
            return False

        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        logger.info("Wi-Fi MJPEG stream live -> http://%s:%d/stream.mjpg", self.host, self.bound_port)
        return True

    def stop(self) -> None:
        srv = self._server
        self._server = None
        if srv is not None:
            try:
                srv.shutdown()
                srv.server_close()
            except Exception:
                pass
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        self.bound_port = None

