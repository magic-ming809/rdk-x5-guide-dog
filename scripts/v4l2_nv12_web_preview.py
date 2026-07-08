from __future__ import annotations

import argparse
from dataclasses import dataclass, asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import subprocess
import threading
import time
from urllib.parse import urlparse

import cv2
import numpy as np


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Preview an NV12 V4L2 camera in a browser.")
    parser.add_argument("--device", default="/dev/video8", help="V4L2 device path")
    parser.add_argument("--width", type=int, default=640, help="capture width")
    parser.add_argument("--height", type=int, default=640, help="capture height")
    parser.add_argument("--host", default="0.0.0.0", help="HTTP bind host")
    parser.add_argument("--port", type=int, default=5000, help="HTTP port")
    parser.add_argument("--board-ip", default="192.168.31.92", help="board IP shown in startup tips")
    parser.add_argument("--raw-path", default="/tmp/rdk_camera.raw", help="temporary NV12 raw frame path")
    parser.add_argument("--jpg-path", default="/tmp/rdk_camera.jpg", help="latest JPEG snapshot path")
    parser.add_argument("--quality", type=int, default=70, help="JPEG quality 1-100")
    parser.add_argument("--fps", type=float, default=2.0, help="target capture FPS")
    parser.add_argument(
        "--single-shot",
        action="store_true",
        help="kept for compatibility; file polling mode captures one frame per v4l2-ctl call",
    )
    parser.add_argument(
        "--no-camera",
        action="store_true",
        help="start only the HTTP service; do not touch the camera",
    )
    return parser


@dataclass
class PreviewStatus:
    http: str = "ok"
    camera_enabled: bool = False
    device: str = ""
    width: int = 0
    height: int = 0
    raw_path: str = ""
    jpg_path: str = ""
    expected_raw_size: int = 0
    raw_size: int = 0
    last_capture_time: str = "never"
    last_error: str = ""
    frame_count: int = 0


class Nv12FilePreview:
    def __init__(
        self,
        device: str,
        width: int,
        height: int,
        raw_path: str,
        jpg_path: str,
        quality: int,
        fps: float,
        enabled: bool,
    ) -> None:
        self.device = device
        self.width = width
        self.height = height
        self.raw_path = raw_path
        self.jpg_path = jpg_path
        self.quality = quality
        self.fps = max(fps, 0.2)
        self.enabled = enabled
        self.frame_size = width * height * 3 // 2
        self.latest_jpeg: bytes | None = None
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.status = PreviewStatus(
            camera_enabled=enabled,
            device=device,
            width=width,
            height=height,
            raw_path=raw_path,
            jpg_path=jpg_path,
            expected_raw_size=self.frame_size,
            last_error="camera disabled; HTTP service only" if not enabled else "waiting for camera",
        )

    def start(self) -> None:
        if not self.enabled:
            return
        thread = threading.Thread(target=self._capture_loop, daemon=True)
        thread.start()

    def status_dict(self) -> dict[str, object]:
        with self.lock:
            return asdict(self.status)

    def status_text(self) -> str:
        return json.dumps(self.status_dict(), ensure_ascii=False, indent=2)

    def jpeg_frames(self):
        boundary = b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
        while not self.stop.is_set():
            jpeg = self.get_jpeg()
            if jpeg:
                yield boundary + jpeg + b"\r\n"
            time.sleep(1.0 / max(self.fps, 1.0))

    def get_jpeg(self) -> bytes | None:
        with self.lock:
            return self.latest_jpeg

    def _capture_loop(self) -> None:
        while not self.stop.is_set():
            start = time.time()
            self._capture_once()
            elapsed = time.time() - start
            time.sleep(max(0.0, (1.0 / self.fps) - elapsed))

    def _capture_once(self) -> None:
        command = [
            "v4l2-ctl",
            "-d",
            self.device,
            f"--set-fmt-video=width={self.width},height={self.height},pixelformat=NV12",
            "--stream-mmap",
            "--stream-count=1",
            f"--stream-to={self.raw_path}",
        ]
        result = subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        if result.returncode != 0:
            self._set_error(self._last_line(result.stderr))
            return

        try:
            raw_size = os.path.getsize(self.raw_path)
        except OSError as exc:
            self._set_error(f"raw stat failed: {exc}")
            return

        if raw_size != self.frame_size:
            self._set_error(f"raw size {raw_size}, expected {self.frame_size}")
            self._set_raw_size(raw_size)
            return

        try:
            with open(self.raw_path, "rb") as raw_file:
                raw = raw_file.read(self.frame_size)
        except OSError as exc:
            self._set_error(f"raw read failed: {exc}")
            return

        try:
            jpeg = self._raw_nv12_to_jpeg(raw)
            with open(self.jpg_path, "wb") as jpg_file:
                jpg_file.write(jpeg)
        except (OSError, ValueError, cv2.error) as exc:
            self._set_error(f"convert failed: {exc}")
            return

        with self.lock:
            self.latest_jpeg = jpeg
            self.status.raw_size = raw_size
            self.status.last_capture_time = time.strftime("%Y-%m-%d %H:%M:%S")
            self.status.last_error = ""
            self.status.frame_count += 1

    def _raw_nv12_to_jpeg(self, raw: bytes) -> bytes:
        if len(raw) != self.frame_size:
            raise ValueError(f"short frame: {len(raw)} bytes")
        nv12 = np.frombuffer(raw, dtype=np.uint8).reshape((self.height * 3 // 2, self.width))
        bgr = cv2.cvtColor(nv12, cv2.COLOR_YUV2BGR_NV12)
        ok, encoded = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        if not ok:
            raise ValueError("cv2.imencode failed")
        return encoded.tobytes()

    def _set_raw_size(self, raw_size: int) -> None:
        with self.lock:
            self.status.raw_size = raw_size

    def _set_error(self, error: str) -> None:
        with self.lock:
            self.status.last_error = error or "unknown error"

    @staticmethod
    def _last_line(data: bytes) -> str:
        text = data.decode("utf-8", errors="ignore").strip()
        if not text:
            return ""
        return text.splitlines()[-1]


def main() -> None:
    args = build_parser().parse_args()
    preview = Nv12FilePreview(
        device=args.device,
        width=args.width,
        height=args.height,
        raw_path=args.raw_path,
        jpg_path=args.jpg_path,
        quality=args.quality,
        fps=args.fps,
        enabled=not args.no_camera,
    )

    class PreviewHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                self._send_html()
            elif path == "/health":
                self._send_text("ok\n")
            elif path == "/status":
                self._send_json(preview.status_text())
            elif path == "/snapshot.jpg":
                self._send_snapshot()
            elif path == "/video":
                self._send_video()
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

        def log_message(self, fmt: str, *args) -> None:
            return

        def _send_html(self) -> None:
            html = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>RDK Camera Preview</title>
  <style>
    body {{ margin: 0; background: #111; color: #eee; font-family: Arial, sans-serif; }}
    main {{ padding: 14px; }}
    img {{ max-width: 100%; height: auto; border: 1px solid #333; background: #000; }}
    pre {{ white-space: pre-wrap; background: #1b1b1b; padding: 10px; border: 1px solid #333; }}
    a {{ color: #8bd; }}
  </style>
</head>
<body>
  <main>
    <h2>RDK Camera Preview</h2>
    <p>HTTP: <a href="/health">/health</a> | Status: <a href="/status">/status</a> | Snapshot: <a href="/snapshot.jpg">/snapshot.jpg</a></p>
    <p>Device: {args.device}, {args.width}x{args.height} NV12</p>
    <img id="snapshot" src="/snapshot.jpg?t=0" alt="camera snapshot">
    <h3>Status</h3>
    <pre id="status">loading</pre>
  </main>
  <script>
    async function refresh() {{
      document.getElementById('status').innerText = await (await fetch('/status?t=' + Date.now())).text();
      document.getElementById('snapshot').src = '/snapshot.jpg?t=' + Date.now();
    }}
    refresh();
    setInterval(refresh, 1000);
  </script>
</body>
</html>
""".encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(html)

        def _send_text(self, text: str) -> None:
            data = text.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _send_json(self, text: str) -> None:
            data = text.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _send_snapshot(self) -> None:
            jpeg = preview.get_jpeg()
            if not jpeg:
                message = preview.status_dict().get("last_error") or "waiting for camera"
                self.send_error(HTTPStatus.SERVICE_UNAVAILABLE, str(message))
                return
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(jpeg)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(jpeg)

        def _send_video(self) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                for frame in preview.jpeg_frames():
                    self.wfile.write(frame)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                return

    print(f"Listening on {args.host}:{args.port}")
    print(f"Try: http://{args.board_ip}:{args.port}/")
    print(f"Health: http://{args.board_ip}:{args.port}/health")
    print(f"Status: http://{args.board_ip}:{args.port}/status")
    print(f"Snapshot: http://{args.board_ip}:{args.port}/snapshot.jpg")

    server = ThreadingHTTPServer((args.host, args.port), PreviewHandler)
    preview.start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        preview.stop.set()
        server.server_close()


if __name__ == "__main__":
    main()
