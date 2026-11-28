import argparse
import http.server
import socketserver
import subprocess
import threading
import time
import cv2


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>ChristmasTree Camera Stream</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      background: #111;
      color: #eee;
      font-family: system-ui, -apple-system, sans-serif;
      display: flex;
      flex-direction: column;
      height: 100vh;
      overflow: hidden;
    }
    header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 8px 14px;
      background: #1c1c1c;
      border-bottom: 1px solid #333;
      font-size: 14px;
    }
    .controls { display: flex; gap: 12px; align-items: center; }
    button {
      background: #2c2c2c;
      color: #eee;
      border: 1px solid #444;
      border-radius: 4px;
      padding: 4px 10px;
      cursor: pointer;
    }
    button:hover { background: #3a3a3a; }
    .viewer {
      position: relative;
      flex: 1;
      display: flex;
      align-items: center;
      justify-content: center;
      overflow: hidden;
    }
    .viewer img {
      max-width: 100%;
      max-height: 100%;
      object-fit: contain;
      display: block;
    }
    .grid-overlay {
      position: absolute;
      inset: 0;
      pointer-events: none;
      display: none;
    }
    .grid-overlay.active { display: block; }
    .grid-overlay svg { width: 100%; height: 100%; }
  </style>
</head>
<body>
  <header>
    <div><strong>ChristmasTree Camera</strong> &mdash; /stream.mjpg</div>
    <div class="controls">
      <button id="toggleGrid" type="button">Toggle Grid</button>
    </div>
  </header>
  <div class="viewer">
    <img id="stream" src="/stream.mjpg" alt="Camera Stream" />
    <div id="grid" class="grid-overlay">
      <svg viewBox="0 0 100 100" preserveAspectRatio="none">
        <line x1="33.33" y1="0" x2="33.33" y2="100" stroke="rgba(0,255,0,0.35)" stroke-width="0.2" />
        <line x1="66.66" y1="0" x2="66.66" y2="100" stroke="rgba(0,255,0,0.35)" stroke-width="0.2" />
        <line x1="0" y1="33.33" x2="100" y2="33.33" stroke="rgba(0,255,0,0.35)" stroke-width="0.2" />
        <line x1="0" y1="66.66" x2="100" y2="66.66" stroke="rgba(0,255,0,0.35)" stroke-width="0.2" />
        <line x1="50" y1="45" x2="50" y2="55" stroke="rgba(255,0,0,0.6)" stroke-width="0.3" />
        <line x1="47" y1="50" x2="53" y2="50" stroke="rgba(255,0,0,0.6)" stroke-width="0.3" />
      </svg>
    </div>
  </div>
  <script>
    const grid = document.getElementById("grid");
    document.getElementById("toggleGrid").addEventListener("click", () => {
      grid.classList.toggle("active");
    });
  </script>
</body>
</html>
"""


class FrameBuffer:
    def __init__(self):
        self.frame = None
        self.condition = threading.Condition()

    def update(self, jpeg_bytes):
        with self.condition:
            self.frame = jpeg_bytes
            self.condition.notify_all()

    def get(self):
        with self.condition:
            self.condition.wait()
            return self.frame


def lock_camera_controls(device_index):
    try:
        subprocess.run(
            f"v4l2-ctl -d /dev/video{device_index} -c exposure_auto=1",
            shell=True,
            check=False,
        )
        subprocess.run(
            f"v4l2-ctl -d /dev/video{device_index} -c white_balance_automatic=0",
            shell=True,
            check=False,
        )
        print("Camera exposure and white balance locked.")
    except Exception as e:
        print(f"Warning: failed to lock controls: {e}")


def capture_loop(cap, frame_buffer, jpeg_quality, stop_event):
    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality]
    while not stop_event.is_set():
        ok, frame = cap.read()
        if not ok:
            time.sleep(0.05)
            continue
        ok, encoded = cv2.imencode(".jpg", frame, encode_params)
        if ok:
            frame_buffer.update(encoded.tobytes())


def make_handler(frame_buffer):
    class StreamHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path in ("/", "/index.html"):
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/stream.mjpg":
                self.send_response(200)
                self.send_header("Age", "0")
                self.send_header("Cache-Control", "no-cache, private")
                self.send_header("Pragma", "no-cache")
                self.send_header(
                    "Content-Type", "multipart/x-mixed-replace; boundary=FRAME"
                )
                self.end_headers()
                try:
                    while True:
                        jpeg = frame_buffer.get()
                        if jpeg is None:
                            continue
                        self.wfile.write(b"--FRAME\r\n")
                        self.wfile.write(b"Content-Type: image/jpeg\r\n")
                        self.wfile.write(
                            f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
                        )
                        self.wfile.write(jpeg)
                        self.wfile.write(b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass
            else:
                self.send_error(404)

        def log_message(self, format, *args):
            return

    return StreamHandler


class ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def main():
    parser = argparse.ArgumentParser(
        description="Stream USB camera over HTTP MJPEG for aiming/positioning."
    )
    parser.add_argument("--device", type=int, default=0, help="Camera device index")
    parser.add_argument("--width", type=int, default=1920, help="Capture width")
    parser.add_argument("--height", type=int, default=1080, help="Capture height")
    parser.add_argument("--fps", type=int, default=15, help="Target capture FPS")
    parser.add_argument("--quality", type=int, default=80, help="JPEG quality (1-100)")
    parser.add_argument("--port", type=int, default=8000, help="HTTP server port")
    parser.add_argument(
        "--manual-exposure",
        action="store_true",
        help="Lock exposure and white balance via v4l2-ctl",
    )
    parser.add_argument(
        "--light-count",
        type=int,
        default=0,
        help="Optional number of LEDs to turn on while aiming (e.g. 50)",
    )
    args = parser.parse_args()

    lights = None
    if args.light_count > 0:
        import Lights

        lights = Lights.Lights()
        for i in range(args.light_count):
            lights.set(i, 40, 20, 10)
        lights.update()
        print(f"Lit {args.light_count} lamps for aiming.")

    cap = cv2.VideoCapture(args.device)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, args.fps)

    if not cap.isOpened():
        raise RuntimeError(f"Unable to open camera /dev/video{args.device}")

    for _ in range(15):
        cap.read()
        time.sleep(0.05)

    if args.manual_exposure:
        lock_camera_controls(args.device)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Streaming camera {actual_w}x{actual_h} on http://0.0.0.0:{args.port}/")

    frame_buffer = FrameBuffer()
    stop_event = threading.Event()
    capture_thread = threading.Thread(
        target=capture_loop,
        args=(cap, frame_buffer, args.quality, stop_event),
        daemon=True,
    )
    capture_thread.start()

    server = ThreadedHTTPServer(("0.0.0.0", args.port), make_handler(frame_buffer))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping stream...")
    finally:
        stop_event.set()
        server.shutdown()
        server.server_close()
        cap.release()
        if lights is not None:
            lights.set_all(0, 0, 0)


if __name__ == "__main__":
    main()
