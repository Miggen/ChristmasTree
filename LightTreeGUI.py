import argparse
import http.server
import json
import os
import pickle
import socketserver
import threading
import time
from pathlib import Path

import Lights
from Animations.GifVisualizer import GifVisualizer
from Animations.PlaneNormal import PlaneNormal
from Animations.Pulses import Pulses
from Animations.Raindrops import Raindrops
from Animations.RotatingPlane import RotatingPlane
from Animations.RotatingTree import RotatingTree
from Animations.Snake import Snake


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>ChristmasTree Light Control</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      background: #121212;
      color: #e8e8e8;
      font-family: system-ui, -apple-system, sans-serif;
      display: flex;
      flex-direction: column;
      height: 100vh;
    }
    header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 10px 18px;
      background: #1c1c1c;
      border-bottom: 1px solid #333;
    }
    main {
      flex: 1;
      display: flex;
      overflow: hidden;
    }
    .viewer-wrap {
      flex: 1;
      display: flex;
      flex-direction: column;
      background: #0b0d12;
      position: relative;
    }
    .viewer-toolbar {
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding: 8px 14px;
      background: #16181f;
      border-bottom: 1px solid #2b2e38;
      font-size: 13px;
    }
    canvas#tree3d {
      flex: 1;
      width: 100%;
      height: 100%;
      display: block;
      cursor: grab;
    }
    canvas#tree3d:active { cursor: grabbing; }
    .sidebar {
      width: 340px;
      background: #1a1a1a;
      border-left: 1px solid #333;
      padding: 16px;
      display: flex;
      flex-direction: column;
      gap: 14px;
      overflow-y: auto;
    }
    .card {
      background: #222;
      border: 1px solid #333;
      border-radius: 8px;
      padding: 12px;
      display: flex;
      flex-direction: column;
      gap: 10px;
    }
    .card h3 { font-size: 14px; color: #fff; }
    .mode-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 8px;
    }
    button.mode-btn {
      background: #2a2a2a;
      color: #ddd;
      border: 1px solid #444;
      border-radius: 6px;
      padding: 8px 10px;
      font-size: 13px;
      cursor: pointer;
      text-align: center;
    }
    button.mode-btn:hover { background: #363636; }
    button.mode-btn.active {
      background: #0a84ff;
      color: #fff;
      border-color: #0a84ff;
      font-weight: 600;
    }
    button.secondary {
      background: #2e2e2e;
      color: #eee;
      border: 1px solid #444;
      border-radius: 6px;
      padding: 5px 10px;
      font-size: 12px;
      cursor: pointer;
    }
    button.secondary:hover { background: #3b3b3b; }
    button.primary {
      background: #0a84ff;
      color: #fff;
      border: none;
      border-radius: 6px;
      padding: 8px 12px;
      font-size: 13px;
      font-weight: 600;
      cursor: pointer;
    }
    button.primary:hover { background: #0070e0; }
    label {
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 13px;
      color: #ccc;
      gap: 8px;
    }
    input[type="number"] {
      width: 82px;
      background: #141414;
      color: #fff;
      border: 1px solid #444;
      border-radius: 4px;
      padding: 4px 6px;
      font-size: 13px;
    }
    input[type="range"] { flex: 1; }
    .muted { font-size: 12px; color: #999; }
    .status-box {
      font-size: 13px;
      padding: 8px 10px;
      border-radius: 6px;
      background: #181818;
      border: 1px solid #333;
    }
  </style>
</head>
<body>
  <header>
    <div><strong>ChristmasTree Control</strong> <span class="muted" id="dataInfo"></span></div>
    <div id="activeModeLabel" class="muted">Mode: rotating</div>
  </header>

  <main>
    <div class="viewer-wrap">
      <div class="viewer-toolbar">
        <span class="muted">Live 3D Preview (drag to rotate, scroll to zoom)</span>
        <div style="display:flex; gap:6px;">
          <button id="toggleWireBtn" class="secondary" type="button">Wire: ON</button>
          <button id="toggleAxesBtn" class="secondary" type="button">Axes: ON</button>
          <button id="resetViewBtn" class="secondary" type="button">Reset</button>
        </div>
      </div>
      <canvas id="tree3d"></canvas>
    </div>

    <aside class="sidebar">
      <div class="card">
        <h3>Animations</h3>
        <div class="mode-grid">
          <button class="mode-btn" data-mode="rotating">Rotating Tree</button>
          <button class="mode-btn" data-mode="plane">Rotating Plane</button>
          <button class="mode-btn" data-mode="rain">Raindrops</button>
          <button class="mode-btn" data-mode="pulses">Pulses</button>
          <button class="mode-btn" data-mode="fire">Fire GIF</button>
          <button class="mode-btn" data-mode="snake">Snake</button>
          <button class="mode-btn" data-mode="normal">Plane Normal</button>
          <button class="mode-btn" data-mode="off">Lights Off</button>
        </div>
      </div>

      <div class="card">
        <h3>Solid Color</h3>
        <label>Color
          <input id="solidColor" type="color" value="#ffaa33" />
          <button id="applySolidBtn" class="primary" type="button">Apply</button>
        </label>
      </div>

      <div class="card">
        <h3>Mode Options</h3>
        <label>Rotating Speed (deg)
          <input id="rotSpeed" type="number" step="0.5" value="2.0" />
        </label>
        <label>Pulses Random Center
          <input id="pulseRandom" type="checkbox" />
        </label>
        <label>Plane Normal (X, Y, Z)
          <span style="display:flex; gap:4px;">
            <input id="normX" type="number" step="0.1" value="1.0" style="width:52px;" />
            <input id="normY" type="number" step="0.1" value="0.0" style="width:52px;" />
            <input id="normZ" type="number" step="0.1" value="0.0" style="width:52px;" />
          </span>
        </label>
      </div>

      <div class="card">
        <h3>Global Settings</h3>
        <label>Brightness <span id="brightVal">100%</span></label>
        <input id="brightnessSlider" type="range" min="0.05" max="1.0" step="0.05" value="1.0" />
        <label>Frame Delay <span id="delayVal">100 ms</span></label>
        <input id="delaySlider" type="range" min="20" max="300" step="10" value="100" />
      </div>

      <div id="statusBox" class="status-box muted">Connected</div>
    </aside>
  </main>

  <script>
    const POINTS = __POINTS_JSON__;
    let currentColors = POINTS.map(() => [0, 0, 0]);
    let activeMode = "__INITIAL_MODE__";
    let showWire = true;
    let showAxes = true;

    document.getElementById("dataInfo").textContent = `(${POINTS.length} lights)`;

    const canvas = document.getElementById("tree3d");
    const ctx = canvas.getContext("2d");
    let camYaw = 0.6;
    let camPitch = 0.35;
    let camZoom = 220;
    let dragging = false;
    let lastX = 0;
    let lastY = 0;

    function resizeCanvas() {
      const rect = canvas.parentElement.getBoundingClientRect();
      canvas.width = Math.max(300, rect.width);
      canvas.height = Math.max(300, rect.height - 38);
    }
    window.addEventListener("resize", () => { resizeCanvas(); draw3D(); });
    resizeCanvas();

    canvas.addEventListener("mousedown", (e) => { dragging = true; lastX = e.clientX; lastY = e.clientY; });
    window.addEventListener("mouseup", () => { dragging = false; });
    window.addEventListener("mousemove", (e) => {
      if (!dragging) return;
      camYaw += (e.clientX - lastX) * 0.01;
      camPitch = Math.max(-1.45, Math.min(1.45, camPitch + (e.clientY - lastY) * 0.01));
      lastX = e.clientX;
      lastY = e.clientY;
      draw3D();
    });
    canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      camZoom = Math.max(30, Math.min(1500, camZoom * (e.deltaY > 0 ? 0.9 : 1.1)));
      draw3D();
    }, { passive: false });

    document.getElementById("toggleWireBtn").addEventListener("click", (e) => {
      showWire = !showWire;
      e.target.textContent = `Wire: ${showWire ? "ON" : "OFF"}`;
      draw3D();
    });
    document.getElementById("toggleAxesBtn").addEventListener("click", (e) => {
      showAxes = !showAxes;
      e.target.textContent = `Axes: ${showAxes ? "ON" : "OFF"}`;
      draw3D();
    });
    document.getElementById("resetViewBtn").addEventListener("click", () => {
      camYaw = 0.6;
      camPitch = 0.35;
      camZoom = 220;
      draw3D();
    });

    function project3D(p, center) {
      const x = p[0] - center[0];
      const y = p[1] - center[1];
      const z = p[2] - center[2];
      const cy = Math.cos(camYaw), sy = Math.sin(camYaw);
      const cp = Math.cos(camPitch), sp = Math.sin(camPitch);

      const x1 = cy * x - sy * y;
      const y1 = sy * x + cy * y;
      const z1 = z;

      const y2 = cp * y1 - sp * z1;
      const z2 = sp * y1 + cp * z1;

      const dist = 5.0 + y2;
      const scale = camZoom / Math.max(0.2, dist * 0.25);
      return {
        sx: canvas.width / 2 + x1 * scale,
        sy: canvas.height / 2 - z2 * scale,
        depth: y2,
      };
    }

    function draw3D() {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      if (POINTS.length === 0) return;

      let cx = 0, cy = 0, cz = 0;
      for (const p of POINTS) { cx += p[0]; cy += p[1]; cz += p[2]; }
      const n = POINTS.length;
      const center = [cx / n, cy / n, cz / n];

      if (showAxes) {
        const axisLen = 0.4;
        const axes = [
          { end: [axisLen, 0, 0], color: "#ff453a", label: "X" },
          { end: [0, axisLen, 0], color: "#32d74b", label: "Y" },
          { end: [0, 0, axisLen], color: "#0a84ff", label: "Z" },
        ];
        const o = project3D([0, 0, 0], center);
        for (const ax of axes) {
          const e = project3D(ax.end, center);
          ctx.strokeStyle = ax.color;
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.moveTo(o.sx, o.sy);
          ctx.lineTo(e.sx, e.sy);
          ctx.stroke();
          ctx.fillStyle = ax.color;
          ctx.font = "bold 12px sans-serif";
          ctx.fillText(ax.label, e.sx + 4, e.sy - 4);
        }
      }

      if (showWire && POINTS.length > 1) {
        ctx.strokeStyle = "rgba(120, 150, 200, 0.2)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        for (let i = 0; i < POINTS.length; i++) {
          const pr = project3D(POINTS[i], center);
          if (i === 0) ctx.moveTo(pr.sx, pr.sy);
          else ctx.lineTo(pr.sx, pr.sy);
        }
        ctx.stroke();
      }

      const projected = POINTS.map((p, i) => ({ ...project3D(p, center), i }));
      projected.sort((a, b) => b.depth - a.depth);
      for (const pt of projected) {
        const c = currentColors[pt.i] || [0, 0, 0];
        const lit = c[0] + c[1] + c[2] > 15;
        ctx.fillStyle = lit ? `rgb(${c[0]}, ${c[1]}, ${c[2]})` : "rgba(90, 95, 110, 0.45)";
        ctx.beginPath();
        ctx.arc(pt.sx, pt.sy, lit ? 5.0 : 2.8, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    function updateActiveButtons() {
      document.querySelectorAll(".mode-btn").forEach((b) => {
        b.classList.toggle("active", b.dataset.mode === activeMode);
      });
      document.getElementById("activeModeLabel").textContent = `Mode: ${activeMode}`;
    }

    async function setMode(mode, extra = {}) {
      const args = {
        speed_deg: parseFloat(document.getElementById("rotSpeed").value || 2.0),
        pulse_random: document.getElementById("pulseRandom").checked,
        normal: [
          parseFloat(document.getElementById("normX").value || 1.0),
          parseFloat(document.getElementById("normY").value || 0.0),
          parseFloat(document.getElementById("normZ").value || 0.0),
        ],
        ...extra,
      };
      const res = await fetch("/api/mode", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mode, ...args }),
      });
      const data = await res.json();
      if (res.ok) {
        activeMode = data.mode;
        updateActiveButtons();
        document.getElementById("statusBox").textContent = `Active mode: ${activeMode}`;
      } else {
        document.getElementById("statusBox").textContent = data.error || "Error";
      }
    }

    document.querySelectorAll(".mode-btn").forEach((btn) => {
      btn.addEventListener("click", () => setMode(btn.dataset.mode));
    });

    document.getElementById("applySolidBtn").addEventListener("click", () => {
      const hex = document.getElementById("solidColor").value;
      const r = parseInt(hex.slice(1, 3), 16);
      const g = parseInt(hex.slice(3, 5), 16);
      const b = parseInt(hex.slice(5, 7), 16);
      setMode("solid", { color: [r, g, b] });
    });

    document.getElementById("brightnessSlider").addEventListener("input", async (e) => {
      const val = parseFloat(e.target.value);
      document.getElementById("brightVal").textContent = `${Math.round(val * 100)}%`;
      await fetch("/api/settings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ brightness: val }),
      });
    });

    document.getElementById("delaySlider").addEventListener("input", async (e) => {
      const ms = parseInt(e.target.value, 10);
      document.getElementById("delayVal").textContent = `${ms} ms`;
      await fetch("/api/settings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ update_time: ms / 1000.0 }),
      });
    });

    async function pollState() {
      try {
        const res = await fetch("/api/state");
        if (!res.ok) return;
        const data = await res.json();
        currentColors = data.colors;
        if (data.mode !== activeMode) {
          activeMode = data.mode;
          updateActiveButtons();
        }
        draw3D();
      } catch (_err) {}
    }

    updateActiveButtons();
    draw3D();
    setInterval(pollState, 120);
  </script>
</body>
</html>
"""


class TreeController:
    def __init__(self, lights_pos, light_control: Lights.Lights, initial_mode="rotating"):
        self.lights_pos = lights_pos
        self.light_control = light_control
        self.lock = threading.Lock()
        self.update_time = 0.1
        self.mode = initial_mode
        self.algo = None
        self.set_mode(initial_mode)

    def _build_algo(self, mode, params):
        if mode in ("off", "solid"):
            return None
        if mode == "plane":
            return RotatingPlane(self.lights_pos, self.light_control)
        if mode == "rain":
            return Raindrops(self.lights_pos, self.light_control)
        if mode == "pulses":
            random_center = ["1"] if params.get("pulse_random") else []
            return Pulses(self.lights_pos, self.light_control, random_center)
        if mode == "fire":
            dir_path = os.path.dirname(os.path.realpath(__file__))
            return GifVisualizer(
                self.lights_pos,
                self.light_control,
                f"{dir_path}/Animations/Animated_fire_by_nevit.gif",
                [1.0, 0.5, 0.5],
            )
        if mode == "snake":
            return Snake(self.lights_pos, self.light_control)
        if mode == "normal":
            normal = params.get("normal", [1.0, 0.0, 0.0])
            return PlaneNormal(self.lights_pos, self.light_control, normal)
        if mode == "rotating":
            speed = params.get("speed_deg", 2.0)
            return RotatingTree(self.lights_pos, self.light_control, [speed])
        raise ValueError(f"Unknown mode: {mode}")

    def set_mode(self, mode, params=None):
        params = params or {}
        with self.lock:
            algo = self._build_algo(mode, params)
            self.mode = mode
            self.algo = algo
            if mode == "off":
                self.light_control.set_all(0, 0, 0)
            elif mode == "solid":
                c = params.get("color", [255, 170, 50])
                self.light_control.set_all(int(c[0]), int(c[1]), int(c[2]))

    def set_settings(self, brightness=None, update_time=None):
        with self.lock:
            if brightness is not None:
                self.light_control.pixels.brightness = max(0.01, min(1.0, float(brightness)))
                self.light_control.update()
            if update_time is not None:
                self.update_time = max(0.01, min(2.0, float(update_time)))

    def get_colors(self):
        with self.lock:
            return [
                [int(c[0]), int(c[1]), int(c[2])]
                for c in self.light_control.pixels[: self.light_control.num_lights]
            ]

    def run_loop(self, stop_event):
        while not stop_event.is_set():
            start_time = time.perf_counter()
            with self.lock:
                if self.algo is not None:
                    self.algo.step()
                    self.light_control.update()
                delay = self.update_time
            elapsed = time.perf_counter() - start_time
            wait_time = delay - elapsed
            if wait_time > 0:
                stop_event.wait(wait_time)


def make_handler(controller: TreeController, initial_mode: str):
    rendered_html = (
        HTML_PAGE.replace("__POINTS_JSON__", json.dumps(controller.lights_pos.tolist()))
        .replace("__INITIAL_MODE__", initial_mode)
        .encode("utf-8")
    )

    class LightTreeHandler(http.server.BaseHTTPRequestHandler):
        def _send_json(self, payload, status=200):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(rendered_html)))
                self.end_headers()
                self.wfile.write(rendered_html)
            elif self.path == "/api/state":
                self._send_json(
                    {
                        "mode": controller.mode,
                        "colors": controller.get_colors(),
                    }
                )
            else:
                self.send_error(404)

        def do_POST(self):
            try:
                body = self._read_json()
                if self.path == "/api/mode":
                    mode = body.get("mode", "rotating")
                    controller.set_mode(mode, body)
                    self._send_json({"mode": controller.mode})
                elif self.path == "/api/settings":
                    controller.set_settings(
                        brightness=body.get("brightness"),
                        update_time=body.get("update_time"),
                    )
                    self._send_json({"ok": True})
                else:
                    self.send_error(404)
            except Exception as e:
                self._send_json({"error": str(e)}, 500)

        def log_message(self, format, *args):
            return

    return LightTreeHandler


class ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def main():
    parser = argparse.ArgumentParser(
        description="Web GUI for controlling 3D Christmas tree animations."
    )
    parser.add_argument("--data-dir", required=True, type=Path, help="Data directory")
    parser.add_argument(
        "--mode", default="rotating", type=str, help="Initial animation mode"
    )
    parser.add_argument("--port", default=8000, type=int, help="HTTP server port")
    args = parser.parse_args()

    solution_path = args.data_dir / "solution.pkl"
    if not solution_path.exists():
        raise FileNotFoundError(f"Missing {solution_path}. Run MapTreeGUI.py first.")

    with open(solution_path, "rb") as f:
        lights_pos = pickle.load(f)

    light_control = Lights.Lights(num_lights=len(lights_pos))
    controller = TreeController(lights_pos, light_control, initial_mode=args.mode)

    stop_event = threading.Event()
    anim_thread = threading.Thread(
        target=controller.run_loop, args=(stop_event,), daemon=True
    )
    anim_thread.start()

    server = ThreadedHTTPServer(
        ("0.0.0.0", args.port), make_handler(controller, args.mode)
    )
    print(f"LightTree GUI running at http://0.0.0.0:{args.port}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping LightTree GUI...")
    finally:
        stop_event.set()
        server.shutdown()
        server.server_close()
        light_control.close()


if __name__ == "__main__":
    main()
