import argparse
from datetime import datetime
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
from Animations.Twinkle import Twinkle
from Animations.Helix import Helix
from Animations.Aurora import Aurora
from Animations.Fireworks import Fireworks


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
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
    canvas#tree3d { touch-action: none; }
    @media (max-width: 820px) {
      body { height: auto; min-height: 100vh; }
      header { flex-wrap: wrap; gap: 6px; padding: 10px 14px; }
      main { flex-direction: column; overflow: visible; }
      .viewer-wrap { height: 42vh; min-height: 260px; flex: none; }
      .sidebar {
        width: 100%;
        border-left: none;
        border-top: 1px solid #333;
        overflow-y: visible;
      }
      button.mode-btn, button.primary, button.secondary { min-height: 40px; }
      input[type="number"], select { font-size: 16px; min-height: 36px; }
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
          <button class="mode-btn" data-mode="fire">Fire</button>
          <button class="mode-btn" data-mode="snake">Snake</button>
          <button class="mode-btn" data-mode="normal">Plane Normal</button>
          <button class="mode-btn" data-mode="twinkle">Twinkle</button>
          <button class="mode-btn" data-mode="helix">Helix</button>
          <button class="mode-btn" data-mode="aurora">Aurora</button>
          <button class="mode-btn" data-mode="fireworks">Fireworks</button>
          <button class="mode-btn" data-mode="solid">Solid Color</button>
          <button class="mode-btn" data-mode="off">Lights Off</button>
        </div>
      </div>

      <div id="modeOptionsCard" class="card">
        <h3>Mode Options</h3>
        <div class="mode-opt" data-mode="solid">
          <label>Color
            <input id="solidColor" type="color" value="#ffaa33" />
          </label>
        </div>
        <div class="mode-opt" data-mode="rotating">
          <label>Rotating Speed (deg)
            <input id="rotSpeed" type="number" step="0.5" value="2.0" />
          </label>
          <label>Color 1
            <input id="rotColor1" type="color" value="#ff0000" />
          </label>
          <label>Color 2
            <input id="rotColor2" type="color" value="#00ff00" />
          </label>
        </div>
        <div class="mode-opt" data-mode="plane">
          <label>Color 1
            <input id="planeColor1" type="color" value="#7f00ff" />
          </label>
          <label>Color 2
            <input id="planeColor2" type="color" value="#ffff00" />
          </label>
        </div>
        <div class="mode-opt" data-mode="rain">
          <label>Drop Intensity
            <input id="rainIntensity" type="number" min="0.02" max="0.80" step="0.02" value="0.10" />
          </label>
          <label>Drop Color
            <input id="rainColor" type="color" value="#6464ff" />
          </label>
        </div>
        <div class="mode-opt" data-mode="pulses">
          <label>Pulse Speed
            <input id="pulseSpeed" type="number" min="0.01" max="0.30" step="0.01" value="0.05" />
          </label>
        </div>
        <div class="mode-opt" data-mode="snake">
          <label>Snake Color
            <input id="snakeColor" type="color" value="#ffffff" />
          </label>
          <label>Food Color
            <input id="foodColor" type="color" value="#ff0000" />
          </label>
        </div>
        <div class="mode-opt" data-mode="normal">
          <label>Plane Normal (X, Y, Z)
            <span style="display:flex; gap:4px;">
              <input id="normX" type="number" step="0.1" value="1.0" style="width:52px;" />
              <input id="normY" type="number" step="0.1" value="0.0" style="width:52px;" />
              <input id="normZ" type="number" step="0.1" value="0.0" style="width:52px;" />
            </span>
          </label>
        </div>
        <div class="mode-opt" data-mode="twinkle">
          <label>Sparkle Density
            <input id="twinkleDensity" type="number" min="0.02" max="0.50" step="0.02" value="0.08" />
          </label>
          <label>Base Color
            <input id="twinkleBase" type="color" value="#190c03" />
          </label>
          <label>Sparkle Color
            <input id="twinkleSparkle" type="color" value="#ffdc8c" />
          </label>
        </div>
        <div class="mode-opt" data-mode="helix">
          <label>Helix Speed (deg)
            <input id="helixSpeed" type="number" step="0.5" value="4.0" />
          </label>
          <label>Ribbon Turns
            <input id="helixTurns" type="number" min="1" max="10" step="0.5" value="3.0" />
          </label>
          <label>Color 1
            <input id="helixColor1" type="color" value="#ff1414" />
          </label>
          <label>Color 2
            <input id="helixColor2" type="color" value="#fff0dc" />
          </label>
        </div>
        <div class="mode-opt" data-mode="aurora">
          <label>Wave Speed
            <input id="auroraSpeed" type="number" min="0.01" max="0.40" step="0.01" value="0.08" />
          </label>
        </div>
        <div class="mode-opt" data-mode="fireworks">
          <label>Random Colors
            <input id="fwRandom" type="checkbox" checked />
          </label>
          <label>Burst Color
            <input id="fwColor" type="color" value="#ffb432" />
          </label>
        </div>
      </div>

      <div class="card">
        <h3>Global Settings</h3>
        <label>Brightness <span id="brightVal">100%</span></label>
        <input id="brightnessSlider" type="range" min="0.05" max="1.0" step="0.05" value="1.0" />
        <label>Frame Delay <span id="delayVal">100 ms</span></label>
        <input id="delaySlider" type="range" min="20" max="300" step="10" value="100" />
      </div>

      <div class="card">
        <h3>Schedule / Timer</h3>
        <label>Enable Timer
          <input id="schedEnabled" type="checkbox" />
        </label>
        <label>Start Time
          <input id="schedStart" type="time" value="18:00" style="background:#141414;color:#fff;border:1px solid #444;border-radius:4px;padding:4px 6px;" />
        </label>
        <label>End Time
          <input id="schedEnd" type="time" value="21:00" style="background:#141414;color:#fff;border:1px solid #444;border-radius:4px;padding:4px 6px;" />
        </label>
        <label>Animation
          <select id="schedMode" style="background:#141414;color:#fff;border:1px solid #444;border-radius:4px;padding:4px 6px;">
            <option value="rotating">Rotating Tree</option>
            <option value="plane">Rotating Plane</option>
            <option value="rain">Raindrops</option>
            <option value="pulses">Pulses</option>
            <option value="fire">Fire</option>
            <option value="snake">Snake</option>
            <option value="normal">Plane Normal</option>
            <option value="twinkle">Twinkle</option>
            <option value="helix">Helix</option>
            <option value="aurora">Aurora</option>
            <option value="fireworks">Fireworks</option>
            <option value="solid">Solid Color</option>
          </select>
        </label>
        <button id="saveSchedBtn" class="primary" type="button">Save Schedule</button>
        <div id="schedStatus" class="muted">Timer disabled</div>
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

    let pinchDist = null;
    canvas.addEventListener("touchstart", (e) => {
      if (e.touches.length === 1) {
        dragging = true;
        lastX = e.touches[0].clientX;
        lastY = e.touches[0].clientY;
        pinchDist = null;
      } else if (e.touches.length === 2) {
        dragging = false;
        const dx = e.touches[0].clientX - e.touches[1].clientX;
        const dy = e.touches[0].clientY - e.touches[1].clientY;
        pinchDist = Math.hypot(dx, dy);
      }
    }, { passive: false });
    canvas.addEventListener("touchmove", (e) => {
      e.preventDefault();
      if (e.touches.length === 1 && dragging) {
        const cx = e.touches[0].clientX, cy = e.touches[0].clientY;
        camYaw += (cx - lastX) * 0.01;
        camPitch = Math.max(-1.45, Math.min(1.45, camPitch + (cy - lastY) * 0.01));
        lastX = cx;
        lastY = cy;
        draw3D();
      } else if (e.touches.length === 2 && pinchDist !== null) {
        const dx = e.touches[0].clientX - e.touches[1].clientX;
        const dy = e.touches[0].clientY - e.touches[1].clientY;
        const dist = Math.hypot(dx, dy);
        if (pinchDist > 0) {
          camZoom = Math.max(30, Math.min(1500, camZoom * (dist / pinchDist)));
        }
        pinchDist = dist;
        draw3D();
      }
    }, { passive: false });
    canvas.addEventListener("touchend", () => { dragging = false; pinchDist = null; });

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

      let hasOptions = false;
      document.querySelectorAll(".mode-opt").forEach((el) => {
        const match = el.dataset.mode === activeMode;
        el.style.display = match ? "flex" : "none";
        el.style.flexDirection = "column";
        el.style.gap = "8px";
        if (match) hasOptions = true;
      });
      document.getElementById("modeOptionsCard").style.display = hasOptions ? "flex" : "none";
    }

    function hexToRgb(hex) {
      return [
        parseInt(hex.slice(1, 3), 16),
        parseInt(hex.slice(3, 5), 16),
        parseInt(hex.slice(5, 7), 16),
      ];
    }

    async function setMode(mode, extra = {}) {
      const args = {
        color: hexToRgb(document.getElementById("solidColor").value),
        speed_deg: parseFloat(document.getElementById("rotSpeed").value || 2.0),
        rot_colors: [
          hexToRgb(document.getElementById("rotColor1").value),
          hexToRgb(document.getElementById("rotColor2").value),
        ],
        plane_colors: [
          hexToRgb(document.getElementById("planeColor1").value),
          hexToRgb(document.getElementById("planeColor2").value),
        ],
        rain_intensity: parseFloat(document.getElementById("rainIntensity").value || 0.10),
        rain_color: hexToRgb(document.getElementById("rainColor").value),
        pulse_speed: parseFloat(document.getElementById("pulseSpeed").value || 0.05),
        snake_color: hexToRgb(document.getElementById("snakeColor").value),
        food_color: hexToRgb(document.getElementById("foodColor").value),
        normal: [
          parseFloat(document.getElementById("normX").value || 1.0),
          parseFloat(document.getElementById("normY").value || 0.0),
          parseFloat(document.getElementById("normZ").value || 0.0),
        ],
        twinkle_density: parseFloat(document.getElementById("twinkleDensity").value || 0.08),
        twinkle_base: hexToRgb(document.getElementById("twinkleBase").value),
        twinkle_sparkle: hexToRgb(document.getElementById("twinkleSparkle").value),
        helix_speed_deg: parseFloat(document.getElementById("helixSpeed").value || 4.0),
        helix_turns: parseFloat(document.getElementById("helixTurns").value || 3.0),
        helix_colors: [
          hexToRgb(document.getElementById("helixColor1").value),
          hexToRgb(document.getElementById("helixColor2").value),
        ],
        aurora_speed: parseFloat(document.getElementById("auroraSpeed").value || 0.08),
        fw_random: document.getElementById("fwRandom").checked,
        fw_color: hexToRgb(document.getElementById("fwColor").value),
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

    document.querySelectorAll(".mode-opt input").forEach((inp) => {
      inp.addEventListener("change", () => setMode(activeMode));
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
      } catch (_err) {
      } finally {
        const isIdle = activeMode === "off";
        setTimeout(pollState, isIdle ? 1500 : 120);
      }
    }

    async function loadSchedule() {
      try {
        const res = await fetch("/api/schedule");
        if (!res.ok) return;
        const sc = await res.json();
        document.getElementById("schedEnabled").checked = !!sc.enabled;
        document.getElementById("schedStart").value = sc.start_time || "18:00";
        document.getElementById("schedEnd").value = sc.end_time || "21:00";
        document.getElementById("schedMode").value = sc.mode || "rotating";
        document.getElementById("schedStatus").textContent = sc.enabled
          ? `Active: ${sc.start_time} - ${sc.end_time} (${sc.mode})`
          : "Timer disabled";
      } catch (_err) {}
    }

    document.getElementById("saveSchedBtn").addEventListener("click", async () => {
      const payload = {
        enabled: document.getElementById("schedEnabled").checked,
        start_time: document.getElementById("schedStart").value || "18:00",
        end_time: document.getElementById("schedEnd").value || "21:00",
        mode: document.getElementById("schedMode").value || "rotating",
      };
      const res = await fetch("/api/schedule", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (res.ok) {
        await loadSchedule();
        await pollState();
      }
    });

    updateActiveButtons();
    draw3D();
    loadSchedule();
    pollState();
  </script>
</body>
</html>
"""


class TreeController:
    def __init__(
        self,
        lights_pos,
        light_control: Lights.Lights,
        initial_mode="rotating",
        schedule_path: Path = None,
    ):
        self.lights_pos = lights_pos
        self.light_control = light_control
        self.lock = threading.Lock()
        self.wake_event = threading.Event()
        self.update_time = 0.1
        self.mode = initial_mode
        self.algo = None
        self.schedule_path = Path(schedule_path) if schedule_path else None
        self.schedule = {
            "enabled": False,
            "start_time": "18:00",
            "end_time": "21:00",
            "mode": "rotating",
        }
        self._last_in_window = None
        self._load_schedule()
        if self.schedule["enabled"]:
            in_win = self._is_in_window()
            self._last_in_window = in_win
            self.set_mode(self.schedule["mode"] if in_win else "off")
        else:
            self.set_mode(initial_mode)

    def _load_schedule(self):
        if self.schedule_path and self.schedule_path.exists():
            try:
                data = json.loads(self.schedule_path.read_text(encoding="utf-8"))
                self.schedule.update(data)
            except Exception:
                pass

    def _save_schedule(self):
        if self.schedule_path:
            self.schedule_path.write_text(
                json.dumps(self.schedule, indent=2), encoding="utf-8"
            )

    @staticmethod
    def _parse_hhmm(hhmm: str):
        h, m = hhmm.split(":")
        return int(h) * 60 + int(m)

    def _is_in_window(self, now_dt=None):
        now_dt = now_dt or datetime.now()
        now_min = now_dt.hour * 60 + now_dt.minute
        start_min = self._parse_hhmm(self.schedule["start_time"])
        end_min = self._parse_hhmm(self.schedule["end_time"])
        if start_min <= end_min:
            return start_min <= now_min < end_min
        return now_min >= start_min or now_min < end_min

    def set_schedule(self, enabled: bool, start_time: str, end_time: str, mode: str):
        self.schedule = {
            "enabled": bool(enabled),
            "start_time": start_time,
            "end_time": end_time,
            "mode": mode,
        }
        self._save_schedule()
        if self.schedule["enabled"]:
            in_win = self._is_in_window()
            self._last_in_window = in_win
            self.set_mode(self.schedule["mode"] if in_win else "off")
        else:
            self._last_in_window = None

    def check_schedule(self):
        if not self.schedule["enabled"]:
            return
        in_win = self._is_in_window()
        if in_win != self._last_in_window:
            self._last_in_window = in_win
            self.set_mode(self.schedule["mode"] if in_win else "off")

    def _build_algo(self, mode, params):
        if mode in ("off", "solid"):
            return None
        if mode == "plane":
            colors = params.get("plane_colors", [(127, 0, 255), (255, 255, 0)])
            return RotatingPlane(
                self.lights_pos, self.light_control, color_1=colors[0], color_2=colors[1]
            )
        if mode == "rain":
            return Raindrops(
                self.lights_pos,
                self.light_control,
                intensity=params.get("rain_intensity", 0.10),
                color=params.get("rain_color", (100, 100, 255)),
            )
        if mode == "pulses":
            return Pulses(
                self.lights_pos,
                self.light_control,
                position_based_center=False,
                step_length=params.get("pulse_speed", 0.05),
            )
        if mode == "fire":
            dir_path = os.path.dirname(os.path.realpath(__file__))
            return GifVisualizer(
                self.lights_pos,
                self.light_control,
                f"{dir_path}/Animations/Animated_fire_by_nevit.gif",
                [1.0, 0.5, 0.5],
            )
        if mode == "snake":
            return Snake(
                self.lights_pos,
                self.light_control,
                snake_color=params.get("snake_color", (255, 255, 255)),
                food_color=params.get("food_color", (255, 0, 0)),
            )
        if mode == "normal":
            normal = params.get("normal", [1.0, 0.0, 0.0])
            return PlaneNormal(self.lights_pos, self.light_control, normal)
        if mode == "rotating":
            speed = params.get("speed_deg", 2.0)
            colors = params.get("rot_colors")
            return RotatingTree(self.lights_pos, self.light_control, [speed], colors=colors)
        if mode == "twinkle":
            return Twinkle(
                self.lights_pos,
                self.light_control,
                density=params.get("twinkle_density", 0.08),
                base_color=params.get("twinkle_base", (25, 12, 3)),
                sparkle_color=params.get("twinkle_sparkle", (255, 220, 140)),
            )
        if mode == "helix":
            speed = params.get("helix_speed_deg", 4.0)
            colors = params.get("helix_colors", [(255, 20, 20), (255, 240, 220)])
            return Helix(
                self.lights_pos,
                self.light_control,
                [speed],
                turns=params.get("helix_turns", 3.0),
                color_1=colors[0],
                color_2=colors[1],
            )
        if mode == "aurora":
            return Aurora(
                self.lights_pos,
                self.light_control,
                speed=params.get("aurora_speed", 0.08),
            )
        if mode == "fireworks":
            return Fireworks(
                self.lights_pos,
                self.light_control,
                random_color=params.get("fw_random", True),
                burst_color=params.get("fw_color", (255, 180, 50)),
            )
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
        self.wake_event.set()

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
        last_sched_check = 0.0
        while not stop_event.is_set():
            now_mono = time.monotonic()
            if now_mono - last_sched_check >= 5.0:
                last_sched_check = now_mono
                self.check_schedule()

            start_time = time.perf_counter()
            with self.lock:
                algo = self.algo
                if algo is not None:
                    algo.step()
                    self.light_control.update()
                delay = self.update_time

            if algo is None:
                # Idle in off/solid mode until mode changes, schedule ticks, or server stops
                self.wake_event.wait(timeout=5.0)
                self.wake_event.clear()
                continue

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
            elif self.path == "/api/schedule":
                self._send_json(controller.schedule)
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
                elif self.path == "/api/schedule":
                    controller.set_schedule(
                        enabled=bool(body.get("enabled", False)),
                        start_time=str(body.get("start_time", "18:00")),
                        end_time=str(body.get("end_time", "21:00")),
                        mode=str(body.get("mode", "rotating")),
                    )
                    self._send_json(controller.schedule)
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
    controller = TreeController(
        lights_pos,
        light_control,
        initial_mode=args.mode,
        schedule_path=args.data_dir / "schedule.json",
    )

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
        controller.wake_event.set()
        server.shutdown()
        server.server_close()
        light_control.close()


if __name__ == "__main__":
    main()
