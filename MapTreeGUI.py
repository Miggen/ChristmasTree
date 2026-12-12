import argparse
import http.server
import json
import math
import shutil
import socketserver
import threading
import time
from pathlib import Path
from urllib.parse import unquote

import cv2
import yaml

import BundleAdjustment
from Camera import Camera
import ExtractSamples
import Lights


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>ChristmasTree SLAM &amp; Mapping</title>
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
    .tabs { display: flex; gap: 8px; }
    .tab-btn {
      background: #2a2a2a;
      color: #ccc;
      border: 1px solid #444;
      border-radius: 6px;
      padding: 6px 14px;
      cursor: pointer;
      font-size: 14px;
    }
    .tab-btn.active {
      background: #0a84ff;
      color: #fff;
      border-color: #0a84ff;
    }
    main {
      flex: 1;
      overflow: hidden;
      display: flex;
    }
    .tab-panel {
      display: none;
      width: 100%;
      height: 100%;
    }
    .tab-panel.active { display: flex; }

    /* Capture Tab */
    .capture-layout {
      display: flex;
      width: 100%;
      height: 100%;
    }
    .viewer-wrap {
      flex: 1;
      display: flex;
      align-items: center;
      justify-content: center;
      background: #000;
      overflow: hidden;
    }
    .viewer-wrap img {
      max-width: 100%;
      max-height: calc(100vh - 54px);
      object-fit: contain;
      display: block;
    }
    .sidebar {
      width: 330px;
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
    label {
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 13px;
      color: #ccc;
      gap: 8px;
    }
    input[type="number"] {
      width: 100px;
      background: #141414;
      color: #fff;
      border: 1px solid #444;
      border-radius: 4px;
      padding: 5px 8px;
      font-size: 13px;
    }
    button.primary {
      background: #0a84ff;
      color: #fff;
      border: none;
      border-radius: 6px;
      padding: 9px 14px;
      font-size: 14px;
      font-weight: 600;
      cursor: pointer;
    }
    button.primary:hover { background: #0070e0; }
    button.primary:disabled { background: #444; cursor: not-allowed; }
    button.secondary {
      background: #2e2e2e;
      color: #eee;
      border: 1px solid #444;
      border-radius: 6px;
      padding: 6px 10px;
      font-size: 13px;
      cursor: pointer;
    }
    button.secondary:hover { background: #3b3b3b; }
    button.danger {
      background: #8b1e1e;
      color: #fff;
      border: 1px solid #a82828;
      border-radius: 4px;
      padding: 4px 8px;
      font-size: 12px;
      cursor: pointer;
    }
    button.danger:hover { background: #b02525; }
    .muted { font-size: 12px; color: #999; }
    .status-box {
      font-size: 13px;
      padding: 8px 10px;
      border-radius: 6px;
      background: #181818;
      border: 1px solid #333;
      min-height: 38px;
    }
    .status-ok { border-color: #2e7d32; color: #81c784; }
    .status-warn { border-color: #c62828; color: #ef9a9a; }
    .progress-bar {
      width: 100%;
      height: 8px;
      background: #141414;
      border-radius: 4px;
      overflow: hidden;
      border: 1px solid #333;
    }
    .progress-fill {
      height: 100%;
      width: 0%;
      background: #0a84ff;
      transition: width 0.2s ease;
    }

    /* Optimize Tab */
    .optimize-layout {
      display: grid;
      grid-template-columns: 1fr 1.25fr;
      width: 100%;
      height: 100%;
      overflow: hidden;
    }
    .samples-pane, .results-pane {
      padding: 16px;
      overflow-y: auto;
      display: flex;
      flex-direction: column;
      gap: 12px;
    }
    .results-pane {
      border-left: 1px solid #333;
      background: #161616;
    }
    .toolbar {
      display: flex;
      gap: 8px;
      align-items: center;
      flex-wrap: wrap;
    }
    .sample-list {
      display: flex;
      flex-direction: column;
      gap: 8px;
    }
    .sample-row {
      display: flex;
      align-items: center;
      gap: 10px;
      background: #1d1d1d;
      border: 1px solid #333;
      border-radius: 6px;
      padding: 8px 10px;
    }
    .sample-row img {
      width: 96px;
      height: 54px;
      object-fit: cover;
      border-radius: 4px;
      background: #000;
    }
    .sample-meta {
      flex: 1;
      display: flex;
      flex-direction: column;
      gap: 2px;
      font-size: 13px;
    }
    .scores-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 8px;
      font-size: 13px;
    }
    .score-item {
      background: #181818;
      border: 1px solid #2e2e2e;
      border-radius: 6px;
      padding: 8px;
    }
    .score-item .k { font-size: 11px; color: #999; }
    .score-item .v { font-size: 15px; font-weight: 600; color: #fff; margin-top: 2px; }
    .canvas-wrap {
      position: relative;
      width: 100%;
      height: 400px;
      background: #0b0d12;
      border: 1px solid #333;
      border-radius: 8px;
      overflow: hidden;
    }
    canvas#tree3d {
      width: 100%;
      height: 100%;
      display: block;
      cursor: grab;
      touch-action: none;
    }
    canvas#tree3d:active { cursor: grabbing; }
    @media (max-width: 820px) {
      body { height: auto; min-height: 100vh; }
      header { flex-wrap: wrap; gap: 8px; padding: 10px 14px; }
      main { overflow: visible; }
      .capture-layout { flex-direction: column; height: auto; }
      .viewer-wrap { height: 38vh; min-height: 220px; flex: none; }
      .viewer-wrap img { max-height: 100%; }
      .sidebar {
        width: 100%;
        border-left: none;
        border-top: 1px solid #333;
        overflow-y: visible;
      }
      .optimize-layout { grid-template-columns: 1fr; height: auto; overflow: visible; }
      .samples-pane, .results-pane { overflow-y: visible; }
      .results-pane { border-left: none; border-top: 1px solid #333; }
      .canvas-wrap { height: 320px; }
      button.primary, button.secondary, .tab-btn { min-height: 40px; }
      input[type="number"] { font-size: 16px; min-height: 36px; }
    }
  </style>
</head>
<body>
  <header>
    <div><strong>Tree Mapping &amp; SLAM</strong> <span class="muted" id="dataDirLabel"></span></div>
    <div class="tabs">
      <button class="tab-btn active" data-tab="capture">1. Capture Viewpoints</button>
      <button class="tab-btn" data-tab="optimize">2. Select &amp; Optimize</button>
    </div>
  </header>

  <main>
    <!-- CAPTURE TAB -->
    <section id="tab-capture" class="tab-panel active">
      <div class="capture-layout">
        <div class="viewer-wrap">
          <img id="stream" src="/stream.mjpg" alt="Camera Stream" />
        </div>
        <aside class="sidebar">
          <div class="card">
            <h3>Aiming Lights</h3>
            <div style="display:flex; gap:8px; flex-wrap:wrap;">
              <button id="lightsOnBtn" class="secondary" type="button">Lights On</button>
              <button id="lightsUnsolvedBtn" class="secondary" type="button">Light Unsolved</button>
              <button id="lightsOffBtn" class="secondary" type="button">Lights Off</button>
            </div>
            <div id="aimStatus" class="muted">Turn lights on to position the camera so the tree is in frame.</div>
          </div>

          <div class="card">
            <h3>Capture Sequence</h3>
            <label>Num Lights
              <input id="numLightsInput" type="number" min="2" max="2000" value="__NUM_LIGHTS__" />
            </label>
            <label>Settle Delay (s)
              <input id="delayInput" type="number" min="0.1" max="5" step="0.1" value="0.5" />
            </label>
            <button id="captureSeqBtn" class="primary" type="button">Capture Sequence</button>
            <div class="progress-bar"><div id="captureProgress" class="progress-fill"></div></div>
            <div id="captureStatus" class="status-box muted">Point the camera at the tree and click Capture Sequence.</div>
          </div>
        </aside>
      </div>
    </section>

    <!-- OPTIMIZE TAB -->
    <section id="tab-optimize" class="tab-panel">
      <div class="optimize-layout">
        <div class="samples-pane">
          <div class="toolbar">
            <button id="refreshSamplesBtn" class="secondary" type="button">Refresh</button>
            <button id="selectAllBtn" class="secondary" type="button">Select All</button>
            <button id="deselectAllBtn" class="secondary" type="button">Deselect All</button>
            <span id="sampleCountLabel" class="muted"></span>
          </div>
          <div id="sampleList" class="sample-list"></div>
        </div>

        <div class="results-pane">
          <div class="toolbar">
            <label>LED Spacing (m)
              <input id="ledSpacingInput" type="number" min="0.01" max="1.0" step="0.01" value="0.10" style="width:76px;" />
            </label>
            <button id="solveBtn" class="primary" type="button">Solve SLAM</button>
            <button id="saveSolutionBtn" class="primary" type="button" disabled>Save Solution</button>
          </div>
          <div class="progress-bar"><div id="solveProgress" class="progress-fill"></div></div>
          <div id="solveStatus" class="status-box muted">Select viewpoints and click Solve SLAM.</div>

          <div id="scoresCard" class="card" style="display:none;">
            <h3>Optimization Scores</h3>
            <div id="scoresGrid" class="scores-grid"></div>
            <div id="unsolvedWarn" class="status-box status-warn" style="display:none;"></div>
          </div>

          <div id="renderCard" class="card" style="display:none;">
            <div style="display:flex; justify-content:space-between; align-items:center;">
              <h3>3D Tree Reconstruction</h3>
              <div style="display:flex; gap:6px;">
                <button id="toggleWireBtn" class="secondary" type="button">Wire: ON</button>
                <button id="toggleCamsBtn" class="secondary" type="button">Cameras: ON</button>
                <button id="toggleAxesBtn" class="secondary" type="button">Axes: ON</button>
                <button id="resetViewBtn" class="secondary" type="button">Reset</button>
              </div>
            </div>
            <div class="canvas-wrap">
              <canvas id="tree3d"></canvas>
            </div>
            <div class="muted">Drag to rotate, scroll to zoom.</div>
          </div>
        </div>
      </div>
    </section>
  </main>

  <script>
    let samplesData = [];
    let selectedSamples = new Set();
    let solvedData = null;
    let showWire = true;
    let showCameras = true;
    let showAxes = true;

    // Tabs
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
        document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
        btn.classList.add("active");
        document.getElementById("tab-" + btn.dataset.tab).classList.add("active");
        if (btn.dataset.tab === "optimize") {
          loadSamples();
        }
      });
    });

    // Aiming lights
    document.getElementById("lightsOnBtn").addEventListener("click", async () => {
      await fetch("/api/lights", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ on: true, num_lights: parseInt(document.getElementById("numLightsInput").value, 10) }),
      });
      document.getElementById("aimStatus").textContent = "All lights on for aiming.";
    });
    document.getElementById("lightsUnsolvedBtn").addEventListener("click", async () => {
      const res = await fetch("/api/lights_unsolved", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          sample_names: Array.from(selectedSamples),
          num_lights: parseInt(document.getElementById("numLightsInput").value, 10),
        }),
      });
      const data = await res.json();
      document.getElementById("aimStatus").textContent = res.ok
        ? `Lit ${data.count} unsolved lights (need >= 2 viewpoints).`
        : (data.error || "Failed to light unsolved LEDs.");
    });
    document.getElementById("lightsOffBtn").addEventListener("click", async () => {
      await fetch("/api/lights", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ on: false }),
      });
      document.getElementById("aimStatus").textContent = "Lights off.";
    });

    // Capture sequence with polling
    let pollTimer = null;
    async function pollCaptureStatus() {
      const res = await fetch("/api/capture_status");
      const st = await res.json();
      const bar = document.getElementById("captureProgress");
      const box = document.getElementById("captureStatus");
      const btn = document.getElementById("captureSeqBtn");

      const pct = st.total > 0 ? Math.round((st.step / st.total) * 100) : 0;
      bar.style.width = pct + "%";

      if (st.running) {
        btn.disabled = true;
        box.className = "status-box muted";
        box.textContent = st.message;
      } else {
        btn.disabled = false;
        if (pollTimer) {
          clearInterval(pollTimer);
          pollTimer = null;
        }
        if (st.error) {
          box.className = "status-box status-warn";
          box.textContent = st.error;
        } else if (st.message) {
          box.className = "status-box status-ok";
          box.textContent = st.message;
          if (st.sample_name) selectedSamples.add(st.sample_name);
          loadSamples(true);
        }
      }
    }

    document.getElementById("captureSeqBtn").addEventListener("click", async () => {
      const btn = document.getElementById("captureSeqBtn");
      btn.disabled = true;
      const payload = {
        num_lights: parseInt(document.getElementById("numLightsInput").value, 10),
        delay: parseFloat(document.getElementById("delayInput").value),
      };
      const res = await fetch("/api/capture_sequence", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) {
        document.getElementById("captureStatus").className = "status-box status-warn";
        document.getElementById("captureStatus").textContent = data.error || "Failed to start capture";
        btn.disabled = false;
        return;
      }
      pollCaptureStatus();
      pollTimer = setInterval(pollCaptureStatus, 400);
    });

    // Samples list
    async function loadSamples(preserve = true) {
      const res = await fetch("/api/samples");
      const data = await res.json();
      document.getElementById("dataDirLabel").textContent = `(${data.data_dir})`;
      samplesData = data.samples;

      const nextSel = new Set();
      for (const s of samplesData) {
        if (preserve && selectedSamples.has(s.name)) nextSel.add(s.name);
        else if (!preserve || selectedSamples.size === 0) nextSel.add(s.name);
      }
      selectedSamples = nextSel;
      renderSampleList();
    }

    function renderSampleList() {
      const list = document.getElementById("sampleList");
      document.getElementById("sampleCountLabel").textContent =
        `${selectedSamples.size} / ${samplesData.length} selected`;

      if (samplesData.length === 0) {
        list.innerHTML = `<div class="muted">No viewpoints captured yet.</div>`;
        return;
      }

      list.innerHTML = "";
      for (const s of samplesData) {
        const row = document.createElement("div");
        row.className = "sample-row";

        const cb = document.createElement("input");
        cb.type = "checkbox";
        cb.checked = selectedSamples.has(s.name);
        cb.addEventListener("change", () => {
          if (cb.checked) selectedSamples.add(s.name);
          else selectedSamples.delete(s.name);
          document.getElementById("sampleCountLabel").textContent =
            `${selectedSamples.size} / ${samplesData.length} selected`;
        });

        const thumb = document.createElement("img");
        thumb.src = `/api/sample_image/${encodeURIComponent(s.name)}?t=${s.mtime}`;

        const meta = document.createElement("div");
        meta.className = "sample-meta";
        const detStr = s.extracted_count !== null
          ? `${s.extracted_count} light spots extracted`
          : `${s.image_count} raw images`;
        meta.innerHTML =
          `<strong>${s.name}</strong>` +
          `<span class="muted">${detStr}</span>`;

        const delBtn = document.createElement("button");
        delBtn.className = "danger";
        delBtn.textContent = "Delete";
        delBtn.addEventListener("click", async () => {
          await fetch(`/api/samples/${encodeURIComponent(s.name)}`, { method: "DELETE" });
          selectedSamples.delete(s.name);
          await loadSamples(true);
        });

        row.appendChild(cb);
        row.appendChild(thumb);
        row.appendChild(meta);
        row.appendChild(delBtn);
        list.appendChild(row);
      }
    }

    document.getElementById("refreshSamplesBtn").addEventListener("click", () => loadSamples(true));
    document.getElementById("selectAllBtn").addEventListener("click", () => {
      samplesData.forEach((s) => selectedSamples.add(s.name));
      renderSampleList();
    });
    document.getElementById("deselectAllBtn").addEventListener("click", () => {
      selectedSamples.clear();
      renderSampleList();
    });

    // Solve SLAM with polling
    let solvePollTimer = null;
    async function pollSolveStatus() {
      const res = await fetch("/api/solve_status");
      const st = await res.json();
      const bar = document.getElementById("solveProgress");
      const status = document.getElementById("solveStatus");
      const solveBtn = document.getElementById("solveBtn");
      const saveBtn = document.getElementById("saveSolutionBtn");

      const pct = st.total > 0 ? Math.round((st.step / st.total) * 100) : 0;
      bar.style.width = pct + "%";

      if (st.running) {
        solveBtn.disabled = true;
        status.className = "status-box muted";
        status.textContent = st.message;
      } else {
        solveBtn.disabled = false;
        if (solvePollTimer) {
          clearInterval(solvePollTimer);
          solvePollTimer = null;
        }
        if (st.error) {
          status.className = "status-box status-warn";
          status.textContent = st.error;
        } else if (st.result) {
          const data = st.result;
          solvedData = data;
          saveBtn.disabled = false;
          status.className = "status-box status-ok";
          status.textContent = `Solved in ${data.scores.elapsed_sec}s (${data.scores.message})`;

          renderScores(data.scores);
          document.getElementById("renderCard").style.display = "flex";
          resizeCanvas();
          draw3D();
          loadSamples(true);
        }
      }
    }

    document.getElementById("solveBtn").addEventListener("click", async () => {
      const solveBtn = document.getElementById("solveBtn");
      const saveBtn = document.getElementById("saveSolutionBtn");
      const status = document.getElementById("solveStatus");
      solveBtn.disabled = true;
      saveBtn.disabled = true;
      document.getElementById("solveProgress").style.width = "0%";
      status.className = "status-box muted";
      status.textContent = "Starting optimization...";
      const res = await fetch("/api/solve", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          sample_names: Array.from(selectedSamples),
          num_lights: parseInt(document.getElementById("numLightsInput").value, 10),
          led_spacing: parseFloat(document.getElementById("ledSpacingInput").value || 0.10),
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        status.className = "status-box status-warn";
        status.textContent = data.error || "Failed to start optimization";
        solveBtn.disabled = false;
        return;
      }
      pollSolveStatus();
      solvePollTimer = setInterval(pollSolveStatus, 250);
    });

    document.getElementById("saveSolutionBtn").addEventListener("click", async () => {
      const status = document.getElementById("solveStatus");
      try {
        const res = await fetch("/api/save_solution", { method: "POST" });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "Save failed");
        status.className = "status-box status-ok";
        status.textContent = `Saved solution to ${data.path}`;
      } catch (err) {
        status.className = "status-box status-warn";
        status.textContent = err.message;
      }
    });

    function renderScores(sc) {
      const card = document.getElementById("scoresCard");
      const grid = document.getElementById("scoresGrid");
      card.style.display = "flex";
      const items = [
        ["RMS Reproj Error", `${sc.rms_reproj_px.toFixed(2)} px`],
        ["Mean / Max Error", `${sc.mean_reproj_px.toFixed(2)} / ${sc.max_reproj_px.toFixed(2)} px`],
        ["Cost (Init -> Final)", `${sc.initial_cost.toFixed(3)} -> ${sc.final_cost.toFixed(3)}`],
        ["Observed Lights", `${sc.observed_lights} / ${sc.total_lights}`],
        ["Cameras / Obs", `${sc.n_cameras} / ${sc.n_observations}`],
        ["Iterations / Time", `${sc.nfev} evals / ${sc.elapsed_sec} s`],
      ];
      grid.innerHTML = items
        .map(([k, v]) => `<div class="score-item"><div class="k">${k}</div><div class="v">${v}</div></div>`)
        .join("");

      const warn = document.getElementById("unsolvedWarn");
      const unsolved = sc.unsolved_lights || [];
      if (unsolved.length > 0) {
        warn.style.display = "block";
        warn.textContent = `Warning: ${unsolved.length} lights had < 2 viewpoints and were interpolated along the wire. Use "Light Unsolved" in Capture Viewpoints to aim at them.`;
      } else {
        warn.style.display = "none";
      }
    }

    // Interactive 3D Canvas Renderer
    const canvas = document.getElementById("tree3d");
    const ctx = canvas.getContext("2d");
    let camYaw = 0.6;
    let camPitch = 0.35;
    let camZoom = 180;
    let dragging = false;
    let lastX = 0;
    let lastY = 0;

    function resizeCanvas() {
      const rect = canvas.parentElement.getBoundingClientRect();
      canvas.width = Math.max(300, rect.width);
      canvas.height = Math.max(300, rect.height);
    }
    window.addEventListener("resize", () => {
      if (solvedData) {
        resizeCanvas();
        draw3D();
      }
    });

    canvas.addEventListener("mousedown", (e) => {
      dragging = true;
      lastX = e.clientX;
      lastY = e.clientY;
    });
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
      camZoom = Math.max(30, Math.min(1200, camZoom * (e.deltaY > 0 ? 0.9 : 1.1)));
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
          camZoom = Math.max(30, Math.min(1200, camZoom * (dist / pinchDist)));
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
    document.getElementById("toggleCamsBtn").addEventListener("click", (e) => {
      showCameras = !showCameras;
      e.target.textContent = `Cameras: ${showCameras ? "ON" : "OFF"}`;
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
      camZoom = 180;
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
      if (!solvedData) return;
      const pts = solvedData.points;
      const cams = solvedData.cameras || [];
      ctx.clearRect(0, 0, canvas.width, canvas.height);

      // Compute centroid of points
      let cx = 0, cy = 0, cz = 0;
      for (const p of pts) { cx += p[0]; cy += p[1]; cz += p[2]; }
      const n = Math.max(1, pts.length);
      const center = [cx / n, cy / n, cz / n];

      // Draw coordinate axes at origin
      if (showAxes) {
        const axisLen = 0.5;
        const axes = [
          { end: [axisLen, 0, 0], color: "#ff453a", label: "X" },
          { end: [0, axisLen, 0], color: "#32d74b", label: "Y" },
          { end: [0, 0, axisLen], color: "#0a84ff", label: "Z" },
        ];
        const origin2d = project3D([0, 0, 0], center);
        for (const ax of axes) {
          const end2d = project3D(ax.end, center);
          ctx.strokeStyle = ax.color;
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.moveTo(origin2d.sx, origin2d.sy);
          ctx.lineTo(end2d.sx, end2d.sy);
          ctx.stroke();

          ctx.fillStyle = ax.color;
          ctx.font = "bold 12px sans-serif";
          ctx.fillText(ax.label, end2d.sx + 4, end2d.sy - 4);
        }
      }

      // Draw wire connecting consecutive lights
      if (showWire && pts.length > 1) {
        ctx.strokeStyle = "rgba(120, 170, 255, 0.28)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        for (let i = 0; i < pts.length; i++) {
          const pr = project3D(pts[i], center);
          if (i === 0) ctx.moveTo(pr.sx, pr.sy);
          else ctx.lineTo(pr.sx, pr.sy);
        }
        ctx.stroke();
      }

      // Draw lights depth-sorted
      const projectedPts = pts.map((p, i) => ({ ...project3D(p, center), i }));
      projectedPts.sort((a, b) => b.depth - a.depth);
      for (const pt of projectedPts) {
        const hue = Math.round((pt.i / Math.max(1, pts.length - 1)) * 280);
        ctx.fillStyle = `hsl(${hue}, 90%, 60%)`;
        ctx.beginPath();
        ctx.arc(pt.sx, pt.sy, 3.5, 0, Math.PI * 2);
        ctx.fill();
      }

      // Draw cameras
      if (showCameras) {
        for (const c of cams) {
          const p0 = project3D(c.position, center);
          const tip = [
            c.position[0] + c.direction[0] * 0.5,
            c.position[1] + c.direction[1] * 0.5,
            c.position[2] + c.direction[2] * 0.5,
          ];
          const p1 = project3D(tip, center);
          ctx.strokeStyle = "#ff5252";
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.moveTo(p0.sx, p0.sy);
          ctx.lineTo(p1.sx, p1.sy);
          ctx.stroke();

          ctx.fillStyle = "#ff5252";
          ctx.beginPath();
          ctx.arc(p0.sx, p0.sy, 4.5, 0, Math.PI * 2);
          ctx.fill();

          ctx.fillStyle = "#ffb4b4";
          ctx.font = "11px sans-serif";
          ctx.fillText(c.name, p0.sx + 6, p0.sy - 6);
        }
      }
    }

    loadSamples(false);
  </script>
</body>
</html>
"""


class FrameBuffer:
    def __init__(self):
        self.raw_frame = None
        self.jpeg_bytes = None
        self.lock = threading.Lock()
        self.condition = threading.Condition()

    def update(self, frame_bgr, jpeg_bytes):
        with self.lock:
            self.raw_frame = frame_bgr
        with self.condition:
            self.jpeg_bytes = jpeg_bytes
            self.condition.notify_all()

    def get_jpeg(self):
        with self.condition:
            self.condition.wait()
            return self.jpeg_bytes

    def get_latest_bgr(self):
        with self.lock:
            if self.raw_frame is None:
                return None
            return self.raw_frame.copy()


class MapTreeState:
    def __init__(
        self,
        data_dir: Path,
        camera: Camera,
        lights: Lights.Lights,
        frame_buffer: FrameBuffer,
        default_num_lights: int,
    ):
        self.data_dir = Path(data_dir)
        self.raw_samples_dir = self.data_dir / "Raw_Samples"
        self.raw_samples_dir.mkdir(parents=True, exist_ok=True)
        self.camera = camera
        self.lights = lights
        self.frame_buffer = frame_buffer
        self.default_num_lights = default_num_lights
        self.lock = threading.Lock()
        self.last_solution = None
        self.capture_status = {
            "running": False,
            "step": 0,
            "total": 0,
            "message": "",
            "error": None,
            "sample_name": None,
        }
        self.solve_status = {
            "running": False,
            "step": 0,
            "total": 0,
            "message": "",
            "error": None,
            "result": None,
        }

    def start_solve(self, sample_names, num_lights: int, led_spacing: float):
        with self.lock:
            if self.solve_status["running"]:
                raise RuntimeError("Optimization is already running.")
            total_steps = len(sample_names) + 2
            self.solve_status = {
                "running": True,
                "step": 0,
                "total": total_steps,
                "message": "Starting extraction...",
                "error": None,
                "result": None,
            }

        thread = threading.Thread(
            target=self._run_solve,
            args=(list(sample_names), num_lights, led_spacing),
            daemon=True,
        )
        thread.start()

    def _run_solve(self, sample_names, num_lights: int, led_spacing: float):
        try:
            step = 0
            for idx, name in enumerate(sample_names):
                self.solve_status.update(
                    {
                        "step": step,
                        "message": f"Extracting {name} ({idx + 1}/{len(sample_names)})...",
                    }
                )
                sdir = (self.raw_samples_dir / name).resolve()
                if sdir.parent == self.raw_samples_dir.resolve() and sdir.is_dir():
                    ExtractSamples.extract_sample_dir(sdir, num_lights=num_lights)
                step += 1

            self.solve_status.update(
                {"step": step, "message": "Initializing SfM & running Bundle Adjustment..."}
            )
            result = BundleAdjustment.run_bundle_adjustment(
                self.data_dir,
                sample_names=set(sample_names),
                num_lights=num_lights,
                led_spacing=led_spacing,
            )
            with self.lock:
                self.last_solution = result

            self.solve_status.update(
                {
                    "running": False,
                    "step": self.solve_status["total"],
                    "message": f"Solved in {result['scores']['elapsed_sec']}s",
                    "result": {
                        "scores": result["scores"],
                        "points": result["rotated_points"].tolist(),
                        "cameras": result["cameras"],
                    },
                }
            )
        except Exception as e:
            self.solve_status.update(
                {
                    "running": False,
                    "error": f"Optimization failed: {e}",
                }
            )

    def set_aiming_lights(self, on: bool, num_lights: int):
        with self.lock:
            if on:
                limit = min(num_lights, self.lights.num_lights)
                for i in range(limit):
                    self.lights.set(i, 60, 40, 20)
                for i in range(limit, self.lights.num_lights):
                    self.lights.set(i, 0, 0, 0)
                self.lights.update()
            else:
                self.lights.set_all(0, 0, 0)

    def light_unsolved(self, sample_names, num_lights: int):
        from collections import Counter

        with self.lock:
            names = set(sample_names) if sample_names else None
            data = ExtractSamples.load_data(self.raw_samples_dir, sample_names=names)
            counts = Counter()
            for _name, (_pose, frame_samples) in data.items():
                seen_in_cam = set()
                for s in frame_samples:
                    ids = s.index()
                    if len(ids) == 1 and 0 <= ids[0] < num_lights:
                        seen_in_cam.add(ids[0])
                for lid in seen_in_cam:
                    counts[lid] += 1
            unsolved = [i for i in range(num_lights) if counts[i] < 2]

            self.lights.set_all(0, 0, 0, update=False)
            for idx in unsolved:
                if 0 <= idx < self.lights.num_lights:
                    self.lights.set(idx, 255, 220, 150)
            self.lights.update()
            return unsolved

    def _next_sample_dir(self):
        sample_number = 0
        for folder in self.raw_samples_dir.iterdir():
            if folder.is_dir() and folder.name.startswith("Sample_"):
                try:
                    num = int(folder.name.split("_")[-1])
                    sample_number = max(sample_number, num + 1)
                except ValueError:
                    continue
        sample_dir = self.raw_samples_dir / f"Sample_{sample_number}"
        sample_dir.mkdir(parents=True, exist_ok=True)
        return sample_dir

    def start_capture_sequence(self, num_lights: int, delay: float, x: float, y: float, z: float, yaw: float):
        with self.lock:
            if self.capture_status["running"]:
                raise RuntimeError("A capture sequence is already running.")
            num_bits = math.ceil(math.log(num_lights) / math.log(2))
            total_steps = num_bits * 2 + 3
            self.capture_status = {
                "running": True,
                "step": 0,
                "total": total_steps,
                "message": "Starting capture sequence...",
                "error": None,
                "sample_name": None,
            }

        thread = threading.Thread(
            target=self._run_capture_sequence,
            args=(num_lights, num_bits, delay, x, y, z, yaw),
            daemon=True,
        )
        thread.start()

    def _save_current_frame(self, out_path: Path, delay: float):
        time.sleep(delay)
        frame = self.frame_buffer.get_latest_bgr()
        if frame is None:
            frame = self.camera.get_frame()
        if frame is None:
            raise RuntimeError("Failed to capture frame from camera.")
        cv2.imwrite(str(out_path), frame)

    def _run_capture_sequence(self, num_lights, num_bits, delay, x, y, z, yaw):
        sample_dir = self._next_sample_dir()
        step = 0
        try:
            self.lights.set_all(0, 0, 0)
            self.capture_status.update({"step": step, "message": "Capturing background..."})
            self._save_current_frame(sample_dir / "Sample_background.png", delay)
            step += 1

            limit = min(num_lights, self.lights.num_lights)
            for i in range(limit):
                self.lights.set(i, 255, 255, 255)
            self.lights.update()
            self.capture_status.update({"step": step, "message": "Capturing all lights..."})
            self._save_current_frame(sample_dir / "Sample_all.png", delay)
            step += 1

            for bit in range(num_bits):
                for bit_value in (0, 1):
                    for light_idx in range(limit):
                        if ((light_idx >> bit) & 1) == bit_value:
                            self.lights.set(light_idx, 255, 255, 255)
                        else:
                            self.lights.set(light_idx, 0, 0, 0)
                    self.lights.update()
                    self.capture_status.update(
                        {
                            "step": step,
                            "message": f"Capturing bit {bit + 1}/{num_bits} (val={bit_value})...",
                        }
                    )
                    self._save_current_frame(
                        sample_dir / f"Sample_bit_{bit}_{bit_value}.png", delay
                    )
                    step += 1

            pose = {
                "position": {"x": float(x), "y": float(y), "z": float(z)},
                "orientation": {"roll": 0.0, "pitch": 0.0, "yaw": float(yaw)},
            }
            with open(sample_dir / "camera_position.yaml", "w") as f:
                yaml.dump(pose, f, default_flow_style=False, sort_keys=False)

            self.capture_status.update({"step": step, "message": "Extracting 2D light positions..."})
            extracted_count = ExtractSamples.extract_sample_dir(
                sample_dir, num_lights=num_lights
            )
            self.set_aiming_lights(True, num_lights)

            self.capture_status.update(
                {
                    "running": False,
                    "step": self.capture_status["total"],
                    "message": f"Captured {sample_dir.name}: {extracted_count} lights extracted.",
                    "sample_name": sample_dir.name,
                }
            )
        except Exception as e:
            self.lights.set_all(0, 0, 0)
            self.capture_status.update(
                {
                    "running": False,
                    "error": f"Capture failed: {e}",
                }
            )

    def list_samples(self):
        items = []
        for folder in sorted(self.raw_samples_dir.iterdir()):
            if not folder.is_dir():
                continue
            pose = None
            pose_path = folder / "camera_position.yaml"
            if pose_path.exists():
                with open(pose_path, "r") as f:
                    raw = yaml.safe_load(f) or {}
                    pos = raw.get("position", {})
                    ori = raw.get("orientation", {})
                    pose = {
                        "x": pos.get("x", 0.0),
                        "y": pos.get("y", 0.0),
                        "z": pos.get("z", 0.0),
                        "yaw": ori.get("yaw", 0.0),
                    }
            extracted_count = None
            pkl_path = folder / "sample.pkl"
            if pkl_path.exists():
                try:
                    import pickle

                    with open(pkl_path, "rb") as f:
                        _pos, s_list = pickle.load(f)
                        extracted_count = len(s_list)
                except Exception:
                    pass

            pngs = list(folder.glob("*.png"))
            items.append(
                {
                    "name": folder.name,
                    "pose": pose,
                    "extracted_count": extracted_count,
                    "image_count": len(pngs),
                    "mtime": folder.stat().st_mtime_ns,
                }
            )
        return items


def capture_loop(camera: Camera, frame_buffer: FrameBuffer, jpeg_quality: int, stop_event):
    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality]
    while not stop_event.is_set():
        frame = camera.get_frame(flush=1)
        if frame is None:
            time.sleep(0.05)
            continue
        ok, encoded = cv2.imencode(".jpg", frame, encode_params)
        if ok:
            frame_buffer.update(frame, encoded.tobytes())


def make_handler(state: MapTreeState):
    rendered_html = HTML_PAGE.replace(
        "__NUM_LIGHTS__", str(state.default_num_lights)
    ).encode("utf-8")

    class MapTreeHandler(http.server.BaseHTTPRequestHandler):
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
                        jpeg = state.frame_buffer.get_jpeg()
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
            elif self.path == "/api/capture_status":
                self._send_json(state.capture_status)
            elif self.path == "/api/solve_status":
                self._send_json(state.solve_status)
            elif self.path == "/api/samples":
                self._send_json(
                    {"data_dir": str(state.data_dir), "samples": state.list_samples()}
                )
            elif self.path.startswith("/api/sample_image/"):
                name = unquote(self.path.split("?", 1)[0][len("/api/sample_image/") :])
                folder = (state.raw_samples_dir / name).resolve()
                if folder.parent != state.raw_samples_dir.resolve() or not folder.is_dir():
                    self.send_error(404)
                    return
                candidate = folder / "debug" / "samples.png"
                if not candidate.exists():
                    candidate = folder / "Sample_all.png"
                if not candidate.exists():
                    self.send_error(404)
                    return
                data = candidate.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            else:
                self.send_error(404)

        def do_POST(self):
            try:
                if self.path == "/api/lights":
                    body = self._read_json()
                    on = bool(body.get("on", False))
                    num_lights = int(body.get("num_lights", state.default_num_lights))
                    state.set_aiming_lights(on, num_lights)
                    self._send_json({"ok": True, "on": on})

                elif self.path == "/api/lights_unsolved":
                    body = self._read_json()
                    sample_names = body.get("sample_names", [])
                    num_lights = int(body.get("num_lights", state.default_num_lights))
                    unsolved = state.light_unsolved(sample_names, num_lights)
                    self._send_json({"count": len(unsolved), "unsolved": unsolved})

                elif self.path == "/api/capture_sequence":
                    body = self._read_json()
                    state.start_capture_sequence(
                        num_lights=int(body.get("num_lights", state.default_num_lights)),
                        delay=float(body.get("delay", 0.5)),
                        x=float(body.get("x", -3.0)),
                        y=float(body.get("y", 0.0)),
                        z=float(body.get("z", 0.0)),
                        yaw=float(body.get("yaw", 0.0)),
                    )
                    self._send_json({"started": True})

                elif self.path == "/api/solve":
                    body = self._read_json()
                    sample_names = body.get("sample_names", [])
                    num_lights = int(body.get("num_lights", state.default_num_lights))
                    led_spacing = float(body.get("led_spacing", 0.10))
                    if not sample_names:
                        self._send_json({"error": "No viewpoints selected."}, 400)
                        return

                    state.start_solve(sample_names, num_lights, led_spacing)
                    self._send_json({"started": True})

                elif self.path == "/api/save_solution":
                    import pickle

                    with state.lock:
                        result = state.last_solution
                    if result is None:
                        self._send_json({"error": "Run Solve SLAM before saving."}, 400)
                        return
                    out_path = state.data_dir / "solution.pkl"
                    with open(out_path, "wb") as f:
                        pickle.dump(result["rotated_points"], f, pickle.HIGHEST_PROTOCOL)
                    self._send_json({"path": str(out_path)})

                else:
                    self.send_error(404)
            except Exception as e:
                self._send_json({"error": str(e)}, 500)

        def do_DELETE(self):
            if self.path.startswith("/api/samples/"):
                name = unquote(self.path[len("/api/samples/") :])
                target = (state.raw_samples_dir / name).resolve()
                if target.parent != state.raw_samples_dir.resolve() or not target.is_dir():
                    self._send_json({"error": "Sample not found"}, 404)
                    return
                shutil.rmtree(target)
                self._send_json({"deleted": name})
            else:
                self.send_error(404)

        def log_message(self, format, *args):
            return

    return MapTreeHandler


class ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def main():
    parser = argparse.ArgumentParser(
        description="Web GUI for capturing tree light viewpoints and solving SLAM."
    )
    parser.add_argument("--data-dir", required=True, type=Path, help="Data directory")
    parser.add_argument(
        "--num-lights",
        type=int,
        default=Lights.NUM_LIGHTS,
        help="Default number of lights (e.g. 50 or 500)",
    )
    parser.add_argument("--device", type=int, default=0, help="Camera device index")
    parser.add_argument("--width", type=int, default=1920, help="Capture width")
    parser.add_argument("--height", type=int, default=1080, help="Capture height")
    parser.add_argument("--fps", type=int, default=15, help="Target capture FPS")
    parser.add_argument("--quality", type=int, default=80, help="Stream JPEG quality")
    parser.add_argument("--port", type=int, default=8000, help="HTTP server port")
    parser.add_argument(
        "--no-manual-exposure",
        action="store_true",
        help="Do not lock exposure, white balance, and focus",
    )
    args = parser.parse_args()

    lights = Lights.Lights(num_lights=args.num_lights)
    camera = Camera(
        manual_exposure=not args.no_manual_exposure,
        device_index=args.device,
        width=args.width,
        height=args.height,
        fps=args.fps,
    )
    frame_buffer = FrameBuffer()
    state = MapTreeState(args.data_dir, camera, lights, frame_buffer, args.num_lights)
    stop_event = threading.Event()

    thread = threading.Thread(
        target=capture_loop,
        args=(camera, frame_buffer, args.quality, stop_event),
        daemon=True,
    )
    thread.start()

    server = ThreadedHTTPServer(("0.0.0.0", args.port), make_handler(state))
    print(f"MapTree GUI running at http://0.0.0.0:{args.port}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping MapTree GUI...")
    finally:
        stop_event.set()
        server.shutdown()
        server.server_close()
        camera.release()
        lights.close()


if __name__ == "__main__":
    main()
