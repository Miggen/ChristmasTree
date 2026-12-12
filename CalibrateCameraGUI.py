import argparse
import http.server
import json
import socketserver
import threading
import time
from pathlib import Path
from urllib.parse import unquote

import cv2

import CalibrateCamera
from Camera import Camera


ZONES = [
    ("center", "Center", 0.30, 0.30, 0.40, 0.40),
    ("top-left", "Top-Left", 0.02, 0.02, 0.38, 0.38),
    ("top-right", "Top-Right", 0.60, 0.02, 0.38, 0.38),
    ("bottom-left", "Bottom-Left", 0.02, 0.60, 0.38, 0.38),
    ("bottom-right", "Bottom-Right", 0.60, 0.60, 0.38, 0.38),
    ("top", "Top-Center", 0.31, 0.02, 0.38, 0.32),
    ("bottom", "Bottom-Center", 0.31, 0.66, 0.38, 0.32),
    ("left", "Left-Center", 0.02, 0.31, 0.32, 0.38),
    ("right", "Right-Center", 0.66, 0.31, 0.32, 0.38),
]


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>ChristmasTree Camera Calibration</title>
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
      position: relative;
      display: flex;
      align-items: center;
      justify-content: center;
      background: #000;
      overflow: hidden;
    }
    .viewer-inner {
      position: relative;
      max-width: 100%;
      max-height: 100%;
      display: inline-block;
    }
    .viewer-inner img {
      display: block;
      max-width: 100%;
      max-height: calc(100vh - 54px);
      object-fit: contain;
    }
    .overlay-svg {
      position: absolute;
      inset: 0;
      width: 100%;
      height: 100%;
      pointer-events: none;
    }
    .sidebar {
      width: 320px;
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
      width: 90px;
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

    /* Optimize Tab */
    .optimize-layout {
      display: grid;
      grid-template-columns: 1.2fr 1fr;
      width: 100%;
      height: 100%;
      overflow: hidden;
    }
    .images-pane, .results-pane {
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
    .image-list {
      display: flex;
      flex-direction: column;
      gap: 8px;
    }
    .image-row {
      display: flex;
      align-items: center;
      gap: 10px;
      background: #1d1d1d;
      border: 1px solid #333;
      border-radius: 6px;
      padding: 8px 10px;
    }
    .image-row img {
      width: 88px;
      height: 50px;
      object-fit: cover;
      border-radius: 4px;
      background: #000;
    }
    .image-meta {
      flex: 1;
      display: flex;
      flex-direction: column;
      gap: 2px;
      font-size: 13px;
    }
    .badge {
      display: inline-block;
      font-size: 11px;
      padding: 2px 6px;
      border-radius: 4px;
      width: fit-content;
    }
    .badge-ok { background: #1b5e20; color: #a5d6a7; }
    .badge-bad { background: #6a1b1b; color: #ef9a9a; }
    pre.matrix {
      background: #101010;
      border: 1px solid #333;
      border-radius: 6px;
      padding: 10px;
      font-size: 12px;
      overflow-x: auto;
      line-height: 1.5;
    }
    table.errors {
      width: 100%;
      border-collapse: collapse;
      font-size: 12px;
    }
    table.errors th, table.errors td {
      text-align: left;
      padding: 5px 8px;
      border-bottom: 1px solid #2b2b2b;
    }
    @media (max-width: 820px) {
      body { height: auto; min-height: 100vh; }
      header { flex-wrap: wrap; gap: 8px; padding: 10px 14px; }
      main { overflow: visible; }
      .capture-layout { flex-direction: column; height: auto; }
      .viewer-wrap { height: 38vh; min-height: 220px; flex: none; }
      .viewer-inner img { max-height: 38vh; }
      .sidebar {
        width: 100%;
        border-left: none;
        border-top: 1px solid #333;
        overflow-y: visible;
      }
      .optimize-layout { grid-template-columns: 1fr; height: auto; overflow: visible; }
      .images-pane, .results-pane { overflow-y: visible; }
      .results-pane { border-left: none; border-top: 1px solid #333; }
      button.primary, button.secondary, .tab-btn { min-height: 40px; }
      input[type="number"] { font-size: 16px; min-height: 36px; }
    }
  </style>
</head>
<body>
  <header>
    <div><strong>Camera Calibration</strong> <span class="muted" id="dataDirLabel"></span></div>
    <div class="tabs">
      <button class="tab-btn active" data-tab="capture">1. Capture</button>
      <button class="tab-btn" data-tab="optimize">2. Optimize &amp; Save</button>
    </div>
  </header>

  <main>
    <!-- CAPTURE TAB -->
    <section id="tab-capture" class="tab-panel active">
      <div class="capture-layout">
        <div class="viewer-wrap">
          <div class="viewer-inner">
            <img id="stream" src="/stream.mjpg" alt="Camera Stream" />
            <svg id="overlaySvg" class="overlay-svg" viewBox="0 0 100 100" preserveAspectRatio="none"></svg>
          </div>
        </div>
        <aside class="sidebar">
          <div class="card">
            <h3>Target Guidance</h3>
            <div id="targetRegionLabel" class="muted">Loading coverage...</div>
            <div style="display:flex; gap:8px;">
              <button id="nextZoneBtn" class="secondary" type="button">Next Region</button>
              <button id="toggleOverlayBtn" class="secondary" type="button">Toggle Border</button>
            </div>
          </div>

          <div class="card">
            <h3>Checkerboard Parameters</h3>
            <label>Boxes Horizontal
              <input id="boxesH" type="number" min="3" max="30" value="9" />
            </label>
            <label>Boxes Vertical
              <input id="boxesV" type="number" min="3" max="30" value="6" />
            </label>
            <label>Square Size (mm)
              <input id="squareMm" type="number" min="1" max="500" value="25" />
            </label>
            <div id="innerCornersLabel" class="muted">Inner corners: 8 x 5</div>
            <button id="captureBtn" class="primary" type="button">Capture Image</button>
            <div id="captureStatus" class="status-box muted">Position checkerboard inside the red border and click Capture.</div>
          </div>
        </aside>
      </div>
    </section>

    <!-- OPTIMIZE TAB -->
    <section id="tab-optimize" class="tab-panel">
      <div class="optimize-layout">
        <div class="images-pane">
          <div class="toolbar">
            <button id="refreshImagesBtn" class="secondary" type="button">Refresh</button>
            <button id="selectAllBtn" class="secondary" type="button">Select All</button>
            <button id="deselectAllBtn" class="secondary" type="button">Deselect All</button>
            <span id="imageCountLabel" class="muted"></span>
          </div>
          <div id="imageList" class="image-list"></div>
        </div>
        <div class="results-pane">
          <div class="toolbar">
            <button id="solveBtn" class="primary" type="button">Solve Optimization</button>
            <button id="saveCalBtn" class="primary" type="button" disabled>Save Calibration</button>
          </div>
          <div id="optimizeStatus" class="status-box muted">Select images and click Solve Optimization.</div>
          <div id="resultsContainer" style="display:none; flex-direction:column; gap:10px;">
            <div class="card">
              <h3>Calibration Summary</h3>
              <div id="summaryText" class="muted" style="font-size:13px; color:#eee;"></div>
            </div>
            <div class="card">
              <h3>Camera Matrix (K)</h3>
              <pre id="kMatrix" class="matrix"></pre>
            </div>
            <div class="card">
              <h3>Distortion Coefficients (D)</h3>
              <pre id="dMatrix" class="matrix"></pre>
            </div>
            <div class="card">
              <h3>Per-Image Reprojection Error</h3>
              <table class="errors">
                <thead><tr><th>Image</th><th>Error (px)</th></tr></thead>
                <tbody id="errorTableBody"></tbody>
              </table>
            </div>
          </div>
        </div>
      </div>
    </section>
  </main>

  <script>
    const ZONES = __ZONES_JSON__;
    let showOverlay = true;
    let coveredZones = new Set();
    let manualZoneIndex = null;
    let imagesData = [];
    let selectedFiles = new Set();

    // Tabs
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
        document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
        btn.classList.add("active");
        document.getElementById("tab-" + btn.dataset.tab).classList.add("active");
        if (btn.dataset.tab === "optimize") {
          loadImages();
        }
      });
    });

    // Checkerboard parameter helper
    const boxesH = document.getElementById("boxesH");
    const boxesV = document.getElementById("boxesV");
    const squareMm = document.getElementById("squareMm");
    function updateInnerLabel() {
      const cols = Math.max(1, parseInt(boxesH.value || 1, 10) - 1);
      const rows = Math.max(1, parseInt(boxesV.value || 1, 10) - 1);
      document.getElementById("innerCornersLabel").textContent = `Inner corners: ${cols} x ${rows}`;
    }
    boxesH.addEventListener("input", updateInnerLabel);
    boxesV.addEventListener("input", updateInnerLabel);
    updateInnerLabel();

    function getTargetZoneIndex() {
      if (manualZoneIndex !== null) return manualZoneIndex % ZONES.length;
      for (let i = 0; i < ZONES.length; i++) {
        if (!coveredZones.has(ZONES[i].id)) return i;
      }
      return 0;
    }

    function renderOverlay() {
      const svg = document.getElementById("overlaySvg");
      const targetIdx = getTargetZoneIndex();
      const target = ZONES[targetIdx];
      document.getElementById("targetRegionLabel").textContent =
        `Target Region: ${target.label} (${coveredZones.size}/${ZONES.length} covered)`;

      if (!showOverlay) {
        svg.innerHTML = "";
        return;
      }

      let parts = [];
      for (let i = 0; i < ZONES.length; i++) {
        const z = ZONES[i];
        if (i === targetIdx) continue;
        if (coveredZones.has(z.id)) {
          parts.push(
            `<rect x="${z.x*100}" y="${z.y*100}" width="${z.w*100}" height="${z.h*100}" ` +
            `fill="rgba(0,200,100,0.08)" stroke="rgba(0,220,110,0.45)" stroke-width="0.25" />`
          );
        }
      }
      // Red border on recommended region
      parts.push(
        `<rect x="${target.x*100}" y="${target.y*100}" width="${target.w*100}" height="${target.h*100}" ` +
        `fill="rgba(255,59,48,0.08)" stroke="#ff3b30" stroke-width="0.6" stroke-dasharray="1.5,1" />`
      );
      svg.innerHTML = parts.join("");
    }

    document.getElementById("nextZoneBtn").addEventListener("click", () => {
      manualZoneIndex = (getTargetZoneIndex() + 1) % ZONES.length;
      renderOverlay();
    });
    document.getElementById("toggleOverlayBtn").addEventListener("click", () => {
      showOverlay = !showOverlay;
      renderOverlay();
    });

    async function loadImages(preserveSelection = true) {
      const res = await fetch("/api/images");
      const data = await res.json();
      document.getElementById("dataDirLabel").textContent = `(${data.data_dir})`;
      imagesData = data.images;

      coveredZones = new Set();
      const nextSelected = new Set();
      for (const img of imagesData) {
        if (img.zone) coveredZones.add(img.zone);
        if (preserveSelection && selectedFiles.has(img.filename)) {
          nextSelected.add(img.filename);
        } else if (!preserveSelection && img.corners_found) {
          nextSelected.add(img.filename);
        } else if (preserveSelection && selectedFiles.size === 0 && img.corners_found) {
          nextSelected.add(img.filename);
        }
      }
      selectedFiles = nextSelected;
      renderOverlay();
      renderImageList();
    }

    function renderImageList() {
      const list = document.getElementById("imageList");
      document.getElementById("imageCountLabel").textContent =
        `${selectedFiles.size} / ${imagesData.length} selected`;

      if (imagesData.length === 0) {
        list.innerHTML = `<div class="muted">No calibration images captured yet.</div>`;
        return;
      }

      list.innerHTML = "";
      for (const img of imagesData) {
        const row = document.createElement("div");
        row.className = "image-row";

        const cb = document.createElement("input");
        cb.type = "checkbox";
        cb.checked = selectedFiles.has(img.filename);
        cb.addEventListener("change", () => {
          if (cb.checked) selectedFiles.add(img.filename);
          else selectedFiles.delete(img.filename);
          document.getElementById("imageCountLabel").textContent =
            `${selectedFiles.size} / ${imagesData.length} selected`;
        });

        const thumb = document.createElement("img");
        thumb.src = `/api/image/${encodeURIComponent(img.filename)}?t=${img.mtime}`;

        const meta = document.createElement("div");
        meta.className = "image-meta";
        const badgeClass = img.corners_found ? "badge-ok" : "badge-bad";
        const badgeText = img.corners_found
          ? `Corners OK (${img.zone || "detected"})`
          : "Corners NOT found";
        meta.innerHTML =
          `<strong>${img.filename}</strong>` +
          `<span class="muted">${img.size_mm} mm, inner ${img.cols}x${img.rows}</span>` +
          `<span class="badge ${badgeClass}">${badgeText}</span>`;

        const delBtn = document.createElement("button");
        delBtn.className = "danger";
        delBtn.textContent = "Delete";
        delBtn.addEventListener("click", async () => {
          await fetch(`/api/images/${encodeURIComponent(img.filename)}`, { method: "DELETE" });
          selectedFiles.delete(img.filename);
          await loadImages(true);
        });

        row.appendChild(cb);
        row.appendChild(thumb);
        row.appendChild(meta);
        row.appendChild(delBtn);
        list.appendChild(row);
      }
    }

    document.getElementById("refreshImagesBtn").addEventListener("click", () => loadImages(true));
    document.getElementById("selectAllBtn").addEventListener("click", () => {
      imagesData.forEach((img) => selectedFiles.add(img.filename));
      renderImageList();
    });
    document.getElementById("deselectAllBtn").addEventListener("click", () => {
      selectedFiles.clear();
      renderImageList();
    });

    // Capture
    document.getElementById("captureBtn").addEventListener("click", async () => {
      const btn = document.getElementById("captureBtn");
      const status = document.getElementById("captureStatus");
      btn.disabled = true;
      status.className = "status-box muted";
      status.textContent = "Capturing...";
      try {
        const res = await fetch("/api/capture", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            boxes_h: parseInt(boxesH.value, 10),
            boxes_v: parseInt(boxesV.value, 10),
            square_mm: parseFloat(squareMm.value),
          }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "Capture failed");
        if (data.corners_found) {
          status.className = "status-box status-ok";
          status.textContent = `Saved ${data.filename} (corners OK, zone: ${data.zone})`;
          selectedFiles.add(data.filename);
          manualZoneIndex = null;
        } else {
          status.className = "status-box status-warn";
          status.textContent = `Saved ${data.filename}, but checkerboard corners were NOT detected.`;
        }
        await loadImages(true);
      } catch (err) {
        status.className = "status-box status-warn";
        status.textContent = err.message;
      } finally {
        btn.disabled = false;
      }
    });

    // Solve optimization
    document.getElementById("solveBtn").addEventListener("click", async () => {
      const status = document.getElementById("optimizeStatus");
      const solveBtn = document.getElementById("solveBtn");
      const saveBtn = document.getElementById("saveCalBtn");
      solveBtn.disabled = true;
      saveBtn.disabled = true;
      status.className = "status-box muted";
      status.textContent = "Solving camera intrinsics...";
      try {
        const res = await fetch("/api/calibrate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ filenames: Array.from(selectedFiles) }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "Calibration failed");

        status.className = "status-box status-ok";
        status.textContent = `Optimization complete! RMS error: ${data.rms_error.toFixed(4)} px`;
        saveBtn.disabled = false;

        document.getElementById("resultsContainer").style.display = "flex";
        document.getElementById("summaryText").textContent =
          `RMS Error: ${data.rms_error.toFixed(4)} px | Images used: ${data.used_images.length} | ` +
          `Resolution: ${data.image_size[0]}x${data.image_size[1]} | ` +
          `fx=${data.camera_matrix[0][0].toFixed(2)}, fy=${data.camera_matrix[1][1].toFixed(2)}, ` +
          `cx=${data.camera_matrix[0][2].toFixed(2)}, cy=${data.camera_matrix[1][2].toFixed(2)}`;

        document.getElementById("kMatrix").textContent = data.camera_matrix
          .map((row) => row.map((v) => v.toFixed(4).padStart(12)).join(" "))
          .join("\\n");
        document.getElementById("dMatrix").textContent = data.dist_coeffs[0]
          .map((v) => v.toFixed(6))
          .join(", ");

        const tbody = document.getElementById("errorTableBody");
        tbody.innerHTML = data.per_image_errors
          .map((e) => `<tr><td>${e.filename}</td><td>${e.error.toFixed(4)}</td></tr>`)
          .join("");
      } catch (err) {
        status.className = "status-box status-warn";
        status.textContent = err.message;
      } finally {
        solveBtn.disabled = false;
      }
    });

    // Save calibration
    document.getElementById("saveCalBtn").addEventListener("click", async () => {
      const status = document.getElementById("optimizeStatus");
      try {
        const res = await fetch("/api/save_calibration", { method: "POST" });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "Save failed");
        status.className = "status-box status-ok";
        status.textContent = `Saved calibration to ${data.path}`;
      } catch (err) {
        status.className = "status-box status-warn";
        status.textContent = err.message;
      }
    });

    loadImages(false);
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


def classify_zone(corners, image_width, image_height):
    pts = corners.reshape(-1, 2)
    cx = float(pts[:, 0].mean()) / float(image_width)
    cy = float(pts[:, 1].mean()) / float(image_height)

    best_zone = "center"
    best_dist = 999.0
    for zone_id, _label, x, y, w, h in ZONES:
        zx = x + w / 2.0
        zy = y + h / 2.0
        dist = (cx - zx) ** 2 + (cy - zy) ** 2
        if dist < best_dist:
            best_dist = dist
            best_zone = zone_id
    return best_zone


class CalibrationState:
    def __init__(self, data_dir: Path, frame_buffer: FrameBuffer):
        self.data_dir = Path(data_dir)
        self.calibration_dir = self.data_dir / "Calibration"
        self.image_dir = self.calibration_dir / "Images"
        self.image_dir.mkdir(parents=True, exist_ok=True)
        self.frame_buffer = frame_buffer
        self.detection_cache = {}
        self.last_calibration = None
        self.lock = threading.Lock()

    def inspect_image(self, image_path: Path):
        stat = image_path.stat()
        cache_key = (image_path.name, stat.st_mtime_ns)
        if cache_key in self.detection_cache:
            return self.detection_cache[cache_key]

        size_mm, cols, rows = CalibrateCamera.parse_checkerboard_filename(image_path)
        img = cv2.imread(str(image_path))
        corners_found = False
        zone = None
        if img is not None:
            corners_found, corners, (w, h) = CalibrateCamera.detect_chessboard_corners(
                img, cols, rows
            )
            if corners_found:
                zone = classify_zone(corners, w, h)

        info = {
            "filename": image_path.name,
            "size_mm": size_mm,
            "cols": cols,
            "rows": rows,
            "corners_found": corners_found,
            "zone": zone,
            "mtime": stat.st_mtime_ns,
        }
        self.detection_cache[cache_key] = info
        return info

    def list_images(self):
        items = []
        for path in sorted(self.image_dir.glob("*.png")):
            try:
                items.append(self.inspect_image(path))
            except ValueError:
                continue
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


def make_handler(state: CalibrationState):
    zones_json = json.dumps(
        [{"id": z[0], "label": z[1], "x": z[2], "y": z[3], "w": z[4], "h": z[5]} for z in ZONES]
    )
    rendered_html = HTML_PAGE.replace("__ZONES_JSON__", zones_json).encode("utf-8")

    class CalibrationHandler(http.server.BaseHTTPRequestHandler):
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
            elif self.path == "/api/images":
                self._send_json(
                    {"data_dir": str(state.data_dir), "images": state.list_images()}
                )
            elif self.path.startswith("/api/image/"):
                name = unquote(self.path.split("?", 1)[0][len("/api/image/") :])
                target = (state.image_dir / name).resolve()
                if target.parent != state.image_dir.resolve() or not target.exists():
                    self.send_error(404)
                    return
                data = target.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            else:
                self.send_error(404)

        def do_POST(self):
            try:
                if self.path == "/api/capture":
                    body = self._read_json()
                    boxes_h = int(body["boxes_h"])
                    boxes_v = int(body["boxes_v"])
                    square_mm = float(body["square_mm"])
                    inner_cols = boxes_h - 1
                    inner_rows = boxes_v - 1
                    if inner_cols < 2 or inner_rows < 2 or square_mm <= 0:
                        self._send_json({"error": "Invalid checkerboard dimensions."}, 400)
                        return

                    frame = state.frame_buffer.get_latest_bgr()
                    if frame is None:
                        self._send_json({"error": "No camera frame available yet."}, 503)
                        return

                    size_str = (
                        str(int(square_mm))
                        if square_mm.is_integer()
                        else str(square_mm)
                    )
                    idx = 0
                    while True:
                        filename = f"Checkerboard_{size_str}_{inner_cols}_{inner_rows}_{idx}.png"
                        image_path = state.image_dir / filename
                        if not image_path.exists():
                            break
                        idx += 1

                    cv2.imwrite(str(image_path), frame)
                    info = state.inspect_image(image_path)
                    self._send_json(info)

                elif self.path == "/api/calibrate":
                    body = self._read_json()
                    filenames = body.get("filenames", [])
                    if not filenames:
                        self._send_json({"error": "No images selected."}, 400)
                        return
                    paths = [
                        (state.image_dir / f).resolve()
                        for f in filenames
                        if (state.image_dir / f).resolve().parent == state.image_dir.resolve()
                        and (state.image_dir / f).exists()
                    ]
                    result = CalibrateCamera.calibrate_from_paths(paths, show_corners=False)
                    with state.lock:
                        state.last_calibration = result
                    self._send_json(
                        {
                            "rms_error": result["rms_error"],
                            "camera_matrix": result["camera_matrix"].tolist(),
                            "dist_coeffs": result["dist_coeffs"].tolist(),
                            "image_size": list(result["image_size"]),
                            "used_images": result["used_images"],
                            "per_image_errors": result["per_image_errors"],
                        }
                    )

                elif self.path == "/api/save_calibration":
                    with state.lock:
                        result = state.last_calibration
                    if result is None:
                        self._send_json(
                            {"error": "Run optimization before saving calibration."}, 400
                        )
                        return
                    out_path = state.calibration_dir / "calibration.yaml"
                    CalibrateCamera.save_coefficients(
                        result["camera_matrix"], result["dist_coeffs"], out_path
                    )
                    self._send_json({"path": str(out_path)})
                else:
                    self.send_error(404)
            except Exception as e:
                self._send_json({"error": str(e)}, 500)

        def do_DELETE(self):
            if self.path.startswith("/api/images/"):
                name = unquote(self.path[len("/api/images/") :])
                target = (state.image_dir / name).resolve()
                if target.parent != state.image_dir.resolve() or not target.exists():
                    self._send_json({"error": "Image not found"}, 404)
                    return
                target.unlink()
                self._send_json({"deleted": name})
            else:
                self.send_error(404)

        def log_message(self, format, *args):
            return

    return CalibrationHandler


class ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def main():
    parser = argparse.ArgumentParser(
        description="Web GUI for capturing checkerboard images and calibrating camera intrinsics."
    )
    parser.add_argument("--data-dir", required=True, type=Path, help="Data directory")
    parser.add_argument("--device", type=int, default=0, help="Camera device index")
    parser.add_argument("--width", type=int, default=1920, help="Capture width")
    parser.add_argument("--height", type=int, default=1080, help="Capture height")
    parser.add_argument("--fps", type=int, default=15, help="Target capture FPS")
    parser.add_argument("--quality", type=int, default=80, help="Stream JPEG quality")
    parser.add_argument("--port", type=int, default=8000, help="HTTP server port")
    parser.add_argument(
        "--manual-exposure",
        action="store_true",
        help="Lock exposure, white balance, and focus via v4l2-ctl",
    )
    args = parser.parse_args()

    camera = Camera(
        manual_exposure=args.manual_exposure,
        device_index=args.device,
        width=args.width,
        height=args.height,
        fps=args.fps,
    )
    frame_buffer = FrameBuffer()
    state = CalibrationState(args.data_dir, frame_buffer)
    stop_event = threading.Event()

    thread = threading.Thread(
        target=capture_loop,
        args=(camera, frame_buffer, args.quality, stop_event),
        daemon=True,
    )
    thread.start()

    server = ThreadedHTTPServer(("0.0.0.0", args.port), make_handler(state))
    print(f"Calibration GUI running at http://0.0.0.0:{args.port}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Calibration GUI...")
    finally:
        stop_event.set()
        server.shutdown()
        server.server_close()
        camera.release()


if __name__ == "__main__":
    main()
