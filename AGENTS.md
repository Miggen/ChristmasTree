# AGENTS.md

Guidance for coding agents working on this repository.

## Project Overview
3D-mapped addressable Christmas tree LED controller running on a Raspberry Pi 4 (`GPIO21` NeoPixel/WS281x strip, up to 500 LEDs) with a USB webcam (`/dev/video0`) for calibration and mapping.

### 3-Step Workflow
1. **Camera Intrinsics (`CalibrateCameraGUI.py`, `CalibrateCamera.py`)**:
   - Web GUI (`port 8000`) for capturing checkerboard images and solving `cv2.calibrateCamera` intrinsics (`<data-dir>/Calibration/calibration.yaml`).
2. **3D Mapping & SLAM (`MapTreeGUI.py`, `ExtractSamples.py`, `BundleAdjustment.py`)**:
   - Web GUI (`port 8000`) for capturing binary-coded LED sequences from multiple viewpoints (no manual pose inputs needed).
   - `ExtractSamples.py` decodes 2D LED positions per viewpoint (`sample.pkl`).
   - `BundleAdjustment.py` runs parallax-aware incremental SfM (`_auto_initialize_sfm`), two-pass sparse `scipy.optimize.least_squares` with outlier pruning, LED-spacing metric scaling (`--led-spacing`, default `0.10 m`), and camera-up alignment (`X/Y` ground plane centered at `0`, `+Z` up with `z_min = 0`), saving `<data-dir>/solution.pkl`.
3. **Tree Control (`LightTreeGUI.py`, `LightTree.py`, `Animations/`)**:
   - Web GUI (`port 8000`) with a live 3D `<canvas>` preview, per-mode options, solid/off modes (idle `wake_event` sleep in `off`/`solid` for minimal CPU), and a persistent daily timer (`<data-dir>/schedule.json`).

## Raspberry Pi Environment
- **Access**: `ssh rpi` (repo checkout at `/home/pi/ChristmasTree`, data dirs like `/home/pi/CL_Data2026`).
- **Python venv**: `/home/pi/env` (created without `--system-site-packages` to stay isolated from OS Python upgrades). Dependencies are in `requirements.txt`.
- **Root required**: Scripts accessing `GPIO21` (`Lights.py`) or `/dev/video*` (`Camera.py`) must run with `sudo /home/pi/env/bin/python3 ...`.
- **Systemd service**: `/etc/systemd/system/christmastree.service` runs `LightTreeGUI.py --data-dir /home/pi/CL_Data2026 --mode twinkle` on boot.
  - Only one process can hold `GPIO21` at a time. Stop `christmastree.service` (`sudo systemctl stop christmastree.service`) before running `MapTreeGUI.py` or hardware tests.

## Conventions for Modifying Code
- **Lights (`Lights.py`)**: `Lights(num_lights=...)` uses `pixel_order=neopixel.RGB` and clamps channels to `[0, 255]`.
- **Animations (`Animations/*.py`)**:
  - Implement `step(self)` without internal `time.sleep()` or `light_control.update()` calls; the main loop in `LightTreeGUI.py` / `LightTree.py` handles `update()` and Frame Delay timing.
  - Vectorize per-LED math with NumPy so 500-light updates stay well under ~10 ms/step on the RPi 4.
  - Wire new animations into both `LightTreeGUI.py` (mode button, `schedMode` option, `.mode-opt` controls if applicable, and `TreeController._build_algo`) and `LightTree.py`.
- **GUIs (`*GUI.py`)**: Keep mobile-responsive CSS (`@media (max-width: 820px)`) and touch handlers (`touchstart`/`touchmove`/`touchend`) intact, and avoid external CDN dependencies so the UIs work on a local LAN.
