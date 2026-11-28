Source: https://learn.adafruit.com/neopixels-on-raspberry-pi/raspberry-pi-wiring

## Wiring
- **Power**: Connect red (`+`) to power source `V+`, blue (`-`) to power source `V-`.
- **Signal**: Connect white (signal) to RPi `GPIO21`, blue (`-`) to RPi `GND`.

## Python Environment Setup (Raspberry Pi)

Create and populate a virtual environment (without `--system-site-packages` so dependencies stay isolated from OS Python upgrades):

```bash
python3 -m venv ~/env
~/env/bin/pip install --upgrade pip
~/env/bin/pip install -r requirements.txt
```

Scripts that access `GPIO21` (`Lights.py`) or `/dev/video*` require root privileges (`sudo ~/env/bin/python3`).

## Workflow (3 Steps)

### 1. Calibrate Camera Intrinsics
Capture checkerboard images and solve for camera intrinsics (`<data-dir>/Calibration/calibration.yaml`):

```bash
sudo ~/env/bin/python3 CalibrateCameraGUI.py --data-dir ~/CL_Data2026
```

Open `http://<rpi-ip>:8000/` in your browser.

### 2. Map Tree & Solve SLAM
Capture viewpoints around the tree, solve 3D light positions via SfM + Bundle Adjustment, and save `<data-dir>/solution.pkl`:

```bash
sudo ~/env/bin/python3 MapTreeGUI.py --data-dir ~/CL_Data2026 --num-lights 500
```

Open `http://<rpi-ip>:8000/` in your browser (use `--num-lights 50` for a 50-light test setup).

### 3. Control Tree Animations
Run 3D animations, solid colors, and scheduled timers with a live 3D web preview (no camera required):

```bash
sudo ~/env/bin/python3 LightTreeGUI.py --data-dir ~/CL_Data2026
```

Open `http://<rpi-ip>:8000/` in your browser.
