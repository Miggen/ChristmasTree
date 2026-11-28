Source: https://learn.adafruit.com/neopixels-on-raspberry-pi/raspberry-pi-wiring

Power
Connect red (+) to powersource V+
Connect blue (-) to powersource V-

Signal
Connect white (signal) to RPI GPIO21
Connect blue (-) to RPI GND

## Python Environment Setup (Raspberry Pi)

Create and populate a virtual environment (without `--system-site-packages` so dependencies stay isolated from OS Python upgrades):

```bash
python3 -m venv ~/env
~/env/bin/pip install --upgrade pip
~/env/bin/pip install -r requirements.txt
```

Scripts that access GPIO21 (`Lights.py`) or `/dev/video*` require root privileges:

```bash
sudo ~/env/bin/python3 LightTree.py --data-dir ~/CL_Data2025
sudo ~/env/bin/python3 CameraStream.py --light-count 50
```
