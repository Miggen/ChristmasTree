import subprocess
import time
import cv2
import numpy as np


class Camera:
    def __init__(
        self,
        manual_exposure=False,
        device_index=0,
        width=1920,
        height=1080,
        fps=None,
        buffer_size=1,
        warmup_frames=20,
        warmup_delay=0.1,
    ):
        self.device_index = device_index
        self.stream = cv2.VideoCapture(device_index)

        # Force MJPG to ensure high bandwidth for 1080p
        self.stream.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.stream.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.stream.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if fps is not None:
            self.stream.set(cv2.CAP_PROP_FPS, fps)
        if buffer_size is not None:
            self.stream.set(cv2.CAP_PROP_BUFFERSIZE, buffer_size)

        if not self.stream.isOpened():
            raise RuntimeError(f"Unable to connect to camera /dev/video{device_index}")

        # Warm-up: read frames so auto-exposure settles to room level
        if warmup_frames > 0:
            print(f"Warming up camera ({warmup_frames} frames)...")
            for _ in range(warmup_frames):
                self.stream.read()
                if warmup_delay > 0:
                    time.sleep(warmup_delay)

        if manual_exposure:
            self.lock_controls()

        self.width = int(self.stream.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.stream.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"Camera initialized at {self.width}x{self.height}")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()

    def __del__(self):
        self.release()

    def release(self):
        if hasattr(self, "stream") and self.stream.isOpened():
            self.stream.release()

    def _set_v4l2_control(self, name, value):
        result = subprocess.run(
            ["v4l2-ctl", "-d", f"/dev/video{self.device_index}", "-c", f"{name}={value}"],
            capture_output=True,
            text=True,
            check=False,
        )
        return result.returncode == 0

    def lock_controls(self, lock_focus=True):
        """Locks exposure, white balance, and optionally focus via v4l2-ctl."""
        exp_locked = self._set_v4l2_control("auto_exposure", 1) or self._set_v4l2_control(
            "exposure_auto", 1
        )
        wb_locked = self._set_v4l2_control("white_balance_automatic", 0)
        focus_locked = (
            self._set_v4l2_control("focus_automatic_continuous", 0) if lock_focus else False
        )
        print(
            f"Camera controls locked (exposure={exp_locked}, "
            f"white_balance={wb_locked}, focus={focus_locked})."
        )

    def set_exposure(self, value):
        """Sets absolute exposure time (requires manual exposure mode)."""
        return self._set_v4l2_control("exposure_time_absolute", int(value))

    def set_gain(self, value):
        """Sets camera gain."""
        return self._set_v4l2_control("gain", int(value))

    def get_frame(self, flush=2):
        """Captures the latest BGR frame. Flushes buffered frames via grab()."""
        for _ in range(flush):
            if not self.stream.grab():
                return None

        status, frame = self.stream.read()
        if status:
            return frame
        return None

    def get_rgb(self, flush=2):
        """Captures the latest frame in RGB."""
        frame = self.get_frame(flush=flush)
        if frame is not None:
            return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return None

    def get_brightness(self, frame_rgb):
        """Calculates average brightness (0-255) from an RGB frame."""
        gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
        return float(np.mean(gray))


if __name__ == "__main__":
    import matplotlib.animation as animation
    import matplotlib.pyplot as plt

    camera = Camera(manual_exposure=True, device_index=0)
    initial_image = camera.get_rgb()
    baseline_brightness = camera.get_brightness(initial_image)
    print(f"Baseline Brightness established: {baseline_brightness:.2f}")

    fig, ax = plt.subplots()
    img = ax.imshow(initial_image)
    ax.set_title(f"Status: Stable (Base: {baseline_brightness:.1f})")
    ax.axis("off")

    THRESHOLD = 20.0

    def _update_image(_frame_idx):
        image = camera.get_rgb()
        if image is None:
            return [img]

        img.set_array(image)
        curr_brightness = camera.get_brightness(image)
        diff = curr_brightness - baseline_brightness

        status_text = "Stable"
        color = "black"
        if diff > THRESHOLD:
            status_text = "LIGHTS ON DETECTED"
            color = "red"
        elif diff < -THRESHOLD:
            status_text = "LIGHTS OFF DETECTED"
            color = "blue"

        ax.set_title(
            f"Status: {status_text}\nBright: {curr_brightness:.1f} (Diff: {diff:+.1f})",
            color=color,
        )
        return [img, ax.title]

    ani = animation.FuncAnimation(fig, _update_image, interval=1000, blit=False)
    plt.show()
