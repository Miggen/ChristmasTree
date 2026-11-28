import numpy as np


class Helix:
    def __init__(
        self,
        lights_pos,
        light_control,
        speed_deg=None,
        turns=3.0,
        color_1=(255, 20, 20),
        color_2=(255, 240, 220),
    ):
        self.light_control = light_control
        self.n_lights = lights_pos.shape[0]
        self.speed_rad = np.deg2rad(float(speed_deg[0]) if speed_deg else 4.0)
        self.offset = 0.0

        z_min = float(np.min(lights_pos[:, 2]))
        z_max = float(np.max(lights_pos[:, 2]))
        z_span = max(1e-6, z_max - z_min)
        self.theta = np.arctan2(lights_pos[:, 1], lights_pos[:, 0]) + (
            (lights_pos[:, 2] - z_min) / z_span
        ) * (float(turns) * 2.0 * np.pi)

        self.color_a = np.array(color_1, dtype=np.float32)
        self.color_b = np.array(color_2, dtype=np.float32)

    def step(self):
        self.offset = (self.offset + self.speed_rad) % (2.0 * np.pi)
        wave = 0.5 + 0.5 * np.sin(2.0 * (self.theta + self.offset))
        t = (wave ** 2)[:, np.newaxis]
        rgb = (self.color_a * (1.0 - t) + self.color_b * t).clip(0, 255).astype(int)
        for i in range(self.n_lights):
            self.light_control.set(i, rgb[i, 0], rgb[i, 1], rgb[i, 2])
