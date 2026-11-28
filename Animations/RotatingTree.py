import numpy as np


class RotatingTree:
    def __init__(self, lights_pos, light_control, speed_deg, colors=None):
        if not speed_deg:
            self.speed_deg = 1.0
        else:
            self.speed_deg = float(speed_deg[0])

        if colors is None:
            colors = [(255, 0, 0), (0, 255, 0)]
        self.colors = np.array(colors, dtype=np.float32)
        self.light_control = light_control
        self.lights_pos = lights_pos
        self.start_angle = 0.0

        z_min = float(np.min(lights_pos[:, 2]))
        z_max = float(np.max(lights_pos[:, 2]))
        z_delta = max(1e-6, z_max - z_min)
        rot_per_z = 2.0 * (2.0 * np.pi) / z_delta

        # Precompute static per-LED base angles
        self.base_angles = (
            np.arctan2(lights_pos[:, 1], lights_pos[:, 0])
            + (lights_pos[:, 2] - z_min) * rot_per_z
        )

    def rotate(self):
        self.start_angle = (self.start_angle + np.deg2rad(self.speed_deg)) % (2.0 * np.pi)

    def update_lights(self):
        two_pi = 2.0 * np.pi
        angles = (self.base_angles + self.start_angle) % two_pi
        n_colors = len(self.colors)
        color_idx = (angles / two_pi) * n_colors
        low_idx = color_idx.astype(int)
        high_idx = (low_idx + 1) % n_colors
        rem = (color_idx - low_idx)[:, np.newaxis]

        rgb = ((1.0 - rem) * self.colors[low_idx] + rem * self.colors[high_idx]).astype(int)
        for i in range(len(rgb)):
            self.light_control.set(i, rgb[i, 0], rgb[i, 1], rgb[i, 2])

    def step(self):
        self.rotate()
        self.update_lights()
