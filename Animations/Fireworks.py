import numpy as np


class Fireworks:
    def __init__(self, lights_pos, light_control, random_color=True, burst_color=(255, 180, 50)):
        self.lights_pos = lights_pos
        self.light_control = light_control
        self.n_lights = lights_pos.shape[0]
        self.z_min = float(np.min(lights_pos[:, 2]))
        self.pos_min = np.min(lights_pos, axis=0)
        self.pos_max = np.max(lights_pos, axis=0)
        self.max_radius = float(np.linalg.norm(self.pos_max - self.pos_min)) * 0.55
        self.random_color = bool(random_color)
        self.custom_color = np.array(burst_color, dtype=np.float32)

        self.state = "launch"
        self.target = np.zeros(3)
        self.rocket_z = self.z_min
        self.radius = 0.0
        self.color = self.custom_color.copy()
        self._new_burst()

    def _new_burst(self):
        idx = np.random.randint(0, self.n_lights)
        self.target = self.lights_pos[idx].copy()
        self.rocket_z = self.z_min
        self.radius = 0.0
        self.state = "launch"
        if self.random_color:
            palette = [
                [255, 60, 60],
                [60, 255, 120],
                [80, 160, 255],
                [255, 210, 60],
                [230, 80, 255],
            ]
            self.color = np.array(palette[np.random.randint(0, len(palette))], dtype=np.float32)
        else:
            self.color = self.custom_color.copy()

    def step(self):
        self.light_control.dim_all(0.75)

        if self.state == "launch":
            self.rocket_z += max(0.03, (self.pos_max[2] - self.z_min) / 14.0)
            rocket_pos = np.array([self.target[0], self.target[1], self.rocket_z])
            dists = np.linalg.norm(self.lights_pos - rocket_pos, axis=1)
            for idx in np.where(dists < 0.12)[0]:
                self.light_control.set(int(idx), 255, 220, 150)
            if self.rocket_z >= self.target[2]:
                self.state = "burst"
        else:
            self.radius += max(0.03, self.max_radius / 14.0)
            dists = np.linalg.norm(self.lights_pos - self.target, axis=1)
            shell = np.abs(dists - self.radius) < 0.12
            fade = max(0.0, 1.0 - (self.radius / max(1e-6, self.max_radius)) * 0.6)
            c = (self.color * fade).astype(int)
            for idx in np.where(shell)[0]:
                self.light_control.set(int(idx), int(c[0]), int(c[1]), int(c[2]))
            if self.radius >= self.max_radius:
                self._new_burst()
