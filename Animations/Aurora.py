import numpy as np


class Aurora:
    def __init__(self, lights_pos, light_control, speed=0.08):
        self.light_control = light_control
        self.n_lights = lights_pos.shape[0]
        pos_min = np.min(lights_pos, axis=0)
        pos_max = np.max(lights_pos, axis=0)
        span = np.maximum(1e-6, pos_max - pos_min)
        self.norm_pos = (lights_pos - pos_min) / span
        self.speed = float(speed)
        self.t = 0.0

    def step(self):
        self.t += self.speed
        x = self.norm_pos[:, 0]
        y = self.norm_pos[:, 1]
        z = self.norm_pos[:, 2]

        w1 = np.sin(3.5 * x + 2.2 * z + self.t)
        w2 = np.cos(3.0 * y - 2.8 * z + 0.7 * self.t)
        w3 = np.sin(2.5 * (x + y) + 4.0 * z - 0.5 * self.t)

        r = np.clip(60.0 + 95.0 * (0.5 + 0.5 * w3) * (0.5 + 0.5 * w1), 0, 255)
        g = np.clip(40.0 + 215.0 * (0.5 + 0.5 * (0.6 * w1 + 0.4 * w2)), 0, 255)
        b = np.clip(70.0 + 185.0 * (0.5 + 0.5 * w2), 0, 255)

        ri = r.astype(int)
        gi = g.astype(int)
        bi = b.astype(int)
        for i in range(self.n_lights):
            self.light_control.set(i, ri[i], gi[i], bi[i])
