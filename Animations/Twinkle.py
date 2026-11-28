import numpy as np


class Twinkle:
    def __init__(
        self,
        lights_pos,
        light_control,
        density=0.08,
        base_color=(25, 12, 3),
        sparkle_color=(255, 220, 140),
    ):
        self.light_control = light_control
        self.n_lights = lights_pos.shape[0]
        self.density = float(density)
        self.base_color = np.array(base_color, dtype=np.float32)
        self.sparkle_color = np.array(sparkle_color, dtype=np.float32)
        self.brightness = np.zeros(self.n_lights, dtype=np.float32)
        self.phase = np.zeros(self.n_lights, dtype=np.int8)  # 0=idle, 1=up, -1=down

    def step(self):
        # Randomly ignite idle LEDs
        idle = self.phase == 0
        ignite = idle & (np.random.random(self.n_lights) < self.density * 0.15)
        self.phase[ignite] = 1

        up = self.phase == 1
        self.brightness[up] += 0.18
        peaked = up & (self.brightness >= 1.0)
        self.brightness[peaked] = 1.0
        self.phase[peaked] = -1

        down = self.phase == -1
        self.brightness[down] -= 0.08
        done = down & (self.brightness <= 0.0)
        self.brightness[done] = 0.0
        self.phase[done] = 0

        t = self.brightness[:, np.newaxis]
        rgb = (self.base_color * (1.0 - t) + self.sparkle_color * t).clip(0, 255).astype(int)
        for i in range(self.n_lights):
            self.light_control.set(i, rgb[i, 0], rgb[i, 1], rgb[i, 2])
