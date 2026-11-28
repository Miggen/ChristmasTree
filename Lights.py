import board
import neopixel


NUM_LIGHTS = 500


def _clamp_channel(value):
    return max(0, min(255, int(value)))


class Lights:
    def __init__(
        self,
        num_lights=NUM_LIGHTS,
        pin=board.D21,
        brightness=1.0,
        pixel_order=neopixel.RGB,
    ):
        self.num_lights = num_lights
        self.pixels = neopixel.NeoPixel(
            pin,
            num_lights,
            brightness=brightness,
            auto_write=False,
            pixel_order=pixel_order,
        )
        self.set_all(0, 0, 0)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def __del__(self):
        self.close()

    def close(self):
        if hasattr(self, "pixels"):
            try:
                self.set_all(0, 0, 0)
            except Exception:
                pass

    def set_all(self, r, g, b, update=True):
        color = (_clamp_channel(r), _clamp_channel(g), _clamp_channel(b))
        self.pixels.fill(color)
        if update:
            self.pixels.show()

    def set(self, idx, r, g, b):
        if not (0 <= idx < self.num_lights):
            raise IndexError(f"Light index out of range {idx} / {self.num_lights}")
        self.pixels[idx] = (_clamp_channel(r), _clamp_channel(g), _clamp_channel(b))

    def dim_all(self, factor):
        for i in range(self.num_lights):
            r, g, b = self.pixels[i]
            self.set(i, r * factor, g * factor, b * factor)

    def update(self):
        self.pixels.show()
