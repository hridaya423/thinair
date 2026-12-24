import numpy as np
from scipy.ndimage import map_coordinates
from PIL import Image

rng = np.random.default_rng(9184)
n = 1536
y, x = np.indices((n, n), dtype=np.float32) / n

def field(w, h, u=x, v=y):
    grid = rng.normal(size=(h, w)).astype(np.float32)
    return map_coordinates(grid, [v * h, u * w], order=3, mode="grid-wrap")

def sat(a):
    return np.clip(a, 0, 1)

grain = field(970, 850)
chips = field(210, 130)
body = field(16, 8)
snow = y + 0.009 * field(3, 4) + 0.0019 * field(12, 10) + 0.00055 * chips
blade = x + 0.0016 * field(7, 15) + 0.001 * np.sin(12 * np.pi * y) + 0.00015 * chips
rake = field(260, 14, blade) + 0.52 * field(740, 19, blade) + 0.72 * field(71, 9, blade)
veins = field(4, 146, x, snow)
shelf = field(6, 24, x, snow)
dirt = sat((veins * 0.4 + shelf * 0.28 + chips * 0.09 - 0.35) * 1.3)
ice = sat((field(5, 327, x, snow) * 0.74 + veins * 0.5 + 0.21 * body - 0.82))
pits = sat((-chips - grain * 0.48 - 0.35 * body - 1.12) * 0.8)
comb = np.sin(blade * np.pi * 480 + 0.3 * rake) * sat(field(7, 5) + 0.45)
dust = sat(0.52 * dirt + 0.48 * ice + 0.19 * pits - 0.045 * rake - 0.032 * grain - 0.05 * body + 0.065)
relief = 0.22 * rake + 0.095 * comb + 0.22 * chips + 0.32 * shelf + 0.6 * body - 0.71 * ice - 0.48 * pits - 0.51 * dirt
def slope(i):
    return sat(0.5 + (np.roll(relief, 1, i) - np.roll(relief, -1, i)) * 0.21)
rgb = np.stack((slope(1), slope(0), dust), axis=2)
Image.fromarray(np.uint8(rgb * 255)).save("public/textures/course_bank.webp", quality=91, method=5)
