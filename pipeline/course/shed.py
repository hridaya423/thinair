from PIL import Image, ImageDraw
from scipy.ndimage import map_coordinates
import numpy as np

rng = np.random.default_rng(1841)
h, w = 768, 1536
y, x = np.indices((h, w), dtype=np.float32)

def noise(nx, ny):
    return map_coordinates(rng.normal(size=(ny, nx)), [y * ny / h, x * nx / w], mode="grid-wrap", order=3)

grain = y + noise(5, 6) * 3.4 + noise(14, 22) * 0.57
knots = np.zeros_like(grain)
for i in range(25):
    a, b = rng.random(2) * (w, h)
    r = np.hypot((x - a) / 1.8, y - b)
    grain += (y - b) * np.exp(-r / 22) * 1.6
    knots += np.exp(-r / 10) * 0.7 + np.sin(r / 2) * np.exp(-r / 22) * 0.3

fine = rng.normal(size=(h, w))
fibre = np.sin(grain * 1.3 + noise(9, 260)) * 0.067 + np.sin(grain * 0.41) * 0.059
stain = noise(9, 56)
scars = np.maximum(noise(38, 468) - 1.64, 0)
value = 1 + fibre + noise(10, 317) * 0.12 + stain * 0.11 + fine * 0.067 - knots - scars * 0.22
timber = np.clip(value[:, :, None] * [126, 87, 60] + (stain + noise(3, 11))[:, :, None] * [2, 5, 8], 0, 255)
wood = Image.fromarray(np.uint8(timber))
pen = ImageDraw.Draw(wood, "RGBA")
for i in range(1240):
    a, b = rng.random(2) * (w, h)
    pen.line((a, b, a + rng.uniform(10, 330), b + rng.normal() * 5), (242, 211, 171, rng.integers(8, 83)), int(rng.integers(1, 3)))

letters = {
    "A": [[(0, 100), (37, 1), (45, 2), (71, 100)], [(15, 63), (62, 61)]],
    "R": [[(5, 100), (6, 4), (44, 3), (58, 10), (61, 28), (50, 44), (14, 50)], [(29, 48), (67, 100)]],
    "I": [[(7, 2), (58, 2)], [(33, 0), (30, 99)], [(5, 99), (58, 98)]],
    "V": [[(0, 0), (30, 101), (37, 100), (69, 1)]],
    "E": [[(65, 2), (6, 3), (6, 99), (66, 97)], [(4, 50), (55, 48)]],
    "1": [[(12, 30), (38, 0), (36, 100)], [(6, 99), (64, 98)]],
    "4": [[(42, 0), (0, 62), (70, 60)], [(51, 26), (50, 100)]],
    "7": [[(0, 2), (68, 1), (21, 101)], [(18, 54), (59, 54)]],
    "2": [[(0, 19), (16, 1), (48, 0), (61, 10), (61, 29), (5, 91), (3, 99), (65, 99)]],
}
letters["É"] = letters["E"] + [[(24, -12), (50, -26)]]
canvas = Image.new("RGB", (w, h), (240, 224, 184))
pen = ImageDraw.Draw(canvas)
red = (188, 39, 17)
ink = (19, 34, 41)

def word(text, left, top, scale, spacing):
    for i, ch in enumerate(text):
        dx = left + spacing * i
        dy = top + rng.uniform(-4, 4)
        tilt = rng.uniform(-0.04, 0.08)
        for path in letters[ch]:
            stroke = [(dx + (a - b * tilt + rng.uniform(-1, 1)) * scale, dy + (b + rng.uniform(-1, 1)) * scale) for a, b in path]
            for j in range(24):
                offset = rng.normal(size=2) * 2.8
                pen.line([(a + offset[0], b + offset[1]) for a, b in stroke], ink, width=int(scale * rng.uniform(5, 10)), joint="curve")

for v in [9, 282]:
    pen.rectangle((0, v, w, v + 9), red)
for a in [0, w - 153]:
    pen.rectangle((a, 0, a + 153, 303), red)
word("ARRIVÉE", 220, 79, 1.73, 163)
for i, num in enumerate(["41", "27", "17", "14"]):
    a = i * 384
    col = red if i % 2 == 0 else (23, 69, 106)
    for top, bottom in [(305, 381), (401, 410), (699, 718), (732, 767)]:
        pen.rectangle((a, top, a + 383, bottom), col)
    word(num, a + 43, 459, 1.9, 157)
weave = np.sin(x * 2.5) * 2 + np.sin(y * 2.4) * 2 + fine * 5 + noise(22, 16) * 5 + noise(86, 12) * 4
paint = np.asarray(canvas).astype(float) + weave[:, :, None] + 70 * np.maximum(fine[:, :, None] - 1.6, 0)
atlas = np.vstack((np.asarray(wood), np.clip(paint, 0, 255)))
Image.fromarray(np.uint8(atlas)).save("public/textures/course_shed.webp", quality=89, method=5)
