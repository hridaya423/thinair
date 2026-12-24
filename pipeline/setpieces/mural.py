"""Paint the tunnel mural: a torchlight descent, as young people would spray and brush it on the wall.

python mural.py <out_dir>

Writes mural.webp (6144 x 768, 50 m x 6.25 m) and mural_flat.jpg (1600 px wide).
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

W, H = 6144, 768
M = W / 50.0
rng = np.random.default_rng(1964)

INDIGO = (28, 34, 84)
ULTRA = (38, 62, 140)
DEEP = (16, 20, 52)
VIOLET = (84, 56, 124)
TEAL = (34, 108, 132)
SKY_GLOW = (156, 78, 118)
CREAM = (248, 232, 196)
SNOW = (228, 232, 244)
LAVENDER = (150, 150, 204)
AMBER = (255, 172, 46)
YELLOW = (255, 220, 92)
ORANGE = (244, 108, 34)
RED = (206, 44, 40)
ROSE = (232, 112, 128)
OCHRE = (204, 140, 48)
GREEN = (64, 150, 98)
BLACK = (14, 13, 20)

COATS = [RED, ORANGE, OCHRE, (36, 160, 170), (182, 56, 132), CREAM, GREEN, (88, 120, 220)]


def smooth_noise(shape, cell, seed):
    g = np.random.default_rng(seed)
    small = g.random((shape[0] // cell + 3, shape[1] // cell + 3))
    return ndimage.zoom(small, cell, order=1)[:shape[0], :shape[1]]


BRISTLE = smooth_noise((256, 1024), 2, 5) * 0.45 + ndimage.zoom(rng.random((256, 24)), (1, 1024 / 24), order=1) * 0.55
SPECKLE = rng.random((1024, 1024))
canvas = np.zeros((H, W, 3))


def composite(y0, y1, x0, x1, alpha, colour):
    a = alpha[..., None]
    region = canvas[y0:y1, x0:x1]
    region += (np.asarray(colour, float) - region) * a


def bbox(pts, pad):
    x0 = max(0, int(pts[:, 0].min() - pad))
    y0 = max(0, int(pts[:, 1].min() - pad))
    x1 = min(W, int(pts[:, 0].max() + pad) + 1)
    y1 = min(H, int(pts[:, 1].max() + pad) + 1)
    return x0, y0, x1, y1


def curve(points, n=24):
    p = np.asarray(points, float)
    if len(p) < 3:
        return p
    p = np.concatenate([p[:1] * 2 - p[1:2], p, p[-1:] * 2 - p[-2:-1]])
    out = []
    per = max(2, n // (len(p) - 3))
    for i in range(1, len(p) - 2):
        a, b, c, d = p[i - 1], p[i], p[i + 1], p[i + 2]
        for t in np.linspace(0, 1, per, endpoint=False):
            out.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3))
    out.append(p[-2])
    return np.array(out)


def stroke(points, width, colour, alpha=1.0, bristle=0.55, taper=0.35, clip=None, smooth=True):
    pts = curve(points) if smooth else np.asarray(points, float)
    x0, y0, x1, y1 = bbox(pts, width)
    if x1 <= x0 or y1 <= y0:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    best = np.full(xx.shape, 1e9, np.float32)
    arc = np.zeros_like(best)
    side = np.zeros_like(best)
    seg = np.diff(pts, axis=0)
    lengths = np.maximum(np.hypot(seg[:, 0], seg[:, 1]), 1e-3)
    total = lengths.sum()
    start = 0.0
    for (ax, ay), (dx, dy), ln in zip(pts[:-1], seg, lengths):
        t = np.clip(((xx - ax) * dx + (yy - ay) * dy) / (ln * ln), 0, 1)
        ex, ey = xx - (ax + t * dx), yy - (ay + t * dy)
        d = np.hypot(ex, ey)
        near = d < best
        best = np.where(near, d, best)
        arc = np.where(near, start + t * ln, arc)
        side = np.where(near, np.sign(dx * ey - dy * ex) * d, side)
        start += ln
    s = arc / total
    profile = 1 - taper * np.abs(2 * s - 1) ** 2.5
    half = width * 0.5 * profile
    wobble = BRISTLE[(rng.integers(256) + (arc / 9).astype(int)) % 256, (arc * 0.6).astype(int) % 1024] - 0.5
    cover = np.clip(half + wobble * width * 0.1 - best + 0.7, 0, 1)
    row = (rng.integers(256) + ((side / width + 0.5) * min(width * 0.7, 90)).astype(int)) % 256
    hair = BRISTLE[row, (rng.integers(1024) + (arc * 0.35).astype(int)) % 1024]
    dry = np.clip((0.55 - hair) * 3.2, 0, 1) * bristle * (0.35 + 0.65 * s)
    a = cover * alpha * (1 - dry)
    if clip is not None:
        a = a * clip[y0:y1, x0:x1]
    tint = 1 + (hair - 0.5)[..., None] * 0.34 * bristle
    region = canvas[y0:y1, x0:x1]
    region += (np.clip(np.asarray(colour, float) * tint, 0, 255) - region) * a[..., None]


def polygon_mask(points, rough=5.0, softness=1.0):
    pts = np.asarray(points, float)
    dense = []
    for a, b in zip(pts, np.roll(pts, -1, 0)):
        n = max(2, int(np.hypot(*(b - a)) / 14))
        for t in np.linspace(0, 1, n, endpoint=False):
            dense.append(a + (b - a) * t + rng.normal(0, rough * 0.6, 2))
    img = Image.new("L", (W, H), 0)
    ImageDraw.Draw(img).polygon([tuple(p) for p in dense], fill=255)
    x0, y0, x1, y1 = bbox(np.array(dense), 8)
    mask = np.zeros((H, W), np.float32)
    mask[y0:y1, x0:x1] = ndimage.gaussian_filter(np.asarray(img, np.float32)[y0:y1, x0:x1] / 255, softness)
    return mask


def fill(points, colours, angle=0.1, width=34, rough=5.0, alpha=0.96):
    pts = np.asarray(points, float)
    mask = polygon_mask(pts, rough)
    x0, y0, x1, y1 = bbox(pts, 4)
    region = canvas[y0:y1, x0:x1]
    region += (np.asarray(colours[0], float) - region) * (mask[y0:y1, x0:x1] * alpha)[..., None]
    count = int((x1 - x0) * (y1 - y0) / (width * width * 2.2)) + 3
    direction = np.array([np.cos(angle), np.sin(angle)])
    for _ in range(count):
        c = np.array([rng.uniform(x0, x1), rng.uniform(y0, y1)])
        ln = width * rng.uniform(1.6, 4.0)
        bend = np.array([-direction[1], direction[0]]) * rng.normal(0, width * 0.25)
        colour = colours[rng.integers(len(colours))]
        stroke([c - direction * ln / 2, c + bend, c + direction * ln / 2], width * rng.uniform(0.6, 1.1), colour,
               alpha=rng.uniform(0.35, 0.75), clip=mask)
    return mask


def spray(x, y, radius, colour, alpha=0.6, dots=True, squash=1.0):
    pad = int(radius * 1.8)
    x0, x1 = max(0, int(x - pad)), min(W, int(x + pad))
    y0, y1 = max(0, int(y - pad)), min(H, int(y + pad))
    if x1 <= x0 or y1 <= y0:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1]
    r = np.hypot(xx - x, (yy - y) / squash) / radius
    soft = np.exp(-r * r * 2.2)
    grain = SPECKLE[(yy + int(x)) % 1024, (xx + int(y)) % 1024]
    a = soft * alpha * (0.72 + 0.56 * grain)
    if dots:
        a = np.maximum(a, ((grain > 0.985) & (r < 1.7)) * alpha * np.clip(1.6 - r, 0, 1))
    composite(y0, y1, x0, x1, np.clip(a, 0, 1), colour)


def disc(x, y, rx, ry, colour, alpha=1.0, rough=1.5):
    t = np.linspace(0, 2 * np.pi, 28, endpoint=False)
    pts = np.stack([x + np.cos(t) * rx, y + np.sin(t) * ry], 1)
    pad = 6
    x0, y0, x1, y1 = bbox(pts, pad)
    if x1 <= x0 or y1 <= y0:
        return
    img = Image.new("L", ((x1 - x0) * 2, (y1 - y0) * 2), 0)
    jitter = pts + rng.normal(0, rough * 0.5, pts.shape)
    ImageDraw.Draw(img).polygon([((px - x0) * 2, (py - y0) * 2) for px, py in jitter], fill=255)
    a = np.asarray(img.resize((x1 - x0, y1 - y0), Image.LANCZOS), float) / 255
    grain = SPECKLE[np.arange(y0, y1)[:, None] % 1024, np.arange(x0, x1)[None, :] % 1024]
    composite(y0, y1, x0, x1, a * alpha * (0.9 + 0.2 * grain).clip(0, 1), colour)


def drip(x, y, length, width, colour, alpha=0.85):
    stroke([(x, y), (x + rng.normal(0, 1.5), y + length * 0.5), (x + rng.normal(0, 2), y + length)], width, colour,
           alpha=alpha, bristle=0.1, taper=0.3)
    disc(x, y + length, width * 0.8, width, colour, alpha)


def sky():
    t = np.linspace(0, 1, H)[:, None, None]
    u = np.linspace(0, 1, W)[None, :, None]
    top = np.asarray(DEEP, float) * (1 - u) + np.asarray((26, 22, 66), float) * u
    mid = np.asarray(ULTRA, float)
    low = np.asarray(VIOLET, float) * (1 - u) + np.asarray(SKY_GLOW, float) * u
    canvas[:] = np.where(t < 0.55, top + (mid - top) * (t / 0.55), mid + (low - mid) * np.clip((t - 0.55) / 0.4, 0, 1))
    for _ in range(1100):
        x, y = rng.uniform(-100, W), rng.uniform(-20, H * 0.92)
        base = canvas[int(np.clip(y, 0, H - 1)), int(np.clip(x, 0, W - 1))].copy()
        colour = base * rng.uniform(0.72, 1.42) + rng.normal(0, 8, 3)
        if rng.random() < 0.12:
            colour = base * 0.45 + np.asarray([TEAL, VIOLET, SKY_GLOW][rng.integers(3)], float) * 0.55
        ln = rng.uniform(80, 280)
        wave = np.sin(x / 420.0) * 34
        stroke([(x, y), (x + ln * 0.5, y + wave * 0.3 + rng.normal(0, 14)), (x + ln, y + wave * 0.55)],
               rng.uniform(22, 58), np.clip(colour, 0, 255), alpha=rng.uniform(0.45, 0.85), bristle=0.75)
    for x, y, r, colour, a in ((5250, 620, 620, (255, 150, 80), 0.55), (4700, 690, 420, (236, 100, 110), 0.4),
                               (300, 520, 420, (214, 90, 120), 0.3), (2860, 330, 520, (126, 96, 214), 0.45),
                               (1760, 640, 500, (196, 86, 128), 0.28), (3900, 660, 460, (232, 112, 92), 0.3)):
        spray(x, y, r, colour, a, dots=False, squash=0.55)
    for path in ([(200, 210), (700, 90), (1250, 190), (1700, 110)], [(3500, 70), (4100, 190), (4700, 80), (5300, 150)]):
        for k in range(4):
            shifted = [(x + rng.normal(0, 30), y + k * 17 + rng.normal(0, 8)) for x, y in path]
            stroke(shifted, rng.uniform(6, 13), [TEAL, (96, 150, 204), VIOLET, CREAM][k], alpha=0.5, bristle=0.8, taper=0.9)


def star(x, y, r, colour):
    spray(x, y, r * 2.4, colour, 0.28)
    kind = rng.integers(3)
    turn = rng.uniform(0, 1.2)
    if kind == 0:
        pts = [(x + np.cos(turn + i * np.pi / 5) * r * (1 if i % 2 == 0 else 0.42),
                y + np.sin(turn + i * np.pi / 5) * r * (1 if i % 2 == 0 else 0.42)) for i in range(10)]
        fill(pts, [colour, YELLOW], width=r * 0.5, rough=1.2)
    else:
        for k in range(2 if kind == 1 else 3):
            a = turn + k * np.pi / (2 if kind == 1 else 3)
            d = np.array([np.cos(a), np.sin(a)]) * r
            stroke([(x - d[0], y - d[1]), (x, y), (x + d[0], y + d[1])], r * 0.3, colour, bristle=0.2, taper=1.0)


def stars():
    for _ in range(620):
        x, y = rng.uniform(0, W), rng.uniform(0, H * 0.62) ** 1.0
        disc(x, y, rng.uniform(1.2, 3.6), rng.uniform(1.2, 3.6), CREAM if rng.random() < 0.8 else YELLOW, rng.uniform(0.5, 1))
    for x in np.arange(110, W, 205):
        star(x + rng.normal(0, 60), rng.uniform(55, 300), rng.uniform(11, 27), CREAM if rng.random() < 0.6 else YELLOW)
    cx, cy = 1010, 150
    spray(cx, cy, 190, CREAM, 0.32)
    disc(cx, cy, 74, 74, CREAM)
    disc(cx + 36, cy - 18, 66, 66, (30, 44, 104))
    for _ in range(14):
        a = rng.uniform(1.4, 3.8)
        stroke([(cx + np.cos(a) * 68, cy + np.sin(a) * 68), (cx + np.cos(a + .35) * 60, cy + np.sin(a + .35) * 60)],
               9, YELLOW, alpha=0.6)


def ridge(points, colours, snow_depth, angle):
    base = [(points[-1][0], H + 30), (points[0][0], H + 30)]
    fill(list(points) + base, colours, angle=angle, width=40)
    for (ax, ay), (bx, by), (cx, cy) in zip(points[:-2], points[1:-1], points[2:]):
        if by < ay and by < cy:
            left = np.array([bx, by]) + (np.array([ax, ay]) - (bx, by)) * 0.33
            right = np.array([bx, by]) + (np.array([cx, cy]) - (bx, by)) * 0.33
            zig = [tuple(right)]
            for t in np.linspace(0.8, 0.2, 4):
                p = left + (right - left) * t
                zig.append((p[0] + rng.normal(0, 8), p[1] + (snow_depth if len(zig) % 2 else snow_depth * 0.35)))
            zig.append(tuple(left))
            fill([(bx, by)] + zig, [SNOW, CREAM, LAVENDER], angle=1.1, width=17, rough=3)
    for (ax, ay), (bx, by) in zip(points[:-1], points[1:]):
        stroke([(ax, ay), (bx, by)], 7, SNOW if by < ay else TEAL, alpha=0.75, bristle=0.7)


def sleeping_mountain():
    peak = (2860, 186)
    outline = [(1900, 720), (2150, 560), (2390, 420), (2560, 292), (2700, 226), peak, (3050, 214), (3210, 300),
               (3360, 420), (3600, 560), (3880, 730)]
    for (ax, ay), (bx, by) in zip(outline[:-1], outline[1:]):
        for t in np.linspace(0, 1, 5):
            spray(ax + (bx - ax) * t, ay + (by - ay) * t - 12, 44, (150, 120, 232), 0.22)
    fill(outline + [(3880, H + 30), (1900, H + 30)], [(70, 78, 158), (96, 82, 166), (52, 100, 156), (62, 62, 134)],
         angle=0.9, width=46)
    cap = [(2420, 398), (2560, 292), (2700, 226), peak, (3050, 214), (3210, 300), (3350, 410), (3270, 372),
           (3190, 420), (3110, 350), (3010, 372), (2930, 322), (2850, 356), (2760, 322), (2680, 390), (2590, 342), (2520, 410)]
    fill(cap, [SNOW, CREAM, (214, 214, 244)], angle=0.35, width=26, rough=4)
    for x, y in ((2680, 388), (3110, 352), (2520, 408)):
        drip(x, y - 6, rng.uniform(26, 60), 8, SNOW)
    ink = (22, 24, 66)
    for ex in (2718, 3040):
        stroke([(ex - 66, 408), (ex - 34, 438), (ex + 8, 448), (ex + 54, 428), (ex + 70, 402)], 17, ink, bristle=0.2)
        for k, dx in enumerate((-48, -16, 18, 50)):
            stroke([(ex + dx, 438 + (k in (1, 2)) * 9), (ex + dx * 1.34, 464 + (k in (1, 2)) * 12)], 9, ink, taper=0.8)
        stroke([(ex - 72, 370), (ex - 16, 352), (ex + 62, 364)], 13, (190, 182, 236), alpha=0.85, taper=0.8)
    stroke([(2886, 392), (2866, 478), (2856, 512), (2894, 526), (2926, 518)], 11, (196, 190, 240), alpha=0.9)
    stroke([(2786, 556), (2838, 586), (2896, 594), (2960, 580), (3004, 552)], 19, ink, bristle=0.25)
    stroke([(2812, 578), (2898, 610), (2978, 576)], 8, ROSE, alpha=0.8)
    for cheek in (2632, 3138):
        spray(cheek, 508, 66, ROSE, 0.72, squash=0.62)
        for k in range(3):
            stroke([(cheek - 30 + k * 28, 524), (cheek - 16 + k * 28, 496)], 6, (255, 176, 170), alpha=0.8)
    for x, y, r in ((3052, 586, 16), (3124, 546, 27), (3232, 490, 40)):
        for k in range(3):
            a = np.linspace(k, k + 4.4, 7)
            stroke([(x + np.cos(t) * r * (1 - k * .2), y + np.sin(t) * r * .75 * (1 - k * .2)) for t in a], 8,
                   (222, 226, 250), alpha=0.75, bristle=0.6)


def chalet(x, base, w, h, wall, lit=0.8):
    fill([(x, base), (x, base - h), (x + w, base - h), (x + w, base)], [wall, tuple(int(c * 0.72) for c in wall)],
         angle=1.57, width=16, rough=2)
    roof = [(x - 14, base - h + 6), (x + w / 2, base - h - w * 0.42), (x + w + 14, base - h + 6)]
    fill(roof, [(34, 22, 40), (58, 30, 48)], angle=0.6, width=12, rough=2)
    stroke(roof, 17, SNOW, bristle=0.3, taper=0.2, smooth=False)
    for _ in range(int(rng.integers(0, 3))):
        drip(rng.uniform(x, x + w), base - h + 2, rng.uniform(12, 30), 5, SNOW)
    cols, rows = max(2, int(w // 36)), max(1, int(h // 44))
    for i in range(cols):
        for j in range(rows):
            wx = x + (i + 0.5) * w / cols
            wy = base - h + (j + 0.55) * h / rows
            on = rng.random() < lit
            if on:
                spray(wx, wy, 27, AMBER, 0.5)
            colour = (YELLOW if rng.random() < 0.6 else AMBER) if on else (30, 40, 88)
            fill([(wx - 8, wy - 11), (wx + 8, wy - 11), (wx + 8, wy + 11), (wx - 8, wy + 11)], [colour], width=8, rough=1.0)
            stroke([(wx, wy - 11), (wx, wy + 11)], 2.6, (60, 30, 30), bristle=0)


def village():
    for x, base, w, h, wall in (
        (4720, 640, 120, 150, (150, 72, 44)), (4880, 610, 96, 210, (112, 52, 58)), (5200, 650, 150, 130, (176, 96, 46)),
        (5390, 600, 110, 240, (96, 54, 70)), (5545, 668, 160, 118, (158, 76, 40)), (5740, 624, 100, 182, (128, 60, 50)),
        (5870, 680, 170, 138, (172, 104, 52)), (4610, 700, 90, 92, (120, 66, 52)), (4930, 700, 130, 96, (168, 90, 48)),
    ):
        chalet(x, base, w, h, wall)
    fill([(5060, 660), (5060, 390), (5116, 390), (5116, 660)], [(196, 172, 156), (160, 136, 140)], angle=1.57, width=15, rough=2)
    fill([(5046, 394), (5088, 290), (5130, 394)], [(60, 34, 56)], width=12, rough=2)
    stroke([(5046, 394), (5088, 290), (5130, 394)], 12, SNOW, smooth=False)
    stroke([(5088, 290), (5088, 244)], 6, YELLOW)
    stroke([(5072, 262), (5104, 262)], 6, YELLOW)
    spray(5088, 448, 48, AMBER, 0.65)
    disc(5088, 448, 17, 26, YELLOW)
    disc(5088, 452, 7, 11, (130, 70, 30))
    deck = [(4420, 612), (4520, 592), (4640, 612)]
    stroke(deck, 20, (128, 70, 44))
    stroke([(x, y - 52) for x, y in deck], 18, (80, 36, 40))
    stroke([(x, y - 64) for x, y in deck], 10, SNOW)
    for x in np.linspace(4434, 4626, 7):
        stroke([(x, 556), (x, 608)], 6, (100, 52, 40))
    for x in np.linspace(4465, 4595, 4):
        spray(x, 578, 20, AMBER, 0.8)
        disc(x, 578, 5, 7, YELLOW)


def flame(x, y, size, facing=1):
    spray(x, y - size * 0.4, size * 3.4, ORANGE, 0.5)
    spray(x, y - size * 0.3, size * 1.6, AMBER, 0.55, dots=False)
    lean = -size * 0.9 * facing
    for colour, s in ((RED, 1.0), (ORANGE, 0.82), (AMBER, 0.62), (YELLOW, 0.42), (CREAM, 0.2)):
        k = size * s
        stroke([(x, y), (x + lean * 0.25 * s, y - k * 0.9), (x + lean * s + rng.normal(0, 2), y - k * 1.9)],
               k * 0.95, colour, bristle=0.15, taper=0.85)
    for _ in range(int(rng.integers(3, 8))):
        disc(x + lean * rng.uniform(0.5, 2.6), y - size * rng.uniform(1.2, 3.0), 2.4, 2.4, AMBER, 0.9)


def skier(x, y, size, coat, facing):
    lean = rng.uniform(0.08, 0.36)
    crouch = rng.uniform(0.0, 0.14)
    cheer = rng.random() < 0.14

    def p(u, v):
        return (x + u * size * facing, y + v * size)

    hip = p(-crouch * 0.6, -0.42 + crouch)
    neck = p(lean, -0.73 + crouch * 1.4)
    stroke([p(-0.46, 0.02), p(0.5, 0.08), p(0.64, -0.05)], size * 0.07, CREAM, bristle=0.1)
    for off in (-0.12, 0.15):
        stroke([hip, p(off + 0.14 + crouch * 0.5, -0.22), p(off, 0)], size * 0.13, BLACK, bristle=0.2)
    stroke([hip, neck], size * 0.3, coat, bristle=0.3, taper=0.15)
    hand = p(-0.36, -0.84)
    stroke([(neck[0], neck[1] + size * 0.06), p(-0.14, -0.62 + crouch), hand], size * 0.11, coat)
    if cheer:
        stroke([neck, p(lean + 0.2, -0.9), p(lean + 0.34, -1.08)], size * 0.1, coat)
    head = (neck[0] + size * 0.05 * facing, neck[1] - size * 0.15)
    disc(head[0], head[1], size * 0.13, size * 0.13, (240, 186, 150))
    cap = COATS[rng.integers(len(COATS))]
    stroke([(head[0] - size * 0.15, head[1] - size * 0.08), (head[0] + size * 0.02, head[1] - size * 0.2),
            (head[0] + size * 0.15, head[1] - size * 0.06)], size * 0.11, cap)
    if rng.random() < 0.3:
        stroke([neck, p(lean - 0.26, -0.7), p(lean - 0.5, -0.76)], size * 0.075, cap, taper=0.8)
    top = (hand[0] - size * 0.06 * facing, hand[1] - size * 0.16)
    stroke([hand, top], size * 0.07, (120, 70, 40))
    flame(top[0], top[1], size * rng.uniform(0.17, 0.25), facing)


PATH = [(60, 372), (360, 438), (640, 545), (430, 632), (760, 694), (1240, 632), (1640, 540), (1960, 636), (2330, 726),
        (2760, 744), (3200, 728), (3540, 640), (3340, 560), (3640, 500), (4020, 566), (4330, 680), (4700, 722), (5060, 712)]


def slopes():
    ridge([(-60, 430), (230, 330), (520, 520), (880, 398), (1180, 560), (1520, 432), (1840, 590), (2080, 700)],
          [(48, 56, 130), (74, 62, 140), (40, 78, 140)], 62, 0.8)
    ridge([(3560, 690), (3900, 390), (4190, 560), (4520, 370), (4860, 570), (5300, 436), (5720, 520), (6200, 380)],
          [(62, 54, 128), (100, 62, 134), (46, 66, 132)], 66, 2.3)
    sleeping_mountain()
    hill = [(-40, 640), (420, 590), (900, 700), (1500, 640), (2100, 716), (2700, 744), (3300, 720), (3900, 660),
            (4500, 716), (5200, 690), (6200, 712)]
    fill(hill + [(6200, H + 30), (-40, H + 30)], [LAVENDER, SNOW, (112, 128, 196), (186, 178, 226)], angle=0.06, width=34)
    for x in np.arange(90, W - 80, 67):
        if 2300 < x < 3500:
            continue
        x = x + rng.normal(0, 18)
        base = np.interp(x, [p[0] for p in hill], [p[1] for p in hill]) + rng.uniform(2, 40)
        tall = rng.uniform(46, 104)
        if rng.random() < 0.55:
            colour = [(14, 46, 62), (20, 66, 70), (26, 38, 70)][rng.integers(3)]
            for k in range(5):
                yy = base - tall * (0.12 + k * 0.19)
                half = tall * 0.3 * (1 - k * 0.17)
                stroke([(x - half, yy + 10), (x, yy - 10), (x + half, yy + 10)], 13, colour, taper=0.8, smooth=False)
            stroke([(x, base + 6), (x, base - tall)], 6, colour, taper=0.7)


def procession():
    pts = curve(PATH, 420)
    for width, colour, alpha in ((34, ORANGE, 0.20), (15, AMBER, 0.45), (5, CREAM, 0.7)):
        for i in range(0, len(pts) - 9, 7):
            stroke(pts[i:i + 10] + rng.normal(0, 1.6, (len(pts[i:i + 10]), 2)), width, colour, alpha=alpha, taper=0.2,
                   smooth=False)
    for i in range(0, len(pts), 5):
        spray(pts[i, 0], pts[i, 1] - 12, 92, (255, 138, 66), 0.075, dots=False, squash=0.5)
    seg = np.hypot(*np.diff(pts, axis=0).T)
    along = np.concatenate([[0], np.cumsum(seg)])
    s = 40.0
    while s < along[-1] - 60:
        x, y = np.interp(s, along, pts[:, 0]), np.interp(s, along, pts[:, 1])
        size = np.interp(y, [360, 730], [54, 96]) * rng.uniform(0.86, 1.14)
        facing = 1 if np.interp(s + 30, along, pts[:, 0]) >= np.interp(s - 30, along, pts[:, 0]) else -1
        if rng.random() < 0.16:
            size *= 0.66
        skier(x, y + 4, size, COATS[rng.integers(len(COATS))], facing)
        s += rng.uniform(92, 184)


def chough(x, y, span, tilt):
    ca, sa = np.cos(tilt), np.sin(tilt)

    def p(u, v):
        return (x + (u * ca - v * sa) * span, y + (u * sa + v * ca) * span)

    spray(x, y, span * 0.55, (110, 190, 210), 0.3, squash=0.6)
    sheen = [(20, 40, 74), (16, 14, 26), BLACK]
    for side, lift in ((-1, 1.0), (1, 0.82)):
        wing = [p(side * 0.05, -0.02), p(side * 0.2, -0.16 * lift), p(side * 0.36, -0.2 * lift), p(side * 0.5, -0.15 * lift),
                p(side * 0.44, -0.1 * lift), p(side * 0.52, -0.06 * lift), p(side * 0.41, -0.035), p(side * 0.45, 0.02),
                p(side * 0.3, 0.02), p(side * 0.24, 0.075), p(side * 0.06, 0.08)]
        fill(wing, sheen, angle=tilt - side * 0.45, width=span * 0.05, rough=2)
        stroke([p(side * 0.04, -0.02), p(side * 0.2, -0.16 * lift), p(side * 0.36, -0.2 * lift), p(side * 0.49, -0.155 * lift)],
               span * 0.014, (86, 170, 196), alpha=0.9)
        for k in range(4):
            stroke([p(side * (0.12 + k * 0.07), -0.08 * lift), p(side * (0.28 + k * 0.06), -0.045 * lift)], span * 0.012,
                   (60, 90, 150), alpha=0.8, taper=0.9)
    fill([p(-0.05, 0.04), p(-0.09, 0.27), p(0.0, 0.23), p(0.08, 0.28), p(0.05, 0.04)], sheen, angle=tilt + 1.5, width=span * 0.04, rough=2)
    disc(*p(0, 0.03), span * 0.1, span * 0.105, BLACK)
    disc(*p(0.02, -0.085), span * 0.072, span * 0.066, BLACK)
    stroke([p(-0.085, 0.0), p(-0.05, -0.05), p(-0.052, -0.105), p(-0.01, -0.148), p(0.045, -0.148)], span * 0.013,
           (96, 178, 204), alpha=0.85, taper=0.8)
    for k in range(3):
        stroke([p(-0.05 + k * 0.035, 0.02), p(-0.035 + k * 0.035, 0.085)], span * 0.012, (70, 96, 168), alpha=0.75, taper=0.9)
    fill([p(0.075, -0.105), p(0.17, -0.078), p(0.135, -0.052), p(0.078, -0.052)], [YELLOW, AMBER], width=span * 0.02, rough=1)
    disc(*p(0.045, -0.1), span * 0.017, span * 0.017, CREAM)
    disc(*p(0.049, -0.099), span * 0.008, span * 0.008, BLACK)
    for k in (-0.03, 0.035):
        stroke([p(k, 0.12), p(k + 0.01, 0.17), p(k + 0.035, 0.19)], span * 0.012, (232, 68, 40), smooth=False)


def handprint(x, y, size, colour, turn):
    ca, sa = np.cos(turn), np.sin(turn)

    def p(u, v):
        return (x + (u * ca - v * sa) * size, y + (u * sa + v * ca) * size)

    disc(*p(0, 0.12), size * 0.25, size * 0.29, colour, 0.86, rough=3)
    for u0, u1, v1 in ((-0.16, -0.29, -0.4), (-0.05, -0.09, -0.52), (0.07, 0.1, -0.5), (0.17, 0.27, -0.36), (-0.2, -0.46, 0.0)):
        stroke([p(u0, 0.05 if v1 < -0.1 else 0.22), p(u1, v1)], size * 0.115, colour, alpha=0.9, bristle=0.5, taper=0.1)
        disc(*p(u1, v1), size * 0.062, size * 0.062, colour, 0.9)


def hands():
    palette = [RED, ORANGE, YELLOW, (44, 172, 180), ROSE, GREEN, CREAM, (132, 96, 220)]
    for x0, x1, n in ((60, 620, 13), (1340, 1900, 6), (3760, 4340, 8), (5780, 6100, 6)):
        for _ in range(n):
            handprint(rng.uniform(x0, x1), rng.uniform(686, 738), rng.uniform(50, 78), palette[rng.integers(len(palette))],
                      rng.normal(0, 0.45))


def wear():
    for _ in range(70):
        x, y = rng.uniform(0, W), rng.uniform(30, 520)
        colour = canvas[int(y), int(x)].copy()
        if colour.sum() > 240:
            drip(x, y, rng.uniform(18, 90), rng.uniform(3, 6), colour, 0.75)
    grain = ndimage.gaussian_filter(rng.random((H, W)), 0.8)
    blotch = smooth_noise((H, W), 96, 21) * 0.6 + smooth_noise((H, W), 24, 22) * 0.4
    canvas[:] *= (0.92 + 0.16 * blotch + (grain - 0.5) * 0.3)[..., None]
    wall = np.array((142, 138, 130), float) * (0.8 + 0.3 * blotch + (grain - 0.5) * 0.45)[..., None]
    yy, xx = np.mgrid[0:H, 0:W]
    ragged = smooth_noise((H, W), 40, 23) * 60 + smooth_noise((H, W), 8, 24) * 18
    inside = np.minimum(np.minimum(xx * 0.55, (W - 1 - xx) * 0.55), np.minimum((yy - 2) * 1.9, (H - 2 - yy) * 2.6))
    bare = np.clip((ragged - inside) / 5, 0, 1)
    chips = np.clip((smooth_noise((H, W), 6, 25) + smooth_noise((H, W), 60, 26) - 1.66) * 14, 0, 1)
    bare = np.maximum(bare, chips * 0.9)
    canvas[:] += (wall - canvas) * bare[..., None]
    splash = np.clip((yy - 690) / 78, 0, 1) * np.clip((smooth_noise((H, W), 12, 27) - 0.25) * 1.8, 0, 1)
    canvas[:] += (np.array((176, 186, 196), float) - canvas) * (splash * 0.7)[..., None]
    for x in np.arange(0, W, 2.4 * M):
        x = int(x)
        canvas[:, max(0, x - 2):x + 2] *= 0.86


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    sky()
    stars()
    slopes()
    village()
    hands()
    procession()
    chough(1600, 246, 500, -0.12)
    chough(3900, 176, 230, 0.2)
    chough(4330, 250, 150, -0.25)
    wear()
    img = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8))
    img.save(out / "mural.webp", quality=90, method=6)
    flat = Image.new("RGB", (1600, 400))
    for row in range(2):
        half = img.crop((row * W // 2, 0, (row + 1) * W // 2, H))
        flat.paste(half.resize((1600, 400 // 2), Image.LANCZOS), (0, row * 200))
    flat.save(out / "mural_flat.jpg", quality=92)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
