"""Paint the shared 2048 trim atlas: albedo, normal and ORM (occlusion, roughness, metalness).

python atlas.py <out_dir>
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from layout import BANDS, SHINGLE_COURSES, SIZE, SWATCHES

rng = np.random.default_rng(7)


def noise(h, w, cell_y, cell_x, seed):
    """Value noise, periodic in both directions."""
    g = np.random.default_rng(seed)
    ny, nx = max(1, round(h / cell_y)), max(1, round(w / cell_x))
    grid = g.random((ny, nx))
    y = np.arange(h) * ny / h
    x = np.arange(w) * nx / w
    yi, xi = y.astype(int), x.astype(int)
    fy, fx = y - yi, x - xi
    fy, fx = fy * fy * (3 - 2 * fy), fx * fx * (3 - 2 * fx)
    a = grid[yi][:, xi] * (1 - fx) + grid[yi][:, (xi + 1) % nx] * fx
    b = grid[(yi + 1) % ny][:, xi] * (1 - fx) + grid[(yi + 1) % ny][:, (xi + 1) % nx] * fx
    return a * (1 - fy[:, None]) + b * fy[:, None]


def fbm(h, w, cell, seed, octaves=4, stretch=1.0):
    total, amp, norm = 0.0, 1.0, 0.0
    for o in range(octaves):
        total = total + amp * noise(h, w, max(1, cell / 2 ** o), max(1, cell * stretch / 2 ** o), seed + o)
        norm += amp
        amp *= 0.55
    return total / norm


def mix(a, b, t):
    t = np.clip(t, 0, 1)[..., None]
    return a * (1 - t) + np.asarray(b, float) * t


def solid(h, w, colour):
    return np.ones((h, w, 3)) * np.asarray(colour, float)


def voronoi(h, w, cell_y, cell_x, seed, jitter=0.85):
    """Periodic cells: distance to the border between the two nearest seeds, and the nearest seed id."""
    g = np.random.default_rng(seed)
    ny, nx = max(1, round(h / cell_y)), max(1, round(w / cell_x))
    iy, ix = np.mgrid[0:ny, 0:nx]
    py = (iy + 0.5 + (g.random((ny, nx)) - 0.5) * jitter) * h / ny
    px = (ix + 0.5 + (ix * 0 + iy % 2) * 0.5 + (g.random((ny, nx)) - 0.5) * jitter) * w / nx
    pts = np.stack([py.ravel(), px.ravel()], 1)
    ids = np.arange(len(pts))
    tiled, tid = [], []
    for dy in (-h, 0, h):
        for dx in (-w, 0, w):
            tiled.append(pts + (dy, dx))
            tid.append(ids)
    tiled, tid = np.concatenate(tiled), np.concatenate(tid)
    from scipy.spatial import cKDTree

    yy, xx = np.mgrid[0:h, 0:w]
    warp_y = (fbm(h, w, 40, seed + 50) - 0.5) * cell_y * 0.35
    warp_x = (fbm(h, w, 40, seed + 60) - 0.5) * cell_y * 0.35
    q = np.stack([(yy + warp_y).ravel(), (xx + warp_x).ravel()], 1)
    d, i = cKDTree(tiled).query(q, k=2)
    return (d[:, 1] - d[:, 0]).reshape(h, w), tid[i[:, 0]].reshape(h, w)


def larch(h, w):
    boards = 6
    bh = h / boards
    yy, xx = np.mgrid[0:h, 0:w]
    row = (yy / bh).astype(int)
    tone = rng.random(boards)[row]
    grain = fbm(h, w, 6, 11, 4, stretch=40)
    streak = fbm(h, w, 3, 12, 3, stretch=120)
    weather = fbm(h, w, 90, 13, 4)
    col = solid(h, w, (66, 44, 32))
    col = mix(col, (104, 72, 50), (grain - 0.38) * 2.4)
    col = mix(col, (40, 26, 20), (0.46 - streak) * 4)
    col = mix(col, (118, 108, 96), (weather - 0.57) * 1.6)
    col *= (0.78 + 0.4 * tone)[..., None]
    local = (yy % bh) / bh
    gap = np.minimum(local, 1 - local) * bh
    height = np.clip(gap / 4, 0, 1) * 6 + grain * 1.6 + local * 2
    joints = np.zeros((h, w), bool)
    for r in range(boards):
        for x in rng.integers(0, w, 3):
            joints |= (row == r) & (np.abs(xx - x) < 2)
            for off in (-12, 12):
                nail = (xx - (x + off)) ** 2 + (yy - (r + 0.5) * bh) ** 2
                col = mix(col, (34, 30, 30), (nail < 12) * 0.9)
    height[joints] = 0
    col = mix(col, (20, 13, 10), (gap < 2.2) | joints)
    knots, kid = voronoi(h, w, bh, 260, 14)
    dots = fbm(h, w, 8, 15)
    spot = (noise(h, w, 14, 34, 16) > 0.86) & (gap > 5)
    col = mix(col, (38, 22, 14), spot * 0.8)
    return col, height, 0.72 + 0.2 * dots, 0.0


def shingle(h, w):
    ch = h / SHINGLE_COURSES
    yy, xx = np.mgrid[0:h, 0:w]
    course = np.minimum((yy / ch).astype(int), SHINGLE_COURSES - 1)
    local = yy / ch - course
    col = solid(h, w, (0, 0, 0))
    height = np.zeros((h, w))
    base = np.array([(104, 96, 88), (128, 118, 106), (92, 74, 60), (146, 136, 122), (78, 68, 62)], float)
    for c in range(SHINGLE_COURSES):
        edges = [0]
        while edges[-1] < w - 70:
            edges.append(edges[-1] + int(rng.integers(30, 62)))
        edges.append(w)
        offset = int(rng.integers(0, 40))
        ids = np.searchsorted(edges, (xx[0] + offset) % w, side="right") - 1
        lo = np.array(edges)[ids]
        hi = np.array(edges)[ids + 1]
        px = (xx[0] + offset) % w
        side = np.minimum(px - lo, hi - px)
        tone = base[rng.integers(0, len(base), len(edges))][ids]
        drop = rng.random(len(edges))[ids] * 0.14
        rows = course == c
        r = local[rows].reshape(-1, w)
        colc = np.broadcast_to(tone, (len(r), w, 3)).copy()
        colc[:] *= (0.82 + 0.3 * r)[..., None]
        notch = (side < 2.0)
        colc = np.where(notch[None, :, None], colc * 0.38, colc)
        tail = r > 0.93 - drop[None, :]
        colc = np.where(tail[..., None], colc * 0.42, colc)
        col[rows] = colc.reshape(-1, 3)
        height[rows] = (np.where(tail, 1.0, 3 + r * 8) * np.where(notch[None, :], 0.3, 1.0)).reshape(-1)
    grain = fbm(h, w, 5, 21, 3, stretch=0.12)
    moss = fbm(h, w, 130, 22, 4)
    col *= (0.74 + 0.52 * grain)[..., None]
    col = mix(col, (62, 56, 50), (moss - 0.55) * 2.5)
    col = mix(col, (170, 160, 146), (0.34 - moss) * 1.4)
    return col, height + grain * 2, 0.82 + 0.1 * grain, 0.0


def stone(h, w):
    gap, cell = voronoi(h, w, 82, 138, 31)
    tone = np.array([(128, 124, 117), (146, 138, 124), (102, 102, 100), (160, 150, 132), (116, 106, 94)], float)
    col = tone[rng.integers(0, len(tone), cell.max() + 1)][cell]
    big = fbm(h, w, 60, 32, 5)
    fine = fbm(h, w, 7, 33, 3)
    col *= (0.62 + 0.55 * big + 0.28 * fine)[..., None]
    lichen = fbm(h, w, 30, 34, 4)
    col = mix(col, (168, 166, 128), (lichen - 0.66) * 6)
    col = mix(col, (88, 82, 70), (0.3 - lichen) * 3)
    mortar = gap < 8 + (fine - 0.5) * 9
    col = np.where(mortar[..., None], solid(h, w, (158, 150, 136)) * (0.5 + 0.5 * fine)[..., None], col)
    shadow = (gap >= 7) & (gap < 13)
    col = mix(col, (34, 32, 30), shadow * 0.55)
    height = np.where(mortar, fine * 3, 8 + np.clip(gap, 0, 30) * 0.45 + big * 12 + fine * 3)
    return col, height, 0.9 - 0.08 * fine, 0.0


def concrete(h, w):
    yy, xx = np.mgrid[0:h, 0:w]
    boards = 9
    bh = h / boards
    row = (yy / bh).astype(int)
    tone = rng.random(boards)[row]
    cloud = fbm(h, w, 120, 41, 5)
    grain = fbm(h, w, 4, 42, 3, stretch=30)
    pits = noise(h, w, 4, 4, 43) > 0.9
    col = solid(h, w, (150, 146, 138))
    col *= (0.84 + 0.2 * cloud + 0.1 * tone + 0.1 * grain)[..., None]
    drips = fbm(h, w, 90, 44, 4, stretch=0.06)
    col = mix(col, (96, 90, 82), (drips - 0.58) * 2.4)
    col = mix(col, (126, 104, 82), (fbm(h, w, 70, 45) - 0.68) * 3)
    seam = (yy % bh < 2) | (xx % 512 < 3)
    col = mix(col, (92, 88, 80), seam * 0.36)
    col = mix(col, (64, 60, 56), pits * 0.5)
    for x in range(128, w, 256):
        for y in (h * 0.25, h * 0.75):
            tie = (xx - x) ** 2 + (yy - y) ** 2
            col = mix(col, (66, 60, 54), (tie < 30) * 0.85)
    height = 6 + grain * 2 + tone * 1.5 - seam * 1.4 - pits * 3
    return col, height, 0.86 + 0.1 * grain, 0.0


def steel(h, w):
    yy, xx = np.mgrid[0:h, 0:w]
    period = w / round(w / 30)
    wave = np.sin(xx * 2 * np.pi / period)
    cloud = fbm(h, w, 100, 51, 5)
    col = solid(h, w, (136, 142, 146))
    col *= (0.86 + 0.26 * cloud)[..., None]
    spangle, cell = voronoi(h, w, 22, 22, 52)
    col *= (0.93 + 0.14 * rng.random(cell.max() + 1)[cell])[..., None]
    rust = fbm(h, w, 46, 53, 5) + 0.2 * fbm(h, w, 60, 54, 3, stretch=0.1)
    col = mix(col, (128, 76, 44), (rust - 0.72) * 5)
    col = mix(col, (54, 52, 52), (0.34 - fbm(h, w, 80, 55, 4, stretch=0.2)) * 2.5)
    col *= (0.9 + 0.1 * wave)[..., None]
    height = 8 + wave * 7
    for y in (10, h - 10):
        for x in range(int(period // 2), w, int(period * 3)):
            bolt = (xx - x) ** 2 + (yy - y) ** 2
            col = mix(col, (74, 70, 66), (bolt < 26) * 0.9)
            height = np.where(bolt < 26, 17, height)
    rough = 0.48 + 0.4 * np.clip((rust - 0.7) * 5, 0, 1)
    metal = 0.75 * (1 - np.clip((rust - 0.7) * 5, 0, 1))
    return col, height, rough, metal


def rock(h, w):
    big = fbm(h, w, 90, 61, 6)
    ridged = 1 - np.abs(fbm(h, w, 60, 62, 5) - 0.5) * 2
    fine = fbm(h, w, 6, 63, 3)
    col = solid(h, w, (118, 116, 112))
    col = mix(col, (148, 138, 122), (fbm(h, w, 160, 64) - 0.45) * 3)
    col *= (0.6 + 0.6 * big + 0.3 * fine)[..., None]
    col = mix(col, (58, 56, 54), (ridged - 0.93) * 6)
    col = mix(col, (172, 170, 136), (fbm(h, w, 26, 65, 4) - 0.68) * 6)
    col = mix(col, (214, 212, 204), (noise(h, w, 3, 3, 66) - 0.83) * 5)
    height = big * 26 + fine * 5 - np.clip((ridged - 0.9) * 10, 0, 1) * 5
    return col, height, 0.9 - 0.1 * fine, 0.0


def snow(h, w):
    drift = fbm(h, w, 70, 71, 5, stretch=2.5)
    fine = fbm(h, w, 5, 72, 3)
    col = solid(h, w, (226, 233, 240))
    col = mix(col, (207, 220, 236), (0.5 - drift) * 2.2)
    col = mix(col, (240, 242, 244), (drift - 0.55) * 2.5)
    col *= (0.975 + 0.05 * fine)[..., None]
    col = mix(col, (255, 255, 255), (noise(h, w, 2, 2, 73) - 0.9) * 8)
    height = drift * 14 + fine * 1.8
    return col, height, 0.62 + 0.2 * fine, 0.0


def iron(h, w):
    cloud = fbm(h, w, 40, 81, 5)
    fine = fbm(h, w, 4, 82, 3)
    col = solid(h, w, (44, 43, 44)) * (0.75 + 0.5 * cloud + 0.25 * fine)[..., None]
    rust = fbm(h, w, 26, 83, 5)
    col = mix(col, (112, 66, 38), (rust - 0.6) * 4)
    worn = fbm(h, w, 12, 84, 3, stretch=6)
    col = mix(col, (118, 116, 114), (worn - 0.7) * 4)
    return col, fine * 3 + cloud * 3, 0.45 + 0.4 * np.clip((rust - 0.58) * 4, 0, 1), 0.85 - 0.6 * np.clip((rust - 0.58) * 4, 0, 1)


def bronze(h, w):
    cloud = fbm(h, w, 30, 91, 5)
    drip = fbm(h, w, 30, 92, 4, stretch=0.15)
    col = solid(h, w, (158, 112, 56)) * (0.78 + 0.44 * cloud)[..., None]
    col = mix(col, (74, 132, 108), (drip - 0.57) * 4)
    col = mix(col, (214, 170, 96), (fbm(h, w, 14, 93, 3) - 0.66) * 4)
    return col, cloud * 3, 0.34 + 0.4 * np.clip((drip - 0.55) * 4, 0, 1), 0.9


def swatch(h, w):
    base = {
        "glass_red": (158, 34, 30), "glass_amber": (222, 138, 30), "glass_blue": (32, 70, 158),
        "glass_green": (30, 118, 86), "glass_violet": (96, 46, 128), "glass_dark": (26, 38, 52),
        "ribbon": (178, 22, 30), "brass": (188, 150, 72), "clockface": (214, 206, 184), "skiwood": (158, 98, 48),
        "lampglass": (236, 190, 112), "rope": (84, 80, 74), "ice": (190, 218, 234), "black": (18, 17, 18),
        "soot": (40, 36, 34), "skiblue": (42, 84, 122),
    }
    col = solid(h, w, (0, 0, 0))
    height = np.zeros((h, w))
    rough = np.full((h, w), 0.6)
    metal = np.zeros((h, w))
    cell = w / len(SWATCHES)
    cloud = fbm(h, w, 24, 95, 4)
    fine = fbm(h, w, 4, 96, 3)
    for i, name in enumerate(SWATCHES):
        sl = slice(int(i * cell), int((i + 1) * cell))
        col[:, sl] = base[name]
        soft = 0.25 if name == "glass_dark" else 1.0
        col[:, sl] *= (0.95 + soft * (0.3 * cloud[:, sl] + 0.14 * fine[:, sl] - 0.15))[..., None]
        if name.startswith("glass"):
            rough[:, sl] = 0.12 + 0.25 * soft * fine[:, sl]
            height[:, sl] = cloud[:, sl] * 7 * soft
        if name in ("brass",):
            rough[:, sl], metal[:, sl] = 0.35, 0.9
        if name == "ice":
            rough[:, sl] = 0.1
    return col, height, rough, metal


def normal_map(height):
    """OpenGL convention: +X right, +Y up in the image."""
    h = ndimage.gaussian_filter(height, 0.7, mode="wrap")
    dx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * 0.5
    dy = (np.roll(h, 1, 0) - np.roll(h, -1, 0)) * 0.5
    n = np.stack([-dx * 0.55, -dy * 0.55, np.ones_like(h)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return (n * 0.5 + 0.5) * 255


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    albedo = np.zeros((SIZE, SIZE, 3))
    normal = np.zeros((SIZE, SIZE, 3))
    orm = np.zeros((SIZE, SIZE, 3))
    for name, (y0, h, _) in BANDS.items():
        col, height, rough, metal = globals()[name](h, SIZE)
        height = np.broadcast_to(height, (h, SIZE)).astype(float)
        cavity = np.clip(1 + (height - ndimage.gaussian_filter(height, 6, mode="wrap")) * 0.09, 0.45, 1)
        albedo[y0:y0 + h] = col
        normal[y0:y0 + h] = normal_map(height)
        orm[y0:y0 + h, :, 0] = cavity * 255
        orm[y0:y0 + h, :, 1] = np.clip(np.broadcast_to(rough, (h, SIZE)), 0, 1) * 255
        orm[y0:y0 + h, :, 2] = np.clip(np.broadcast_to(metal, (h, SIZE)), 0, 1) * 255
    for name, data in (("atlas_albedo", albedo), ("atlas_normal", normal), ("atlas_orm", orm)):
        Image.fromarray(np.clip(data, 0, 255).astype(np.uint8)).save(out / f"{name}.png")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
