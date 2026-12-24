import numpy as np
import bpy

from glyphs import stroke_field

SIZE = 2048
PX_PER_M = SIZE / 3.0
EDGE = 16
PAD = 4

BAND_HEIGHTS = [
    ('wood_raw', 144), ('wood_grey', 112), ('wood_dark', 96), ('wood_red', 144), ('end_grain', 112),
    ('bark', 96), ('galv', 128), ('iron', 96), ('paint_red', 128), ('vermilion', 64), ('cream', 96),
    ('teal', 48), ('rubber', 64), ('brass', 96), ('rope', 48), ('concrete', 112), ('corrugated', 112),
    ('decals', 160), ('knit', 96), ('blanket', 96),
]

SIGN_M = 1.22
CLOTH_PX = 1100
DECALS = {'veille': (0, 512), 'refuge': (512, 512), 'lac': (1024, 384), 'n19': (1408, 384), 'plate': (1792, 256)}


def _bands():
    out, y = {}, 0
    for name, h in BAND_HEIGHTS:
        out[name] = (y, h)
        y += h
    assert y == SIZE, y
    return out


BANDS = _bands()


def lattice(w, h, cw, ch, seed):
    nx, ny = max(1, round(w / cw)), max(1, round(h / ch))
    g = np.random.default_rng(seed).random((ny, nx)).astype(np.float32)
    x = np.arange(w, dtype=np.float32) * nx / w
    y = np.arange(h, dtype=np.float32) * ny / h
    ix, iy = x.astype(int), y.astype(int)
    fx, fy = x - ix, y - iy
    fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    ix1, iy1 = (ix + 1) % nx, (iy + 1) % ny
    top = g[iy][:, ix] * (1 - fx) + g[iy][:, ix1] * fx
    bot = g[iy1][:, ix] * (1 - fx) + g[iy1][:, ix1] * fx
    return top * (1 - fy)[:, None] + bot * fy[:, None]


def fbm(w, h, cw, ch, seed, octaves=4):
    total, amp, norm = 0, 1.0, 0.0
    for o in range(octaves):
        total = total + amp * lattice(w, h, max(1, cw / 2 ** o), max(1, ch / 2 ** o), seed + 31 * o)
        norm += amp
        amp *= 0.55
    return total / norm


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def mix(a, b, t):
    return a + (np.asarray(b, np.float32) - a) * t[..., None]


def flat(h, w, rgb):
    return np.ones((h, w, 3), np.float32) * np.asarray(rgb, np.float32)


class Layer:
    def __init__(self, w, h, rgb, rough, metal=0.0):
        self.col = flat(h, w, rgb)
        self.height = np.zeros((h, w), np.float32)
        self.rough = np.full((h, w), rough, np.float32)
        self.metal = np.full((h, w), metal, np.float32)
        self.cavity = np.ones((h, w), np.float32)
        self.w, self.h = w, h


def wood(w, h, seed, base, dark, rough=0.78, knots=5):
    l = Layer(w, h, base, rough)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    warp = (fbm(w, h, 420, 60, seed) - 0.5) * 34 + (fbm(w, h, 90, 30, seed + 1) - 0.5) * 7
    rng = np.random.default_rng(seed)
    knot_mask = np.zeros((h, w), np.float32)
    for _ in range(knots):
        kx, ky = rng.uniform(0, w), rng.uniform(EDGE, h)
        rx, ry = rng.uniform(16, 34), rng.uniform(7, 13)
        dx = (xx - kx + w / 2) % w - w / 2
        d = np.sqrt((dx / rx) ** 2 + ((yy - ky) / ry) ** 2)
        warp += np.sign(yy - ky) * ry * 1.6 * np.exp(-((dx / (rx * 3)) ** 2)) * np.exp(-np.abs(yy - ky) / (ry * 4))
        knot_mask = np.maximum(knot_mask, smooth(1.15, 0.6, d))
    phase = (yy + warp) / 9.0 + fbm(w, h, 600, 18, seed + 2) * 5
    ring = 0.5 + 0.5 * np.cos(phase * 2 * np.pi)
    late = ring ** 5
    fibre = fbm(w, h, 120, 2, seed + 3, 3) - 0.5
    tone = fbm(w, h, 700, 70, seed + 4) - 0.5
    l.col = mix(l.col, dark, np.clip(late * 0.75, 0, 1))
    l.col *= (1 + fibre * 0.38 + tone * 0.35)[..., None]
    checks = smooth(0.72, 0.80, lattice(w, h, 190, 3, seed + 5)) * smooth(0.45, 0.6, lattice(w, h, 260, 40, seed + 6))
    l.col = mix(l.col, np.asarray(dark) * 0.35, checks)
    l.col = mix(l.col, np.asarray(dark) * 0.75, knot_mask * 0.9)
    l.height = late * 0.6 + fibre * 0.7 - checks * 2.2 + knot_mask * 0.5
    l.cavity = 1 - checks * 0.6
    l.rough = np.clip(rough + checks * 0.15 - late * 0.08, 0, 1)
    return l


def edge_wear(l, colour, rough, metal, seed, strength=1.0):
    m = strength * smooth(0.32, 0.55, fbm(l.w, l.h, 60, 6, seed))
    m[EDGE:] = 0
    l.col = mix(l.col, colour, m)
    l.rough = l.rough * (1 - m) + rough * m
    l.metal = l.metal * (1 - m) + metal * m


def paint(w, h, seed, rgb, under, rough=0.42, chips=0.66, grain=0.0):
    l = Layer(w, h, rgb, rough)
    tone = fbm(w, h, 300, 120, seed) - 0.5
    dirt = smooth(0.5, 0.8, fbm(w, h, 160, 24, seed + 1))
    chip = smooth(chips, chips + 0.025, fbm(w, h, 70, 26, seed + 2, 5))
    scratch = smooth(0.80, 0.86, lattice(w, h, 110, 2, seed + 3)) * smooth(0.5, 0.65, lattice(w, h, 90, 30, seed + 4))
    l.col *= (1 + tone * 0.28 - dirt * 0.18)[..., None]
    l.col = mix(l.col, np.asarray(rgb) * 1.5 + 0.08, scratch * 0.7)
    l.col = mix(l.col, under, chip)
    l.height = -chip * 1.2 - scratch * 0.3 + (fbm(w, h, 14, 14, seed + 5) - 0.5) * 0.25
    if grain:
        g = fbm(w, h, 200, 5, seed + 6) - 0.5
        l.height += g * grain * 3
        l.col *= (1 + g * grain)[..., None]
    l.rough = np.clip(rough + dirt * 0.25 + chip * 0.3, 0, 1)
    edge_wear(l, under, 0.6, 0.0, seed + 7)
    return l


def galvanized(w, h, seed):
    l = Layer(w, h, (0.47, 0.50, 0.52), 0.42, 0.85)
    rng = np.random.default_rng(seed)
    n = 900
    cx, cy = rng.uniform(0, w, n), rng.uniform(0, h, n)
    shade = rng.uniform(-1, 1, n)
    best = np.full((h, w), 1e9, np.float32)
    val = np.zeros((h, w), np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    for i in range(n):
        x0, x1 = int(cx[i]) - 70, int(cx[i]) + 71
        cols = np.arange(x0, x1) % w
        y0, y1 = max(0, int(cy[i]) - 45), min(h, int(cy[i]) + 46)
        if y1 <= y0:
            continue
        d = (np.arange(x0, x1) - cx[i])[None, :] ** 2 + (np.arange(y0, y1) - cy[i])[:, None] ** 2
        sub = best[y0:y1][:, cols]
        near = d < sub
        best[np.ix_(range(y0, y1), cols)] = np.where(near, d, sub)
        val[np.ix_(range(y0, y1), cols)] = np.where(near, shade[i], val[np.ix_(range(y0, y1), cols)])
    streak = smooth(0.55, 0.85, fbm(w, h, 26, 140, seed + 1))
    rust = smooth(0.70, 0.82, fbm(w, h, 80, 30, seed + 2, 5))
    l.col *= (1 + val * 0.09 - streak * 0.14)[..., None]
    l.col = mix(l.col, (0.36, 0.21, 0.12), rust * 0.8)
    l.rough = np.clip(0.40 + val * 0.08 + rust * 0.4 + streak * 0.1, 0, 1)
    l.metal = 0.85 * (1 - rust * 0.8)
    l.height = (fbm(w, h, 12, 12, seed + 3) - 0.5) * 0.4 - rust * 0.4
    edge_wear(l, (0.74, 0.76, 0.78), 0.3, 0.95, seed + 4, 0.8)
    return l


def iron(w, h, seed):
    l = Layer(w, h, (0.13, 0.125, 0.12), 0.55, 0.7)
    rust = smooth(0.55, 0.75, fbm(w, h, 90, 40, seed, 5))
    hammer = fbm(w, h, 34, 30, seed + 1, 2)
    l.col = mix(l.col, (0.27, 0.14, 0.07), rust)
    l.col *= (1 + (fbm(w, h, 8, 8, seed + 2) - 0.5) * 0.35)[..., None]
    l.rough = 0.45 + rust * 0.4 + (hammer - 0.5) * 0.3
    l.metal = 0.75 * (1 - rust * 0.7)
    l.height = (hammer - 0.5) * 3.0
    edge_wear(l, (0.36, 0.35, 0.34), 0.35, 0.9, seed + 3)
    return l


def brass(w, h, seed):
    l = Layer(w, h, (0.80, 0.60, 0.27), 0.30, 1.0)
    tarnish = smooth(0.45, 0.8, fbm(w, h, 120, 40, seed, 5))
    verd = smooth(0.74, 0.86, fbm(w, h, 45, 20, seed + 1, 5))
    brush = lattice(w, h, 40, 2, seed + 2) - 0.5
    l.col = mix(l.col, (0.36, 0.23, 0.10), tarnish * 0.85)
    l.col = mix(l.col, (0.22, 0.36, 0.30), verd * 0.55)
    l.col *= (1 + brush * 0.14)[..., None]
    l.rough = np.clip(0.24 + tarnish * 0.28 + verd * 0.3, 0, 1)
    l.metal = 1.0 - verd * 0.6
    l.height = brush * 0.25 + (fbm(w, h, 30, 30, seed + 3) - 0.5) * 0.6
    edge_wear(l, (0.97, 0.80, 0.45), 0.2, 1.0, seed + 4)
    return l


def rope(w, h, seed):
    l = Layer(w, h, (0.66, 0.55, 0.37), 0.9)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    period = w / 128
    strand = 0.5 + 0.5 * np.cos(2 * np.pi * ((xx + yy * 1.6) / period))
    fuzz = fbm(w, h, 4, 3, seed) - 0.5
    l.col *= (0.55 + 0.55 * strand ** 0.6 + fuzz * 0.45)[..., None]
    l.height = strand ** 0.5 * 4 + fuzz * 1.5
    l.cavity = 0.55 + 0.45 * strand
    return l


def concrete(w, h, seed):
    l = Layer(w, h, (0.52, 0.505, 0.475), 0.9)
    blot = fbm(w, h, 180, 90, seed) - 0.5
    grit = fbm(w, h, 5, 5, seed + 1) - 0.5
    pores = smooth(0.76, 0.84, lattice(w, h, 7, 7, seed + 2))
    streak = smooth(0.55, 0.8, fbm(w, h, 22, 120, seed + 3))
    l.col *= (1 + blot * 0.38 + grit * 0.34 - pores * 0.45 - streak * 0.05)[..., None]
    l.height = grit * 1.6 - pores * 1.5 + blot
    edge_wear(l, (0.62, 0.60, 0.56), 0.9, 0.0, seed + 4)
    return l


def corrugated(w, h, seed):
    l = galvanized(w, h, seed)
    l.col = mix(l.col, (0.34, 0.33, 0.32), np.full((h, w), 0.35, np.float32))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    wave = np.cos(2 * np.pi * xx / (w / 40))
    rust = smooth(0.56, 0.78, fbm(w, h, 30, 90, seed + 9, 5))
    l.col = mix(l.col, (0.38, 0.19, 0.09), rust * 0.85)
    l.col *= (0.90 + 0.14 * wave)[..., None]
    l.metal = l.metal * (1 - rust * 0.7)
    l.rough = np.clip(l.rough + rust * 0.3, 0, 1)
    l.height = wave * 9.0
    l.cavity = 0.8 + 0.2 * (wave * 0.5 + 0.5)
    return l


def rubber(w, h, seed):
    l = Layer(w, h, (0.075, 0.075, 0.08), 0.85)
    g = fbm(w, h, 10, 10, seed) - 0.5
    dust = smooth(0.55, 0.8, fbm(w, h, 120, 40, seed + 1))
    l.col *= (1 + g * 0.6)[..., None]
    l.col = mix(l.col, (0.30, 0.30, 0.31), dust * 0.4)
    l.height = g * 1.5
    edge_wear(l, (0.19, 0.19, 0.20), 0.7, 0.0, seed + 2)
    return l


def bark(w, h, seed):
    l = Layer(w, h, (0.36, 0.23, 0.16), 0.95)
    plate = fbm(w, h, 60, 14, seed, 4)
    furrow = smooth(0.14, 0.0, np.abs(plate - 0.5))
    fine = fbm(w, h, 8, 4, seed + 1) - 0.5
    l.col *= (0.75 + plate * 0.6 + fine * 0.4)[..., None]
    l.col = mix(l.col, (0.09, 0.055, 0.04), furrow * 0.85)
    l.height = plate * 6 - furrow * 3 + fine * 2
    l.cavity = 1 - furrow * 0.55
    return l


def end_grain(w, h, seed):
    l = Layer(w, h, (0.62, 0.45, 0.27), 0.85)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rng = np.random.default_rng(seed)
    n = w // h
    for i in range(n):
        x0 = i * h
        sx, sy = xx[:, x0:x0 + h] - x0, yy[:, x0:x0 + h]
        cx, cy = h / 2 + rng.uniform(-12, 12), h / 2 + rng.uniform(-12, 12)
        ang = np.arctan2(sy - cy, sx - cx)
        r = np.hypot(sx - cx, sy - cy) + (fbm(h, h, 30, 30, seed + i) - 0.5) * 9
        ring = (0.5 + 0.5 * np.cos(r * 2 * np.pi / rng.uniform(7, 10))) ** 3
        crack = np.zeros_like(r)
        for _ in range(3):
            a0 = rng.uniform(-np.pi, np.pi)
            da = np.abs((ang - a0 + np.pi) % (2 * np.pi) - np.pi)
            crack = np.maximum(crack, smooth(2.4, 0.6, da * r) * smooth(5, 20, r))
        col = mix(l.col[:, x0:x0 + h] * rng.uniform(0.85, 1.1), (0.33, 0.20, 0.10), ring * 0.8)
        col = mix(col, (0.12, 0.08, 0.05), crack)
        col = mix(col, (0.28, 0.17, 0.10), smooth(h * 0.46, h * 0.5, r))
        l.col[:, x0:x0 + h] = col
        l.height[:, x0:x0 + h] = ring * 0.8 - crack * 3
        l.cavity[:, x0:x0 + h] = 1 - crack * 0.6
    return l


def knit(w, h, seed):
    l = Layer(w, h, (0.62, 0.09, 0.06), 0.95)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    stripe = ((xx // 64) % 4).astype(int)
    colours = np.array([(0.66, 0.10, 0.06), (0.88, 0.82, 0.68), (0.66, 0.10, 0.06), (0.10, 0.25, 0.30)], np.float32)
    l.col = colours[stripe]
    cell = 8.0
    fx, fy = (xx % cell) / cell, (yy % cell) / cell
    v = 1 - np.abs(((fy + np.abs(fx - 0.5) * 1.3) % 1.0) - 0.5) * 2
    l.col = l.col * (0.6 + 0.55 * v + (fbm(w, h, 3, 3, seed) - 0.5) * 0.3)[..., None]
    l.height = v * 3 + np.sin(fx * np.pi) * 1.5
    l.cavity = 0.6 + 0.4 * v
    return l


def blanket(w, h, seed):
    l = Layer(w, h, (0.42, 0.07, 0.06), 0.97)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    def bars(t):
        t = t % 128
        return (smooth(2, 0, np.abs(t - 30) - 14), smooth(2, 0, np.abs(t - 72) - 3))

    for wide, thin in (bars(xx), bars(yy)):
        l.col = mix(l.col, (0.10, 0.17, 0.12), wide * 0.55)
        l.col = mix(l.col, (0.82, 0.74, 0.55), thin * 0.55)
    weave = np.sin((xx + yy) * 1.4) * 0.5 + (fbm(w, h, 3, 3, seed) - 0.5)
    l.col *= (1 + weave * 0.18)[..., None]
    l.height = weave + (fbm(w, h, 40, 20, seed + 1) - 0.5) * 3
    return l


def decals(w, h, seed):
    l = Layer(w, h, (0.5, 0.4, 0.3), 0.8)
    board = wood(w, h, seed, (0.50, 0.34, 0.19), (0.24, 0.14, 0.07), knots=3)
    l.col, l.height, l.rough, l.cavity = board.col, board.height, board.rough, board.cavity
    for key, text in (('veille', 'La Veille'), ('refuge', 'Refuge'), ('lac', 'Lac')):
        x0, cw = DECALS[key]
        d = stroke_field(text, cw, h, cap=82, seed=seed, squash=cw / SIGN_M / (h / 0.24))
        groove = np.clip(1 - d / 8.5, 0, 1)
        fill = smooth(9.0, 6.5, d)
        col = mix(l.col[:, x0:x0 + cw], (0.90, 0.84, 0.66), fill * (0.82 + 0.18 * lattice(cw, h, 30, 6, seed + 1)))
        col *= (1 - smooth(13, 8.5, d) * (1 - fill) * 0.45)[..., None]
        border = np.minimum(np.minimum(np.arange(h)[:, None], h - 1 - np.arange(h)[:, None]) * np.ones((1, cw)), 1e9)
        col *= (1 - 0.35 * smooth(3, 0, np.abs(border - 14)))[..., None]
        l.col[:, x0:x0 + cw] = col
        l.height[:, x0:x0 + cw] += -groove * 9
        l.cavity[:, x0:x0 + cw] *= 1 - groove * 0.35

    x0, cw = DECALS['n19']
    red = wood(cw, h, seed + 5, (0.47, 0.33, 0.20), (0.22, 0.13, 0.07), knots=2)
    d = stroke_field('19', cw, h, cap=128, seed=seed + 2, wobble=2.0)
    bristle = lattice(cw, h, 3, 40, seed + 8) * 0.6 + lattice(cw, h, 18, 14, seed + 9) * 0.4
    brush = smooth(15.5, 12.5, d + (bristle - 0.5) * 9)
    brush *= 1 - 0.45 * smooth(0.62, 0.75, bristle) * smooth(5, 12, d)
    l.col[:, x0:x0 + cw] = mix(red.col, (0.58, 0.025, 0.015), brush)
    l.height[:, x0:x0 + cw] = red.height + brush * 0.8
    l.rough[:, x0:x0 + cw] = red.rough * (1 - brush) + 0.66 * brush

    x0, cw = DECALS['plate']
    pl = brass(cw, h, seed + 11)
    yy, xx = np.mgrid[0:h, 0:cw].astype(np.float32)
    oval = np.hypot((xx - cw / 2) / (cw * 0.46), (yy - h / 2) / (h * 0.44))
    rim = smooth(0.055, 0.02, np.abs(oval - 0.86))
    d = stroke_field('41', cw, h, cap=78, seed=seed, wobble=0.0)
    stamp = smooth(9.0, 6.5, d)
    rivet = sum(smooth(8, 6, np.hypot(xx - cw * px, yy - h / 2)) for px in (0.13, 0.87))
    col = mix(pl.col, (0.10, 0.07, 0.03), np.maximum(stamp, rim * 0.6))
    l.col[:, x0:x0 + cw] = mix(col, (0.95, 0.80, 0.50), rivet * 0.7)
    l.height[:, x0:x0 + cw] = pl.height - stamp * 5 + rim * 3 + rivet * 6
    l.rough[:, x0:x0 + cw] = pl.rough * (1 - stamp) + 0.65 * stamp
    l.metal[:, x0:x0 + cw] = pl.metal * (1 - stamp * 0.6)
    return l


def build_band(name, h, seed):
    w = SIZE
    if name == 'wood_raw':
        l = wood(w, h, seed, (0.56, 0.42, 0.29), (0.28, 0.18, 0.11))
        edge_wear(l, (0.74, 0.60, 0.42), 0.6, 0.0, seed + 1)
    elif name == 'wood_grey':
        l = wood(w, h, seed, (0.47, 0.42, 0.36), (0.22, 0.18, 0.15), 0.85)
        edge_wear(l, (0.62, 0.55, 0.45), 0.75, 0.0, seed + 1)
    elif name == 'wood_dark':
        l = wood(w, h, seed, (0.29, 0.18, 0.11), (0.11, 0.07, 0.05), 0.72)
        edge_wear(l, (0.50, 0.36, 0.23), 0.65, 0.0, seed + 1)
    elif name == 'wood_red':
        l = paint(w, h, seed, (0.55, 0.07, 0.045), (0.42, 0.31, 0.21), 0.48, 0.675, grain=0.22)
    elif name == 'end_grain':
        l = end_grain(w, h, seed)
    elif name == 'bark':
        l = bark(w, h, seed)
    elif name == 'galv':
        l = galvanized(w, h, seed)
    elif name == 'iron':
        l = iron(w, h, seed)
    elif name == 'paint_red':
        l = paint(w, h, seed, (0.34, 0.035, 0.04), (0.20, 0.15, 0.13), 0.34, 0.70)
    elif name == 'vermilion':
        l = paint(w, h, seed, (0.80, 0.14, 0.02), (0.40, 0.33, 0.28), 0.45, 0.70)
        clean = smooth(CLOTH_PX + 40, CLOTH_PX - 40, np.arange(w, dtype=np.float32))[None, :] * np.ones((h, 1))
        weave = fbm(w, h, 3, 3, seed + 1) - 0.5
        folds = fbm(w, h, 90, 40, seed + 2) - 0.5
        l.col = mix(l.col, (0.78, 0.10, 0.015), clean)
        l.col *= (1 + clean * (weave * 0.16 + folds * 0.14))[..., None]
        l.height = l.height * (1 - clean) + clean * (weave * 0.8 + folds * 2)
        l.rough = l.rough * (1 - clean) + clean * 0.85
    elif name == 'cream':
        l = paint(w, h, seed, (0.86, 0.80, 0.64), (0.42, 0.37, 0.31), 0.38, 0.73)
    elif name == 'teal':
        l = paint(w, h, seed, (0.05, 0.28, 0.33), (0.55, 0.56, 0.55), 0.3, 0.70)
    elif name == 'rubber':
        l = rubber(w, h, seed)
    elif name == 'brass':
        l = brass(w, h, seed)
    elif name == 'rope':
        l = rope(w, h, seed)
    elif name == 'concrete':
        l = concrete(w, h, seed)
    elif name == 'corrugated':
        l = corrugated(w, h, seed)
    elif name == 'decals':
        l = decals(w, h, seed)
    elif name == 'knit':
        l = knit(w, h, seed)
    else:
        l = blanket(w, h, seed)
    return l


def normal_from_height(height, strength, wrap_y=False):
    gx = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) * 0.5
    if wrap_y:
        gy = (np.roll(height, -1, 0) - np.roll(height, 1, 0)) * 0.5
    else:
        gy = np.gradient(height, axis=0)
    n = np.stack([-gx * strength, gy * strength, np.ones_like(height)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return n * 0.5 + 0.5


def save_image(name, rgb, folder, colour=True):
    h, w = rgb.shape[:2]
    img = bpy.data.images.new(name, w, h, alpha=False)
    img.colorspace_settings.name = 'sRGB' if colour else 'Non-Color'
    rgba = np.ones((h, w, 4), np.float32)
    rgba[..., :3] = np.clip(rgb[::-1], 0, 1)
    img.pixels.foreach_set(rgba.ravel())
    img.filepath_raw = f'{folder}/{name}.png'
    img.file_format = 'PNG'
    img.save()
    return img


def atlas(folder):
    base = np.zeros((SIZE, SIZE, 3), np.float32)
    nrm = np.zeros_like(base)
    orm = np.zeros_like(base)
    for i, (name, (y, h)) in enumerate(BANDS.items()):
        l = build_band(name, h, 100 + i * 13)
        base[y:y + h] = l.col
        nrm[y:y + h] = normal_from_height(l.height, 0.55)
        orm[y:y + h] = np.stack([l.cavity, l.rough, l.metal], -1)
    return (save_image('props_base', base, folder),
            save_image('props_normal', nrm, folder, False),
            save_image('props_orm', orm, folder, False))


def snow_normal(folder, size=512):
    height = fbm(size, size, 96, 96, 21, 4) * 9 + fbm(size, size, 9, 9, 22, 2) * 1.1
    return save_image('snow_normal', normal_from_height(height, 0.45, True), folder, False)
