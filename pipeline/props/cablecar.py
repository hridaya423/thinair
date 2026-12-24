import numpy as np

from lib import Mesh, vec, ry, band_uv
from lift import lamp

HALF_W, HALF_L = 1.25, 1.85
FLOOR = -4.75
ROUND = 4.0
AROUND = 40
PYLON_ROPE_X = 3.0
PYLON_ROPE_Z = 25.0


def outline(n):
    t = np.linspace(0, 2 * np.pi, 720, endpoint=False) + np.pi / 4
    c, s = np.cos(t), np.sin(t)
    pts = np.stack([HALF_W * np.sign(c) * np.abs(c) ** (2 / ROUND), HALF_L * np.sign(s) * np.abs(s) ** (2 / ROUND)], 1)
    run = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0, append=pts[:1]), axis=1))])
    at = np.linspace(0, run[-1], n, endpoint=False)
    closed = np.vstack([pts, pts[:1]])
    return np.stack([np.interp(at, run, closed[:, 0]), np.interp(at, run, closed[:, 1])], 1), run[-1] / n


# (height above floor, scale of the outline, band of the strip that starts here)
SHELL = [
    (0.00, 0.78, 'iron'), (0.05, 0.88, 'vermilion'), (0.16, 0.955, 'vermilion'), (0.34, 0.99, 'vermilion'),
    (0.78, 1.0, 'cream'), (0.92, 1.0, 'vermilion'), (1.03, 1.0, 'glass'), (1.55, 1.005, 'glass'), (2.02, 0.985, 'cream'),
    (2.14, 0.975, 'vermilion'), (2.22, 0.96, 'cream'), (2.40, 0.89, 'cream'), (2.54, 0.73, 'cream'),
    (2.63, 0.48, 'cream'), (2.66, 0.0, 'cream'),
]
PILLARS = {0, 5, 10, 15, 20, 25, 30, 35}


def shell(m, detail):
    n = AROUND if detail else 20
    ring, step = outline(n)
    levels = SHELL if detail else [SHELL[i] for i in (0, 2, 4, 6, 8, 11, 13, 14)]
    pillars = PILLARS if detail else set()
    for (z0, s0, band), (z1, s1, _) in zip(levels, levels[1:]):
        for k in range(n):
            k1 = (k + 1) % n
            quad = [(*ring[k] * s0, FLOOR + z0), (*ring[k1] * s0, FLOOR + z0), (*ring[k1] * s1, FLOOR + z1),
                    (*ring[k] * s1, FLOOR + z1)]
            if s1 == 0:
                quad = quad[:3]
            glass = band == 'glass' and k not in pillars
            paint = 'cream' if band == 'glass' else band
            u0, u1 = k * step, (k + 1) * step
            v1 = min((z1 - z0) / 0.14, 1.0)
            uvs = [band_uv(paint, u0, 0), band_uv(paint, u1, 0), band_uv(paint, u1, v1), band_uv(paint, u0, v1)]
            m.add(quad, [list(range(len(quad)))], [uvs[:len(quad)]], 'cabin_glass' if glass else 'props_ds', 40)
    return ring


def cabin(detail=1):
    m = Mesh(91)
    ring = shell(m, detail)
    if detail:
        for z, s, r in ((1.03, 1.004, 0.028), (2.02, 0.99, 0.028), (0.36, 0.995, 0.04)):
            loop = [(*p * s, FLOOR + z) for p in ring]
            m.tube(loop, r, 6, 'iron', closed=True)
        for k in PILLARS:
            x, y = ring[k]
            m.tube([(x * s * 1.006, y * s * 1.006, FLOOR + z) for z, s in ((1.02, 1.0), (1.55, 1.005), (2.03, 0.985))],
                   0.033, 6, 'cream', caps=False)
        for y in (-0.55, 0.0, 0.55):
            m.tube([(HALF_W * 1.006, y, FLOOR + 0.12), (HALF_W * 1.012, y, FLOOR + 1.03),
                    (HALF_W * 0.99, y, FLOOR + 2.04)], 0.016 if y else 0.01, 4, 'iron')
        m.tube([(HALF_W + 0.05, -0.12, FLOOR + 0.95), (HALF_W + 0.09, -0.12, FLOOR + 1.0),
                (HALF_W + 0.09, -0.12, FLOOR + 1.3), (HALF_W + 0.05, -0.12, FLOOR + 1.35)], 0.014, 6, 'brass')
    m.box((0, 0, FLOOR + 0.12), (2.1, 3.1, 0.07), 'wood_dark', bevel=0.02 if detail else 0)
    if detail:
        for x in (-0.95, 0.95):
            m.box((x, 0, FLOOR + 0.6), (0.34, 2.3, 0.07), 'wood_raw', bevel=0.015)
            for y in (-0.95, 0.95):
                m.box((x, y, FLOOR + 0.37), (0.06, 0.06, 0.44), 'iron', bevel=0.008)
        for y in (-0.6, 0.6):
            m.tube([(0, y, FLOOR + 0.15), (0, y, FLOOR + 2.56)], 0.022, 6, 'brass', caps=False)
    lamp(m, (0, 0, FLOOR + 2.34), 1.5, 0.16)

    arm = [(0, 0, -0.30), (0, 0, -0.62), (0.05, 0, -0.90), (0.12, 0, -1.18), (0.14, 0, -1.45), (0.11, 0, -1.70),
           (0.04, 0, -1.90), (0, 0, -2.04)]
    m.tube(arm, 0.085, 10 if detail else 6, 'iron')
    m.box((0, 0, FLOOR + 2.68), (0.5, 1.5, 0.14), 'iron', bevel=0.035 if detail else 0)
    for y in (-0.62, 0.62):
        m.beam((0, y, FLOOR + 2.7), (0, y * 0.1, -1.95), 0.08, 0.08, 'iron', bevel=0.012 if detail else 0)
    m.box((0, 0, -0.3), (0.24, 0.5, 0.18), 'iron', bevel=0.03 if detail else 0)
    for x in (-0.1, 0.1):
        m.box((x, 0, 0.04), (0.04, 1.6, 0.14), 'vermilion', bevel=0.012 if detail else 0)
        m.beam((x, -0.8, 0.02), (x, 0, -0.28), 0.04, 0.09, 'vermilion', bevel=0)
        m.beam((x, 0.8, 0.02), (x, 0, -0.28), 0.04, 0.09, 'vermilion', bevel=0)
    for y in (-0.68, -0.24, 0.24, 0.68):
        r = 0.14
        m.lathe([(0.0, -0.05), (r, -0.045), (r, -0.028), (r * 0.82, 0.0), (r, 0.028), (r, 0.045), (0.0, 0.05)],
                16 if detail else 8, 'galv', (0, y, r * 0.84), ry(90))
        m.rod((-0.14, y, r * 0.84), (0.14, y, r * 0.84), 0.028, 'iron', 6)

    top = FLOOR + 2.60
    m.snow_cap(vec(0, 0, top), 1.9, 2.9, 0.20, res=0.17 if detail else 0.45, lip=0.02, corner=0.8, rough=0.3,
               surface=lambda xs, ys: -0.24 * ((np.abs(xs) / 0.97) ** 4 + (np.abs(ys) / 1.47) ** 4).clip(0, 1) + 0.02)
    return m, {}


def cable_pylon(detail=1):
    m = Mesh(93)
    base, waist, height = 2.5, 0.85, 24.0
    half = lambda z: base + (waist - base) * z / height
    corner = lambda sx, sy, z: vec(sx * half(z), sy * half(z), z)
    signs = ((-1, -1), (1, -1), (1, 1), (-1, 1))
    for sx, sy in signs:
        m.box((sx * (base + 0.02), sy * (base + 0.02), 0.1), (0.9, 0.9, 1.0), 'concrete', bevel=0.06 if detail else 0)
        m.beam(corner(sx, sy, 0.5), corner(sx, sy, height), 0.19, 0.19, 'galv', bevel=0.015 if detail else 0)
        if detail:
            m.box((sx * half(0.6), sy * half(0.6), 0.63), (0.42, 0.42, 0.05), 'iron', bevel=0.01)
        m.snow_cap(vec(sx * (base + 0.08), sy * (base + 0.08), 0.6), 0.86, 0.86, 0.2, res=0.16 if detail else 0.45,
                   corner=0.3)
    levels = [0.6, 3.6, 6.5, 9.3, 12.0, 14.6, 17.1, 19.5, 21.8, 24.0]
    if not detail:
        levels = [0.6, 6.5, 12.0, 17.1, 21.8, 24.0]
    for z0, z1 in zip(levels, levels[1:]):
        for (ax, ay), (bx, by) in zip(signs, signs[1:] + signs[:1]):
            m.beam(corner(ax, ay, z1), corner(bx, by, z1), 0.09, 0.09, 'galv', bevel=0)
            m.beam(corner(ax, ay, z0), corner(bx, by, z1), 0.07, 0.05, 'galv', bevel=0)
            if detail:
                m.beam(corner(bx, by, z0), corner(ax, ay, z1), 0.07, 0.05, 'galv', bevel=0)

    arm_z = 24.3
    bevel = 0.02 if detail else 0
    for y in (-0.55, 0.55):
        m.box((0, y, arm_z + 0.3), (7.0, 0.14, 0.16), 'galv', bevel=bevel)
        m.box((0, y, arm_z - 0.22), (3.0, 0.12, 0.12), 'galv', bevel=bevel)
        for side in (-1, 1):
            m.beam((side * 1.45, y, arm_z - 0.22), (side * 3.4, y, arm_z + 0.25), 0.1, 0.1, 'galv', bevel=0)
            for x0, x1 in ((0.0, 0.75), (1.5, 0.75), (1.5, 2.3)):
                za = arm_z - 0.2 if x0 < 1.6 else arm_z + 0.0
                m.beam((side * x0, y, za), (side * x1, y, arm_z + 0.28), 0.06, 0.05, 'galv', bevel=0)
    for x in (-3.4, -1.5, 0.0, 1.5, 3.4):
        m.box((x, 0, arm_z + 0.3), (0.12, 1.24, 0.12), 'galv', bevel=0)
    for side in (-1, 1):
        x = side * PYLON_ROPE_X
        shoe = [(x, y, PYLON_ROPE_Z - 0.08 - 0.05 * y * y) for y in np.linspace(-1.5, 1.5, 9 if detail else 3)]
        m.tube(shoe, 0.08, 8 if detail else 4, 'iron')
        for y in (-0.9, 0.9):
            m.beam((x, y * 0.6, arm_z + 0.35), (x, y, PYLON_ROPE_Z - 0.16), 0.12, 0.14, 'vermilion', bevel=bevel)
        m.box((x, 0, arm_z + 0.5), (0.22, 1.3, 0.24), 'vermilion', bevel=bevel)
        m.snow_cap(vec(side * 1.95, -0.55, arm_z + 0.38), 1.6, 0.16, 0.12, res=0.12 if detail else 0.45, lip=0.02)
        m.snow_cap(vec(side * 1.95, 0.55, arm_z + 0.38), 1.6, 0.16, 0.12, res=0.12 if detail else 0.45, lip=0.02)
    for sx, sy in signs:
        m.beam(corner(sx, sy, height), vec(sx * 0.15, sy * 0.15, 25.9), 0.09, 0.09, 'galv', bevel=0)
    m.box((0, 0, 25.9), (0.5, 0.5, 0.07), 'iron', bevel=bevel)
    lamp(m, (0, 0, 26.16), 1.5, 0.02)
    m.rod((0, 0, 25.9), (0, 0, 26.03), 0.03, 'iron', 6)
    m.snow_cap(vec(0, 0, 25.93), 0.48, 0.48, 0.05, res=0.12 if detail else 0.3)

    if detail:
        ladder_y = lambda z: half(z) + 0.14
        for x in (-0.22, 0.22):
            m.beam((x, ladder_y(0.7), 0.7), (x, ladder_y(height), height), 0.04, 0.05, 'galv', bevel=0)
        for z in np.arange(1.0, height, 0.34):
            m.rod((-0.22, ladder_y(z), z), (0.22, ladder_y(z), z), 0.015, 'galv', 4, caps=False)
        for z in levels[1:]:
            m.beam((0, half(z), z), (0, ladder_y(z), z), 0.05, 0.05, 'galv', bevel=0)
        deck = 23.05
        m.box((0, 0, deck), (2.5, 2.5, 0.05), 'iron', bevel=0)
        for sx, sy in signs:
            m.rod((sx * 1.22, sy * 1.22, deck), (sx * 1.22, sy * 1.22, deck + 0.9), 0.025, 'galv', 6)
        for (ax, ay), (bx, by) in zip(signs, signs[1:] + signs[:1]):
            for h in (0.5, 0.9):
                m.rod((ax * 1.22, ay * 1.22, deck + h), (bx * 1.22, by * 1.22, deck + h), 0.022, 'vermilion', 6)
    empties = {'cable_L': (-PYLON_ROPE_X, 0, PYLON_ROPE_Z), 'cable_R': (PYLON_ROPE_X, 0, PYLON_ROPE_Z)}
    return m, empties if detail else {}


def assets():
    return [('cablecar_cabin', cabin, {'ground': None, 'reach': 0.9, 'dust': 0.4}),
            ('cablecar_pylon', lambda: cable_pylon(1), {'ground': 0.0, 'reach': 1.4, 'dust': 0.45}),
            ('cablecar_pylon_lod1', lambda: cable_pylon(0), {'ground': 0.0, 'reach': 1.4, 'dust': 0.45})]
