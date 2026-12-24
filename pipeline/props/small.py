import numpy as np

from lib import Mesh, vec, rx, ry, rz, band_uv
from lift import decal_uv
from tex import SIGN_M


def snow_ring(m, at, radius, height=0.05, sides=12, seed=3):
    m.drift(at, [(radius, -0.03), (radius * 0.66, height * 0.6), (radius * 0.3, height),
                        (radius * 0.12, height * 0.8)], sides, wobble=radius * 0.09, seed=seed)


def piste_pole():
    m = Mesh(51)
    m.tube([(0, 0, -0.3), (0, 0, 1.0), (0, 0, 1.74)], 0.026, 10, 'wood_raw', caps=False)
    m.tube([(0, 0, 1.74), (0, 0, 2.17)], 0.029, 10, 'vermilion')
    for z, band in ((1.73, 'iron'), (1.86, 'cream'), (1.94, 'cream')):
        h = 0.04 if band == 'cream' else 0.03
        m.lathe([(0.028, z - h / 2), (0.0315, z - h / 2 + 0.005), (0.0315, z + h / 2 - 0.005), (0.028, z + h / 2)],
                10, band)
    m.lathe([(0.032, 2.165), (0.034, 2.185), (0.022, 2.205), (0.0, 2.212)], 10, 'iron')
    snow_ring(m, (0, 0, 0), 0.17, 0.055)
    return m, {}


def bench_snow():
    m = Mesh(57)
    side = [(-0.30, 0.0), (-0.22, 0.0), (-0.20, 0.36), (0.16, 0.36), (0.20, 0.0), (0.28, 0.0), (0.24, 0.40),
            (0.25, 0.44), (-0.17, 0.44), (-0.27, 0.90), (-0.33, 0.89), (-0.25, 0.42)]
    for x in (-0.8, 0.8):
        m.extrude(side, 0.055, 'iron', (x, 0, 0), rz(90), bevel=0.007)
    for y in (-0.135, -0.005, 0.125, 0.245):
        m.box((0, y, 0.462), (1.84, 0.11, 0.038), 'wood_raw', bevel=0.01)
    for z in (0.60, 0.74, 0.86):
        y = -0.19 - (z - 0.44) * 0.22
        m.box((0, y, z), (1.84, 0.032, 0.105), 'wood_raw', rx(12), bevel=0.009)
    for x in (-0.8, 0.8):
        for y, z in ((0.245, 0.484), (-0.135, 0.484)):
            m.lathe([(0.016, 0.0), (0.012, 0.008), (0.0, 0.01)], 8, 'iron', (x, y, z))
    m.snow_cap(vec(-0.36, 0.05, 0.48), 1.04, 0.46, 0.13, res=0.075, lip=0.015, corner=0.18)
    m.snow_cap(vec(0.58, 0.06, 0.48), 0.60, 0.42, 0.095, res=0.075, lip=0.012, corner=0.18)
    m.snow_cap(vec(0, -0.295, 0.908), 1.82, 0.06, 0.07, res=0.07, lip=0.012)
    for x, seed in ((-0.8, 3), (0.8, 5)):
        m.drift((x, 0, 0), [(0.42, -0.03), (0.30, 0.04), (0.16, 0.07), (0.02, 0.075)], 12, wobble=0.05,
                stretch=(0.6, 1.1), seed=seed)
    return m, {}


def signpost():
    m = Mesh(59)
    m.box((0, 0, 1.05), (0.13, 0.13, 2.8), 'wood_dark', bevel=0.022)
    m.lathe([(0.105, 2.44), (0.11, 2.47), (0.0, 2.58)], 4, 'iron', angle=30, rot=rz(45))
    arrow = [(-0.14, -0.12), (0.88, -0.12), (1.08, 0.0), (0.88, 0.12), (-0.14, 0.12), (-0.07, 0.0)]
    for text, z, yaw in (('veille', 2.22, 8), ('refuge', 1.91, 196), ('lac', 1.60, -38)):
        rot = rz(yaw)
        front = lambda x, zz, side, text=text: decal_uv(
            text, 0.5 - side * ((x + 0.14) / SIGN_M - 0.5), (zz + 0.12) / 0.24)
        at = vec(0, 0, z) + rot @ vec(0.02, -0.095, 0)
        m.extrude(arrow, 0.052, 'wood_raw', at, rot, bevel=0.008, uv=front,
                  side_band='wood_raw')
        for x in (-0.035, 0.035):
            head = vec(0, 0, z) + rot @ vec(x, -0.128, 0)
            m.rod(head, head + rot @ vec(0, 0.012, 0), 0.011, 'iron', 6)
        m.snow_cap(at + rot @ vec(0.40, 0, 0.12), 0.90, 0.052, 0.055, rot=rot, res=0.055, lip=0.008, rough=0.6)
    m.snow_cap(vec(0, 0, 2.47), 0.19, 0.19, 0.095, res=0.032, lip=0.02, corner=0.095, rough=0.5)
    snow_ring(m, (0, 0, 0), 0.5, 0.13, 16)
    return m, {}


def split_log(m, centre, length, radius, turn):
    rng = m.rng
    n = int(rng.integers(3, 6))
    angles = turn + np.linspace(0, 2 * np.pi, n + 1)[:-1] + rng.uniform(-0.3, 0.3, n)
    pts = [(radius * np.cos(a) * rng.uniform(0.85, 1.12), radius * np.sin(a) * rng.uniform(0.85, 1.12))
           for a in angles]
    y0, y1 = -length / 2, length / 2
    verts = [vec(*centre) + vec(x, y, z) for y in (y0, y1) for x, z in pts]
    disc = int(rng.integers(0, 12))
    cell = 112 / 683.0
    cap = [band_uv('end_grain', (disc + 0.5 + 0.47 * x / radius / 1.15) * cell, 0.5 + 0.47 * z / radius / 1.15)
           for x, z in pts]
    m.add(verts, [list(range(n)), list(range(2 * n - 1, n - 1, -1))], [cap, cap[::-1]], 'props', 30)
    shift = rng.uniform(0, 3)
    for i in range(n):
        j = (i + 1) % n
        band = 'bark' if i == 0 else 'wood_raw'
        chord = np.hypot(pts[j][0] - pts[i][0], pts[j][1] - pts[i][1])
        v = min(chord / 0.15, 1.0)
        m.add([verts[i], verts[n + i], verts[n + j], verts[j]], [[0, 1, 2, 3]],
              [[band_uv(band, shift, 0), band_uv(band, shift + length, 0), band_uv(band, shift + length, v),
                band_uv(band, shift, v)]], 'props', 30)


def woodpile():
    m = Mesh(61)
    z, row = 0.075, 0
    while z < 1.08:
        x = -0.98 + (row % 2) * 0.07
        while x < 0.98:
            r = m.rng.uniform(0.068, 0.096)
            split_log(m, (x + r, m.rng.uniform(-0.035, 0.035), z + m.rng.uniform(-0.012, 0.012)),
                      m.rng.uniform(0.44, 0.52), r * 1.05, m.rng.uniform(0, 6))
            x += r * 1.82
        z += 0.136
        row += 1
    for x in (-1.1, 1.1):
        m.tube([(x, 0, -0.3), (x * 1.02, 0, 1.3)], 0.055, 8, 'wood_grey', end_band='end_grain')
    m.box((0, -0.19, 0.0), (2.3, 0.09, 0.09), 'wood_grey', bevel=0.015)
    m.box((0, 0.19, 0.0), (2.3, 0.09, 0.09), 'wood_grey', bevel=0.015)
    m.box((0, 0, 1.17), (2.18, 0.60, 0.035), 'wood_grey', bevel=0.01)
    m.snow_cap(vec(0, 0, 1.185), 2.2, 0.62, 0.19, res=0.12, lip=0.035, corner=0.2)
    for x, seed in ((-0.75, 3), (0.6, 4)):
        m.drift((x, -0.05, 0), [(0.55, -0.03), (0.40, 0.05), (0.22, 0.09), (0.02, 0.10)], 14, wobble=0.06,
                stretch=(1.4, 0.75), seed=seed)
    return m, {}


def sled():
    m = Mesh(63)
    for x in (-0.24, 0.24):
        curve = [(x, -0.62, 0.035), (x, -0.2, 0.028), (x, 0.28, 0.035), (x, 0.47, 0.085), (x, 0.58, 0.18),
                 (x, 0.585, 0.29), (x, 0.52, 0.345), (x, 0.44, 0.325)]
        m.tube(curve, 0.028, 4, 'wood_raw', angle=30, phase=45)
        m.tube([(px, py, pz - 0.028) for px, py, pz in curve[:5]], 0.009, 6, 'iron')
        for y in (-0.45, -0.08, 0.28):
            m.beam((x, y, 0.045), (x * 0.93, y, 0.235), 0.042, 0.035, 'wood_raw', bevel=0.007)
        m.tube([(x * 0.93, -0.60, 0.245), (x * 0.93, 0.30, 0.25), (x, 0.50, 0.29), (x, 0.52, 0.335)], 0.022, 4,
               'wood_raw', angle=30, phase=45)
    for y in (-0.45, -0.08, 0.28):
        m.box((0, y, 0.225), (0.52, 0.045, 0.035), 'wood_dark', bevel=0.008)
    for x in np.linspace(-0.18, 0.18, 5):
        m.box((x, -0.13, 0.272), (0.072, 0.94, 0.022), 'wood_raw', bevel=0.006)
    m.rod((-0.24, 0.525, 0.33), (0.24, 0.525, 0.33), 0.018, 'wood_dark', 8)
    m.tube([(-0.2, 0.525, 0.33), (-0.25, 0.66, 0.22), (-0.14, 0.84, 0.03), (0.02, 0.91, 0.022),
            (0.16, 0.80, 0.022), (0.22, 0.66, 0.2), (0.2, 0.525, 0.33)], 0.011, 6, 'rope')
    m.snow_cap(vec(0.015, -0.27, 0.283), 0.35, 0.52, 0.06, res=0.055, lip=0.006, rough=0.6)
    for x, seed in ((-0.25, 3), (0.25, 4)):
        m.drift((x, -0.2, 0), [(0.2, -0.02), (0.14, 0.02), (0.07, 0.035), (0.01, 0.038)], 10, wobble=0.02,
                stretch=(0.7, 2.4), seed=seed)
    return m, {}


def ski(m, base, colour, rot):
    n = 26
    pts = np.zeros((n, 3, 3))
    for i in range(n):
        t = i / (n - 1)
        z = -0.28 + t * 1.78
        half = 0.047 - 0.011 * np.sin(np.pi * min(max((t - 0.08) / 0.82, 0), 1)) + 0.006 * (t > 0.82)
        half *= 1.0 if t < 0.95 else np.sqrt(max(1 - ((t - 0.95) / 0.055) ** 2, 0.05))
        bend = 0.13 * max(t - 0.84, 0) ** 2 / 0.16 ** 2
        for j in range(3):
            pts[i, j] = vec(*base) + rot @ vec((j - 1) * half, bend + 0.004 * (j == 1), z)
    m.grid(pts, colour, angle=50, thickness=0.016, flip=True)
    for z, size, band in ((0.62, (0.07, 0.035, 0.10), 'iron'), (0.90, (0.075, 0.045, 0.085), 'iron'),
                          (0.76, (0.05, 0.015, 0.18), 'galv')):
        m.box(vec(*base) + rot @ vec(0, 0.02 + size[1] / 2 - 0.006, z - 0.14), size, band, rot, bevel=0.01)


def ski_pole(m, x, y, lean, turn):
    rot = rz(turn) @ ry(lean)
    at = lambda z: vec(x, y, 0) + rot @ vec(0, 0, z)
    m.rod(at(-0.2), at(1.12), 0.009, 'galv', 6)
    m.rod(at(1.02), at(1.17), 0.019, 'rubber', 8)
    m.tube([at(1.14), at(1.08) + vec(0.04, 0.01, 0), at(0.99) + vec(0.035, 0, 0)], 0.004, 4, 'rope')
    m.lathe([(0.008, -0.008), (0.055, -0.004), (0.055, 0.004), (0.008, 0.008)], 10, 'iron', at(0.17), rot)


def skis_in_snow():
    m = Mesh(65)
    pairs = (('vermilion', -0.96, 4, -5), ('teal', -0.32, -3, 8), ('cream', 0.31, 6, 3), ('paint_red', 0.93, -6, -10))
    for colour, x, lean, yaw in pairs:
        for side in (-1, 1):
            rot = rz(yaw + side * 3) @ rx(-4) @ ry(lean + side * 2.2)
            ski(m, (x + side * 0.075, side * 0.012, 0.0), colour, rot)
    for x, y, lean, turn in ((-0.62, 0.14, 8, 20), (-0.55, 0.18, -5, -40), (0.66, 0.1, -9, 10)):
        ski_pole(m, x, y, lean, turn)
    for x, seed in ((-0.65, 3), (0.05, 4), (0.72, 5)):
        m.drift((x, 0.02 * (seed - 4), 0), [(0.62, -0.04), (0.45, 0.07), (0.24, 0.14), (0.02, 0.155)], 14, wobble=0.07,
                stretch=(1.15, 0.72), seed=seed)
    return m, {}


def snow_cannon():
    m = Mesh(67)
    for a in (90, 210, 330):
        d = rz(a) @ vec(1, 0, 0)
        m.beam(d * 0.1 + vec(0, 0, 0.55), d * 0.95 + vec(0, 0, 0.06), 0.1, 0.1, 'iron', bevel=0.015)
        m.box(d * 0.98 + vec(0, 0, 0.03), (0.3, 0.3, 0.06), 'iron', rz(a), bevel=0.015)
    m.lathe([(0.2, 0.3), (0.19, 0.62), (0.13, 0.68), (0.12, 1.5), (0.2, 1.55), (0.2, 1.62), (0.0, 1.62)], 16, 'galv')
    pivot = vec(0, 0, 2.3)
    m.box((0, 0, 1.68), (1.45, 0.26, 0.12), 'iron', bevel=0.025)
    for x in (-0.69, 0.69):
        m.box((x, 0, 2.02), (0.09, 0.2, 0.7), 'iron', bevel=0.02, grain=2)
        m.lathe([(0.0, -0.06), (0.11, -0.05), (0.11, 0.05), (0.0, 0.06)], 14, 'galv', (x * 1.06, 0, 2.3), ry(90))
    tilt = rx(14)
    axis = tilt @ rx(-90)
    at = lambda y: pivot + tilt @ vec(0, y, 0)
    shell = lambda profile, band, **kw: m.lathe(profile, 28, band, pivot, axis, **kw)
    shell([(0.50, -0.68), (0.56, -0.66), (0.56, -0.58), (0.60, -0.55), (0.60, 0.38), (0.64, 0.42), (0.64, 0.50),
           (0.585, 0.53), (0.58, 0.74), (0.545, 0.76)], 'paint_red')
    shell([(0.545, 0.76), (0.52, 0.73), (0.52, -0.62), (0.50, -0.68)], 'iron')
    for y in (-0.30, 0.20):
        shell([(0.60, y - 0.045), (0.612, y - 0.035), (0.612, y + 0.035), (0.60, y + 0.045)], 'cream')
    for r in (0.56, 0.40):
        ring = [at(0.77) + tilt @ vec(r * np.cos(a), 0, r * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 29)[:-1]]
        m.tube(ring, 0.022, 6, 'brass', closed=True)
    for k in range(16):
        a = 2 * np.pi * k / 16
        d = tilt @ vec(np.cos(a), 0, np.sin(a))
        m.rod(at(0.76) + d * 0.555, at(0.815) + d * 0.555, 0.017, 'brass', 6)
    for r in (0.14, 0.27, 0.39, 0.5):
        ring = [at(-0.69) + tilt @ vec(r * np.cos(a), 0, r * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 25)[:-1]]
        m.tube(ring, 0.008, 4, 'galv', closed=True)
    for k in range(8):
        a = 2 * np.pi * k / 8
        d = tilt @ vec(np.cos(a), 0, np.sin(a))
        m.rod(at(-0.695), at(-0.67) + d * 0.515, 0.009, 'galv', 4)
    m.lathe([(0.0, -0.3), (0.13, -0.28), (0.16, -0.15), (0.16, 0.25), (0.11, 0.36), (0.0, 0.42)], 16, 'iron', pivot,
            axis)
    for k in range(9):
        a = 2 * np.pi * k / 9
        radial = vec(np.cos(a), 0, np.sin(a))
        tangent = vec(-np.sin(a), 0, np.cos(a))
        blade = [[pivot + tilt @ (radial * r + tangent * s * w + vec(0, 0.06 + s * w * 0.8, 0)) for s in (-1, 1)]
                 for r, w in ((0.14, 0.055), (0.33, 0.10), (0.50, 0.085))]
        m.grid(blade, 'galv', 'props_ds', angle=60)
    m.box((0, -0.3, 1.2), (0.42, 0.22, 0.52), 'cream', bevel=0.035)
    m.box((-0.08, -0.42, 1.30), (0.13, 0.03, 0.11), 'iron', bevel=0.01)
    for x, z in ((0.1, 1.33), (0.1, 1.22), (-0.08, 1.12)):
        m.lathe([(0.026, 0.0), (0.02, 0.025), (0.0, 0.03)], 8, 'vermilion', (x, -0.41, z), rx(90))
    hose = [(0.0, -0.3, 0.95), (0.06, -0.42, 0.55), (0.2, -0.55, 0.12), (0.55, -0.55, 0.06)]
    hose += [(0.55 + 0.38 * np.cos(a), -0.2 + 0.36 * np.sin(a), 0.06 + 0.018 * a / 6)
             for a in np.linspace(-np.pi / 2, 3.3 * np.pi, 34)]
    m.tube(hose, 0.038, 7, 'rubber')
    m.snow_cap(pivot + tilt @ vec(0, -0.06, 0.55), 0.62, 1.15, 0.15, rot=tilt, res=0.11, lip=0.02, corner=0.26,
               surface=lambda xs, ys: 0.6 * (np.sqrt(np.maximum(1 - (xs / 0.62) ** 2, 0)) - 1) + 0.045)
    m.snow_cap(vec(0, -0.3, 1.47), 0.44, 0.24, 0.07, res=0.07, lip=0.01)
    snow_ring(m, (0, 0, 0), 0.75, 0.16, 18)
    return m, {}


def assets():
    return [('piste_pole', piste_pole, {'ground': 0.0, 'reach': 0.3, 'dust': 0.4}),
            ('bench_snow', bench_snow, {'ground': 0.0, 'reach': 0.5, 'dust': 0.55}),
            ('signpost', signpost, {'ground': 0.0, 'reach': 0.4, 'dust': 0.45}),
            ('woodpile', woodpile, {'ground': 0.0, 'reach': 0.45, 'dust': 0.5}),
            ('sled', sled, {'ground': 0.0, 'reach': 0.35, 'dust': 0.6}),
            ('skis_in_snow', skis_in_snow, {'ground': 0.0, 'reach': 0.4, 'dust': 0.3}),
            ('snow_cannon', snow_cannon, {'ground': 0.0, 'reach': 0.8, 'dust': 0.5})]
