import numpy as np

from lib import Mesh, vec, rx, ry, rz
from tex import DECALS, BANDS, SIZE

ROPE_X = 2.25
PYLON_ROPE_Z = 11.65
STATION_ROPE_Z = 4.6


def decal_uv(key, u, v):
    x0, width = DECALS[key]
    y0, h = BANDS['decals']
    u, v = min(max(u, 0.0), 1.0), min(max(v, 0.0), 1.0)
    return ((x0 + 3 + u * (width - 6)) / SIZE, 1 - (y0 + 3 + (1 - v) * (h - 6)) / SIZE)


def lamp(m, at, scale=1.0, stem=0.12):
    x, y, z = at
    m.rod((x, y, z + 0.09 * scale), (x, y, z + 0.09 * scale + stem), 0.014 * scale, 'iron', 5)
    m.lathe([(0.13 * scale, 0.035 * scale), (0.07 * scale, 0.085 * scale), (0.0, 0.11 * scale)], 10, 'iron', at)
    m.lathe([(0.0, -0.075 * scale), (0.055 * scale, -0.055 * scale), (0.07 * scale, 0.0),
             (0.07 * scale, 0.042 * scale)], 10, 'brass', at, mat='lamp', angle=70)


def sheave(m, at, radius, sides):
    r = radius
    m.lathe([(0.0, -0.07), (r * 0.32, -0.06), (r * 0.42, -0.03), (r * 0.8, -0.03), (r, -0.055), (r * 1.0, -0.03),
             (r * 0.9, 0.0), (r * 1.0, 0.03), (r, 0.055), (r * 0.8, 0.03), (r * 0.42, 0.03), (r * 0.32, 0.06),
             (0.0, 0.07)], sides,
            ['iron', 'vermilion', 'vermilion', 'vermilion', 'rubber', 'rubber', 'rubber', 'rubber',
             'vermilion', 'vermilion', 'vermilion', 'iron'], at, ry(90))


def sheave_train(m, x, detail):
    radius, pitch = 0.2, 0.44
    ys = (np.arange(8) - 3.5) * pitch
    axle_z = [PYLON_ROPE_Z - radius * 0.93 - 0.035 * (y / 1.6) ** 2 for y in ys]
    inner = -np.sign(x)
    for y, z in zip(ys, axle_z):
        sheave(m, (x, y, z), radius, 12 if detail else 6)
    if not detail:
        m.box((x + inner * 0.11, 0, PYLON_ROPE_Z - 0.3), (0.06, 3.4, 0.14), 'galv', bevel=0)
        m.box((x + inner * 0.11, 0, 11.24), (0.1, 0.3, 0.3), 'galv', bevel=0)
        return
    side = x + inner * 0.11
    for pair in range(4):
        a, b = 2 * pair, 2 * pair + 1
        m.beam((side, ys[a], axle_z[a]), (side, ys[b], axle_z[b]), 0.045, 0.085, 'galv', bevel=0.008)
        for k in (a, b):
            m.rod((x - inner * 0.02, ys[k], axle_z[k]), (x + inner * 0.16, ys[k], axle_z[k]), 0.03, 'iron', 6)
    mids = [((ys[2 * p] + ys[2 * p + 1]) / 2, (axle_z[2 * p] + axle_z[2 * p + 1]) / 2) for p in range(4)]
    low = x + inner * 0.17
    for a, b in ((0, 1), (2, 3)):
        m.beam((low, mids[a][0], mids[a][1] - 0.07), (low, mids[b][0], mids[b][1] - 0.07), 0.05, 0.1, 'galv')
    y0, y1 = (mids[0][0] + mids[1][0]) / 2, (mids[2][0] + mids[3][0]) / 2
    m.beam((x + inner * 0.23, y0, 11.27), (x + inner * 0.23, y1, 11.27), 0.06, 0.11, 'galv')
    m.box((x + inner * 0.24, 0, 11.22), (0.12, 0.34, 0.2), 'galv')
    m.rod((x + inner * 0.14, 0, 11.27), (x + inner * 0.36, 0, 11.27), 0.05, 'iron', 8)
    for end in (-1, 1):
        yy = end * 1.72
        m.tube([(x + inner * 0.14, yy - end * 0.1, PYLON_ROPE_Z - 0.3), (x + inner * 0.13, yy + end * 0.12, 11.43),
                (x + inner * 0.1, yy + end * 0.2, 11.68), (x + inner * 0.04, yy + end * 0.2, 11.78)],
               0.022, 6, 'vermilion')


def pylon(detail=1):
    m = Mesh(11)
    sides = 16 if detail else 8
    m.lathe([(0.80, -0.5), (0.74, 0.62), (0.68, 0.70), (0.0, 0.70)], sides, 'concrete')
    radius_at = lambda z: 0.40 + (0.23 - 0.40) * (z - 0.7) / 10.3
    zs = [0.7, 3.3, 5.9, 8.5, 11.0]
    m.lathe([(radius_at(z), z) for z in zs], sides, 'galv')
    for z in ((0.73, 5.9) if detail else (0.73,)):
        r = radius_at(z)
        m.lathe([(r, z - 0.04), (r + 0.09, z - 0.03), (r + 0.09, z + 0.03), (r, z + 0.04)], sides, 'galv')
        if detail:
            for k in range(12):
                a = 2 * np.pi * k / 12 + 0.2
                p = vec((r + 0.05) * np.cos(a), (r + 0.05) * np.sin(a), z)
                m.rod(p, p + vec(0, 0, 0.07), 0.018, 'iron', 6)

    m.box((0, 0, 11.03), (5.2, 0.30, 0.30), 'galv', bevel=0.025 if detail else 0)
    m.lathe([(radius_at(10.55), 10.55), (0.30, 10.62), (0.30, 10.92)], sides, 'galv')
    for side in (-1, 1):
        m.beam((side * 0.2, 0, 10.1), (side * 1.25, 0, 10.92), 0.09, 0.09, 'galv', bevel=0.01 if detail else 0)
        sheave_train(m, side * ROPE_X, detail)
        lamp_at = (side * 1.75, -0.02, 10.62)
        lamp(m, lamp_at, 1.15 if detail else 1.0, 0.16)

    m.rod((0, 0, 11.18), (0, 0, 11.98), 0.08, 'galv', 8)
    m.box((0, 0, 11.94), (2.9, 0.12, 0.12), 'galv', bevel=0.012 if detail else 0)
    for side in (-1, 1):
        m.beam((side * 0.9, 0, 11.18), (side * 0.08, 0, 11.82), 0.06, 0.06, 'galv', bevel=0)
        if detail:
            m.tube([(side * 1.35, 0, 11.89), (side * 1.35, 0, 11.80), (side * 1.31, 0, 11.76), (side * 1.28, 0, 11.81)],
                   0.012, 5, 'iron')

    walk_y, walk_z = 0.46, 10.90
    if detail:
        for x in np.arange(-2.55, 2.56, 0.17):
            m.box((x, walk_y, walk_z), (0.055, 0.48, 0.03), 'galv', bevel=0)
        for dy in (-0.24, 0.24):
            m.box((0, walk_y + dy, walk_z - 0.035), (5.2, 0.035, 0.08), 'galv', bevel=0.006)
        for x in np.linspace(-2.56, 2.56, 7):
            m.rod((x, walk_y + 0.24, walk_z), (x, walk_y + 0.24, walk_z + 0.62), 0.02, 'galv', 5, caps=False)
            m.beam((x, 0.1, walk_z - 0.08), (x, walk_y + 0.24, walk_z - 0.08), 0.04, 0.05, 'galv', bevel=0)
        for h in (0.34, 0.62):
            m.tube([(-2.58, walk_y + 0.24, walk_z + h), (2.58, walk_y + 0.24, walk_z + h)], 0.024, 6, 'vermilion')
    else:
        m.box((0, walk_y, walk_z), (5.2, 0.5, 0.05), 'iron', bevel=0)
        m.box((0, walk_y + 0.24, walk_z + 0.6), (5.2, 0.05, 0.05), 'vermilion', bevel=0)

    ladder_y = lambda z: radius_at(z) + 0.17
    for x in (-0.2, 0.2):
        m.tube([(x, ladder_y(0.9), 0.9), (x, ladder_y(10.8), 10.8), (x, ladder_y(10.8) + 0.05, 11.55)],
               0.024, 6 if detail else 4, 'galv')
    if detail:
        for z in np.arange(1.15, 10.9, 0.3):
            m.rod((-0.2, ladder_y(z), z), (0.2, ladder_y(z), z), 0.014, 'galv', 4, caps=False)
        for z in (2.0, 5.0, 8.0, 10.5):
            for x in (-0.2, 0.2):
                m.beam((x * 0.6, radius_at(z) * 0.9, z), (x, ladder_y(z), z), 0.04, 0.03, 'galv', bevel=0)

    res = 0.12 if detail else 0.3
    for side in (-1, 1):
        m.snow_cap(vec(side * 1.05, 0, 11.18), 1.75, 0.30, 0.13, res=res, lip=0.03)
        m.snow_cap(vec(side * 2.5, 0, 11.18), 0.22, 0.30, 0.09, res=res * 0.8, lip=0.02)
    m.snow_cap(vec(0, 0, 12.0), 2.85, 0.13, 0.085, res=res, lip=0.02)
    m.drift((0, 0, 0), [(0.76, 0.66), (0.78, 0.74), (0.66, 0.86), (0.52, 0.90), (0.38, 0.84)], sides,
            wobble=0.035)
    empties = {'cable_L': (-ROPE_X, 0, PYLON_ROPE_Z), 'cable_R': (ROPE_X, 0, PYLON_ROPE_Z),
               'lamp_L': (-1.75, -0.02, 10.6), 'lamp_R': (1.75, -0.02, 10.6)} if detail else {}
    return m, empties


SEAT_Z = -3.86


def scarf_tail(m, x, length, lean, phase):
    nu, nv = 14, 5
    pts = np.zeros((nu, nv, 3))
    for i in range(nu):
        t = i / (nu - 1)
        z = -3.44 - length * t
        y = 0.455 + 0.05 * np.sin(t * 4.0 + phase) * t + 0.03 * t
        for j in range(nv):
            s = j / (nv - 1) - 0.5
            width = 0.17 * (1 - 0.18 * np.exp(-t * 9))
            pts[i, j] = (x + lean * t + s * width, y + 0.022 * np.sin(s * 9 + t * 7 + phase), z)
    m.grid(pts, 'knit', 'props_ds', angle=80)
    for k in range(7):
        s = k / 6 - 0.5
        base = vec(x + lean + s * 0.16, pts[-1, 2, 1], -3.44 - length)
        m.beam(base, base + vec(s * 0.04, 0.005, -0.09), 0.012, 0.006, 'knit', bevel=0, mat='props_ds')


def scarf(m, x, lengths, phase):
    ring = [(x + 0.018 * np.sin(a * 2), 0.42 + 0.055 * np.cos(a), -3.43 + 0.055 * np.sin(a))
            for a in np.linspace(0, 2 * np.pi, 11)[:-1]]
    m.tube(ring, 0.032, 6, 'knit', closed=True)
    m.tube([(x - 0.07, 0.47, -3.43), (x, 0.485, -3.45), (x + 0.07, 0.47, -3.43)], [0.02, 0.045, 0.02], 7, 'knit')
    scarf_tail(m, x - 0.05, lengths[0], -0.06, phase)
    scarf_tail(m, x + 0.07, lengths[1], 0.05, phase + 2.2)


def back_rest(m, painted):
    tilt = rx(9)
    for z in (-3.62, -3.45, -3.28):
        y = -0.30 - (z + 3.62) * 0.16
        if not painted:
            m.box((0, y, z), (3.14, 0.035, 0.14), 'wood_raw', tilt, bevel=0.009)
            continue
        for x in (-1.02, 1.02):
            m.box((x, y, z), (1.10, 0.035, 0.158), 'wood_raw', tilt, bevel=0.007)

        def uv(axis, sign, p, z=z):
            if axis != 1:
                return decal_uv('n19', 0.04, 0.5)
            return decal_uv('n19', 0.5 - sign * p[0] / 0.94, (z + p[2] + 3.70) / 0.50)

        m.box((0, y, z), (0.94, 0.035, 0.162), 'wood_raw', tilt, bevel=0.007, uv=uv)


def chair(detail=1, painted=False):
    m = Mesh(23)
    sides = 8 if detail else 5
    if detail:
        m.box((0, 0, -0.01), (0.13, 0.36, 0.11), 'iron', bevel=0.02)
        for y in (-0.13, 0.13):
            m.box((0.0, y, 0.035), (0.16, 0.06, 0.09), 'iron', bevel=0.015)
        m.rod((0.02, -0.11, 0.11), (0.02, 0.11, 0.11), 0.038, 'vermilion', 10)
        for y in (-0.12, 0.12):
            m.lathe([(0.052, -0.012), (0.052, 0.012), (0.0, 0.02)], 10, 'galv', (0.02, y, 0.11), rx(90 if y < 0 else -90))
    else:
        m.box((0, 0, 0.02), (0.14, 0.36, 0.14), 'iron', bevel=0)
    path = [(0.04, 0, -0.04), (0.22, 0, -0.07), (0.34, 0, -0.22), (0.38, -0.02, -0.55), (0.38, -0.10, -1.55),
            (0.25, -0.22, -2.20), (0.05, -0.33, -2.55), (0.0, -0.36, -2.72), (0.0, -0.37, -2.96)]
    if not detail:
        path = [path[i] for i in (0, 2, 4, 6, 8)]
    m.tube(path, 0.052, sides, 'galv')
    if detail:
        m.lathe([(0.075, -0.05), (0.075, 0.05)], 10, 'iron', (0, -0.37, -2.93))

    frame_r = 0.032
    m.tube([(-1.52, -0.38, -3.00), (-0.7, -0.38, -2.93), (0.7, -0.38, -2.93), (1.52, -0.38, -3.00)], frame_r * 1.25,
           sides, 'galv')
    for x in (-0.55, 0.55):
        m.tube([(x, -0.37, -2.94), (x * 0.1, -0.35, -2.62)], frame_r * 0.8, 6 if detail else 4, 'galv')
    for x in (-1.6, 1.6) if not detail else (-1.6, -0.535, 0.535, 1.6):
        end = abs(x) > 1.0
        post = [(x * (0.95 if end else 1), -0.38, -2.98), (x, -0.36, -3.14), (x, -0.335, -3.66), (x, -0.28, -3.89),
                (x, 0.0, -3.93), (x, 0.27, -3.91)]
        m.tube(post, frame_r, sides if end else 6, 'galv')
    if detail:
        for side in (-1, 1):
            m.tube([(side * 1.62, -0.33, -3.45), (side * 1.62, -0.05, -3.45), (side * 1.62, 0.12, -3.55),
                    (side * 1.62, 0.14, -3.90)], 0.022, 6, 'galv')
            m.box((side * 1.62, -0.1, -3.42), (0.07, 0.34, 0.035), 'wood_dark', bevel=0.01)

    if detail:
        for y, z in ((-0.17, -3.885), (-0.01, SEAT_Z), (0.15, SEAT_Z), (0.29, -3.875)):
            m.box((0, y, z), (3.16, 0.13, 0.042), 'wood_raw', bevel=0.012)
        back_rest(m, painted)
        for x in (-1.12, 1.12) if painted else (-1.12, 0, 1.12):
            m.box((x, -0.275, -3.45), (0.05, 0.02, 0.52), 'iron', rx(9), bevel=0)
    else:
        m.box((0, 0.06, SEAT_Z), (3.16, 0.6, 0.045), 'wood_raw', bevel=0)
        m.box((0, -0.32, -3.45), (3.14, 0.035, 0.48), 'wood_raw', rx(9), bevel=0)

    bar = [(-1.6, -0.36, -3.08), (-1.63, 0.10, -3.13), (-1.63, 0.40, -3.32), (-1.56, 0.43, -3.43),
           (-1.4, 0.43, -3.44), (1.4, 0.43, -3.44), (1.56, 0.43, -3.43), (1.63, 0.40, -3.32), (1.63, 0.10, -3.13),
           (1.6, -0.36, -3.08)]
    m.tube(bar, 0.026, 7 if detail else 4, 'vermilion')
    for x in (-1.06, 0.0, 1.06):
        m.tube([(x, 0.43, -3.44), (x, 0.50, -3.75), (x, 0.47, -4.22)], 0.018, 6 if detail else 4, 'galv')
        m.tube([(x - 0.34, 0.47, -4.22), (x + 0.34, 0.47, -4.22)], 0.022, 6 if detail else 4, 'galv')
    if detail:
        m.tube([(-0.3, 0.43, -3.44), (0.3, 0.43, -3.44)], 0.036, 8, 'rubber')

    lamp_at = (0.0, -0.19, -2.82)
    m.rod((0.0, -0.35, -2.66), (0.0, -0.19, -2.66), 0.016, 'iron', 5)
    lamp(m, lamp_at, 0.9 if detail else 1.0, 0.055)

    res = 0.09 if detail else 0.3
    for x, w, h in ((-1.04, 0.90, 0.11), (0.03, 0.98, 0.085), (1.08, 0.82, 0.125)):
        m.snow_cap(vec(x, 0.03, SEAT_Z + 0.02), w, 0.44, h, res=res, lip=0.012, corner=0.16)
    if detail:
        for x in (-1.05, 0.05, 1.1):
            m.snow_cap(vec(x, -0.357, -3.21), 0.78 if not painted else 0.5, 0.05, 0.045, res=0.08, lip=0.012)
        m.snow_cap(vec(0, -0.38, -2.895), 1.35, 0.075, 0.055, res=0.09, lip=0.01)
        m.snow_cap(vec(0.11, 0, 0.085), 0.28, 0.23, 0.095, res=0.06)
        m.snow_cap(vec(0.33, -0.05, -0.69), 1.02, 0.08, 0.049, ry(88), res=0.12, lip=0.008)
        for x in (-1.06, 0, 1.06):
            for dx in (-0.25, -0.19, 0.13, 0.29):
                h = m.rng.uniform(0.045, 0.205)
                r = m.rng.uniform(0.009, 0.018)
                m.lathe([(0.001, -h), (r * 0.66, -h * 0.36), (r, -0.035), (r * 1.5, 0)],
                        5, 'galv', (x + dx, 0.47, -4.228), snow=0.48)
    if painted:
        scarf(m, -0.92, (0.74, 0.55), 0.4)
        scarf(m, 0.66, (0.52, 0.66), 3.1)
    return m, {}


def bullwheel(m, centre):
    cx, cy, cz = centre
    ring = [(cx + 2.17 * np.cos(a), cy + 2.17 * np.sin(a), cz) for a in np.linspace(0, 2 * np.pi, 41)[:-1]]
    m.tube(ring, 0.085, 8, 'vermilion', closed=True)
    inner = [(cx + 2.02 * np.cos(a), cy + 2.02 * np.sin(a), cz) for a in np.linspace(0, 2 * np.pi, 41)[:-1]]
    m.tube(inner, 0.045, 6, 'vermilion', closed=True)
    for k in range(8):
        a = 2 * np.pi * k / 8 + 0.2
        d = vec(np.cos(a), np.sin(a), 0)
        m.beam(vec(*centre) + d * 0.3, vec(*centre) + d * 2.12, 0.14, 0.09, 'vermilion')
    m.lathe([(0.0, -0.2), (0.34, -0.19), (0.38, -0.08), (0.38, 0.1), (0.2, 0.2), (0.2, 0.34), (0.0, 0.34)], 16, 'iron',
            centre)
    for k in range(8):
        a = 2 * np.pi * k / 8
        p = vec(cx + 0.29 * np.cos(a), cy + 0.29 * np.sin(a), cz - 0.23)
        m.rod(p, p + vec(0, 0, 0.06), 0.03, 'galv', 6)


def boards(m, start, end, z0, z1, band, width=0.25, thick=0.05, skip=()):
    start, end = vec(*start, 0), vec(*end, 0)
    length = np.linalg.norm(end - start)
    n = max(1, int(round(length / width)))
    along = (end - start) / length
    angle = np.degrees(np.arctan2(along[1], along[0]))
    step = length / n
    for i in range(n):
        s = (i + 0.5) * step
        spans = [(z0, z1)]
        for a, b, lo, hi in skip:
            if a - 0.01 < s < b + 0.01:
                spans = [(z0, lo), (hi, z1)]
        for lo, hi in spans:
            if hi - lo > 0.03:
                out = 0.006 * (i % 2)
                p = start + along * s + vec(along[1], -along[0], 0) * out
                m.box(p + vec(0, 0, (lo + hi) / 2), (step - 0.012, thick, hi - lo), band, rz(angle), bevel=0.008,
                      grain=2)


def window(m, centre, width, height, angle, panes):
    rot = rz(angle)
    at = lambda x, z: vec(*centre) + rot @ vec(x, 0, z)
    m.box(at(0, 0), (width, 0.02, height), 'cream', rot, bevel=0, mat='cabin_glass')
    for z in (-height / 2, height / 2):
        m.box(at(0, z), (width + 0.1, 0.09, 0.07), 'wood_dark', rot, bevel=0.01)
    for i in range(panes + 1):
        x = -width / 2 + width * i / panes
        m.box(at(x, 0), (0.06, 0.075, height), 'wood_dark', rot, bevel=0.01)
    m.box(at(0, -height / 2 - 0.05), (width + 0.18, 0.17, 0.045), 'wood_raw', rot, bevel=0.012)


def station():
    m = Mesh(37)
    roof_y0, roof_y1 = -7.0, 5.4
    eave, ridge = 5.38, 5.70

    m.lathe([(0.62, -0.4), (0.58, 0.25), (0.46, 0.32), (0.40, 3.95), (0.55, 4.02), (0.55, 4.2), (0.0, 4.2)], 16,
            'concrete', (0, -2.6, 0))
    m.lathe([(0.15, 4.2), (0.15, 5.2)], 10, 'iron', (0, -2.6, 0))
    wheel = (0, -2.6, STATION_ROPE_Z)
    bullwheel(m, wheel)
    loop = [(-ROPE_X, 7.0, STATION_ROPE_Z)]
    loop += [(ROPE_X * np.cos(a), -2.6 + ROPE_X * np.sin(a), STATION_ROPE_Z)
             for a in np.linspace(np.pi, 2 * np.pi, 21)]
    loop += [(ROPE_X, 7.0, STATION_ROPE_Z)]
    m.tube(loop, 0.028, 6, 'iron')
    m.box((0, -2.6, 5.28), (1.5, 2.3, 0.55), 'paint_red', bevel=0.09)
    m.box((0, -1.2, 5.25), (0.9, 0.55, 0.42), 'iron', bevel=0.06)

    column = (0, 3.7, 0)
    m.lathe([(0.55, -0.4), (0.52, 0.3), (0.30, 0.36)], 14, 'concrete', column)
    m.lathe([(0.27, 0.32), (0.22, 5.0)], 14, 'galv', column)
    m.box((0, 3.7, 5.02), (5.2, 0.24, 0.26), 'galv', bevel=0.025)
    for side in (-1, 1):
        m.beam((side * 0.15, 3.7, 4.1), (side * 1.4, 3.7, 4.95), 0.11, 0.11, 'galv')
        for k in range(4):
            y = 3.7 + (k - 1.5) * 0.45
            sheave(m, (side * ROPE_X, y, STATION_ROPE_Z - 0.19), 0.18, 8)
        m.box((side * (ROPE_X - 0.12), 3.7, STATION_ROPE_Z - 0.22), (0.06, 1.6, 0.11), 'galv')
        m.beam((side * (ROPE_X - 0.14), 3.7, STATION_ROPE_Z - 0.2), (side * (ROPE_X - 0.14), 3.7, 4.98), 0.1, 0.07,
               'galv')

    for side in (-1, 1):
        x = side * 3.38
        m.box((x, (roof_y0 + roof_y1) / 2, 4.98), (0.16, roof_y1 - roof_y0, 0.24), 'wood_dark', bevel=0.025)
        nu = 28
        sheet = [[(x + side * 0.05, roof_y0 + (roof_y1 - roof_y0) * i / nu, z) for z in (5.08, eave)]
                 for i in range(nu + 1)]
        m.grid(sheet, 'corrugated', 'props_ds')
        for y in np.linspace(roof_y0 + 0.1, roof_y1 - 0.1, 7):
            m.box((x + side * 0.08, y, 5.2), (0.07, 0.13, 0.42), 'wood_dark', bevel=0.012)
        slope = [[(side * (3.55 - 3.55 * j / 6), roof_y0 - 0.15 + (roof_y1 - roof_y0 + 0.3) * i / 20,
                   eave + (ridge - eave) * j / 6) for j in range(7)] for i in range(21)]
        m.grid(slope, 'corrugated', 'props_ds', flip=side < 0)

    for y in np.linspace(roof_y0 + 0.15, roof_y1 - 0.15, 9):
        m.box((0, y, 4.99), (6.66, 0.13, 0.17), 'wood_raw', bevel=0.02)
        for side in (-1, 1):
            m.beam((side * 3.35, y, 5.32), (0, y, ridge - 0.07), 0.11, 0.11, 'wood_raw')
    for x in (-1.1, 1.1):
        m.box((x, (roof_y0 + roof_y1) / 2, 5.11), (0.14, roof_y1 - roof_y0 - 0.2, 0.12), 'wood_raw')

    for y, facing in ((roof_y0, -1), (roof_y1, 1)):
        for i in range(24):
            x = -3.4 + 6.8 * (i + 0.5) / 24
            top = eave + (ridge - eave) * (1 - abs(x) / 3.55)
            m.box((x, y, (4.9 + top) / 2 - 0.03 * (i % 2)), (0.268, 0.05, top - 4.9), 'wood_dark', bevel=0.007, grain=2)
        for side in (-1, 1):
            m.beam((side * 3.62, y + facing * 0.19, eave - 0.03), (0, y + facing * 0.19, ridge + 0.0), 0.06, 0.2,
                   'wood_raw', bevel=0.015)
    sign_at = vec(0, roof_y1 + 0.05, 5.18)
    m.lathe([(0.0, 0.03), (0.2, 0.03), (0.2, 0.0)], 20, 'brass', sign_at, rx(-90))

    for side in (-1, 1):
        for i in range(17):
            y = roof_y0 + 0.25 + (roof_y1 - roof_y0 - 0.5) * i / 16 + m.rng.uniform(-0.18, 0.18)
            length = m.rng.uniform(0.12, 0.42)
            m.lathe([(0.0, -length), (0.012, -length * 0.55), (0.032, 0.0)], 5, 'cream', (side * 3.56, y, eave - 0.01),
                    mat='snow', angle=60, snow=1.0, uv=lambda i, a, v: (a * 0.2, i * 0.3))
        surface = lambda xs, ys, side=side: (ridge - eave) * (1 - np.abs(xs + side * 1.775) / 3.55)
        m.snow_cap(vec(side * 1.775, (roof_y0 + roof_y1) / 2, eave + 0.015), 3.58, roof_y1 - roof_y0 + 0.2, 0.30,
                   res=0.4, lip=0.07, corner=0.35, surface=surface, rough=0.22, seed=4 + side)
    crest = [(0, y, ridge + 0.20 + 0.03 * np.sin(y * 2.1)) for y in np.linspace(roof_y0 + 0.3, roof_y1 - 0.3, 24)]
    radius = [0.07] + [0.14 + 0.025 * np.sin(k * 1.7) for k in range(22)] + [0.07]
    m.tube(crest, radius, 6, 'cream', mat='snow', angle=75, snow=1.0, uv=lambda u, v: (u, v))

    house_x = (-3.3, -0.9)
    back, front = -6.75, -5.15
    door = [(0.55, 1.55, 0.0, 2.15)]
    for x in house_x:
        for y in (back, front):
            m.box((x, y, 2.45), (0.2, 0.2, 4.9), 'wood_dark', bevel=0.03)
    boards(m, (house_x[0], front), (house_x[1], front), 0.0, 2.5, 'wood_raw', skip=door)
    boards(m, (house_x[1], back), (house_x[0], back), 0.0, 2.5, 'wood_grey')
    boards(m, (house_x[0], back), (house_x[0], front), 0.0, 2.5, 'wood_grey')
    boards(m, (house_x[1], front), (house_x[1], back), 0.0, 2.5, 'wood_raw')
    corners = [(house_x[0], front), (house_x[1], front), (house_x[1], back), (house_x[0], back)]
    for (ax, ay), (bx, by) in zip(corners, corners[1:] + corners[:1]):
        sheet = [[(ax + (bx - ax) * i / 3, ay + (by - ay) * i / 3, z) for z in (2.56, 4.9)] for i in range(4)]
        m.grid(sheet, 'corrugated', flip=True)
        m.beam((ax, ay, 2.54), (bx, by, 2.54), 0.12, 0.11, 'wood_dark', bevel=0.015)
    m.box((-2.25, front - 0.02, 1.075), (0.94, 0.05, 2.12), 'paint_red', bevel=0.012, grain=2)
    for z in (0.45, 1.7):
        m.box((-2.4, front + 0.015, z), (0.6, 0.02, 0.07), 'iron', bevel=0.006)
    m.tube([(-1.92, front + 0.03, 1.12), (-1.90, front + 0.08, 1.07), (-1.92, front + 0.03, 0.98)], 0.016, 6, 'iron')
    window(m, (-2.1, front + 0.015, 3.4), 0.95, 0.75, 0, 2)
    m.box((-2.1, front + 0.02, 4.45), (2.5, 0.12, 0.2), 'wood_dark', bevel=0.025)

    cx0, cx1, cy0, cy1 = 0.75, 3.3, -6.75, -4.7
    m.box(((cx0 + cx1) / 2, (cy0 + cy1) / 2, 0.16), (cx1 - cx0 + 0.25, cy1 - cy0 + 0.25, 0.42), 'concrete', bevel=0.04)
    for x in (cx0, cx1):
        for y in (cy0, cy1):
            m.box((x, y, 1.65), (0.17, 0.17, 2.6), 'wood_dark', bevel=0.025)
            m.box((x, y, 4.0), (0.15, 0.15, 1.9), 'wood_dark', bevel=0.02)
    boards(m, (cx0, cy1), (cx1, cy1), 0.37, 1.35, 'wood_red')
    boards(m, (cx1, cy1), (cx1, cy0), 0.37, 1.35, 'wood_red')
    boards(m, (cx1, cy0), (cx0, cy0), 0.37, 2.75, 'wood_grey')
    boards(m, (cx0, cy0), (cx0, cy1), 0.37, 2.75, 'wood_raw', skip=[(0.5, 1.4, 0.37, 2.4)])
    boards(m, (cx0, cy1), (cx1, cy1), 2.5, 2.8, 'wood_raw')
    boards(m, (cx1, cy1), (cx1, cy0), 2.5, 2.8, 'wood_raw')
    window(m, ((cx0 + cx1) / 2, cy1, 1.94), cx1 - cx0 - 0.3, 1.1, 0, 3)
    window(m, (cx1, (cy0 + cy1) / 2, 1.94), cy1 - cy0 - 0.3, 1.1, 90, 2)
    m.box((cx0 - 0.02, cy0 + 0.95, 1.39), (0.05, 0.86, 2.0), 'paint_red', bevel=0.012, grain=2)
    m.box(((cx0 + cx1) / 2, -5.1, 1.0), (1.7, 0.45, 0.5), 'cream', bevel=0.05)
    for k, x in enumerate(np.linspace(1.4, 2.6, 5)):
        m.rod((x, -5.0, 1.24), (x, -4.97, 1.36), 0.022, 'vermilion' if k % 2 else 'iron', 6)
    lamp(m, (2.0, -5.7, 2.45), 1.3, 0.2)
    m.box(((cx0 + cx1) / 2, (cy0 + cy1) / 2, 2.86), (cx1 - cx0 + 0.55, cy1 - cy0 + 0.6, 0.11), 'wood_dark', bevel=0.02)
    m.snow_cap(vec((cx0 + cx1) / 2, (cy0 + cy1) / 2, 2.91), cx1 - cx0 + 0.55, cy1 - cy0 + 0.6, 0.24, res=0.18,
               lip=0.05)
    for side in (-1, 1):
        m.beam((side * 3.3, -4.9, 3.9), (side * 3.3, -3.9, 4.92), 0.13, 0.13, 'wood_dark', bevel=0.02)

    for x, y in ((-2.6, 4.6), (2.6, 4.6), (-2.9, -1.0), (2.9, -1.0)):
        lamp(m, (x * 0.55, y, 4.66), 1.4, 0.2)
    lamp(m, (-2.25, front + 0.22, 2.55), 1.0, 0.05)
    m.rod((-2.25, front, 2.71), (-2.25, front + 0.22, 2.71), 0.018, 'iron', 5)

    for at, stretch, scale, seed in (((0, -2.6, 0), (1, 1), 0.95, 5), ((0, 3.7, 0), (1, 1), 0.75, 6),
                                     ((-2.0, -6.65, 0), (1.05, 0.34), 0.9, 7), ((2.0, -6.65, 0), (1.0, 0.34), 0.85, 8),
                                     ((-3.2, -5.9, 0), (0.28, 0.85), 0.9, 9)):
        m.drift(at, [(1.3 * scale, -0.05), (1.02 * scale, 0.07), (0.68 * scale, 0.19), (0.3 * scale, 0.21)],
                14, wobble=0.11, stretch=stretch, seed=seed)
    empties = {'cable_L': (-ROPE_X, 7.0, STATION_ROPE_Z), 'cable_R': (ROPE_X, 7.0, STATION_ROPE_Z)}
    return m, empties


def return_mast():
    m = Mesh(51)
    m.lathe([(0.83, -1.3), (0.74, 0.62), (0.62, 0.74), (0, 0.74)], 16, 'concrete')
    m.lathe([(0.42, 0.74), (0.42, 0.83), (0.29, 0.84), (0.23, 4.04),
             (0.42, 4.12), (0.42, 4.27), (0.14, 4.28), (0.14, 5.1)], 16, 'galv')
    bullwheel(m, (0, 0, STATION_ROPE_Z))
    m.tube([(ROPE_X * np.cos(a), ROPE_X * np.sin(a), STATION_ROPE_Z)
            for a in np.linspace(0, np.pi, 25)], 0.028, 6, 'iron')
    for x in (-0.55, 0.55):
        m.box((x, -1.19, 2.42), (0.115, 0.155, 5.32), 'galv')
        m.beam((x, -1.19, 2.95), (0, 0, 4.1), 0.1, 0.14, 'galv')
        m.rod((x * 0.57, -1.19, 2.18), (x * 0.57, -1.19, 4.98), 0.023, 'iron')
    for k in range(5):
        m.box((0, -1.19, 1.28 + k * 0.22), (0.96, 0.64, 0.21), 'concrete', bevel=0.021)
    m.box((0, -1.19, 2.3), (1.04, 0.71, 0.12), 'paint_red')
    m.snow_cap(vec(0, -1.19, 2.36), 1.04, 0.71, 0.13)
    m.box((0, -0.54, 5.03), (1.32, 1.78, 0.34), 'paint_red', bevel=0.046)
    m.snow_cap(vec(0, -0.54, 5.2), 1.32, 1.78, 0.25)
    m.drift((0, 0, 0), [(0.87, -0.12), (0.78, 0.54), (0.66, 0.82), (0.33, 0.87)], 16)
    return m, {}


def assets():
    return [('lift_pylon', lambda: pylon(1), {'ground': 0.0, 'reach': 1.2, 'dust': 0.45}),
            ('lift_pylon_lod1', lambda: pylon(0), {'ground': 0.0, 'reach': 1.2, 'dust': 0.45}),
            ('lift_chair', lambda: chair(1), {'ground': None, 'reach': 0.7, 'dust': 0.55}),
            ('lift_chair_lod1', lambda: chair(0), {'ground': None, 'reach': 0.7, 'dust': 0.55}),
            ('lift_chair19', lambda: chair(1, True), {'ground': None, 'reach': 0.7, 'dust': 0.45}),
            ('lift_return', return_mast, {'ground': 0.0, 'reach': 1.2, 'dust': 0.52}),
            ('lift_station', station, {'ground': 0.0, 'reach': 2.2, 'dust': 0.5})]
