import numpy as np

from lib import Mesh, band_uv, vec, rx, ry, rz, unit
from lantern import storm_lantern

TRACK_X = 1.62
TRACK_W = 1.01
HUB_Z = 0.50
BELT_R = 0.46
AXLE_Y = 1.72


def belt_path(steps):
    run = 2 * AXLE_Y
    total = 2 * run + 2 * np.pi * BELT_R
    out = []
    for i in range(steps):
        s = total * i / steps
        if s < run:
            y, z, t = -AXLE_Y + s, HUB_Z - BELT_R, (1, 0)
        elif s < run + np.pi * BELT_R:
            a = -np.pi / 2 + (s - run) / BELT_R
            y, z, t = AXLE_Y + BELT_R * np.cos(a), HUB_Z + BELT_R * np.sin(a), (-np.sin(a), np.cos(a))
        elif s < 2 * run + np.pi * BELT_R:
            y, z, t = AXLE_Y - (s - run - np.pi * BELT_R), HUB_Z + BELT_R, (-1, 0)
        else:
            a = np.pi / 2 + (s - 2 * run - np.pi * BELT_R) / BELT_R
            y, z, t = -AXLE_Y + BELT_R * np.cos(a), HUB_Z + BELT_R * np.sin(a), (-np.sin(a), np.cos(a))
        out.append((y, z, t[0], t[1]))
    return out


def track(m, x, detail):
    loop = belt_path(72 if detail else 28)
    loop.append(loop[0])
    belt = [[(x + dx, y, z) for dx in (-TRACK_W / 2, TRACK_W / 2)] for y, z, _, _ in loop]
    m.grid(belt, 'rubber', thickness=0.05, flip=True, angle=60)
    side = np.sign(x)
    if detail:
        for i, (y, z, ty, tz) in enumerate(belt_path(48)):
            out = vec(0, tz, -ty)
            pitch = np.degrees(np.arctan2(tz, ty))
            if z < 0.07:
                continue
            at = vec(x, y, z)
            m.box(at + out * 0.041, (TRACK_W + 0.14, 0.094, 0.085), 'galv', rx(pitch), bevel=0)
            m.box(at + out * 0.089, (TRACK_W + 0.14, 0.034, 0.025), 'cream', rx(pitch), bevel=0)
            if z > 0.77 and i % 4 != 1:
                a = at + out * 0.017 + vec(m.rng.uniform(-0.19, 0.19), ty * 0.095, tz * 0.095)
                start = len(m.verts)
                m.drift((0, 0, 0), [(0.115, -0.026), (0.083, 0.032), (0, m.rng.uniform(0.04, 0.092))],
                        7, wobble=0.035, stretch=(m.rng.uniform(1.1, 2.9), 0.77), seed=i)
                for j in range(start, len(m.verts)):
                    m.verts[j] = a + rx(pitch + 180) @ m.verts[j]
    else:
        for y, z, ty, tz in belt_path(32):
            if z > 0.08:
                m.box((x, y + tz * 0.05, z - ty * 0.05), (TRACK_W + 0.14, 0.092, 0.09),
                      'galv', rx(np.degrees(np.arctan2(tz, ty))), bevel=0)
    wheels = [(-AXLE_Y, 0.40), (-0.86, 0.40), (0.0, 0.40), (0.86, 0.40), (AXLE_Y, 0.40)]
    sides = 16 if detail else 8
    for y, r in wheels:
        at = (x + side * 0.29, y, HUB_Z)
        m.lathe([(0.0, -0.16), (r * 0.9, -0.16), (r, -0.12), (r, 0.12), (r * 0.9, 0.16), (r * 0.72, 0.16),
                 (r * 0.66, 0.09), (r * 0.3, 0.10), (r * 0.24, 0.2), (0.0, 0.2)], sides,
                ['rubber', 'rubber', 'rubber', 'rubber', 'rubber', 'iron', 'paint_red', 'iron', 'galv'],
                at, ry(side * 90))
        if detail:
            for k in range(6):
                a = 2 * np.pi * k / 6
                p = vec(at[0] + side * 0.11, y + 0.17 * np.cos(a), HUB_Z + 0.17 * np.sin(a))
                m.rod(p, p + vec(side * 0.03, 0, 0), 0.022, 'iron', 6)
    m.box((x - side * 0.25, 0, HUB_Z + 0.02), (0.16, 3.4, 0.2), 'iron', bevel=0.03 if detail else 0)


def round_lamp(m, at, direction, radius, detail=1):
    at = vec(*at)
    d = unit(vec(*direction))
    z = vec(0, 0, 1)
    side = unit(np.cross(z, d))
    rot = np.column_stack([side, np.cross(d, side), d])
    sides = 14 if detail else 8
    m.lathe([(0.0, -radius * 1.1), (radius * 0.7, -radius * 0.9), (radius * 1.12, -radius * 0.25),
             (radius * 1.16, 0.015), (radius, 0.015)], sides, 'iron', at, rot)
    m.lathe([(radius, 0.008), (radius * 0.66, radius * 0.22), (0.0, radius * 0.32)], sides, 'brass', at, rot,
            mat='lamp', angle=70)


def cab(m, detail):
    steps = 5 if detail else 2

    def rim(width, front, rear, radius, z):
        points = []
        for sx, sy, start in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)):
            cy = front - radius if sy > 0 else rear + radius
            for a in np.deg2rad(np.linspace(start, start + 90, steps + 1)):
                points.append(vec(sx * (width - radius) + radius * np.cos(a), cy + radius * np.sin(a), z))
        return points + points[:1]

    def shell(rings, band):
        m.grid(list(zip(*rings)), band, angle=42)
        for ring, flip in ((rings[0], True), (rings[-1], False)):
            face = list(range(len(ring) - 1))
            if flip:
                face.reverse()
            m.add(ring[:-1], [face], [[band_uv(band, ring[i][0], (ring[i][1] + 0.6) / 2.6) for i in face]])

    lower = rim(1.24, 1.92, -0.58, 0.39, 1.66)
    upper = rim(1.10, 1.44, -0.53, 0.31, 2.89)
    shell([rim(1.03, 1.69, -0.51, 0.35, 1.24), rim(1.21, 1.91, -0.59, 0.4, 1.49), lower], 'vermilion')
    shell([rim(1.17, 1.55, -0.62, 0.32, 2.87), rim(1.19, 1.57, -0.62, 0.32, 2.96),
           rim(1.04, 1.39, -0.5, 0.32, 3.08)], 'vermilion')
    m.grid(list(zip(lower, upper)), 'teal', mat='cabin_glass', angle=48)
    for ring in (lower, upper):
        m.tube(ring[:-1], 0.055, 6, 'rubber', closed=True, snow=0)
    for s in (-1, 1):
        for y0, y1, width in ((1.53, 1.13, 0.088), (0.30, 0.22, 0.065), (-0.2, -0.22, 0.08)):
            a, b = (s * 1.24, y0, 1.65), (s * 1.10, y1, 2.91)
            m.rod(a, b, width, 'rubber', 8 if detail else 5)
            if detail and y0 != 0.30:
                m.rod(vec(*a) + vec(s * 0.042, 0, 0), vec(*b) + vec(s * 0.042, 0, 0), width * 0.8, 'vermilion', 7)
        m.beam((s * 1.13, -0.4, 1.54), (s * 1.08, -0.47, 2.91), 0.29, 0.15, 'vermilion', bevel=0.035)
        if detail:
            m.tube([(s * 1.23, 0.31, 1.55), (s * 1.31, 0.31, 1.62),
                    (s * 1.24, 0.25, 2.22), (s * 1.18, 0.25, 2.25)], 0.025, 6, 'galv')
            m.box((s * 1.237, 0.53, 1.58), (0.047, 0.22, 0.06), 'rubber', bevel=0.012)
            m.rod((s * 1.236, 0.3, 1.58), (s * 1.09, 0.31, 1.29), 0.012, 'rubber', 5)
            m.rod((s * 0.82, 1.94, 1.63), (s * 0.42, 1.77, 2.18), 0.023, 'iron', 5)
            m.beam((s * 0.69, 1.88, 1.87), (s * 0.12, 1.63, 2.51), 0.045, 0.043, 'rubber', bevel=0)
            m.tube([(s * 1.23, 1.48, 1.62), (s * 1.64, 1.64, 1.82), (s * 1.71, 1.78, 2.2)], 0.024, 6, 'iron')
        m.tube([(s * 1.10, 1.13, 2.77), (s * 1.62, 1.54, 2.75),
                (s * 1.71, 1.73, 2.65), (s * 1.71, 1.78, 2.27)], 0.032, 6, 'iron')
        m.box((s * 1.71, 1.78, 2.33), (0.245, 0.138, 0.46), 'rubber', rz(s * 16), bevel=0.059 if detail else 0)
        if detail:
            m.box((s * 1.72, 1.77, 2.03), (0.226, 0.125, 0.12), 'rubber', rz(s * 16), bevel=0.024)
            m.rod((s * 1.08, 1.09, 2.87), (s * 1.7, 1.77, 2.44), 0.024, 'galv', 6)
        m.box((s * 1.73, 1.71, 2.33), (0.205, 0.016, 0.40), 'galv', rz(s * 16), bevel=0)
        m.box((s * 0.85, 1.876, 1.48), (0.52, 0.17, 0.27), 'rubber', rz(-s * 14), bevel=0.058 if detail else 0)
        round_lamp(m, (s * 0.75, 1.996, 1.49), (s * 0.18, 1, 0), 0.103, detail)
        m.box((s * 0.99, 1.94, 1.49), (0.108, 0.04, 0.118), 'brass', rz(-s * 14), bevel=0)
        round_lamp(m, (s * 0.78, -0.62, 2.99), (s * 0.2, -1, -0.2), 0.09, detail)
        m.rod((s * 1.0, 1.31, 2.99), (s * 1.0, 1.43, 3.17), 0.041, 'iron', 6)
    m.box((0, 1.9, 1.475), (1.25, 0.09, 0.215), 'iron', bevel=0.039 if detail else 0)
    if detail:
        for z in (1.414, 1.474, 1.534):
            m.box((0, 1.954, z), (1.08, 0.026, 0.018), 'galv', bevel=0)
        m.rod((-0.9, -0.24, 3.02), (-0.98, -0.52, 3.91), 0.012, 'rubber', 5)
    m.rod((-1.15, 1.43, 3.13), (1.15, 1.43, 3.13), 0.042, 'iron', 8)
    for x in (-0.94, -0.48, 0.48, 0.94):
        round_lamp(m, (x, 1.56, 3.18), (x * 0.24, 1, -0.16), 0.115, detail)
    m.lathe([(0.13, 0), (0.13, 0.22), (0.105, 0.25)], 10, 'rubber', (0.7, -0.05, 3.07))
    m.lathe([(0.104, 0), (0.095, 0.13), (0.065, 0.17), (0, 0.18)], 10, 'vermilion',
            (0.7, -0.05, 3.32), mat='lamp', angle=70)


def blade(m, detail):
    nu, nv = (31, 10) if detail else (11, 5)
    pts = np.zeros((nu, nv, 3))
    for i, x in enumerate(np.linspace(-2.5, 2.5, nu)):
        wing = max(abs(x) - 1.95, 0)
        for j, t in enumerate(np.linspace(0, 1, nv)):
            pts[i, j] = (x, 3.0 - 0.27 * np.sin(np.pi * t * 0.92) + 0.55 * wing + 0.06 * t, 0.045 + (0.93 + 0.35 * wing) * t)
    m.grid(pts, 'iron', thickness=0.055, flip=True, angle=60)
    if detail:
        scrape = pts[:, :4].copy()
        scrape[:, :, 1] += 0.009
        for row in scrape:
            row[-1] += (row[-2] - row[-1]) * m.rng.uniform(0, 0.96)
        m.grid(scrape, 'galv', flip=True)
        for _ in range(78):
            x = m.rng.uniform(-1.84, 1.84)
            k = m.rng.integers(2, nv - 2)
            a, b = pts[nu // 2, k:k + 2] + vec(x, 0.014, 0)
            start = a + (b - a) * m.rng.uniform(0, 0.5)
            end = b + vec(m.rng.uniform(-0.055, 0.055), 0, 0)
            width = vec(m.rng.uniform(0.003, 0.016), 0, 0)
            m.add([start, end, end + width * 0.4, start + width], [[0, 1, 2, 3]],
                  [[band_uv('galv', x + u, v) for u, v in ((0, 0), (0, 1), (0.02, 1), (0.02, 0))]])
        for x in np.linspace(-1.86, 1.86, 23):
            m.rod((x, 2.94, 0.116), (x, 2.99, 0.116), 0.021, 'iron', 6)
        bank = []
        for x in np.linspace(-2.38, 2.38, 68):
            y = 3 + max(abs(x) - 1.95, 0) * 0.55
            h = max(0.012, 0.105 + 0.13 * np.cos(x * 2.26 + 1.8) + 0.053 * np.sin(9 * x) + m.rng.uniform(-0.03, 0.035))
            bank.append([(x, y + d * h, 0.062 + h * z + m.rng.uniform(-0.016, 0.016))
                         for d, z in ((-0.95, 0.56), (-0.42, 1), (0.06, 0.81), (0.51, 0.43), (1.25, -0.4))])
        m.grid(bank, 'cream', mat='snow', angle=72, snow=1)
        for i in range(28):
            x = m.rng.uniform(-2.23, 2.23)
            r = m.rng.uniform(0.032, 0.118)
            m.drift((x, 3.13 + m.rng.uniform(-0.08, 0.14), 0.06),
                    [(1.3 * r, -r), (r, r * 0.46), (r * 0.56, r * 0.78), (0, r * 0.84)],
                    7, wobble=0.044, stretch=(1.36, 1), seed=i)
    for row, band, r in ((0, 'iron', 0.04), (nv - 1, 'galv', 0.045)):
        m.tube(pts[:, row], r, 6 if detail else 4, band)
    for side in (-1, 1):
        profile = [(pts[0, j, 1], pts[0, j, 2]) for j in range(nv)]
        m.rod((side * 2.39, 3.07, 0.86), (side * 2.42, 3.23, 1.48), 0.023, 'iron', 6)
        m.rod((side * 2.42, 3.23, 1.41), (side * 2.43, 3.24, 1.63), 0.029, 'vermilion', 6)
        if detail:
            m.tube([(side * 0.48, 1.76, 1.15), (side * 0.53, 2.08, 1.19),
                    (side * 0.59, 2.43, 1.11), (side * 0.67, 2.62, 0.71)], 0.032, 6, 'rubber')
            m.rod((side * 1.93, 2.78, 0.1), (side * 1.93, 2.79, 0.94), 0.057, 'iron', 8)
        m.tube([(side * 2.5, y, z) for y, z in profile], 0.042, 6 if detail else 4, 'iron')
        m.beam((side * 0.85, 1.9, 0.82), (side * 1.25, 2.74, 0.5), 0.17, 0.14, 'iron', bevel=0.025 if detail else 0)
        m.rod((side * 0.55, 2.05, 1.12), (side * 0.6, 2.45, 0.93), 0.075, 'paint_red', 8)
        m.rod((side * 0.6, 2.45, 0.93), (side * 0.64, 2.76, 0.8), 0.045, 'galv', 8)
    if detail:
        for s in (-1, 1):
            m.beam((s * 1.95, 2.98, 0.98), (s * 2.5, 3.29, 1.19), 0.08, 0.14, 'vermilion')
            for i in range(6):
                m.rod((s * (1.95 + i * 0.105), 2.98 + i * 0.058, 0.99 + i * 0.038),
                      (s * (1.95 + i * 0.105), 2.88 + i * 0.058, 1.27), 0.022, 'iron', 5)
        m.rod((-2.48, 3.17, 1.27), (2.48, 3.17, 1.27), 0.03, 'iron')
        for x in np.linspace(-1.94, 1.94, 21):
            m.rod((x, 2.99, 0.97), (x, 3.17, 1.27), 0.02, 'iron', 4)
        for t in (0.33, 0.67):
            m.rod((-2.42, 2.99 + t * 0.18, 0.97 + 0.3 * t), (2.42, 2.99 + t * 0.18, 0.97 + 0.3 * t), 0.017, 'iron', 4)
        for x in (-1.5, -0.5, 0.5, 1.5):
            spine = [(x, pts[nu // 2, j, 1] - 0.075, pts[nu // 2, j, 2]) for j in range(nv)]
            m.tube(spine, 0.03, 4, 'iron', phase=45, angle=30)


def tiller(m, detail):
    sides = 14 if detail else 8
    for side in (-1, 1):
        m.beam((side * 0.55, -2.1, 0.95), (side * 0.75, -3.05, 0.66), 0.16, 0.13, 'iron', bevel=0.025 if detail else 0)
        m.box((side * 2.46, -3.18, 0.36), (0.09, 0.62, 0.5), 'iron', bevel=0.03 if detail else 0)
    m.tube([(-2.44, -3.16, 0.30), (2.44, -3.16, 0.30)], 0.19, sides, 'iron')
    nv = 9 if detail else 4
    hood = [[(x, -3.16 + 0.32 * np.cos(a), 0.30 + 0.32 * np.sin(a)) for a in np.linspace(0.25, 2.65, nv)]
            for x in np.linspace(-2.44, 2.44, 9 if detail else 3)]
    m.grid(hood, 'vermilion', thickness=0.03, angle=60, flip=False)
    for s in (-1, 1):
        m.beam((s * 0.86, -2.04, 1.07), (s * 1.88, -3.16, 0.68), 0.14, 0.13, 'iron', bevel=0)
        m.rod((s * 0.61, -2.09, 1.25), (s * 0.83, -2.94, 0.76), 0.065, 'vermilion', 7)
        m.rod((s * 0.83, -2.94, 0.76), (s * 0.9, -3.13, 0.67), 0.043, 'galv', 6)
        m.tube([(s * 0.32, -2.16, 1.19), (s * 0.41, -2.52, 1.27), (s * 0.5, -2.92, 1.08),
                (s * 0.54, -3.2, 0.6)], 0.043, 6, 'rubber')
        m.box((s * 2.32, -3.18, 0.51), (0.27, 0.66, 0.34), 'iron', bevel=0.06 if detail else 0)
    m.tube([(-2.4, -3.02, 0.67), (2.4, -3.02, 0.67)], 0.055, 8 if detail else 4, 'iron')
    nu = 41 if detail else 5
    flap = []
    for i, x in enumerate(np.linspace(-2.45, 2.45, nu)):
        tooth = 0.035 if i % 2 else 0.0
        flap.append([(x, -3.45, 0.38), (x, -3.60, 0.17), (x, -3.74, 0.045 + tooth)])
    m.grid(flap, 'rubber', 'props_ds', angle=60)
    if detail:
        for x in np.arange(-2.28, 2.3, 0.19):
            a = x * 4.1
            d = vec(0, np.cos(a), np.sin(a))
            base = vec(x, -3.16, 0.30)
            m.rod(base + d * 0.17, base + d * 0.27, 0.025, 'galv', 4)


def winch(m, detail):
    sides = 20 if detail else 10
    m.lathe([(0.68, 1.87), (0.68, 2.03), (0.52, 2.08), (0.52, 2.16), (0, 2.16)], sides,
            ['iron', 'galv', 'rubber', 'iron'], (0, -1.38, 0))
    m.lathe([(0, -0.59), (0.49, -0.59), (0.49, -0.52), (0.39, -0.52), (0.39, 0.52),
             (0.49, 0.52), (0.49, 0.59), (0, 0.59)], sides, 'iron', (0, -1.38, 2.56), ry(90))
    if detail:
        for x in np.linspace(-0.48, 0.48, 12):
            m.lathe([(0.39, -0.04), (0.406, 0), (0.39, 0.04)], 14, 'galv', (x, -1.38, 2.56), ry(90))
    for s in (-1, 1):
        m.lathe([(0.52, 0), (0.53, 0.094), (0.44, 0.18), (0.14, 0.18), (0.13, 0.21), (0, 0.21)], sides,
                ['vermilion', 'vermilion', 'vermilion', 'iron', 'galv'], (s * 0.59, -1.38, 2.56), ry(s * 90))
        m.beam((s * 0.44, -1.2, 2.05), (s * 0.65, -1.42, 2.51), 0.37, 0.14, 'vermilion')
        a = (s * 0.61, -1.37, 2.91)
        b = (s * 0.39, -1.81, 3.28)
        c = (s * 0.18, -2.96, 3.04)
        tip = (s * 0.11, -3.46, 2.44)
        for p, q, t in [(a, b, 0.18), (b, c, 0.13), (c, tip, 0.19), (a, c, 0.094)]:
            m.beam(p, q, 0.124, t, 'vermilion', bevel=0.018 if detail else 0)
        m.rod((s * 0.54, -1.8, 2.54), (s * 0.29, -2.53, 2.86), 0.052, 'iron', 7)
        m.rod((s * 0.29, -2.53, 2.86), c, 0.031, 'galv', 6)
        if detail:
            for p in (b, c, tip):
                m.rod(vec(*p) - vec(0.098, 0, 0), vec(*p) + vec(0.098, 0, 0), 0.052, 'galv', 7)
    m.rod((-0.26, -2.94, 2.97), (0.26, -2.94, 2.97), 0.143, 'iron', sides)
    m.rod((-0.15, -3.46, 2.44), (0.15, -3.46, 2.44), 0.135, 'galv', sides)
    m.tube([(0, -1.4, 2.97), (0, -2.97, 3.11), (0, -3.56, 2.52), (0, -3.57, 2.23)], 0.029, 6, 'rubber')
    m.tube([(0, -3.57, 2.25), (0, -3.57, 2.05), (0, -3.52, 1.98), (0, -3.42, 1.98),
            (0, -3.37, 2.07)], 0.036, 6, 'galv')


def groomer(detail=1):
    m = Mesh(71)
    bevel = 0.06 if detail else 0
    for side in (-1, 1):
        track(m, side * TRACK_X, detail)
    m.box((0, -0.15, 0.86), (2.3, 4.0, 0.5), 'iron', bevel=bevel)
    m.box((0, -0.2, 1.22), (2.36, 4.1, 0.3), 'paint_red', bevel=bevel)
    for side in (-1, 1):
        m.box((side * 1.27, -0.22, 1.14), (0.31, 3.58, 0.086), 'iron', bevel=0.02 if detail else 0)
        m.box((side * 1.35, 0.82, 1.18), (0.44, 0.74, 0.064), 'iron', bevel=0)
    m.box((0, -1.42, 1.66), (2.12, 1.55, 0.62), 'paint_red', bevel=0.2 if detail else 0)
    m.box((0, -2.22, 1.62), (1.6, 0.05, 0.4), 'iron', bevel=0.012 if detail else 0)
    if detail:
        for z in np.linspace(1.48, 1.76, 5):
            m.box((0, -2.255, z), (1.5, 0.03, 0.03), 'galv', bevel=0)
        for side in (-1, 1):
            for y in np.linspace(-1.9, -0.95, 8):
                m.box((side * 1.066, y, 1.66), (0.022, 0.055, 0.34), 'iron', rx(12), bevel=0)
            m.tube([(side * 1.24, -0.5, 1.34), (side * 1.27, -0.5, 2.3), (side * 1.27, -0.36, 2.42)], 0.022, 6,
                   'galv')
            for y in np.arange(0.49, 1.21, 0.097):
                m.box((side * 1.35, y, 1.222), (0.44, 0.026, 0.022), 'galv', bevel=0)
            for j in range(4):
                m.drift((side * m.rng.uniform(1.28, 1.44), m.rng.uniform(0.49, 1.17), 1.22),
                        [(0.155, -0.016), (0.103, 0.033), (0, 0.052)], 8, wobble=0.036, stretch=(0.8, 1.27), seed=j)
            m.tube([(side * 1.37, -1.78, 1.15), (side * 1.37, -1.75, 1.5), (side * 1.37, -1.63, 1.59),
                    (side * 1.37, -0.35, 1.59), (side * 1.37, -0.25, 1.5), (side * 1.37, -0.22, 1.15)],
                   0.027, 6, 'iron')
            m.tube([(side * 0.98, -2.0, 1.95), (side * 0.98, -1.9, 2.14), (side * 0.98, -0.95, 2.14),
                    (side * 0.98, -0.85, 1.95)], 0.02, 6, 'galv')
            m.tube([(side * 1.35, -1.97, 1.12), (side * 1.42, -1.98, 2.06),
                    (side * 1.42, -1.84, 2.21), (side * 1.42, -0.79, 2.21),
                    (side * 1.42, -0.68, 2.09), (side * 1.35, -0.68, 1.17)], 0.032, 6, 'galv')
            for i in range(3):
                x = side * (0.83 + i * 0.062)
                m.tube([(x, -1.36, 2.61), (x, -1.68, 2.7), (x, -2.03, 2.61),
                        (x, -2.29, 2.23 - i * 0.1), (x, -2.33, 1.81 - i * 0.08),
                        (x, -2.14, 1.68 - i * 0.08)], 0.027, 5, 'rubber')
    cab(m, detail)
    for side in (-1, 1):
        round_lamp(m, (side * 0.85, -2.3, 1.32), (0, -1, 0), 0.055, detail)
    m.tube([(0.86, -0.72, 1.6), (0.86, -0.72, 3.02), (0.86, -0.8, 3.16)], 0.085, 10 if detail else 6, 'iron')
    m.lathe([(0.105, 0.0), (0.105, 0.55)], 10 if detail else 6, 'galv', (0.86, -0.72, 2.2))
    blade(m, detail)
    tiller(m, detail)
    winch(m, detail)
    res = 0.17 if detail else 0.45
    roof = []
    wind = np.random.default_rng(200)
    for x in np.linspace(-0.98, 0.98, 30 if detail else 14):
        row = []
        for y in np.linspace(-0.46, 1.34, 23 if detail else 12):
            u = x + wind.uniform(-0.027, 0.027)
            v = y + wind.uniform(-0.031, 0.031)
            cross = v + 0.29 * u + 0.052 * np.sin(u * 6 + v * 7)
            streak = np.sin(cross * 15) * 0.013 + np.sin(cross * 31 + u * 2) * 0.009
            depth = 0.024 + streak - 0.037 * u + wind.uniform(-0.009, 0.009)
            depth -= 0.04 * np.exp(-((u + 0.32) ** 2 + (v - 0.58) ** 2) * 6)
            edge = min(0.95 - abs(u), 1.29 - v, v + 0.43)
            row.append((u, v, 3.08 + max(-0.024, min(depth, edge * 0.49))))
        roof.append(row)
    m.grid(roof, 'cream', mat='snow', angle=72, snow=1)
    m.snow_cap(vec(-0.9, 3.00, 1.013), 1.6, 0.085, 0.06, res=res * 0.6, lip=0.01)
    m.snow_cap(vec(1.25, 3.00, 1.013), 0.9, 0.085, 0.045, res=res * 0.6, lip=0.01)
    return m, {}


RUNNER_X = 0.55


def runner(m, x):
    curve = [(x, -1.28, 0.05), (x, -0.6, 0.032), (x, 0.55, 0.032), (x, 0.95, 0.07), (x, 1.25, 0.2), (x, 1.42, 0.40),
             (x, 1.43, 0.58), (x, 1.32, 0.68), (x, 1.19, 0.66), (x, 1.15, 0.57), (x, 1.22, 0.52)]
    m.tube(curve, [0.032] * 7 + [0.026, 0.022, 0.018, 0.015], 6, 'iron')
    for y in (-0.9, -0.1, 0.68):
        m.tube([(x, y - 0.1, 0.045), (x, y, 0.13), (x * 0.96, y + 0.07, 0.24), (x * 0.98, y + 0.02, 0.36),
                (x * 0.92, y - 0.03, 0.47)], 0.022, 6, 'iron')
        m.tube([(x, y + 0.2, 0.045), (x * 0.96, y + 0.07, 0.24)], 0.016, 5, 'iron')
    m.tube([(x * 0.97, -1.0, 0.25), (x * 0.97, 0.75, 0.25), (x, 1.1, 0.3), (x, 1.42, 0.42)], 0.016, 5, 'iron')


SIDE = [(-1.10, 0.46), (0.72, 0.46), (0.98, 0.55), (1.12, 0.74), (1.18, 1.02), (1.11, 1.05), (1.02, 0.86),
        (0.88, 0.76), (0.55, 0.74), (0.22, 0.75), (0.08, 0.90), (-0.06, 0.78), (-0.45, 0.76), (-0.68, 0.86),
        (-0.88, 1.10), (-1.07, 1.24), (-1.24, 1.24), (-1.27, 1.14), (-1.15, 1.10), (-1.17, 0.82)]


def cloth_sheet(m, profile, x0, x1, nx, phase, hang=0.0):
    pts = np.zeros((nx, len(profile), 3))
    for i, x in enumerate(np.linspace(x0, x1, nx)):
        edge = max(abs(i / (nx - 1) * 2 - 1) - 0.8, 0) / 0.2
        for j, (y, z) in enumerate(profile):
            wrinkle = 0.016 * np.sin(x * 17 + j * 1.3 + phase) + 0.011 * np.sin(x * 31 - j * 2.1)
            pts[i, j] = (x, y + wrinkle * 0.6, z + wrinkle - hang * edge ** 2)
    m.grid(pts, 'blanket', 'props_ds', angle=75)


def sleigh():
    m = Mesh(73)
    for side in (-1, 1):
        runner(m, side * RUNNER_X)
    for y in (-0.9, -0.1, 0.68):
        m.tube([(-0.52, y - 0.02, 0.44), (0.52, y - 0.02, 0.44)], 0.022, 6, 'iron')
    m.tube([(-RUNNER_X, 1.42, 0.42), (RUNNER_X, 1.42, 0.42)], 0.02, 6, 'iron')
    for side in (-1, 1):
        x = side * 0.54
        m.extrude(SIDE, 0.05, 'wood_red', (x, 0, 0), rz(90), bevel=0.012)
        rim = [(x, y, z + 0.012) for y, z in (SIDE[4], SIDE[6], SIDE[7], SIDE[8], SIDE[9], SIDE[10], SIDE[11],
                                               SIDE[12], SIDE[13], SIDE[14], SIDE[15], SIDE[16])]
        m.tube(rim, 0.016, 6, 'brass')
        panel = [(-0.95, 0.54), (0.62, 0.54), (0.82, 0.62), (0.5, 0.66), (-0.4, 0.67), (-0.78, 0.84), (-0.98, 0.78),
                 (-1.06, 0.62)]
        m.tube([(x + side * 0.028, y, z) for y, z in panel + panel[:1]], 0.007, 4, 'brass', angle=30)
    m.box((0, -0.19, 0.475), (1.04, 1.86, 0.05), 'wood_dark', bevel=0.012)

    def cross(profile, band, thick=0.035):
        pts = [[(x, y, z) for y, z in profile] for x in np.linspace(-0.52, 0.52, 7)]
        m.grid(pts, band, thickness=thick, angle=55, flip=True)

    cross([(0.70, 0.47), (0.95, 0.54), (1.09, 0.70), (1.15, 0.90), (1.15, 1.03)], 'wood_red')
    cross([(-1.10, 0.47), (-1.15, 0.75), (-1.14, 1.05), (-1.23, 1.22)], 'wood_red')
    m.tube([(-0.54, 1.15, 1.055), (0.54, 1.15, 1.055)], 0.022, 8, 'brass')
    m.tube([(-0.54, -1.235, 1.245), (0.54, -1.235, 1.245)], 0.022, 8, 'brass')

    for y, z in ((-0.78, 0.72), (0.30, 0.74)):
        for side in (-1, 1):
            m.box((side * 0.42, y, (z + 0.49) / 2 - 0.02), (0.08, 0.36, z - 0.53), 'wood_dark', bevel=0.012)
        m.box((0, y, z - 0.04), (1.02, 0.46, 0.06), 'wood_dark', bevel=0.015)
        m.box((0, y, z + 0.035), (1.0, 0.42, 0.10), 'blanket', bevel=0.045)
    m.box((0, 0.07, 1.0), (0.98, 0.06, 0.2), 'wood_red', rx(10), bevel=0.02)
    for x in (-0.4, 0.4):
        m.beam((x, 0.12, 0.72), (x, 0.06, 1.0), 0.04, 0.04, 'iron')

    cloth_sheet(m, [(-1.33, 0.98), (-1.29, 1.22), (-1.22, 1.29), (-1.13, 1.23), (-1.08, 1.02), (-0.99, 0.84),
                    (-0.82, 0.825), (-0.60, 0.825), (-0.48, 0.78), (-0.40, 0.62)], -0.46, 0.30, 11, 0.5, 0.05)
    cloth_sheet(m, [(-0.82, 0.835), (-0.68, 0.87), (-0.54, 0.85), (-0.47, 0.76), (-0.46, 0.60)], 0.12, 0.66, 8, 2.0,
                0.12)
    roll = [(x, 0.30 + 0.012 * np.sin(x * 9), 0.885) for x in np.linspace(-0.36, 0.3, 6)]
    m.tube(roll, [0.085, 0.1, 0.095, 0.1, 0.095, 0.08], 10, 'blanket')
    for x in (-0.2, 0.16):
        ring = [(x, 0.30 + 0.104 * np.cos(a), 0.885 + 0.104 * np.sin(a))
                for a in np.linspace(0, 2 * np.pi, 13)[:-1]]
        m.tube(ring, 0.011, 5, 'iron', closed=True)

    for side in (-1, 1):
        post = [(side * 0.56, 0.98, 0.82), (side * 0.68, 1.02, 0.92), (side * 0.70, 1.02, 1.04)]
        m.tube(post, 0.016, 6, 'iron')
        base = vec(side * 0.70, 1.02, 1.04)
        storm_lantern(m, base, 0.66, sides=10, guard=True)
        m.tube([base + vec(-0.05, 0, 0.29), base + vec(0, 0, 0.36), base + vec(0.05, 0, 0.29)], 0.006, 5, 'iron')
        shaft = [(side * 0.40, 0.75, 0.43), (side * 0.47, 1.35, 0.42), (side * 0.50, 2.2, 0.20),
                 (side * 0.52, 2.75, 0.07), (side * 0.53, 3.05, 0.075)]
        m.tube(shaft, [0.042, 0.04, 0.036, 0.032, 0.026], 8, 'wood_raw')
        m.tube([(side * 0.46, 1.33, 0.42), (side * 0.475, 1.47, 0.392)], 0.05, 8, 'iron')
    m.tube([(-0.48, 1.55, 0.375), (0.48, 1.55, 0.375)], 0.028, 8, 'wood_raw')

    m.snow_cap(vec(0, 0.86, 0.50), 0.8, 0.3, 0.07, res=0.07, lip=0.0)
    m.snow_cap(vec(0.2, 0.30, 0.80), 0.26, 0.3, 0.06, res=0.05, lip=0.0)
    for side in (-1, 1):
        m.snow_cap(vec(side * 0.54, 0.36, 0.755), 0.042, 0.5, 0.035, res=0.04, lip=0.004, rough=0.7)
        m.snow_cap(vec(side * 0.54, -0.3, 0.775), 0.042, 0.34, 0.03, res=0.04, lip=0.004, rough=0.7)
    for x, seed in ((-RUNNER_X, 3), (RUNNER_X, 4)):
        m.drift((x, -0.15, 0), [(0.3, -0.03), (0.2, 0.025), (0.1, 0.05), (0.01, 0.055)], 12, wobble=0.035,
                stretch=(0.8, 4.2), seed=seed)
    return m, {}


def assets():
    return [('groomer', lambda: groomer(1), {'ground': 0.0, 'reach': 1.6, 'dust': 0.14}),
            ('groomer_lod1', lambda: groomer(0), {'ground': 0.0, 'reach': 1.6, 'dust': 0.14}),
            ('sleigh', sleigh, {'ground': 0.0, 'reach': 0.55, 'dust': 0.4})]
