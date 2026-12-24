"""Avalanche gallery and road tunnel. Origin on the floor at the south mouth, the tunnel runs to -Z.

Distance into the tunnel is d = -z. theta is the angle around the bore axis, 0 toward +X, 90 up.
"""

import math

import numpy as np

from kit import Model, steps, unit, vec, rot
from layout import band_metres, band_v, repeat_metres

LENGTH = 64.0
R = 5.6
CY = 3.4
RING = 2.4
RING_HALF = 0.25
TH0, TH1 = math.radians(-39), math.radians(219)
MURAL_TH0, MURAL_D0, MURAL_D1 = math.radians(215), 7.0, 57.0
MURAL_TH1 = MURAL_TH0 - 6.25 / R
WIN_TH = math.asin(0.85 / R)
WIN_BAYS = (2, 4, 9, 11, 15, 17, 22, 24)
WIN_HALF = 0.85
WALL_X = 6.5
PROFILE = [(-8.0, -0.2), (-7.75, 2.0), (-7.1, 4.8), (-5.9, 7.7), (-4.1, 9.55), (-2.1, 10.35), (0.0, 10.55),
           (2.4, 10.4), (4.5, 9.7), (6.1, 8.6), (7.2, 7.55), (8.0, 6.75)]


def bore(theta, d, radius=R):
    return vec(radius * math.cos(theta), CY + radius * math.sin(theta), -d)


def lining(m, d_cuts, radius, band, window_holes=()):
    """Inner skin between two stations; cells on the painted wall take the mural texture."""
    arc_cell = 1.7 if m.lod else 0.7
    edges = [(t - TH0) * R for t in (-WIN_TH, WIN_TH, MURAL_TH0, MURAL_TH1)]
    s_cuts = steps(0, (TH1 - TH0) * R, arc_cell, None if m.lod else band, extra=edges)
    ids = [[m.vert(bore(TH0 + s / R, d, radius(d))) for s in s_cuts] for d in d_cuts]
    rm, bm = repeat_metres(band), band_metres(band)
    for i in range(len(d_cuts) - 1):
        d0, d1 = d_cuts[i], d_cuts[i + 1]
        dc = (d0 + d1) / 2
        for j in range(len(s_cuts) - 1):
            s0, s1 = s_cuts[j], s_cuts[j + 1]
            theta = TH0 + (s0 + s1) / 2 / R
            if abs(theta) < WIN_TH and any(abs(dc - c) < WIN_HALF for c in window_holes):
                continue
            corners = [(i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j)]
            face = [ids[a][b] for a, b in corners]
            if MURAL_D0 < dc < MURAL_D1 and MURAL_TH1 < theta < MURAL_TH0:
                uvs = [((d_cuts[a] - MURAL_D0) / (MURAL_D1 - MURAL_D0),
                        (MURAL_TH0 - TH0 - s_cuts[b] / R) / (MURAL_TH0 - MURAL_TH1)) for a, b in corners]
                m.face(face, uvs, "mural", True)
            else:
                base = math.floor((s0 + s1) / 2 / bm) * bm
                uvs = [(d_cuts[a] / rm, band_v(band, np.clip((s_cuts[b] - base) / bm, 0, 1))) for a, b in corners]
                m.face(face, uvs, "atlas", True)


def lining_and_rings(m):
    holes = [RING * i + RING / 2 for i in WIN_BAYS]
    mural_edges = (MURAL_D0, MURAL_D1)
    centres = [RING * i for i in range(int(LENGTH / RING) + 1)] + [LENGTH]
    if m.lod:
        edges = [e for c in holes for e in (c - WIN_HALF, c + WIN_HALF)]
        lining(m, steps(0, LENGTH, 8.0, extra=(*mural_edges, *edges)), lambda d: R, "steel", holes)
        for c in centres[1:-1:2]:
            m.tube([bore(TH0 + (TH1 - TH0) * k / 14, c, R - 0.02) for k in range(15)], 0.06, 3, "concrete", caps=False)
        return
    spans = [(max(c - RING_HALF, 0), min(c + RING_HALF, LENGTH)) for c in centres]
    for a, b in spans:
        lining(m, steps(a, b, 0.6, extra=mural_edges), lambda d: R, "concrete")
        for d, flip in ((a, False), (b, True)):
            if 0 < d < LENGTH:
                n = 40
                for k in range(n):
                    t0, t1 = TH0 + (TH1 - TH0) * k / n, TH0 + (TH1 - TH0) * (k + 1) / n
                    q = [bore(t0, d, R), bore(t1, d, R), bore(t1, d, R + 0.1), bore(t0, d, R + 0.1)]
                    m.poly(q if flip else q[::-1], "concrete")
    for (_, a), (b, _) in zip(spans[:-1], spans[1:]):
        if b - a < 0.05:
            continue
        extra = [e for c in holes if a - 1 < c < b + 1 for e in (c - WIN_HALF, c + WIN_HALF)]
        cuts = steps(a, b, 0.19, extra=(*mural_edges, *extra))

        def corrugated(d, a=a):
            phase = ((d - a) / 0.38) % 1.0
            return R + 0.03 + 0.055 * (1 - abs(2 * phase - 1))

        lining(m, cuts, corrugated, "steel", holes)


def windows(m):
    holes = [RING * i + RING / 2 for i in WIN_BAYS]
    for c in holes:
        inner, outer = [], []
        for theta, sd in ((-WIN_TH, -1), (-WIN_TH, 1), (WIN_TH, 1), (WIN_TH, -1)):
            inner.append(bore(theta, c + sd * WIN_HALF, R))
            outer.append(vec(WALL_X, CY + math.copysign(1.0, theta), -(c + sd * (WIN_HALF + 0.15))))
        rim = []
        for theta, sd in ((-WIN_TH, -1), (-WIN_TH, 1), (WIN_TH, 1), (WIN_TH, -1)):
            grow = math.copysign(0.13 / R, theta)
            rim.append(bore(theta + grow, c + sd * (WIN_HALF + 0.13), R))
        for k in range(4):
            a, b = k, (k + 1) % 4
            m.poly([outer[a], outer[b], inner[b], inner[a]], "concrete")
            if not m.lod:
                m.poly([inner[a], inner[b], rim[b], rim[a]], "concrete")
                back = [vec(p[0] + 0.11, p[1], p[2]) for p in (rim[a], rim[b])]
                m.poly([rim[a], rim[b], back[1], back[0]], "concrete")
        m.panes.append({"x": WALL_X, "y": CY, "z": round(-c, 3), "yaw": round(math.pi / 2, 4), "w": 2.0, "h": 2.0, "open": True})
        if not m.lod:
            m.box((WALL_X + 0.16, CY + 1.14, -c), (0.34, 0.24, 2.3), "concrete", bevel=0.04)
            m.box((WALL_X + 0.2, CY - 1.12, -c), (0.42, 0.2, 2.3), "concrete", bevel=0.04)
            m.snow_cap(lambda u, v, c=c: vec(WALL_X + 0.02 + u, CY - 1.02, -(c - 1.15) - v), 0.4, 2.3, 0.14, 0.05, 0.4, 0.02)
            for _ in range(int(m.rng.integers(4, 9))):
                m.icicle((WALL_X + 0.28, CY + 1.02, -c + m.rng.uniform(-1.0, 1.0)), m.rng.uniform(0.15, 0.55), 0.035)


def gallery_wall(m):
    holes = [RING * i + RING / 2 for i in WIN_BAYS]
    edges = [e for c in holes for e in (c - WIN_HALF - 0.15, c + WIN_HALF + 0.15)]

    def skip(d, y):
        return abs(y - CY) < 1.0 and any(abs(d - c) < WIN_HALF + 0.15 for c in holes)

    cuts = steps(0, LENGTH, 16 if m.lod else 2.0, extra=edges)
    ys = steps(-0.2, 6.25, 6 if m.lod else 0.8, "concrete", extra=(CY - 1.0, CY + 1.0))
    m.surface(lambda d, y: vec(WALL_X, y, -d), cuts, ys, "concrete", skip=skip)
    m.box((7.15, 6.42, -LENGTH / 2), (1.5, 0.34, LENGTH), "concrete", bevel=0.05, cell=2.4)
    for i in range(0, int(LENGTH / RING) + 1, 2 if m.lod else 1):
        d = min(max(RING * i, 0.3), LENGTH - 0.3)
        low, high = 7.45, 6.95
        front = [vec(WALL_X - 0.05, -0.2, -d + 0.24), vec(low, -0.2, -d + 0.24), vec(high, 6.25, -d + 0.24), vec(WALL_X - 0.05, 6.25, -d + 0.24)]
        m.prism(front[::-1], vec(0, 0, -0.48), "concrete")


def shell(m):
    pts = np.array(PROFILE)
    along = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])

    def fn(d, s):
        x, y = np.interp(s, along, pts[:, 0]), np.interp(s, along, pts[:, 1])
        fade = max(min(1.0, d / 3, (LENGTH - d) / 3), 0)
        crown = min(1.0, abs(x) / 5)
        lump = (0.34 * math.sin(d * 0.34 + s * 0.55) * math.sin(d * 0.13 - s * 0.31)
                + 0.1 * math.sin(d * 0.9 - s * 1.1)) * fade
        lump *= min(1.0, max(0.0, (7.6 - x) / 2.6))
        drift = 0.55 * max(0.0, math.sin(d * 0.21 + 1.3)) ** 2 * crown * fade * math.sin(math.pi * min(s / 9, 1))
        return vec(x - drift * (x < 0), y + lump * (0.45 + crown), -d)

    ds = steps(0, LENGTH, 8 if m.lod else 1.5)
    ss = steps(0, along[-1], 4 if m.lod else 1.0, "snow", extra=tuple(along[1:-1]) if not m.lod else (along[4], along[6], along[8]))
    m.surface(fn, ds, ss, "snow", "snow", smooth=True, flip=True)
    lip = [(8.0, 6.75), (8.14, 6.58), (7.9, 6.5)]
    for a, b in zip(lip[:-1], lip[1:]):
        m.surface(lambda d, t, a=a, b=b: vec(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, -d), ds,
                  np.array([0.0, 1.0]), "snow", "snow", smooth=True, flip=True)
    if m.lod:
        return
    for d in np.arange(0.6, LENGTH - 0.4, 0.42):
        if m.rng.random() < 0.42:
            m.icicle((7.93, 6.34, -d + m.rng.uniform(-0.15, 0.15)), m.rng.uniform(0.12, 0.75) * (1 + (m.rng.random() < 0.08)), 0.04)
    for d in np.arange(3.0, LENGTH - 2, 7.5):
        foot = vec(7.75, 6.7, -d)
        head = foot + vec(m.rng.uniform(-0.1, 0.1), m.rng.uniform(1.3, 1.6), m.rng.uniform(-0.1, 0.1))
        m.tube([foot, head], 0.035, 4, swatch="skiwood")
        m.tube([head, head + vec(0, 0.3, 0)], 0.045, 4, swatch="ribbon")

def outline_radius(theta):
    """Distance from the bore axis to the portal outline along theta."""
    origin, ray = np.array([0.0, CY]), np.array([math.cos(theta), math.sin(theta)])
    outline = [(x, y + 0.1) for x, y in PROFILE[1:]]
    outline = [(-8.0, -0.6), (-8.0, 0.3), *outline, (8.0, -0.6), (-8.0, -0.6)]
    best = None
    for a, b in zip(outline[:-1], outline[1:]):
        a, e = np.array(a), np.array(b) - np.array(a)
        den = ray[0] * e[1] - ray[1] * e[0]
        if abs(den) < 1e-9:
            continue
        w = a - origin
        t = (w[0] * e[1] - w[1] * e[0]) / den
        s = (w[0] * ray[1] - w[1] * ray[0]) / den
        if t > 0 and -1e-6 <= s <= 1 + 1e-6 and (best is None or t < best):
            best = t
    return best


def top_of_portal(x):
    pts = np.array([(px, py + 0.1) for px, py in PROFILE])
    return float(np.interp(x, pts[:, 0], pts[:, 1]))


def portal(m, z, facing):
    """facing is +1 for the south mouth (seen from +Z), -1 for the north."""
    m.box((7.25, 3.15, z + 0.04 * facing), (1.5, 6.7, 0.3), "concrete", bevel=0.04)
    m.box((-7.4, 2.6, z + 0.04 * facing), (0.9, 5.6, 0.3), "concrete", bevel=0.04)
    n = 16 if m.lod else 56
    thetas = [TH0 + (TH1 - TH0) * k / n for k in range(n + 1)]
    for k in range(n):
        t0, t1 = thetas[k], thetas[k + 1]
        rows = 2 if m.lod else 4
        for j in range(rows):
            quad = []
            for t, r in ((t0, j), (t0, j + 1), (t1, j + 1), (t1, j)):
                radius = R + (outline_radius(t) - R) * r / rows
                quad.append(bore(t, 0, radius) + vec(0, 0, z + 0.22 * facing))
            m.poly(quad if facing > 0 else quad[::-1], "stone", uv_axes=((facing, 0, 0), (0, 1, 0)))
    for k in range(n):
        t0, t1 = thetas[k], thetas[k + 1]
        q = [bore(t0, 0) + vec(0, 0, z), bore(t0, 0) + vec(0, 0, z + 0.55 * facing),
             bore(t1, 0) + vec(0, 0, z + 0.55 * facing), bore(t1, 0) + vec(0, 0, z)]
        m.poly(q if facing > 0 else q[::-1], "concrete")
        lip = [bore(t0, 0) + vec(0, 0, z + 0.55 * facing), bore(t0, 0, R + 0.2) + vec(0, 0, z + 0.55 * facing),
               bore(t1, 0, R + 0.2) + vec(0, 0, z + 0.55 * facing), bore(t1, 0) + vec(0, 0, z + 0.55 * facing)]
        m.poly(lip if facing > 0 else lip[::-1], "concrete")

    theta = math.radians(-31)
    while theta < math.radians(211):
        step = m.rng.uniform(0.62, 0.95) / (R + 0.45)
        mid = theta + step / 2
        radial = vec(math.cos(mid), math.sin(mid), 0)
        tangent = vec(-math.sin(mid), math.cos(mid), 0) * -facing
        centre = bore(mid, 0, R + 0.47) + vec(0, 0, z + 0.42 * facing)
        m.stone(centre, tangent, radial, step * (R + 0.45) * 1.02, 0.78, 0.5 + m.rng.uniform(-0.06, 0.1))
        theta += step

    if not m.lod:
        y = 0.0
        while y < 10.8:
            h = m.rng.uniform(0.5, 0.82)
            x = -8.0 + m.rng.uniform(-0.1, 0.1)
            while x < 7.9:
                w = min(m.rng.uniform(0.6, 1.45), 8.05 - x)
                cx, cy = x + w / 2, y + h / 2
                near = math.hypot(max(abs(cx) - w / 2, 0), max(abs(cy - CY) - h / 2, 0))
                if near > R + 0.72 and cy + h * 0.56 < top_of_portal(cx) - 0.05 and w > 0.3:
                    m.stone(vec(cx, cy, z + (0.3 + m.rng.uniform(-0.04, 0.12)) * facing), vec(facing, 0, 0), vec(0, 1, 0),
                            w * 0.99, h * 0.99, 0.34)
                x += w
            y += h

    def cap(u, v):
        x = -7.0 + u
        return vec(x, top_of_portal(x) - 0.14, z + facing * (-0.55 + v))

    m.snow_cap(cap, 15.0, 1.35, 0.55, 0.24, 0.75, 0.15, underside=True)
    if not m.lod:
        for theta in np.linspace(math.radians(38), math.radians(142), 40):
            if m.rng.random() < 0.65:
                top = bore(theta + m.rng.uniform(-0.02, 0.02), 0, R + 0.04) + vec(0, 0, z + 0.58 * facing)
                m.icicle(top, m.rng.uniform(0.2, 1.15) * math.sin(theta) ** 6, m.rng.uniform(0.035, 0.075))


def wing_wall(m, x_side, z, facing):
    start = vec(7.6 * x_side, 0, z + 0.3 * facing)
    end = vec(10.6 * x_side, 0, z + 5.2 * facing)
    along = unit(end - start)
    length = float(np.linalg.norm(end - start))
    out = unit(vec(-along[2], 0, along[0]))
    if out[0] * x_side > 0:
        out = -out

    def height(u):
        return 5.6 - 4.4 * u / length

    front = [start, end, end + vec(0, height(length), 0), start + vec(0, height(0), 0)]
    if np.cross(front[1] - front[0], front[3] - front[0]) @ out < 0:
        front = front[::-1]
    m.prism([p - out * 0.75 for p in front], out * 0.75, "stone")
    right = unit(np.cross(vec(0, 1, 0), out))
    if not m.lod:
        y = 0.0
        while y < 5.4:
            h = m.rng.uniform(0.48, 0.74)
            u = 0.0
            while u < length - 0.25:
                w = min(m.rng.uniform(0.6, 1.3), length - u)
                if y + h * 1.04 < height(u + w * 0.85):
                    m.stone(start + along * (u + w / 2) + vec(0, y + h / 2, 0) + out * 0.08, right, vec(0, 1, 0), w, h, 0.36)
                u += w
            y += h
    m.snow_cap(lambda u, v: start + along * u + out * (0.18 - v) + vec(0, height(u) - 0.06, 0), length, 0.95, 0.4, 0.16, 0.8, underside=True)
    yaw = math.atan2(along[0], along[2])
    for k in range(3):
        u = length * (k + 0.5) / 3
        m.solid_box(start + along * u - out * 0.3 + vec(0, height(u) / 2, 0), (0.9, height(u), length / 3), yaw)


def fittings(m):
    for theta in (math.radians(45), math.radians(135)):
        for off in (-0.012, 0.014):
            m.tube([bore(theta + off, 0, R - 0.09), bore(theta + off, LENGTH, R - 0.09)], 0.028, 3 if m.lod else 5, "iron", caps=False)
        if not m.lod:
            r = rot(roll=theta + math.pi / 2)
            for d in np.arange(1.2, LENGTH, 2.4):
                m.box(bore(theta, d, R - 0.03), (0.34, 0.07, 0.09), "iron", r)
    for k in range(8):
        d = 4.0 + 8 * k
        y = CY + R
        for sx in (-0.27, 0.27):
            m.box((sx, y - 0.08, -d), (0.34, 0.14, 0.72), "iron", bevel=0.035)
            m.box((sx, y - 0.165, -d), (0.25, 0.05, 0.58), r=None, swatch="clockface", mat="lamp_dead")
        if not m.lod:
            m.empties[f"lamp_{k:02d}"] = (0.0, round(y - 0.22, 3), -d)
    m.tube([vec(0, CY + R - 0.035, 0), vec(0, CY + R - 0.035, -LENGTH)], 0.035, 3, "iron", caps=False)


def floor(m):
    half = math.sqrt(R * R - CY * CY)

    def fn(d, x):
        return vec(x, 0.012 * math.sin(d * 0.7 + x * 1.9) * math.sin(x * 0.8 - d * 0.23), -d)

    ds = steps(-0.55, LENGTH + 0.55, 16 if m.lod else 1.6)
    xs = steps(-half - 0.15, half + 0.15, 10 if m.lod else 1.2, "snow")
    m.surface(fn, ds, xs, "snow", "snow", smooth=True, flip=True)
    if m.lod:
        return
    for side in (-1, 1):
        def bank(d, t, side=side):
            swell = (1 + 0.45 * math.sin(d * 0.9 + side) * math.sin(d * 0.31)) * min(1.0, max(d, 0) / 2.5, max(LENGTH - d, 0) / 2.5)
            x = half - 0.55 * swell * (1 - t)
            y = 0.34 * swell * t * t
            x = x if t < 0.999 else math.sqrt(max(R * R - (CY - y) ** 2, 0)) + 0.05
            return vec(side * x, y, -d)

        m.surface(bank, ds, np.linspace(0, 1, 5), "snow", "snow", smooth=True, flip=side > 0)


def build(lod):
    m = Model(lod, seed=64)
    lining_and_rings(m)
    windows(m)
    gallery_wall(m)
    shell(m)
    floor(m)
    fittings(m)
    for z, facing in ((0.0, 1), (-LENGTH, -1)):
        portal(m, z, facing)
        for x_side in (-1, 1):
            wing_wall(m, x_side, z, facing)
    m.collision.insert(0, {"type": "tube", "axis": "z", "centre": [0.0, CY, 0.0], "r": R, "z0": 0.55, "z1": -LENGTH - 0.55,
                           "floor": 0.0, "outer": [list(p) for p in PROFILE] + [[8.0, -0.2]]})
    return m
