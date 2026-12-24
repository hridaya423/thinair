"""1960s alpine chapel: swept shingle roof over rough stone, and a bell tower that the rider flies through along X."""

import math

import numpy as np

from kit import Model, rot, steps, unit, vec
from layout import band_v

PLAN = [(-4.5, 7.0), (4.5, 7.0), (4.5, -4.0), (2.4, -7.0), (-3.0, -7.0), (-4.5, -4.6)]
Z_FRONT, Z_BACK = 7.8, -7.45
RIDGE_X = 1.1
EAVE_X = 5.15

TOWER_Z = -12.1
HALF_OPEN = 3.5
FLOOR_Y, TOP_Y = 11.5, 18.0
AXLE_Y = 17.8

GLASS = ["glass_red", "glass_amber", "glass_blue", "glass_green", "glass_violet", "glass_amber", "glass_blue"]


def along(z):
    return min(max((Z_FRONT - z) / (Z_FRONT - Z_BACK), 0), 1)


def ridge_y(z):
    return 5.5 + 2.95 * along(z) ** 1.7


def eave_y(z, side):
    a = along(z)
    return 2.75 + 0.9 * a ** 2 if side < 0 else 4.0 + 1.35 * a ** 2


def roof_point(z, t, side):
    """t runs from the eave (0) to the ridge (1); side is -1 west, +1 east."""
    ex = side * EAVE_X
    x = ex + (RIDGE_X - ex) * t
    y = eave_y(z, side) + (ridge_y(z) - eave_y(z, side)) * t ** 1.32
    return vec(x, y, z)


def roof_y(x, z):
    side = -1 if x < RIDGE_X else 1
    t = min(max((x - side * EAVE_X) / (RIDGE_X - side * EAVE_X), 0), 1)
    return float(roof_point(z, t, side)[1])


def wall(m, a, b, windows, clad_from=None, doorways=()):
    """Battered stone wall from a to b (counter-clockwise plan), optionally shingled above `clad_from`."""
    a, b = vec(a[0], 0, a[1]), vec(b[0], 0, b[1])
    length = float(np.linalg.norm(b - a))
    du = (b - a) / length
    n = unit(np.cross(du, vec(0, 1, 0)))
    batter = 0.035

    def top(u):
        p = a + du * u
        return roof_y(p[0], p[2]) - 0.1

    def point(u, v, out=0.0):
        p = a + du * u
        v = min(v, top(u))
        lean = max(0.0, 2.6 - v) * batter * min(1.0, u / 0.6, (length - u) / 0.6)
        return p + n * (lean + out) + vec(0, v, 0)

    openings = [*windows, *doorways]
    tall = max(top(0), top(length), top(length / 2))
    stone_top = clad_from or tall
    cuts_u = [e for u0, v0, w, h in openings for e in (u0, u0 + w)]
    cuts_v = [e for u0, v0, w, h in openings for e in (v0, v0 + h)]
    us = steps(0, length, 6 if m.lod else 0.75, extra=cuts_u)
    vs = steps(-0.15, stone_top, 6 if m.lod else 0.75, "stone", extra=cuts_v)

    def inside(u, v):
        return any(u0 < u < u0 + w and v0 < v < v0 + h for u0, v0, w, h in openings)

    relief = {}

    def fn(u, v):
        key = (round(u, 3), round(v, 3))
        if key not in relief:
            edge = u < 0.05 or u > length - 0.05 or v > top(u) - 0.05 or v < 0 or u in cuts_u or v in cuts_v
            relief[key] = 0 if edge or m.lod else m.rng.uniform(-0.012, 0.018)
        return point(u, v, relief[key])

    m.surface(fn, us, vs, "stone", skip=lambda u, v: inside(u, v) or v > max(top(u - 0.3), top(u + 0.3), top(u)) + 0.2)

    if clad_from:
        def course(u, s):
            return point(u, clad_from + s, 0.09)

        holes = [(u0, v0 - clad_from, w, h) for u0, v0, w, h in openings]
        if m.lod:
            m.surface(course, us, steps(0, tall - clad_from, 1.5, "shingle"), "shingle",
                      skip=lambda u, s: clad_from + s > max(top(u - 2), top(u + 2), top(u)) + 0.5)
        else:
            m.shingles(course, length, tall - clad_from, ucell=0.6,
                       skip=lambda u, s: clad_from + s > top(u) + 0.12
                       or any(u0 - 0.1 < u < u0 + w + 0.1 and v0 - 0.1 < s < v0 + h + 0.1 for u0, v0, w, h in holes))
        if not m.lod:
            m.beam(point(0, clad_from, 0.08), point(length, clad_from, 0.08), 0.24, 0.16, "larch")

    for k, (u0, v0, w, h) in enumerate(openings):
        depth = 0.34
        clad = bool(clad_from) and v0 + h > clad_from
        out = 0.11 if clad else 0.0
        front = [point(u0, v0, out), point(u0 + w, v0, out), point(u0 + w, v0 + h, out), point(u0, v0 + h, out)]
        back = [p - n * (depth + out) for p in front]
        for i in range(4):
            j = (i + 1) % 4
            m.poly([front[i], front[j], back[j], back[i]], "concrete")
        if clad:
            for i in range(4):
                lift = n * 0.015
                m.beam(front[i] + lift, front[(i + 1) % 4] + lift, 0.11, 0.11, "larch")
        if k >= len(windows):
            continue
        centre = sum(back) / 4 + n * 0.02
        m.pane(centre, math.atan2(n[0], n[2]), w, h, "stained_glass", GLASS[(k * 3 + int(length)) % len(GLASS)])
        if not m.lod:
            for frac in (0.34, 0.71)[: 1 if h < 1.3 else 2]:
                y = v0 + h * frac
                m.beam(point(u0, y, -depth + 0.02), point(u0 + w, y, -depth + 0.02), 0.04, 0.055, swatch="black")
            sill = point(u0 + w / 2, v0 - 0.05, 0.06)
            yaw = math.atan2(n[0], n[2])
            m.box(sill, (w + 0.24, 0.1, 0.28), "concrete", rot(yaw), 0.02)
            m.mound(sill + vec(0, 0.045, 0) + n * 0.02, w * 0.72, 0.055, 0.14, yaw)

    mid = (a + b) / 2
    height = (top(0) + top(length / 2) + top(length)) / 3
    m.solid_box(mid + vec(0, height / 2, 0) - n * 0.25, (length, height, 0.5), math.atan2(-du[2], du[0]))

    if not m.lod:
        yaw_right = -du
        u = 0.25
        while u < length - 0.2:
            w = m.rng.uniform(0.4, 0.85)
            h = m.rng.uniform(0.3, 0.55)
            if not inside(u, h) and not inside(u + w / 2, h):
                m.stone(point(u + w / 2, h * 0.42, 0.04), -yaw_right, vec(0, 1, 0), w, h, 0.24)
            u += w * 1.05
        for _ in range(int(length * 0.55)):
            w, h = m.rng.uniform(0.3, 0.62), m.rng.uniform(0.18, 0.32)
            uu, vv = m.rng.uniform(0.3, length - 0.3), m.rng.uniform(0.7, min(stone_top, top(length / 2)) - 0.25)
            if not any(u0 - w < uu < u0 + ww + w and v0 - h < vv < v0 + hh + h for u0, v0, ww, hh in openings) and vv < top(uu) - 0.3:
                m.stone(point(uu, vv, 0.0), du, vec(0, 1, 0), w, h, 0.16)


DOOR = (1.0, 0.0, 1.9, 2.75)
WINDOWS = [
    ([(3.55, 0.7, 0.3, 2.4), (6.4, 1.6, 0.55, 0.55), (7.35, 3.2, 0.3, 1.5), (4.3, 3.6, 0.3, 1.3)], 3.15),
    ([(1.6, 1.0, 0.35, 2.6), (4.4, 2.1, 0.7, 0.45), (6.1, 0.9, 0.35, 2.9), (8.6, 2.6, 0.45, 0.9)], None),
    ([(1.5, 1.2, 0.42, 4.3)], None),
    ([(2.4, 1.5, 0.65, 4.8)], 3.6),
    ([(1.0, 1.4, 0.35, 2.2)], None),
    ([(0.7, 0.9, 0.32, 1.1), (1.9, 1.7, 0.5, 0.4), (3.0, 0.6, 0.25, 1.9), (4.0, 1.9, 0.6, 0.55), (5.3, 0.9, 0.28, 1.6),
      (6.5, 1.3, 0.45, 1.0), (7.7, 0.55, 0.3, 2.1), (9.0, 2.0, 0.55, 0.45), (10.1, 0.8, 0.26, 1.4)], None),
]


def walls(m):
    for i, (windows, clad) in enumerate(WINDOWS):
        wall(m, PLAN[i], PLAN[(i + 1) % len(PLAN)], windows, clad, [DOOR] if i == 0 else ())
    door(m)


def door(m):
    u0, v0, w, h = DOOR
    x = PLAN[0][0] + u0 + w / 2
    z = PLAN[0][1] - 0.3
    for k in range(6):
        m.box((x - w / 2 + w * (k + 0.5) / 6, h / 2, z), (w / 6 - 0.012, h, 0.09), "larch", bevel=0.012)
    m.box((x, 0.08, 7.55), (2.8, 0.16, 1.0), "stone", bevel=0.04)
    m.box((x, h + 0.14, 7.12), (w + 0.6, 0.24, 0.45), "concrete", bevel=0.04)
    if m.lod:
        return
    for y in (0.55, 2.1):
        for sx in (-1, 1):
            m.beam((x + sx * w / 2, y, z + 0.06), (x + sx * 0.18, y, z + 0.06), 0.03, 0.07, swatch="black")
    for sx in (-0.11, 0.11):
        m.tube([(x + sx, 1.0, z + 0.1), (x + sx, 1.35, z + 0.1)], 0.022, 6, swatch="brass")
    m.snow_cap(lambda u, v: vec(x - w / 2 - 0.3 + u, h + 0.25, 7.36 - v), w + 0.6, 0.45, 0.16, 0.07, 0.3, 0.02)


def roof(m):
    cell_z = steps(0, Z_FRONT - Z_BACK, 5 if m.lod else 1.0)
    for side in (-1, 1):
        def top(u, s, side=side):
            return roof_point(Z_FRONT - u, s / 6.6, side)

        def under(u, s, side=side):
            return roof_point(Z_FRONT - u, s / 6.6, side) - vec(0, 0.24, 0)

        m.shingles(top, Z_FRONT - Z_BACK, 6.6, ucell=1.0, flip=side < 0)
        ss = steps(0, 6.6, 3.3 if m.lod else 0.9, "larch")
        m.surface(under, cell_z, ss, "larch", flip=side > 0)

        def fascia(u, v, side=side):
            return roof_point(Z_FRONT - u, 0, side) + vec(side * 0.02, v - 0.3, 0)

        m.surface(fascia, cell_z, np.array([0.0, 0.34]), "larch", flip=side < 0)
        for z, facing in ((Z_FRONT, 1), (Z_BACK, -1)):
            n = 3 if m.lod else 9
            for i in range(n):
                t0, t1 = i / n, (i + 1) / n
                q = [roof_point(z, t0, side) - vec(0, 0.34, -facing * 0.02), roof_point(z, t1, side) - vec(0, 0.34, -facing * 0.02),
                     roof_point(z, t1, side) + vec(0, 0.06, facing * 0.02), roof_point(z, t0, side) + vec(0, 0.06, facing * 0.02)]
                if (side < 0) != (facing > 0):
                    q = q[::-1]
                m.poly(q, "larch")
        for z0, z1 in ((7.8, 3.2), (3.2, -2.4), (-2.4, -7.45)):
            a = (roof_point(z0, 0, side) + roof_point(z1, 0, side)) / 2
            b = roof_point((z0 + z1) / 2, 1, side)
            d = b - a
            roll = math.atan2(d[1], d[0])
            if side > 0:
                roll -= math.pi
            m.solid_box((a + b) / 2 - vec(0, 0.1, 0), (float(np.hypot(d[0], d[1])), 0.3, z0 - z1), 0, 0, roll)

    def snow(u, v):
        z = Z_FRONT - 0.12 - u
        width = EAVE_X * 2
        x = -EAVE_X + v
        t0 = 0.55 + 0.12 * math.sin(u * 0.8) if v < width / 2 else 0.5 + 0.1 * math.sin(u * 1.1 + 2)
        x = min(max(x, -EAVE_X + t0), EAVE_X - t0)
        return vec(x, roof_y(x, z), z)

    m.snow_cap(snow, Z_FRONT - Z_BACK - 0.24, EAVE_X * 2, 0.5, 0.14, 0.7, 0.07)
    if not m.lod:
        for side in (-1, 1):
            for z in np.arange(Z_BACK + 0.2, Z_FRONT - 0.2, 0.3):
                if m.rng.random() < 0.6:
                    p = roof_point(z, 0, side) - vec(side * -0.02, 0.28, 0)
                    m.icicle(p, m.rng.uniform(0.12, 0.6), 0.035)


def blade(m, sign):
    """One leg of the tower. Its inner face is plane z = TOWER_Z + sign * HALF_OPEN from the floor of the opening up."""
    inner = TOWER_Z + sign * HALF_OPEN
    levels = [(-0.2, 1.9, 1.75), (5.5, 1.4, 1.45), (FLOOR_Y, 1.0, 1.15), (TOP_Y + 0.7, 0.85, 1.05)]

    def corners(k):
        y, thick, half_x = levels[k]
        lo, hi = sorted((inner, inner + sign * thick))
        return [vec(-half_x, y, hi), vec(half_x, y, hi), vec(half_x, y, lo), vec(-half_x, y, lo)]

    for k in range(len(levels) - 1):
        low, high = corners(k), corners(k + 1)
        clad = levels[k][0] >= FLOOR_Y
        for i in range(4):
            j = (i + 1) % 4
            a, b, c, d = low[i], low[j], high[j], high[i]
            width = float(np.linalg.norm(b - a))
            height = levels[k + 1][0] - levels[k][0]

            def fn(u, s, a=a, b=b, c=c, d=d, width=width, height=height):
                bottom = a + (b - a) * (u / width)
                upper = d + (c - d) * (u / width)
                return bottom + (upper - bottom) * (s / height)

            if clad and not m.lod:
                m.shingles(fn, width, height, ucell=0.5, lift=0.03)
            else:
                band = "shingle" if clad else "stone"
                m.surface(fn, steps(0, width, 4 if m.lod else 0.8), steps(0, height, 8 if m.lod else 0.8, band), band)
        if not m.lod:
            for i in range(4):
                m.beam(low[i], high[i], 0.14, 0.14, "larch" if clad else "concrete", bevel=0.02)
        y0, y1 = levels[k][0], levels[k + 1][0]
        thick = (levels[k][1] + levels[k + 1][1]) / 2
        half_x = (levels[k][2] + levels[k + 1][2]) / 2
        m.solid_box((0, (y0 + y1) / 2, inner + sign * thick / 2), (half_x * 2, y1 - y0, thick))
    m.poly(corners(len(levels) - 1), "concrete")
    if not m.lod:
        y = 0.0
        while y < 5.0:
            h = m.rng.uniform(0.4, 0.62)
            thick = 1.9 - 0.5 * y / 5.7
            half_x = 1.75 - 0.3 * y / 5.7
            for face_x in (-1, 1):
                u = 0.0
                while u < thick - 0.3:
                    w = min(m.rng.uniform(0.45, 0.8), thick - u)
                    centre = vec(face_x * half_x, y + h / 2, inner + sign * (u + w / 2))
                    m.stone(centre, vec(0, 0, -face_x), vec(0, 1, 0), w, h, 0.22)
                    u += w
            y += h


def tower(m):
    for sign in (-1, 1):
        blade(m, sign)
    span = HALF_OPEN * 2
    m.box((0, FLOOR_Y - 0.3, TOWER_Z), (2.3, 0.6, span + 0.3), "concrete", bevel=0.06, cell=1.2)
    m.solid_box((0, FLOOR_Y - 0.3, TOWER_Z), (2.3, 0.6, span + 0.3))
    m.box((0, TOP_Y + 0.35, TOWER_Z), (2.3, 0.7, span + 1.9), "concrete", bevel=0.07, cell=1.2)
    m.solid_box((0, TOP_Y + 0.35, TOWER_Z), (2.3, 0.7, span + 1.9))
    for y in (5.3, 8.2):
        m.box((0, y, TOWER_Z), (0.42, 0.3, span + 0.6), "larch", bevel=0.05)
        m.solid_box((0, y, TOWER_Z), (0.42, 0.3, span + 0.6))
        if not m.lod:
            m.mound((0, y + 0.15, TOWER_Z), 0.25, 0.13, span / 2 - 0.1)
            for sign in (-1, 1):
                m.beam((0, y - 0.7, TOWER_Z + sign * 3.35), (0, y - 0.12, TOWER_Z + sign * 2.55), 0.18, 0.18, "larch")

    half_len = span / 2 + 1.25
    eave, ridge, reach = TOP_Y + 0.66, TOP_Y + 2.25, 1.95

    for side in (-1, 1):
        def slope(u, s, side=side):
            t = s / 2.3
            return vec(side * reach * (1 - t), eave + (ridge - eave) * t ** 1.55, TOWER_Z + side * (half_len - u) * 1.0)

        m.shingles(slope, half_len * 2, 2.3, ucell=1.2)
        m.surface(lambda u, s, f=slope: f(u, s) - vec(0, 0.09, 0), steps(0, half_len * 2, 4), np.array([0.0, 1.15, 2.3]),
                  "larch", flip=True)
        m.surface(lambda u, v, f=slope, side=side: f(u, 0) + vec(side * 0.015, v - 0.13, 0), steps(0, half_len * 2, 4),
                  np.array([0.0, 0.16]), "larch")
        m.solid_box((side * reach / 2, (eave + ridge) / 2 - 0.1, TOWER_Z), (2.3, 0.2, half_len * 2), 0, 0,
                    -side * math.atan2(ridge - eave, reach))
    for z, facing in ((TOWER_Z + half_len - 0.3, 1), (TOWER_Z - half_len + 0.3, -1)):
        tri = [vec(-reach + 0.1, eave - 0.05, z), vec(reach - 0.1, eave - 0.05, z), vec(0, ridge - 0.06, z)]
        m.poly(tri if facing > 0 else tri[::-1], "larch")

    def cap(u, v):
        x = -1.62 + v
        t = 1 - abs(x) / reach
        return vec(x, eave + (ridge - eave) * t ** 1.55 + 0.03, TOWER_Z - half_len + 0.1 + u)

    m.snow_cap(cap, half_len * 2 - 0.2, 3.24, 0.3, 0.1, 0.54, 0.05)
    m.beam((0, ridge, TOWER_Z), (0, 21.0, TOWER_Z), 0.09, 0.09, swatch="black")
    m.beam((0, 20.68, TOWER_Z - 0.32), (0, 20.68, TOWER_Z + 0.32), 0.07, 0.08, swatch="black")
    if not m.lod:
        for z in np.arange(TOWER_Z - 3.3, TOWER_Z + 3.4, 0.55):
            for x in (-1.12, 1.12):
                if m.rng.random() < 0.45 and abs(z - TOWER_Z) > 1.2:
                    m.icicle((x, FLOOR_Y - 0.6, z), m.rng.uniform(0.15, 0.7), 0.035)
        for z in (TOWER_Z - 0.62, TOWER_Z + 0.62):
            m.box((0, (TOP_Y + AXLE_Y) / 2 + 0.02, z), (0.14, TOP_Y - AXLE_Y + 0.12, 0.1), "iron")


def bell(lod):
    """Hangs below its axle, which runs along Z so that a rider travelling along X swings it."""
    m = Model(lod, seed=5)
    m.tube([(0, 0, -0.74), (0, 0, 0.74)], 0.05, 6 if lod else 10, "iron")
    m.box((0, -0.09, 0), (0.24, 0.24, 1.0), "larch", bevel=0.05)
    profile = [(0.0, -0.22), (0.17, -0.23), (0.27, -0.3), (0.305, -0.45), (0.315, -0.72), (0.37, -0.98), (0.46, -1.14),
               (0.55, -1.25), (0.545, -1.31), (0.47, -1.32), (0.36, -1.12), (0.26, -0.85), (0.2, -0.4), (0.0, -0.36)]
    if lod:
        profile = [profile[i] for i in (0, 2, 4, 6, 7, 9)]
    sides = 8 if lod else 28
    rm = 4.8
    rings = [[m.vert((r * math.cos(k * 2 * math.pi / sides), y, r * math.sin(k * 2 * math.pi / sides))) for k in range(sides)]
             for r, y in profile]
    for i in range(len(profile) - 1):
        for k in range(sides):
            j = (k + 1) % sides
            f0, f1 = band_v("bronze", (profile[i][1] + 1.35) / 1.15), band_v("bronze", (profile[i + 1][1] + 1.35) / 1.15)
            u0, u1 = k / sides * 3.4 / rm, (k + 1) / sides * 3.4 / rm
            m.face([rings[i][k], rings[i][j], rings[i + 1][j], rings[i + 1][k]],
                   [(u0, f0), (u1, f0), (u1, f1), (u0, f1)], "atlas", True)
    if not lod:
        for y, r in ((-0.33, 0.285), (-1.13, 0.458)):
            m.tube([(r * math.cos(a), y, r * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 29)], 0.016, 4, "bronze", caps=False)
        m.tube([(0, -0.36, 0), (0, -1.24, 0)], 0.028, 6, "iron")
        m.tube([(0, -1.2, 0), (0, -1.27, 0), (0, -1.36, 0), (0, -1.4, 0)], [0.04, 0.09, 0.075, 0.015], 10, "iron")
    return m


def build(lod):
    m = Model(lod, seed=1964)
    walls(m)
    roof(m)
    tower(m)
    pivot = (0.0, AXLE_Y, TOWER_Z)
    m.children = {"bell": (bell(lod), pivot)}
    m.collision.append({"type": "cylinder", "base": [0.0, round(AXLE_Y - 1.4, 3), TOWER_Z], "r": 0.55, "h": 1.2, "axis": "y",
                        "node": "bell"})
    return m
