"""Covered larch footbridge: 20 m clear span along X, deck 9.5 m above the street."""

import math

import numpy as np

from kit import Model, steps, unit, vec

DECK = 9.5
HALF_W = 1.2
END = 11.6
SPAN = 10.0
EAVE, RIDGE, REACH = DECK + 2.08, DECK + 3.0, 1.72
POSTS = np.linspace(-11.4, 11.4, 10)


def structure(m):
    for z in (-1.0, 1.0):
        m.box((0, DECK - 0.45, z), (END * 2, 0.56, 0.26), "larch", bevel=0.035, cell=2.4)
    if m.lod:
        m.box((0, DECK - 0.06, 0), (END * 2, 0.12, HALF_W * 2), "larch", cell=30)
    else:
        for x in np.arange(-END + 0.12, END - 0.1, 0.245):
            m.box((x, DECK - 0.04 + m.rng.uniform(-0.006, 0.006), 0), (0.228, 0.08, HALF_W * 2 + m.rng.uniform(0, 0.09)),
                  "larch")
        for x in np.arange(-END + 0.3, END, 1.14):
            m.box((x, DECK - 0.13, 0), (0.14, 0.12, HALF_W * 2 + 0.34), "larch", bevel=0.015)
        for z in (-1.0, 1.0):
            for x in np.arange(-10.5, 11, 3.0):
                m.box((x, DECK - 0.45, z + math.copysign(0.14, z)), (0.12, 0.6, 0.02), swatch="black")
    m.solid_box((0, DECK - 0.37, 0), (END * 2, 0.74, HALF_W * 2))

    for x in (-SPAN, SPAN):
        out = math.copysign(1, x)
        for z in (-0.95, 0.95):
            foot = vec(x + out * 0.26, 4.4, z)
            m.beam(vec(x + out * 0.3, 4.7, z), vec(x + out * 0.3, DECK - 0.72, z), 0.34, 0.34, "larch", bevel=0.05)
            elbow = [vec(x + out * 0.1 - out * 3.4 * t, 6.5 + 2.25 * (1 - (1 - t) ** 2), z) for t in np.linspace(0, 1, 3 if m.lod else 8)]
            for a, b in zip(elbow[:-1], elbow[1:]):
                m.beam(a, b + unit(b - a) * 0.05, 0.22, 0.26, "larch")
                m.solid_beam(a, b, 0.22, 0.26)
            m.beam(foot + vec(out * 0.1, 0.9, 0), vec(x + out * 1.5, DECK - 0.75, z), 0.2, 0.2, "larch")
        m.box((x + out * 0.55, DECK - 0.82, 0), (1.3, 0.22, HALF_W * 2 + 0.3), "larch", bevel=0.03)
        for y in (5.2, 7.6):
            m.beam(vec(x + out * 0.3, y - 1.1, -0.95), vec(x + out * 0.3, y + 1.1, 0.95), 0.1, 0.14, "larch")
            m.beam(vec(x + out * 0.3, y - 1.1, 0.95), vec(x + out * 0.3, y + 1.1, -0.95), 0.1, 0.14, "larch")
        m.solid_box((x + out * 0.3, 6.6, 0), (0.45, 4.4, 2.3))
        pier(m, x, out)


def pier(m, x, out):
    """Stone pedestal whose inner face is the edge of the clear span."""
    top = 4.5

    def corners(y):
        flare = 0.5 * (1 - y / top)
        x0, x1 = x, x + out * (1.3 + flare)
        half = 1.35 + flare * 0.6
        lo, hi = sorted((x0, x1))
        return [vec(lo, y, half), vec(hi, y, half), vec(hi, y, -half), vec(lo, y, -half)]

    low, high = corners(-0.2), corners(top)
    for i in range(4):
        j = (i + 1) % 4
        a, b, c, d = low[i], low[j], high[j], high[i]
        width = float(np.linalg.norm(b - a))
        height = float(np.linalg.norm(d - a))

        def fn(u, v, a=a, b=b, c=c, d=d, width=width, height=height):
            bottom = a + (b - a) * (u / width)
            return bottom + (d + (c - d) * (u / width) - bottom) * (v / height)

        m.surface(fn, steps(0, width, 4 if m.lod else 0.9), steps(0, height, 6 if m.lod else 0.9, "stone"), "stone")
        if m.lod:
            continue
        v = 0.1
        normal = unit(np.cross(b - a, d - a))
        right = unit(b - a)
        while v < height - 0.3:
            h = m.rng.uniform(0.38, 0.6)
            h = min(h, height - v)
            u = 0.0
            while u < width - 0.2:
                w = min(m.rng.uniform(0.45, 0.95), width - u)
                if w > 0.25:
                    bottom = a + (b - a) * ((u + w / 2) / width)
                    p = bottom + (d + (c - d) * ((u + w / 2) / width) - bottom) * ((v + h / 2) / height)
                    m.stone(p + normal * 0.03, right, np.cross(normal, right), w * 0.98, h * 0.98, 0.2)
                u += w
            v += h
    m.box((x + out * 0.66, top + 0.11, 0), (1.42, 0.24, 2.9), "concrete", bevel=0.05)
    m.snow_cap(lambda u, v: vec(x + out * (0.05 + u), top + 0.22, -1.42 + v), 1.3, 2.84, 0.2, 0.08, 0.6, 0.03)
    m.solid_box((x + out * 0.85, top / 2 + 0.1, 0), (1.7, top + 0.3, 3.2))


def walls(m):
    for side in (-1, 1):
        z = side * (HALF_W - 0.08)
        for x in (POSTS[::3] if m.lod else POSTS):
            m.box((x, DECK + 1.05, z), (0.18, 2.1, 0.18), "larch", bevel=0.025)
        m.box((0, DECK + 2.1, z), (END * 2, 0.2, 0.22), "larch", bevel=0.025, cell=2.6)
        m.box((0, DECK + 1.04, z), (END * 2 - 0.4, 0.1, 0.24), "larch", bevel=0.025, cell=2.6)
        m.solid_box((0, DECK + 0.55, z), (END * 2, 1.1, 0.2))
        m.solid_box((0, DECK + 2.1, z), (END * 2, 0.2, 0.22))
        if m.lod:
            m.box((0, DECK + 0.5, z), (END * 2 - 0.4, 0.96, 0.06), "larch", cell=30)
            continue
        for x in np.arange(-11.28, 11.3, 0.205):
            drop = m.rng.uniform(0.0, 0.09)
            m.box((x, DECK + 0.5 - drop / 2, z + side * 0.04), (0.19, 0.96 + drop, 0.035), "larch")
        for a, b in zip(POSTS[:-1], POSTS[1:]):
            m.beam((a + 0.09, DECK + 1.08, z), (b - 0.09, DECK + 2.02, z), 0.075, 0.09, "larch", bevel=0.01)
            m.beam((a + 0.09, DECK + 2.02, z), (b - 0.09, DECK + 1.08, z), 0.075, 0.09, "larch", bevel=0.01)
            m.mound(((a + b) / 2 + m.rng.uniform(-0.3, 0.3), DECK + 1.09, z + side * 0.02), (b - a) * m.rng.uniform(0.3, 0.46),
                    m.rng.uniform(0.035, 0.065), 0.13, sides=10, rings=3)
        for x in POSTS:
            for d in (-1, 1):
                if abs(x + d * 0.5) < END - 0.2:
                    m.beam((x, DECK + 1.62, z), (x + d * 0.44, DECK + 2.03, z), 0.09, 0.09, "larch", bevel=0.01)


def roof(m):
    length = END * 2 + 0.5
    pitch = math.atan2(RIDGE - EAVE, REACH)
    slope_len = math.hypot(RIDGE - EAVE, REACH)
    for side in (-1, 1):
        def slope(u, s, side=side):
            t = s / slope_len
            return vec(-side * (length / 2 - u), EAVE + (RIDGE - EAVE) * t, side * REACH * (1 - t))

        m.shingles(slope, length, slope_len, ucell=1.5)
        m.surface(lambda u, s, f=slope: f(u, s) - vec(0, 0.07, 0), steps(0, length, 4.8),
                  steps(0, slope_len, 2.0, "larch"), "larch", flip=True)
        m.box((0, EAVE - 0.04, side * (REACH + 0.005)), (length, 0.14, 0.035), "larch", cell=4.8)
        m.solid_box((0, (EAVE + RIDGE) / 2 + 0.12, side * REACH / 2), (length, 0.4, slope_len), 0, side * pitch)
        if not m.lod:
            for x in POSTS:
                m.beam((x, EAVE + 0.02, side * (REACH - 0.18)), (x, RIDGE - 0.11, 0), 0.1, 0.13, "larch", bevel=0.012)
            for x in np.arange(-length / 2 + 0.2, length / 2, 0.34):
                if m.rng.random() < 0.45:
                    m.icicle((x, EAVE - 0.1, side * (REACH - 0.02)), m.rng.uniform(0.08, 0.5), 0.028)

        for x_end in (-1, 1):
            a = vec(x_end * (length / 2 + 0.01), EAVE - 0.06, side * (REACH + 0.02))
            b = vec(x_end * (length / 2 + 0.01), RIDGE + 0.02, 0)
            m.beam(a, b, 0.07, 0.17, "larch", bevel=0.015)

    def snow(u, v):
        x = -length / 2 + 0.1 + u
        z = -REACH + 0.14 + v
        return vec(x, RIDGE - (RIDGE - EAVE) * abs(z) / REACH + 0.015, z)

    m.snow_cap(snow, length - 0.2, (REACH - 0.14) * 2, 0.4, 0.11, 0.57, 0.055)
    m.box((0, RIDGE - 0.13, 0), (length - 0.3, 0.16, 0.14), "larch", cell=3)
    for x in (POSTS[::3] if m.lod else POSTS):
        m.box((x, EAVE + 0.02, 0), (0.14, 0.14, HALF_W * 2 + 0.2), "larch", bevel=0.02)
    for x in (-POSTS[-1], POSTS[-1]):
        tri = [vec(x, EAVE + 0.07, 1.3), vec(x, RIDGE - 0.1, 0), vec(x, EAVE + 0.07, -1.3)]
        m.poly(tri, "larch")
        m.poly([p - vec(math.copysign(0.03, x), 0, 0) for p in tri[::-1]], "larch")


def lanterns(m):
    for i, x in enumerate((-7.6, -2.55, 2.55, 7.6)):
        y = DECK + 1.84
        m.tube([(x, DECK + 2.02, 0), (x, y + 0.12, 0)], 0.008, 4, swatch="black", caps=False)
        m.box((x, y + 0.11, 0), (0.16, 0.03, 0.16), "iron", bevel=0.009)
        m.box((x, y - 0.1, 0), (0.12, 0.025, 0.12), "iron", bevel=0.006)
        m.box((x, y + 0.14, 0), (0.07, 0.035, 0.07), "iron", bevel=0.009)
        for sx in (-1, 1):
            for sz in (-1, 1):
                m.box((x + sx * 0.056, y, sz * 0.056), (0.012, 0.2, 0.012), swatch="black")
        m.box((x, y + 0.006, 0), (0.102, 0.18, 0.102), mat="lantern_glass", swatch="lampglass")
        if not m.lod:
            m.empties[f"lantern_{i:02d}"] = (round(x, 3), round(y, 3), 0.0)


def keepsakes(m):
    if m.lod:
        return
    for x in np.arange(-10.6, 10.7, 1.7):
        side = 1 if m.rng.random() < 0.5 else -1
        m.mound((x + m.rng.uniform(-0.4, 0.4), DECK, side * 0.93), m.rng.uniform(0.7, 1.2), m.rng.uniform(0.03, 0.07), 0.24,
                sides=10, rings=3)
    lock = vec(0.9, DECK + 0.93, HALF_W + 0.02)
    m.tube([lock + vec(0.04 * math.cos(a), 0.07 + 0.065 * math.sin(a), 0) for a in np.linspace(0, math.pi, 8)], 0.012, 5,
           swatch="black")
    m.box(lock, (0.12, 0.125, 0.05), bevel=0.016, swatch="brass")
    post = vec(POSTS[4], DECK + 1.45, HALF_W - 0.08)
    m.box(post, (0.215, 0.07, 0.215), bevel=0.012, swatch="ribbon")
    knot = post + vec(0.02, 0, 0.13)
    m.box(knot, (0.08, 0.075, 0.055), bevel=0.02, swatch="ribbon")
    for k, (dx, drop) in enumerate(((-0.34, 0.5), (0.1, 0.7))):
        path = [knot + vec(dx * t + 0.04 * math.sin(t * 7 + k), -drop * t * (0.5 + 0.5 * t),
                           0.05 + 0.09 * math.sin(t * 5 + k * 2) * t) for t in np.linspace(0, 1, 9)]
        for a, b in zip(path[:-1], path[1:]):
            quad = [a + vec(-0.028, 0, 0), b + vec(-0.028, 0, 0), b + vec(0.028, 0, 0), a + vec(0.028, 0, 0)]
            m.swatch_face(quad, "ribbon")
            m.swatch_face([p - vec(0, 0, 0.004) for p in quad[::-1]], "ribbon")


def build(lod):
    m = Model(lod, seed=1971)
    structure(m)
    walls(m)
    roof(m)
    lanterns(m)
    keepsakes(m)
    return m
