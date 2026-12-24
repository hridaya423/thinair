"""Upper cable-car station: 1970s board-marked concrete and shingle on the cliff edge. The docking bay opens toward -Z."""

import math

import numpy as np

from kit import Model, rot, steps, unit, vec

FLOOR = 3.0
CEIL = 7.9
BAY = 5.0
FRONT = -6.0
CHAMFER = 0.16


def block(m, x0, x1, y0, y1, z0, z1, band="concrete", faces="-z+z-x+x+y", windows=None, cell=2.4):
    """Volume with chamfered vertical corners. `windows` maps a face to (u, v, width, height) holes with glass."""
    c = CHAMFER if not m.lod and band == "concrete" and all(f in faces for f in ("-z", "+z", "-x", "+x")) else 0.0
    sides = {
        "-z": (vec(x1 - c, y0, z0), vec(-1, 0, 0), x1 - x0 - 2 * c),
        "+z": (vec(x0 + c, y0, z1), vec(1, 0, 0), x1 - x0 - 2 * c),
        "+x": (vec(x1, y0, z1 - c), vec(0, 0, -1), z1 - z0 - 2 * c),
        "-x": (vec(x0, y0, z0 + c), vec(0, 0, 1), z1 - z0 - 2 * c),
    }
    for name, (origin, du, width) in sides.items():
        if name not in faces:
            continue
        holes = (windows or {}).get(name, [])
        normal = unit(np.cross(du, vec(0, 1, 0)))

        def skip(u, v, holes=holes):
            return any(u0 < u < u0 + w and v0 < v < v0 + h for u0, v0, w, h in holes)

        ucuts = tuple(e for u0, v0, w, h in holes for e in (u0, u0 + w))
        vcuts = tuple(e for u0, v0, w, h in holes for e in (v0, v0 + h))
        if band == "shingle" and not m.lod:
            def course(u, s, origin=origin, du=du):
                return origin + du * u + vec(0, s, 0)

            m.shingles(course, width, y1 - y0, ucell=0.8,
                       skip=lambda u, s, holes=holes: any(u0 - 0.2 < u < u0 + w + 0.2 and v0 - 0.2 < s < v0 + h + 0.2
                                                        for u0, v0, w, h in holes))
            if holes:
                m.rect(origin - normal * 0.06, du, vec(0, 1, 0), width, y1 - y0, "larch", 6, skip=skip, ucuts=ucuts, vcuts=vcuts)
        else:
            m.rect(origin, du, vec(0, 1, 0), width, y1 - y0, band, 30 if m.lod else cell, skip=skip, ucuts=ucuts, vcuts=vcuts)
        for u0, v0, w, h in holes:
            window(m, origin + du * u0 + vec(0, v0, 0), du, normal, w, h)
    if c:
        for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            x, z = (x0 if sx < 0 else x1), (z0 if sz < 0 else z1)
            q = [vec(x, y0, z - sz * c), vec(x - sx * c, y0, z), vec(x - sx * c, y1, z), vec(x, y1, z - sz * c)]
            if np.cross(q[1] - q[0], q[2] - q[0]) @ vec(sx, 0, sz) < 0:
                q = q[::-1]
            m.poly(q, band)
    if "+y" in faces:
        m.rect((x0, y1, z1), (1, 0, 0), (0, 0, -1), x1 - x0, z1 - z0, "concrete", 30 if m.lod else cell)


def window(m, corner, du, normal, w, h):
    depth = 0.26
    pts = [corner, corner + du * w, corner + du * w + vec(0, h, 0), corner + vec(0, h, 0)]
    back = [p - normal * depth for p in pts]
    for i in range(4):
        j = (i + 1) % 4
        m.poly([pts[i], pts[j], back[j], back[i]], "concrete")
    yaw = math.atan2(normal[0], normal[2])
    m.pane(corner + du * w / 2 + vec(0, h / 2, 0) - normal * (depth - 0.02), yaw, w, h)
    if m.lod:
        return
    for i in range(4):
        m.beam(pts[i] + normal * 0.07, pts[(i + 1) % 4] + normal * 0.07, 0.13, 0.13, "concrete", bevel=0.02)
    m.box(corner + du * w / 2 + vec(0, h / 2, 0) - normal * 0.2, (0.05, h, 0.05), r=rot(yaw), swatch="black")
    sill = corner + du * w / 2 + normal * 0.1
    m.mound(sill + vec(0, 0.055, 0), w * 0.6, 0.09, 0.12, yaw, sides=10, rings=3)


def base(m):
    block(m, -9, 9, 0.0, FLOOR - 0.3, FRONT, 6, faces="-z+z-x+x")
    for x in (-8.4, -5.0, 5.0, 8.4):
        low, high = -6.0, FLOOR - 0.3
        profile = [vec(x - 0.5, low, FRONT + 0.6), vec(x - 0.5, low, FRONT - 0.15), vec(x - 0.5, high, FRONT - 0.75),
                   vec(x - 0.5, high, FRONT + 0.6)]
        m.prism(profile, vec(1.0, 0, 0), "concrete")
        m.solid_box((x, -1.65, FRONT - 0.1), (1.0, 8.7, 1.0))
    block(m, -8.6, 8.6, -6.0, 0.0, FRONT + 0.6, 4.5, faces="-z+z-x+x")
    m.box((0, FLOOR - 0.15, 0), (18.5, 0.3, 12.6), "concrete", bevel=0.07, cell=2.4)
    m.solid_box((0, FLOOR / 2 - 3, 0), (18.4, FLOOR + 6, 12.2))
    if m.lod:
        return
    for x in np.arange(-3.6, 3.7, 1.2):
        m.box((x, 1.35, FRONT - 0.07), (0.24, 2.7, 0.14), "concrete", bevel=0.035)
    for x in (-7.0, -1.8, 1.8, 7.0):
        m.box((x, 0.55, FRONT - 0.04), (0.5, 0.3, 0.08), swatch="black")
        m.tube([(x, FLOOR - 0.45, FRONT - 0.2), (x, FLOOR - 0.5, FRONT - 0.75)], 0.07, 6, "iron")
        for k in range(3):
            m.icicle((x + (k - 1) * 0.09, FLOOR - 0.55, FRONT - 0.72), m.rng.uniform(0.3, 1.3), 0.05)


def bay(m):
    for side in (-1, 1):
        x0, x1 = sorted((side * BAY, side * 8.8))
        outer = "+x" if side > 0 else "-x"
        front_holes = [(0.55, 0.55, 0.9, 1.2), (2.1, 0.55, 0.9, 1.2)] if side < 0 else []
        side_holes = [(1.0 + 2.6 * k, 0.6 + 0.25 * (k == 1), 1.1, 1.0 - 0.3 * (k == 1)) for k in range(4)]
        block(m, x0, x1, FLOOR, 4.35, FRONT + 0.2, 6, faces="-z+z" + outer)
        block(m, x0 + (0.04 if side > 0 else 0), x1 - (0.04 if side < 0 else 0), 4.35, CEIL, FRONT + 0.24, 5.96, "shingle",
              faces="-z+z" + outer, windows={"-z": front_holes, outer: side_holes})
        m.box(((x0 + x1) / 2, 4.35, 0.1), (3.95, 0.16, 11.95), "concrete", bevel=0.03, cell=2.4)
        for z in (FRONT + 0.3, 5.95):
            m.box((side * 8.8, (4.35 + CEIL) / 2, z - math.copysign(0.05, z)), (0.22, CEIL - 4.35, 0.22), "concrete", bevel=0.04)
        origin = vec(side * BAY, FLOOR, 0.8 if side < 0 else FRONT + 0.2)
        m.rect(origin, (0, 0, side), (0, 1, 0), 0.8 - (FRONT + 0.2), CEIL - FLOOR, "concrete", 30 if m.lod else 1.7)
        m.box((side * (BAY + 0.02), (FLOOR + CEIL) / 2, FRONT + 0.18), (0.36, CEIL - FLOOR, 0.36), "concrete", bevel=0.06)
        m.solid_box((side * (BAY + 1.9), (FLOOR + CEIL) / 2, 0.1), (3.8, CEIL - FLOOR, 11.8))
        if not m.lod:
            m.beam((side * (BAY - 0.14), 3.55, FRONT + 0.4), (side * (BAY - 0.14), 3.55, 0.6), 0.14, 0.2, "larch")
            for z in (-5.2, -3.2, -1.2):
                m.box((side * (BAY - 0.03), 3.55, z), (0.1, 0.4, 0.12), "iron")
    block(m, -BAY, BAY, FLOOR, CEIL, 0.8, 5.96, faces="+z", windows={"+z": [(1.0, 1.8, 1.4, 1.1), (7.4, 1.8, 1.4, 1.1)]})
    block(m, -BAY, BAY, FLOOR, CEIL, -1, 0.8, faces="-z", windows={"-z": [(1.0, 1.1, 2.4, 1.5), (6.6, 1.1, 2.4, 1.5)]})
    m.solid_box((0, (FLOOR + CEIL) / 2, 3.4), (2 * BAY, CEIL - FLOOR, 5.2))
    m.rect((-BAY, FLOOR + 0.004, 0.8), (1, 0, 0), (0, 0, -1), 2 * BAY, 0.8 - FRONT, "concrete", 30 if m.lod else 1.6)
    for x in (-BAY - 0.18, BAY + 0.18):
        m.box((x, (FLOOR + CEIL) / 2, FRONT - 0.02), (0.36, CEIL - FLOOR, 0.1), swatch="skiwood")
    m.box((0, CEIL - 0.11, FRONT + 0.02), (2 * BAY, 0.22, 0.1), swatch="skiwood")
    for x in (-8.45, -5.75, 5.75, 8.45):
        m.box((x, 6.15, FRONT + 0.13), (0.42 if x < 0 else 0.3, 3.1, 0.07), swatch="skiwood")
    if m.lod:
        return
    for k in range(5):
        m.box((-0.56 + 0.28 * k, FLOOR + 1.2, 0.76), (0.27, 2.4, 0.07), bevel=0.01, swatch="skiwood")
    m.box((0, FLOOR + 2.55, 0.62), (1.9, 0.18, 0.4), "concrete", bevel=0.03)
    for x in np.arange(-4.75, 4.8, 0.5):
        m.box((x, FLOOR + 0.02, FRONT + 0.14), (0.26, 0.03, 0.22), swatch="brass")
    for x in (-3.9, -1.3, 1.3, 3.9):
        m.box((x, CEIL - 0.11, -2.7), (0.18, 0.22, 6.6), "iron", bevel=0.025)
    for x in (-2.0, 2.0):
        m.box((x, CEIL - 0.05, -2.0), (0.42, 0.1, 0.9), "iron", bevel=0.02)
        m.box((x, CEIL - 0.11, -2.0), (0.32, 0.03, 0.76), mat="lamp_dead", swatch="clockface")


def saddles(m):
    for name, x in (("rope_L", -3.0), ("rope_R", 3.0)):
        z, y = FRONT - 0.2, 7.3
        m.box((x, CEIL - 0.08, z + 0.35), (0.6, 0.16, 1.3), "iron", bevel=0.03)
        for dx in (-0.19, 0.19):
            m.beam((x + dx, CEIL - 0.1, z + 0.55), (x + dx, y - 0.12, z + 0.1), 0.07, 0.16, "iron")
        arc = [vec(x, y - 0.14 - 0.55 * (1 - math.cos(a)), z + 0.95 * math.sin(a)) for a in np.linspace(-0.75, 0.75, 5 if m.lod else 13)]
        m.tube(arc, 0.085, 6 if m.lod else 10, "iron")
        if not m.lod:
            for p in (arc[1], arc[4], arc[8], arc[11]):
                for dx in (-0.17, 0.17):
                    m.cylinder(p + vec(dx - 0.045, 0.03, 0), p + vec(dx + 0.045, 0.03, 0), 0.14, sides=12, swatch="black")
                m.cylinder(p + vec(-0.25, 0.03, 0), p + vec(0.25, 0.03, 0), 0.035, sides=8, swatch="brass")
            m.empties[name] = (x, y, z)
        m.solid_box((x, 7.45, z), (0.6, 0.75, 1.5))
    if not m.lod:
        m.empties["dock"] = (0.0, FLOOR, -4.2)


def panorama(m):
    m.box((0, CEIL + 0.17, -0.2), (18.7, 0.34, 13.0), "concrete", bevel=0.08, cell=2.4)
    m.box((0, CEIL + 0.17, -6.71), (18.3, 0.2, 0.04), swatch="skiwood")
    m.solid_box((0, CEIL + 0.17, -0.2), (18.7, 0.34, 13.0))
    y0, y1, front, side_x, back = CEIL + 0.34, 9.75, -6.4, 9.05, 2.0
    runs = [(vec(side_x, y0, front), vec(-side_x, y0, front), 12), (vec(-side_x, y0, front), vec(-side_x, y0, back), 6),
            (vec(side_x, y0, back), vec(side_x, y0, front), 6)]
    for a, b, count in runs:
        du = unit(b - a)
        normal = unit(np.cross(du, vec(0, 1, 0)))
        step = float(np.linalg.norm(b - a)) / count
        yaw = math.atan2(normal[0], normal[2])
        for i in range(count):
            m.pane(a + du * step * (i + 0.5) + vec(0, (y1 - y0) / 2, 0) - normal * 0.08, yaw, step - 0.14, y1 - y0)
        for i in range(count + 1):
            p = a + du * step * i
            m.box(p + vec(0, (y1 - y0) / 2, 0), (0.16, y1 - y0, 0.3), "concrete", rot(yaw), 0.03)
        if not m.lod:
            for y in (0.1, y1 - y0 - 0.08):
                m.beam(a + vec(0, y, 0), b + vec(0, y, 0), 0.14, 0.14, "concrete")
            m.beam(a + vec(0, 0.62, 0) - normal * 0.05, b + vec(0, 0.62, 0) - normal * 0.05, 0.035, 0.045, swatch="black")
    block(m, -9.05, 9.05, y0, y1, back, 6, "shingle", faces="+z-x+x")
    m.solid_box((0, (y0 + y1) / 2, -0.2), (18.1, y1 - y0, 12.4))


def roof(m):
    m.box((0, 10.0, -0.25), (19.0, 0.46, 13.5), "concrete", bevel=0.12, cell=2.4)
    m.solid_box((0, 10.25, -0.25), (19.0, 1.0, 13.5))
    m.snow_cap(lambda u, v: vec(-9.2 + u, 10.23, 6.2 - v), 18.4, 12.9, 0.52, 0.2, 1.3, 0.09)
    block(m, 1.2, 6.8, 10.23, 10.9, 0.4, 4.6, "shingle", faces="-z+z-x+x")
    m.box((4.0, 10.96, 2.5), (6.0, 0.14, 4.6), "concrete", bevel=0.04)
    m.snow_cap(lambda u, v: vec(1.15 + u, 11.02, 4.7 - v), 5.7, 4.4, 0.26, 0.1, 0.8, 0.05)
    m.solid_box((4.0, 10.85, 2.5), (6.0, 1.0, 4.6))
    for x in (-6.0, -4.6):
        m.tube([(x, 10.4, 3.0), (x, 11.35, 3.0)], 0.22, 8 if m.lod else 14, "iron")
        m.tube([(x, 11.34, 3.0), (x, 11.5, 3.0)], [0.34, 0.06], 8 if m.lod else 14, swatch="soot")
    if m.lod:
        return
    for x in np.arange(-9.2, 9.3, 0.38):
        if m.rng.random() < 0.5:
            m.icicle((x, 9.8, -6.94), m.rng.uniform(0.12, 0.75), 0.04)
    for z in np.arange(-6.6, 6.0, 0.5):
        for x in (-9.44, 9.44):
            if m.rng.random() < 0.35:
                m.icicle((x, 9.8, z), m.rng.uniform(0.12, 0.6), 0.04)
    m.tube([(-8.4, 10.5, -4.8), (-8.4, 11.6, -4.8)], 0.025, 5, swatch="black")
    m.tube([(-8.4, 11.55, -4.8), (-7.95, 11.5, -4.8)], 0.05, 6, swatch="ribbon")


def clock(m):
    c = vec(6.9, 6.2, FRONT - 0.02)
    r = 0.95
    n = 12 if m.lod else 40
    m.box(c + vec(0, 0, 0.14), (2.4, 2.4, 0.18), "concrete", bevel=0.06)
    ring = [c + vec(math.cos(a) * r, math.sin(a) * r, -0.02) for a in np.linspace(0, 2 * math.pi, n + 1)]
    for a, b in zip(ring[:-1], ring[1:]):
        m.swatch_face([c + vec(0, 0, -0.02), b, a], "clockface")
    m.tube(ring, 0.055, 4 if m.lod else 8, swatch="black", caps=False)
    for k in range(12):
        a = k * math.pi / 6
        size = (0.075, 0.24) if k % 3 == 0 else (0.04, 0.13)
        d = vec(math.sin(a), math.cos(a), 0)
        m.box(c + d * (r - 0.1 - size[1] / 2) + vec(0, 0, -0.04), (size[0], size[1], 0.02), r=rot(roll=-a), swatch="black")
    m.cylinder(c + vec(0, 0, -0.07), c + vec(0, 0, -0.02), 0.07, sides=8, swatch="brass")


def drift(m, points, outs):
    """One wind-packed bank along the walls, turning the corners and running out at both ends."""
    pieces = []
    for i, (a, b) in enumerate(zip(points, points[1:])):
        if i:
            pieces.append((3.0, a, a, outs[i - 1], outs[i]))
        pieces.append((float(np.linalg.norm(b - a)), a, b, outs[i], outs[i]))
    starts = np.cumsum([0.0] + [p[0] for p in pieces])
    walls = np.cumsum([0.0] + [float(np.linalg.norm(p[2] - p[1])) for p in pieces])
    length = starts[-1]
    seed = float(m.rng.uniform(0, 6))

    def fn(u, t):
        i = min(int(np.searchsorted(starts, u, side="right")) - 1, len(pieces) - 1)
        span, a, b, first, last = pieces[i]
        k = (u - starts[i]) / span
        out = unit(first + (last - first) * k)
        taper = min(1.0, u / 2.2, (length - u) / 2.2)
        along = walls[i] + k * float(np.linalg.norm(b - a))
        swell = 1 + 0.18 * math.sin(along * 0.45 + seed) + 0.07 * math.sin(along * 1.3 + seed * 2)
        lift = vec(0, 1.15 * swell * taper * (1 - t) ** 1.7 - 0.04 * (t == 1), 0)
        return a + (b - a) * k + out * (2.4 * swell * t * (0.35 + 0.65 * taper)) + lift

    ts = np.linspace(0, 1, 3 if m.lod else 6)
    flip = np.cross(points[1] - points[0], outs[0])[1] < 0
    us = steps(0, length, 5 if m.lod else 0.9, extra=tuple(starts[1:-1]))
    m.surface(fn, us, ts, "snow", "snow", smooth=True, flip=flip)


def outside(m):
    """Service gallery on the east face, and snow that lies on the ledges and against the back."""
    x = 9.55
    m.box((9.3, FLOOR - 0.08, 0.5), (1.1, 0.16, 9.0), "concrete", bevel=0.03, cell=2.4)
    m.solid_box((9.35, FLOOR + 0.45, 0.5), (1.0, 1.2, 9.0))
    for z in np.arange(-3.9, 5.0, 1.45):
        m.beam((x + 0.22, FLOOR, z), (x + 0.22, FLOOR + 1.05, z), 0.05, 0.05, swatch="black")
        m.beam((9.0, FLOOR - 1.1, z), (x + 0.2, FLOOR - 0.14, z), 0.12, 0.14, "iron")
    for y in (FLOOR + 1.05, FLOOR + 0.55):
        m.beam((x + 0.22, y, -3.95), (x + 0.22, y, 4.95), 0.055, 0.055, swatch="black")
    for cx, cz, w, h, d in ((-7.0, FRONT - 0.02, 1.6, 0.2, 0.3), (-3.0, FRONT - 0.03, 1.1, 0.14, 0.28),
                            (7.4, FRONT - 0.02, 1.4, 0.18, 0.3), (9.4, -2.0, 0.45, 0.14, 1.6), (9.4, 2.9, 0.45, 0.2, 1.4),
                            (-9.0, 1.0, 0.35, 0.14, 2.6)):
        m.mound((cx, FLOOR, cz), w * 0.7, h * 0.65, d * 0.8)
        m.mound((cx + 0.35 * w, FLOOR, cz + 0.05), w * 0.45, h * 0.4, d * 0.6)
    drift(m, [vec(9.0, 0, 0.5), vec(9.0, 0, 6.0), vec(-9.0, 0, 6.0), vec(-9.0, 0, -1.0)],
          [vec(1, 0, 0), vec(0, 0, 1), vec(-1, 0, 0)])


def build(lod):
    m = Model(lod, seed=1974)
    base(m)
    bay(m)
    saddles(m)
    panorama(m)
    roof(m)
    clock(m)
    outside(m)
    m.grounded = False
    return m
