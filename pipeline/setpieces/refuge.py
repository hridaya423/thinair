"""Summit refuge, half buried in drifted snow, with an iced summit cross. The door faces -Z, the wind comes from -X."""

import math

import numpy as np

from kit import Model, rot, steps, unit, vec
from layout import band_v

HX, HZ = 3.5, 2.5
EAVE, RIDGE = 2.65, 4.15
OVER_X, OVER_Z = 0.35, 0.45
DOOR_X, DOOR_W, DOOR_H = 0.5, 1.05, 1.95
CROSS = np.array([-5.3, 0.0, -0.9])

WALLS = [
    ((HX, -HZ), (-1, 0), 2 * HX, [(1.0, 1.05, 0.62, 0.62), (4.75, 1.1, 0.72, 0.72)]),
    ((-HX, -HZ), (0, 1), 2 * HZ, [(1.2, 1.55, 0.5, 0.5)]),
    ((-HX, HZ), (1, 0), 2 * HX, []),
    ((HX, HZ), (0, -1), 2 * HZ, [(2.1, 1.2, 0.62, 0.62)]),
]


def roof_y(z):
    return RIDGE - (RIDGE - EAVE) * min(abs(z) / (HZ + OVER_Z), 1.0)


def wall(m, corner, direction, length, windows, door):
    origin = vec(corner[0], 0, corner[1])
    du = vec(direction[0], 0, direction[1])
    n = unit(np.cross(du, vec(0, 1, 0)))
    holes = windows + ([door] if door else [])
    gable = abs(n[0]) > 0.5

    def top(u):
        p = origin + du * u
        return roof_y(p[2]) - 0.14 if gable else EAVE - 0.05

    def inside(u, v, grow=0.0):
        return any(u0 - grow < u < u0 + w + grow and v0 - grow < v < v0 + h + grow for u0, v0, w, h in holes)

    def fn(u, v):
        return origin + du * u + vec(0, min(v, top(u)), 0)

    cuts_u = [e for u0, v0, w, h in holes for e in (u0, u0 + w)] + [length / 2]
    cuts_v = [e for u0, v0, w, h in holes for e in (v0, v0 + h)] + [EAVE - 0.05]
    tall = max(top(0), top(length / 2))
    m.surface(fn, steps(0, length, 4 if m.lod else 0.9, extra=cuts_u), steps(-0.2, EAVE - 0.05, 4 if m.lod else 0.9, "stone", extra=cuts_v),
              "stone", skip=inside)
    if gable:
        for i, (a, b) in enumerate(((0, length / 2), (length / 2, length))):
            pts = [fn(a, EAVE - 0.05), fn(b, EAVE - 0.05), fn(b, tall)] if i == 0 else [fn(a, EAVE - 0.05), fn(b, EAVE - 0.05), fn(a, tall)]
            m.poly([p + n * 0.02 for p in pts], "larch")
        if not m.lod:
            for u in np.arange(0.12, length, 0.24):
                if top(u) - EAVE > 0.12:
                    m.box(fn(u, (top(u) + EAVE) / 2) + n * 0.05, (0.2 if abs(du[0]) else 0.04, top(u) - EAVE, 0.04 if abs(du[0]) else 0.2), "larch")
            m.beam(fn(0, EAVE - 0.02) + n * 0.08, fn(length, EAVE - 0.02) + n * 0.08, 0.14, 0.14, "larch")

    if not m.lod:
        v = 0.0
        while v < EAVE - 0.3:
            h = min(m.rng.uniform(0.3, 0.52), EAVE - 0.05 - v)
            u = -0.05
            while u < length - 0.1:
                w = min(m.rng.uniform(0.4, 0.95), length + 0.05 - u)
                if w > 0.25 and not any(u + w > u0 - 0.08 and u < u0 + ww + 0.08 and v + h > v0 - 0.08 and v < v0 + hh + 0.08
                                        for u0, v0, ww, hh in holes):
                    m.stone(fn(u + w / 2, v + h / 2) + n * 0.04, du, vec(0, 1, 0), w * 0.98, h * 0.97, 0.22)
                u += w
            v += h

    yaw = math.atan2(n[0], n[2])
    for u0, v0, w, h in holes:
        front = [origin + du * u + vec(0, v, 0) for u, v in ((u0, v0), (u0 + w, v0), (u0 + w, v0 + h), (u0, v0 + h))]
        back = [p - n * 0.28 for p in front]
        for i in range(4):
            j = (i + 1) % 4
            m.poly([front[i], front[j], back[j], back[i]], "larch")
        for i in range(4):
            m.beam(front[i] + n * 0.14, front[(i + 1) % 4] + n * 0.14, 0.12, 0.12, "larch")
    for u0, v0, w, h in windows:
        centre = origin + du * (u0 + w / 2) + vec(0, v0 + h / 2, 0)
        m.pane(centre - n * 0.18, yaw, w, h)
        if m.lod:
            continue
        r = rot(yaw)
        m.box(centre - n * 0.14, (0.045, h, 0.04), "larch", r)
        m.box(centre - n * 0.14, (w, 0.045, 0.04), "larch", r)
        for side in (-1, 1):
            leaf = centre + du * side * (w * 0.75 + 0.14) + n * 0.21
            m.box(leaf, (w * 0.5, h + 0.08, 0.05), "larch", r, 0.01)
            for dy in (-h * 0.3, h * 0.3):
                m.box(leaf + n * 0.035 + vec(0, dy, 0), (w * 0.46, 0.05, 0.015), r=r, swatch="black")
            m.box(leaf + n * 0.035, (0.09, 0.09, 0.012), r=r @ rot(roll=math.pi / 4), swatch="ribbon")
        m.mound(centre + vec(0, -h / 2 - 0.01, 0) + n * 0.17, w * 0.64, 0.11, 0.17, yaw, sides=10, rings=3)

    mid = origin + du * length / 2
    m.solid_box(mid + vec(0, tall / 2, 0) - n * 0.2, (length, tall, 0.4), math.atan2(-du[2], du[0]))


def entrance(m):
    z = -HZ + 0.16
    for k in range(5):
        x = DOOR_X - DOOR_W / 2 + DOOR_W * (k + 0.5) / 5
        m.box((x, DOOR_H / 2, z), (DOOR_W / 5 - 0.01, DOOR_H, 0.07), "larch", bevel=0.01)
    if m.lod:
        return
    for y in (0.42, 1.55):
        m.box((DOOR_X - 0.08, y, z - 0.045), (DOOR_W - 0.2, 0.07, 0.015), swatch="black")
    m.tube([(DOOR_X - 0.36, 0.95, z - 0.07), (DOOR_X - 0.36, 1.2, z - 0.07)], 0.018, 6, swatch="black")
    m.box((DOOR_X, 0.04, -HZ - 0.45), (1.7, 0.16, 0.8), "stone", bevel=0.04)

    for side in (-1, 1):
        centre = vec(DOOR_X, DOOR_H + 0.34, -HZ - 0.24 - 0.025 * side)
        angle = side * math.radians(23)
        along = vec(math.cos(angle), math.sin(angle), 0)
        up = vec(-math.sin(angle), math.cos(angle), 0)
        path = [centre + along * s + up * lift for s, lift in
                ((-0.85, 0.0), (-0.4, 0.0), (0.0, 0.0), (0.45, 0.0), (0.68, 0.015), (0.81, 0.07), (0.88, 0.16))]
        for a, b in zip(path[:-1], path[1:]):
            d = unit(b - a)
            roll = math.atan2(d[1], d[0])
            m.box((a + b) / 2, (float(np.linalg.norm(b - a)) + 0.012, 0.085, 0.028), r=rot(roll=roll), swatch="skiwood")
        m.box(centre + vec(0, 0, -0.026), (0.2, 0.06, 0.03), r=rot(roll=angle), swatch="black")

    bench_x = -1.55
    for y, depth, z0 in ((0.52, 0.42, -HZ - 0.4), (0.92, 0.07, -HZ - 0.22)):
        for k in range(2):
            m.box((bench_x, y + k * (0.13 if depth < 0.1 else 0), z0 + (k - 0.5) * (0.21 if depth > 0.1 else 0)),
                  (1.65, 0.055 if depth > 0.1 else 0.11, 0.2 if depth > 0.1 else 0.05), "larch", bevel=0.01)
    for x in (bench_x - 0.68, bench_x + 0.68):
        m.box((x, 0.25, -HZ - 0.4), (0.09, 0.5, 0.36), "larch", bevel=0.012)
        m.box((x, 0.6, -HZ - 0.19), (0.07, 0.9, 0.06), "larch", bevel=0.01)
    m.mound((bench_x - 0.4, 0.545, -HZ - 0.4), 0.42, 0.11, 0.2)
    m.solid_box((bench_x, 0.3, -HZ - 0.4), (1.65, 0.6, 0.45))


def roof(m):
    length = 2 * (HX + OVER_X)
    reach = HZ + OVER_Z
    slope_len = math.hypot(reach, RIDGE - EAVE)
    for side in (-1, 1):
        def slope(u, s, side=side):
            t = s / slope_len
            return vec(-side * (length / 2 - u), EAVE + (RIDGE - EAVE) * t, side * reach * (1 - t))

        m.shingles(slope, length, slope_len, ucell=0.9)
        m.surface(lambda u, s, f=slope: f(u, s) - vec(0, 0.16, 0), steps(0, length, 3.9), steps(0, slope_len, 3.4, "larch"),
                  "larch", flip=True)
        m.box((0, EAVE - 0.07, side * (reach + 0.01)), (length, 0.2, 0.06), "larch", bevel=0.015, cell=3)
        for x in (-length / 2, length / 2):
            m.beam((x, EAVE - 0.08, side * (reach + 0.02)), (x, RIDGE - 0.05, 0), 0.09, 0.22, "larch")
        m.solid_box((0, (EAVE + RIDGE) / 2 + 0.15, side * reach / 2), (length, 0.5, slope_len), 0, side * math.atan2(RIDGE - EAVE, reach))
        if not m.lod:
            for x in np.arange(-HX - 0.2, HX + 0.3, 0.27):
                if m.rng.random() < 0.6 and not (side < 0 and abs(x - DOOR_X) < 1.15):
                    m.icicle((x, EAVE - 0.16, side * (reach - 0.02)), m.rng.uniform(0.1, 0.62), 0.032)
            for x in np.arange(-HX, HX + 0.1, 1.16):
                m.box((x, EAVE - 0.17, side * (HZ + 0.22)), (0.13, 0.14, 0.5), "larch", bevel=0.015)

    def snow(u, v):
        x = -length / 2 + 0.14 + u
        z = -reach + 0.3 + v
        return vec(x, RIDGE - (RIDGE - EAVE) * abs(z) / reach + 0.02, z)

    m.snow_cap(snow, length - 0.28, (reach - 0.3) * 2, 0.55, 0.16, 0.55, 0.075)
    pipe = vec(1.9, 0, 0.9)
    m.tube([pipe + vec(0, 2.9, 0), pipe + vec(0, 5.05, 0)], 0.17, 8 if m.lod else 14, "iron")
    for y in (4.45, 4.98):
        m.tube([pipe + vec(0, y, 0), pipe + vec(0, y + 0.07, 0)], 0.2, 8 if m.lod else 14, swatch="black")
    m.tube([pipe + vec(0, 5.17, 0), pipe + vec(0, 5.24, 0), pipe + vec(0, 5.42, 0)], [0.34, 0.3, 0.02], 8 if m.lod else 14, swatch="soot")
    if not m.lod:
        for a in range(4):
            t = a * math.pi / 2 + 0.4
            m.tube([pipe + vec(0.16 * math.cos(t), 5.0, 0.16 * math.sin(t)), pipe + vec(0.25 * math.cos(t), 5.2, 0.25 * math.sin(t))],
                   0.012, 4, swatch="black")
    m.solid_cylinder(pipe + vec(0, 3.4, 0), 0.3, 2.05)


def drifts(m):
    """Wind-packed snow banked against the walls, deep on the windward side and dug out at the door."""
    hx, hz = HX - 0.05, HZ - 0.05
    loop = [(-hx, -hz), (hx, -hz), (hx, hz), (-hx, hz)]
    knots = []
    for i in range(4):
        a, b = np.array(loop[i]), np.array(loop[(i + 1) % 4])
        d = (b - a) / np.linalg.norm(b - a)
        out = np.array([d[1], -d[0]])
        before = np.array([(a - np.array(loop[i - 1]))[1], -(a - np.array(loop[i - 1]))[0]])
        before /= np.linalg.norm(before)
        for k in range(1, 7):
            blend = before * (1 - k / 6) + out * (k / 6)
            knots.append((a, blend / np.linalg.norm(blend)))
        for t in np.linspace(0, 1, 11)[1:-1]:
            knots.append((a + (b - a) * t, out))
    along = np.concatenate([[0], np.cumsum([np.linalg.norm(knots[(i + 1) % len(knots)][0] - knots[i][0]) + 0.35
                                            for i in range(len(knots))])])

    def profile(point, normal):
        west = max(0.0, -normal[0]) ** 2
        south = max(0.0, normal[1]) ** 2
        east = max(0.0, normal[0]) ** 2
        front = max(0.0, -normal[1]) ** 2
        height = 1.85 * west + 1.55 * south + 0.9 * east + 0.5 * front
        reach = 3.4 * west + 2.6 * south + 1.9 * east + 1.1 * front
        height *= 1 + 0.16 * math.sin(point[0] * 2.1 + point[1] * 1.6)
        if normal[1] < -0.7:
            dug = min(1.0, max(0.0, (abs(point[0] - DOOR_X) - 0.85) / 1.3))
            bench = min(1.0, max(0.0, (abs(point[0] + 1.55) - 0.9) / 0.9))
            keep = min(dug, 0.35 + 0.65 * bench)
            height, reach = height * keep, reach * (0.25 + 0.75 * keep)
        return max(height, 0.02), max(reach, 0.15)

    stride = 3 if m.lod else 1
    chosen = list(range(0, len(knots), stride))
    rings = 3 if m.lod else 7
    grid = []
    for j in range(rings):
        t = j / (rings - 1)
        ring = []
        for i in chosen:
            point, normal = knots[i]
            height, reach = profile(point, normal)
            p = point + normal * reach * t
            y = height * (0.55 * (1 - t) ** 2 + 0.45 * (1 - t * t * (3 - 2 * t))) + 0.06 * math.sin(p[0] * 2.3) * math.sin(p[1] * 2.7) * math.sin(math.pi * t) - 0.05 * (t == 1)
            ring.append(vec(p[0], y, p[1]))
        grid.append(ring)

    ids = [[m.vert(p) for p in ring] for ring in grid]
    from_u = [along[i] / 12.8 for i in chosen] + [along[-1] / 12.8]
    for j in range(rings - 1):
        for i in range(len(chosen)):
            k = (i + 1) % len(chosen)
            corners = [(j, i), (j, k), (j + 1, k), (j + 1, i)]
            uvs = []
            for (b, a), column in zip(corners, (i, i + 1, i + 1, i)):
                spread = profile(*knots[chosen[a]])[1] * b / (rings - 1)
                uvs.append((from_u[column], band_v("snow", abs((spread / 1.6) % 2 - 1))))
            m.face([ids[b][a] for b, a in corners], uvs, "snow", True)


def rime(m, a, b, clumps, reach):
    """Ice feathers that grow from the member a-b into the wind, in ragged clusters."""
    for _ in range(clumps):
        seat = a + (b - a) * float(m.rng.uniform(0, 1))
        size = float(m.rng.uniform(0.35, 1.0)) * reach
        for _ in range(4):
            root = seat + vec(-0.04, m.rng.uniform(-0.05, 0.05), m.rng.uniform(-0.05, 0.05))
            length = size * float(m.rng.uniform(0.5, 1.0))
            tip = root + vec(-length, m.rng.uniform(-0.45, 0.2) * length, m.rng.uniform(-0.3, 0.3) * length)
            wide = length * 0.3
            ring = [root + vec(0, wide, 0), root + vec(0, 0, wide * 0.8), root + vec(0, -wide, 0), root + vec(0, 0, -wide * 0.8)]
            mid = [root + (tip - root) * 0.55 + (p - root) * 0.7 for p in ring]
            for i in range(4):
                j = (i + 1) % 4
                for face in ((ring[i], mid[i], mid[j], ring[j]), (mid[i], tip, mid[j])):
                    m.face([m.vert(p) for p in face], [(0.1, 0.18), (0.12, 0.185), (0.1, 0.19), (0.11, 0.18)][:len(face)], "snow")


def cross(m):
    foot = CROSS
    for k, (y, radius, size) in enumerate(((0.12, 0.62, 0.55), (0.45, 0.4, 0.45), (0.74, 0.18, 0.4))):
        count = (7, 5, 3)[k]
        for i in range(count):
            a = i / count * 2 * math.pi + k
            face = vec(math.cos(a), 0.25, math.sin(a))
            right = unit(np.cross(vec(0, 1, 0), face))
            m.stone(foot + vec(math.cos(a) * radius, y, math.sin(a) * radius), right, np.cross(unit(face), right), size * 1.25, size * 0.8, size * 0.8)
    m.mound(foot + vec(-0.12, 0.66, 0.04), 0.46, 0.22, 0.42)
    low, high = foot + vec(0, 0.6, 0), foot + vec(0, 4.0, 0)
    arms = foot + vec(0, 3.05, 0)
    m.beam(low, high, 0.11, 0.11, swatch="black")
    m.beam(arms + vec(-0.85, 0, 0), arms + vec(0.85, 0, 0), 0.1, 0.1, swatch="black")
    sides = 4 if m.lod else 6
    m.tube([arms + vec(0.34 * math.cos(a), 0.34 * math.sin(a), 0) for a in np.linspace(0, 2 * math.pi, 9 if m.lod else 25)],
           0.022, sides, caps=False)
    for tip in (high, arms + vec(-0.85, 0, 0), arms + vec(0.85, 0, 0)):
        m.tube([tip + vec(0, -0.09, 0), tip, tip + vec(0, 0.09, 0)], [0.02, 0.085, 0.01], sides)
    if not m.lod:
        for sx in (-1, 1):
            for sy, size in ((-1, 0.62), (1, 0.42)):
                curl = [arms + vec(sx * (0.06 + size * t - 0.12 * math.sin(t * 7) * t), sy * (size * (1 - t) ** 1.6 + 0.06 + 0.1 * math.sin(t * 6) * t), 0)
                        for t in np.linspace(0, 1, 14)]
                m.tube(curl, 0.016, 5)
        for z in (-0.3, 0.3):
            m.tube([foot + vec(0, 1.5, 0), foot + vec(0, 0.65, z)], 0.02, 5)
        rime(m, low + vec(0, 0.3, 0), high, 34, 0.32)
        rime(m, arms + vec(-0.84, 0.02, 0), arms + vec(-0.55, 0.02, 0), 5, 0.42)
        rime(m, arms + vec(-0.3, 0, 0), arms + vec(0.8, 0, 0), 9, 0.16)
    m.solid_cylinder(foot, 0.7, 0.9)
    m.solid_cylinder(foot + vec(0, 0.9, 0), 0.1, 3.1)
    m.solid_box(arms, (1.8, 0.12, 0.12))


def build(lod):
    m = Model(lod, seed=41)
    door = (HX - DOOR_X - DOOR_W / 2, 0.0, DOOR_W, DOOR_H)
    for i, (corner, direction, length, windows) in enumerate(WALLS):
        wall(m, corner, direction, length, windows, door if i == 0 else None)
    entrance(m)
    roof(m)
    drifts(m)
    cross(m)
    return m
