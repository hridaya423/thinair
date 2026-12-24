"""Blender: models the facade kit and exports public/models/village_kit.glb (lod0 and lod1 of every module).

blender --background --python pipeline/village/kit.py
"""
import math
import random
import sys
from pathlib import Path

import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from kitspec import FLAT, MODULES, SIDE_YAW, TEXTURED

OUT = HERE.parents[1] / "public/models/village_kit.glb"

COLOURS = {**{name: preview for name, (_, preview) in TEXTURED.items()}, **{name: colour for name, (colour, _) in FLAT.items()}}
COLOURS["glazing"] = (0.036, 0.06, 0.083)

X, Y, Z = Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1))
SASH = "paint"
ROUGHNESS = {name: roughness for name, (_, roughness) in FLAT.items()}
GRAINED = {"timber", "darkwood", "silver", "gold", "frame", "shutter"}


class Builder:
    """Faces in module space (x right, y up, z out of the wall)."""

    def __init__(self, seed):
        self.faces = []
        self.rng = random.Random(seed)

    def poly(self, mat, pts, facing):
        pts = [Vector(p) for p in pts]
        normal = Vector((0, 0, 0))
        for i, a in enumerate(pts):
            b = pts[(i + 1) % len(pts)]
            normal += Vector(((a.y - b.y) * (a.z + b.z), (a.z - b.z) * (a.x + b.x), (a.x - b.x) * (a.y + b.y)))
        if normal.length < 1e-7:
            return
        if normal.dot(Vector(facing)) < 0:
            pts.reverse()
            normal.negate()
        self.faces.append((mat, pts, normal.normalized()))

    def box(self, mat, x0, y0, z0, x1, y1, z1, skip=("back",)):
        sides = {
            "front": ([(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], Z),
            "back": ([(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)], -Z),
            "left": ([(x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0)], -X),
            "right": ([(x1, y0, z0), (x1, y0, z1), (x1, y1, z1), (x1, y1, z0)], X),
            "top": ([(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)], Y),
            "bottom": ([(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)], -Y),
        }
        for name, (pts, facing) in sides.items():
            if name not in skip:
                self.poly(mat, pts, facing)

    def cbox(self, mat, x0, y0, x1, y1, z1, c=0.025, z0=0.0):
        """Timber member with chamfered front edges."""
        c = min(c, (x1 - x0) * 0.3, (y1 - y0) * 0.3, (z1 - z0) * 0.5)
        front = [(x0 + c, y0 + c, z1), (x1 - c, y0 + c, z1), (x1 - c, y1 - c, z1), (x0 + c, y1 - c, z1)]
        rim = [(x0, y0, z1 - c), (x1, y0, z1 - c), (x1, y1, z1 - c), (x0, y1, z1 - c)]
        back = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)]
        self.poly(mat, front, Z)
        for i, facing in enumerate((-Y, X, Y, -X)):
            j = (i + 1) % 4
            self.poly(mat, [rim[i], rim[j], front[j], front[i]], facing + Z)
            self.poly(mat, [back[i], back[j], rim[j], rim[i]], facing)

    def prism(self, mat, plan, y0, y1, top=True, bottom=True, open_back=True, taper=None):
        """Extrude a plan polygon [(x, z)]; `taper` replaces the lower outline for sloped undersides."""
        lower = taper or plan
        n = len(plan)
        cx = sum(p[0] for p in plan) / n
        cz = sum(p[1] for p in plan) / n
        for i in range(n):
            a, b = plan[i], plan[(i + 1) % n]
            if open_back and abs(a[1]) < 1e-4 and abs(b[1]) < 1e-4:
                continue
            la, lb = lower[i], lower[(i + 1) % n]
            out = Vector(((a[0] + b[0]) / 2 - cx, 0, (a[1] + b[1]) / 2 - cz))
            self.poly(mat, [(la[0], y0, la[1]), (lb[0], y0, lb[1]), (b[0], y1, b[1]), (a[0], y1, a[1])], out)
        if top:
            self.poly(mat, [(x, y1, z) for x, z in plan], Y)
        if bottom:
            self.poly(mat, [(x, y0, z) for x, z in lower], -Y)

    def mound(self, x0, x1, y, z0, z1, h, stations=5, mat="snow"):
        """A soft pillow of snow lying along x on top of a ledge."""
        profile = [(0.0, 0.0), (0.03, 0.6), (0.3, 0.97), (0.65, 1.0), (0.93, 0.8), (1.09, 0.36), (1.1, -0.05), (0.98, -0.2)]
        ring = []
        for k in range(stations):
            t = k / (stations - 1)
            x = x0 + (x1 - x0) * t
            swell = (0.45 if k in (0, stations - 1) else 1.0) * self.rng.uniform(0.82, 1.15)
            ring.append([(x, y + h * ph * swell, z0 + (z1 - z0) * pz) for pz, ph in profile])
        for a, b in zip(ring, ring[1:]):
            for i in range(len(profile) - 1):
                self.poly(mat, [a[i], b[i], b[i + 1], a[i + 1]], Y * (profile[i][1] + profile[i + 1][1] - 0.4) + Z * (profile[i][0] + profile[i + 1][0] - 0.9))
        for end, facing in ((ring[0], -X), (ring[-1], X)):
            self.poly(mat, end, facing)

    def bar(self, mat, p0, p1, w, d):
        """Slanted flat bar in a vertical plane parallel to the wall."""
        a, b = Vector(p0), Vector(p1)
        along = (b - a).normalized()
        side = Z.cross(along).normalized() * w / 2
        front = Z * d
        q = [a - side, b - side, b + side, a + side]
        self.poly(mat, [p + front for p in q], Z)
        self.poly(mat, [q[0], q[1], q[1] + front, q[0] + front], -side)
        self.poly(mat, [q[3], q[2], q[2] + front, q[3] + front], side)

    def ring(self, mat, cx, cy, r0, r1, z0, z1, n=16, start=0.0, sweep=2 * math.pi):
        for i in range(n):
            a0, a1 = start + sweep * i / n, start + sweep * (i + 1) / n
            c = [(math.cos(a), math.sin(a)) for a in (a0, a1)]
            inner = [(cx + r0 * u, cy + r0 * v) for u, v in c]
            outer = [(cx + r1 * u, cy + r1 * v) for u, v in c]
            mid = Vector((c[0][0] + c[1][0], c[0][1] + c[1][1], 0))
            self.poly(mat, [(*inner[0], z1), (*outer[0], z1), (*outer[1], z1), (*inner[1], z1)], Z)
            self.poly(mat, [(*outer[0], z0), (*outer[1], z0), (*outer[1], z1), (*outer[0], z1)], mid)
            self.poly(mat, [(*inner[0], z0), (*inner[1], z0), (*inner[1], z1), (*inner[0], z1)], -mid)

    def frame(self, x, y, w, h, mat="frame", jamb=0.1, depth=0.17, mullions=(), transom=None, sill=True, lintel=True, snow=True):
        """Deep timber surround round an opening of size w x h centred on (x, y)."""
        x0, x1, y0, y1 = x - w / 2, x + w / 2, y - h / 2, y + h / 2
        self.cbox(mat, x0 - jamb, y0, x0 + 0.012, y1, depth)
        self.cbox(mat, x1 - 0.012, y0, x1 + jamb, y1, depth)
        if lintel:
            self.cbox(mat, x0 - jamb - 0.05, y1 - 0.012, x1 + jamb + 0.05, y1 + jamb, depth + 0.03)
            self.poly("zinc", [(x0 - jamb - 0.08, y1 + jamb + 0.035, 0.0), (x1 + jamb + 0.08, y1 + jamb + 0.035, 0.0),
                               (x1 + jamb + 0.08, y1 + jamb - 0.005, depth + 0.08), (x0 - jamb - 0.08, y1 + jamb - 0.005, depth + 0.08)], Y + Z)
        if sill:
            self.cbox(mat, x0 - jamb - 0.06, y0 - jamb, x1 + jamb + 0.06, y0 + 0.012, depth + 0.05)
        for s, e in (((x0, y0), (x0 + 0.05, y1)), ((x1 - 0.05, y0), (x1, y1)), ((x0 + 0.05, y0), (x1 - 0.05, y0 + 0.05)), ((x0 + 0.05, y1 - 0.05), (x1 - 0.05, y1))):
            self.box(SASH, s[0], s[1], 0.0, e[0], e[1], 0.07)
        for m in mullions:
            self.box(SASH, x + m - 0.025, y0 + 0.05, 0.035, x + m + 0.025, y1 - 0.05, 0.066)
        if transom is not None:
            self.box(SASH, x0 + 0.05, y + transom - 0.022, 0.035, x1 - 0.05, y + transom + 0.022, 0.062)
        if snow and sill:
            self.mound(x0 - jamb, x1 + jamb, y0 + 0.005, 0.07, depth + 0.07, 0.085)


def slat_rail(b, x0, x1, y0, y1, z, mat="silver", pitch=0.165, width=0.085):
    n = max(2, int((x1 - x0) / pitch))
    step = (x1 - x0) / n
    for i in range(n):
        x = x0 + step * (i + 0.5)
        b.box(mat, x - width / 2, y0, z - 0.02, x + width / 2, y1, z + 0.02, skip=("back", "top", "bottom"))


def side_rail(b, x, z0, z1, mat="silver"):
    n = max(2, int((z1 - z0) / 0.19))
    step = (z1 - z0) / n
    for i in range(n):
        z = z0 + step * (i + 0.5)
        b.box(mat, x - 0.02, 0.08, z - 0.045, x + 0.02, 0.98, z + 0.045, skip=("top", "bottom"))


def board(b, mat, p, q, y0, y1, t=0.035):
    """One plank standing on the plan segment p -> q, seen from the side away from the wall."""
    a, c = Vector((p[0], 0, p[1])), Vector((q[0], 0, q[1]))
    along = (c - a).normalized()
    out = Vector((-along.z, 0, along.x))
    if out.dot((a + c) / 2 - Vector((0, 0, 0.35))) < 0:
        out = -out
    o, lo, hi = out * t, Vector((0, y0, 0)), Vector((0, y1, 0))
    b.poly(mat, [a + lo + o, c + lo + o, c + hi + o, a + hi + o], out)
    b.poly(mat, [a + hi + o, c + hi + o, c + hi, a + hi], Y)
    b.poly(mat, [a + lo + o, c + lo + o, c + lo, a + lo], -Y)
    b.poly(mat, [a + lo, c + lo, c + hi, a + hi], -out)


def cylinder(b, mat, p0, p1, r, n=5, r1=None, caps=False):
    a, c = Vector(p0), Vector(p1)
    axis = (c - a).normalized()
    u = axis.orthogonal().normalized()
    v = axis.cross(u)
    r1 = r if r1 is None else r1
    rim = [(u * math.cos(2 * math.pi * i / n) + v * math.sin(2 * math.pi * i / n)) for i in range(n)]
    for i in range(n):
        d0, d1 = rim[i], rim[(i + 1) % n]
        b.poly(mat, [a + d0 * r, a + d1 * r, c + d1 * r1, c + d0 * r1], d0 + d1)
    if caps:
        b.poly(mat, [c + d * r1 for d in rim], axis)


def underside(b, half, depth, mat, lip=-0.2, root=-0.44):
    """The slanted slab under a balcony, cut into strips so that the baked shadow can deepen towards the wall."""
    cuts = [0.0, 0.12, 0.4, 0.75, 1.0]
    for t0, t1 in zip(cuts, cuts[1:]):
        (y0, z0), (y1, z1) = ((root + (lip - root) * t, (depth - 0.06) * t) for t in (t0, t1))
        for k in range(3):
            x0, x1 = -half + 2 * half * k / 3, -half + 2 * half * (k + 1) / 3
            b.poly(mat, [(x0, y0, z0), (x1, y0, z0), (x1, y1, z1), (x0, y1, z1)], -Y + Z)
    for s in (-half, half):
        b.poly("darkwood", [(s, lip, 0.0), (s, root, 0.0), (s, lip, depth - 0.06)], X if s > 0 else -X)


SLABS = {("gold", "planks"): "soffit", ("timber", "planks"): "darkwood", ("silver", "slats"): "soffit",
         ("gold", "angled"): "timber", ("silver", "planks"): "soffit", ("darkwood", "planks"): "darkwood"}


def recess(b, half):
    """The stained boards under the balcony above, which stay in shadow all winter."""
    b.poly("shade", [(-half, 0.02, 0.012), (half, 0.02, 0.012), (half, 2.62, 0.012), (-half, 2.62, 0.012)], Z)
    b.box("soffit", -half - 0.01, -0.15, 0.0, half + 0.01, -0.09, 0.0, skip=("back", "front"))


def balcony(b, style, mat, half=1.45, depth=1.15, missing=False):
    balcony_door(b)
    recess(b, half)
    slab = SLABS[mat, style]
    b.box(slab, -half, -0.2, 0.0, half, 0.02, depth, skip=("back", "bottom"))
    b.box(slab, -half - 0.02, -0.03, depth - 0.02, half + 0.02, 0.03, depth + 0.03, skip=("back",))
    underside(b, half, depth, slab)
    front = depth - 0.05
    path = [(-half, 0.02), (-half, front), (half, front), (half, 0.02)]
    if style == "angled":
        path = [(-half, 0.02), (-half, front - 0.42), (-half + 0.55, front + 0.04), (half - 0.55, front + 0.04), (half, front - 0.42), (half, 0.02)]
        b.prism("darkwood", [(-half + 0.55, front), (half - 0.55, front), (half - 0.55, front + 0.05), (-half + 0.55, front + 0.05)], -0.14, 0.02, open_back=False)
    for a, c in zip(path, path[1:]):
        if style == "slats":
            board(b, "darkwood", a, c, 0.08, 0.14, 0.02)
            length = math.dist(a, c)
            n = max(2, int(length / 0.14))
            for i in range(n):
                t0, t1 = (i + 0.18) / n, (i + 0.82) / n
                p0, p1 = [(a[0] + (c[0] - a[0]) * t, a[1] + (c[1] - a[1]) * t) for t in (t0, t1)]
                board(b, mat, p0, p1, 0.1, 1.02, 0.025)
        else:
            y = 0.05
            for k in range(5):
                h = 0.137 + 0.012 * ((k * 7) % 3)
                if not (missing and a[1] == c[1] and k == 3):
                    board(b, mat, a, c, y, y + h, 0.03 + 0.008 * b.rng.random())
                y += h + 0.054
        board(b, "frame", a, c, 1.06, 1.13, 0.07)
    for x, z in path[1:-1] + [(0.0, path[len(path) // 2][1])]:
        b.box("frame", x - 0.04, 0.02, z - 0.07, x + 0.04, 1.06, z, skip=("bottom",))
    for k in range(5):
        z0 = 0.02 + k * (front - 0.45) / 5
        b.box("gold" if mat != "silver" else "silver", -half - 0.012, 0.02, z0, -half + 0.05, 2.62, z0 + (front - 0.45) / 5 - 0.014, skip=("back", "bottom"))
    b.box("frame", -half - 0.02, 2.62, 0.0, -half + 0.06, 2.68, front - 0.42, skip=("back",))
    b.mound(-half + 0.1, half - 0.08, 0.02, 0.42, front - 0.06, 0.1 + 0.07 * b.rng.random(), 6)


def balc_plank(b):
    balcony(b, "planks", "gold")


def balc_dark(b):
    balcony(b, "planks", "timber", depth=1.05)


def balc_slat(b):
    balcony(b, "slats", "silver")


def balc_angled(b):
    balcony(b, "angled", "gold", depth=1.2)


def winter_room(b, low):
    if low:
        b.box("silver", -1.45, -0.2, 0.0, 1.45, 1.12, 1.13)
        b.box("glazing", -1.39, 1.12, 0.0, 1.39, 2.55, 0.94)
        for x in (-0.46, 0.46):
            b.box("metal", x - 0.029, 1.12, 0.94, x + 0.029, 2.55, 0.98, skip=("back", "bottom", "top"))
        b.box("zinc", -1.43, 2.55, 0.0, 1.43, 2.63, 1.02)
        return
    balcony(b, "planks", "silver")
    for x in (-1.39, -0.46, 0.46, 1.39):
        b.box("metal", x - 0.029, 1.06, 0.9, x + 0.029, 2.57, 0.98, skip=("back", "bottom", "top"))
    for y in (1.09, 2.51):
        b.box("metal", -1.42, y, 0.89, 1.42, y + 0.06, 0.99)
    b.poly("glazing", [(-1.39, 1.11, 0.94), (1.39, 1.11, 0.94), (1.39, 2.55, 0.94), (-1.39, 2.55, 0.94)], Z)
    for x in (-1.39, 1.39):
        b.poly("glazing", [(x, 1.11, 0.02), (x, 1.11, 0.94), (x, 2.55, 0.94), (x, 2.55, 0.02)], X * x)
    b.box("zinc", -1.43, 2.57, 0.0, 1.43, 2.63, 1.02)


def half_closed(b, low):
    closed(b, low, half=True)


def closed(b, low, half=False):
    if low:
        b.box("darkwood", -1.45, -0.2, 0.0, 1.45, 1.12, 1.13)
        b.box("gold", -1.45, 0.02, 0.0, -1.4, 2.62, 0.64)
    else:
        balcony(b, "planks", "darkwood")
    for x in (0.42,) if half else (-0.42, 0.42):
        b.box("shutter", x - 0.409, 0.13, 0.13, x + 0.409, 2.26, 0.18)
        if low:
            continue
        for i in range(13):
            y = 1.05 + i * 0.088
            b.poly("silver", [(x - 0.33, y, 0.23), (x + 0.33, y, 0.23),
                              (x + 0.33, y + 0.074, 0.181), (x - 0.33, y + 0.074, 0.181)], Y + Z)
        for y in (1.16, 2.11):
            u = x * 1.67
            b.box("metal", u - 0.14, y, 0.227, u + 0.14, y + 0.034, 0.241)


def prop_skis(b):
    for x, mat, lean in ((-1.05, "red", 0.1), (-0.93, "red", 0.13)):
        b.bar(mat, (x, 0.04, 0.3), (x - lean, 1.74, 0.3), 0.085, 0.018)
        b.bar(mat, (x - lean, 1.74, 0.3), (x - lean - 0.03, 1.86, 0.33), 0.075, 0.018)
        b.box("metal", x - 0.05 - lean / 2, 0.82, 0.31, x + 0.01 - lean / 2, 0.98, 0.36)
    for x in (-0.76, -0.68):
        cylinder(b, "zinc", (x, 0.05, 0.36), (x - 0.12, 1.26, 0.22), 0.011, 4)
        b.box("metal", x - 0.135, 1.2, 0.2, x - 0.105, 1.33, 0.24)
    b.mound(-1.2, -0.75, 0.02, 0.24, 0.42, 0.06, 4)


def chair(b, x, z, mat, turn):
    for dx in (-0.2, 0.2):
        cylinder(b, "metal", (x + dx, 0.02, z - 0.2), (x + dx, 0.92, z - 0.2 - 0.06 * turn), 0.014, 4)
        cylinder(b, "metal", (x + dx, 0.02, z + 0.2), (x + dx, 0.46, z + 0.18), 0.014, 4)
    b.box(mat, x - 0.23, 0.45, z - 0.22, x + 0.23, 0.485, z + 0.22, skip=())
    for k in range(3):
        y = 0.6 + k * 0.11
        b.box(mat, x - 0.21, y, z - 0.245, x + 0.21, y + 0.075, z - 0.215, skip=())
    b.mound(x - 0.2, x + 0.2, 0.49, z - 0.18, z + 0.18, 0.09, 4)


def prop_chairs(b):
    chair(b, 0.45, 0.55, "timber", 1.0)
    chair(b, 1.12, 0.6, "timber", 0.4)
    cylinder(b, "metal", (0.8, 0.02, 0.75), (0.8, 0.66, 0.75), 0.025, 5)
    cylinder(b, "darkwood", (0.8, 0.66, 0.75), (0.8, 0.7, 0.75), 0.33, 10, caps=True)
    b.mound(0.55, 1.05, 0.71, 0.55, 0.95, 0.09, 4)


def drape(b, mat, x0, x1, low, z=1.19):
    n = 4
    for i in range(n):
        a, c = x0 + (x1 - x0) * i / n, x0 + (x1 - x0) * (i + 1) / n
        za, zc = z + 0.02 * (i % 2), z + 0.02 * ((i + 1) % 2)
        ya, yc = low + 0.05 * b.rng.random(), low + 0.05 * b.rng.random()
        b.poly(mat, [(a, ya, za), (c, yc, zc), (c, 1.17, zc), (a, 1.17, za)], Z)
        b.poly(mat, [(a, 1.17, za), (c, 1.17, zc), (c, 1.17, 1.0), (a, 1.17, 1.0)], Y)
        b.poly(mat, [(a, 0.8, 1.0), (c, 0.8, 1.0), (c, 1.17, 1.0), (a, 1.17, 1.0)], -Z)


def prop_towel(b):
    drape(b, "cloth", -0.32, 0.3, 0.55)


def rail_snow(b, runs):
    """What the wind left on a hand rail: (from, to, height) runs lying on y = 0."""
    for x0, x1, h in runs:
        n = max(3, int((x1 - x0) / 0.24) + 1)
        b.mound(x0, x1, 0.0, -0.09, 0.09, h, n)


def rail_snow_a(b):
    rail_snow(b, [(-1.45, 1.45, 0.2)])


def rail_snow_b(b):
    rail_snow(b, [(-1.44, -0.35, 0.12), (-0.05, 0.62, 0.075), (0.9, 1.45, 0.15)])


def rail_snow_c(b):
    rail_snow(b, [(-1.2, -0.75, 0.05), (0.1, 1.42, 0.09)])


def prop_planter(b):
    b.box("darkwood", 0.25, 1.14, 1.05, 1.35, 1.34, 1.27, skip=())
    b.mound(0.22, 1.38, 1.33, 1.03, 1.29, 0.11, 6)
    for i in range(16):
        x = 0.32 + i * 0.066 + 0.02 * b.rng.random()
        tip = (x + 0.06 * (b.rng.random() - 0.5), 1.52 + 0.2 * b.rng.random(), 1.16 + 0.1 * (b.rng.random() - 0.5))
        cylinder(b, "needles", (x, 1.36, 1.16), tip, 0.035, 3, 0.002)


def prop_logs(b):
    for row in range(10):
        for k in range(5 - row % 2 - (row == 9)):
            x = 0.49 + k * 0.19 + (row % 2) * 0.095
            y = 0.125 + row * 0.16
            r = b.rng.uniform(0.089, 0.103)
            z = b.rng.uniform(0.55, 0.69)
            cylinder(b, "darkwood", (x, y, 0.16), (x, y, z), r, 6, caps=True)
            b.faces[-1] = (b.rng.choice(("timber", "gold", "gold", "silver")), *b.faces[-1][1:])
    b.mound(0.54, 1.16, 1.64, 0.19, 0.57, 0.082, 5)


def prop_dish(b):
    b.ring("zinc", -0.9, 1.95, 0.001, 0.3, 0.3, 0.335, 12)
    cylinder(b, "metal", (-0.9, 1.95, 0.0), (-0.9, 1.95, 0.3), 0.02, 4)
    cylinder(b, "metal", (-0.9, 1.68, 0.3), (-0.9, 1.88, 0.62), 0.012, 4)


def rafters(b):
    """Rafter ends, a drip board and a half round gutter under an eave; y = 0 is the eave underside."""
    for k in range(5):
        x = -1.6 + (k + 0.5) * 0.64
        b.cbox("frame", x - 0.055, -0.16, x + 0.055, 0.01, 0.47, 0.02)
    b.box("frame", -1.6, -0.05, 0.0, 1.6, 0.0, 0.05, skip=("back", "left", "right", "top"))
    arc = [(0.56 + 0.065 * math.cos(a), 0.03 + 0.065 * math.sin(a)) for a in (math.pi * (1 + i / 4) for i in range(5))]
    for (z0, y0), (z1, y1) in zip(arc, arc[1:]):
        out = Vector((0, (y0 + y1) / 2 - 0.03, (z0 + z1) / 2 - 0.56))
        b.poly("zinc", [(-1.6, y0, z0), (1.6, y0, z0), (1.6, y1, z1), (-1.6, y1, z1)], out)
        b.poly("zinc", [(-1.6, y0, z0), (1.6, y0, z0), (1.6, y1, z1), (-1.6, y1, z1)], -out)


def icicles(b):
    x = -1.55
    while x < 1.55:
        cluster = b.rng.random() ** 2
        for _ in range(1 + int(cluster * 3)):
            r = 0.012 + 0.035 * cluster * b.rng.uniform(0.5, 1.0)
            length = 0.06 + (0.95 * cluster) * b.rng.uniform(0.35, 1.0)
            z = b.rng.uniform(-0.02, 0.03)
            mid = (x + b.rng.uniform(-0.008, 0.008), -length * 0.45, z)
            cylinder(b, "ice", (x, 0.02, z), mid, r, 5, r * 0.55)
            cylinder(b, "ice", mid, (mid[0], -length, z), r * 0.55, 5, 0.001)
            x += r * 1.8
        x += b.rng.uniform(0.03, 0.24)
    b.box("ice", -1.55, -0.02, -0.05, 1.55, 0.04, 0.035, skip=("back", "top"))


def icicles_b(b):
    icicles(b)


def vent(b):
    b.cbox("zinc", -0.19, 2.2, 0.19, 2.5, 0.07, 0.015)
    for k in range(4):
        y = 2.23 + k * 0.065
        b.poly("metal", [(-0.16, y, 0.072), (0.16, y, 0.072), (0.16, y + 0.045, 0.105), (-0.16, y + 0.045, 0.105)], Y + Z)
    b.mound(-0.2, 0.2, 2.5, 0.0, 0.11, 0.06, 3)


def sconce(b):
    b.box("metal", -0.03, 1.95, 0.0, 0.03, 2.1, 0.12)
    b.cbox("metal", -0.09, 2.1, 0.09, 2.15, 0.22)
    b.box("paint", -0.06, 1.92, 0.1, 0.06, 2.1, 0.2, skip=("top",))
    b.mound(-0.09, 0.09, 2.15, 0.02, 0.22, 0.07, 3)


def meter(b):
    b.cbox("zinc", -0.22, 1.0, 0.22, 1.55, 0.14, 0.015)
    b.box("metal", -0.02, 1.2, 0.14, 0.02, 1.3, 0.155)
    for x, top in ((-0.13, 2.8), (0.09, 2.8)):
        cylinder(b, "metal", (x, 1.55, 0.04), (x, top, 0.04), 0.022, 5)
    points = [(0.22, 1.35), (0.55, 1.12), (0.95, 1.06), (1.3, 1.2), (1.55, 1.52)]
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        cylinder(b, "metal", (x0, y0, 0.035), (x1, y1, 0.035), 0.012, 4)
    b.mound(-0.24, 0.24, 1.55, 0.0, 0.18, 0.08, 4)


def win_box(b):
    b.frame(0, 1.52, 1.4, 1.3, jamb=0.13, depth=0.19, mullions=(0.0,), snow=False)
    b.box("darkwood", -0.82, 0.52, 0.17, 0.82, 0.74, 0.42, skip=())
    for x in (-0.6, 0.6):
        b.bar("metal", (x, 0.34, 0.02), (x, 0.52, 0.02), 0.03, 0.2)
    b.mound(-0.85, 0.85, 0.73, 0.15, 0.45, 0.14, 7)


def win_half(b):
    b.frame(0, 1.5, 1.06, 1.24, jamb=0.115, depth=0.24, mullions=(0.0,), transom=0.31)
    shutter_leaf(b, -1.2, -0.68, 0.02)
    shutter_leaf(b, 0.0, 0.53, 0.14)
    b.box("metal", 0.66 - 0.02, 1.0, 0.0, 0.66 + 0.02, 1.06, 0.1)


def shutter_leaf(b, x0, x1, z):
    for x in (x0, x1 - 0.06):
        b.box("shutter", x, 0.86, z, x + 0.06, 2.14, z + 0.07, skip=())
    for y in (0.86, 1.47, 2.08):
        b.box("shutter", x0 + 0.06, y, z, x1 - 0.06, y + 0.06, z + 0.065)
    for k in range(10):
        y = 0.93 + k * 0.115 + (0.06 if k >= 5 else 0)
        b.poly("shutter", [(x0 + 0.06, y, z + 0.065), (x1 - 0.06, y, z + 0.065), (x1 - 0.06, y + 0.095, z + 0.015), (x0 + 0.06, y + 0.095, z + 0.015)], Y + Z)
    b.mound(x0, x1, 2.14, z, z + 0.11, 0.05, 4)


def balcony_door(b, x=0.0, w=1.55):
    b.frame(x, 1.17, w, 2.1, jamb=0.09, depth=0.12, mullions=(0.0,), sill=False, snow=False)
    b.box("frame", x - w / 2 - 0.09, 0.0, 0.0, x + w / 2 + 0.09, 0.12, 0.1)


def deck(b, half=1.45, depth=1.08, mat="concrete"):
    plan = [(-half, 0.0), (half, 0.0), (half, depth - 0.18), (half - 0.18, depth), (-half + 0.18, depth), (-half, depth - 0.18)]
    under = [(x * 0.93, z * 0.78) for x, z in plan]
    b.prism(mat, plan, -0.2, 0.02, taper=under)
    for x in (-half * 0.62, half * 0.62):
        b.box("frame", x - 0.07, -0.29, 0.0, x + 0.07, -0.19, depth * 0.72, skip=("back", "top"))


def french_slats(b):
    balcony_door(b)
    recess(b, 1.45)
    deck(b, mat="darkwood")
    for x in (-1.42, -0.48, 0.48, 1.42):
        b.cbox("frame", x - 0.045, 0.02, x + 0.045, 1.08, 1.1, 0.012, z0=1.01)
    slat_rail(b, -1.4, 1.4, 0.12, 0.99, 1.05)
    b.cbox("frame", -1.47, 1.04, 1.47, 1.12, 1.12, z0=0.99)
    for x in (-1.42, 1.42):
        side_rail(b, x, 0.04, 1.0)
        b.box("frame", x - 0.05, 1.04, 0.0, x + 0.05, 1.11, 1.0)
    b.mound(-1.36, 1.36, 0.02, 0.22, 0.96, 0.14, 7)
    b.mound(-1.45, 1.45, 1.12, 0.98, 1.13, 0.085, 7)


def french_lattice(b):
    balcony_door(b)
    recess(b, 1.42)
    deck(b, mat="darkwood")
    for x in (-1.42, -0.71, 0.0, 0.71, 1.42):
        b.box("render", x - 0.04, 0.02, 1.02, x + 0.04, 1.04, 1.09)
    for k in range(4):
        x0 = -1.42 + 0.71 * k
        for a, c in (((x0, 0.1), (x0 + 0.71, 0.96)), ((x0, 0.96), (x0 + 0.71, 0.1)), ((x0 + 0.355, 0.1), (x0 + 0.71, 0.53)), ((x0, 0.53), (x0 + 0.355, 0.96))):
            b.bar("timber", (a[0], a[1], 1.035), (c[0], c[1], 1.035), 0.055, 0.03)
    for y in (0.08, 1.02):
        b.cbox("frame", -1.47, y, 1.47, y + 0.075, 1.12, z0=1.0)
    for x in (-1.42, 1.42):
        side_rail(b, x, 0.04, 1.0, "timber")
        b.box("frame", x - 0.05, 1.03, 0.0, x + 0.05, 1.1, 1.0)
    b.mound(-1.36, 1.36, 0.02, 0.22, 0.95, 0.13, 6)
    b.mound(-1.45, 1.45, 1.1, 0.98, 1.13, 0.085, 6)


def french_solid(b):
    balcony_door(b)
    recess(b, 1.42)
    outer = [(-1.45, 0.0), (1.45, 0.0), (1.45, 0.66), (1.0, 1.06), (-1.0, 1.06), (-1.45, 0.66)]
    b.prism("concrete", outer, -0.22, 0.0, top=True, taper=[(x * 0.82, z * 0.6) for x, z in outer])
    wall = [(1.45, 0.02), (1.45, 0.66), (1.0, 1.06), (-1.0, 1.06), (-1.45, 0.66), (-1.45, 0.02)]
    for a, c in zip(wall, wall[1:]):
        along = Vector((c[0] - a[0], 0, c[1] - a[1])).normalized()
        out = Vector((-along.z, 0, along.x))
        if out.dot(Vector((a[0] + c[0], 0, a[1] + c[1] - 0.4))) < 0:
            out = -out
        t = out * 0.09
        q = [Vector((a[0], 0.0, a[1])), Vector((c[0], 0.0, c[1])), Vector((c[0], 1.0, c[1])), Vector((a[0], 1.0, a[1]))]
        b.poly("shingle", [p + out * 0.02 for p in q], out)
        b.poly("shingle", [p - t for p in q], -out)
        lip = [q[3] + out * 0.06, q[2] + out * 0.06, q[2] - t * 1.2, q[3] - t * 1.2]
        cap = [p + Vector((0, 0.08, 0)) for p in lip]
        b.poly("darkwood", cap, Y)
        b.poly("darkwood", [lip[0], lip[1], cap[1], cap[0]], out)
        b.poly("darkwood", [lip[0], lip[1], q[2], q[3]], -Y)
        for level in (0.34, 0.67):
            p0, p1 = Vector((a[0], level, a[1])) + out * 0.02, Vector((c[0], level, c[1])) + out * 0.02
            strip = [p0, p1, p1 + out * 0.025 + Vector((0, 0.035, 0)), p0 + out * 0.025 + Vector((0, 0.035, 0))]
            b.poly("darkwood", strip, out - Y)
    path = wall[1:-1]
    for x, z in path:
        b.box("darkwood", x - 0.035, 0.0, z - 0.035, x + 0.035, 1.07, z + 0.035)
    stations = [Vector((a[0] + (c[0] - a[0]) * k / 3, 1.08, a[1] + (c[1] - a[1]) * k / 3 - 0.04)) for a, c in zip(path, path[1:]) for k in range(3)]
    stations.append(Vector((path[-1][0], 1.08, path[-1][1] - 0.04)))
    back = Vector((0, 0, -0.12))
    crest = [p + back * 0.4 + Vector((0, 0.11 + 0.03 * b.rng.random(), 0)) for p in stations]
    for i in range(len(stations) - 1):
        p0, p1, top0, top1 = stations[i], stations[i + 1], crest[i], crest[i + 1]
        front0, front1 = p0 + Vector((0, 0.05, 0.09)), p1 + Vector((0, 0.05, 0.09))
        b.poly("snow", [front0, front1, top1, top0], Y + Z)
        b.poly("snow", [top0, top1, p1 + back, p0 + back], Y - Z)
        b.poly("snow", [p0 + Vector((0, 0, 0.08)), p1 + Vector((0, 0, 0.08)), front1, front0], Z)
    b.mound(-1.25, 1.25, 0.0, 0.2, 0.86, 0.13, 6)


def french_halfround(b):
    balcony_door(b)
    recess(b, 1.42)
    n = 12
    arc = [(1.42 * math.cos(math.pi * i / n), 1.2 * math.sin(math.pi * i / n)) for i in range(n + 1)]
    small = [(x * 0.52, z * 0.5) for x, z in arc]
    b.prism("concrete", arc, -0.13, 0.03, bottom=False)
    b.prism("concrete", arc, -0.46, -0.13, top=False, taper=small)
    rail = [(x * 0.965, z * 0.96) for x, z in arc]
    crest = [0.09 + 0.035 * b.rng.random() for _ in range(n + 1)]
    for i in range(n):
        a, c = rail[i], rail[i + 1]
        out = Vector(((a[0] + c[0]) / 2 / 1.42**2, 0, (a[1] + c[1]) / 2 / 1.2**2)).normalized()
        for k in range(2):
            t0, t1 = (k + 0.14) / 2, (k + 0.86) / 2
            p = Vector((a[0] + (c[0] - a[0]) * t0, 0.1, a[1] + (c[1] - a[1]) * t0))
            q = Vector((a[0] + (c[0] - a[0]) * t1, 0.1, a[1] + (c[1] - a[1]) * t1))
            up = Vector((0, 0.88, 0))
            b.poly("silver", [p + out * 0.02, q + out * 0.02, q + up + out * 0.02, p + up + out * 0.02], out)
            b.poly("silver", [p - out * 0.01, q - out * 0.01, q + up - out * 0.01, p + up - out * 0.01], -out)
        for y, h, mat in ((1.02, 0.07, "frame"), (0.06, 0.05, "frame")):
            top = [Vector((a[0], y + h, a[1])), Vector((c[0], y + h, c[1]))]
            low = [Vector((a[0], y, a[1])), Vector((c[0], y, c[1]))]
            b.poly(mat, [low[0] + out * 0.05, low[1] + out * 0.05, top[1] + out * 0.05, top[0] + out * 0.05], out)
            b.poly(mat, [top[0] + out * 0.05, top[1] + out * 0.05, top[1] - out * 0.04, top[0] - out * 0.04], Y)
        base = Vector((0, 1.09, 0))
        ends = []
        for j, (x, z) in ((i, a), (i + 1, c)):
            radial = Vector((x / 1.42**2, 0, z / 1.2**2)).normalized()
            foot = Vector((x, 0, z))
            ends.append((foot + base + radial * 0.08, foot + base + Vector((0, crest[j], 0)), foot + base - radial * 0.09))
        for k, facing in ((0, Y + out), (1, Y - out)):
            b.poly("snow", [ends[0][k], ends[1][k], ends[1][k + 1], ends[0][k + 1]], facing)
    for i in (0, 3, 6, 9, 12):
        x, z = rail[i]
        b.box("metal", x - 0.03, 0.0, max(z - 0.03, 0), x + 0.03, 1.05, z + 0.03)
    heights = [0.11 + 0.03 * b.rng.random() for _ in range(n + 1)]
    crown = [(x * 0.55, z * 0.55) for x, z in arc]
    edge = [(x * 0.88, z * 0.86) for x, z in arc]
    for i in range(n):
        p, q = edge[i], edge[i + 1]
        u, v = crown[i], crown[i + 1]
        b.poly("snow", [(p[0], 0.03, p[1]), (q[0], 0.03, q[1]), (v[0], heights[i + 1] + 0.03, v[1]), (u[0], heights[i] + 0.03, u[1])], Y)
        b.poly("snow", [(u[0], heights[i] + 0.03, u[1]), (v[0], heights[i + 1] + 0.03, v[1]), (0, 0.14, 0.02)], Y)


def french_box(b):
    balcony_door(b, -0.5, 1.15)
    b.prism("darkwood", [(-1.5, 0.0), (0.72, 0.0), (0.72, 1.0), (-1.5, 1.0)], -0.24, -0.04)
    for k in range(5):
        y = -0.02 + k * 0.215
        mat = "timber" if k % 3 != 2 else "darkwood"
        b.cbox(mat, -1.52, y, 0.74, y + 0.195, 1.05 + 0.012 * (k % 2), 0.015, z0=0.97)
        b.box(mat, -1.52, y, 0.0, -1.45, y + 0.195, 0.97)
        b.box(mat, 0.67, y, 0.0, 0.74, y + 0.195, 0.97)
    for x in (-1.52, -0.42, 0.66):
        b.cbox("frame", x, -0.06, x + 0.09, 1.12, 1.09, 0.012, z0=1.0)
    b.cbox("frame", -1.56, 1.06, 0.78, 1.13, 1.1, z0=0.94)
    b.mound(-1.52, 0.74, 1.13, 0.92, 1.11, 0.12, 7)
    b.mound(-1.4, 0.6, -0.04, 0.2, 0.9, 0.14, 5)
    for k in range(6):
        x = 0.9 + k * 0.105
        b.box("darkwood", x, -0.24, 0.0, x + 0.085, 2.42, 0.07 + 0.015 * (k % 2))


def win(b):
    b.frame(0, 1.52, 1.4, 1.3, jamb=0.13, depth=0.19, mullions=(0.0,))
    for s in (-1, 1):
        b.box("timber", s * 0.83 - 0.035, 0.76, 0.0, s * 0.83 + 0.035, 2.3, 0.07)


def win_pair(b):
    for x in (-0.56, 0.56):
        b.frame(x, 1.5, 0.78, 1.45, jamb=0.085, depth=0.17, transom=0.34)
    b.cbox("timber", -0.09, 0.7, 0.09, 2.3, 0.12, 0.015)


def win_shutter(b):
    b.frame(0, 1.5, 1.06, 1.24, jamb=0.115, depth=0.235, mullions=(0.0,))
    for s in (-1, 1):
        x0, x1 = sorted((s * 0.68, s * 1.2))
        for x in (x0, x1 - 0.06):
            b.box("shutter", x, 0.86, 0.02, x + 0.06, 2.14, 0.09)
        for y in (0.86, 1.47, 2.08):
            b.box("shutter", x0 + 0.06, y, 0.02, x1 - 0.06, y + 0.06, 0.085)
        for k in range(10):
            y = 0.93 + k * 0.115 + (0.06 if k >= 5 else 0)
            b.poly("shutter", [(x0 + 0.06, y, 0.085), (x1 - 0.06, y, 0.085), (x1 - 0.06, y + 0.095, 0.035), (x0 + 0.06, y + 0.095, 0.035)], Y + Z)
        b.box("metal", s * 0.66 - 0.02, 1.0, 0.0, s * 0.66 + 0.02, 1.06, 0.1)
        b.box("metal", s * 0.66 - 0.02, 1.94, 0.0, s * 0.66 + 0.02, 2.0, 0.1)


def win_small(b):
    b.frame(0, 1.65, 0.66, 0.66, jamb=0.11, depth=0.17, mullions=(0.0,))
    b.box("frame", -0.46, 2.11, 0.0, 0.46, 2.15, 0.22)


def win_round(b):
    b.ring("timber", 0, 1.55, 0.44, 0.6, 0.0, 0.17, 18)
    b.ring("frame", 0, 1.55, 0.405, 0.455, 0.0, 0.1, 18)
    b.box(SASH, -0.022, 1.11, 0.035, 0.022, 1.99, 0.066)
    b.box(SASH, -0.44, 1.528, 0.035, 0.44, 1.572, 0.062)
    b.ring("snow", 0, 1.56, 0.6, 0.69, 0.02, 0.2, 6, math.radians(45), math.radians(90))


def win_arch(b):
    b.frame(0, 1.2, 1.2, 1.0, jamb=0.11, depth=0.18, mullions=(0.0,), lintel=False)
    b.ring("frame", 0, 1.7, 0.59, 0.73, 0.0, 0.18, 12, 0.0, math.pi)
    b.ring(SASH, 0, 1.7, 0.545, 0.6, 0.0, 0.07, 12, 0.0, math.pi)
    b.box(SASH, -0.022, 1.7, 0.035, 0.022, 2.28, 0.066)
    b.box(SASH, -0.56, 1.677, 0.035, 0.56, 1.722, 0.062)


def win_strip(b):
    b.frame(0, 1.62, 2.86, 0.95, jamb=0.1, depth=0.16, mullions=(-0.96, -0.32, 0.32, 0.96), snow=False)
    b.mound(-1.55, 1.55, 1.15, 0.07, 0.24, 0.08, 9)
    b.box("darkwood", -1.6, 2.2, 0.0, 1.6, 2.32, 0.12)


def oriel(b):
    plan = [(-1.17, 0.0), (1.17, 0.0), (0.76, 0.34), (-0.76, 0.34)]
    under = [(-1.0, 0.0), (1.0, 0.0), (0.6, 0.08), (-0.6, 0.08)]
    b.prism("shingle", plan, 0.3, 0.8, bottom=True, taper=under)
    b.prism("shingle", plan, 2.2, 2.46, top=False)
    lip = [(x * 1.09, z * 1.12) for x, z in plan]
    b.prism("darkwood", lip, 0.76, 0.84)
    b.prism("darkwood", lip, 2.17, 2.24)
    for x, z in ((-1.14, 0.015), (-0.75, 0.325), (0.75, 0.325), (1.14, 0.015)):
        b.box("frame", x - 0.05, 0.84, z - 0.02 if z > 0.1 else 0.0, x + 0.05, 2.17, z + 0.045)
    b.box(SASH, -0.022, 0.84, 0.375, 0.022, 2.17, 0.395)
    b.box(SASH, -0.7, 1.82, 0.37, 0.7, 1.86, 0.39)
    for s in (-1, 1):
        c, n = Vector((s * 0.957, 0, 0.178)), Vector((s * math.sin(SIDE_YAW), 0, math.cos(SIDE_YAW)))
        t = Vector((math.cos(SIDE_YAW), 0, -s * math.sin(SIDE_YAW)))
        for y in (0.84, 2.13):
            p = [c - t * 0.25 + Vector((0, y, 0)), c + t * 0.25 + Vector((0, y, 0))]
            b.poly("frame", [p[0] + n * 0.04, p[1] + n * 0.04, p[1] + n * 0.04 + Vector((0, 0.05, 0)), p[0] + n * 0.04 + Vector((0, 0.05, 0))], n)
    crown = [(x * 1.12, z * 1.18) for x, z in plan]
    shoulder = [(x * 0.98, z * 0.98) for x, z in plan]
    peak = [(-0.72, 0.0), (0.72, 0.0), (0.4, 0.06), (-0.4, 0.06)]
    b.prism("snow", crown, 2.46, 2.56, top=False)
    b.prism("snow", shoulder, 2.56, 2.66, top=False, bottom=False, taper=crown)
    b.prism("snow", peak, 2.66, 2.73, bottom=False, taper=shoulder)
    for k in range(6):
        x = -0.6 + k * 0.24
        b.box("darkwood", x - 0.02, 0.32, 0.34, x + 0.02, 0.78, 0.365, skip=("back", "bottom"))


def stair_glass(b):
    for x in (-0.86, 0.86):
        b.cbox("render", x - 0.075, 0.0, x + 0.075, 2.8, 0.19, 0.03)
    b.cbox("render", -0.79, -0.005, 0.79, 0.12, 0.15, 0.02)
    b.cbox("render", -0.79, 2.68, 0.79, 2.805, 0.15, 0.02)
    for x in (-0.27, 0.27):
        b.box("metal", x - 0.02, 0.12, 0.045, x + 0.02, 2.68, 0.085)
    b.box("metal", -0.79, 1.38, 0.045, 0.79, 1.43, 0.08)
    for x in (-0.97, 0.97):
        b.box("timber", x - 0.04, 0.0, 0.0, x + 0.04, 2.8, 0.09)
    for y in (0.72, 2.04):
        b.box("metal", -0.79, y, 0.045, 0.79, y + 0.025, 0.07)
        for x in (-0.27, 0.27):
            b.box("metal", x - 0.045, y - 0.015, 0.07, x + 0.045, y + 0.04, 0.095)


def loggia(b):
    b.frame(0, 1.19, 2.35, 2.14, jamb=0.08, depth=0.1, mullions=(-0.39, 0.39), sill=False, snow=False)
    for x in (-1.52, 1.4):
        b.cbox("concrete", x, -0.14, x + 0.12, 2.74, 0.72, 0.03)
    b.prism("concrete", [(-1.4, 0.0), (1.4, 0.0), (1.4, 0.7), (-1.4, 0.7)], -0.14, 0.04)
    b.box("timber", -1.4, 2.58, 0.0, 1.4, 2.72, 0.66)
    for k in range(3):
        y = 0.28 + k * 0.29
        b.cbox("darkwood", -1.4, y, 1.4, y + 0.17, 0.69, 0.015, z0=0.62)
    b.cbox("frame", -1.42, 1.08, 1.42, 1.15, 0.72, z0=0.58)
    b.mound(-1.38, 1.38, 1.15, 0.58, 0.74, 0.09, 8)
    b.mound(-1.35, 1.35, 0.04, 0.16, 0.56, 0.12, 6)


def gallery(b):
    b.frame(-0.62, 1.15, 1.05, 2.05, jamb=0.08, depth=0.11, transom=0.5, sill=False, snow=False)
    b.frame(0.8, 1.5, 0.75, 1.1, jamb=0.09, depth=0.14, mullions=(0.0,))
    b.box("timber", -1.6, -0.14, 0.0, 1.6, 0.02, 1.12)
    for k in range(5):
        x = -1.4 + k * 0.7
        b.box("darkwood", x - 0.06, -0.25, 0.0, x + 0.06, -0.14, 1.18)
    for x in (-1.55, 0.0, 1.55):
        b.cbox("darkwood", x - 0.06, 0.02, x + 0.06, 2.74, 1.12, 0.02, z0=1.0)
    b.cbox("darkwood", -1.62, 2.6, 1.62, 2.76, 1.14, z0=0.98)
    for x in (-1.55, 1.55):
        for s in (-1, 1):
            if abs(x + s * 0.3) < 1.6:
                b.bar("darkwood", (x, 2.25, 1.05), (x + s * 0.32, 2.62, 1.05), 0.08, 0.05)
    for k in range(17):
        x = -1.43 + k * 0.179
        if abs(x) < 0.08:
            continue
        b.box("timber", x - 0.065, 0.14, 1.05, x + 0.065, 0.92, 1.08, skip=("back", "top", "bottom"))
    b.cbox("darkwood", -1.6, 0.92, 1.6, 1.02, 1.14, z0=1.0)
    b.mound(-1.5, 1.5, 1.02, 1.0, 1.16, 0.09, 8)
    b.mound(-1.45, 1.45, 0.02, 0.2, 0.96, 0.12, 6)


def awning(b, half, y0, y1, depth, stripes=1):
    n = 10
    step = 2 * half / n
    for i in range(n):
        x0, x1 = -half + i * step, -half + (i + 1) * step
        mat = "awning" if stripes == 1 or i % 2 == 0 else "render"
        b.poly(mat, [(x0, y1, 0.02), (x1, y1, 0.02), (x1, y0, depth), (x0, y0, depth)], Y + Z)
        b.poly(mat, [(x0, y1 - 0.05, 0.02), (x1, y1 - 0.05, 0.02), (x1, y0 - 0.04, depth), (x0, y0 - 0.04, depth)], -Y)
        b.poly(mat, [(x0, y0, depth), (x1, y0, depth), (x1, y0 - 0.12, depth), ((x0 + x1) / 2, y0 - 0.19, depth), (x0, y0 - 0.12, depth)], Z)
    for x in (-half, half):
        b.bar("metal", (x, y0 - 0.55, 0.0), (x, y0 - 0.5, 0.0), 0.05, 0.05)
        b.poly("metal", [(x, y0 - 0.5, 0.02), (x, y0 - 0.06, depth - 0.05), (x, y0 - 0.11, depth - 0.05), (x, y0 - 0.56, 0.02)], X if x > 0 else -X)


def awning_snow(b, half, y0, y1, depth):
    mid = (y0 + y1) / 2
    n = 8
    prev = None
    for i in range(n + 1):
        x = -half + 2 * half * i / n
        h = (0.06 if i in (0, n) else 0.13 + 0.04 * b.rng.random())
        cur = [(x, y1, 0.02), (x, mid + h, depth * 0.45), (x, y0 + h * 0.75, depth * 0.85), (x, y0 + 0.01, depth - 0.02)]
        if prev:
            for k in range(3):
                b.poly("snow", [prev[k], cur[k], cur[k + 1], prev[k + 1]], Y + Z * 0.3)
        prev = cur


def shopfront(b):
    b.frame(0, 1.3, 2.72, 1.95, mat="darkwood", jamb=0.11, depth=0.14, mullions=(-0.46, 0.46), transom=0.55, sill=False, lintel=False, snow=False)
    b.cbox("concrete", -1.49, -0.3, 1.49, 0.33, 0.19, 0.03)
    b.cbox("darkwood", -1.55, 2.28, 1.55, 2.42, 0.2)
    awning(b, 1.5, 2.38, 2.74, 0.95)
    awning_snow(b, 1.5, 2.38, 2.74, 0.95)
    b.cbox("frame", -1.3, 2.76, 1.3, 3.0, 0.12)
    b.box("yellow", -1.18, 2.8, 0.12, 1.18, 2.96, 0.135)


def canopy(b, half, y, depth):
    b.poly("darkwood", [(-half, y + 0.34, 0.0), (half, y + 0.34, 0.0), (half, y, depth), (-half, y, depth)], Y + Z)
    b.poly("timber", [(-half, y + 0.26, 0.0), (half, y + 0.26, 0.0), (half, y - 0.09, depth), (-half, y - 0.09, depth)], -Y)
    b.poly("darkwood", [(-half, y, depth), (half, y, depth), (half, y - 0.09, depth), (-half, y - 0.09, depth)], Z)
    for s in (-half, half):
        b.poly("darkwood", [(s, y + 0.34, 0.0), (s, y, depth), (s, y - 0.09, depth), (s, y + 0.26, 0.0)], X if s > 0 else -X)
    prev = None
    n = 8
    for i in range(n + 1):
        x = -half + 2 * half * i / n
        h = 0.1 if i in (0, n) else 0.24 + 0.05 * b.rng.random()
        cur = [(x, y + 0.34, 0.01), (x, y + 0.2 + h, depth * 0.4), (x, y + h * 0.9, depth * 0.82), (x, y + 0.03, depth + 0.05), (x, y - 0.02, depth + 0.01)]
        if prev:
            for k in range(4):
                b.poly("snow", [prev[k], cur[k], cur[k + 1], prev[k + 1]], Y + Z * (0.2 + k * 0.4))
        else:
            b.poly("snow", cur, -X)
        prev = cur
    b.poly("snow", prev, X)


def entrance(b):
    b.cbox("timber", -0.62, 0.0, 0.34, 2.3, 0.07, 0.02)
    for k in range(9):
        b.box("darkwood", -0.56, 0.18 + k * 0.23, 0.07, 0.28, 0.2 + k * 0.23, 0.082)
    b.box("metal", 0.14, 1.0, 0.07, 0.2, 1.45, 0.13)
    b.frame(0.66, 1.4, 0.5, 1.6, mat="darkwood", jamb=0.07, depth=0.13, sill=False, snow=False)
    b.cbox("darkwood", -0.76, 2.3, 1.0, 2.46, 0.17)
    for x in (-0.76, 0.93):
        b.cbox("darkwood", x, 0.0, x + 0.14, 2.3, 0.16, 0.02)
    canopy(b, 1.15, 2.52, 1.1)
    for x in (-1.08, 1.0):
        b.cbox("frame", x, -0.3, x + 0.1, 2.5, 1.05, 0.015, z0=0.95)
    b.cbox("concrete", -1.0, -0.35, 1.0, 0.04, 0.8, 0.03)


def bakery(b):
    b.cbox("yellow", 0.52, 0.0, 1.34, 2.3, 0.09, 0.02)
    for x in (0.6, 1.2):
        b.box("yellow", x, 0.18, 0.09, x + 0.06, 1.2, 0.105)
    b.ring("frame", 0.93, 1.72, 0.2, 0.28, 0.06, 0.13, 16)
    b.box("metal", 0.63, 1.02, 0.09, 0.68, 1.22, 0.15)
    for x in (0.4, 1.34):
        b.cbox("darkwood", x, 0.0, x + 0.12, 2.36, 0.18, 0.025)
    b.frame(-0.6, 1.38, 1.7, 1.75, mat="yellow", jamb=0.09, depth=0.14, mullions=(-0.29, 0.29), transom=0.42, sill=False, lintel=False, snow=False)
    b.cbox("yellow", -1.54, 2.25, 0.34, 2.36, 0.17)
    b.cbox("concrete", -1.54, -0.3, 0.34, 0.5, 0.19, 0.03)
    b.cbox("darkwood", -1.56, 0.46, 0.36, 0.53, 0.27)
    b.mound(-1.5, 0.3, 0.53, 0.19, 0.29, 0.07, 6)
    awning(b, 1.56, 2.4, 2.82, 1.08, stripes=2)
    awning_snow(b, 1.56, 2.4, 2.82, 1.08)
    b.cbox("frame", -0.85, 2.86, 0.85, 3.08, 0.12)
    loaf = [(0.4 * math.cos(math.pi * i / 8), 2.915 + 0.125 * math.sin(math.pi * i / 8), 0.135) for i in range(9)]
    b.poly("yellow", loaf, Z)
    for x in (-0.17, 0.0, 0.17):
        b.bar("frame", (x - 0.035, 2.95, 0.136), (x + 0.035, 3.02, 0.136), 0.028, 0.006)


def garage(b):
    b.frame(0, 1.1, 2.55, 2.2, mat="concrete", jamb=0.12, depth=0.14, sill=False, snow=False)
    for k in range(14):
        mat = b.rng.choice(("timber", "darkwood", "silver", "darkwood"))
        b.cbox(mat, -1.25, k * 0.155, 1.25, k * 0.155 + 0.147, 0.085, 0.007)
    b.box("metal", -0.12, 0.95, 0.085, 0.12, 1.02, 0.13)


def dormer(b):
    for s in (-1, 1):
        x = s * 0.68
        b.poly("shingle", [(x, 0.62, -0.1), (x, 0.62, 0.06), (x, 2.12, 0.06), (x, 2.12, -0.9)], X * s)
    b.poly("shingle", [(-0.68, 0.62, -0.1), (0.68, 0.62, -0.1), (0.68, 0.62, 0.06), (-0.68, 0.62, 0.06)], -Y)
    b.frame(0, 1.45, 1.05, 1.0, mat="darkwood", jamb=0.13, depth=0.16, mullions=(0.0,), snow=False)
    b.box("shingle", -0.68, 0.62, -0.1, 0.68, 0.85, 0.06)
    b.box("shingle", -0.68, 2.0, -0.2, 0.68, 2.12, 0.05)
    b.cbox("darkwood", -0.8, 2.1, 0.8, 2.2, 0.28, z0=-0.95)
    b.mound(-0.8, 0.8, 2.2, -0.95, 0.27, 0.22, 7)
    b.mound(-0.66, 0.66, 0.95, 0.09, 0.23, 0.07, 5)


def blind_louvre(b):
    b.frame(0, 1.55, 0.9, 0.75, jamb=0.06, depth=0.09, sill=False, snow=False)
    for x in (-0.16, 0.16):
        b.box("metal", x - 0.015, 1.18, 0.07, x + 0.015, 1.93, 0.095)
    for k in range(9):
        y = 1.2 + k * 0.078
        b.poly("shutter", [(-0.45, y, 0.075), (0.45, y, 0.075), (0.45, y + 0.065, 0.02), (-0.45, y + 0.065, 0.02)], Y + Z)
        b.poly("shutter", [(-0.45, y, 0.075), (0.45, y, 0.075), (0.45, y - 0.012, 0.065), (-0.45, y - 0.012, 0.065)], -Y)
    b.cbox("metal", -0.56, 1.98, 0.56, 2.04, 0.12)


def blind_fins(b):
    for x in (-1.1, -0.4, 0.4, 1.1):
        b.cbox("timber", x - 0.07, 0.04, x + 0.07, 2.76, 0.17, 0.03)
    for y in (0.0, 1.36, 2.72):
        b.cbox("darkwood", -1.2, y, 1.2, y + 0.08, 0.1)
    for x in (-0.75, 0.0, 0.75):
        b.cbox("darkwood", x - 0.03, 0.08, x + 0.03, 2.72, 0.07)


def downpipe(b):
    def tube(r, y0, y1, n, mat):
        for i in range(n):
            a0, a1 = 2 * math.pi * i / n, 2 * math.pi * (i + 1) / n
            p = [(r * math.cos(a), 0.13 + r * math.sin(a)) for a in (a0, a1)]
            out = Vector((math.cos((a0 + a1) / 2), 0, math.sin((a0 + a1) / 2)))
            b.poly(mat, [(p[0][0], y0, p[0][1]), (p[1][0], y0, p[1][1]), (p[1][0], y1, p[1][1]), (p[0][0], y1, p[0][1])], out)

    tube(0.055, 0.0, 2.8, 10, "metal")
    for y in (0.25, 1.4, 2.55):
        tube(0.072, y, y + 0.07, 12, "metal")
        b.box("metal", -0.02, y + 0.01, 0.0, 0.02, y + 0.05, 0.08)
    b.mound(-0.1, 0.1, 2.62, 0.06, 0.2, 0.07, 3)


def chimney(b):
    b.box("shingle", -0.55, 0.0, -0.4, 0.55, 1.75, 0.4, skip=("bottom", "top"))
    for y in (0.55, 1.15):
        b.box("darkwood", -0.57, y, -0.42, 0.57, y + 0.06, 0.42, skip=("bottom",))
    b.box("darkwood", -0.68, 1.75, -0.52, 0.68, 1.87, 0.52, skip=())
    for x in (-0.28, 0.28):
        b.ring("metal", x, 2.02, 0.001, 0.1, -0.1, 0.1, 8)
        b.box("metal", x - 0.07, 1.87, -0.07, x + 0.07, 2.0, 0.07, skip=("bottom",))
    for x in (-0.58, 0.5):
        for z in (-0.42, 0.34):
            b.box("metal", x, 1.87, z, x + 0.08, 2.14, z + 0.08, skip=("bottom",))
    b.box("metal", -0.7, 2.14, -0.54, 0.7, 2.2, 0.54, skip=())
    plan = [(-0.72, -0.56), (0.72, -0.56), (0.72, 0.56), (-0.72, 0.56)]
    top = [(x * 0.45, z * 0.45) for x, z in plan]
    b.prism("snow", top, 2.2, 2.46, bottom=False, open_back=False, taper=plan)


LOD0 = {f.__name__: f for f in (balc_plank, balc_dark, balc_slat, balc_angled, prop_skis, prop_chairs, prop_towel, rail_snow_a, rail_snow_b, rail_snow_c, prop_planter,
                                prop_logs, prop_dish, rafters, icicles, icicles_b, vent, sconce, meter, win_box, win_half, win, win_pair, win_shutter, win_small, win_round, win_arch, win_strip, french_slats, french_lattice, french_solid,
                                french_halfround, french_box, oriel, stair_glass, loggia, gallery, shopfront, entrance, bakery, garage, dormer,
                                blind_louvre, blind_fins, downpipe, chimney)}


def flat_frame(b, x, y, w, h, mat, jamb, depth):
    x0, x1, y0, y1 = x - w / 2, x + w / 2, y - h / 2, y + h / 2
    for p0, p1 in (((x0 - jamb, y0), (x0, y1)), ((x1, y0), (x1 + jamb, y1)), ((x0 - jamb, y1), (x1 + jamb, y1 + jamb)), ((x0 - jamb, y0 - jamb), (x1 + jamb, y0))):
        b.poly(mat, [(p0[0], p0[1], depth), (p1[0], p0[1], depth), (p1[0], p1[1], depth), (p0[0], p1[1], depth)], Z)
    b.poly("snow", [(x0 - jamb, y0, 0.02), (x1 + jamb, y0, 0.02), (x1 + jamb, y0 + 0.02, depth + 0.05), (x0 - jamb, y0 + 0.02, depth + 0.05)], Y)


def lod1(b, name):
    spec = MODULES[name]
    openings = [(x, y, w, h) for x, y, z, w, h, yaw, _ in spec["panes"] if abs(yaw) < 0.1]
    if name.startswith("balc"):
        half, depth = 1.45, spec["depth"] - 0.08
        flat_frame(b, *openings[0], "frame", 0.09, 0.1)
        recess(b, half)
        slab = {"balc_plank": "soffit", "balc_dark": "darkwood", "balc_slat": "soffit", "balc_angled": "timber"}[name]
        b.poly(slab, [(-half, -0.2, depth + 0.012), (half, -0.2, depth + 0.012), (half, 0.03, depth + 0.012), (-half, 0.03, depth + 0.012)], Z)
        b.poly(slab, [(-half, -0.44, 0.0), (half, -0.44, 0.0), (half, -0.2, depth), (-half, -0.2, depth)], -Y + Z)
        mat = {"balc_plank": "gold", "balc_dark": "timber", "balc_slat": "silver", "balc_angled": "gold"}[name]
        for a, c in (((-half, 0.0), (-half, depth)), ((-half, depth), (half, depth)), ((half, depth), (half, 0.0))):
            if a[1] == c[1]:
                for k in range(5):
                    y = 0.05 + 0.203 * k
                    b.poly(mat, [(-half, y, depth), (half, y, depth), (half, y + 0.16, depth), (-half, y + 0.16, depth)], Z)
                b.poly("frame", [(-half, 1.05, depth), (half, 1.05, depth), (half, 1.13, depth), (-half, 1.13, depth)], Z)
            else:
                board(b, mat, a, c, 0.0, 1.1, 0.02)
        b.poly("snow", [(-half, 0.16, 0.3), (half, 0.16, 0.3), (half, 0.16, depth - 0.1), (-half, 0.16, depth - 0.1)], Y)
        b.box("gold", -half, 0.02, 0.0, -half + 0.05, 2.62, depth - 0.45, skip=("back", "bottom", "top"))
    elif name.startswith("rail_snow"):
        for x0, x1, h in {"a": [(-1.45, 1.45, 0.2)], "b": [(-1.44, -0.35, 0.12), (0.9, 1.45, 0.15)], "c": [(0.1, 1.42, 0.09)]}[name[-1]]:
            b.box("snow", x0, -0.02, -0.09, x1, h * 0.85, 0.09)
    elif name == "rafters":
        b.poly("zinc", [(-1.6, -0.04, 0.6), (1.6, -0.04, 0.6), (1.6, 0.04, 0.6), (-1.6, 0.04, 0.6)], Z)
    elif name == "prop_logs":
        b.box("timber", 0.4, 0.02, 0.16, 1.33, 1.55, 0.61)
        b.box("snow", 0.46, 1.55, 0.16, 1.26, 1.65, 0.61)
    elif name.startswith(("prop_", "icicles", "vent", "sconce", "meter")):
        b.poly("metal", [(0, 0, 0.001), (0.001, 0, 0.001), (0, 0.001, 0.001)], Z)
    elif name.startswith("french"):
        x, y, w, h = openings[0]
        flat_frame(b, x, y, w, h, "frame", 0.09, 0.1)
        half, depth = 1.42, spec["depth"] - 0.08
        mat = {"french_slats": "silver", "french_lattice": "timber", "french_solid": "shingle", "french_halfround": "silver", "french_box": "timber"}[name]
        plan = [(-half, 0.0), (half, 0.0), (half, depth * 0.6), (half * 0.55, depth), (-half * 0.55, depth), (-half, depth * 0.6)]
        b.prism("concrete", plan, -0.2, 0.02, top=False, bottom=True)
        for a, c in zip(plan[1:], plan[2:] + plan[:1]):
            if abs(a[1]) < 1e-4 and abs(c[1]) < 1e-4:
                continue
            out = Vector((a[0] + c[0], 0, a[1] + c[1]))
            b.poly(mat, [(a[0], 0.08, a[1]), (c[0], 0.08, c[1]), (c[0], 1.08, c[1]), (a[0], 1.08, a[1])], out)
        b.poly("snow", [(x, 0.12, z * 0.96) for x, z in plan], Y)
    elif name == "oriel":
        plan = [(-1.17, 0.0), (1.17, 0.0), (0.76, 0.34), (-0.76, 0.34)]
        b.prism("shingle", plan, 0.35, 0.82, top=False)
        b.prism("shingle", plan, 2.2, 2.48, top=False, bottom=True)
        b.poly("snow", [(x, 2.5, z) for x, z in plan], Y)
        for x, z in ((-0.75, 0.34), (0.75, 0.34)):
            b.box("frame", x - 0.05, 0.82, z - 0.05, x + 0.05, 2.2, z + 0.02, skip=("back", "top", "bottom", "left", "right"))
    elif name == "chimney":
        b.box("shingle", -0.55, 0.0, -0.4, 0.55, 2.2, 0.4, skip=("bottom", "top"))
        b.box("snow", -0.7, 2.2, -0.54, 0.7, 2.4, 0.54, skip=("bottom",))
    elif name == "dormer":
        flat_frame(b, *openings[0], "darkwood", 0.12, 0.12)
        for s in (-1, 1):
            b.poly("shingle", [(s * 0.68, 0.62, -0.1), (s * 0.68, 0.62, 0.08), (s * 0.68, 2.12, 0.08), (s * 0.68, 2.12, -0.9)], X * s)
        b.box("snow", -0.8, 2.12, -0.95, 0.8, 2.35, 0.27)
    elif name == "downpipe":
        b.box("metal", -0.05, 0.0, 0.08, 0.05, 2.8, 0.18, skip=("top", "bottom", "back"))
    elif name == "blind_louvre":
        b.box("shutter", -0.5, 1.15, 0.0, 0.5, 1.95, 0.09)
    elif name == "blind_fins":
        for x in (-1.1, -0.4, 0.4, 1.1):
            b.box("timber", x - 0.07, 0.04, 0.0, x + 0.07, 2.76, 0.17, skip=("back", "top", "bottom"))
    elif name == "garage":
        b.box("darkwood", -1.3, 0.0, 0.0, 1.3, 2.25, 0.09)
    else:
        mat = {"win_round": "timber", "stair_glass": "render", "garage": "concrete", "bakery": "yellow", "shopfront": "darkwood"}.get(name, "frame")
        for x, y, w, h in openings[:2]:
            flat_frame(b, x, y, w, h, mat, 0.12, 0.14)
        if name in ("win_half", "win_shutter"):
            for side in (-1, 1):
                left, right = (0.0, 0.53) if name == "win_half" and side == 1 else sorted((side * 0.68, side * 1.2))
                b.box("shutter", left, 0.86, 0.02, right, 2.14, 0.145, skip=("top", "bottom", "back"))
            b.box("snow", -0.71, 0.77, 0.14, 0.71, 0.85, 0.31, skip=("left", "right", "bottom", "back"))
        if name in ("shopfront", "bakery"):
            b.poly("awning", [(-1.5, 2.76, 0.02), (1.5, 2.76, 0.02), (1.5, 2.4, 0.98), (-1.5, 2.4, 0.98)], Y)
            b.poly("snow", [(-1.45, 2.84, 0.02), (1.45, 2.84, 0.02), (1.45, 2.48, 0.9), (-1.45, 2.48, 0.9)], Y)
        if name == "entrance":
            b.box("snow", -1.15, 2.55, 0.0, 1.15, 2.82, 1.1)
            b.box("timber", -0.62, 0.0, 0.0, 0.34, 2.3, 0.07)
        if name == "loggia":
            for x in (-1.52, 1.4):
                b.box("concrete", x, -0.14, 0.0, x + 0.12, 2.74, 0.72, skip=("back", "bottom"))
            b.box("darkwood", -1.4, 0.3, 0.62, 1.4, 1.15, 0.69, skip=("back", "left", "right", "bottom"))
        if name == "gallery":
            b.box("timber", -1.6, -0.14, 0.0, 1.6, 0.02, 1.12, skip=("back",))
            b.box("timber", -1.55, 0.14, 1.05, 1.55, 1.02, 1.1, skip=("back", "left", "right"))
            b.box("darkwood", -1.62, 2.6, 0.98, 1.62, 2.76, 1.14, skip=("back", "left", "right"))


def bake_ao(faces):
    """Hemisphere occlusion per face corner against the module itself and the wall behind it."""
    verts, polys = [], []
    for _, pts, _ in faces + [("", [Vector((-4, -1, -0.004)), Vector((4, -1, -0.004)), Vector((4, 4, -0.004)), Vector((-4, 4, -0.004))], Z)]:
        polys.append(list(range(len(verts), len(verts) + len(pts))))
        verts.extend(pts)
    tree = BVHTree.FromPolygons(verts, polys)
    rng = random.Random(3)
    rays = []
    while len(rays) < 28:
        v = Vector((rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1)))
        if 0.05 < v.length <= 1:
            rays.append(v.normalized())
    out, seen = [], {}
    for _, pts, normal in faces:
        centre = sum(pts, Vector()) / len(pts)
        corner_values = []
        for p in pts:
            origin = p.lerp(centre, 0.06) + normal * 0.006
            key = (tuple(round(c, 3) for c in origin), tuple(round(c, 2) for c in normal))
            if key not in seen:
                hit = total = 0.0
                for ray in rays:
                    weight = ray.dot(normal)
                    direction = ray
                    if weight < 0:
                        weight, direction = -weight, ray - 2 * ray.dot(normal) * normal
                    total += weight
                    found = tree.ray_cast(origin, direction, 1.3)
                    if found[0] is not None:
                        hit += weight * (1 - found[3] / 1.3 * 0.5)
                seen[key] = 0.08 + 0.92 * max(0.0, 1 - hit / total) ** 1.25
            corner_values.append(seen[key])
        out.append(corner_values)
    return out


def to_blender(p):
    return (p.x, -p.z, p.y)


def make_object(name, faces, materials):
    verts, polys, shared = [], [], {}
    for mat, pts, _ in faces:
        ids = []
        for p in pts:
            key = tuple(round(c, 3) for c in p) if mat == "snow" else None
            if key is None or key not in shared:
                verts.append(to_blender(p))
                if key is not None:
                    shared[key] = len(verts) - 1
            ids.append(shared[key] if key is not None else len(verts) - 1)
        polys.append(ids)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], polys)
    used = sorted({m for m, _, _ in faces})
    for m in used:
        mesh.materials.append(materials[m])
    mesh.uv_layers.new(name="UVMap")
    mesh.color_attributes.new(name="Col", type="BYTE_COLOR", domain="CORNER")
    uv, colour = mesh.uv_layers["UVMap"], mesh.color_attributes["Col"]
    ao = bake_ao(faces)
    loop = 0
    for i, (mat, pts, n) in enumerate(faces):
        mesh.polygons[i].material_index = used.index(mat)
        mesh.polygons[i].use_smooth = mat == "snow"
        axis = max(range(3), key=lambda k: abs(n[k]))
        planar = [(p.x, p.z) if axis == 1 else (p.z, p.y) if axis == 0 else (p.x, p.y) for p in pts]
        width, height = (max(c) - min(c) for c in zip(*planar))
        if mat in GRAINED and height < 0.35 and width > 2 * height:
            planar = [(b, a) for a, b in planar]
        for k, (u, v) in enumerate(planar):
            uv.data[loop].uv = (u, 1 - v)
            v = ao[i][k]
            colour.data[loop].color_srgb = [(c * 12.92 if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055) for c in (v, v, v)] + [1.0]
            loop += 1
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return sum(len(p) - 2 for p in polys)


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    materials = {}
    for name, rgb in COLOURS.items():
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        bsdf = m.node_tree.nodes["Principled BSDF"]
        bsdf.inputs["Base Color"].default_value = (*rgb, 1)
        bsdf.inputs["Roughness"].default_value = ROUGHNESS.get(name, 0.8)
        materials[name] = m
    report = []
    for seed, name in enumerate(MODULES):
        high, low = Builder(seed), Builder(seed + 100)
        LOD0[name](high)
        lod1(low, name)
        t0 = make_object(f"{name}_lod0", high.faces, materials)
        t1 = make_object(f"{name}_lod1", low.faces, materials)
        report.append((name, t0, t1))
    for variant in (winter_room, closed, half_closed):
        for level in range(2):
            b = Builder(72 + level)
            variant(b, level)
            make_object(f"{variant.__name__}_lod{level}", b.faces, materials)
    gap = Builder(74)
    balcony(gap, "planks", "silver", missing=True)
    make_object("missing_lod0", gap.faces, materials)
    bpy.ops.export_scene.gltf(filepath=str(OUT), export_format="GLB", export_yup=True, export_vertex_color="ACTIVE",
                              export_all_vertex_colors=False, export_active_vertex_color_when_no_material=True, export_apply=False)
    for row in report:
        flag = "" if row[1] <= 1400 and row[2] < 60 else "  <-- outside budget"
        print(f"KIT {row[0]:18s} lod0 {row[1]:4d} lod1 {row[2]:3d}{flag}")
    print("KIT size", OUT.stat().st_size)


main()
