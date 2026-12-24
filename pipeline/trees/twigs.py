"""Model spruce and maple sprays and render the branch-card passes with Cycles.

blender --background --python twigs.py -- <out_dir> [tile ...] [--scale 0.25]

Writes <tile>_albedo.png (sRGB, straight alpha, without the snow), <tile>_normal.png (card tangent space)
and <tile>_ort.png (occlusion, translucency, snow) per tile.
"""

import math
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from layout import TILES

NEEDLE = np.array((0.052, 0.068, 0.030))
NEEDLE_NEW = np.array((0.098, 0.118, 0.045))
NEEDLE_DRY = np.array((0.105, 0.070, 0.030))
TWIG = np.array((0.085, 0.056, 0.036))
MAPLE_TWIG = np.array((0.090, 0.070, 0.058))
DEAD_TWIG = np.array((0.120, 0.105, 0.090))
SNOW = np.array((0.80, 0.84, 0.90))
NEEDLE_LENGTH = 0.017
NEEDLE_WIDTH = 0.0021
PADS = {"pad_a": "sprig_a", "pad_b": "sprig_b", "pad_c": "sprig_c"}


class Mesh:
    def __init__(self):
        self.verts, self.faces, self.col, self.tr = [], [], [], []
        self.count = 0

    def add(self, verts, faces, col, tr):
        n = len(verts)
        self.verts.append(verts)
        self.faces.extend((faces + self.count).tolist())
        self.col.append(np.broadcast_to(col, (n, 3)))
        self.tr.append(np.broadcast_to(tr, (n,)))
        self.count += n

    def build(self, name):
        return make_object(name, np.concatenate(self.verts), self.faces,
                           np.concatenate(self.col), np.concatenate(self.tr), 0.0)


def make_object(name, verts, faces, col, tr, snow):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts.tolist(), [], faces)
    set_attribute(mesh, "col", "FLOAT_VECTOR", "vector", col)
    set_attribute(mesh, "tr", "FLOAT", "value", tr)
    set_attribute(mesh, "snow", "FLOAT", "value", np.full(len(verts), snow))
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def set_attribute(mesh, name, kind, field, data):
    attr = mesh.attributes.new(name, kind, "POINT")
    attr.data.foreach_set(field, np.asarray(data, np.float32).ravel())


def normalize(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


def frame(t):
    side = normalize(np.cross(t, (0.0, 0.0, 1.0)) + np.array((1e-6, 0, 0)))
    return side, normalize(np.cross(side, t))


def resample(path, step):
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    s = np.concatenate(([0.0], np.cumsum(seg)))
    at = np.arange(0.0, s[-1], step)
    pts = np.stack([np.interp(at, s, path[:, i]) for i in range(3)], axis=1)
    ahead = np.stack([np.interp(at + step, s, path[:, i]) for i in range(3)], axis=1)
    return pts, normalize(ahead - pts + 1e-9), at / max(s[-1], 1e-9)


def tube(mesh, path, r0, r1, col, tr=0.05, sides=5):
    path = np.asarray(path)
    t = normalize(np.gradient(path, axis=0))
    side, up = frame(t)
    radius = np.linspace(r0, r1, len(path))[:, None, None]
    a = np.linspace(0, 2 * math.pi, sides, endpoint=False)[None, :, None]
    ring = path[:, None] + radius * (side[:, None] * np.cos(a) + up[:, None] * np.sin(a))
    i = np.arange((len(path) - 1) * sides).reshape(-1, sides)
    j = np.roll(i, -1, axis=1)
    faces = np.stack([i, j, j + sides, i + sides], axis=-1).reshape(-1, 4)
    mesh.add(ring.reshape(-1, 3), faces, col, tr)


def needles(mesh, rng, path, density, length, width, colour, lift=(45, 75)):
    pts, t, along = resample(path, 1.0 / density)
    n = len(pts)
    if n == 0:
        return
    side, up = frame(t)
    theta = rng.uniform(-0.35 * math.pi, 1.35 * math.pi, n)
    theta = np.where(rng.random(n) < 0.6, rng.choice((0.0, math.pi), n) + rng.normal(0, 0.35, n), theta)
    p = side * np.cos(theta)[:, None] + up * np.sin(theta)[:, None]
    a = np.radians(rng.uniform(*lift, n))[:, None]
    d = normalize(t * np.cos(a) + p * np.sin(a))
    ln = (rng.uniform(0.75, 1.15, n) * np.where(along > 0.9, 0.8, 1.0) * length)[:, None]
    u = normalize(np.cross(d, up))
    v = normalize(np.cross(d, u))
    w = width * 0.5
    base = pts[:, None] + w * np.stack([u, -u * 0.5 + v * 0.87, -u * 0.5 - v * 0.87], axis=1)
    mid = pts[:, None] + d[:, None] * ln[:, None] * 0.6 + (base - pts[:, None]) * 0.8
    tip = (pts + d * ln)[:, None]
    verts = np.concatenate([base, mid, tip], axis=1)
    local = np.array([[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4], [2, 0, 3], [2, 3, 5],
                      [3, 4, 6], [4, 5, 6], [5, 3, 6]])
    faces = []
    for f in local:
        faces.append(np.arange(n)[:, None] * 7 + f)
    shade = rng.uniform(0.7, 1.3, n)[:, None]
    col = colour * shade
    col = np.where((rng.random(n) < 0.02)[:, None], NEEDLE_DRY, col)
    fresh = ((along > 0.82) & (rng.random(n) < 0.7))[:, None]
    col = np.where(fresh, NEEDLE_NEW * shade, col)
    mesh.add(verts.reshape(-1, 3), np.concatenate(faces), np.repeat(col, 7, axis=0), 0.9)


def curve(start, heading, length, bend, droop, rng, n=14, wobble=0.012):
    """Polyline that leaves `start` along `heading` (radians from +Y, clockwise) and bends by `bend`."""
    s = np.linspace(0, 1, n)
    ang = heading + bend * s + rng.normal(0, wobble * 4, n).cumsum() / math.sqrt(n)
    step = length / (n - 1)
    xy = np.cumsum(np.stack([np.sin(ang), np.cos(ang)], axis=1) * step, axis=0)
    xy = np.vstack([(0, 0), xy[:-1]])
    z = -droop * length * (s ** 1.6) + 0.35 * droop * length * s ** 4
    return np.column_stack([xy, z]) + start


def shoot(mesh, rng, path, radius, density, length=NEEDLE_LENGTH, width=NEEDLE_WIDTH, colour=NEEDLE, lift=(40, 70)):
    tube(mesh, path, radius, radius * 0.35, TWIG)
    needles(mesh, rng, path, density, length, width, colour, lift)


def sprig(rng, size, step, gap, sweep):
    """A spruce branchlet seen from above: axis along +Y, dense herringbone side shoots with their own shoots."""
    mesh, shoots = Mesh(), []
    w, h = size
    axis = curve((0, 0.0, 0), rng.normal(0, 0.03), h * 0.96, rng.normal(0, 0.1), 0.03, rng, 40, 0.005)
    shoot(mesh, rng, axis, 0.009, 1300)
    shoots.append(axis)
    y, side = 0.025, 1
    while y < h * 0.9:
        side = -side
        t = y / h
        y += step * rng.uniform(0.6, 1.4) * 0.5
        if rng.random() < gap:
            continue
        start = axis[min(int(t * 40), 39)]
        length = w * 0.56 * min(1.0, 0.55 + 2.0 * t) * (1.0 - t) ** 0.6 * rng.uniform(0.7, 1.12) + 0.03
        heading = side * math.radians(rng.uniform(*sweep) - 18 * t)
        sec = curve(start, heading, length, -side * rng.uniform(0.15, 0.6), rng.uniform(0.02, 0.14), rng, 16)
        shoot(mesh, rng, sec, 0.0035, 1150, colour=NEEDLE * rng.uniform(0.8, 1.2))
        shoots.append(sec)
        flip = 1
        for i in range(2, 13, 2):
            flip = -flip
            if rng.random() < gap + 0.1 or length < 0.1:
                continue
            d = sec[i + 1] - sec[i]
            head = math.atan2(d[0], d[1]) + flip * math.radians(rng.uniform(40, 65))
            ln = length * rng.uniform(0.16, 0.34) * (1 - i / 18)
            ter = curve(sec[i], head, ln, -flip * rng.uniform(0.0, 0.4), rng.uniform(0.05, 0.3), rng, 6)
            shoot(mesh, rng, ter, 0.0018, 1000, NEEDLE_LENGTH * 0.9, colour=NEEDLE * rng.uniform(0.8, 1.25))
            shoots.append(ter)
    return mesh, shoots


def fan(rng, size, step, sweep):
    """A whole bough from above: every secondary carries its own shoots and ends in its own tip."""
    mesh, shoots = Mesh(), []
    w, h = size
    length, width = NEEDLE_LENGTH * 1.15, NEEDLE_WIDTH * 2.0
    axis = curve((0, 0.0, 0), rng.normal(0, 0.03), h * 0.93, rng.normal(0, 0.12), 0.03, rng, 40, 0.006)
    shoot(mesh, rng, axis, 0.014, 900, length, width)
    shoots.append(axis)
    y, side = 0.12, 1
    while y < h * 0.9:
        side = -side
        t = y / h
        y += step * rng.uniform(0.5, 1.5) * 0.5
        reach = w * 0.47 * min(1.0, 0.45 + 1.6 * t) * (1.0 - t) ** 0.55 * rng.uniform(0.55, 1.1) + 0.06
        heading = side * math.radians(rng.uniform(*sweep) - 14 * t)
        sec = curve(axis[min(int(t * 40), 39)], heading, reach, -side * rng.uniform(0.1, 0.6), 0.08, rng, 16)
        shoot(mesh, rng, sec, 0.005, 800, length, width, NEEDLE * rng.uniform(0.75, 1.25))
        shoots.append(sec)
        flip = 1
        for i in range(1, 14):
            flip = -flip
            if rng.random() < 0.12:
                continue
            d = sec[i + 1] - sec[i]
            head = math.atan2(d[0], d[1]) + flip * math.radians(rng.uniform(32, 60))
            ter = curve(sec[i], head, (0.05 + reach * 0.17 * (1 - i / 17)) * rng.uniform(0.6, 1.3),
                        -flip * rng.uniform(0, 0.4), rng.uniform(0.05, 0.3), rng, 6)
            shoot(mesh, rng, ter, 0.003, 700, length, width, NEEDLE * rng.uniform(0.75, 1.25))
            shoots.append(ter)
    return mesh, shoots


def pad(rng, shoots, sphere):
    """Snow resting on a branchlet: one fused cushion along the axis, tongues out along the side shoots."""
    layers = {1.0: [], 0.72: [], 0.45: []}
    for n, path in enumerate(shoots):
        pts, _, along = resample(path, 0.012)
        order = 0 if n == 0 else 1 if len(path) == 16 else 2
        reach, radius = ((0.86, 0.052), (0.66, 0.028), (0.5, 0.018))[order]
        keep = (along < reach) & (rng.random(len(pts)) < (0.95, 0.75, 0.3)[order])
        for p, a in zip(pts[keep], along[keep]):
            r = radius * (1.0 - 0.5 * a) * rng.uniform(0.65, 1.3)
            depth = 1.0 if order == 0 or (order == 1 and a < 0.25) else 0.72 if order == 1 and a < 0.55 else 0.45
            layers[depth].append((p + (0, 0, r * 0.4 + 0.02 * depth), r))
    for _ in range(14):
        path = shoots[0] if rng.random() < 0.5 else shoots[rng.integers(len(shoots))]
        p = path[int(rng.uniform(0.1, 0.65) * (len(path) - 1))]
        for _ in range(5):
            layers[1.0 if rng.random() < 0.5 else 0.72].append(
                (p + rng.normal(0, 0.022, 3) * (1, 1, 0.3) + (0, 0, 0.04), rng.uniform(0.028, 0.052)))
    ball, faces = sphere
    for depth, lumps in layers.items():
        centre = np.array([c for c, _ in lumps])
        r = np.array([v for _, v in lumps])
        verts = (ball[None] * (r[:, None, None] * np.array((1.0, 1.0, 0.75))) + centre[:, None]).reshape(-1, 3)
        tris = (faces[None] + np.arange(len(r))[:, None, None] * len(ball)).reshape(-1, 3)
        remeshed_snow(verts, tris.tolist(), depth)


def tertiaries(mesh, rng, shoots, sec, length, gap, scale, density):
    n = len(sec)
    side = 1
    for i in np.repeat(np.arange(1, n - 2), 2):
        side = -side
        if rng.random() < gap * 1.3 + 0.12:
            continue
        d = sec[i + 1] - sec[i]
        heading = math.atan2(d[0], d[1]) + side * math.radians(rng.uniform(40, 70))
        ln = scale * rng.uniform(0.4, 1.25) * (0.05 + 0.32 * length * (1 - i / n))
        ter = curve(sec[i], heading, ln, -side * rng.uniform(0.1, 0.5), rng.uniform(0.1, 0.4), rng, 7)
        shoot(mesh, rng, ter, 0.002, density * 0.9, colour=NEEDLE * rng.uniform(0.8, 1.2))
        shoots.append(ter)


def hang(rng, size, spacing, density):
    """Side view of the pendulous secondaries under a bough: axis along the top, twigs hanging."""
    mesh, shoots = Mesh(), []
    w, h = size
    xs = np.linspace(-w * 0.48, w * 0.48, 24)
    top = h * 0.94
    axis = np.column_stack([xs, top - 0.05 * h * np.sin(np.linspace(0, math.pi, 24)) * rng.uniform(-1, 1)
                           + rng.normal(0, 0.006, 24), np.zeros(24)])
    shoot(mesh, rng, axis, 0.009, density)
    shoots.append(axis)
    x = -w * 0.43
    while x < w * 0.40:
        x += spacing * rng.uniform(0.4, 1.6)
        env = math.sin(math.pi * np.clip((x + w * 0.5) / w, 0.04, 0.96)) ** 0.5
        length = h * rng.uniform(0.15, 0.9) * env
        start = np.array((x, np.interp(x, xs, axis[:, 1]), rng.uniform(-0.05, 0.05)))
        heading = math.pi + rng.normal(0, 0.22) - 0.18
        sec = curve(start, heading, length, rng.normal(0.1, 0.25), 0.02, rng, 16, 0.014)
        shoot(mesh, rng, sec, 0.004, density * 0.9, colour=NEEDLE * rng.uniform(0.75, 1.2))
        side = 1
        for i in range(2, 14, 1):
            side = -side
            if rng.random() < 0.3:
                continue
            d = sec[i + 1] - sec[i]
            head = math.atan2(d[0], d[1]) + side * math.radians(rng.uniform(25, 55))
            ter = curve(sec[i], head, length * rng.uniform(0.1, 0.3) * (1 - i / 18), side * rng.uniform(-0.2, 0.5),
                        0.05, rng, 6)
            shoot(mesh, rng, ter, 0.002, density * 0.8)
    return mesh, shoots


def crown_top(rng, size, density):
    """Upright leader with short rising whorls."""
    mesh, shoots = Mesh(), []
    w, h = size
    leader = curve((0, 0.0, 0), rng.normal(0, 0.02), h * 0.95, rng.normal(0, 0.05), 0, rng, 20, 0.004)
    shoot(mesh, rng, leader, 0.014, density * 1.2)
    shoots.append(leader)
    for k in range(34):
        t = (k + rng.random()) / 35
        start = leader[int(t * 18)]
        side = 1 if k % 2 else -1
        length = w * 0.40 * (1 - t) ** 1.1 * rng.uniform(0.6, 1.1) + 0.03
        sec = curve(start + (0, 0, rng.uniform(-0.04, 0.04)), side * math.radians(rng.uniform(65, 112)), length,
                    -side * rng.uniform(0.3, 0.9), 0.05, rng, 10)
        shoot(mesh, rng, sec, 0.004, density)
        shoots.append(sec)
        tertiaries(mesh, rng, shoots, sec, length, 0.2, 0.8, density)
    return mesh, shoots


def clump(rng, size, density):
    """A dense tuft of boughs radiating from the lower middle, used to fill the crown and for far LODs."""
    mesh, shoots = Mesh(), []
    w, h = size
    for k in range(21):
        heading = math.radians(-115 + 230 * (k % 13 + rng.uniform(0.2, 0.8)) / 13)
        length = h * rng.uniform(0.28, 0.47) * (1.0 - 0.22 * abs(heading))
        start = np.array((rng.uniform(-0.05, 0.05), h * rng.uniform(0.18, 0.42), rng.uniform(-0.08, 0.08)))
        sec = curve(start, heading, length, rng.normal(0, 0.3), rng.uniform(0.0, 0.2), rng)
        shoot(mesh, rng, sec, 0.008, density)
        shoots.append(sec)
        tertiaries(mesh, rng, shoots, sec, length * 1.2, 0.12, 1.0, density)
    stem = curve((0, 0.0, 0), 0, h * 0.34, 0, 0, rng, 8)
    shoot(mesh, rng, stem, 0.016, density)
    return mesh, shoots


def branching(mesh, shoots, rng, start, heading, length, radius, depth, colour, opposite):
    path = curve(start, heading, length, rng.normal(0, 0.35), 0, rng, 9, 0.02)
    tube(mesh, path, radius, radius * 0.55, colour * rng.uniform(0.8, 1.2), 0.0)
    shoots.append(path)
    if depth == 0:
        return
    for i, t in enumerate((0.3, 0.55, 0.78)):
        sides = (-1, 1) if opposite else ((-1) ** i,)
        for side in sides:
            if rng.random() < 0.2:
                continue
            k = int(t * 8)
            d = path[k + 1] - path[k]
            head = math.atan2(d[0], d[1]) + side * math.radians(rng.uniform(32, 62))
            branching(mesh, shoots, rng, path[k], head, length * rng.uniform(0.35, 0.55) * (1.15 - t * 0.4),
                      radius * 0.5, depth - 1, colour, opposite)
    d = path[-1] - path[-2]
    branching(mesh, shoots, rng, path[-1], math.atan2(d[0], d[1]), length * 0.42, radius * 0.55, depth - 1,
              colour, opposite)


def bare(rng, size, colour, opposite, depth, stems):
    mesh, shoots = Mesh(), []
    _, h = size
    for k in range(stems):
        heading = (k - (stems - 1) / 2) * 0.55 + rng.normal(0, 0.1)
        branching(mesh, shoots, rng, np.array((0, 0.0, 0)), heading, h * rng.uniform(0.42, 0.55), 0.014,
                  depth, colour, opposite)
    return mesh, shoots


def icosphere():
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=1)
    obj = bpy.context.object
    verts = np.array([v.co for v in obj.data.vertices])
    faces = np.array([list(p.vertices) for p in obj.data.polygons])
    bpy.data.objects.remove(obj)
    return verts, faces


def snow_clumps(rng, shoots, count, reach, radius, sphere):
    """Lumps that settle along the shoots, one remeshed object each so each has its own snow depth."""
    samples = [resample(p, 0.014) for p in shoots]
    pts = np.concatenate([p for p, _, _ in samples])
    tangents = np.concatenate([t for _, t, _ in samples])
    ball, faces = sphere
    for c in range(count):
        pick = rng.integers(len(pts))
        centre, along = pts[pick], tangents[pick, :2] / (np.linalg.norm(tangents[pick, :2]) + 1e-9)
        span = rng.uniform(*reach)
        rel = pts[:, :2] - centre[:2]
        dist = np.hypot((rel @ along) / 2.1, rel @ np.array((-along[1], along[0])))
        near = np.flatnonzero(dist < span)
        near = near[rng.random(len(near)) < 0.62]
        if len(near) == 0:
            continue
        r = radius * (1.15 - dist[near] / span) * rng.uniform(0.6, 1.25, len(near))
        offs = pts[near] + rng.normal(0, 0.006, (len(near), 3)) + np.column_stack(
            [np.zeros(len(near)), np.zeros(len(near)), r * 0.25 + 0.006])
        verts = (ball[None] * (r[:, None, None] * np.array((1.0, 1.0, 0.72))) + offs[:, None]).reshape(-1, 3)
        tris = (faces[None] + np.arange(len(near))[:, None, None] * len(ball)).reshape(-1, 3)
        remeshed_snow(verts, tris.tolist(), 0.35 + 0.65 * (c + 0.5) / count)


def remeshed_snow(verts, faces, depth):
    obj = make_object("snow", verts, faces, np.broadcast_to(SNOW, (len(verts), 3)), np.zeros(len(verts)), 0.0)
    remesh = obj.modifiers.new("remesh", "REMESH")
    remesh.mode, remesh.voxel_size = "VOXEL", 0.0048
    smooth = obj.modifiers.new("smooth", "SMOOTH")
    smooth.factor, smooth.iterations = 0.7, 8
    graph = bpy.context.evaluated_depsgraph_get()
    mesh = bpy.data.meshes.new_from_object(obj.evaluated_get(graph))
    n = len(mesh.vertices)
    co = np.empty(n * 3, np.float32)
    mesh.vertices.foreach_get("co", co)
    normals = np.empty(n * 3, np.float32)
    mesh.vertex_normals.foreach_get("vector", normals)
    co, normals = co.reshape(-1, 3), normals.reshape(-1, 3)
    lumps = np.sin(co @ (97.0, 61.0, 43.0)) * np.sin(co @ (-53.0, 89.0, 71.0))
    mesh.vertices.foreach_set("co", (co + normals * (0.0035 * lumps)[:, None]).ravel())
    for p in mesh.polygons:
        p.use_smooth = True
    for name in ("col", "tr", "snow"):
        if name in mesh.attributes:
            mesh.attributes.remove(mesh.attributes[name])
    set_attribute(mesh, "col", "FLOAT_VECTOR", "vector", np.broadcast_to(SNOW, (n, 3)))
    set_attribute(mesh, "tr", "FLOAT", "value", np.full(n, 0.12))
    set_attribute(mesh, "snow", "FLOAT", "value", np.full(n, depth))
    obj.modifiers.clear()
    obj.data = mesh


def build_tile(name, size, sphere):
    source = PADS.get(name, name)
    rng = np.random.default_rng(sum(map(ord, source)) * 7)
    snow = None
    if source.startswith("sprig"):
        step, gap, sweep = {"sprig_a": (0.036, 0.04, (52, 75)), "sprig_b": (0.044, 0.14, (45, 70)),
                            "sprig_c": (0.04, 0.08, (58, 82))}[source]
        mesh, shoots = sprig(rng, size, step, gap, sweep)
        if name in PADS:
            pad(rng, shoots, sphere)
            return
    elif name.startswith("fan"):
        mesh, shoots = fan(rng, size, *((0.18, (46, 64)) if name == "fan_a" else (0.21, (52, 72))))
        pad(rng, shoots, sphere)
    elif name == "hang":
        mesh, shoots = hang(rng, size, 0.04, 1100)
    elif name == "top":
        mesh, shoots = crown_top(rng, size, 1000)
        snow = (12, (0.02, 0.055), 0.015)
    elif name == "clump":
        mesh, shoots = clump(rng, size, 1000)
        snow = (20, (0.025, 0.08), 0.02)
    elif name == "maple":
        mesh, shoots = bare(rng, size, MAPLE_TWIG, True, 3, 4)
        snow = (30, (0.015, 0.05), 0.011)
    else:
        mesh, shoots = bare(rng, size, DEAD_TWIG, False, 3, 3)
        snow = (14, (0.015, 0.05), 0.012)
    mesh.build(name)
    if snow:
        snow_clumps(rng, shoots, *snow, sphere)


def pass_material(kind):
    mat = bpy.data.materials.new(kind)
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    nodes.clear()
    out = nodes.new("ShaderNodeOutputMaterial")
    emit = nodes.new("ShaderNodeEmission")
    links.new(emit.outputs[0], out.inputs[0])

    def attr(name):
        node = nodes.new("ShaderNodeAttribute")
        node.attribute_name = name
        return node

    def math_node(op, a, b=None, cls="ShaderNodeVectorMath"):
        node = nodes.new(cls)
        node.operation = op
        for i, value in enumerate(v for v in (a, b) if v is not None):
            if isinstance(value, bpy.types.NodeSocket):
                links.new(value, node.inputs[i])
            else:
                node.inputs[i].default_value = value
        return node.outputs[0]

    if kind == "normal":
        geo = nodes.new("ShaderNodeNewGeometry")
        n = math_node("ABSOLUTE", geo.outputs["Normal"])
        sign = math_node("MULTIPLY", geo.outputs["Normal"], (1, 1, 0))
        flat = math_node("ADD", sign, math_node("MULTIPLY", n, (0, 0, 1)))
        soft = math_node("NORMALIZE", math_node("ADD", flat, (0, 0, 0.45)))
        links.new(math_node("MULTIPLY_ADD", soft, (0.5, 0.5, 0.5)), emit.inputs[0])
        nodes[-1].inputs[2].default_value = (0.5, 0.5, 0.5)
        return mat
    ao = nodes.new("ShaderNodeAmbientOcclusion")
    ao.inputs["Distance"].default_value = 0.07
    ao.samples = 4
    if kind == "albedo":
        shade = math_node("MULTIPLY_ADD", ao.outputs["AO"], 0.45, "ShaderNodeMath")
        nodes[-1].inputs[2].default_value = 0.6
        scaled = nodes.new("ShaderNodeVectorMath")
        scaled.operation = "SCALE"
        links.new(attr("col").outputs["Vector"], scaled.inputs[0])
        links.new(shade, scaled.inputs["Scale"])
        links.new(scaled.outputs[0], emit.inputs[0])
        return mat
    rgb = nodes.new("ShaderNodeCombineXYZ")
    links.new(ao.outputs["AO"], rgb.inputs[0])
    links.new(attr("tr").outputs["Fac"], rgb.inputs[1])
    links.new(attr("snow").outputs["Fac"], rgb.inputs[2])
    links.new(rgb.outputs[0], emit.inputs[0])
    return mat


def setup_render(scene):
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    for device in prefs.devices:
        device.use = device.type == "OPTIX"
    scene.cycles.device = "GPU"
    scene.cycles.samples = 24
    scene.cycles.use_denoising = False
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.filter_width = 1.3
    scene.render.film_transparent = True
    scene.render.dither_intensity = 0.0
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    cam = bpy.data.cameras.new("cam")
    cam.type = "ORTHO"
    scene.camera = bpy.data.objects.new("cam", cam)
    scene.collection.objects.link(scene.camera)


def render_tile(name, out, scale):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    (_, _, pw, ph), size = TILES[name]
    build_tile(name, size, icosphere())
    setup_render(scene)
    scene.render.resolution_x, scene.render.resolution_y = int(pw * scale), int(ph * scale)
    scene.camera.location = (0, size[1] / 2, 5)
    scene.camera.data.ortho_scale = max(size)
    meshes = [o for o in scene.collection.all_objects if o.type == "MESH"]
    for kind in ("albedo", "normal", "ort"):
        material = pass_material(kind)
        for obj in meshes:
            obj.data.materials.clear()
            obj.data.materials.append(material)
        for obj in meshes:
            obj.hide_render = kind == "albedo" and obj.name.startswith("snow") and name not in PADS
        scene.view_settings.view_transform = "Standard" if kind == "albedo" else "Raw"
        scene.render.filepath = str(out / f"{name}_{kind}.png")
        bpy.ops.render.render(write_still=True)


def main():
    args = sys.argv[sys.argv.index("--") + 1:]
    scale = 1.0
    if "--scale" in args:
        i = args.index("--scale")
        scale = float(args[i + 1])
        del args[i:i + 2]
    out = Path(args[0])
    out.mkdir(parents=True, exist_ok=True)
    for name in args[1:] or [n for n in TILES if n != "bark"]:
        render_tile(name, out, scale)


main()
