import numpy as np
from mathutils import Vector

from body import SIDES
from cloth import BELT_Z
from lib import (loft, tube, box, ring, superellipse, frame_from, catmull, unit, bvh_of, rigid, follow)

SHOULDER_CLIP = {s: np.array([side * 0.118, 0.0, 1.462]) for s, side in SIDES.items()}


class Surface:
    def __init__(self, objs):
        self.trees = [bvh_of(o) for o in objs]

    def nearest(self, p):
        best = None
        for tree in self.trees:
            hit, normal, _, dist = tree.find_nearest(Vector(p))
            if best is None or dist < best[2]:
                best = (np.array(hit), np.array(normal), dist)
        return best[0], best[1]

    def outward(self, center, direction):
        hits = [t.ray_cast(Vector(center), Vector(direction), 0.4)[0] for t in self.trees]
        hits = [np.linalg.norm(np.array(h) - center) for h in hits if h is not None]
        return center + np.asarray(direction) * (max(hits) if hits else 0.12)

    def cast(self, start, direction):
        hits = [t.ray_cast(Vector(start), Vector(direction), 1.5) for t in self.trees]
        hits = [h for h in hits if h[0] is not None]
        if not hits:
            return None
        best = min(hits, key=lambda h: h[3])
        return np.array(best[0])


def ribbon(name, surface, path, width, thick, part, closed=False, lift=0.003):
    path = np.asarray(path, np.float64)
    n = len(path)
    base = [surface.nearest(p) for p in path]
    points = np.array([b[0] + b[1] * lift for b in base])
    normals = unit(np.array([b[1] for b in base]))
    for _ in range(3):
        if closed:
            normals = unit(np.roll(normals, 1, 0) + 2 * normals + np.roll(normals, -1, 0))
        else:
            normals[1:-1] = unit(normals[:-2] + 2 * normals[1:-1] + normals[2:])
    rows = [[] for _ in range(5)]
    for i in range(n):
        ahead = points[(i + 1) % n if closed else min(i + 1, n - 1)]
        behind = points[(i - 1) % n if closed else max(i - 1, 0)]
        t = unit(ahead - behind)
        side = unit(np.cross(normals[i], t))
        edges = []
        for k in (-0.5, 0.0, 0.5):
            hit, nrm = surface.nearest(points[i] + side * width * k)
            height = max((points[i] + side * width * k - hit) @ normals[i], 0)
            edges.append(points[i] + side * width * k + normals[i] * max(lift - height, -0.004))
        a, m, b = edges
        for row, p in zip(rows, (a, a + normals[i] * thick, m + normals[i] * thick * 1.12, b + normals[i] * thick, b)):
            row.append(p)
    columns = [np.array([rows[r][i] for r in range(5)]) for i in range(n)]
    if closed:
        columns.append(columns[0])
    return loft(name, columns, part=part, cap_start=not closed, cap_end=not closed, flip=True, sharp_angle=50)


def around(surface, z, center_y, n, tilt=0.0, center_x=0.0):
    out = []
    for a in np.linspace(0, 2 * np.pi, n, endpoint=False):
        c = np.array([center_x, center_y, z - tilt * np.cos(a)])
        out.append(surface.outward(c, np.array([np.sin(a), np.cos(a), 0.0])))
    return np.array(out)


def frame_buckle(name, center, axes, w, h):
    out, up, normal = axes
    bar = 0.0065
    parts = []
    for dx, dz, sx, sz in ((0, h / 2, w, bar), (0, -h / 2, w, bar), (w / 2, 0, bar, h), (-w / 2, 0, bar, h),
                           (0, 0, bar * 0.8, h)):
        parts.append(box(name, center + out * dx + up * dz, (sx, sz, 0.006), axes=np.array([out, up, normal]),
                         part='metal', bevel=0.002))
    return parts


def surface_axes(surface, p, axis_point):
    hit, _ = surface.nearest(p)
    normal = unit((hit - axis_point) * [1, 1, 0])
    up = np.array([0.0, 0.0, 1.0])
    return hit, np.array([np.cross(up, normal), up, normal])


def carabiner(name, center, up, side_axis, height=0.078, width=0.048):
    up, side_axis = unit(up), unit(side_axis - unit(up) * np.dot(side_axis, unit(up)))
    pts = [(-0.5, 0.36), (-0.3, 0.5), (0.2, 0.5), (0.5, 0.28), (0.34, -0.3), (0.05, -0.5), (-0.34, -0.45), (-0.5, -0.2),
           (-0.5, 0.36), (-0.3, 0.5)]
    path = catmull([center + side_axis * x * width + up * y * height for x, y in pts], 28)[2:-1]
    return tube(name, path, 0.0052, sides=6, caps=False, part='metal')


def build_harness(jacket, trousers, source):
    torso = Surface([jacket])
    legs = Surface([trousers, jacket])
    parts, clips = [], {}
    belt_path = around(torso, BELT_Z, 0.02, 56)
    for _ in range(3):
        belt_path = (np.roll(belt_path, 1, 0) + 2 * belt_path + np.roll(belt_path, -1, 0)) / 4
    parts.append(follow(ribbon('waist_belt', torso, belt_path, 0.072, 0.011, 'webbing_pad', closed=True, lift=0.004), source))
    parts.append(follow(ribbon('waist_web', torso, belt_path, 0.032, 0.004, 'strap', closed=True, lift=0.016), source))

    for s, side in SIDES.items():
        shoulder = catmull([(side * 0.085, -0.22, 1.40), (side * 0.098, -0.17, 1.54), (side * 0.108, -0.03, 1.64),
                               (side * 0.112, 0.10, 1.57), (side * 0.116, 0.21, 1.46), (side * 0.108, 0.21, 1.34),
                               (side * 0.096, 0.18, 1.23), (side * 0.092, 0.18, 1.155)], 34)
        parts.append(follow(ribbon('shoulder_' + s, torso, shoulder, 0.052, 0.009, 'strap', lift=0.0045), source))
        parts.append(follow(ribbon('shoulder_web_' + s, torso, shoulder[9:], 0.022, 0.004, 'webbing_pad', lift=0.0145), source))

        center = np.array([side * 0.103, 0.0, 0.0])
        loop = []
        for a in np.linspace(0, 2 * np.pi, 36, endpoint=False):
            c = center + [0, 0.004, 0.885 - 0.032 * np.cos(a)]
            loop.append(legs.outward(c, np.array([np.sin(a), np.cos(a), 0.0])))
        loop = np.array(loop)
        for _ in range(3):
            loop = (np.roll(loop, 1, 0) + 2 * loop + np.roll(loop, -1, 0)) / 4
        leg_surface = Surface([trousers])
        parts.append(follow(ribbon('leg_loop_' + s, leg_surface, loop, 0.046, 0.008, 'strap', closed=True, lift=0.006), source))

        down = catmull([(side * 0.21, 0.02, 1.13), (side * 0.215, 0.05, 1.02), (side * 0.21, 0.07, 0.93),
                           (side * 0.17, 0.11, 0.875)], 18)
        parts.append(follow(ribbon('riser_web_' + s, legs, down, 0.03, 0.005, 'strap', lift=0.012), source))
        rear = catmull([(side * 0.125, -0.16, BELT_Z), (side * 0.12, -0.19, 1.03), (side * 0.11, -0.18, 0.965),
                           (side * 0.105, -0.15, 0.915)], 14)
        parts.append(follow(ribbon('rear_web_' + s, legs, rear, 0.028, 0.005, 'strap', lift=0.01), source))

        hit, axes = surface_axes(leg_surface, np.array([side * 0.12, 0.2, 0.855]), center)
        buckle = frame_buckle('leg_buckle_' + s, hit + axes[2] * 0.019, axes, 0.042, 0.052)
        parts += [rigid(b, dict_weights(source, hit)) for b in buckle]
        hit, axes = surface_axes(torso, np.array([side * 0.085, 0.3, BELT_Z]), (side * 0.04, 0, 0))
        buckle = frame_buckle('belt_buckle_' + s, hit + axes[2] * 0.026, axes, 0.046, 0.054)
        parts += [rigid(b, dict_weights(source, hit)) for b in buckle]

        hit, axes = surface_axes(torso, np.array([side * 0.27, 0.07, BELT_Z + 0.01]), (0, 0.02, 0))
        clip_center = hit + axes[2] * 0.03 + np.array([0, 0.0, 0.022])
        parts.append(rigid(carabiner('hip_carabiner_' + s, clip_center, (0, 0.1, 1), np.array([0.0, 1.0, 0.0])),
                           dict_weights(source, hit)))
        parts.append(rigid(box('hip_loop_' + s, hit + axes[2] * 0.018, (0.03, 0.05, 0.014), axes=axes, part='strap'),
                           dict_weights(source, hit)))

        hit, axes = surface_axes(torso, SHOULDER_CLIP[s] + [0, 0.2, 0], (side * 0.09, 0, 0))
        clip = hit + axes[2] * 0.031
        clips[s] = clip + np.array([0, 0.004, 0.028])
        parts.append(rigid(carabiner('riser_carabiner_' + s, clip, (0, 0.3, 1), np.array([1.0, side * 0.3, 0.0]),
                                     0.058, 0.036), {'chest': 1.0}))
        parts.append(rigid(box('riser_tab_' + s, hit + axes[2] * 0.022 - axes[1] * 0.028, (0.034, 0.048, 0.012),
                               axes=axes, part='strap'), {'chest': 1.0}))

    left, _ = torso.nearest(np.array([-0.11, 0.22, 1.335]))
    right, _ = torso.nearest(np.array([0.11, 0.22, 1.335]))
    sternum = catmull([left + [0, 0.02, 0], (0, max(left[1], right[1]) + 0.025, 1.335), right + [0, 0.02, 0]], 20)
    parts.append(follow(ribbon('sternum', torso, sternum, 0.022, 0.005, 'strap', lift=0.017), source))
    hit, axes = surface_axes(torso, np.array([0.0, 0.3, 1.335]), (0, 0, 0))
    parts.append(rigid(box('sternum_buckle', hit + axes[2] * 0.028, (0.052, 0.032, 0.014), axes=axes, part='plastic',
                           bevel=0.005), {'chest': 1.0}))
    for x in (-0.017, 0.017):
        parts.append(rigid(box('sternum_tongue', hit + axes[2] * 0.033 + axes[0] * x, (0.009, 0.022, 0.008), axes=axes,
                               part='plastic'), {'chest': 1.0}))
    return parts, clips


def dict_weights(source, point):
    w = source.sample([point])[0]
    order = np.argsort(w)[::-1][:4]
    return {source.names[i]: float(w[i]) for i in order if w[i] > 0.01}


PACK_PROFILE = [
    (1.128, 0.082, 0.040), (1.140, 0.112, 0.070), (1.170, 0.128, 0.090), (1.240, 0.132, 0.098),
    (1.320, 0.130, 0.096), (1.380, 0.120, 0.086), (1.412, 0.100, 0.068), (1.428, 0.066, 0.042)]


def pack_back(jacket_surface, z):
    ys = [jacket_surface.cast(np.array([x, -0.6, z]), (0, 1, 0)) for x in (-0.07, 0.0, 0.07)]
    return min(p[1] for p in ys if p is not None)


def build_pack(jacket, source):
    torso = Surface([jacket])
    zs = np.array([p[0] for p in PACK_PROFILE])
    fronts = np.array([pack_back(torso, z) for z in zs])
    fronts = np.convolve(np.pad(fronts, 2, 'edge'), np.ones(5) / 5, 'valid') + 0.012

    def back_face(z):
        return np.interp(z, zs, fronts - [p[2] for p in PACK_PROFILE])

    rings = []
    for (z, hw, depth), y in zip(PACK_PROFILE, fronts):
        pts = superellipse(34, hw, depth / 2, 3.6)
        rings.append(ring((0, y - depth / 2, z), (1, 0, 0), (0, 1, 0), pts))
    body = loft('pack', rings, cap_start=True, cap_end=True, part='pack', sharp_angle=65)
    parts = [body]

    pocket = []
    for z, hw, out in ((1.150, 0.055, 0.0), (1.165, 0.085, 0.016), (1.215, 0.092, 0.020), (1.255, 0.080, 0.014),
                       (1.268, 0.055, 0.0)):
        y = back_face(z) + 0.006
        pocket.append(ring((0, y - out / 2, z), (1, 0, 0), (0, 1, 0), superellipse(26, hw, out / 2 + 0.004, 3.0)))
    parts.append(loft('pocket', pocket, cap_start=True, cap_end=True, part='pack_panel', sharp_angle=55))

    def on_back(x, z, lift):
        hit = Surface([body]).cast(np.array([x, -0.8, z]), (0, 1, 0))
        return np.array([x, (hit[1] if hit is not None else back_face(z)) - lift, z])

    arch = [on_back(x, z, 0.002) for x, z in ((-0.108, 1.20), (-0.107, 1.30), (-0.088, 1.368), (-0.045, 1.396),
                                              (0.0, 1.402), (0.045, 1.396), (0.088, 1.368), (0.107, 1.30),
                                              (0.108, 1.20))]
    parts.append(tube('zip', arch, 0.0042, sides=6, part='zip', samples=36))
    for x, z in ((-0.108, 1.205), (0.02, 1.402)):
        parts.append(box('puller', on_back(x, z - 0.016, 0.008), (0.009, 0.005, 0.034), part='pull'))
    pocket_zip = [np.array([x, back_face(1.245) - 0.012 + 0.004 * (x / 0.06) ** 2, 1.243]) for x in np.linspace(-0.062, 0.062, 7)]
    parts.append(tube('pocket_zip', pocket_zip, 0.0035, sides=6, part='zip'))
    for z in (1.183, 1.285):
        for side in (-1, 1):
            strap = [on_back(side * x, z, 0.0035) for x in (0.128, 0.115, 0.1, 0.088)]
            parts.append(tube('compression', strap, 0.0055, sides=6, part='strap'))
            parts.append(box('compression_clip', on_back(side * 0.09, z, 0.008), (0.014, 0.01, 0.022), part='plastic'))
    lantern_at = on_back(0.0, 1.325, 0.006)
    parts += lantern(lantern_at)
    for p in parts:
        weight = {'chest': 0.85, 'spine': 0.15}
        rigid(p, weight)
    return parts, lantern_at


def lantern(c):
    def disc(name, z, y, radius, depth, part):
        rings = [ring(c + [0, y + dy, z], (1, 0, 0), (0, 0, 1), superellipse(28, radius * s, radius * s * 1.12))
                 for dy, s in ((depth, 0.9), (0.0, 1.0), (-depth * 0.4, 0.93), (-depth * 0.5, 0.86))]
        return loft(name, rings, cap_end=True, part=part, sharp_angle=50)

    def prism(name, levels, part, y=-0.008):
        rings = [ring(c + [0, y, z], (1, 0, 0), (0, 1, 0), superellipse(12, w, d, 3.0)) for z, w, d in levels]
        return loft(name, rings, cap_start=True, cap_end=True, part=part, sharp_angle=40)

    parts = [disc('patch', 0.0, 0.0, 0.044, 0.006, 'leather')]
    parts.append(prism('lantern_base', [(-0.031, 0.018, 0.007), (-0.026, 0.019, 0.008), (-0.022, 0.014, 0.006)], 'brass'))
    parts.append(prism('lantern_glass', [(-0.022, 0.0105, 0.004), (0.011, 0.0105, 0.004)], 'glass'))
    for x in (-0.012, 0.0, 0.012):
        parts.append(box('lantern_bar', c + [x, -0.0122 if x == 0 else -0.0105, -0.0055], (0.0032, 0.004, 0.035),
                         part='brass', bevel=0.001))
    parts.append(prism('lantern_cap', [(0.011, 0.017, 0.008), (0.015, 0.018, 0.0085), (0.025, 0.008, 0.005),
                                       (0.029, 0.005, 0.004)], 'brass'))
    loop = [c + [0.012 * np.sin(a), -0.008, 0.033 + 0.009 * np.cos(a)] for a in np.linspace(-np.pi * 0.75, np.pi * 0.75, 14)]
    parts.append(tube('lantern_handle', loop, 0.0022, sides=6, part='brass'))
    return parts


def cuff_tabs(jacket, j, source):
    arm = Surface([jacket])
    parts = []
    for s, side in SIDES.items():
        wrist, elbow = j['wrist_' + s], j['elbow_' + s]
        d = unit(wrist - elbow)
        _, up, front = frame_from(d, (0.0, 1.0, 0.0))
        center = wrist - d * 0.135
        path = [arm.outward(center, unit(np.array([side * 0.45, 0.0, 0.62]) * np.cos(a) + np.array([0, 1.0, 0]) * np.sin(a)))
                for a in np.linspace(-0.9, 1.6, 14)]
        parts.append(ribbon('cuff_tab_' + s, arm, path, 0.026, 0.005, 'webbing_pad', lift=0.004))
    return [follow(p, source) for p in parts]


def cords(jacket, collar, source):
    torso = Surface([jacket, collar])
    parts = []
    for side in (-1, 1):
        pts = []
        for z, x in ((1.590, 0.030), (1.565, 0.034), (1.54, 0.036), (1.49, 0.038), (1.44, 0.033), (1.405, 0.036)):
            hit = torso.cast(np.array([side * x, 0.6, z]), (0, -1, 0))
            pts.append(np.array([side * x, (hit[1] if hit is not None else 0.15) + 0.008, z]))
        path = catmull(pts, 16)
        parts.append(tube('drawcord', path, 0.0032, sides=6, part='cord'))
        parts.append(tube('toggle', [path[-1], path[-1] - [0, 0, 0.026]], 0.0062, sides=8, part='plastic'))
    return [follow(p, source) for p in parts]
