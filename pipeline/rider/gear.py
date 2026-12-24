import bmesh
import bpy
import numpy as np
from mathutils import Vector

from body import HEAD, NECK, BONES, SIDES
from cloth import select_faces
from lib import (loft, tube, box, ring, superellipse, catmull, unit, smoothstep, noise, join,
                 apply_modifier, smooth_mesh, subdivide, decimate, get_co, set_co, rigid, follow, set_weights,
                 bvh_of,
                 WeightSource)

BOOT_Z = 0.052
HELMET_C = np.array([0.0, 0.047, 1.772])
HELMET_R = np.array([0.114, 0.127, 0.122])
LENS_Z = 1.757


def face(body):
    obj = select_faces(body, 'face', lambda r, c: r in (HEAD, NECK) and 1.60 < c.z < 1.752 and c.y > 0.042)
    subdivide(obj, 1)
    decimate(obj, 2600)
    obj['part'] = 'skin'
    return obj


def radial_hit(bvh, center, theta):
    d = np.array([np.sin(theta), np.cos(theta), 0.0])
    start = Vector(center + d * 0.3)
    hit = bvh.ray_cast(start, Vector(-d), 0.3)[0]
    return 0.3 - (hit - start).length if hit else 0.05


def gaiter(body, source):
    bvh = bvh_of(body)
    n, rows = 40, 16
    thetas = np.linspace(0, 2 * np.pi, n, endpoint=False)
    top = np.interp(np.abs(np.angle(np.exp(1j * thetas))), [0, 0.6, 1.4, np.pi], [1.667, 1.672, 1.718, 1.732])
    bottom = 1.565
    radius = np.zeros((rows, n))
    zs = np.zeros((rows, n))
    for i, f in enumerate(np.linspace(0, 1, rows)):
        zs[i] = bottom + (top - bottom) * f
        center = np.array([0.0, 0.035, 0.0])
        for k, t in enumerate(thetas):
            radius[i, k] = radial_hit(bvh, center + [0, 0, zs[i, k]], t)
    for _ in range(4):
        radius = np.maximum(radius, (np.roll(radius, 1, 1) + np.roll(radius, -1, 1)) / 2)
        radius[1:-1] = np.maximum(radius[1:-1], (radius[2:] + radius[:-2]) / 2)
    rings = []
    for i in range(rows):
        p = np.c_[np.sin(thetas), np.cos(thetas), np.zeros(n)]
        fold = 0.0035 * np.sin(zs[i] * 270 + 2.4 * np.sin(thetas * 2) + 1.5 * noise(p * radius[i][:, None] * [1, 1, 1] + i, 0.05, 41))
        r = radius[i] + 0.0085 + fold * (i < rows - 1)
        rings.append(p * r[:, None] + np.c_[np.zeros(n), np.full(n, 0.035), zs[i]])
    lip = rings[-1].copy()
    lip[:, :2] -= (lip[:, :2] - [0, 0.035]) * 0.085
    lip[:, 2] -= 0.004
    rings.append(lip)
    obj = loft('gaiter', rings, part='gaiter', flip=True, sharp_angle=60)
    return follow(obj, source)


def collar(source):
    n = 44
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    front = np.cos(t)
    top = np.interp(front, [-1, 0, 1], [1.682, 1.66, 1.628])
    base = np.interp(front, [-1, 0, 1], [1.575, 1.565, 1.535])

    def band(f, rx, ry_front, ry_back, dz=0.0):
        ry = np.where(front > 0, ry_front, ry_back)
        z = base + (top - base) * f + dz
        return np.c_[np.sin(t) * rx, 0.02 + front * ry + 0.004 * np.sin(5 * t) * f, z]

    outer = [band(0.0, 0.108, 0.111, 0.106, -0.01), band(0.3, 0.097, 0.110, 0.099), band(0.65, 0.093, 0.110, 0.094),
             band(0.95, 0.094, 0.112, 0.095), band(1.0, 0.090, 0.108, 0.091, 0.004)]
    inner = [band(0.96, 0.084, 0.101, 0.085), band(0.6, 0.079, 0.096, 0.08), band(0.2, 0.082, 0.098, 0.084)]
    obj = loft('collar', outer + inner, part='collar', flip=True, sharp_angle=55)
    set_weights(obj, ['chest', 'neck'], np.c_[1 - 0.45 * smoothstep(1.57, 1.66, get_co(obj)[:, 2]),
                                              0.45 * smoothstep(1.57, 1.66, get_co(obj)[:, 2])])
    return obj


def hood(jacket, source):
    bvh = bvh_of(jacket)
    nu, nv = 27, 18
    outer, inner = np.zeros((nv, nu, 3)), np.zeros((nv, nu, 3))
    for i, v in enumerate(np.linspace(0, 1, nv)):
        half = np.interp(v, [0, 0.2, 0.55, 0.82, 1.0], [0.09, 0.148, 0.128, 0.084, 0.016])
        for k, u in enumerate(np.linspace(-1, 1, nu)):
            x = u * half
            z = 1.652 - v * 0.225 - 0.012 * u * u
            hit = bvh.ray_cast(Vector((x, -0.6, min(z, 1.56))), Vector((0, 1, 0)))[0]
            y = hit.y if hit else -0.08
            y = min(y, -0.068 - 0.02 * smoothstep(1.56, 1.66, z))
            edge = np.sqrt(max(1 - u * u, 0))
            puff = 0.05 * np.sin(np.pi * min(v * 1.04 + 0.04, 1)) ** 0.6 * edge ** 0.7
            fold = 0.011 * np.sin(u * 7.5 + 1.7 * np.sin(v * 5)) * np.sin(np.pi * v) * edge
            crease = 0.007 * np.exp(-((u) / 0.07) ** 2) * smoothstep(0.1, 0.4, v)
            lip = 0.012 * np.exp(-((v - 0.24 - 0.14 * (1 - u * u)) / 0.05) ** 2) * edge
            outer[i, k] = (x, y - 0.006 - puff - fold + crease - lip, z)
            inner[i, k] = (x, y - 0.002, z)
    rings = [np.r_[outer[i], inner[i][-2:0:-1]] for i in range(nv)]
    obj = loft('hood', rings, part='hood', cap_start=True, cap_end=True, flip=True, sharp_angle=60)
    follow(obj, source)
    return obj


def tuck_sleeves(jacket, j):
    co = get_co(jacket)
    for s, side in SIDES.items():
        wrist, axes = glove_frame(j, s, side)
        rel = co - wrist
        along = rel @ axes[0]
        radial = rel - along[:, None] * axes[0]
        r = np.linalg.norm(radial, axis=1)
        mine = (along > -0.13) & (co[:, 0] * side > 0.3)
        limit = np.interp(along, [-0.13, -0.11, -0.07, -0.038, -0.02], [0.09, 0.053, 0.046, 0.037, 0.028])
        scale = np.where(mine, np.minimum(r, limit) / np.maximum(r, 1e-6), 1.0)
        co = wrist + along[:, None] * axes[0] + radial * scale[:, None] + (rel - along[:, None] * axes[0] - radial)
    set_co(jacket, co)


def clear_cuffs(trousers, j):
    co = get_co(trousers)
    for s, side in SIDES.items():
        z = co[:, 2] - BOOT_Z
        cx, cy = j['ankle_' + s][0], j['ankle_' + s][1] + np.interp(z, [0.09, 0.36], [-0.008, 0.022])
        rx, ry = cuff_size(z)
        dx, dy = co[:, 0] - cx, co[:, 1] - cy
        r = np.hypot(dx / (rx + 0.016), dy / (ry + 0.016))
        mine = (co[:, 0] * side > 0) & (z < 0.37)
        scale = np.where(mine & (r < 1), 1 / np.maximum(r, 1e-6), 1.0)
        co[:, 0] = cx + dx * scale
        co[:, 1] = cy + dy * scale
    set_co(trousers, co)


def boundary_loops(obj, keep):
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    edges = {e for e in bm.edges if e.is_boundary and keep(e.verts[0].co)}
    loops = []
    while edges:
        e = edges.pop()
        chain = [e.verts[0], e.verts[1]]
        while True:
            step = next((x for x in chain[-1].link_edges if x in edges), None)
            if step is None:
                break
            edges.remove(step)
            chain.append(step.other_vert(chain[-1]))
        loops.append([v.index for v in chain])
    bm.free()
    return loops


def smooth_hem(garment, below):
    co = get_co(garment)
    for loop in boundary_loops(garment, lambda p: p.z < below):
        ids = np.array(loop[:-1] if loop[0] == loop[-1] else loop)
        for _ in range(12):
            co[ids] = (np.roll(co[ids], 1, 0) + 2 * co[ids] + np.roll(co[ids], -1, 0)) / 4
    set_co(garment, co)


def hem_bands(trousers):
    source = WeightSource(trousers, BONES)
    co = get_co(trousers)
    out = []
    for loop in boundary_loops(trousers, lambda p: p.z < 0.4):
        path = co[loop]
        path = path[np.linspace(0, len(path) - 1, 37).astype(int)]
        out.append(follow(tube('hem', path, 0.0058, sides=6, caps=False, part='hem'), source))
    return out


def glove_frame(j, s, side):
    wrist = j['wrist_' + s]
    d = unit(wrist - j['elbow_' + s])
    thumb = unit(np.array([0.0, 1.0, 0.0]) - d * d[1])
    palm = unit(np.cross(d, thumb))
    if palm[2] > 0:
        palm = -palm
    return wrist, np.array([d, thumb, palm])


def grip_point(j, s, side):
    wrist, axes = glove_frame(j, s, side)
    return wrist + np.array([0.079, 0.0, 0.029]) @ axes


def capsule_chain(name, pts, radii, steps=14, sides=12):
    path = catmull(pts, steps)
    r = np.interp(np.linspace(0, 1, steps), np.linspace(0, 1, len(radii)), radii)
    ends = [path[0] - unit(path[1] - path[0]) * r[0] * 0.55], [path[-1] + unit(path[-1] - path[-2]) * r[-1] * 0.7]
    path = np.r_[ends[0], path, ends[1]]
    r = np.r_[r[0] * 0.5, r, r[-1] * 0.45]
    return tube(name, path, r, sides=sides)


def fist(s, side):
    parts = []
    sections = [(-0.016, 0.031, 0.022, 0.000), (0.012, 0.040, 0.022, 0.001), (0.048, 0.046, 0.022, 0.000),
                (0.083, 0.044, 0.019, -0.002), (0.098, 0.040, 0.012, -0.001)]
    rings = [ring((x, 0, z), (0, 1, 0), (0, 0, 1), superellipse(20, hw, ht, 3.0)) for x, hw, ht, z in sections]
    parts.append(loft('palm', rings, cap_start=True, cap_end=True))
    for y, r, reach in ((0.0305, 0.0114, 1.0), (0.0102, 0.0117, 1.02), (-0.0102, 0.0112, 0.98), (-0.0298, 0.0102, 0.9)):
        pts = [(0.075, y, -0.004), (0.1 * reach + 0.002, y * 1.03, 0.004), (0.111 * reach, y * 1.03, 0.029),
               (0.096, y, 0.050), (0.070, y * 0.97, 0.052), (0.058, y * 0.95, 0.040)]
        parts.append(capsule_chain('finger', pts, [r * 1.12, r * 1.1, r, r * 0.95, r * 0.9, r * 0.82]))
    parts.append(capsule_chain('thumb', [(0.012, 0.018, 0.006), (0.040, 0.047, 0.020), (0.064, 0.048, 0.043),
                                         (0.085, 0.036, 0.058), (0.098, 0.017, 0.061)],
                               [0.021, 0.0175, 0.0140, 0.0125, 0.0108]))
    parts.append(capsule_chain('heel', [(0.006, -0.022, 0.008), (0.045, -0.02, 0.014)], [0.019, 0.018]))
    obj = join(parts, 'glove_' + s)
    mod = obj.modifiers.new('remesh', 'REMESH')
    mod.mode = 'VOXEL'
    mod.voxel_size = 0.0022
    apply_modifier(obj, mod)
    smooth_mesh(obj, 4, 0.5, -0.45)
    return obj


def gloves(j):
    out = []
    for s, side in SIDES.items():
        wrist, axes = glove_frame(j, s, side)
        obj = fist(s, side)
        decimate(obj, 2300)
        obj.data.shade_smooth()
        set_co(obj, wrist + get_co(obj) @ axes)
        if np.linalg.det(axes) < 0:
            obj.data.flip_normals()
        obj['part'] = 'glove'
        obj['side'] = side
        rigid(obj, {'hand_' + s: 1.0})
        smart_uv(obj)
        out.append(obj)

        n = 26
        profile = [(-0.012, 0.035, 0.028), (-0.108, 0.051, 0.047), (-0.114, 0.056, 0.052), (-0.104, 0.060, 0.056),
                   (-0.070, 0.056, 0.051), (-0.038, 0.049, 0.043), (-0.026, 0.043, 0.036), (-0.008, 0.046, 0.035),
                   (0.012, 0.043, 0.030)]
        rings = [ring(wrist + x * axes[0], axes[1], axes[2], superellipse(n, a, b, 2.2)) for x, a, b in profile]
        cuff = loft('gauntlet_' + s, rings, part='gauntlet', flip=np.linalg.det(axes) < 0, sharp_angle=50)
        along = (get_co(cuff) - wrist) @ axes[0]
        hand = smoothstep(-0.07, 0.0, along)
        set_weights(cuff, ['forearm_' + s, 'hand_' + s], np.c_[1 - hand, hand])
        out.append(cuff)
        band = [ring(wrist + x * axes[0], axes[1], axes[2], superellipse(n, a, b, 2.2))
                for x, a, b in ((-0.040, 0.050, 0.044), (-0.037, 0.0535, 0.048), (-0.026, 0.049, 0.042),
                                (-0.023, 0.044, 0.037))]
        strap = loft('cinch_' + s, band, part='strap', flip=np.linalg.det(axes) < 0)
        tab = box('tab_' + s, wrist - 0.032 * axes[0] - 0.047 * axes[2], (0.02, 0.028, 0.007),
                  axes=axes, part='strap')
        out += [rigid(o, {'forearm_' + s: 0.4, 'hand_' + s: 0.6}) for o in (strap, tab)]
    return out


def smart_uv(obj):
    bpy.context.view_layer.objects.active = obj
    for o in bpy.context.view_layer.objects:
        o.select_set(o == obj)
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.uv.smart_project(angle_limit=np.radians(66), island_margin=0.01, correct_aspect=True,
                             scale_to_bounds=False)
    bpy.ops.object.mode_set(mode='OBJECT')
    me = obj.data
    uv = np.empty(len(me.loops) * 2, np.float32)
    me.uv_layers.active.data.foreach_get('uv', uv)
    area3d = sum(p.area for p in me.polygons)
    tri = uv.reshape(-1, 2)
    area2d = 0.0
    for p in me.polygons:
        q = tri[list(p.loop_indices)]
        area2d += 0.5 * abs(np.dot(q[:, 0], np.roll(q[:, 1], 1)) - np.dot(q[:, 1], np.roll(q[:, 0], 1)))
    me.uv_layers.active.data.foreach_set('uv', uv * np.float32(np.sqrt(area3d / max(area2d, 1e-9))))


BOOT_SECTIONS = [(-0.083, 0.036, 0.020, 0.095), (-0.072, 0.052, 0.018, 0.140), (-0.040, 0.058, 0.018, 0.172),
                 (0.005, 0.059, 0.018, 0.176), (0.045, 0.057, 0.018, 0.150), (0.085, 0.057, 0.018, 0.120),
                 (0.130, 0.056, 0.018, 0.098), (0.175, 0.054, 0.018, 0.086), (0.205, 0.047, 0.020, 0.074),
                 (0.220, 0.032, 0.026, 0.060)]


def boot_top(y):
    ys, top = [s[0] for s in BOOT_SECTIONS], [s[3] for s in BOOT_SECTIONS]
    return np.interp(y, ys, top)


def boot_half(y):
    return np.interp(y, [s[0] for s in BOOT_SECTIONS], [s[1] for s in BOOT_SECTIONS])


def strap_over(name, o, y, z_lo, lift, width, part):
    hw, top = boot_half(y) + lift, boot_top(y) + lift
    mid = (top + 0.018) / 2
    angles = np.linspace(-0.25, np.pi + 0.25, 15)
    rings = []
    for dy, dz in ((-width / 2, 0.0), (-width / 2 + 0.002, 0.004), (width / 2 - 0.002, 0.004), (width / 2, 0.0)):
        c, s = np.cos(angles), np.sin(angles)
        x = (hw + dz) * np.sign(c) * np.abs(c) ** (2 / 3)
        z = mid + (top + dz - mid) * np.sign(s) * np.abs(s) ** (2 / 3)
        rings.append(o + np.c_[x, np.full(len(angles), y + dy), np.maximum(z, z_lo)])
    return loft(name, rings, closed=False, part=part, flip=True)


def cuff_ring(o, z, rx, ry, grow=0.0, n=28):
    cy = np.interp(z, [0.09, 0.36], [-0.008, 0.022])
    return ring(o + [0, cy, z], (1, 0, 0), (0, 1, 0), superellipse(n, rx + grow, ry + grow, 2.3))


def cuff_size(z):
    return np.interp(z, [0.09, 0.17, 0.25, 0.36], [0.060, 0.064, 0.064, 0.068]), \
        np.interp(z, [0.09, 0.17, 0.25, 0.36], [0.082, 0.080, 0.072, 0.072])


def boots(j):
    out = []
    for s, side in SIDES.items():
        o = np.array([j['ankle_' + s][0], j['ankle_' + s][1], BOOT_Z])
        foot = []
        rings = [ring(o + [0, y, (z0 + z1) / 2], (1, 0, 0), (0, 0, 1), superellipse(26, w, (z1 - z0) / 2, 3.0))
                 for y, w, z0, z1 in BOOT_SECTIONS]
        foot.append(loft('shell', rings, cap_start=True, cap_end=True, part='shell', flip=True, sharp_angle=60))
        sole = [ring(o + [0, y, z], (1, 0, 0), (0, 0, 1), superellipse(20, w + 0.003, h, 4.0))
                for y, w, z, h in ((-0.088, 0.036, 0.017, 0.012), (-0.078, 0.052, 0.015, 0.015), (0.0, 0.058, 0.016, 0.012),
                                   (0.10, 0.055, 0.016, 0.012), (0.195, 0.052, 0.016, 0.013), (0.224, 0.034, 0.02, 0.011))]
        foot.append(loft('sole', sole, cap_start=True, cap_end=True, part='sole', flip=True, sharp_angle=45))
        foot.append(box('toe_lug', o + [0, 0.229, 0.018], (0.066, 0.022, 0.018), part='sole'))
        foot.append(box('heel_lug', o + [0, -0.092, 0.02], (0.062, 0.022, 0.022), part='sole'))
        for k, y in enumerate((0.05, 0.108)):
            foot.append(strap_over('buckle_strap', o, y, 0.045, 0.0025, 0.014, 'buckle'))
            top = boot_top(y)
            foot.append(box('lever', o + [side * 0.018, y, top + 0.011], (0.058, 0.017, 0.009), part='buckle'))
            foot.append(box('catch', o + [-side * 0.026, y, top + 0.006], (0.014, 0.022, 0.009), part='metal'))
        out += [rigid(x, {'foot_' + s: 1.0}) for x in foot]

        upper = []
        zs = [0.092, 0.11, 0.15, 0.20, 0.25, 0.30, 0.355, 0.362, 0.352, 0.30]
        grows = [-0.004, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.004, -0.009, -0.01]
        rings = [cuff_ring(o, z, *cuff_size(z), grow=g) for z, g in zip(zs, grows)]
        upper.append(loft('cuff', rings, part='shell', sharp_angle=60))
        for z in (0.152, 0.212):
            rx, ry = cuff_size(z)
            band = [cuff_ring(o, z + dz, rx, ry, g) for dz, g in ((-0.009, 0.0), (-0.007, 0.0045), (0.007, 0.0045), (0.009, 0.0))]
            upper.append(loft('cuff_strap', band, part='buckle'))
            cy = np.interp(z, [0.09, 0.36], [-0.008, 0.022])
            a = 0.75 * side
            p = o + [np.sin(a) * (rx + 0.008), cy + np.cos(a) * (ry + 0.008), z]
            axes = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
            upper.append(box('cuff_lever', p, (0.046, 0.009, 0.015), axes=axes, part='buckle'))
            upper.append(box('cuff_catch', p - axes[0] * 0.034 * side, (0.012, 0.010, 0.02), axes=axes, part='metal'))
        rx, ry = cuff_size(0.33)
        band = [cuff_ring(o, 0.33 + dz, rx, ry, g) for dz, g in ((-0.02, 0.0), (-0.018, 0.005), (0.018, 0.005), (0.02, 0.0))]
        upper.append(loft('power_strap', band, part='strap'))
        tongue = [ring(o + [0, y, z], (1, 0, 0), (0, unit([0, 0.3, -1])[1], 0.0), superellipse(12, w, 0.008, 3.0))
                  for y, z, w in ((0.062, 0.135, 0.028), (0.073, 0.2, 0.033), (0.086, 0.28, 0.036), (0.098, 0.355, 0.034))]
        upper.append(loft('tongue', tongue, cap_start=True, cap_end=True, part='buckle'))
        for part in upper:
            z = get_co(part)[:, 2] - BOOT_Z
            shin = smoothstep(0.13, 0.25, z)
            set_weights(part, ['foot_' + s, 'shin_' + s], np.c_[1 - shin, shin])
        out += upper
    return out


def helmet_edge(a):
    return np.interp(np.abs(a), [0, 0.55, 0.95, 1.25, 1.55, 1.9, 2.2, 2.7, np.pi],
                     [1.803, 1.800, 1.783, 1.718, 1.694, 1.712, 1.735, 1.722, 1.718])


def helmet_point(a, phi, grow=0.0):
    r = HELMET_R + np.asarray(grow)[..., None]
    s = np.where(phi <= np.pi / 2, np.sin(phi), 1 - 0.16 * (phi - np.pi / 2) ** 2)
    z = np.where(phi <= np.pi / 2, HELMET_C[2] + r[..., 2] * np.cos(phi),
                 HELMET_C[2] - r[..., 2] * (phi - np.pi / 2) * 0.95)
    return np.stack([HELMET_C[0] + r[..., 0] * s * np.sin(a), HELMET_C[1] + r[..., 1] * s * np.cos(a), z], -1)


def helmet_phi(z):
    u = (z - HELMET_C[2]) / HELMET_R[2]
    return np.where(u >= 0, np.arccos(np.clip(u, -1, 1)), np.pi / 2 - u / 0.95)


def on_helmet(a, z, grow=0.0):
    return helmet_point(np.asarray(a), helmet_phi(np.asarray(z)), grow)


def helmet():
    n, rows = 52, 17
    a = np.linspace(-np.pi, np.pi, n, endpoint=False)
    edge = helmet_phi(helmet_edge(a))
    rings = []
    for f in np.linspace(0.085, 1.0, rows):
        ridge = 0.0028 * np.exp(-((a / 0.13) ** 2)) * (f < 0.97) + 0.0016 * np.exp(-(((np.abs(a) - 0.62) / 0.08) ** 2))
        rings.append(helmet_point(a, edge * f, ridge))
    shell = loft('helmet', rings, part='helmet', cap_start=True, flip=False, sharp_angle=50)
    lining = [helmet_point(a, edge * f, -0.009) for f in (1.0, 0.82, 0.62)]
    lip = [helmet_point(a, edge, 0.0), helmet_point(a, edge * 1.012, -0.001), helmet_point(a, edge * 1.008, -0.007)]
    rim = loft('rim', lip + lining, part='rubber', flip=False, sharp_angle=60)
    parts = [shell, rim]
    for side in (-1, 1):
        pad = []
        for k, (grow, sc) in enumerate(((0.002, 1.0), (0.008, 0.86), (0.010, 0.55))):
            t = np.linspace(0, 2 * np.pi, 18, endpoint=False)
            az = side * (1.55 + 0.30 * sc * np.cos(t))
            z = 1.729 + 0.036 * sc * np.sin(t)
            pad.append(on_helmet(az, z, grow))
        parts.append(loft('earpad', pad, part='rubber', cap_end=True, flip=side > 0, sharp_angle=60))
    mount_base = helmet_point(np.array(0.0), np.array(0.58))
    normal = unit(mount_base - HELMET_C)
    axes = np.array([[1, 0, 0], unit(np.cross(normal, [1, 0, 0])), normal])
    parts.append(box('mount_plate', mount_base + normal * 0.004, (0.05, 0.058, 0.009), axes=axes, part='rubber'))
    parts.append(box('mount_neck', mount_base + normal * 0.012, (0.02, 0.022, 0.012), axes=axes, part='rubber'))
    parts.append(box('mount_block', mount_base + normal * 0.022, (0.038, 0.03, 0.012), axes=axes, part='rubber'))
    for x in (-0.008, 0.008):
        parts.append(box('mount_prong', mount_base + normal * 0.0295 + [x, 0, 0], (0.005, 0.016, 0.006), axes=axes,
                         part='rubber', bevel=0.0015))
    return [rigid(p, {'head': 1.0}) for p in parts]


def lens_outline(n=56):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    c, s = np.cos(t), np.sin(t)
    x = 0.094 * np.sign(c) * np.abs(c) ** 0.62
    z = 0.043 * np.sign(s) * np.abs(s) ** 0.7
    z = np.where(z < 0, z + 0.022 * np.exp(-((x / 0.021) ** 2)), z)
    return np.c_[x, z]


def lens_y(x, z):
    return 0.190 - 6.6 * x * x - 2.0 * x ** 4 * 100 - 3.0 * (z - 0.004) ** 2


def lens_point(x, z, lift=0.0):
    return np.stack([x, lens_y(x, z) + lift, LENS_Z + z], -1)


def goggles():
    outline = lens_outline()
    center = np.array([0.0, 0.0])
    rings = []
    for f in (1.0, 0.86, 0.66, 0.44, 0.22, 0.05):
        q = center + (outline - center) * f + [0, 0.006 * (1 - f)]
        rings.append(lens_point(q[:, 0], q[:, 1], 0.0012 * (1 - f * f)))
    lens = loft('lens', rings, part='lens', cap_end=True, flip=True, sharp_angle=70)
    frame = []
    for grow, lift in ((0.97, -0.001), (1.0, 0.004), (1.07, 0.004), (1.11, -0.002), (1.12, -0.014), (1.06, -0.028)):
        q = outline * [grow, 1 + (grow - 1) * 1.9]
        frame.append(lens_point(q[:, 0], q[:, 1], lift))
    rim = loft('goggle_frame', frame, part='frame', flip=False, sharp_angle=55)
    parts = [lens, rim]

    strap_rows = []
    for dz, grow in ((-0.022, 0.003), (-0.019, 0.0065), (0.019, 0.0065), (0.022, 0.003)):
        az = np.r_[np.linspace(0.86, np.pi, 24), np.linspace(-np.pi, -0.86, 24)[1:]]
        z = np.interp(np.abs(az), [0.86, 1.3, np.pi], [1.757, 1.768, 1.752]) + dz
        strap_rows.append(on_helmet(az, z, grow))
    parts.append(loft('goggle_strap', strap_rows, closed=False, part='band', flip=True))
    for side in (-1, 1):
        a = side * 0.9
        p = on_helmet(a, 1.757, 0.006)
        out = unit((p - HELMET_C) * [1, 1, 0])
        axes = np.array([unit(np.cross([0, 0, 1], out)), [0, 0, 1], out])
        parts.append(box('goggle_hinge', p, (0.018, 0.05, 0.014), axes=axes, part='frame'))
    patch = [on_helmet(np.linspace(1.75, 2.12, 8), np.interp(np.linspace(1.75, 2.12, 8), [1.3, np.pi], [1.768, 1.752]) + dz, 0.0078)
             for dz in (-0.013, 0.013)]
    parts.append(loft('strap_patch', patch, closed=False, part='patch', flip=True))
    return [rigid(p, {'head': 1.0}) for p in parts]
