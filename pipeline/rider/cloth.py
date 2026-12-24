import bpy
import bmesh
import numpy as np
from mathutils import Vector

from body import TORSO, NECK, UPPER, FORE, THIGH, SHIN, BONES, SIDES
from lib import (bvh_of, duplicate, edges_of, laplacian, set_weights, get_co, set_co, smooth_mesh, subdivide, smoothstep, unit, weights_array,
                 get_normals, boundary_verts, noise, fbm)

HEM = 0.935
WAIST_TOP = 1.19
TROUSER_HEM = 0.262
BELT_Z = 1.14

TORSO_PROFILE = np.array([
    [0.90, 0.200, 0.150, 0.160], [0.97, 0.198, 0.148, 0.156], [1.06, 0.184, 0.140, 0.138],
    [1.14, 0.172, 0.130, 0.128], [1.22, 0.178, 0.134, 0.134], [1.32, 0.202, 0.148, 0.146],
    [1.42, 0.216, 0.150, 0.150], [1.50, 0.205, 0.134, 0.138], [1.57, 0.145, 0.100, 0.106],
    [1.64, 0.078, 0.072, 0.082]])
PELVIS_PROFILE = np.array([
    [0.88, 0.150, 0.110, 0.130], [0.96, 0.174, 0.126, 0.142], [1.04, 0.170, 0.128, 0.126],
    [1.13, 0.156, 0.118, 0.110], [1.22, 0.158, 0.118, 0.112]])
ARM_RADIUS = ((0.0, 0.086), (0.25, 0.076), (0.5, 0.066), (0.62, 0.064), (0.8, 0.060), (1.0, 0.046))
LEG_RADIUS = ((0.0, 0.104), (0.22, 0.100), (0.5, 0.084), (0.68, 0.087), (0.85, 0.099), (1.0, 0.093))


def select_faces(body, name, keep):
    obj = duplicate(body, name)
    region = np.zeros(len(obj.data.polygons), np.int32)
    obj.data.attributes['region'].data.foreach_get('value', region)
    drop = {i for i in range(len(region)) if not keep(region[i], obj.data.polygons[i].center)}
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.faces.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[bm.faces[i] for i in drop], context='FACES')
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    return obj


def cut(obj, point, normal, where=lambda c: True):
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    faces = [f for f in bm.faces if where(f.calc_center_median())]
    geom = list(faces) + list({e for f in faces for e in f.edges}) + list({v for f in faces for v in f.verts})
    bmesh.ops.bisect_plane(bm, geom=geom, plane_co=Vector(point), plane_no=Vector(normal), clear_outer=True,
                           dist=0.0005)
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()


def keep_largest(obj):
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    seen, islands = set(), []
    for v in bm.verts:
        if v in seen:
            continue
        stack, island = [v], []
        seen.add(v)
        while stack:
            a = stack.pop()
            island.append(a)
            for e in a.link_edges:
                b = e.other_vert(a)
                if b not in seen:
                    seen.add(b)
                    stack.append(b)
        islands.append(island)
    islands.sort(key=len, reverse=True)
    bmesh.ops.delete(bm, geom=[v for island in islands[1:] for v in island], context='VERTS')
    bm.to_mesh(obj.data)
    bm.free()


def profile_radius(table, z, dx, dy):
    hw, front, back = (np.interp(z, table[:, 0], table[:, i]) for i in (1, 2, 3))
    depth = np.where(dy > 0, front, back)
    n = 2.5
    return (np.abs(dx / hw) ** n + np.abs(dy / depth) ** n) ** (-1 / n)


def spine_center(z):
    return np.interp(z, [0.9, 1.06, 1.16, 1.31, 1.46, 1.57, 1.67], [0.002, 0.016, 0.036, 0.022, 0.012, -0.008, -0.004])


def torso_target(co, table, min_gap):
    cy = spine_center(co[:, 2])
    d = np.c_[co[:, 0], co[:, 1] - cy]
    r = np.linalg.norm(d, axis=1)
    dirs = d / np.maximum(r, 1e-6)[:, None]
    want = profile_radius(table, co[:, 2], dirs[:, 0], dirs[:, 1])
    new = np.maximum(r + min_gap, want)
    out = co.copy()
    out[:, 0] = dirs[:, 0] * new
    out[:, 1] = cy + dirs[:, 1] * new
    return out


def limb_target(co, a, b, c, table, min_gap, sag=0.0):
    best_d = np.full(len(co), 1e9)
    point = np.zeros_like(co)
    param = np.zeros(len(co))
    la, lb = np.linalg.norm(b - a), np.linalg.norm(c - b)
    for start, end, offset, length in ((a, b, 0.0, la), (b, c, la, lb)):
        axis = end - start
        t = np.clip((co - start) @ axis / (axis @ axis), 0, 1)
        p = start + t[:, None] * axis
        d = np.linalg.norm(co - p, axis=1)
        closer = d < best_d
        best_d = np.where(closer, d, best_d)
        point[closer] = p[closer]
        param[closer] = (offset + t[closer] * length) / (la + lb)
    r = np.maximum(best_d, 1e-6)
    dirs = (co - point) / r[:, None]
    ts, rs = zip(*table)
    want = np.interp(param, ts, rs)
    want = want + sag * np.clip(-dirs[:, 2], 0, 1) * np.sin(np.pi * np.clip(param, 0, 1))
    return point + dirs * np.maximum(r + min_gap, want)[:, None], param


def even_out(obj, mask, iterations):
    shaped = bvh_of(obj)
    co = get_co(obj)
    edges = edges_of(obj)
    mask = mask.copy()
    mask[boundary_verts(obj)] = 0
    for _ in range(iterations):
        co += laplacian(co, edges, len(co)) * mask[:, None] * 0.6
        for i in np.nonzero(mask > 0.05)[0]:
            co[i] = shaped.find_nearest(Vector(co[i]))[0]
    set_co(obj, co)


def shape_jacket(obj, j):
    co = get_co(obj)
    w = weights_array(obj, BONES)
    out = torso_target(co, TORSO_PROFILE, 0.012)
    arm_amount = np.zeros(len(co))
    for s in SIDES:
        arm = sum(w[:, BONES.index(f'{b}_{s}')] for b in ('upperarm', 'forearm', 'hand'))
        target, _ = limb_target(co, j['shoulder_' + s], j['elbow_' + s], j['wrist_' + s], ARM_RADIUS, 0.01, sag=0.02)
        blend = smoothstep(0.1, 0.75, arm)[:, None]
        out = out * (1 - blend) + target * blend
        arm_amount += arm
    set_co(obj, out)
    smooth_mesh(obj, 30, 0.55, -0.56)
    even_out(obj, smoothstep(1.24, 1.32, get_co(obj)[:, 2]) * smoothstep(0.23, 0.17, np.abs(get_co(obj)[:, 0])), 60)
    co = get_co(obj)
    torso = arm_amount < 0.25
    pushed = torso_target(co, TORSO_PROFILE * [1, 0.95, 0.95, 0.95], 0.0)
    co[torso] = co[torso] * 0.2 + pushed[torso] * 0.8
    set_co(obj, co)
    smooth_mesh(obj, 8, 0.5, -0.53)


def shape_trousers(obj, j):
    co = get_co(obj)
    w = weights_array(obj, BONES)
    out = torso_target(co, PELVIS_PROFILE, 0.01)
    legs = np.zeros(len(co))
    for s, side in SIDES.items():
        leg = sum(w[:, BONES.index(f'{b}_{s}')] for b in ('thigh', 'shin', 'foot'))
        hem = np.array([j['ankle_' + s][0], j['ankle_' + s][1] + 0.004, 0.2])
        target, _ = limb_target(co, j['hip_' + s], j['knee_' + s], hem, LEG_RADIUS, 0.008)
        target[:, 0] = side * np.maximum(side * target[:, 0], 0.006)
        blend = smoothstep(0.2, 0.8, leg)[:, None] * (co[:, 0:1] * side > 0)
        out = out * (1 - blend) + target * blend
        legs += leg * (co[:, 0] * side > 0)
    set_co(obj, out)
    smooth_mesh(obj, 14, 0.5, -0.53)
    co = get_co(obj)
    for s, side in SIDES.items():
        mine = (co[:, 0] * side > 0) & (co[:, 2] < 0.9)
        hem = np.array([j['ankle_' + s][0], j['ankle_' + s][1] + 0.004, 0.2])
        target, _ = limb_target(co[mine], j['hip_' + s], j['knee_' + s], hem, LEG_RADIUS, 0.0)
        blend = smoothstep(0.9, 0.8, co[mine, 2])[:, None]
        co[mine] = co[mine] * (1 - 0.7 * blend) + target * 0.7 * blend
        co[mine, 0] = side * np.maximum(side * co[mine, 0], 0.005)
    set_co(obj, co)
    smooth_mesh(obj, 4, 0.5, -0.53)


def make_jacket(body, j):
    obj = select_faces(body, 'jacket', lambda r, c: r in (TORSO, UPPER, FORE, NECK)
                       and (r in (UPPER, FORE) or HEM - 0.08 < c.z < j['neck'][2] + 0.045))
    keep_largest(obj)
    cut(obj, (0, 0, HEM), (0, 0, -1), where=lambda c: c.z < HEM + 0.1 and abs(c.x) < 0.25)
    for s, side in SIDES.items():
        d = unit(j['wrist_' + s] - j['elbow_' + s])
        cut(obj, j['wrist_' + s] - d * 0.03, d, where=lambda c, side=side: c.x * side > 0.3)
    keep_largest(obj)
    shape_jacket(obj, j)
    return obj


def make_trousers(body, j):
    obj = select_faces(body, 'trousers', lambda r, c: r in (TORSO, THIGH, SHIN) and c.z < WAIST_TOP + 0.05)
    keep_largest(obj)
    cut(obj, (0, 0, WAIST_TOP), (0, 0, 1), where=lambda c: c.z > 1.0)
    cut(obj, (0, 0, TROUSER_HEM), (0, 0, -1), where=lambda c: c.z < 0.5)
    keep_largest(obj)
    shape_trousers(obj, j)
    return obj


def collider_from(obj, name, shrink):
    col = duplicate(obj, name)
    co = get_co(col) - get_normals(col) * shrink
    set_co(col, co)
    col.modifiers.new('collision', 'COLLISION')
    col.collision.thickness_outer = 0.004
    col.collision.cloth_friction = 8
    return col


def simulate(obj, colliders, pin, offsets, frames=36, shrink=-0.03, bending=0.8):
    scene = bpy.context.scene
    group = obj.vertex_groups.new(name='pin')
    for i in np.nonzero(pin > 0.01)[0]:
        group.add([int(i)], float(pin[i]), 'REPLACE')
    obj.shape_key_add(name='Basis', from_mix=False)
    key = obj.shape_key_add(name='move', from_mix=False)
    moved = get_co(obj) + offsets
    key.data.foreach_set('co', moved.astype(np.float32).ravel())
    for frame, value in ((1, 0.0), (int(frames * 0.6), 1.0)):
        key.value = value
        key.keyframe_insert('value', frame=frame)
    mod = obj.modifiers.new('cloth', 'CLOTH')
    s = mod.settings
    s.quality = 8
    s.mass = 0.2
    s.air_damping = 3
    s.tension_stiffness = s.compression_stiffness = 18
    s.shear_stiffness = 8
    s.bending_stiffness = bending
    s.tension_damping = s.compression_damping = s.shear_damping = 12
    s.vertex_group_mass = 'pin'
    s.pin_stiffness = 1.0
    s.shrink_min = shrink
    c = mod.collision_settings
    c.distance_min = 0.004
    c.collision_quality = 4
    c.use_self_collision = False
    mod.point_cache.frame_start = 1
    mod.point_cache.frame_end = frames
    scene.gravity = (0, 0, -6.0)
    for frame in range(1, frames + 1):
        scene.frame_set(frame)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    result = bpy.data.meshes.new_from_object(obj.evaluated_get(depsgraph))
    scene.frame_set(1)
    obj.modifiers.remove(mod)
    obj.shape_key_clear()
    obj.animation_data_clear()
    co = np.empty(len(result.vertices) * 3, np.float32)
    result.vertices.foreach_get('co', co)
    bpy.data.meshes.remove(result)
    set_co(obj, co.reshape(-1, 3))
    obj.vertex_groups.remove(obj.vertex_groups['pin'])


def jacket_sim_setup(obj, j):
    co = get_co(obj)
    pin = np.zeros(len(co))
    offsets = np.zeros_like(co)
    edge = boundary_verts(obj)
    shoulders = smoothstep(1.50, 1.56, co[:, 2]) * (np.abs(co[:, 0]) < 0.24)
    pin = np.maximum(pin, shoulders)
    belt = smoothstep(0.035, 0.015, np.abs(co[:, 2] - BELT_Z)) * (np.abs(co[:, 0]) < 0.22)
    pin = np.maximum(pin, belt)
    radial = co - np.c_[np.zeros(len(co)), spine_center(co[:, 2]), co[:, 2]]
    offsets -= unit(radial) * (belt * 0.016)[:, None]
    hem = edge[co[edge, 2] < HEM + 0.02]
    pin[hem] = 1.0
    offsets[hem] -= unit(radial[hem]) * 0.006
    offsets[hem, 2] += 0.018
    for s in SIDES:
        wr, el = j['wrist_' + s], j['elbow_' + s]
        d = unit(wr - el)
        near = edge[np.linalg.norm(co[edge] - wr, axis=1) < 0.11]
        pin[near] = 1.0
        offsets[near] -= d * 0.02
        offsets[near] -= (co[near] - co[near].mean(0)) * 0.08
    return pin, offsets


def trouser_sim_setup(obj, j):
    co = get_co(obj)
    pin = smoothstep(1.07, 1.13, co[:, 2])
    offsets = np.zeros_like(co)
    edge = boundary_verts(obj)
    low = edge[co[edge, 2] < 0.4]
    pin[low] = 1.0
    offsets[low, 2] += 0.055
    return pin, offsets


def crease(s, wavelength, phase):
    a = 2 * np.pi * s / wavelength + phase
    return (np.sin(a) + 0.35 * np.sin(2 * a + 1.2) - 0.12 * np.cos(3 * a)) * 0.8


def around(co, origin, axis, ref):
    rel = co - origin
    along = rel @ axis
    radial = rel - along[:, None] * axis
    e1 = unit(np.asarray(ref, np.float64) - axis * np.dot(ref, axis))
    e2 = np.cross(axis, e1)
    ang = np.arctan2(radial @ e2, radial @ e1)
    return along, ang, np.linalg.norm(radial, axis=1)


def window(x, center, width):
    return np.exp(-((x - center) / width) ** 2)


def jacket_folds(co, j):
    n = noise(co, 0.09, 3)
    n2 = noise(co, 0.05, 11)
    h = np.zeros(len(co))
    for s, side in SIDES.items():
        sh, el, wr = j['shoulder_' + s], j['elbow_' + s], j['wrist_' + s]
        du, df = unit(el - sh), unit(wr - el)
        arm = smoothstep(0.16, 0.10, np.abs(co[:, 0] - side * 0.3) - 0.14) * (co[:, 0] * side > 0.17)
        along, ang, rad = around(co, el, unit(du + df), (0, 0.4, 1))
        on = arm * (rad < 0.13)
        phase = 1.7 * np.sin(ang + side) + 2.6 * n + side
        h += on * window(along, -0.005, 0.07) * crease(along + rad * np.cos(ang + 2 * n) * 0.7, 0.052, phase) * 0.0062 * (0.65 + 0.35 * np.cos(ang - 0.6))
        h += on * window(along, -0.17, 0.08) * crease(along + rad * np.sin(ang) * 0.9, 0.075, 2 * n2) * 0.0055
        along_w, ang_w, _ = around(co, wr, df, (0, 0, 1))
        cuff = arm * window(along_w, -0.09, 0.05)
        h += cuff * crease(along_w, 0.034, 2.5 * np.sin(ang_w) + 3 * n2) * 0.0035
        pit = sh + np.array([-side * 0.02, 0.0, -0.11])
        rel = co - pit
        dist = np.linalg.norm(rel, axis=1)
        theta = np.arctan2(rel[:, 2], rel[:, 0] * side)
        outer = smoothstep(abs(sh[0]) - 0.085, abs(sh[0]) - 0.02, co[:, 0] * side)
        h += outer * window(dist, 0.09, 0.055) * crease(theta * 0.11, 0.09, 2.2 * n) * 0.0048 * smoothstep(0.02, 0.06, dist)
    z = co[:, 2]
    body = smoothstep(0.24, 0.19, np.abs(co[:, 0]))
    wave = z + 0.035 * np.sin(co[:, 0] * 17) + 0.028 * n
    h += body * window(z, BELT_Z + 0.07, 0.05) * crease(wave, 0.05, 1.5 * n2) * 0.0075
    h += body * window(z, BELT_Z - 0.065, 0.04) * crease(wave - 0.3 * np.abs(co[:, 0]), 0.042, 2 * n2) * 0.0055
    h += body * window(z, 1.26, 0.09) * smoothstep(0.02, -0.08, co[:, 1]) * crease(z + np.abs(co[:, 0]) * 0.75, 0.09, 2 * n) * 0.0038
    h += fbm(co * [1, 1, 1.8], 0.085, 3, 5) * 0.0052
    belt_flat = 1 - 0.85 * window(z, BELT_Z, 0.028) * body
    return h * belt_flat


def trouser_folds(co, j):
    n = noise(co, 0.08, 23)
    n2 = noise(co, 0.045, 29)
    h = np.zeros(len(co))
    z = co[:, 2]
    for s, side in SIDES.items():
        hip, knee = j['hip_' + s], j['knee_' + s]
        mine = smoothstep(-0.004, 0.03, co[:, 0] * side)
        axis = unit(knee - hip)
        along, ang, _ = around(co, knee, axis, (0, 1, 0))
        rear = smoothstep(0.2, 1.0, -np.cos(ang))
        front = smoothstep(0.0, 1.0, np.cos(ang))
        h += mine * window(along, 0.0, 0.085) * rear * crease(along, 0.042, 2.4 * n + side) * 0.0095
        h += mine * window(along, -0.035, 0.09) * front * crease(along + 0.022 * np.sin(ang * 2), 0.062, 2.2 * n2) * 0.0062
        hem_along = z - TROUSER_HEM
        stack = mine * window(hem_along, 0.07, 0.07)
        h += stack * crease(z + 0.016 * np.sin(ang * 2 + side) + 0.012 * n, 0.048, 1.3 * n2) * 0.0105
        h += mine * window(z, 0.5 * (hip[2] + knee[2]), 0.13) * crease(along + 0.05 * np.sin(ang + side * 1.3), 0.11, 3 * n) * 0.0048
        rel = co - np.array([0.0, 0.0, hip[2] - 0.05])
        theta = np.arctan2(rel[:, 2], rel[:, 0] * side)
        dist = np.hypot(rel[:, 0], rel[:, 2])
        h += mine * window(dist, 0.11, 0.08) * front * crease(theta * 0.12, 0.07, 2.4 * n2) * 0.007
        buttock = smoothstep(0.0, -0.05, co[:, 1])
        h += mine * buttock * window(z, hip[2] - 0.1, 0.05) * crease(z + 0.4 * np.abs(co[:, 0] - side * 0.09), 0.048, 2 * n) * 0.0068
    h += fbm(co * [1, 1, 1.7], 0.075, 3, 31) * 0.0046
    return h


def hang_from_hips(garment, covered):
    co = get_co(garment)
    w = weights_array(garment, BONES)
    hips = BONES.index('hips')
    keep = 1 - covered * (0.82 - 0.27 * smoothstep(-0.02, 0.07, co[:, 1]))
    for s in SIDES:
        thigh = BONES.index('thigh_' + s)
        w[:, hips] += w[:, thigh] * (1 - keep)
        w[:, thigh] *= keep
    set_weights(garment, BONES, w)


def drape_weights(jacket, trousers, j):
    hang_from_hips(trousers, smoothstep(HEM - 0.045, HEM + 0.045, get_co(trousers)[:, 2]))
    hang_from_hips(jacket, np.ones(len(jacket.data.vertices)))
    co = get_co(jacket)
    w = weights_array(jacket, BONES)
    near = np.zeros(len(co))
    for s in SIDES:
        near = np.maximum(near, smoothstep(0.27, 0.15, np.linalg.norm(co - j['shoulder_' + s], axis=1)))
    edges = edges_of(jacket)
    for _ in range(45):
        w += laplacian(w, edges, len(w)) * near[:, None] * 0.6
    set_weights(jacket, BONES, w)


def push_out(obj, collider, gap):
    bvh = bvh_of(collider)
    co = get_co(obj)
    for i, p in enumerate(co):
        hit, normal, _, dist = bvh.find_nearest(Vector(p))
        depth = (Vector(p) - hit).dot(normal)
        if depth < gap and dist < 0.05:
            co[i] = p + np.array(normal) * (gap - depth)
    set_co(obj, co)


def displace(obj, height):
    set_co(obj, get_co(obj) + get_normals(obj) * height[:, None])


def build_garments(body, j):
    jacket = make_jacket(body, j)
    trousers = make_trousers(body, j)
    under = duplicate(body, 'under')
    cut(under, (0, 0, j['neck'][2]), (0, 0, 1))
    col_body = collider_from(under, 'col_body', 0.006)
    for obj, setup, shrink, bending in ((jacket, jacket_sim_setup, -0.012, 4.0), (trousers, trouser_sim_setup, -0.008, 4.0)):
        subdivide(obj, 1)
        pin, offsets = setup(obj, j)
        simulate(obj, [col_body], pin, offsets, shrink=shrink, bending=bending)
        subdivide(obj, 1)
        smooth_mesh(obj, 2, 0.5, -0.53)
        push_out(obj, under, 0.009)
        smooth_mesh(obj, 3, 0.5, -0.53)
    for o in (under, col_body):
        bpy.data.objects.remove(o, do_unlink=True)
    displace(jacket, jacket_folds(get_co(jacket), j) * 1.25)
    displace(trousers, trouser_folds(get_co(trousers), j) * 1.3)
    push_out(jacket, trousers, 0.01)
    smooth_mesh(jacket, 2, 0.4, -0.42)
    return jacket, trousers
