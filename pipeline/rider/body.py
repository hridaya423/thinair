import bpy
import numpy as np
from mathutils import Vector

from lib import get_co, set_co, edges_of, laplacian, link, set_weights, smoothstep, unit

HEIGHT = 1.78
SOLE_Z = 0.09
FOOT_X = 0.11
ARM_DROP = np.radians(40)

SIDES = {'L': -1.0, 'R': 1.0}
LIMB_BONES = ['clavicle', 'upperarm', 'forearm', 'hand', 'thigh', 'shin', 'foot', 'ski']
BONES = ['root', 'hips', 'spine', 'chest', 'neck', 'head'] + [f'{b}_{s}' for s in SIDES for b in LIMB_BONES]

TORSO, NECK, HEAD, UPPER, FORE, HAND, THIGH, SHIN, FOOT = range(9)
FACE_SETS = {TORSO: (1, 19, 18), NECK: (22,), HEAD: (17, 7, 8, 2, 3, 4, 5), UPPER: (20, 21), FORE: (11, 12),
             HAND: (9, 10), THIGH: (23, 24), SHIN: (15, 16)}


def load_base(blend):
    with bpy.data.libraries.load(blend) as (src, dst):
        dst.objects = ['GEO-body_male_realistic']
    obj = link(dst.objects[0])
    obj.name = 'body'
    obj.modifiers.clear()
    obj.location = (0, 0, 0)
    bpy.context.view_layer.update()
    co = get_co(obj)
    co *= HEIGHT / (co[:, 2].max() - co[:, 2].min())
    co[:, 2] -= co[:, 2].min()
    co[:, :2] *= -1
    set_co(obj, co)
    return obj


def regions_of(obj):
    me = obj.data
    face_set = np.zeros(len(me.polygons), np.int32)
    me.attributes['.sculpt_face_set'].data.foreach_get('value', face_set)
    lookup = {s: r for r, sets in FACE_SETS.items() for s in sets}
    face_region = np.array([lookup.get(s, HAND if p.center.z > 0.5 else FOOT)
                            for s, p in zip(face_set, me.polygons)])
    per_vert = [set() for _ in me.vertices]
    for p, r in zip(me.polygons, face_region):
        for v in p.vertices:
            per_vert[v].add(int(r))
    return face_region, per_vert


def find_joints(co, per_vert):
    def seam(a, b, side):
        ids = [i for i, r in enumerate(per_vert) if a in r and b in r and co[i, 0] * side > 0]
        return co[ids].mean(0)

    j = {'neck': np.array([0.0, 0.0, 1.50]), 'head': np.array([0.0, 0.028, 1.622])}
    for s, side in SIDES.items():
        j['shoulder_' + s] = seam(TORSO, UPPER, side) + [0, 0, 0.025]
        j['elbow_' + s] = seam(UPPER, FORE, side)
        j['wrist_' + s] = seam(FORE, HAND, side)
        j['knee_' + s] = seam(THIGH, SHIN, side)
        j['ankle_' + s] = seam(SHIN, FOOT, side)
        j['hip_' + s] = np.array([side * 0.095, 0.0, 0.935])
    return j


def base_weights(co, per_vert, j, edges):
    z, x = co[:, 2], co[:, 0]
    n = len(co)
    w = {b: np.zeros(n) for b in BONES}
    low = 1 - smoothstep(0.99, 1.13, z)
    high = smoothstep(1.16, 1.32, z)
    torso = {'hips': low, 'spine': np.clip(1 - low - high, 0, 1), 'chest': high}
    jaw_z = z + 0.6 * np.maximum(co[:, 1] - j['head'][1], 0)
    upper = smoothstep(0.13, 0.07, np.abs(x))
    head_up = smoothstep(j['head'][2] - 0.045, j['head'][2] + 0.012, jaw_z) * upper
    neck_up = np.clip(smoothstep(j['neck'][2] - 0.035, j['neck'][2] + 0.035, z) * upper - head_up, 0, 1)
    limb_total = np.zeros(n)

    for s, side in SIDES.items():
        mine = x * side > 0
        sh, el, wr = j['shoulder_' + s], j['elbow_' + s], j['wrist_' + s]
        arm_part = mine & np.array([bool(r & {UPPER, FORE, HAND}) for r in per_vert])
        d_upper = unit(el - sh)
        d_fore = unit(wr - el)
        along = (co - sh) @ d_upper
        amount = smoothstep(-0.07, 0.09, along)
        near = smoothstep(0.19, 0.08, np.linalg.norm(co - sh, axis=1))
        torso_like = mine & np.array([TORSO in r for r in per_vert])
        arm = np.where(arm_part, amount, np.where(torso_like, amount * near, 0.0))
        fore = smoothstep(-0.05, 0.05, (co - el) @ d_fore) * arm_part
        hand = smoothstep(-0.03, 0.02, (co - wr) @ d_fore) * arm_part
        w['upperarm_' + s] += arm * (1 - fore)
        w['forearm_' + s] += arm * fore * (1 - hand)
        w['hand_' + s] += arm * fore * hand

        hip, knee, ankle = j['hip_' + s], j['knee_' + s], j['ankle_' + s]
        leg_part = mine & np.array([bool(r & {SHIN, FOOT}) for r in per_vert])
        hip_part = mine & np.array([bool(r & {THIGH, TORSO}) for r in per_vert]) & (z < 1.08)
        d_thigh = unit(knee - hip)
        t = (co - hip) @ d_thigh
        back = smoothstep(0.02, -0.08, co[:, 1])
        leg_amount = smoothstep(-0.075 - 0.02 * back, 0.085 + 0.07 * back, t)
        leg_amount *= smoothstep(-0.015, 0.06, np.abs(x) + np.maximum(t, 0))
        leg = np.where(leg_part, 1.0, np.where(hip_part, leg_amount, 0.0))
        shin = smoothstep(-0.055, 0.055, (co - knee) @ unit(ankle - knee)) * (z < knee[2] + 0.12)
        foot = smoothstep(-0.025, 0.025, (co - ankle) @ unit(ankle - knee)) * (z < ankle[2] + 0.1)
        w['thigh_' + s] += leg * (1 - shin)
        w['shin_' + s] += leg * shin * (1 - foot)
        w['foot_' + s] += leg * shin * foot
        limb_total += arm + leg

        clav = smoothstep(0.03, 0.15, np.abs(x)) * smoothstep(1.29, 1.42, z) * mine
        w['clavicle_' + s] += clav * 0.65 * np.clip(1 - arm, 0, 1) * np.array([TORSO in r or UPPER in r for r in per_vert])

    rest = np.clip(1 - limb_total, 0, 1)
    clav_total = w['clavicle_L'] + w['clavicle_R']
    body = rest * np.clip(1 - clav_total / np.maximum(rest, 1e-6), 0, 1)
    for s in SIDES:
        w['clavicle_' + s] = np.minimum(w['clavicle_' + s], rest)
    w['head'] += body * head_up
    w['neck'] += body * neck_up
    for name, part in torso.items():
        w[name] += body * np.clip(1 - head_up - neck_up, 0, 1) * part

    arr = np.stack([w[b] for b in BONES], 1)
    arr /= np.maximum(arr.sum(1, keepdims=True), 1e-9)
    for _ in range(5):
        arr += laplacian(arr, edges, n) * 0.5
    return arr / np.maximum(arr.sum(1, keepdims=True), 1e-9)


def align(a, b):
    return np.array(Vector(a).rotation_difference(Vector(b)).to_matrix())


def rest_pose(j):
    moves = {}
    posed = dict(j)
    for s, side in SIDES.items():
        sh, el, wr = j['shoulder_' + s], j['elbow_' + s], j['wrist_' + s]
        down = np.array([side * np.cos(ARM_DROP), 0.0, -np.sin(ARM_DROP)])
        ru = align(el - sh, down)
        rf = align(wr - el, unit(down + [0, 0.07, 0]))
        el2 = sh + ru @ (el - sh)
        wr2 = el2 + rf @ (wr - el)
        moves['upperarm_' + s] = (ru, sh, sh)
        moves['forearm_' + s] = (rf, el, el2)
        moves['hand_' + s] = (rf, wr, wr2)
        posed['elbow_' + s], posed['wrist_' + s] = el2, wr2

        hip, knee, ankle = j['hip_' + s], j['knee_' + s], j['ankle_' + s]
        lt, ls = np.linalg.norm(knee - hip), np.linalg.norm(ankle - knee)
        target = np.array([side * FOOT_X, ankle[1], 0.0])
        drop = np.sqrt((lt + ls) ** 2 - np.sum((target[:2] - hip[:2]) ** 2))
        target[2] = hip[2] - drop
        axis = unit(target - hip)
        rt = align(knee - hip, unit(axis + [0, 0.006, 0]))
        knee2 = hip + rt @ (knee - hip)
        rs = align(ankle - knee, target - knee2)
        ankle2 = knee2 + rs @ (ankle - knee)
        moves['thigh_' + s] = (rt, hip, hip)
        moves['shin_' + s] = (rs, knee, knee2)
        moves['foot_' + s] = (np.eye(3), ankle, ankle2)
        posed['knee_' + s], posed['ankle_' + s] = knee2, ankle2
    return moves, posed


def apply_pose(co, w, moves, j):
    out = np.zeros_like(co)
    for i, bone in enumerate(BONES):
        r, pivot, to = moves.get(bone, (np.eye(3), np.zeros(3), np.zeros(3)))
        moved = (co - pivot) @ r.T + to
        out += w[:, i:i + 1] * moved
    return out


def parallel_feet(co, per_vert, j):
    for s, side in SIDES.items():
        ids = np.array([i for i, r in enumerate(per_vert) if FOOT in r and co[i, 0] * side > 0])
        ankle = j['ankle_' + s]
        rel = co[ids] - ankle
        toe = rel[rel[:, 1] > np.percentile(rel[:, 1], 85)].mean(0)
        a = np.arctan2(toe[0], toe[1])
        c, sn = np.cos(a), np.sin(a)
        co[ids] = rel @ np.array([[c, -sn, 0], [sn, c, 0], [0, 0, 1]]).T + ankle
    return co


def build_body(blend):
    obj = load_base(blend)
    face_region, per_vert = regions_of(obj)
    co = get_co(obj)
    edges = edges_of(obj)
    joints = find_joints(co, per_vert)
    w = base_weights(co, per_vert, joints, edges)
    moves, posed = rest_pose(joints)
    co = apply_pose(co, w, moves, joints)
    co = parallel_feet(co, per_vert, posed)
    lift = SOLE_Z - min(co[:, 2].min(), 0)
    co[:, 2] += lift
    posed = {k: v + [0, 0, lift] for k, v in posed.items()}
    set_co(obj, co)
    set_weights(obj, BONES, w)
    attr = obj.data.attributes.new('region', 'INT', 'FACE')
    attr.data.foreach_set('value', face_region.astype(np.int32))
    return obj, posed
