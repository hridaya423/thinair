"""Simulate the jacket sleeve on the arm of one pose and keep the grid in sleeve_<pose>.npz.

blender --background --factory-startup rig.blend --python sleeve.py -- --pose ski|flight --out DIR
"""
import argparse
import json
import os
import sys
import time

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from arm import TO_BLENDER, Arm, sleeve_rings
from lib import get_co, loft, mesh_object, noise, smoothstep, unit

AROUND, ALONG, STRIDE = 240, 300, 3
TOP, CUFF = -0.275, 0.205
SHELL = ((-0.275, 0.012), (-0.262, 0.045), (-0.235, 0.0625), (-0.19, 0.0640), (-0.05, 0.0610), (0.01, 0.0605), (0.07, 0.0580),
         (0.115, 0.0535), (0.137, 0.0497), (0.165, 0.0460), (0.205, 0.0380))
PADDING = 0.89
PINNED = (-0.215, 0.137)
SLACK = {'ski': 0.012, 'flight': 0.0055}
TWIST = {'ski': np.radians(24), 'flight': np.radians(50.4)}


def stations():
    return np.linspace(TOP, CUFF, ALONG)


def moves(pose):
    bones = json.load(open(f'{HERE}/sleeve_pose.json'))[pose]

    def quat(v):
        return Quaternion((v[3], v[0], v[1], v[2]))

    def move(name):
        b = bones[name]
        rot = TO_BLENDER @ np.array((quat(b['q']) @ quat(b['rq']).inverted()).to_matrix()) @ TO_BLENDER.T
        m = np.eye(4)
        m[:3, :3] = rot
        m[:3, 3] = TO_BLENDER @ b['p'] - rot @ (TO_BLENDER @ b['rp'])
        return m

    return {'upperarm': move('upperarm_L'), 'forearm': move('forearm_L')}


def eye(pose):
    return TO_BLENDER @ np.array(json.load(open(f'{HERE}/sleeve_pose.json'))[pose]['cam'])


def headwind(pose):
    b = json.load(open(f'{HERE}/sleeve_pose.json'))[pose]
    body = np.array(b['body']).reshape(4, 4).T[:3, :3]
    return unit(-(TO_BLENDER @ (body.T @ b['vel'])))


def arm_in(pose):
    arm = Arm({k: np.array(v) for k, v in bpy.context.scene['joints'].items()})
    arm.moves = moves(pose)
    return arm


def tube(arm, s, around=AROUND, scale=1.0):
    return np.concatenate(sleeve_rings(arm, s, np.interp(s, *zip(*SHELL)) * scale, around))


def quads(around, along):
    i, j = np.meshgrid(np.arange(along - 1), np.arange(around), indexing='ij')
    k = (j + 1) % around
    return np.stack([i * around + j, i * around + k, (i + 1) * around + k, (i + 1) * around + j], -1).reshape(-1, 4)


def half_bent(arm, amount):
    fore, upper = (Matrix(arm.moves[k][:3, :3]).to_quaternion() for k in ('forearm', 'upperarm'))
    m = np.eye(4)
    m[:3, :3] = np.array(fore.slerp(upper, amount).to_matrix())
    m[:3, 3] = arm.moves['forearm'][:3, :3] @ arm.elbow + arm.moves['forearm'][:3, 3] - m[:3, :3] @ arm.elbow
    return m


def spun(arm, rest, s, angle):
    centre = arm.elbow + s[:, None] * np.where(s[:, None] < 0, unit(arm.elbow - arm.shoulder), arm.fore)
    axis = unit(arm.elbow - arm.shoulder)
    r = rest - centre
    c, w = np.cos(angle)[:, None], np.sin(angle)[:, None]
    return centre + r * c + np.cross(axis, r) * w + axis * (r @ axis)[:, None] * (1 - c)


def animate(key, last):
    for frame, value in ((1, 0.0), (last, 1.0)):
        key.value = value
        key.keyframe_insert('value', frame=frame)
    for curve in key.id_data.animation_data.action.fcurves:
        for point in curve.keyframe_points:
            point.interpolation = 'LINEAR'


def cubic(grid, at, wrap):
    n = len(grid)
    i = np.floor(at).astype(int)
    f = (at - i)[(...,) + (None,) * (grid.ndim - 1)]
    a, b, c, d = (grid[(i + k) % n if wrap else np.clip(i + k, 0, n - 1)] for k in (-1, 0, 1, 2))
    return 0.5 * (2 * b + (c - a) * f + (2 * a - 5 * b + 4 * c - d) * f * f + (3 * b - a - 3 * c + d) * f ** 3)


def relax(grid, passes):
    for k in range(passes * 2):
        pull = (np.roll(grid, 1, 1) + np.roll(grid, -1, 1)) / 4 - grid / 2
        pull[1:-1] += (grid[2:] + grid[:-2]) / 4 - grid[1:-1] / 2
        grid = grid + pull * (0.5 if k % 2 == 0 else -0.52)
    return grid


def upsample(co, around, along, passes):
    grid = cubic(relax(co.reshape(along, around, 3), passes), np.linspace(0, along - 1, ALONG), False)
    grid = cubic(grid.transpose(1, 0, 2), np.arange(AROUND) * around / AROUND, True)
    return grid.transpose(1, 0, 2).reshape(-1, 3)


def cloth(name, pattern, target, pin, around, along, args, moving, frames, size):
    obj = mesh_object(name, pattern, quads(around, along))
    group = obj.vertex_groups.new(name='pin')
    for i in np.nonzero(pin > 0.01)[0]:
        group.add([int(i)], float(pin[i]), 'REPLACE')
    obj.shape_key_add(name='Basis', from_mix=False)
    obj.shape_key_add(name='move', from_mix=False).data.foreach_set('co', target.astype(np.float32).ravel())
    keys = obj.data.shape_keys.key_blocks
    animate(keys['move'], moving)
    mod = obj.modifiers.new('cloth', 'CLOTH')
    s, c = mod.settings, mod.collision_settings
    s.rest_shape_key = keys['Basis']
    s.quality = args.quality
    s.mass = args.mass * (size / 0.0048) ** 2
    s.air_damping = 1.0
    s.tension_stiffness = s.compression_stiffness = args.stretch
    s.shear_stiffness = args.shear
    s.bending_model = 'ANGULAR'
    s.bending_stiffness = args.bend
    s.bending_damping = args.damp
    s.tension_damping = s.compression_damping = s.shear_damping = args.damp
    s.vertex_group_mass = 'pin'
    s.use_pressure = True
    s.uniform_pressure_force = args.pressure
    c.distance_min = 0.0015
    c.collision_quality = 4
    c.use_self_collision = True
    c.self_distance_min = size * 0.6
    mod.point_cache.frame_start, mod.point_cache.frame_end = 1, frames
    scene = bpy.context.scene
    began = time.time()
    for frame in range(1, frames + 1):
        scene.frame_set(frame)
        if frame % 10 == 0:
            print(name, frame, f'{time.time() - began:.0f}s', flush=True)
    seen = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    out = get_co(seen)
    bpy.data.objects.remove(obj)
    return out


def run(args):
    scene = bpy.context.scene
    for o in list(scene.objects):
        bpy.data.objects.remove(o)
    arm = arm_in(args.pose)
    s = stations()
    twist, slack = TWIST[args.pose] * args.twist, SLACK[args.pose] * args.slack
    cut = arm_in(args.pose)
    cut.moves['upperarm'] = half_bent(arm, args.articulate)

    pad_s = np.linspace(TOP + 0.03, arm.length, 90)
    pad = loft('pad', sleeve_rings(arm, pad_s, np.interp(pad_s, *zip(*SHELL)) * PADDING - 0.0015, 48), cap_start=True, cap_end=True)
    rest = get_co(pad)
    pad.data.vertices.foreach_set('co', cut.posed(rest).astype(np.float32).ravel())
    pad.shape_key_add(name='Basis', from_mix=False)
    key = pad.shape_key_add(name='move', from_mix=False)
    key.data.foreach_set('co', arm.posed(rest).astype(np.float32).ravel())
    animate(key, args.settle)
    pad.modifiers.new('collision', 'COLLISION')
    pad.collision.thickness_outer = 0.0015
    pad.collision.cloth_friction = args.friction

    if args.wind:
        field = bpy.data.objects.new('wind', None)
        scene.collection.objects.link(field)
        field.rotation_mode = 'QUATERNION'
        field.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(Vector(headwind(args.pose)))
        field.location = arm.posed(arm.elbow[None])[0] - headwind(args.pose)
        with bpy.context.temp_override(object=field, active_object=field):
            bpy.ops.object.forcefield_toggle()
        field.field.type = 'WIND'
        field.field.strength = args.wind
        field.field.noise = args.wind * 0.15
        field.field.flow = 0
    scene.gravity = (0, 0, -9.81)

    def sheet(along, around):
        st = np.linspace(TOP, CUFF, along)
        flat = tube(arm, st, around)
        row = np.repeat(st, around)
        pattern = cut.posed(flat + unit(arm.elbow - arm.shoulder) * ((row - PINNED[1]) * slack * (row < PINNED[1]))[:, None])
        turn = twist * smoothstep(PINNED[1], PINNED[0], row)
        target = arm.posed(spun(arm, flat, row, turn))
        pin = np.maximum(smoothstep(PINNED[0] + 0.012, PINNED[0], row), smoothstep(PINNED[1] - 0.006, PINNED[1], row))
        return pattern, target, pin

    a, b = ALONG // args.coarse, AROUND // args.coarse
    pattern, target, pin = sheet(a, b)
    if args.resume:
        state = np.load(args.resume)['posed'].astype(float)
    else:
        state = cloth('coarse', pattern, target, pin, b, a, args, args.settle, args.settle + args.rest, 0.0016 * args.coarse)
    if not np.isfinite(state).all():
        raise RuntimeError('the cloth blew up')
    if not args.resume:
        np.savez_compressed(f'{args.out}/settled_{args.pose}{args.tag}.npz', posed=state.astype(np.float32))
    state = upsample(state, b, a, args.relax)
    np.savez_compressed(f'{args.out}/sleeve_{args.pose}{args.tag}.npz', posed=state.astype(np.float32))
    if args.look:
        look(arm, args, state, ALONG, AROUND)


def look(arm, args, state, along, around):
    scene = bpy.context.scene
    for o in list(scene.objects):
        bpy.data.objects.remove(o)
    sleeve = mesh_object('look', state, quads(around, along), sharp_angle=180)
    cuff_s = np.linspace(0.128, arm.length + 0.03, 20)
    cuff = loft('cuff', sleeve_rings(arm, cuff_s, np.interp(cuff_s, [0.128, 0.2, 0.28], [0.0545, 0.044, 0.04]), 64), cap_start=True, cap_end=True)
    co = arm.posed(get_co(cuff))
    cuff.data.vertices.foreach_set('co', co.astype(np.float32).ravel())
    for o, colour in ((sleeve, (0.52, 0.27, 0.035, 1)), (cuff, (0.03, 0.03, 0.035, 1))):
        m = bpy.data.materials.new(o.name)
        m.use_nodes = True
        m.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = colour
        m.node_tree.nodes['Principled BSDF'].inputs['Roughness'].default_value = 0.6
        o.data.materials.append(m)
    sun = bpy.data.objects.new('sun', bpy.data.lights.new('sun', 'SUN'))
    sun.data.energy, sun.data.angle = 4.0, 0.01
    sun.rotation_mode = 'QUATERNION'
    sun.rotation_quaternion = Vector((-0.3, -0.9, -0.42)).to_track_quat('-Z', 'Y')
    scene.collection.objects.link(sun)
    world = scene.world = bpy.data.worlds.new('sky')
    world.use_nodes = True
    world.node_tree.nodes['Background'].inputs['Color'].default_value = (0.5, 0.65, 0.9, 1)
    world.node_tree.nodes['Background'].inputs['Strength'].default_value = 0.7
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    scene.cycles.samples = 24
    scene.cycles.use_denoising = False
    scene.view_settings.view_transform = 'Standard'
    scene.render.resolution_x, scene.render.resolution_y = 760, 760
    mid = arm.posed((arm.elbow + arm.fore * 0.0)[None])[0]
    cam = bpy.data.objects.new('cam', bpy.data.cameras.new('cam'))
    cam.data.clip_start = 0.02
    scene.collection.objects.link(cam)
    scene.camera = cam
    for name, at, lens in (('eye', eye(args.pose), 34), ('top', mid + np.array([0.0, -0.1, 0.75]), 52)):
        z = unit(np.asarray(at) - mid)
        x = unit(np.cross([0, 1, 0.3], z))
        m = np.eye(4)
        m[:3, :3] = np.c_[x, np.cross(z, x), z]
        m[:3, 3] = at
        cam.matrix_world = Matrix(m)
        cam.data.lens = lens
        scene.render.filepath = f'{args.out}/look_{args.pose}{args.tag}_{name}.png'
        bpy.ops.render.render(write_still=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--pose', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--tag', default='')
    p.add_argument('--resume')
    p.add_argument('--look', type=int, default=1)
    for name, value in (('mass', 0.1), ('stretch', 40), ('shear', 30), ('bend', 4000), ('damp', 8), ('pressure', 0.0), ('friction', 1),
                        ('wind', 0), ('twist', 1), ('articulate', 0.5), ('slack', 1)):
        p.add_argument('--' + name, type=float, default=value)
    for name, value in (('quality', 6), ('settle', 30), ('rest', 15), ('relax', 20), ('coarse', 3)):
        p.add_argument('--' + name, type=int, default=value)
    run(p.parse_args(sys.argv[sys.argv.index('--') + 1:]))


if __name__ == '__main__':
    main()
