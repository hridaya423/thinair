"""Pose tests and review renders of the exported GLB.

blender --background --factory-startup --python review.py -- --glb rider.glb --out DIR [--only tuck,hands]
"""
import argparse
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector

SIDES = {'L': -1.0, 'R': 1.0}


def direction(x, y, z):
    return Vector((x, y, z)).normalized()


def tilt(pitch=0.0, roll=0.0, yaw=0.0):
    return (Matrix.Rotation(math.radians(yaw), 3, 'Z') @ Matrix.Rotation(math.radians(roll), 3, 'Y')
            @ Matrix.Rotation(math.radians(-pitch), 3, 'X'))


class Rig:
    def __init__(self, rig):
        self.rig = rig
        self.rest = {b.name: (rig.matrix_world @ b.matrix_local).to_3x3() for b in rig.data.bones}

    def head(self, name):
        return (self.rig.matrix_world @ self.rig.pose.bones[name].matrix).translation.copy()

    def marker(self, name):
        return bpy.data.objects[name].matrix_world.translation.copy()

    def apply(self, name, rotation=None, shift=Vector()):
        bone = self.rig.pose.bones[name]
        world = self.rig.matrix_world @ bone.matrix
        at = world.translation.copy()
        new = world.copy()
        if rotation is not None:
            new = (rotation @ world.to_3x3()).to_4x4()
        new.translation = at + shift
        bone.matrix = self.rig.matrix_world.inverted() @ new
        bpy.context.view_layer.update()

    def orient(self, name, rotation):
        bone = self.rig.pose.bones[name]
        world = self.rig.matrix_world @ bone.matrix
        new = (rotation @ self.rest[name]).to_4x4()
        new.translation = world.translation
        bone.matrix = self.rig.matrix_world.inverted() @ new
        bpy.context.view_layer.update()

    def aim(self, name, tip, target):
        end = self.marker(tip[1:]) if tip.startswith('@') else self.head(tip)
        current = (end - self.head(name)).normalized()
        self.apply(name, current.rotation_difference(target).to_matrix())

    def reset(self):
        for bone in self.rig.pose.bones:
            bone.matrix_basis = Matrix.Identity(4)
        bpy.context.view_layer.update()


def legs(rig, s, thigh, shin, ski):
    rig.aim('thigh_' + s, 'shin_' + s, thigh)
    rig.aim('shin_' + s, 'foot_' + s, shin)
    rig.orient('foot_' + s, ski)


def arm(rig, s, upper, fore, hand=None, shrug=0.0):
    side = SIDES[s]
    if shrug:
        rig.apply('clavicle_' + s, Matrix.Rotation(math.radians(-side * shrug), 3, 'Y'))
    rig.aim('upperarm_' + s, 'forearm_' + s, upper)
    rig.aim('forearm_' + s, 'hand_' + s, fore)
    rig.aim('hand_' + s, '@grip_' + s, hand or fore)


def torso(rig, pitch, roll=0.0, head_pitch=0.0):
    rig.orient('hips', tilt(pitch * 0.55, roll))
    rig.orient('spine', tilt(pitch * 0.85, roll))
    rig.orient('chest', tilt(pitch * 1.1, roll))
    rig.orient('neck', tilt(pitch * 0.55 + head_pitch * 0.5, roll))
    rig.orient('head', tilt(head_pitch, roll * 0.5))


def drop_to_snow(rig):
    low = min(rig.marker(n).z for n in ('tip_L', 'tip_R', 'heel_L', 'heel_R'))
    feet = min(rig.head('foot_L').z, rig.head('foot_R').z)
    rig.apply('root', shift=Vector((0, 0, -min(low, feet - 0.163))))


def stand(rig):
    pass


def tuck(rig):
    torso(rig, 58, head_pitch=6)
    for s, side in SIDES.items():
        legs(rig, s, direction(side * 0.14, 0.95, -0.34), direction(-side * 0.04, -0.66, -0.75), tilt())
        arm(rig, s, direction(side * 0.28, 0.42, -0.86), direction(-side * 0.25, 0.95, 0.12))
    drop_to_snow(rig)


def hands(rig):
    torso(rig, 10, head_pitch=-10)
    for s, side in SIDES.items():
        legs(rig, s, direction(side * 0.06, 0.45, -0.89), direction(-side * 0.02, -0.34, -0.94), tilt())
        arm(rig, s, direction(side * 0.36, 0.12, 0.93), direction(-side * 0.06, 0.1, 0.99), shrug=20)
    drop_to_snow(rig)


def seated(rig):
    torso(rig, -16, head_pitch=4)
    for s, side in SIDES.items():
        legs(rig, s, direction(side * 0.1, 0.99, 0.02), direction(0, 0.5, -0.87), tilt(16))
        arm(rig, s, direction(side * 0.62, 0.2, 0.55), direction(-side * 0.18, 0.15, 0.97), shrug=12)
    rig.apply('root', shift=Vector((0, 0, 0.55)))


def carve(rig):
    lean = 50.0
    rig.orient('root', tilt(roll=lean))
    torso(rig, 26, roll=lean * 0.62, head_pitch=4)
    bank = Matrix.Rotation(math.radians(lean), 3, 'Y')
    legs(rig, 'L', bank @ direction(-0.22, 0.28, -0.93), bank @ direction(-0.05, -0.2, -0.98), tilt(roll=lean))
    legs(rig, 'R', bank @ direction(0.12, 0.9, -0.42), bank @ direction(-0.04, -0.55, -0.83), tilt(roll=lean))
    arm(rig, 'L', direction(-0.9, 0.3, -0.05), direction(-0.6, 0.8, -0.1))
    arm(rig, 'R', direction(0.55, 0.45, -0.1), direction(0.3, 0.9, 0.3))
    low = min(rig.marker(n).z for n in ('tip_L', 'tip_R', 'heel_L', 'heel_R'))
    rig.apply('root', shift=Vector((0, 0, -low)))


def grab(rig):
    torso(rig, 28, head_pitch=8)
    legs(rig, 'L', direction(-0.3, 0.92, 0.25), direction(0.02, -0.5, -0.87), tilt(-12, yaw=-8))
    legs(rig, 'R', direction(0.3, 0.92, 0.25), direction(-0.02, -0.5, -0.87), tilt(-12, yaw=8))
    arm(rig, 'R', direction(0.3, 0.6, -0.74), direction(-0.02, 0.55, -0.83))
    arm(rig, 'L', direction(-0.85, -0.1, 0.5), direction(-0.6, 0.2, 0.75), shrug=10)
    rig.apply('root', shift=Vector((0, 0, 0.7)))


POSES = {'stand': stand, 'tuck': tuck, 'hands': hands, 'seated': seated, 'carve': carve, 'grab': grab}


def look_at(cam, at, azimuth, elevation, distance):
    a, e = math.radians(azimuth), math.radians(elevation)
    d = Vector((math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)))
    cam.location = at + d * distance
    cam.rotation_euler = (-d).to_track_quat('-Z', 'Y').to_euler()


def studio():
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    prefs = bpy.context.preferences.addons['cycles'].preferences
    prefs.compute_device_type = 'OPTIX'
    prefs.get_devices()
    for d in prefs.devices:
        d.use = d.type == 'OPTIX'
    scene.cycles.device = 'GPU'
    scene.cycles.samples = 40
    scene.cycles.use_denoising = True
    scene.view_settings.view_transform = 'AgX'
    scene.view_settings.look = 'AgX - Medium High Contrast'
    world = bpy.data.worlds.new('sky')
    scene.world = world
    world.use_nodes = True
    tree = world.node_tree
    back = tree.nodes['Background']
    coord = tree.nodes.new('ShaderNodeTexCoord')
    split = tree.nodes.new('ShaderNodeSeparateXYZ')
    ramp = tree.nodes.new('ShaderNodeValToRGB')
    tree.links.new(coord.outputs['Generated'], split.inputs[0])
    tree.links.new(split.outputs['Z'], ramp.inputs['Fac'])
    stops = ramp.color_ramp.elements
    stops[0].position, stops[0].color = 0.0, (0.62, 0.70, 0.76, 1)
    stops[1].position, stops[1].color = 0.6, (0.07, 0.22, 0.36, 1)
    mid = ramp.color_ramp.elements.new(0.12)
    mid.color = (0.55, 0.70, 0.76, 1)
    tree.links.new(ramp.outputs['Color'], back.inputs['Color'])
    back.inputs['Strength'].default_value = 0.95
    for name, energy, color, angle in (('sun', 4.2, (1.0, 0.82, 0.62), (62, 0, 128)),
                                       ('rim', 1.4, (0.75, 0.87, 1.0), (70, 0, -35))):
        light = bpy.data.lights.new(name, 'SUN')
        light.energy, light.color, light.angle = energy, color, math.radians(1.5)
        obj = bpy.data.objects.new(name, light)
        scene.collection.objects.link(obj)
        obj.rotation_euler = [math.radians(v) for v in angle]
    mesh = bpy.data.meshes.new('snow')
    mesh.from_pydata([(-40, -40, -0.002), (40, -40, -0.002), (40, 40, -0.002), (-40, 40, -0.002)], [], [(0, 1, 2, 3)])
    ground = bpy.data.objects.new('snow', mesh)
    scene.collection.objects.link(ground)
    snow = bpy.data.materials.new('snow')
    snow.use_nodes = True
    bsdf = snow.node_tree.nodes['Principled BSDF']
    bsdf.inputs['Base Color'].default_value = (0.72, 0.76, 0.80, 1)
    bsdf.inputs['Roughness'].default_value = 0.75
    mesh.materials.append(snow)
    cam = bpy.data.objects.new('cam', bpy.data.cameras.new('cam'))
    scene.collection.objects.link(cam)
    scene.camera = cam
    return cam


def shot(cam, out, at, azimuth, elevation, distance, lens, size):
    scene = bpy.context.scene
    cam.data.lens = lens
    look_at(cam, Vector(at), azimuth, elevation, distance)
    scene.render.resolution_x, scene.render.resolution_y = size
    scene.render.filepath = out + '.part.png'
    bpy.ops.render.render(write_still=True)
    img = bpy.data.images.load(out + '.part.png', check_existing=False)
    a = np.empty(size[0] * size[1] * 4, np.float32)
    img.pixels.foreach_get(a)
    bpy.data.images.remove(img)
    os.remove(out + '.part.png')
    return a.reshape(size[1], size[0], 4)


def sheet(path, rows):
    data = np.concatenate([np.concatenate(row, axis=1) for row in rows[::-1]], axis=0)
    img = bpy.data.images.new('sheet', data.shape[1], data.shape[0], alpha=False)
    img.pixels.foreach_set(data.astype(np.float32).ravel())
    img.filepath_raw, img.file_format = path, 'JPEG'
    img.save(quality=90)
    bpy.data.images.remove(img)
    print('saved', path, flush=True)


def centre(meshes):
    depsgraph = bpy.context.evaluated_depsgraph_get()
    lo, hi = np.full(3, 1e9), np.full(3, -1e9)
    for o in meshes:
        ev = o.evaluated_get(depsgraph)
        me = ev.to_mesh()
        co = np.array([ev.matrix_world @ v.co for v in me.vertices])
        lo, hi = np.minimum(lo, co.min(0)), np.maximum(hi, co.max(0))
        ev.to_mesh_clear()
    return Vector((lo + hi) / 2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--glb', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--only', default='')
    args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:])
    os.makedirs(args.out, exist_ok=True)
    only = set(filter(None, args.only.split(',')))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=os.path.abspath(args.glb))
    armature = next(o for o in bpy.data.objects if o.type == 'ARMATURE')
    lod = bpy.data.objects['rider_lod1']
    lod.hide_render = True
    rider = bpy.data.objects['rider']
    for o in bpy.data.objects:
        if o.type == 'MESH' and o not in (rider, lod):
            o.hide_render = True
    cam = studio()
    rig = Rig(armature)

    def out(name):
        return os.path.join(os.path.abspath(args.out), name + '.jpg')

    for index, (name, pose) in enumerate(POSES.items()):
        if only and name not in only:
            continue
        rig.reset()
        pose(rig)
        mid = centre([rider])
        path = out(f'{index}_{name}')
        sheet(path, [
            [shot(cam, path, mid, 180, 14, 7.0, 45, (800, 800)), shot(cam, path, mid, 180, 12, 3.3, 50, (800, 800))],
            [shot(cam, path, mid, 0, 8, 3.6, 55, (800, 800)), shot(cam, path, mid, 90, 4, 3.7, 55, (800, 800))]])

    rig.reset()
    if not only or 'detail' in only:
        head = rig.head('head') + Vector((0, 0.03, 0.05))
        path = out('6_helmet')
        sheet(path, [[shot(cam, path, head, a, e, 0.95, 70, (533, 560)) for a, e in ((28, 4), (92, 4), (158, 18))]])
        grip = rig.marker('grip_R')
        boot = Vector((0.0, 0.05, 0.2))
        path = out('7_hands_boots')
        sheet(path, [[shot(cam, path, grip, a, e, 0.62, 70, (533, 480)) for a, e in ((20, 12), (110, 20), (170, 30))],
                     [shot(cam, path, boot, a, e, 1.35, 60, (533, 480)) for a, e in ((35, 22), (90, 8), (150, 25))]])
    if not only or 'title' in only:
        chest = Vector((0, 0, 1.45))
        path = out('8_title')
        sheet(path, [[shot(cam, path, chest, 22, 3, 1.9, 60, (800, 1000)), shot(cam, path, chest, 196, 10, 1.9, 60, (800, 1000))]])
    if not only or 'skis' in only:
        path = out('9_skis')
        sheet(path, [[shot(cam, path, Vector((0, 0.45, 0.05)), 180, 58, 2.4, 50, (800, 900)),
                      shot(cam, path, Vector((0, 0.45, 0.05)), 0, 72, 2.4, 50, (800, 900))]])
    if not only or 'lod' in only:
        rig.reset()
        hands(rig)
        mid = centre([rider])
        path = out('10_lod')
        near = [shot(cam, path, mid, 180, 14, 7.0, 45, (800, 800))]
        lod.hide_render, rider.hide_render = False, True
        near.append(shot(cam, path, mid, 180, 14, 7.0, 45, (800, 800)))
        sheet(path, [near])


if __name__ == '__main__':
    main()
