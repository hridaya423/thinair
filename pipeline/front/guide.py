import sys, pathlib
import bpy
import numpy as np
import pyopenvdb as vdb
from mathutils import Vector

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import measure as M

OUT = HERE.parents[1] / '.cache/front'
CELL = 0.002
LO, HI = np.array([-0.31, -0.03, -0.45]), np.array([0.31, 0.33, 0.19])
axes = [np.arange(LO[k], HI[k], CELL) for k in range(3)]
X, Y, Z = np.meshgrid(*axes, indexing='ij', sparse=True)


def ellipsoid(at, size):
    p = [(v - c) / r for v, c, r in zip((X, Y, Z), at, size)]
    k = np.sqrt(p[0] ** 2 + p[1] ** 2 + p[2] ** 2)
    return (k - 1) * min(size)


def cone(a, b, ra, rb):
    a, b = np.array(a), np.array(b)
    ab = b - a
    t = np.clip(((X - a[0]) * ab[0] + (Y - a[1]) * ab[1] + (Z - a[2]) * ab[2]) / (ab @ ab), 0, 1)
    return np.sqrt((X - a[0] - t * ab[0]) ** 2 + (Y - a[1] - t * ab[1]) ** 2 + (Z - a[2] - t * ab[2]) ** 2) - (ra + (rb - ra) * t)


def blend(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


def mesh(name, sdf, colour, smooth=True):
    grid = vdb.FloatGrid(0.05)
    grid.copyFromArray(np.clip(sdf, -0.05, 0.05).astype(np.float32))
    grid.transform = vdb.createLinearTransform(voxelSize=CELL)
    points, quads = grid.convertToQuads()
    return poly(name, points + LO, quads[:, ::-1], colour, smooth)


def poly(name, points, faces, colour, smooth=True):
    data = bpy.data.meshes.new(name)
    data.from_pydata(np.asarray(points).tolist(), [], np.asarray(faces).tolist())
    data.update()
    data.shade_smooth() if smooth else None
    ob = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(ob)
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes['Principled BSDF']
    b.inputs['Base Color'].default_value = (*colour, 1)
    b.inputs['Roughness'].default_value = 0.7
    data.materials.append(m)
    return ob


def ribbon(rings, closed=True):
    n, count = len(rings), len(rings[0])
    faces = [(i * count + j, i * count + (j + 1) % count, (i + 1) * count + (j + 1) % count, (i + 1) * count + j) for i in range(n - 1) for j in range(count)]
    return np.concatenate(rings), faces


def build():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    skin = blend(ellipsoid(**M.CRANIUM), ellipsoid(**M.JAW), 0.04)
    skin = blend(skin, cone(M.NOSE['a'], M.NOSE['b'], M.NOSE['ra'], M.NOSE['rb']), 0.012)
    skin = blend(skin, ellipsoid(**M.MOUTH), 0.02)
    skin = blend(skin, cone(M.NECK['a'], M.NECK['b'], M.NECK['r'], M.NECK['r']), 0.03)
    mesh('guide_face', skin - M.KNIT, (0.10, 0.11, 0.13))

    h = M.HELMET
    outer = ellipsoid(h['at'], h['size'])
    brow = np.array(M.BROW)
    edge = np.interp(np.abs(X), brow[:, 0], brow[:, 1])
    front = np.clip((0.17 - Y) / 0.05, 0, 1)
    cut = (edge * front + (1 - front) * -0.075) - Z
    shell = np.maximum(np.maximum(outer, -(outer + h['wall'])), cut)
    mesh('guide_helmet', shell, (0.06, 0.065, 0.07))

    c = M.COLLAR
    r = np.sqrt(((X - c['at'][0]) / c['size'][0]) ** 2 + ((Y - c['at'][1]) / c['size'][1]) ** 2)
    ring = np.abs((r - 1) * c['size'][0]) - c['wall'] / 2
    collar = np.maximum(np.maximum(ring, Z - c['top'] - 0.10 * (Y - 0.06)), c['bottom'] - Z)
    collar = np.maximum(collar, np.minimum(c['slit'] / 2 - np.abs(X) - 0.12 * np.clip(Z + 0.15, 0, 1), 1) * 1.0 - np.where(Y < 0.1, 0, 1))
    body = blend(ellipsoid(**M.SHOULDERS), collar, 0.02)
    mesh('guide_jacket', body, (0.75, 0.20, 0.03))

    line = [M.outline(400, g) for g in (0, 0, M.RIM['width'] * 0.5, M.RIM['width'], M.RIM['width'])]
    out = [0.0, M.RIM['proud'], M.RIM['proud'] + 0.001, 0.0, -M.RIM['depth']]
    rings = [M.rim_point(q[:, 0], q[:, 1], np.full(len(q), o)) for q, o in zip(line, out)]
    poly('guide_frame', *ribbon(rings), (0.02, 0.02, 0.022))
    q = M.outline(400)
    shares = np.linspace(1, 0.0005, 24)
    centre = np.array([0, 0.012])
    rings = []
    for s in shares:
        p = centre + (q - centre) * s
        rings.append(M.rim_point(p[:, 0], p[:, 1], np.zeros(len(p))))
    glass = poly('guide_glass', *ribbon(rings), (0.01, 0.015, 0.04))
    b = glass.data.materials[0].node_tree.nodes['Principled BSDF']
    b.inputs['Roughness'].default_value, b.inputs['Metallic'].default_value, b.inputs['Base Color'].default_value = 0.04, 1, (0.25, 0.3, 0.5, 1)
    for o in bpy.data.objects:
        o.select_set(True)


def camera(name, spec, turn=0.0):
    data = bpy.data.cameras.new(name)
    data.sensor_fit, data.angle_y = 'VERTICAL', np.radians(spec['fov'])
    data.clip_start = 0.01
    ob = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(ob)
    t, a = Vector(spec['target']), np.radians(turn)
    ob.location = t + Vector((np.sin(a), -np.cos(a), 0.12)).normalized() * spec['distance']
    ob.rotation_euler = (t - ob.location).to_track_quat('-Z', 'Y').to_euler()
    return ob


def light():
    world = bpy.data.worlds.new('w')
    bpy.context.scene.world = world
    world.use_nodes = True
    world.node_tree.nodes['Background'].inputs[0].default_value = (0.10, 0.17, 0.32, 1)
    world.node_tree.nodes['Background'].inputs[1].default_value = 0.9
    sun = bpy.data.objects.new('sun', bpy.data.lights.new('sun', 'SUN'))
    sun.data.energy, sun.data.color, sun.data.angle = 6, (1, 0.62, 0.32), 0.012
    sun.rotation_euler = Vector((0.80, 0.42, -0.30)).to_track_quat('-Z', 'Y').to_euler()
    bpy.context.collection.objects.link(sun)


def render(cam, path, size=(1280, 720), samples=48):
    s = bpy.context.scene
    prefs = bpy.context.preferences.addons['cycles'].preferences
    prefs.compute_device_type = 'OPTIX'
    prefs.get_devices()
    for d in prefs.devices:
        d.use = d.type == 'OPTIX'
    s.render.engine, s.cycles.device, s.cycles.samples = 'CYCLES', 'GPU', samples
    s.render.resolution_x, s.render.resolution_y = size
    s.render.image_settings.file_format = 'JPEG'
    s.camera, s.render.filepath = cam, str(path)
    bpy.ops.render.render(write_still=True)


if __name__ == '__main__':
    build()
    OUT.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(filepath=str(OUT / 'guide.glb'), use_selection=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT / 'guide.blend'))
    light()
    for name, spec, turn in (('rest', M.CAMERA['rest'], 0), ('wide', M.CAMERA['wide'], 0), ('left', M.CAMERA['wide'], -25)):
        render(camera(name, spec, turn), OUT / f'guide_{name}.jpg')
