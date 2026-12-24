"""Renders assets from the shipped GLB under a low sun, and composes review sheets.

blender --background --factory-startup --python pipeline/props/review.py -- --out renders_dir
    writes docs/review/props/<group>.jpg for every group.
    --views lift_chair:close,lift_chair:game [--sheet file.jpg] renders chosen views only.
"""
import argparse
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[2]
HANGING = {'lift_chair': 7.5, 'lift_chair19': 7.5, 'lift_chair_lod1': 7.5, 'cablecar_cabin': 9.0}

# view: (azimuth from forward deg, elevation deg, distance in object radii, lens mm, aim height 0..1)
VIEWS = {
    'close': (32, 8, 2.5, 50, 0.5),
    'back': (215, 12, 2.5, 50, 0.5),
    'side': (90, 4, 2.8, 60, 0.5),
    'game': (25, 6, 9.0, 32, 0.5),
    'sky': (40, -28, 3.0, 40, 0.55),
    'head': (28, 6, 1.3, 70, 0.86),
    'foot': (30, 22, 1.1, 70, 0.1),
    'seat': (20, 14, 1.3, 70, 0.22),
    'rear': (180, 6, 1.5, 70, 0.18),
    'top': (30, 55, 2.4, 50, 0.4),
    'full': (38, 4, 3.6, 35, 0.5),
    'glass': (18, 4, 0.42, 70, 0.0),
    'plate': (192, 3, 0.42, 70, 0.51),
}

SHEETS = {
    'lift': 'lift_pylon:full lift_pylon:head lift_pylon:foot lift_chair:full lift_chair19:seat lift_chair19:rear '
            'lift_station:close lift_station:sky lift_station:back lift_pylon_lod1:full lift_chair_lod1:full '
            'lift_station:game',
    'lantern': 'lantern_post:full lantern_post:head lantern_post:glass lantern_post:foot lantern_post:plate '
               'lantern_post:game',
    'small': 'piste_pole:full bench_snow:close signpost:head signpost:back '
             'woodpile:close sled:close skis_in_snow:close snow_cannon:full snow_cannon:back',
    'vehicles': 'groomer:close groomer:back groomer:side groomer:game groomer_lod1:close sleigh:close sleigh:back '
                'sleigh:side sleigh:top',
    'cablecar': 'cablecar_cabin:full cablecar_cabin:close cablecar_cabin:sky cablecar_cabin:side cablecar_pylon:full '
                'cablecar_pylon:head cablecar_pylon:foot cablecar_pylon_lod1:full cablecar_cabin:game',
}


def arguments():
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    p.add_argument('--views', default='')
    p.add_argument('--sheet', default='')
    p.add_argument('--cols', type=int, default=3)
    p.add_argument('--glb', default=str(ROOT / 'public/models/props.glb'))
    p.add_argument('--size', default='800x600')
    p.add_argument('--samples', type=int, default=48)
    return p.parse_args(sys.argv[sys.argv.index('--') + 1:])


def shipped_look(mat):
    """Applies COLOR_0 as the game does: r darkens, g blends snow."""
    tree = mat.node_tree
    bsdf = tree.nodes.get('Principled BSDF')
    if not bsdf or mat.name in ('lamp', 'flame', 'lantern_glass', 'cabin_glass'):
        return
    attr = tree.nodes.new('ShaderNodeAttribute')
    attr.attribute_name = 'Color'
    split = tree.nodes.new('ShaderNodeSeparateColor')
    tree.links.new(attr.outputs['Color'], split.inputs['Color'])
    snowy = tree.nodes.new('ShaderNodeMix')
    snowy.data_type = 'RGBA'
    darken = tree.nodes.new('ShaderNodeMix')
    darken.data_type = 'RGBA'
    darken.blend_type = 'MULTIPLY'
    darken.inputs['Factor'].default_value = 1.0
    image = next((n for n in tree.nodes if n.type == 'TEX_IMAGE' and n.image.name.endswith('base')), None)
    if image:
        tree.links.new(image.outputs['Color'], snowy.inputs[6])
    else:
        snowy.inputs[6].default_value = (0.80, 0.85, 0.92, 1)
    snowy.inputs[7].default_value = (0.80, 0.85, 0.92, 1)
    if mat.name == 'snow':
        snowy.inputs[0].default_value = 0.0
    else:
        tree.links.new(split.outputs['Green'], snowy.inputs[0])
    tree.links.new(snowy.outputs[2], darken.inputs[6])
    ao = tree.nodes.new('ShaderNodeCombineColor')
    for channel in ('Red', 'Green', 'Blue'):
        tree.links.new(split.outputs['Red'], ao.inputs[channel])
    tree.links.new(ao.outputs['Color'], darken.inputs[7])
    tree.links.new(darken.outputs[2], bsdf.inputs['Base Color'])


def look(transform='AgX', contrast='AgX - Medium High Contrast', exposure=0.15):
    view = bpy.context.scene.view_settings
    view.view_transform, view.look, view.exposure = transform, contrast, exposure


def scene(samples, size):
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    prefs = bpy.context.preferences.addons['cycles'].preferences
    prefs.compute_device_type = 'OPTIX'
    prefs.get_devices()
    for device in prefs.devices:
        device.use = device.type == 'OPTIX'
    sc.cycles.device = 'GPU'
    sc.cycles.samples = samples
    sc.cycles.use_denoising = True
    sc.cycles.denoiser = 'OPTIX'
    sc.render.resolution_x, sc.render.resolution_y = size
    look()
    world = bpy.data.worlds.new('sky')
    sc.world = world
    world.use_nodes = True
    tree = world.node_tree
    coord = tree.nodes.new('ShaderNodeTexCoord')
    split = tree.nodes.new('ShaderNodeSeparateXYZ')
    ramp = tree.nodes.new('ShaderNodeValToRGB')
    tree.links.new(coord.outputs['Generated'], split.inputs[0])
    tree.links.new(split.outputs['Z'], ramp.inputs[0])
    stops = ramp.color_ramp.elements
    stops[0].position, stops[0].color = 0.0, (0.55, 0.66, 0.72, 1)
    stops[1].position, stops[1].color = 0.6, (0.025, 0.09, 0.22, 1)
    stops.new(0.15).color = (0.17, 0.38, 0.56, 1)
    bg = tree.nodes['Background']
    tree.links.new(ramp.outputs[0], bg.inputs['Color'])
    bg.inputs['Strength'].default_value = 0.85
    sun = bpy.data.objects.new('sun', bpy.data.lights.new('sun', 'SUN'))
    sun.data.energy = 4.6
    sun.data.color = (1.0, 0.74, 0.50)
    sun.data.angle = math.radians(0.6)
    sc.collection.objects.link(sun)
    camera = bpy.data.objects.new('cam', bpy.data.cameras.new('cam'))
    sc.collection.objects.link(camera)
    sc.camera = camera
    bpy.ops.mesh.primitive_plane_add(size=600)
    snow = bpy.data.materials.new('ground')
    snow.use_nodes = True
    bsdf = snow.node_tree.nodes['Principled BSDF']
    bsdf.inputs['Base Color'].default_value = (0.72, 0.78, 0.86, 1)
    bsdf.inputs['Roughness'].default_value = 0.65
    bpy.context.object.data.materials.append(snow)
    return camera, sun


def family(root):
    return [root, *root.children_recursive]


def bounds(root):
    pts = [o.matrix_world @ Vector(c) for o in family(root) if o.type == 'MESH' for c in o.bound_box]
    lo = Vector([min(p[i] for p in pts) for i in range(3)])
    hi = Vector([max(p[i] for p in pts) for i in range(3)])
    return lo, hi


def label(camera, text, lens, aspect):
    curve = bpy.data.curves.new('label', 'FONT')
    curve.body = text
    curve.size = 0.026 * 36 / lens
    obj = bpy.data.objects.new('label', curve)
    mat = bpy.data.materials.new('label')
    mat.use_nodes = True
    emit = mat.node_tree.nodes.new('ShaderNodeEmission')
    emit.inputs['Color'].default_value = (0.01, 0.01, 0.012, 1)
    mat.node_tree.links.new(emit.outputs[0], mat.node_tree.nodes['Material Output'].inputs['Surface'])
    curve.materials.append(mat)
    bpy.context.scene.collection.objects.link(obj)
    obj.parent = camera
    obj.location = (-0.48 * 36 / lens, -0.48 * 36 / lens / aspect, -1)
    obj.visible_shadow = False
    return obj


def render(request, roots, camera, sun, size, out):
    name, view = request.split(':')
    azimuth, elevation, reach, lens, aim_height = VIEWS[view]
    for root in roots.values():
        for o in family(root):
            o.hide_render = root.name != name
    root = roots[name]
    root.location = (0, 0, HANGING.get(name, 0.0))
    bpy.context.view_layer.update()
    lo, hi = bounds(root)
    radius = max((hi - lo).length / 2, 0.25)
    aim = Vector(((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, lo.z + (hi.z - lo.z) * aim_height))
    if view == 'glass':
        aim = next(o for o in root.children if o.name.startswith('light')).matrix_world.translation.copy()
    # azimuth 0 looks at the asset's front: +Y in Blender, -Z in glTF
    a, e = math.radians(azimuth), math.radians(elevation)
    position = aim + Vector((math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e))) * radius * reach \
        * (lens / 50)
    if name not in HANGING:
        position.z = max(position.z, 0.25)
    camera.location = position
    camera.rotation_euler = (aim - position).to_track_quat('-Z', 'Y').to_euler()
    camera.data.lens = lens
    sun_azimuth, sun_elevation = math.radians(azimuth - 55), math.radians(11)
    to_sun = Vector((math.sin(sun_azimuth) * math.cos(sun_elevation),
                     math.cos(sun_azimuth) * math.cos(sun_elevation), math.sin(sun_elevation)))
    sun.rotation_euler = to_sun.to_track_quat('Z', 'Y').to_euler()
    text = label(camera, f'{name} {view}', lens, size[0] / size[1])
    target = Path(out) / f'{name}_{view}.png'
    bpy.context.scene.render.filepath = str(target)
    bpy.ops.render.render(write_still=True)
    bpy.data.objects.remove(text)
    root.location = (0, 0, 0)
    return target


def compose(files, path, cols, size):
    tile_w = 1600 // cols
    tile_h = tile_w * size[1] // size[0]
    rows = math.ceil(len(files) / cols)
    scale = min(1.0, 1600 / (rows * tile_h))
    tile_w, tile_h = int(tile_w * scale), int(tile_h * scale)
    sheet = np.ones((rows * tile_h, cols * tile_w, 4), np.float32)
    for i, f in enumerate(files):
        img = bpy.data.images.load(str(f), check_existing=False)
        img.scale(tile_w, tile_h)
        px = np.empty(tile_w * tile_h * 4, np.float32)
        img.pixels.foreach_get(px)
        r, c = divmod(i, cols)
        y = (rows - 1 - r) * tile_h
        sheet[y:y + tile_h, c * tile_w:(c + 1) * tile_w] = px.reshape(tile_h, tile_w, 4)
    out = bpy.data.images.new('sheet', cols * tile_w, rows * tile_h, alpha=False)
    out.pixels.foreach_set(sheet.ravel())
    settings = bpy.context.scene.render.image_settings
    settings.file_format, settings.quality, settings.color_mode = 'JPEG', 90, 'RGB'
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    look('Standard', 'None', 0.0)
    out.save_render(str(path))
    look()
    settings.file_format = 'PNG'


def main():
    args = arguments()
    size = tuple(int(v) for v in args.size.split('x'))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=args.glb)
    roots = {o.name: o for o in bpy.context.scene.objects if o.parent is None}
    for mat in list(bpy.data.materials):
        shipped_look(mat)
    camera, sun = scene(args.samples, size)
    if args.views:
        groups = [(args.views.split(','), args.sheet)]
    else:
        groups = [(views.split(), ROOT / f'docs/review/props/{group}.jpg') for group, views in SHEETS.items()]
    for requests, sheet in groups:
        files = [render(r, roots, camera, sun, size, args.out) for r in requests]
        if sheet:
            compose(files, sheet, args.cols, size)


main()
