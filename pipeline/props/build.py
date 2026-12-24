"""Builds public/models/props.glb.

blender --background --factory-startup --python pipeline/props/build.py -- [--only a,b] [--out file.glb] [--work dir]
python pipeline/textures/pack.py public/models/props.glb <work dir>
"""
import argparse
import importlib
import json
import struct
import sys
import tempfile
from pathlib import Path

import bpy
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

import lib
import tex

LIGHTS = {'lantern_glass', 'flame', 'lamp', 'cabin_glass'}
MODULES = ['lift', 'lantern', 'small', 'vehicles', 'cablecar']


def arguments():
    p = argparse.ArgumentParser()
    p.add_argument('--only', default='')
    p.add_argument('--out', default=str(ROOT / 'public/models/props.glb'))
    p.add_argument('--work', default=str(Path(tempfile.gettempdir()) / 'whiteout_props'))
    return p.parse_args(sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else [])


def principled(name, colour=(0.8, 0.8, 0.8), rough=0.6, metal=0.0, alpha=1.0, emission=None, strength=0.0,
               two_sided=False):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes['Principled BSDF']
    bsdf.inputs['Base Color'].default_value = (*colour, 1)
    bsdf.inputs['Roughness'].default_value = rough
    bsdf.inputs['Metallic'].default_value = metal
    bsdf.inputs['Alpha'].default_value = alpha
    if emission:
        bsdf.inputs['Emission Color'].default_value = (*emission, 1)
        bsdf.inputs['Emission Strength'].default_value = strength
    if alpha < 1:
        mat.surface_render_method = 'BLENDED'
    mat.use_backface_culling = not two_sided
    return mat


def occlusion_group():
    group = bpy.data.node_groups.new('glTF Material Output', 'ShaderNodeTree')
    group.interface.new_socket('Occlusion', in_out='INPUT', socket_type='NodeSocketFloat')
    group.nodes.new('NodeGroupInput')
    return group


def textured(name, maps, occlusion, two_sided=False):
    mat = principled(name, two_sided=two_sided)
    tree = mat.node_tree
    bsdf = tree.nodes['Principled BSDF']
    base, normal, orm = (tree.nodes.new('ShaderNodeTexImage') for _ in range(3))
    base.image, normal.image, orm.image = maps
    nmap = tree.nodes.new('ShaderNodeNormalMap')
    split = tree.nodes.new('ShaderNodeSeparateColor')
    out = tree.nodes.new('ShaderNodeGroup')
    out.node_tree = occlusion
    link = tree.links.new
    link(base.outputs['Color'], bsdf.inputs['Base Color'])
    link(normal.outputs['Color'], nmap.inputs['Color'])
    link(nmap.outputs['Normal'], bsdf.inputs['Normal'])
    link(orm.outputs['Color'], split.inputs['Color'])
    link(split.outputs['Green'], bsdf.inputs['Roughness'])
    link(split.outputs['Blue'], bsdf.inputs['Metallic'])
    link(split.outputs['Red'], out.inputs['Occlusion'])
    return mat


def snow_material(normal_image):
    mat = principled('snow', (0.80, 0.85, 0.92), 0.62)
    tree = mat.node_tree
    normal = tree.nodes.new('ShaderNodeTexImage')
    normal.image = normal_image
    nmap = tree.nodes.new('ShaderNodeNormalMap')
    nmap.inputs['Strength'].default_value = 0.6
    tree.links.new(normal.outputs['Color'], nmap.inputs['Color'])
    tree.links.new(nmap.outputs['Normal'], tree.nodes['Principled BSDF'].inputs['Normal'])
    return mat


def materials(work):
    occlusion = occlusion_group()
    atlas = tex.atlas(work)
    return {
        'props': textured('props', atlas, occlusion),
        'props_ds': textured('props_ds', atlas, occlusion, True),
        'snow': snow_material(tex.snow_normal(work)),
        'lamp': principled('lamp', (0.85, 0.66, 0.40), 0.25, emission=(1.0, 0.62, 0.26), strength=2.0),
        'flame': principled('flame', (1.0, 0.5, 0.12), 0.5, emission=(1.0, 0.42, 0.07), strength=6.0),
        'lantern_glass': principled('lantern_glass', (0.95, 0.82, 0.55), 0.06, alpha=0.2),
        'cabin_glass': principled('cabin_glass', (0.025, 0.055, 0.075), 0.05, 0.2, alpha=0.55),
    }


def build(name, factory, options, mats):
    result = factory()
    mesh, empties = result[0], result[1]
    root = lib.to_object(name, mesh, mats, lib.bake(mesh, **options))
    for child, at in empties.items():
        lib.empty(child, root, at)
    for child, part, origin in (result[2] if len(result) > 2 else []):
        lib.to_object(f'{child}|{name}', part, mats, lib.bake(part, **{**options, 'ground': None}), root, origin)
    total = mesh.tris() + sum(part.tris() for _, part, _ in (result[2] if len(result) > 2 else []))
    print(f'ASSET {name:28s} {total:6d} tris')


def drop_orphans(doc):
    prims = [p for m in doc['meshes'] for p in m['primitives']]
    accessors = sorted({a for p in prims for a in (*p['attributes'].values(), p['indices'])})
    new_accessor = {old: new for new, old in enumerate(accessors)}
    for p in prims:
        p['attributes'] = {k: new_accessor[v] for k, v in p['attributes'].items()}
        p['indices'] = new_accessor[p['indices']]
    doc['accessors'] = [doc['accessors'][i] for i in accessors]
    images = [i['bufferView'] for i in doc['images']]
    kept = sorted({a['bufferView'] for a in doc['accessors']} | set(images))
    new_view = {old: new for new, old in enumerate(kept)}
    for item in doc['accessors'] + doc['images']:
        item['bufferView'] = new_view[item['bufferView']]
    doc['bufferViews'] = [doc['bufferViews'][i] for i in kept]
    doc['keptViews'] = kept


def rewrite_glb(path):
    raw = Path(path).read_bytes()
    json_len = struct.unpack_from('<I', raw, 12)[0]
    doc = json.loads(raw[20:20 + json_len])
    binary = raw[28 + json_len:]
    views = [bytes(binary[v.get('byteOffset', 0):v.get('byteOffset', 0) + v['byteLength']])
             for v in doc['bufferViews']]
    for node in doc['nodes']:
        if '|' in node['name']:
            node['name'] = node['name'].split('|')[0]
            node['extras'] = {'role': node['name']}
    for mesh in doc['meshes']:
        for prim in mesh['primitives']:
            if doc['materials'][prim['material']]['name'] in LIGHTS:
                prim['attributes'].pop('COLOR_0', None)
    colours = {p['attributes']['COLOR_0'] for m in doc['meshes'] for p in m['primitives']
               if 'COLOR_0' in p['attributes']}
    for index in colours:
        acc = doc['accessors'][index]
        dtype, scale = {5126: (np.float32, 1.0), 5123: (np.uint16, 65535.0), 5121: (np.uint8, 255.0)}[acc['componentType']]
        width = {'VEC3': 3, 'VEC4': 4}[acc['type']]
        view = doc['bufferViews'][acc['bufferView']]
        data = np.frombuffer(views[acc['bufferView']], dtype, acc['count'] * width, acc.get('byteOffset', 0))
        rgba = np.full((acc['count'], 4), 255, np.uint8)
        rgba[:, :width] = np.round(data.reshape(-1, width) / scale * 255)
        views[acc['bufferView']] = rgba.tobytes()
        view.pop('byteStride', None)
        acc.update(componentType=5121, type='VEC4', normalized=True, byteOffset=0)
    drop_orphans(doc)
    views = [views[i] for i in doc.pop('keptViews')]
    blob = bytearray()
    for view, data in zip(doc['bufferViews'], views):
        blob += b'\0' * (-len(blob) % 4)
        view['byteOffset'], view['byteLength'] = len(blob), len(data)
        blob += data
    blob += b'\0' * (-len(blob) % 4)
    doc['buffers'][0]['byteLength'] = len(blob)
    text = json.dumps(doc, separators=(',', ':')).encode()
    text += b' ' * (-len(text) % 4)
    out = struct.pack('<4sII', b'glTF', 2, 28 + len(text) + len(blob))
    out += struct.pack('<I4s', len(text), b'JSON') + text + struct.pack('<I4s', len(blob), b'BIN\0') + bytes(blob)
    Path(path).write_bytes(out)


def main():
    args = arguments()
    Path(args.work).mkdir(parents=True, exist_ok=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mats = materials(args.work)
    only = [s for s in args.only.split(',') if s]
    for module in MODULES:
        if not (HERE / f'{module}.py').exists():
            continue
        for name, factory, options in importlib.import_module(module).assets():
            if not only or name in only:
                build(name, factory, options, mats)
    bpy.ops.export_scene.gltf(filepath=args.out, export_format='GLB', export_yup=True, export_image_format='WEBP',
                              export_image_quality=86, export_vertex_color='ACTIVE', export_all_vertex_colors=False,
                              export_extras=True)
    rewrite_glb(args.out)
    print(f'WROTE {args.out} {Path(args.out).stat().st_size / 1e6:.2f} MB')


main()
