"""Load the exported rider back and fail on any broken promise.

blender --background --factory-startup --python check.py -- rider.glb
"""
import json
import os
import struct
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from body import BONES
from export import EMPTY_PARENTS


def gltf_json(path):
    with open(path, 'rb') as f:
        data = f.read()
    length = struct.unpack_from('<I', data, 12)[0]
    return json.loads(data[20:20 + length])


def tris(obj):
    return sum(len(p.vertices) - 2 for p in obj.data.polygons)


def main():
    path = os.path.abspath(sys.argv[sys.argv.index('--') + 1])
    size = os.path.getsize(path) / 1e6
    doc = gltf_json(path)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=path)
    bpy.context.view_layer.update()
    rig = next(o for o in bpy.data.objects if o.type == 'ARMATURE')
    rider, lod = bpy.data.objects['rider'], bpy.data.objects['rider_lod1']
    at = {n: np.array(bpy.data.objects[n].matrix_world.translation) for n in EMPTY_PARENTS}
    joint = {b.name: np.array(rig.matrix_world @ b.head_local) for b in rig.data.bones}
    co = np.array([rider.matrix_world @ v.co for v in rider.data.vertices])

    assert sorted(joint) == sorted(BONES), sorted(set(joint) ^ set(BONES))
    for name, bone in EMPTY_PARENTS.items():
        empty = bpy.data.objects[name]
        assert empty.parent == rig and empty.parent_bone == bone, (name, empty.parent_bone)
    assert at['tip_L'][1] > at['heel_L'][1] + 1.6 and at['eyes'][1] > joint['head'][1], 'must face glTF -Z'
    assert at['tip_L'][0] < 0 < at['tip_R'][0] and joint['hand_L'][0] < 0 < joint['hand_R'][0], 'left is -X'
    assert -0.005 < co[:, 2].min() < 0.01 and 1.84 < co[:, 2].max() < 1.95, ('height', co[:, 2].min(), co[:, 2].max())
    assert np.abs(joint['root']).max() < 1e-4, 'root at origin'
    assert abs(joint['foot_R'][0] - joint['foot_L'][0] - 0.22) < 0.005, 'feet 0.22 m apart'
    assert 35000 <= tris(rider) <= 60000 and tris(lod) <= 8500, (tris(rider), tris(lod))
    assert len(doc['materials']) <= 3 and size < 14, (len(doc['materials']), size)
    assert not doc.get('animations'), 'no animation'
    assert all(tuple(i.size) == (2048, 2048) for i in bpy.data.images if i.type == 'IMAGE' and i.size[0])
    for mesh in (rider, lod):
        totals = np.array([sum(g.weight for g in v.groups) for v in mesh.data.vertices])
        assert max(len(v.groups) for v in mesh.data.vertices) <= 4 and np.abs(totals - 1).max() < 0.01, mesh.name
    for prim in (p for m in doc['meshes'] for p in m['primitives']):
        assert {'POSITION', 'NORMAL', 'JOINTS_0', 'WEIGHTS_0'} <= set(prim['attributes'])

    lo, hi = co.min(0), co.max(0)
    print('CHECK size_MB', round(size, 2), 'tris', tris(rider), 'lod1', tris(lod))
    print('CHECK bbox glTF x', lo[0].round(3), hi[0].round(3), 'y', lo[2].round(3), hi[2].round(3),
          'z', (-hi[1]).round(3), (-lo[1]).round(3))
    print('CHECK materials', [m['name'] for m in doc['materials']], 'images', len(doc.get('images', [])))
    print('CHECK nodes', [n['name'] for n in doc['nodes'] if 'mesh' in n])
    for name in EMPTY_PARENTS:
        p = at[name]
        print('CHECK empty', name, '->', EMPTY_PARENTS[name], [round(float(v), 3) for v in (p[0], p[2], -p[1])])
    for name in BONES:
        p = joint[name]
        print('CHECK bone', name, [round(float(v), 3) for v in (p[0], p[2], -p[1])])
    print('CHECK OK')


main()
