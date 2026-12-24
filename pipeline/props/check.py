"""Fails if public/models/props.glb breaks the contract. python pipeline/props/check.py [file.glb]"""
import json
import math
import struct
import sys
from pathlib import Path

GLB = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / 'public/models/props.glb')
LIGHTS = {'lantern_glass', 'flame', 'lamp', 'cabin_glass'}
ASSETS = ['lift_pylon', 'lift_pylon_lod1', 'lift_chair', 'lift_chair_lod1', 'lift_chair19', 'lift_station',
          'lantern_post', 'piste_pole', 'bench_snow', 'signpost', 'woodpile', 'sled',
          'skis_in_snow', 'snow_cannon', 'groomer', 'groomer_lod1', 'sleigh',
          'cablecar_cabin', 'cablecar_pylon', 'cablecar_pylon_lod1', 'lift_return']
EMPTIES = {'lift_pylon': ['cable_L', 'cable_R', 'lamp_L', 'lamp_R'], 'lift_station': ['cable_L', 'cable_R'],
           'lantern_post': ['light'], 'cablecar_pylon': ['cable_L', 'cable_R']}
MAX_TRIS = {'lift_pylon': 9000, 'lift_chair': 6000, 'lift_chair19': 6000, 'lift_station': 20000, 'lantern_post': 5000,
            'groomer': 25000}
# asset: (axis, low, high) of the whole bounding box in glTF coordinates
EXTENT = {'lift_pylon': [(1, 11.9, 12.7), (0, 5.2, 5.7)], 'lift_station': [(0, 6.9, 7.9), (2, 13.5, 14.8), (1, 6.0, 6.7)],
          'lantern_post': [(1, 3.5, 3.75)], 'piste_pole': [(1, 2.4, 2.6)],
          'cablecar_pylon': [(1, 26.0, 27.0)]}

errors = []


def check(ok, message):
    if not ok:
        errors.append(message)


raw = GLB.read_bytes()
length = struct.unpack_from('<I', raw, 12)[0]
doc = json.loads(raw[20:20 + length])
binary = raw[28 + length:]
nodes, accessors = doc['nodes'], doc['accessors']
roots = {nodes[i]['name']: nodes[i] for i in doc['scenes'][0]['nodes']}
materials = [m['name'] for m in doc['materials']]


def values(index):
    acc = accessors[index]
    view = doc['bufferViews'][acc['bufferView']]
    code, size = {5126: ('f', 4), 5123: ('H', 2), 5125: ('I', 4), 5121: ('B', 1)}[acc['componentType']]
    width = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}[acc['type']]
    start = view.get('byteOffset', 0) + acc.get('byteOffset', 0)
    stride = view.get('byteStride', width * size)
    return [struct.unpack_from(f'<{width}{code}', binary, start + i * stride) for i in range(acc['count'])]


def walk(node, offset):
    here = [a + b for a, b in zip(offset, node.get('translation', (0, 0, 0)))]
    check('rotation' not in node and 'scale' not in node, f'{node["name"]} has a rotation or scale')
    yield node, here
    for child in node.get('children', []):
        yield from walk(nodes[child], here)


check(sorted(roots) == sorted(ASSETS), f'asset nodes differ: {sorted(set(roots) ^ set(ASSETS))}')
check(len(set(materials) - LIGHTS) <= 6, f'too many materials: {materials}')
check(LIGHTS <= set(materials), f'missing light materials: {LIGHTS - set(materials)}')
check(len(raw) < 16e6, f'file is {len(raw) / 1e6:.1f} MB')
check(all(i['mimeType'] in ('image/webp', 'image/avif') for i in doc['images']), 'an image is not WebP or AVIF')

print(f'{"asset":24s} {"tris":>6s}  {"size x, y, z (m)":20s} {"y min":>6s}  materials / empties')
for name in ASSETS:
    if name not in roots:
        continue
    root = roots[name]
    check(root.get('translation', [0, 0, 0]) == [0, 0, 0], f'{name} is not at the origin')
    tris, lo, hi, used, empties = 0, [1e9] * 3, [-1e9] * 3, set(), {}
    for node, at in walk(root, [0, 0, 0]):
        if 'mesh' not in node:
            empties[node['name']] = [round(v, 2) for v in at]
            continue
        for prim in doc['meshes'][node['mesh']]['primitives']:
            mat = materials[prim['material']]
            used.add(mat)
            position = accessors[prim['attributes']['POSITION']]
            lo = [min(a, b + o) for a, b, o in zip(lo, position['min'], at)]
            hi = [max(a, b + o) for a, b, o in zip(hi, position['max'], at)]
            tris += accessors[prim['indices']]['count'] // 3
            colour = prim['attributes'].get('COLOR_0')
            check((colour is None) == (mat in LIGHTS), f'{name}/{mat}: COLOR_0 presence is wrong')
            if colour is not None:
                acc = accessors[colour]
                check(acc['componentType'] == 5121 and acc.get('normalized'), f'{name}: COLOR_0 is not unorm8')
            normals = values(prim['attributes']['NORMAL'])
            bad = sum(not 0.9 < math.hypot(*n) < 1.1 for n in normals)
            check(not bad, f'{name}/{mat}: {bad} bad normals')
            check('TEXCOORD_0' in prim['attributes'], f'{name}/{mat}: no UVs')
    size = [h - l for l, h in zip(lo, hi)]
    check(all(math.isfinite(v) for v in size), f'{name}: bounds are not finite')
    for wanted in EMPTIES.get(name, []):
        check(wanted in empties, f'{name}: missing empty {wanted}')
    for axis, low, high in EXTENT.get(name, []):
        check(low <= size[axis] <= high, f'{name}: axis {"xyz"[axis]} is {size[axis]:.2f}, wanted {low} to {high}')
    check(tris <= MAX_TRIS.get(name, 10 ** 6), f'{name}: {tris} triangles')
    if {'cable_L', 'cable_R'} <= set(empties):
        check(empties['cable_L'][0] < 0 < empties['cable_R'][0], f'{name}: cable_L is not on -X')
    print(f'{name:24s} {tris:6d}  {size[0]:5.2f} {size[1]:5.2f} {size[2]:5.2f}    {lo[1]:6.2f}  '
          f'{",".join(sorted(used))} {empties or ""}')

for name in ('lift_chair', 'lift_chair19', 'lift_chair_lod1', 'cablecar_cabin'):
    mesh = doc['meshes'][roots[name]['mesh']]
    top = max(accessors[p['attributes']['POSITION']]['max'][1] for p in mesh['primitives'])
    check(top < 0.4, f'{name}: origin is not at the rope (top at {top:.2f})')

print(f'\n{len(raw) / 1e6:.2f} MB, materials {materials}, {len(doc["images"])} images')
print('\n'.join(errors) if errors else 'OK')
sys.exit(1 if errors else 0)
