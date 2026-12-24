import bmesh
import bpy
import numpy as np

import body
import cloth
import gear
import harness
import skis
from lib import WeightSource, decimate, duplicate, join

GARMENT_TRIS = {'jacket': 11500, 'trousers': 7800}
CLOTH_PARTS = {'jacket', 'trousers', 'hood', 'collar', 'hem'}


def atlas_of(part):
    if part == 'lens':
        return 'goggles'
    return 'cloth' if part in CLOTH_PARTS else 'gear'


def triangulate(obj):
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.triangulate(bm, faces=list(bm.faces))
    if all(not e.is_boundary for e in bm.edges) and bm.calc_volume(signed=True) < 0:
        bmesh.ops.reverse_faces(bm, faces=list(bm.faces))
    bm.to_mesh(obj.data)
    bm.free()


def build(blend):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    base, j = body.build_body(blend)
    jacket, trousers = cloth.build_garments(base, j)
    gear.tuck_sleeves(jacket, j)
    gear.clear_cuffs(trousers, j)
    gear.smooth_hem(trousers, 0.4)
    gear.smooth_hem(jacket, 1.0)
    lows = {}
    for high in (jacket, trousers):
        name = high.name
        high.name = name + '_high'
        low = duplicate(high, name)
        low['part'] = name
        decimate(low, GARMENT_TRIS[name])
        low.data.shade_smooth()
        lows[name] = low
    jacket, trousers = lows['jacket'], lows['trousers']
    cloth.drape_weights(jacket, trousers, j)

    source = WeightSource(base, body.BONES)
    worn = join([duplicate(jacket, 'worn_jacket'), duplicate(trousers, 'worn_trousers')], 'worn')
    dressed = WeightSource(worn, body.BONES)
    bpy.data.objects.remove(worn)
    collar = gear.collar(source)
    parts = [jacket, trousers, collar, gear.hood(jacket, dressed), gear.face(base), gear.gaiter(base, source)]
    parts += gear.hem_bands(trousers) + gear.gloves(j) + gear.boots(j) + gear.helmet() + gear.goggles()
    webbing, clips = harness.build_harness(jacket, trousers, dressed)
    pack, lantern_at = harness.build_pack(jacket, dressed)
    ski_parts, ends = skis.build_skis(j)
    parts += webbing + pack + harness.cords(jacket, collar, dressed) + harness.cuff_tabs(jacket, j, dressed) + ski_parts
    bpy.data.objects.remove(base)

    points = dict(ends, lantern=lantern_at, eyes=np.array([0.0, 0.135, 1.759]))
    for s, side in body.SIDES.items():
        points['riser_' + s] = clips[s]
        points['grip_' + s] = gear.grip_point(j, s, side)
    materials = {name: bpy.data.materials.new('rider_' + name) for name in ('cloth', 'gear', 'goggles')}
    for o in parts:
        o.data.materials.clear()
        o.data.materials.append(materials[atlas_of(o['part'])])
    for o in parts:
        triangulate(o)
    scene = bpy.context.scene
    scene['joints'] = {k: [float(x) for x in v] for k, v in j.items()}
    scene['points'] = {k: [float(x) for x in v] for k, v in points.items()}
    return parts
