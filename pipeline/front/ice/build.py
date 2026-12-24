import sys
from pathlib import Path
import bpy
import numpy as np
import json
import struct

here = Path(__file__).resolve().parent
sys.dont_write_bytecode = True

out = here.parents[2]/'.cache/front'
cache = out/'ice'
bpy.ops.wm.read_factory_settings(use_empty=True)

def create(name,p,f):
    data = bpy.data.meshes.new(name)
    data.from_pydata(p.tolist(),[],f.tolist())
    data.update()
    assert not data.validate()
    ob = bpy.data.objects.new(name,data)
    bpy.context.collection.objects.link(ob)
    data.shade_smooth()
    return ob

model = np.load(cache/'model.npz')
ice = [create(k[:-2],model[k],model[k[:-2]+'_f']) for k in model if k.endswith('_p')]
for ob in ice:
    ob.select_set(True)
stage = cache/'stage.glb'
bpy.ops.export_scene.gltf(filepath=str(stage),use_selection=True,export_yup=True,export_materials='NONE')
data = stage.read_bytes()
doc = json.loads(data[20:20+struct.unpack_from('<I',data,12)[0]])
count = 0
for m in doc['meshes']:
    p = m['primitives'][0]
    assert {'POSITION','NORMAL'} <= p['attributes'].keys()
    num = doc['accessors'][p['indices']]['count']//3
    print(m['name'],num)
    count += num
print('Base triangles',count)
assert count <= 240000
stage.replace(out/'ice.glb')
