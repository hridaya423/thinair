from pathlib import Path
import sys
import json
import struct
import bpy

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0,str(HERE.parent))
import guide

OUT = guide.OUT / 'shell'
args = sys.argv[sys.argv.index('--')+1:]
folder = OUT / args[0]
folder.mkdir(exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
colors = {}
for file in ('shell.glb','cloth.glb'):
    path = OUT.parent / file
    if not path.exists():
        continue
    data = path.read_bytes()
    doc = json.loads(data[20:20+struct.unpack_from('<I',data,12)[0]])
    colors.update({m['name']:m['pbrMetallicRoughness'].get('baseColorFactor',[1,1,1,1]) for m in doc['materials']})
    bpy.ops.import_scene.gltf(filepath=str(path))
for m in bpy.data.materials:
    if not m.use_nodes:
        continue
    b = m.node_tree.nodes.get('Principled BSDF')
    if not b:
        continue
    base = b.inputs['Base Color']
    for link in list(base.links):
        m.node_tree.links.remove(link)
    tex = next((n for n in m.node_tree.nodes if n.type=='TEX_IMAGE' and n.image.colorspace_settings.name=='sRGB'),None)
    if tex:
        m.node_tree.links.new(tex.outputs[0],base)
    else:
        base.default_value = colors[m.name]
glass = bpy.data.objects['glass'].data.materials[0].node_tree
b = glass.nodes.get('Principled BSDF')
tex = glass.nodes.new('ShaderNodeTexImage')
tex.image = bpy.data.images.load(str(OUT/'glass_wear.png'))
tex.image.colorspace_settings.name = 'Non-Color'
wear = glass.nodes.new('ShaderNodeSeparateColor')
glass.links.new(tex.outputs[0],wear.inputs[0])
scratches = glass.nodes.new('ShaderNodeMath')
scratches.operation = 'ADD'
glass.links.new(wear.outputs[0],scratches.inputs[0])
glass.links.new(wear.outputs[1],scratches.inputs[1])
bump = glass.nodes.new('ShaderNodeBump')
bump.inputs['Distance'].default_value = .000115
glass.links.new(scratches.outputs[0],bump.inputs['Height'])
glass.links.new(bump.outputs[0],b.inputs['Normal'])
rough = glass.nodes.new('ShaderNodeMath')
rough.operation = 'MULTIPLY_ADD'
rough.inputs[1].default_value = .6
rough.inputs[2].default_value = .054
glass.links.new(wear.outputs[2],rough.inputs[0])
glass.links.new(rough.outputs[0],b.inputs['Roughness'])
guide.light()
s = bpy.context.scene
s.view_settings.exposure=.75
s.view_settings.look='AgX - Medium High Contrast'
s.cycles.max_bounces=3
s.cycles.denoiser='OPTIX'
s.render.image_settings.quality=97
views = {
    'rest':(guide.M.CAMERA['rest'],0),
    'wide':(guide.M.CAMERA['wide'],0),
    'left':(guide.M.CAMERA['rest'],-25),
    'right':(guide.M.CAMERA['rest'],25),
    'lip':(dict(fov=12,target=(-.027,.005,-.032),distance=.18),-12),
    'brow':(dict(fov=17,target=(.078,.04,.055),distance=.24),25),
    'hinge':(dict(fov=20,target=(-.105,.079,.014),distance=.22),-62),
    'back':(dict(fov=29,target=(0,.145,.03),distance=.58),135),
}
for view in args[1:]:
    cam = guide.camera(view,*views[view])
    guide.render(cam,folder/(view+'.jpg'),(2560,1440),8)
