import sys
from pathlib import Path
import bpy
import json
import struct
import numpy as np

here = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0,str(here.parent))
import guide as G
import measure as M

out = G.OUT
cache = out/'ice'
args = sys.argv[sys.argv.index('--')+1:]
target = cache/args[0]
target.mkdir(exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(out/'ice.glb'))
palette = {}
if 'guide' in args[0]:
    with bpy.data.libraries.load(str(out/'guide.blend')) as (src,dst):
        dst.objects = src.objects
    for ob in dst.objects:
        bpy.context.collection.objects.link(ob)
    lens = bpy.data.objects['guide_glass']
    p = np.array([v.co[:] for v in lens.data.vertices])
    uv = M.glass_uv(p[:,0],p[:,2])
    layer = lens.data.uv_layers.new()
    for i,l in enumerate(lens.data.loops):
        layer.data[i].uv = uv[l.vertex_index]
else:
    for name in ['shell','cloth']:
        raw = (out/(name+'.glb')).read_bytes()
        doc = json.loads(raw[20:20+struct.unpack_from('<I',raw,12)[0]])
        for m in doc['materials']:
            palette[m['name']] = m['pbrMetallicRoughness'].get('baseColorFactor',(1,1,1,1))
        bpy.ops.import_scene.gltf(filepath=str(out/(name+'.glb')))
    lens = bpy.data.objects['glass']

for mat in bpy.data.materials:
    if not mat.use_nodes:
        continue
    nt = mat.node_tree
    bs = nt.nodes.get('Principled BSDF')
    if not bs:
        continue
    if mat.name.startswith(('letter','crystal','caps','icicles','drop')):
        for link in list(bs.inputs[0].links):
            nt.links.remove(link)
        bs.inputs[0].default_value = (.77,.89,1,1)
        tex = next((n for n in nt.nodes if n.type=='TEX_IMAGE' and n.image.colorspace_settings.name=='sRGB'),None)
        if tex:
            nt.links.new(tex.outputs[0],bs.inputs[0])
        continue
    if mat.name in palette:
        for link in list(bs.inputs[0].links):
            nt.links.remove(link)
        bs.inputs[0].default_value = palette[mat.name]
        tex = next((n for n in nt.nodes if n.type=='TEX_IMAGE' and n.image.colorspace_settings.name=='sRGB'),None)
        if tex:
            nt.links.new(tex.outputs[0],bs.inputs[0])

def rime():
    data = np.fromfile(out/'rime.bin','<f4').reshape(-1,10)
    for k in range(12):
        ob = bpy.data.objects[f'crystal_{k:02}']
        ob.hide_render = True
        rows = data[data[:,8]==k]
        p = np.array([v.co[:] for v in ob.data.vertices],dtype='f')[None,:,:]
        faces = np.array([f.vertices[:] for f in ob.data.polygons],dtype='i')
        q = rows[:,[3,5,4]][:,None,:]*np.array([1,-1,1],'f')
        t = np.cross(q,p)*2
        pos = (p+t*rows[:,None,6:7]+np.cross(q,t))*rows[:,None,7:8]+rows[:,None,[0,2,1]]*[1,-1,1]
        tri = faces+np.arange(len(rows))[:,None,None]*p.shape[1]
        mesh = bpy.data.meshes.new('dust')
        mesh.vertices.add(pos.size//3)
        mesh.vertices.foreach_set('co',pos.astype('f').ravel())
        mesh.loops.add(tri.size)
        mesh.loops.foreach_set('vertex_index',tri.astype('i').ravel())
        mesh.polygons.add(tri.size//3)
        mesh.polygons.foreach_set('loop_start',np.arange(0,tri.size,3,dtype='i'))
        mesh.update()
        mesh.materials.append(ob.data.materials[0])
        bpy.context.collection.objects.link(bpy.data.objects.new('dust',mesh))

def glass():
    nt = lens.data.materials[0].node_tree
    bs = nt.nodes['Principled BSDF']
    bs.inputs[0].default_value = (.042,.095,.25,1)
    tex = nt.nodes.new('ShaderNodeTexImage')
    tex.image = bpy.data.images.load(str(out/'flowers.webp'))
    tex.image.alpha_mode = 'CHANNEL_PACKED'
    tex.image.colorspace_settings.name = 'Non-Color'
    split = nt.nodes.new('ShaderNodeSeparateXYZ')
    nt.links.new(tex.outputs[0],split.inputs[0])
    snow = nt.nodes.new('ShaderNodeBsdfPrincipled')
    snow.inputs[0].default_value = (.62,.79,.98,1)
    snow.inputs['Roughness'].default_value = .38
    bump = nt.nodes.new('ShaderNodeBump')
    bump.inputs['Distance'].default_value = .00017
    nt.links.new(split.outputs[1],bump.inputs['Height'])
    nt.links.new(bump.outputs[0],snow.inputs['Normal'])
    mix = nt.nodes.new('ShaderNodeMixShader')
    nt.links.new(bs.outputs[0],mix.inputs[1])
    nt.links.new(snow.outputs[0],mix.inputs[2])
    nt.links.new(mix.outputs[0],nt.nodes.get('Material Output').inputs[0])
    nt.links.new(split.outputs[1],mix.inputs[0])
    return mix

rime()
mix = glass()
G.light()
scene = bpy.context.scene
scene.view_settings.look = 'AgX - Medium High Contrast'
scene.view_settings.exposure = .9
scene.render.image_settings.quality = 97
scene.cycles.max_bounces = 7
scene.cycles.use_denoising = True
views = {
    'rest':(M.CAMERA['rest'],0),
    'frozen':(M.CAMERA['rest'],0),
    'wide':(M.CAMERA['wide'],0),
    'left':(M.CAMERA['rest'],-25),
    'right':(M.CAMERA['rest'],25),
    'letters':(dict(fov=11,target=(0,0,.023),distance=.221),-15),
    'rim':(dict(fov=12,target=(-.065,.02,-.025),distance=.172),-22),
    'nose':(dict(fov=10,target=(0,0,-.04),distance=.19),7)
}
source = mix.inputs[0].links[0].from_socket
for v in args[1:]:
    mix.id_data.links.new(source,mix.inputs[0])
    if v in ('rest','letters','nose'):
        mix.id_data.links.remove(mix.inputs[0].links[0])
        mix.inputs[0].default_value = 0
    G.render(G.camera(v,*views[v]),target/(v+'.jpg'),(2560,1440),6)

