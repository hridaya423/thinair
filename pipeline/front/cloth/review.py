import sys, pathlib
sys.dont_write_bytecode = True
sys.path[:0] = [str(p) for p in pathlib.Path(__file__).resolve().parents[:2]]
from loom import *
import guide as G
import measure as M

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(OUT/'cloth.glb'))
bpy.ops.import_scene.gltf(filepath=str(OUT/'shell.glb'))
import json,struct
raw = (OUT/'shell.glb').read_bytes()
doc = json.loads(raw[20:20+struct.unpack_from('<I',raw,12)[0]])
colors = {m['name']:m['pbrMetallicRoughness'].get('baseColorFactor',[1,1,1,1]) for m in doc['materials']}
for m in bpy.data.materials:
    if not m.use_nodes:
        continue
    nt = m.node_tree
    b = nt.nodes.get('Principled BSDF')
    if not b:
        continue
    for node in list(nt.nodes):
        if node.type == 'VERTEX_COLOR':
            nt.nodes.remove(node)
    tex = next((node for node in nt.nodes if node.type=='TEX_IMAGE' and node.image.colorspace_settings.name=='sRGB'),None)
    if tex:
        nt.links.new(tex.outputs[0],b.inputs[0])
    else:
        for link in list(b.inputs[0].links):
            nt.links.remove(link)
        b.inputs[0].default_value = colors.get(m.name,(.04,.04,.04,1))
def fibres():
    data = np.fromfile(OUT/'fuzz.bin','<f4').reshape(-1,12)
    def xyz(k):
        return data[:,[k,k+2,k+1]]*[1,-1,1]
    p = xyz(0)
    q = p+(xyz(3)+xyz(6))*data[:,9:10]
    r = (p+q)*.5-xyz(6)*data[:,9:10]*.25
    d = unit(np.cross(q-p,[0,1,0]))*data[:,10:11]*.5
    grid('hair',stack([stack([x-d*s,x+d*s],1) for x,s in [(p,1),(r,.8),(q,.05)]],1))
    p,_,f = groups['hair'][0]
    G.poly('hair',p,f,(.14,.14,.16))

def rime():
    p = np.load(TMP/'crystals.npy')
    m = bpy.data.meshes.new('rime')
    m.vertices.add(len(p))
    m.vertices.foreach_set('co',p.ravel())
    m.loops.add(len(p))
    m.loops.foreach_set('vertex_index',np.arange(len(p),dtype='i'))
    m.polygons.add(len(p)//3)
    m.polygons.foreach_set('loop_start',np.arange(0,len(p),3,dtype='i'))
    m.update()
    mat = bpy.data.materials.new('rime')
    mat.use_nodes = True
    b = mat.node_tree.nodes['Principled BSDF']
    b.inputs[0].default_value = (.78,.86,.97,1)
    b.inputs['Roughness'].default_value = .29
    m.materials.append(mat)
    bpy.context.collection.objects.link(bpy.data.objects.new('rime',m))

fibres()
if (TMP/'crystals.npy').exists():
    rime()
G.light()
s = bpy.context.scene
s.render.image_settings.quality=97
s.cycles.max_bounces = 2
s.cycles.use_denoising = True
s.cycles.denoiser='OPTIX'
s.render.use_border = False
s.render.border_max_y = .47
s.view_settings.exposure = 1.35
s.view_settings.look = 'AgX - Medium High Contrast'
for name,view,turn in [('wide','wide',0),('rest','rest',0),('left','rest',-25),('right','rest',25)]:
    if '--' in sys.argv and name not in sys.argv[sys.argv.index('--')+1:]: continue
    G.render(G.camera(name,M.CAMERA[view],turn),TMP/(name+'.jpg'),(2560,1440),8)



