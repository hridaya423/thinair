import sys
import bpy
from pathlib import Path
from mathutils import Matrix

sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).parent))
import frame
import fittings
import joinery as j
from joinery import *

work=Path(sys.argv[sys.argv.index('--')+1])
state=sys.argv[-2]
samples=int(sys.argv[-1])
bpy.ops.wm.read_factory_settings(use_empty=True)
frame.frame()
frame.mantle()
fittings.lampwork()
fittings.rope()
fittings.signal()
objects=build()
scene=bpy.context.scene
bpy.context.view_layer.objects.active=objects['lodge']
objects['globe'].visible_shadow=False

if state=='model':
    for ob in objects.values(): ob.data.color_attributes.remove(ob.data.color_attributes['Tint'])
    bpy.ops.export_scene.gltf(filepath=str(work/'start.glb'),export_yup=True,export_materials='NONE',export_vertex_color='ACTIVE',export_animations=False)
else:
    if state=='open':
        for i,x in enumerate(frame.hinges):
            p=V((x,3.384,0))
            ob=objects['leaf'+str(i)]
            ob.matrix_world=Matrix.Translation(p) @ Matrix.Rotation((1 if i%2==0 else -1)*pi*.508,4,'Z') @ Matrix.Translation(-p)
    scene.render.engine='CYCLES'
    prefs=bpy.context.preferences.addons['cycles'].preferences
    prefs.compute_device_type='OPTIX'
    prefs.get_devices()
    for dev in prefs.devices: dev.use=(dev.type=='OPTIX')
    scene.cycles.device='GPU'
    scene.cycles.samples=samples
    scene.cycles.max_bounces=6
    scene.cycles.diffuse_bounces=5
    scene.cycles.use_adaptive_sampling=False
    scene.cycles.sample_clamp_indirect=2.5
    scene.world=bpy.data.worlds.new('Snow')
    scene.world.use_nodes=True
    world=scene.world.node_tree.nodes.get('Background')
    world.inputs[0].default_value=(.62,.783,1,1)
    world.inputs[1].default_value=1.58
    lights=bpy.data.collections.new('COL_Lights')
    scene.collection.children.link(lights)
    def light(name,kind,energy,col,p,rad,direction=None):
        data=bpy.data.lights.new(name,kind)
        data.energy=energy
        data.color=col
        ob=bpy.data.objects.new(name,data)
        lights.objects.link(ob)
        ob.location=(p.x,-p.z,p.y)
        if direction is not None:
            x,y,z=direction
            ob.rotation_euler=V((x,-z,y)).to_track_quat('-Z','Y').to_euler()
        if kind=='SUN':
            data.angle=rad
        elif kind=='AREA':
            data.shape='RECTANGLE'
            data.size,data.size_y=rad
        else:
            data.shadow_soft_size=rad
        return ob
    # Local +Z points up the course. At the start the sun is high on the
    # left and slightly behind the skier. Only sky and reflected daylight
    # come back through the door gaps from the downhill snowfield.
    light('LGT_Key_Wick','POINT',36,(1,.50,.196),fittings.lamp,.069)
    light('LGT_Sun_Afternoon','SUN',6.8,(1,.804,.587),V((0,0,0)),.014,(.935,-.30,-.19))
    light('LGT_Fill_Snowfield','AREA',640,(.79,.895,1),V((1.4,-2.57,-6.26)),(6.42,3.8),(0,.64,1))
    light('LGT_Fill_UphillSnow','AREA',235,(.492,.716,1),V((1.31,3.86,4.85)),(5.8,1.92),(0,-.47,-1))
    image=bpy.data.images.new('Radiance',size,size,alpha=True,float_buffer=True)
    mat=bpy.data.materials.new('Larch')
    mat.use_nodes=True
    links=mat.node_tree.links
    nodes=mat.node_tree.nodes
    diffuse=nodes.new('ShaderNodeBsdfDiffuse')
    attr=nodes.new('ShaderNodeVertexColor')
    attr.layer_name='Tint'
    links.new(attr.outputs[0],diffuse.inputs[0])
    links.new(diffuse.outputs[0],nodes['Material Output'].inputs[0])
    tex=nodes.new('ShaderNodeTexImage')
    tex.image=image
    nodes.active=tex
    for o in objects.values():
        o.data.materials.append(mat)
    bpy.ops.object.bake(type='DIFFUSE',pass_filter={'DIRECT','INDIRECT','COLOR'},uv_layer='Light',margin_type='EXTEND',margin=margin,use_clear=True)
    data=np.empty(size*size*4,'f')
    image.pixels.foreach_get(data)
    data=data.reshape(size,size,4)[::-1,:,:3]
    print('Range',np.percentile(data,[25,50,75,95,99,99.9,100]))
    np.save(work/(state+'.npy'),data)

