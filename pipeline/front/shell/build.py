from pathlib import Path
import sys
import json
import struct
import bpy
import numpy as np

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path[:0] = [str(HERE), str(HERE.parent)]
import measure as M
import hardware

OUT = HERE.parents[2] / '.cache/front/shell'
OUT.mkdir(parents=True, exist_ok=True)
args = sys.argv[sys.argv.index('--') + 1:]
parts = {}
pi = np.pi
sin, cos = np.sin, np.cos


def xyz(*args):
    return np.stack(np.broadcast_arrays(*args), -1)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def grid(name, p, uv=None, reverse=False, frost=0.5, norm=None, keep=None):
    rows, cols = p.shape[:2]
    idx = np.arange(rows * cols).reshape(rows, cols)
    faces = xyz(idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1])
    if keep is not None:
        faces = faces[keep]
    if reverse:
        faces = faces[..., ::-1]
    if uv is None:
        u = np.cumsum(np.linalg.norm(np.diff(p, axis=1), axis=2), axis=1).mean(0)
        v = np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=2), axis=0).mean(1)
        uv = xyz(np.r_[0,u], np.r_[0,v][:,None]) / .032
    parts.setdefault(name, []).append((p.reshape(-1,3), faces.reshape(-1,4), uv.reshape(-1,2),
        np.broadcast_to(frost, (rows,cols)).reshape(-1), norm))


def rim_distance(p):
    start = p[-1,:-1]
    edge = np.diff(p[-1],axis=0)
    squared = np.sum(edge*edge,axis=1)
    distance = np.empty(p.shape[:2])
    for i,row in enumerate(p):
        offset = row[:,None]-start
        t = np.clip(np.sum(offset*edge,axis=-1)/squared,0,1)
        delta = offset-t[...,None]*edge
        distance[i] = np.sqrt(np.min(np.sum(delta*delta,axis=-1),axis=-1))
    return np.clip(distance/.012,0,1)


def lens():
    q = M.outline(256)
    q = np.vstack([q,q[0]])
    s = np.linspace(1/65,1,65)[:,None,None]
    x,z = np.moveaxis([0,.015] + (q-[0,.015])*s, -1, 0)
    n = M.glass_normal(x,z)
    p = M.rim_point(x,z)
    uv = M.glass_uv(x,z)
    distance = rim_distance(p)
    grid('glass',p,uv,frost=distance,norm=n)
    grid('glass',p-.0012*n,uv,True,distance,-n)
    d = unit(np.roll(p[-1,:-1],-1,axis=0)-np.roll(p[-1,:-1],1,axis=0))
    d = np.vstack([d,d[0]])
    outward = unit(np.cross(n[-1], d))
    a = np.array([[0,0],[.1,.08],[.14,.19],[.14,1.01],[.1,1.12],[0,1.2]])[:,:,None,None]*.001
    edge = p[-1]+a[:,0]*outward-a[:,1]*n[-1]
    tilt = np.radians([0,48,90,90,132,180])[:,None,None]
    edge_n = n[-1]*cos(tilt)+outward*sin(tilt)
    grid('glass',edge,M.glass_uv(edge[...,0],edge[...,2]),frost=0,norm=edge_n)
    rows = np.r_[0:65:4]
    grid('glass',p[rows]-.0047*n[rows],uv[rows],frost=distance[rows],norm=n[rows])
    grid('glass',p[rows]-.00518*n[rows],uv[rows],True,distance[rows],-n[rows])
    edge = np.stack([p[-1]-.0047*n[-1],p[-1]-.00518*n[-1]])
    grid('glass',edge,uv[-2:],frost=0,norm=np.stack([outward,outward]))
    gasket = []
    for width,depth in [(0,4.7),(0,1.2),(4.1,1.2),(4.44,1.34),(4.52,1.65),(4.53,4.31),(4.42,4.61),(4.05,4.7),(0,4.7)]:
        point = p[-1]-width*.001*outward
        gasket.append(M.rim_point(point[:,0],point[:,2],-.001*depth))
    grid('liner',np.stack(gasket),reverse=True,frost=.01)


def rim():
    q = M.outline(384)
    d = unit(np.roll(q,-1,0)-np.roll(q,1,0))
    out = d[:,::-1]*[-1,1]
    def sweep(name, profile, f):
        r,h = np.asarray(profile).T[:,:,None]*.001
        side = np.abs(q[:,0])
        bottom = np.clip(-q[:,1]/.026,0,1)
        cheek = np.exp(-((side-.051)/.028)**2)
        sag = .00016*sin(q[:,0]*129+q[:,1]*90)+.000055*cos(q[:,0]*940-q[:,1]*362)
        pressure = 1-.59*bottom*np.exp(-(side/.018)**2)+.25*bottom*cheek+.32*(side/.09)**5
        h = h*np.where(h<-.005,1+(pressure-1)*np.clip((-h-.005)/.018,0,1),1)
        width = r*(1-.185*bottom*cheek)+sag*np.clip(r/.007,0,1)
        clamp = bottom*np.exp(-(side/.015)**2)
        h = h*(1-.26*clamp*(h>0))
        width -= .00051*clamp*np.exp(-((r-.001)/.002)**2)
        h += sag*np.clip(r/.006,0,1)+.00008*sin(944*q[:,0]+216*q[:,1])
        x,z = np.moveaxis(q+width[...,None]*out,-1,0)
        p = M.rim_point(x,z,h)
        p = np.concatenate([p,p[:,:1]],1)
        uv = None
        if name=='frame':
            dist = np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=-1).mean(1))]
            uv = xyz(np.linspace(0,5,p.shape[1]),.38+dist[:,None]/.042)
        keep = None
        if name=='frame':
            sites = [(24,i%384,2,11) for i in range(-55,56,15) if i+11<0 or i>0]
            keep = hardware.vents(grid,p,sites,False)
        grid(name,p,uv,frost=np.array(f).reshape(-1,1)*.86,keep=keep)
    sweep('frame', [(-.4,-2),(-.4,.4),(-.35,1.15),(-.1,1.6),(.35,1.88),(.92,1.96),(1.4,1.8),(1.7,1.45),(1.87,.55),(2.22,.42),(2.46,.97),(2.72,2.35),(3.35,3.15),(4.2,3.57),(5.35,3.61),(6.55,3.14),(7.55,2.44),(8.15,1.79),(8.44,.42),(8.56,-.86),(8.7,-1.2),(8.96,-1.4),(8.8,-1.65),(8.7,-1.9),(8.95,-4),(8.9,-8),(8.5,-15),(8,-22),(7.2,-24),(5,-25),(-3,-25),(-4,-23),(-4,-3),(-.4,-2)],
        [.1,.28,.58,.75,.82,.8,.64,.44,.22,.18,.46,.61,.77,.92,.87,.8,.76,.6,.46,.3,.42,.6,.38,.34,.29,.24,.2,.16,.15,.15,.12,.08,.05,.1])
    for name,h,w in [('foam',-23,4.5),('liner',-27,5),('foam',-31,8)]:
        sweep(name,[(-5,h-1),(-4,h),(7,h),(8,h-1),(8.2,h-w+.8),(7,h-w),(-4,h-w),(-5,h-w+1),(-5,h-1)],.35)


def shell_uv(p):
    x,y,z = np.moveaxis(p,-1,0)
    a = np.arctan2(x/.121,(.152-y)/.15)
    lat = np.arcsin(np.clip((z-.04)/.13,-1,1))
    u = np.interp(a,[-pi,-1.25,1.25,pi],[0,.08125,.91875,1])
    v = np.interp(lat,[-1.14,-.08,.36,1.571],[0,.12,.84,1])
    return xyz(u,v)


def helmet():
    a = np.linspace(-pi,pi,193)
    low = np.interp(abs(a),[0,.34,.62,.84,1.025,1.22,1.4,1.52,1.67,1.89,pi],
                      [56,55,48,36,12,-8,-20,-34,-60,-75,-75])*.001
    weights = np.exp(-(np.arange(-4,5)/2.)**2)
    low = np.convolve(np.pad(low,4,mode='wrap'),weights/weights.sum(),mode='valid')
    t = np.arcsin((low-.04)/.13)
    def cap(t, inset=0):
        return xyz((.121-inset)*sin(a)*cos(t),.152-(.15-inset)*cos(a)*cos(t),.04+(.13-inset)*sin(t))
    lat = t+(pi/2-.0001-t)*np.linspace(0,1,53)[:,None]
    body = cap(lat)
    cut = [(i+(5 if j in (66,119) else 0),j,4,7) for i in [10,23] for j in [66,77,88,97,108,119]]
    keep = hardware.vents(grid,body,cut,True,shell_uv)
    grid('helmet',body,shell_uv(body),frost=.38+.31*np.exp(-(lat-t)*10),keep=keep)
    grid('liner',cap(lat[::4],.016),reverse=True,frost=.07)
    for side in [-1,1]:
        i = 96+side*38
        n = unit((body[3,i]-[0,.152,.04])/np.square([.121,.15,.13]))
        put,box,screw = hardware.fitting(grid,body[3,i]*1000,n)
        screw(0,0,.36,3.74)
        i = 96+side*20
        n = unit((body[5,i]-[0,.152,.04])/np.square([.121,.15,.13]))
        put,box,screw = hardware.fitting(grid,body[5,i]*1000,n)
        screw(0,0,.24,2.53)
    profile = [(16,2),(15,0),(11,-.6),(5,-.8),(2,-.5),(.7,-.84),(-.47,-.1),(-.9,1.28),(-.91,2.6),(-.6,3.84),(.16,4.57)]
    grid('trim',np.stack([cap(t+b/130,r*.001) for r,b in profile]),frost=.76)


def strap():
    a = np.linspace(.964,2*pi-.964,145)
    def band(v,r,a=a):
        z = v+.012-.012*cos(a)*1.4+.00039*sin(a*15)+.00017*cos(a*32)
        r = r+.00028*sin(306*v+4*a)+.00016*cos(639*v-31*a)
        r = r+.0028*np.exp(-((a-4.67)/.043)**2)
        k = np.sqrt(1-((z-.04)/.13)**2)
        return xyz((.121*k+r)*sin(a),.152-(.15*k+r)*cos(a),z)
    v = np.linspace(-.0225,.0225,19)[:,None]
    grid('strap',band(v,.003),xyz(np.linspace(0,10,len(a)),v/.045+.5),frost=.4)
    grid('liner',band(v,.001),reverse=True,frost=.1)
    for side in [-1,1]:
        for z in [-.018,.018]:
            for i in range(28):
                ax = np.linspace(1.046+i*.027,1.065+i*.027,5)
                if side<0:
                    ax = 2*pi-ax
                p = band(z+.0003,.00312+.00023*sin(np.linspace(0,pi,5)),ax)
                hardware.tube(grid,'thread',p*1000,.117,4)
        edge = np.array([[22.2,3],[22.48,2.8],[22.5,2],[22.4,1.2],[22.1,1]])
        grid('trim',np.stack([band(side*z*.001,r*.001) for z,r in edge]),reverse=side<0,frost=.49)
        for stripe in [.006,.016]:
            grid('trim',np.stack([band(side*(stripe+z*.001),r*.001) for z,r in [(-1,1),(-.7,.4),(.7,.4),(1,1)]]),reverse=side>0,frost=.15)


palette = {
    'hardware': ((.21,.21,.19),.32,.85),
    'thread': ((.51,.19,.078),.72,0),
    'glass': ((.15,.23,.42),.05,1),
    'helmet': ((.046,.051,.062),.53,0),
    'trim': ((.019,.021,.024),.41,0),
    'frame': ((.024,.024,.027),.43,0),
    'foam': ((.022,.019,.018),.91,0),
    'liner': ((.009,.01,.012),.81,0),
    'strap': ((.51,.043,.014),.78,0)
}


def material(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes['Principled BSDF']
    color, rough, metal = palette[name]
    b.inputs['Base Color'].default_value = (*color,1)
    b.inputs['Roughness'].default_value = rough
    b.inputs['Metallic'].default_value = metal
    key = {'trim':'frame','liner':'foam'}.get(name,name)
    if key=='glass':
        return m
    nodes = m.node_tree.nodes
    link = m.node_tree.links.new

    def tex(kind):
        node = nodes.new('ShaderNodeTexImage')
        node.image = bpy.data.images.load(str(OUT/(key+'_'+kind+'.png')),check_existing=True)
        if kind!='base':
            node.image.colorspace_settings.name='Non-Color'
        return node.outputs[0]

    link(tex('base'),b.inputs['Base Color'])
    normal = nodes.new('ShaderNodeNormalMap')
    link(tex('normal'),normal.inputs['Color'])
    link(normal.outputs[0],b.inputs['Normal'])
    channels = nodes.new('ShaderNodeSeparateColor')
    link(tex('orm'),channels.inputs[0])
    link(channels.outputs[1],b.inputs['Roughness'])
    link(channels.outputs[2],b.inputs['Metallic'])
    settings = bpy.data.node_groups.get('glTF Material Output')
    if settings is None:
        settings = bpy.data.node_groups.new('glTF Material Output','ShaderNodeTree')
        settings.interface.new_socket(name='Occlusion',in_out='INPUT',socket_type='NodeSocketFloat')
    node = nodes.new('ShaderNodeGroup')
    node.node_tree = settings
    link(channels.outputs[0],node.inputs['Occlusion'])
    return m


def assemble(name, blocks):
    points,faces,uvs,red,norms = zip(*blocks)
    p = np.concatenate(points)
    f = np.concatenate([q+i for q,i in zip(faces,np.cumsum([0]+list(map(len,points))))])
    data = bpy.data.meshes.new(name)
    faces = f.tolist()
    uv = np.concatenate(uvs)
    colors = np.concatenate(red)
    triangles = len(f)*2
    if name=='glass':
        for j,depth in [(0,0),(1,.0012),(3,.0047),(4,.00518)]:
            start = len(p)
            ring = np.arange(257)+sum(map(len,points[:j]))
            n = M.glass_normal(0,.015)
            center = M.rim_point(0,.015,-depth)
            p = np.vstack([p,center])
            uv = np.vstack([uv,M.glass_uv(0,.015)])
            colors = np.r_[colors,1.]
            fan = xyz(ring[1:],ring[:-1],start)
            faces.extend((fan[:,::-1] if j in (1,4) else fan).tolist())
            triangles += len(fan)
    data.from_pydata(p.tolist(),[],faces)
    data.update()
    data.shade_smooth()
    if norms[0] is not None:
        normals = np.concatenate([nn.reshape(-1,3) if nn is not None else np.zeros_like(v) for v,nn in zip(points,norms)])
        data.normals_split_custom_set_from_vertices(np.vstack([normals,n,-n,n,-n]).tolist())
    layer = data.uv_layers.new(name='glass_uv' if name=='glass' else 'uv')
    ids = np.empty(len(data.loops),dtype='i')
    data.loops.foreach_get('vertex_index',ids)
    layer.data.foreach_set('uv',np.ascontiguousarray(uv[ids],dtype='f').ravel())
    x,y,z = p.T
    noise = .08*sin(181*x+60*z)*cos(307*z+90*y)+.05*sin(437*y-500*x)
    water = .18+.29*(z<0)+.24*sin(240*x+2*sin(57*z))**6+noise
    if name=='helmet':
        water *= .19
    light = .52-3.6*x-1.6*y+2.4*z+noise
    rgb = xyz(colors+noise*(name!='glass'), water, light, 1).clip(0,1)
    data.color_attributes.new(name='COLOR_0',type='FLOAT_COLOR',domain='POINT').data.foreach_set('color',rgb.astype('f').ravel())
    ob = bpy.data.objects.new(name,data)
    bpy.context.collection.objects.link(ob)
    data.materials.append(material(name))
    print(name,len(p),triangles)
    assert np.isfinite(p).all() and not data.validate()
    return triangles


def polish_optics(doc,glb):
    base = 28+struct.unpack_from('<I',glb,12)[0]
    attrs = next(m for m in doc['meshes'] if m['name']=='glass')['primitives'][0]['attributes']

    def field(key,k):
        a = doc['accessors'][attrs[key]]
        view = doc['bufferViews'][a['bufferView']]
        assert a['componentType']==5126 and 'byteStride' not in view
        offset = base+view.get('byteOffset',0)+a.get('byteOffset',0)
        return np.frombuffer(glb,'<f4',a['count']*k,offset).reshape(-1,k)

    x,z,depth = field('POSITION',3).astype('d').T
    n = field('NORMAL',3)
    t = field('TANGENT',4)[:,:3]
    exterior = np.abs(depth+M.glass_y(x,z))<1.e-7
    normal = M.glass_normal(x,z)[:,[0,2,1]]*[1,1,-1]
    n[exterior] = normal[exterior]
    tangent = unit(xyz(np.ones_like(x),0,-x/np.sqrt(.115**2-x*x)))
    t[exterior] = tangent[exterior]


def build():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    lens()
    rim()
    helmet()
    strap()
    hardware.details(grid)
    total = sum(assemble(*item) for item in parts.items())
    print('Triangles',total)
    assert total <= 220000
    path = OUT / 'stage.glb'
    bpy.ops.export_scene.gltf(filepath=str(path),export_yup=True,export_image_format='WEBP',export_image_quality=90,
        export_tangents=True,export_vertex_color='ACTIVE',export_animations=False)
    glb = bytearray(path.read_bytes())
    doc = json.loads(glb[20:20+struct.unpack_from('<I',glb,12)[0]])
    polish_optics(doc,glb)
    path.write_bytes(glb)
    for m in doc['meshes']:
        assert {'POSITION','NORMAL','TANGENT','TEXCOORD_0','COLOR_0'} <= m['primitives'][0]['attributes'].keys()
    sizes = {i['name']: doc['bufferViews'][i['bufferView']]['byteLength'] for i in doc['images']}
    print(sizes)
    print('Texture bytes',sum(sizes.values()))
    assert sum(sizes.values()) < 4500000
    if 'test' not in args:
        path.replace(OUT.with_suffix('.glb'))


build()
