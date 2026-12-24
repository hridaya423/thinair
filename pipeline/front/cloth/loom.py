from pathlib import Path
import bpy
import numpy as np
from numpy import sin, cos, pi, exp, stack, linspace as line

OUT = Path(__file__).resolve().parents[3] / '.cache/front'
TMP = OUT / 'cloth'
TMP.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(1909)
groups = {}
yarn_normals = []
palette = dict(knit=(.042,.043,.049), merino=(.023,.023,.029), jacket=(.38,.062,.008), powder=(.78,.84,.91),
               fleece=(.016,.018,.021),
               steel=(.19,.17,.14), topstitch=(.58,.27,.07))


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-10)


def vec(*args):
    return stack(np.broadcast_arrays(*args), -1)


def sat(x):
    return np.clip(x, 0, 1)


def grid(name, p, uv=None, flip=False):
    h,w = p.shape[-3:-1]
    if uv is None:
        uv = vec(line(0,1,w),line(0,1,h)[:,None])
    uv = np.broadcast_to(uv,p.shape[:-1]+(2,))
    a = np.arange(p.size//3).reshape(-1,h,w)[:,:-1,:-1].reshape(-1,1)
    f = a + [0,1,w+1,w]
    groups.setdefault(name,[]).append((p.reshape(-1,3),uv.reshape(-1,2),f[:,::-1] if flip else f))


def bake():
    tris = 0
    for name, parts in groups.items():
        p,uv,_ = [np.concatenate(x) for x in zip(*parts)]
        ix = np.cumsum([0]+[len(a) for a,_,_ in parts])
        f = np.concatenate([c+i for i,(_,_,c) in zip(ix,parts)])
        assert np.isfinite(p).all() and np.isfinite(uv).all()
        print(name,len(f)*2,flush=True)
        tris += 2*len(f)
        m = bpy.data.meshes.new(name)
        m.from_pydata((p*.001).tolist(),[],f.tolist())
        m.update()
        m.shade_smooth()
        if name=='knit':
            smooth = np.concatenate(yarn_normals)
            assert len(smooth)==len(p)
            m.normals_split_custom_set_from_vertices(smooth.tolist())
        obj = bpy.data.objects.new(name,m)
        bpy.context.collection.objects.link(obj)
        m.uv_layers.new().data.foreach_set('uv',uv[f].astype('f').ravel())
        x,y,z = p.T
        mouth = exp(-(x/32)**2-((z+76)/30)**2)
        wind = .53-.4*np.tanh(x/80)
        rime = .09+.16*wind+.16*sat((z+220)/140)+.15*mouth
        rime += .07*sin(x*2.7+z*1.85)+.07*sin(y*2.07+z*.15)
        water = .18+.15*sin(x*.47+.32*sin(z*.32))
        sun = wind+.15*sin(.08*z)
        if name == 'knit':
            crest = exp(-((z+63-21*exp(-(x/26)**2))/5.8)**2)
            raised = sat(.35-.48*smooth[:,1]+.5*smooth[:,2])
            rime += .09*raised+crest*(.25+.28*raised)
            water += .43*mouth
            sun -= .24*crest
        elif name == 'jacket':
            normals = np.array([v.normal[:] for v in m.vertices])
            rime = sat((abs(x)-55)/79)*sat(.58+.5*normals[:,2])
            water = sat(.26+.26*sin(.29*x+.4*cos(z))+.33*cos(.36*y+.16*z)+.19*sin(.11*x-.72*z))
            sun = sat(.51+.36*normals[:,2]-.12*normals[:,1])
        colour = vec(sat(rime),sat(water),sat(sun),1)
        attr = m.color_attributes.new(name='COLOR_0',type='FLOAT_COLOR',domain='POINT')
        attr.data.foreach_set('color',colour.astype('f').ravel())
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        b = mat.node_tree.nodes['Principled BSDF']
        from maps import finish
        finish(mat,b,name)
        m.materials.append(mat)
    print('triangles',tris,flush=True)
    assert tris<=930000
    path = TMP/'stage.glb'
    bpy.ops.export_scene.gltf(filepath=str(path),export_yup=True,export_tangents=True,export_vertex_color='ACTIVE',
                              export_image_format='WEBP',export_image_quality=90)
    path.replace(TMP/'full.glb')
    (TMP/'stage.bin').replace(OUT/'fuzz.bin')


def cord(name,p,radius,steps=6,up=(0,-1,0)):
    p = np.asarray(p)
    tangent = unit(np.gradient(p,axis=-2))
    i = unit(np.cross(tangent,up))
    j = np.cross(tangent,i)
    a = line(0,2*pi,steps+1)
    profile = i[...,None,:]*cos(a[:,None])+j[...,None,:]*sin(a[:,None])
    grid(name,p[...,None,:]+np.asarray(radius)[...,None,None]*profile)
