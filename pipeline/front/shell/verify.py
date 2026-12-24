from pathlib import Path
import sys
import numpy as np
import json
import struct

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0,str(HERE.parent))
import measure as M

out = HERE.parents[2]/'.cache/front'
raw = (out/'shell.glb').read_bytes()
end = 20+struct.unpack_from('<I',raw,12)[0]
doc = json.loads(raw[20:end])
views = doc['bufferViews']


def read(idx):
    a = doc['accessors'][idx]
    v = views[a['bufferView']]
    n = dict(SCALAR=1,VEC2=2,VEC3=3,VEC4=4)[a['type']]
    dtype = {5126:'<f4',5125:'<u4',5123:'<u2',5121:'u1'}[a['componentType']]
    off = end+8+v.get('byteOffset',0)+a.get('byteOffset',0)
    return np.frombuffer(raw,dtype,n*a['count'],off).reshape(-1,n)


total = 0
for m in doc['meshes']:
    q, = m['primitives']
    attr = {key:read(i) for key,i in q['attributes'].items()}
    assert set(attr)=={'POSITION','COLOR_0','TEXCOORD_0','NORMAL','TANGENT'}
    assert all(np.isfinite(a).all() for a in attr.values())
    t = read(q['indices']).reshape(-1,3)
    total += len(t)
    print(m['name'],len(t))
    if m['name']!='glass':
        continue
    p = attr['POSITION'][:,[0,2,1]]*[1,-1,1]
    x,y,z = p.T
    n = attr['NORMAL'][:,[0,2,1]]*[1,-1,1]
    uv = attr['TEXCOORD_0']*[1,-1]+[0,1]
    surface = np.abs(M.glass_y(x,z)-y)<1e-7
    outer = surface & (n[:,1]<-.6)
    err = np.linalg.norm(n[outer]-M.glass_normal(x[outer],z[outer]),axis=1)
    uv_err = np.abs(uv[outer]-M.glass_uv(x[outer],z[outer]))
    print('Optical vertices',outer.sum(),'max normal error',err.max(),'max UV error',uv_err.max())
    red = attr['COLOR_0'][outer,0].astype(float)
    if doc['accessors'][q['attributes']['COLOR_0']].get('normalized'):
        red /= np.iinfo(attr['COLOR_0'].dtype).max
    rim = M.outline(256)
    line = M.rim_point(rim[:,0],rim[:,1])
    d = np.roll(line,-1,axis=0)-line
    errors = []
    for points,colors in zip(np.array_split(p[outer],65),np.array_split(red,65)):
        delta = points[:,None]-line
        fraction = np.clip(np.sum(d*delta,axis=-1)/np.sum(d*d,axis=-1),0,1)
        expected = np.linalg.norm(delta-d*fraction[...,None],axis=-1).min(axis=1)
        errors.append(np.max(np.abs(np.minimum(expected,.012)-.012*colors)))
    print('Max gasket distance error in mm',max(errors)*1000)
    assert max(errors)<.000001 and red.max()==1 and red.min()==0
    _,idx = np.unique(p.astype('f'),axis=0,return_inverse=True)
    a = idx[t]
    edges = np.stack([a,np.roll(a,1,axis=1)],-1).reshape(-1,2)
    _,counts = np.unique(np.sort(edges,axis=-1),axis=0,return_counts=True)
    print('Edges without opposite',np.sum(counts!=2))
    assert np.all(counts==2)
    assert outer.sum()>=16384 and uv_err.max()<1.e-5 and err.max()<1.e-6
assert all(i['mimeType']=='image/webp' for i in doc['images'])
size = sum(views[i['bufferView']]['byteLength'] for i in doc['images'])
print('Triangles',total,'maps',size,'GLB',len(raw))
assert total<=220000 and size<=4500000
