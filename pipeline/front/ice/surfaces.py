import json
import struct
import numpy as np

def unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-12)

def read(path):
    glb = path.read_bytes()
    n = struct.unpack_from('<I',glb,12)[0]
    doc = json.loads(glb[20:20+n])
    def array(k):
        a = doc['accessors'][k]
        b = doc['bufferViews'][a['bufferView']]
        start = 28+n+b.get('byteOffset',0)+a.get('byteOffset',0)
        dtype = {5121:'u1',5123:'<u2',5125:'<u4',5126:'<f4'}[a['componentType']]
        arity = {'SCALAR':1,'VEC3':3,'VEC4':4}[a['type']]
        data = np.frombuffer(glb,dtype,a['count']*arity,start).reshape(-1,arity)
        return data/np.iinfo(dtype).max if a.get('normalized') else data
    surfaces = {}
    for ob in doc['nodes']:
        if 'mesh' not in ob:
            continue
        m = doc['meshes'][ob['mesh']]['primitives'][0]
        a = m['attributes']
        p = array(a['POSITION'])[:,[0,2,1]]*np.array([1,-1,1],'f')
        t = array(m['indices']).reshape(-1,3)
        red = array(a['COLOR_0'])[:,0][t].mean(1) if 'COLOR_0' in a else np.full(len(t),.65)
        surfaces[ob['name'].removeprefix('guide_')] = (p[t],red)
    return surfaces

def load(out):
    parts = {}
    for file,names in [('shell',['frame','helmet']),('cloth',['face','jacket'])]:
        path = out/(file+'.glb')
        if path.exists():
            parts.update(read(path))
        else:
            parts.update({k:v for k,v in read(out/'guide.glb').items() if k in names})
    print('Contact meshes',list(parts))
    return parts
