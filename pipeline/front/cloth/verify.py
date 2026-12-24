from pathlib import Path
import json, struct
import numpy as np

root = Path(__file__).resolve().parents[3]/'.cache/front'
raw = (root/'cloth.glb').read_bytes()
size = struct.unpack_from('<I',raw,12)[0]
doc = json.loads(raw[20:20+size])
views = doc['bufferViews']
def attr(k):
    acc = doc['accessors'][k]
    view = views[acc['bufferView']]
    dtype = {5126:'<f',5121:'u1',5123:'<u2',5125:'<u4'}[acc['componentType']]
    width = {'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4}[acc['type']]
    return np.frombuffer(raw,dtype=dtype,count=acc['count']*width,
                         offset=28+size+view.get('byteOffset',0)+acc.get('byteOffset',0)).reshape(-1,width)

expected = {'knit','merino','jacket','fleece','powder','steel','topstitch'}
assert {mesh['name'] for mesh in doc['meshes']}==expected
total = 0
for mesh in doc['meshes']:
    prim, = mesh['primitives']
    fields = prim['attributes']
    assert {'POSITION','NORMAL','TANGENT','TEXCOORD_0','COLOR_0'} <= fields.keys()
    assert all(np.isfinite(attr(k)).all() for k in fields.values())
    points = attr(fields['POSITION'])
    faces = attr(prim['indices']).reshape(-1,3)
    total += len(faces)
    a,b,c = points[faces].transpose(1,0,2)
    area = np.linalg.norm(np.cross(a-b,a-c),axis=1)
    assert (area>1e-14).all()
    assert np.allclose(np.linalg.norm(attr(fields['NORMAL']),axis=1),1,atol=.001)
    assert np.allclose(np.linalg.norm(attr(fields['TANGENT'])[:,:3],axis=1),1,atol=.001)
    print(mesh['name'],len(faces))
    assert np.ptp(attr(fields['COLOR_0']),axis=0)[:3].all()
for m in doc['materials']:
    assert 'normalTexture' in m and 'occlusionTexture' in m
    assert {'baseColorTexture','metallicRoughnessTexture'} <= m['pbrMetallicRoughness'].keys()
assert all(a['mimeType']=='image/webp' for a in doc['images'])
textures = sum(views[a['bufferView']]['byteLength'] for a in doc['images'])
assert total<=434169 and textures<=6000000
data = np.fromfile(root/'fuzz.bin','<f4').reshape(-1,12)
assert np.isfinite(data).all() and 30000<=len(data)<=60000
assert np.allclose(np.linalg.norm(data[:,3:6],axis=1),1)
assert (data[:,9:11]>0).all() and (data[:,11]>=0).all() and (data[:,11]<=1).all()
print(total,'tris',len(raw),'bytes',textures,'WebP bytes',len(data),'fibres')


rows = np.fromfile(root/'rime.bin','<f4').reshape(-1,10)
assert len(rows)==43900 and np.isfinite(rows).all()
assert np.allclose(np.linalg.norm(rows[:,3:7],axis=1),1,atol=1.e-5)
assert set(rows[:,8])<=set(range(12))
assert ((rows[:,9]>=0)&(rows[:,9]<=1)).all()
print('Rime',len(rows),'instances')


def check_fit():
    import sys
    from scipy.spatial import cKDTree
    sys.dont_write_bytecode = True
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'ice'))
    import surfaces
    def vertices(filename,name):
        points = surfaces.read(root/filename)[name][0]
        return np.unique(points.reshape(-1,3),axis=0)*1000
    foam = vertices('shell.glb','foam')
    face = vertices('guide.glb','face')
    mask = vertices('cloth.glb','merino')
    contact = face[cKDTree(foam).query(face)[0]<3]
    gap = cKDTree(mask).query(contact)[0]
    print(len(contact),'contact samples, max distance to knit backing in mm',gap.max())
    assert gap.max()<=3


if (root/'shell.glb').exists() and (root/'guide.glb').exists():
    check_fit()
