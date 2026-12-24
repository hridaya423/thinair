import json,struct
from pathlib import Path
import numpy as np
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

root = Path(__file__).resolve().parents[3]/'.cache/front'
tmp = root/'cloth'


class Asset:
    def __init__(self,path):
        raw = path.read_bytes()
        n = struct.unpack_from('<I',raw,12)[0]
        self.doc = json.loads(raw[20:20+n])
        self.views = self.doc['bufferViews']
        self.buffers = [raw[28+n+v.get('byteOffset',0):28+n+v.get('byteOffset',0)+v['byteLength']] for v in self.views]
        self.parts = {}
        for mesh in self.doc['meshes']:
            prim, = mesh['primitives']
            i = prim['indices']
            p = self.data(prim['attributes']['POSITION'])
            self.parts[mesh['name']] = (p*1000,self.data(i).reshape(-1,3),prim)

    def data(self,i):
        a = self.doc['accessors'][i]
        dtype = {5121:'u1',5123:'<u2',5125:'<u4',5126:'<f4'}[a['componentType']]
        return np.frombuffer(self.buffers[a['bufferView']],dtype).reshape(a['count'],-1)

    def replace(self,i,data):
        a = self.doc['accessors'][i]
        k = a['bufferView']
        assert not a.get('byteOffset') and 'byteStride' not in self.views[k]
        self.buffers[k] = data.tobytes()
        self.views[k]['byteLength'] = len(self.buffers[k])
        a['count'] = len(data)
        if 'min' in a:
            a['min'],a['max'] = data.min(0).tolist(),data.max(0).tolist()

    def save(self,path):
        buf = bytearray()
        for view,block in zip(self.views,self.buffers):
            view['byteOffset'] = len(buf)
            buf.extend(block)
            buf.extend(bytes(-len(buf)%4))
        self.doc['buffers'][0]['byteLength'] = len(buf)
        header = json.dumps(self.doc,separators=(',',':')).encode()
        header += b' '*(-len(header)%4)
        path.write_bytes(struct.pack('<4sIII4s',b'glTF',2,28+len(header)+len(buf),len(header),b'JSON')+header+
                         struct.pack('<I4s',len(buf),b'BIN\x00')+buf)


def visible(cloth):
    shell = Asset(root/'shell.glb')
    points,faces,offset = [],[],0
    for p,f,_ in [*cloth.parts.values(),*shell.parts.values()]:
        points.append(p)
        faces.append(f.astype('i')+offset)
        offset += len(p)
    bvh = BVHTree.FromPolygons(np.concatenate(points).tolist(),np.concatenate(faces).tolist(),all_triangles=True)
    cast = bvh.ray_cast
    masks = {}
    for name,(p,f,_) in cloth.parts.items():
        if name not in ('merino','knit'):
            continue
        q = p[f].mean(1)
        seen = np.zeros(len(q),bool)
        for eye in [(0,10,363),(-190,26,314),(190,26,314),(-556,-134,920),(556,-134,920),(0,150,1100),(0,-65,334)]:
            idx = np.nonzero(~seen)[0]
            d = eye-q[idx]
            d = d/np.linalg.norm(d,axis=1,keepdims=True)
            start = q[idx]+.012*d
            seen[idx] = np.fromiter((cast(a,b)[0] is None for a,b in zip(start.tolist(),d.tolist())),bool,len(idx))
        masks[name] = seen
        print(name,len(f),seen.sum(),flush=True)
    np.savez(tmp/'seen.npz',**masks)


def compact(cloth):
    masks = np.load(tmp/'seen.npz')
    count = 0
    for name,(p,f,prim) in cloth.parts.items():
        q = p[f].mean(1)
        keep = np.ones(len(q),bool)
        if name in ('knit','merino'):
            seen = masks[name]
            touches = np.zeros(len(p),bool)
            touches[f[seen]] = True
            tree = KDTree(int(seen.sum()))
            for i,pt in enumerate(q[seen].tolist()):
                tree.insert(pt,i)
            tree.balance()
            dist = np.fromiter((tree.find(pt)[2] for pt in q.tolist()),float,len(q))
            if name=='knit':
                keep = (touches[f].any(1)|(dist<.94))&(q[:,1]>-96)&(q[:,2]>-172)
            else:
                keep = (dist<16)|((q[:,2]>-174)&(q[:,1]>-120)&(q[:,1]<65))
        print(name,len(f),keep.sum())
        count += keep.sum()
        chosen,ix = np.unique(f[keep].ravel(),return_inverse=True)
        cloth.replace(prim['indices'],ix.reshape(-1,1).astype(f.dtype))
        for i in prim['attributes'].values():
            cloth.replace(i,cloth.data(i)[chosen])
    print('Visible budget',count)
    assert count<=434169
    path = tmp/'light.glb'
    cloth.save(path)
    path.replace(root/'cloth.glb')


if __name__=='__main__':
    import sys
    cloth = Asset(tmp/'full.glb')
    if '--reuse' not in sys.argv or not (tmp/'seen.npz').exists():
        visible(cloth)
    compact(cloth)
