import json
import struct

import numpy as np
import torch

DEV = 'cuda'
CELL = .3
LOW = np.array([-118., -80., -72.])
SIZE = np.array([788, 540, 292])
KINDS = dict(glass=1, frame=2, foam=3, helmet=4, trim=4, hardware=2, strap=5, thread=5, liner=4,
             merino=6, knit=6, fleece=6, jacket=7, topstitch=7, steel=2)


def meshes(path):
    b = open(path, 'rb').read()
    n = struct.unpack_from('<I', b, 12)[0]
    doc = json.loads(b[20:20 + n])
    start = 28 + n
    types = {5126: np.float32, 5125: np.uint32, 5123: np.uint16}
    width = dict(SCALAR=1, VEC3=3)

    def read(i):
        a = doc['accessors'][i]
        v = doc['bufferViews'][a['bufferView']]
        at = start + v.get('byteOffset', 0) + a.get('byteOffset', 0)
        k = width[a['type']]
        return np.frombuffer(b, types[a['componentType']], a['count'] * k, at).reshape(-1, k)

    for node in doc['nodes']:
        if 'mesh' in node:
            for p in doc['meshes'][node['mesh']]['primitives']:
                yield node['name'], read(p['attributes']['POSITION']) * 1000., read(p['indices']).reshape(-1, 3)


def voxels():
    out = torch.zeros(tuple(SIZE), dtype=torch.uint8, device=DEV)
    low = torch.tensor(LOW, device=DEV, dtype=torch.float32)
    size = torch.tensor(SIZE, device=DEV)
    for part in ('shell', 'cloth'):
        for name, p, f in meshes(f'.cache/front/{part}.glb'):
            if name not in KINDS:
                continue
            t = torch.tensor(p[f], device=DEV, dtype=torch.float32)
            keep = ((t.amax(1) > low) & (t.amin(1) < low + size * CELL)).all(1)
            t = t[keep]
            a, u, v = t[:, 0], t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
            longest = torch.maximum(torch.maximum(u.norm(dim=1), v.norm(dim=1)), (u - v).norm(dim=1))
            cuts = torch.ceil(longest / (CELL * .7)).clamp(1, 64).long()
            for k in cuts.unique().tolist():
                m = cuts == k
                i, j = torch.meshgrid(torch.arange(k + 1), torch.arange(k + 1), indexing='ij')
                s = (i + j <= k)
                bary = torch.stack([i[s], j[s]], 1).to(DEV) / k
                for block in m.nonzero()[:, 0].split(max(1, 6_000_000 // len(bary))):
                    q = a[block, None] + u[block, None] * bary[None, :, :1] + v[block, None] * bary[None, :, 1:]
                    c = ((q.reshape(-1, 3) - low) / CELL).long()
                    c = c[((c >= 0) & (c < size)).all(1)]
                    out[c[:, 0], c[:, 1], c[:, 2]] = KINDS[name]
    return out
