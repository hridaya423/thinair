from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
PARTS = ['coach', 'glass', 'barn', 'fountain']
TAGS = {'chrome': 1, 'ice': 2, 'timber': 3, 'snow': 4, 'mail': 5, 'stone': 6, 'wet': 7}
SWIZZLE = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])


def model(name, m, work):
    import bpy
    from lib import bake, smooth_normals
    print(name, m.tris(), flush=True)
    data = bpy.data.meshes.new(name)
    data.from_pydata(m.verts, [], m.faces)
    bpy.context.scene.collection.objects.link(bpy.data.objects.new(name, data))
    data.calc_loop_triangles()
    norms = np.array(smooth_normals(m))
    data.normals_split_custom_set(norms)
    pos = np.array(m.verts)[np.concatenate(m.faces)]
    uv = np.zeros((len(pos), 2))
    props = np.zeros_like(uv)
    colors = np.ones((len(pos), 4))
    ao = None if name == 'glass' else bake(m, -0.08, 1.2 if name == 'barn' else 0.62, 0)
    k = 0
    for i, (kind, tint) in enumerate(m.mats):
        end = k + len(m.faces[i])
        props[k:end, 0] = TAGS.get(kind, 0)
        colors[k:end, :3] = np.array(list(bytes.fromhex(tint))) / 255
        if ao:
            colors[k:end, 3] = [a for a, _ in ao[i]]
        if kind == 'timber':
            u, v = m.uvs[i].T
            uv[k:end] = np.column_stack((u * 0.75, v + (i % 47) * 0.006))
        elif name == 'glass':
            uv[k:end] = m.uvs[i]
        k = end
    idx = np.array([t.loops[:] for t in data.loop_triangles]).ravel()
    np.savez(work / name, pos=pos @ SWIZZLE, nrm=norms @ SWIZZLE, uv=uv, uv1=props, col=colors, idx=idx)


def make(work, names):
    import bpy
    sys.path[:0] = [str(HERE), str(HERE.parent / 'props')]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if 'coach' in names:
        from postbus import coach
        body, glass = coach()
        model('coach', body, work)
        model('glass', glass, work)
    if 'barn' in names:
        from hayloft import barn
        model('barn', barn(), work)
    if 'fountain' in names:
        from fountain import fountain
        model('fountain', fountain(), work)


def pack(work):
    sys.path.insert(0, str(HERE.parent / 'village'))
    from glb import write_glb
    nodes = []
    for name in PARTS:
        with np.load(work / (name + '.npz')) as data:
            part = dict(data)
        surface = np.hstack([part['pos'].round(4), part['nrm'].round(3)])
        _, ids = np.unique(surface, axis=0, return_inverse=True)
        ao = part['col'][:, 3]
        ao[:] = (np.bincount(ids, ao) / np.bincount(ids))[ids].round(2)
        nodes.append((name, (0, 0, 0), {'wall': part}))
    path = HERE.parents[1] / 'public/models/built.glb'
    print(path, write_glb(path, nodes))


if '--' in sys.argv:
    args = sys.argv[sys.argv.index('--') + 1:]
    make(Path(args[0]), args[1:] or PARTS)
else:
    pack(Path(sys.argv[1]))

