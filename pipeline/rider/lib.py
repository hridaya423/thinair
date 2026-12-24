import bpy
import bmesh
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

UP = np.array([0.0, 0.0, 1.0])
FWD = np.array([0.0, 1.0, 0.0])


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-12)


def _hash(ix, iy, iz):
    h = (ix * 374761393 + iy * 668265263 + iz * 1274126177) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1103515245) & 0xFFFFFFFF
    return (h ^ (h >> 16)).astype(np.float64) / 4294967295.0


def noise(p, scale=1.0, seed=0):
    q = np.asarray(p, np.float64) / scale + seed * 17.31
    i = np.floor(q).astype(np.int64)
    f = q - i
    f = f * f * (3 - 2 * f)
    x, y, z = i[..., 0], i[..., 1], i[..., 2]
    fx, fy, fz = f[..., 0], f[..., 1], f[..., 2]

    def lerp(a, b, t):
        return a + (b - a) * t

    c000, c100 = _hash(x, y, z), _hash(x + 1, y, z)
    c010, c110 = _hash(x, y + 1, z), _hash(x + 1, y + 1, z)
    c001, c101 = _hash(x, y, z + 1), _hash(x + 1, y, z + 1)
    c011, c111 = _hash(x, y + 1, z + 1), _hash(x + 1, y + 1, z + 1)
    a = lerp(lerp(c000, c100, fx), lerp(c010, c110, fx), fy)
    b = lerp(lerp(c001, c101, fx), lerp(c011, c111, fx), fy)
    return lerp(a, b, fz) * 2 - 1


def fbm(p, scale, octaves=3, seed=0):
    return sum(noise(p, scale / 2 ** o, seed + o) / 2 ** o for o in range(octaves)) / 1.75


def get_co(obj):
    a = np.empty(len(obj.data.vertices) * 3, np.float32)
    obj.data.vertices.foreach_get('co', a)
    return a.reshape(-1, 3).astype(np.float64)


def set_co(obj, co):
    obj.data.vertices.foreach_set('co', np.asarray(co, np.float32).ravel())
    obj.data.update()


def get_normals(obj):
    a = np.empty(len(obj.data.vertices) * 3, np.float32)
    obj.data.vertex_normals.foreach_get('vector', a)
    return a.reshape(-1, 3).astype(np.float64)


def edges_of(obj):
    a = np.empty(len(obj.data.edges) * 2, np.int32)
    obj.data.edges.foreach_get('vertices', a)
    return a.reshape(-1, 2)


def boundary_verts(obj):
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    out = sorted({v.index for e in bm.edges if e.is_boundary for v in e.verts})
    bm.free()
    return np.array(out, np.int64)


def laplacian(values, edges, count):
    acc = np.zeros_like(values)
    deg = np.zeros(len(values))
    for a, b in ((0, 1), (1, 0)):
        np.add.at(acc, edges[:, a], values[edges[:, b]])
        np.add.at(deg, edges[:, a], 1)
    shape = (-1,) + (1,) * (values.ndim - 1)
    return np.where(deg.reshape(shape) > 0, acc / np.maximum(deg, 1).reshape(shape), values) - values


def smooth_mesh(obj, iterations, factor=0.5, inflate=-0.53, mask=None):
    co = get_co(obj)
    edges = edges_of(obj)
    free = np.ones(len(co)) if mask is None else mask.copy()
    free[boundary_verts(obj)] = 0
    free = free[:, None]
    for i in range(iterations):
        co += laplacian(co, edges, len(co)) * free * factor
        if inflate:
            co += laplacian(co, edges, len(co)) * free * inflate
    set_co(obj, co)


def link(obj):
    bpy.context.scene.collection.objects.link(obj)
    return obj


def select_only(obj):
    for o in bpy.context.view_layer.objects:
        o.select_set(False)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def apply_modifier(obj, mod):
    select_only(obj)
    bpy.ops.object.modifier_apply(modifier=mod.name)


def subdivide(obj, levels, simple=False):
    mod = obj.modifiers.new('sub', 'SUBSURF')
    mod.levels = mod.render_levels = levels
    mod.subdivision_type = 'SIMPLE' if simple else 'CATMULL_CLARK'
    mod.boundary_smooth = 'PRESERVE_CORNERS'
    apply_modifier(obj, mod)


def duplicate(obj, name):
    o = obj.copy()
    o.data = obj.data.copy()
    o.name = o.data.name = name
    return link(o)


def tri_count(obj):
    return sum(len(p.vertices) - 2 for p in obj.data.polygons)


def decimate(obj, tris):
    have = tri_count(obj)
    if have <= tris:
        return
    mod = obj.modifiers.new('dec', 'DECIMATE')
    mod.ratio = tris / have
    mod.use_collapse_triangulate = True
    apply_modifier(obj, mod)


def mesh_object(name, verts, faces, uvs=None, part=None, smooth=True, sharp_angle=40.0):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(map(float, v)) for v in verts], [], [list(map(int, f)) for f in faces])
    me.update()
    if uvs is not None:
        layer = me.uv_layers.new(name='UVMap')
        flat = np.array([c for f in uvs for c in f], np.float32).ravel()
        layer.data.foreach_set('uv', flat)
    obj = link(bpy.data.objects.new(name, me))
    if part is not None:
        obj['part'] = part
    if smooth:
        me.shade_smooth()
        me.set_sharp_from_angle(angle=np.radians(sharp_angle))
    return obj


def loft(name, rings, closed=True, cap_start=False, cap_end=False, part=None, flip=False, **kw):
    rings = [np.asarray(r, np.float64) for r in rings]
    n = len(rings[0])
    m = n if closed else n - 1
    verts = np.concatenate(rings)
    around = [np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.r_[r, r[:1]], axis=0), axis=1))] for r in rings]
    width = np.mean([a[-1] if closed else a[-2] for a in around])
    u = np.mean(around, axis=0)
    along = np.r_[0, np.cumsum([np.linalg.norm(b - a, axis=1).mean() for a, b in zip(rings, rings[1:])])]
    faces, uvs = [], []
    for i in range(len(rings) - 1):
        for j in range(m):
            k = (j + 1) % n
            face = [i * n + j, i * n + k, (i + 1) * n + k, (i + 1) * n + j]
            uv = [(u[j], along[i]), (u[j + 1], along[i]), (u[j + 1], along[i + 1]), (u[j], along[i + 1])]
            if flip:
                face, uv = face[::-1], uv[::-1]
            faces.append(face)
            uvs.append(uv)
    offset = width + 0.02
    for do, i, rev in ((cap_start, 0, True), (cap_end, len(rings) - 1, False)):
        if not do:
            continue
        ring = rings[i]
        c = ring.mean(0)
        e1 = unit(ring[0] - c)
        normal = unit(sum(np.cross(ring[j] - c, ring[(j + 1) % n] - c) for j in range(n)))
        e2 = np.cross(normal, e1)
        face = [i * n + j for j in range(n)]
        uv = [(offset + (p - c) @ e1, (p - c) @ e2 + (0.3 if i else 0)) for p in ring]
        if rev != flip:
            face, uv = face[::-1], uv[::-1]
        faces.append(face)
        uvs.append(uv)
    return mesh_object(name, verts, faces, uvs, part=part, **kw)


def superellipse(n, a, b, power=2.0, phase=0.0):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False) + phase
    c, s = np.cos(t), np.sin(t)
    return np.c_[a * np.sign(c) * np.abs(c) ** (2 / power), b * np.sign(s) * np.abs(s) ** (2 / power)]


def ring(center, e1, e2, pts):
    return np.asarray(center) + pts[:, :1] * np.asarray(e1) + pts[:, 1:2] * np.asarray(e2)


def frame_from(direction, hint=UP):
    d = unit(np.asarray(direction, np.float64))
    e1 = np.cross(hint, d)
    if np.linalg.norm(e1) < 1e-6:
        e1 = np.cross(FWD, d)
    e1 = unit(e1)
    return d, e1, np.cross(d, e1)


def catmull(points, samples):
    p = np.asarray(points, np.float64)
    p = np.r_[[2 * p[0] - p[1]], p, [2 * p[-1] - p[-2]]]
    seg = len(p) - 3
    out = []
    for t in np.linspace(0, seg, samples):
        i = min(int(t), seg - 1)
        f = t - i
        a, b, c, d = p[i:i + 4]
        out.append(0.5 * (2 * b + (c - a) * f + (2 * a - 5 * b + 4 * c - d) * f * f + (3 * b - a - 3 * c + d) * f ** 3))
    return np.array(out)


def tube(name, path, radius, sides=8, caps=True, part=None, samples=None):
    path = catmull(path, samples) if samples else np.asarray(path, np.float64)
    radius = np.broadcast_to(radius, len(path))
    rings, normal = [], None
    for i, p in enumerate(path):
        d = unit(path[min(i + 1, len(path) - 1)] - path[max(i - 1, 0)])
        if normal is None:
            _, normal, _ = frame_from(d)
        normal = unit(normal - d * (normal @ d))
        rings.append(ring(p, normal, np.cross(d, normal), superellipse(sides, radius[i], radius[i])))
    return loft(name, rings, cap_start=caps, cap_end=caps, part=part)


def box(name, center, size, axes=None, bevel=0.003, part=None, segments=1):
    axes = np.eye(3) if axes is None else np.asarray(axes, np.float64)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co = Vector((v.co.x * size[0], v.co.y * size[1], v.co.z * size[2]))
    if bevel > 0:
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=min(bevel, min(size) * 0.45), segments=segments,
                        profile=0.5, affect='EDGES')
    bm.normal_update()
    verts = [np.array(center) + np.array(v.co) @ axes for v in bm.verts]
    bm.verts.index_update()
    faces = [[v.index for v in f.verts] for f in bm.faces]
    uvs = []
    for k, f in enumerate(bm.faces):
        axis = int(np.argmax(np.abs(f.normal)))
        keep = [i for i in range(3) if i != axis]
        off = np.array([axis * 1.2 * max(size), (1.2 * max(size)) * (f.normal[axis] > 0)])
        uvs.append([tuple(np.array(v.co)[keep] + off) for v in f.verts])
    bm.free()
    return mesh_object(name, verts, faces, uvs, part=part, sharp_angle=50)


def join(objs, name):
    select_only(objs[0])
    for o in objs:
        o.select_set(True)
    if len(objs) > 1:
        bpy.ops.object.join()
    out = bpy.context.view_layer.objects.active
    out.name = out.data.name = name
    return out


def bvh_of(obj):
    return BVHTree.FromPolygons([v.co.copy() for v in obj.data.vertices], [list(p.vertices) for p in obj.data.polygons])


def weights_array(obj, names):
    idx = {g.index: names.index(g.name) for g in obj.vertex_groups if g.name in names}
    w = np.zeros((len(obj.data.vertices), len(names)))
    for v in obj.data.vertices:
        for g in v.groups:
            if g.group in idx:
                w[v.index, idx[g.group]] = g.weight
    return w


def set_weights(obj, names, w, limit=4):
    w = np.asarray(w, np.float64).copy()
    if w.shape[1] > limit:
        drop = np.argsort(w, axis=1)[:, :-limit]
        np.put_along_axis(w, drop, 0, axis=1)
    w /= np.maximum(w.sum(1, keepdims=True), 1e-9)
    obj.vertex_groups.clear()
    for j, name in enumerate(names):
        g = obj.vertex_groups.new(name=name)
        for i in np.nonzero(w[:, j] > 0.002)[0]:
            g.add([int(i)], float(w[i, j]), 'REPLACE')


class WeightSource:
    def __init__(self, obj, names):
        self.names = names
        self.co = get_co(obj)
        self.w = weights_array(obj, names)
        self.faces = [list(p.vertices) for p in obj.data.polygons]
        self.bvh = bvh_of(obj)

    def sample(self, points):
        out = np.zeros((len(points), len(self.names)))
        for i, p in enumerate(points):
            hit, _, f, _ = self.bvh.find_nearest(Vector(p))
            ids = self.faces[f]
            d = np.linalg.norm(self.co[ids] - np.array(hit), axis=1)
            k = 1 / (d + 1e-4)
            out[i] = k @ self.w[ids] / k.sum()
        return out


def rigid(obj, weights):
    names = list(weights)
    w = np.tile([weights[n] for n in names], (len(obj.data.vertices), 1))
    set_weights(obj, names, w)
    return obj


def follow(obj, source):
    set_weights(obj, source.names, source.sample(get_co(obj)))
    return obj
