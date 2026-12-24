import numpy as np
import bpy
import bmesh
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import tessellate_polygon

from tex import BANDS, SIZE, EDGE, PAD, PX_PER_M

NO_EDGE = {'end_grain', 'bark', 'rope', 'decals', 'knit', 'blanket'}
CLEAR = {'lantern_glass', 'cabin_glass', 'flame'}


def vec(*a):
    return np.array(a, np.float64)


def rx(a):
    c, s = np.cos(np.radians(a)), np.sin(np.radians(a))
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def ry(a):
    c, s = np.cos(np.radians(a)), np.sin(np.radians(a))
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rz(a):
    c, s = np.cos(np.radians(a)), np.sin(np.radians(a))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def band_uv(band, u, v, edge=False):
    y0, h = BANDS[band]
    if edge and band not in NO_EDGE:
        top, bottom = y0 + PAD, y0 + EDGE - 2
    else:
        top, bottom = y0 + (PAD if band in NO_EDGE else EDGE + PAD), y0 + h - PAD
    return (u * PX_PER_M / SIZE, 1 - (top + v * (bottom - top)) / SIZE)


def band_m(band):
    return (BANDS[band][1] - EDGE - 2 * PAD) / PX_PER_M


def zigzag(lengths, span, start=0.0):
    pos, direction, out = start, 1.0, []
    for length in lengths:
        step = min(length / span, 1.0)
        if not 0 <= pos + direction * step <= 1:
            direction = -direction
        end = min(max(pos + direction * step, 0.0), 1.0)
        out.append((pos, end))
        pos = end
    return out


class Mesh:
    def __init__(self, seed=0):
        self.verts, self.faces, self.uvs, self.mats, self.angles, self.snow = [], [], [], [], [], []
        self.rng = np.random.default_rng(seed)

    def add(self, verts, faces, uvs, mat='props', angle=50, snow=None):
        base = len(self.verts)
        self.verts.extend(np.asarray(verts, np.float64))
        self.snow.extend([snow] * len(verts))
        for f, uv in zip(faces, uvs):
            self.faces.append([base + i for i in f])
            self.uvs.append(np.asarray(uv, np.float64))
            self.mats.append(mat)
            self.angles.append(angle)

    def project_uv(self, first_face, scale):
        for i in range(first_face, len(self.faces)):
            axis = int(np.argmax(np.abs(self.face_normal(self.faces[i]))))
            a, b = [k for k in range(3) if k != axis]
            self.uvs[i] = np.array([(self.verts[v][a] / scale + axis * 0.37, self.verts[v][b] / scale)
                                    for v in self.faces[i]])

    def tris(self):
        return sum(len(f) - 2 for f in self.faces)

    def face_normal(self, f):
        p = [self.verts[i] for i in f]
        n = np.zeros(3)
        for a, b in zip(p, p[1:] + p[:1]):
            n += np.cross(a, b)
        return n * 0.5

    def quad_out(self, ids, inside, verts):
        p = [verts[i] for i in ids]
        n = np.cross(p[1] - p[0], p[2] - p[0]) + np.cross(p[2] - p[0], p[-1] - p[0])
        return ids if n @ (sum(p) / len(p) - inside) >= 0 else ids[::-1]

    def box(self, at, size, band, rot=None, bevel=0.012, grain=None, mat='props', snow=None, uv=None):
        rot = np.eye(3) if rot is None else rot
        h = np.asarray(size, np.float64) / 2
        b = min(bevel, h.min() * 0.45)
        grain = int(np.argmax(size)) if grain is None else grain
        verts, ids = [], {}

        def corner(axis, sign, signs):
            key = (axis, sign, signs)
            if key not in ids:
                p = np.array([signs[k] * (h[k] - b) for k in range(3)])
                p[axis] = sign * h[axis]
                ids[key] = len(verts)
                verts.append(p)
            return ids[key]

        shift = self.rng.uniform(0, 3)
        faces, uvs = [], []

        def emit(loop, coords):
            order = self.quad_out(loop, 0, verts)
            faces.append(order)
            uvs.append(coords if order == loop else coords[::-1])

        for axis in range(3):
            p, q = (k for k in range(3) if k != axis)
            if grain == p:
                u_ax, v_ax = p, q
            elif grain == q:
                u_ax, v_ax = q, p
            else:
                u_ax, v_ax = (p, q) if h[p] >= h[q] else (q, p)
            span = band_m(band)
            width = 2 * (h[v_ax] - b)
            strips = 1 if width < span * 1.7 else int(np.ceil(width / span))
            cover = min(width / strips / span, 1.0)
            v0 = self.rng.uniform(0, 1 - cover)
            for sign in (-1, 1):
                prev = None
                for i in range(strips + 1):
                    row = []
                    for su in (-1, 1):
                        if i in (0, strips):
                            signs = [0, 0, 0]
                            signs[axis], signs[u_ax], signs[v_ax] = sign, su, -1 if i == 0 else 1
                            row.append(corner(axis, sign, tuple(signs)))
                        else:
                            p3 = np.zeros(3)
                            p3[axis], p3[u_ax] = sign * h[axis], su * (h[u_ax] - b)
                            p3[v_ax] = -(h[v_ax] - b) + width * i / strips
                            row.append(len(verts))
                            verts.append(p3)
                    if prev:
                        loop = [prev[0], prev[1], row[1], row[0]]
                        va, vb = (v0, v0 + cover) if i % 2 else (v0 + cover, v0)
                        if uv:
                            coords = [uv(axis, sign, verts[k]) for k in loop]
                        else:
                            coords = [band_uv(band, shift + verts[k][u_ax], vv)
                                      for k, vv in zip(loop, (va, va, vb, vb))]
                        emit(loop, coords)
                    prev = row

        for edge_ax in range(3) if b > 0 else ():
            p, q = (k for k in range(3) if k != edge_ax)
            for sp in (-1, 1):
                for sq in (-1, 1):
                    loop, coords = [], []
                    for axis, se, v in ((p, -1, 0), (p, 1, 0), (q, 1, 1), (q, -1, 1)):
                        signs = [0, 0, 0]
                        signs[edge_ax], signs[p], signs[q] = se, sp, sq
                        loop.append(corner(axis, sp if axis == p else sq, tuple(signs)))
                        coords.append(band_uv(band, shift + se * h[edge_ax], v, edge=True))
                    emit(loop, coords)
        for sx in (-1, 1) if b > 0 else ():
            for sy in (-1, 1):
                for sz in (-1, 1):
                    s = (sx, sy, sz)
                    loop = [corner(a, s[a], s) for a in range(3)]
                    emit(loop, [band_uv(band, shift, v, edge=True) for v in (0, 0.5, 1)])

        self.add([rot @ v + at for v in verts], faces, uvs, mat, 60, snow)

    def beam(self, a, b, w, t, band, roll=0.0, bevel=0.012, **kw):
        a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
        x = unit(b - a)
        side = unit(np.cross((0, 0, 1) if abs(x[2]) < 0.99 else (0, 1, 0), x))
        up = np.cross(x, side)
        c, s = np.cos(np.radians(roll)), np.sin(np.radians(roll))
        rot = np.column_stack([x, side * c + up * s, up * c - side * s])
        self.box((a + b) / 2, (np.linalg.norm(b - a), w, t), band, rot, bevel, grain=0, **kw)

    def tube(self, path, radius, sides, band, mat='props', caps=True, closed=False, angle=50, snow=None,
             end_band=None, phase=0.0, uv=None, squash=1.0):
        path = np.asarray(path, np.float64)
        n = len(path)
        radius = np.broadcast_to(np.asarray(radius, np.float64), (n,))
        tangents = []
        for i in range(n):
            a = path[(i - 1) % n] if closed or i else path[i]
            b = path[(i + 1) % n] if closed or i < n - 1 else path[i]
            tangents.append(unit(b - a))
        ref = vec(0, 0, 1) if abs(tangents[0][2]) < 0.9 else vec(1, 0, 0)
        normal = unit(np.cross(tangents[0], ref))
        normals = []
        for t in tangents:
            normal = unit(normal - t * (normal @ t))
            normals.append(normal)
        verts = []
        for i in range(n):
            bi = np.cross(tangents[i], normals[i])
            for k in range(sides):
                a = 2 * np.pi * (k / sides) + np.radians(phase)
                verts.append(path[i] + radius[i] * (np.cos(a) * normals[i] + np.sin(a) * bi * squash))
        need = 2 * np.pi * radius.max() / band_m(band)
        folds = [p for p in range(2, sides + 1, 2) if sides % p == 0] or [2]
        halves = min(folds, key=lambda p: abs(p - need))
        amp = min(need / halves, 1.0)

        def around(k):
            x = (k * halves / sides) % 2
            return amp * (x if x <= 1 else 2 - x)

        length = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
        if closed:
            length = np.append(length, length[-1] + np.linalg.norm(path[0] - path[-1]))
        shift = self.rng.uniform(0, 3)
        faces, uvs = [], []
        for i in range(n if closed else n - 1):
            j = (i + 1) % n
            for k in range(sides):
                k1 = (k + 1) % sides
                faces.append([i * sides + k, i * sides + k1, j * sides + k1, j * sides + k])
                corners = [(i, k), (i, k + 1), (i + 1, k + 1), (i + 1, k)]
                if uv:
                    uvs.append([uv(length[a], b / sides) for a, b in corners])
                else:
                    uvs.append([band_uv(band, shift + length[a], around(b)) for a, b in corners])
        if caps and not closed:
            cap_band = end_band or band
            r = radius.max()
            for i, order in ((0, range(sides - 1, -1, -1)), (n - 1, range(sides))):
                faces.append([i * sides + k for k in order])
                off = self.rng.integers(0, 12) if cap_band == 'end_grain' else 0
                cells = []
                for k in order:
                    a = 2 * np.pi * k / sides
                    if cap_band == 'end_grain':
                        cells.append(band_uv(cap_band, (off + 0.5 + 0.47 * np.cos(a)) * BANDS[cap_band][1] / PX_PER_M,
                                             0.5 + 0.49 * np.sin(a)))
                    else:
                        half = min(r / band_m(cap_band), 0.5)
                        cells.append(band_uv(cap_band, shift + r * np.cos(a), 0.5 + half * np.sin(a)))
                uvs.append(cells)
        self.add(verts, faces, uvs, mat, angle, snow)

    def rod(self, a, b, r, band, sides=8, **kw):
        self.tube([a, b], r, sides, band, **kw)

    def drift(self, at, profile, sides=14, wobble=0.04, stretch=(1, 1), seed=3):
        first = len(self.verts)
        self.lathe(profile, sides, 'cream', mat='snow', angle=75, snow=1.0,
                   uv=lambda i, a, v: (a * 3, i * 0.12))
        for k in range(first, len(self.verts)):
            v = self.verts[k]
            n = noise3(v + seed, 0.35, seed)
            bump = vec(v[0] * stretch[0] * (1 + wobble * 3 * n), v[1] * stretch[1] * (1 + wobble * 3 * n),
                       v[2] + wobble * noise3(v, 0.22, seed + 1))
            self.verts[k] = bump + at

    def lathe(self, profile, sides, band, at=(0, 0, 0), rot=None, mat='props', angle=45, snow=None, uv=None):
        rot = np.eye(3) if rot is None else rot
        profile = [vec(r, z) for r, z in profile]
        bands = band if isinstance(band, list) else [band] * (len(profile) - 1)
        if band == 'concrete':
            fine = [profile[0]]
            for a, b in zip(profile, profile[1:]):
                n = max(1, int(np.ceil(np.linalg.norm(b - a) / (3 * band_m(band)))))
                fine += [a + (b - a) * k / n for k in range(1, n + 1)]
            profile, bands = fine, [band] * (len(fine) - 1)
        verts = []
        for r, z in profile:
            for k in range(sides):
                a = 2 * np.pi * k / sides
                verts.append(rot @ vec(r * np.cos(a), r * np.sin(a), z) + at)
        faces, uvs = [], []
        shift = self.rng.uniform(0, 3)
        spans = [np.linalg.norm(b - a) for a, b in zip(profile, profile[1:])]
        pos, direction = 0.0, 1.0
        for i, (b_name, length) in enumerate(zip(bands, spans)):
            step = min(length / band_m(b_name), 1.0)
            if not 0 <= pos + direction * step <= 1:
                direction = -direction
            v0, v1 = pos, min(max(pos + direction * step, 0), 1)
            pos = v1
            (r0, _), (r1, _) = profile[i], profile[i + 1]
            circ = 2 * np.pi * max((r0 + r1) / 2, 0.02)
            for k in range(sides):
                k1 = (k + 1) % sides
                loop = [i * sides + k, i * sides + k1, (i + 1) * sides + k1, (i + 1) * sides + k]
                ang = [k, k + 1, k + 1, k]
                if r0 < 1e-5:
                    loop, ang = [loop[0], loop[2], loop[3]], [k + 0.5, k + 1, k]
                    vs = [v0, v1, v1]
                elif r1 < 1e-5:
                    loop, ang, vs = loop[:3], [k, k + 1, k + 0.5], [v0, v0, v1]
                else:
                    vs = [v0, v0, v1, v1]
                faces.append(loop)
                if uv:
                    uvs.append([uv(i, a / sides, vv) for a, vv in zip(ang, vs)])
                else:
                    uvs.append([band_uv(b_name, shift + a / sides * circ, vv) for a, vv in zip(ang, vs)])
        self.add(verts, faces, uvs, mat, angle, snow)

    def grid(self, pts, band, mat='props', angle=50, snow=None, flip=False, thickness=0.0, uv=None):
        pts = np.asarray(pts, np.float64)
        nu, nv = pts.shape[:2]
        us = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts[:, 0], axis=0), axis=1))])
        widths = np.linalg.norm(np.diff(pts[0], axis=0), axis=1)
        vr = zigzag(widths, band_m(band))
        shift = self.rng.uniform(0, 3)

        def sheet(points, reverse):
            faces, uvs = [], []
            for i in range(nu - 1):
                for j in range(nv - 1):
                    loop = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
                    cells = [uv(a, b) if uv else band_uv(band, shift + us[a], vr[j][b - j]) for a, b in loop]
                    ids = [a * nv + b for a, b in loop]
                    faces.append(ids[::-1] if reverse else ids)
                    uvs.append(cells[::-1] if reverse else cells)
            self.add(points.reshape(-1, 3), faces, uvs, mat, angle, snow)

        sheet(pts, flip)
        if thickness:
            du = np.gradient(pts, axis=0)
            dv = np.gradient(pts, axis=1)
            nrm = np.cross(du, dv)
            nrm /= np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-12)
            back = pts - nrm * thickness * (-1 if flip else 1)
            sheet(back, not flip)
            rim = [(i, 0) for i in range(nu)] + [(nu - 1, j) for j in range(1, nv)] + \
                  [(i, nv - 1) for i in range(nu - 2, -1, -1)] + [(0, j) for j in range(nv - 2, 0, -1)]
            verts, faces, uvs = [], [], []
            for a, b in rim:
                verts += [pts[a, b], back[a, b]]
            m = len(rim)
            for k in range(m):
                k1 = (k + 1) % m
                loop = [2 * k, 2 * k + 1, 2 * k1 + 1, 2 * k1]
                faces.append(loop if flip else loop[::-1])
                uvs.append([band_uv(band, k * 0.1, v, edge=True) for v in (0, 1, 1, 0)])
            self.add(verts, faces, uvs, mat, angle, snow)

    def extrude(self, poly, depth, band, at=(0, 0, 0), rot=None, bevel=0.01, mat='props', uv=None, side_band=None):
        rot = np.eye(3) if rot is None else rot
        poly = np.asarray(poly, np.float64)
        area = 0.5 * np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - np.roll(poly[:, 0], -1) * poly[:, 1])
        if area < 0:
            poly = poly[::-1]
        n = len(poly)
        inset = []
        for i in range(n):
            e0 = unit(poly[i] - poly[i - 1])
            e1 = unit(poly[(i + 1) % n] - poly[i])
            n0, n1 = vec(-e0[1], e0[0]), vec(-e1[1], e1[0])
            m = n0 + n1
            m /= max(1 + n0 @ n1, 0.3)
            inset.append(poly[i] + m * bevel)
        h = depth / 2
        rings = [(inset, -h), (poly, -h + bevel), (poly, h - bevel), (inset, h)]
        verts = [rot @ vec(p[0], y, p[1]) + at for ring, y in rings for p in ring]
        lo = poly.min(0)
        size = poly.max(0) - lo
        span = band_m(band)
        cover = min(size[1] / span, 1.0)
        shift = self.rng.uniform(0, 3)

        def face_uv(p, side):
            if uv:
                return uv(p[0], p[1], side)
            return band_uv(band, shift + p[0], (p[1] - lo[1]) / size[1] * cover)

        faces, uvs = [], []
        tris = tessellate_polygon([[Vector((p[0], p[1], 0)) for p in inset]])
        for tri in tris:
            tri = list(tri)
            a, b, c = (inset[i] for i in tri)
            if (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]) < 0:
                tri = tri[::-1]
            faces.append(tri)
            uvs.append([face_uv(inset[i], -1) for i in tri])
            back = tri[::-1]
            faces.append([3 * n + i for i in back])
            uvs.append([face_uv(inset[i], 1) for i in back])
        lengths = np.concatenate([[0], np.cumsum([np.linalg.norm(poly[(i + 1) % n] - poly[i]) for i in range(n)])])
        sb = side_band or band
        for r in range(3):
            for i in range(n):
                j = (i + 1) % n
                faces.append([r * n + i, r * n + j, (r + 1) * n + j, (r + 1) * n + i])
                edge = r != 1
                v1 = 1.0 if edge else min(depth / band_m(sb), 1.0)
                uvs.append([band_uv(sb, shift + lengths[i], 0, edge), band_uv(sb, shift + lengths[i + 1], 0, edge),
                            band_uv(sb, shift + lengths[i + 1], v1, edge), band_uv(sb, shift + lengths[i], v1, edge)])
        self.add(verts, faces, uvs, mat, 50)

    def snow_cap(self, at, w, d, height, rot=None, res=0.1, lip=0.03, corner=None, seed=None, surface=None,
                 rough=0.35):
        rot = np.eye(3) if rot is None else rot
        w, d = w + 2 * lip, d + 2 * lip
        seed = int(self.rng.integers(1, 999)) if seed is None else seed
        corner = min(w, d) * 0.3 if corner is None else min(corner, min(w, d) / 2)
        nu = int(np.clip(round(w / res), 5, 60))
        nv = int(np.clip(round(d / res), 5, 60))

        def axis(n, half):
            s = np.linspace(-1, 1, n + 1)
            return half * np.sign(s) * (1 - (1 - np.abs(s)) ** 1.5)

        xs, ys = np.meshgrid(axis(nu, w / 2), axis(nv, d / 2), indexing='ij')
        cx, cy = np.maximum(np.abs(xs) - (w / 2 - corner), 0), np.maximum(np.abs(ys) - (d / 2 - corner), 0)
        r = np.hypot(cx, cy)
        over = r > corner
        scale = np.where(over, corner / np.maximum(r, 1e-9), 1)
        xs = np.where(over, np.sign(xs) * (w / 2 - corner + cx * scale), xs)
        ys = np.where(over, np.sign(ys) * (d / 2 - corner + cy * scale), ys)
        qx, qy = np.abs(xs) - (w / 2 - corner), np.abs(ys) - (d / 2 - corner)
        inside = corner - np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) - np.minimum(np.maximum(qx, qy), 0)
        t = np.clip(inside / min(height * 1.3, min(w, d) / 2), 0, 1)
        p = np.stack([xs, ys, np.zeros_like(xs)], -1)
        n1 = noise3(p + at, max(0.25, min(w, d) * 0.45), seed)
        n2 = noise3(p + at, 0.17, seed + 5)
        z = height * np.sqrt(t * (2 - t)) * (1 + rough * n1 + 0.12 * n2)
        z = np.where(t <= 1e-6, -0.012, z)
        pts = np.stack([xs, ys, z], -1)
        if surface:
            pts[..., 2] += surface(xs, ys)
        world = pts.reshape(-1, 3) @ rot.T + at
        faces, uvs = [], []
        for i in range(nu):
            for j in range(nv):
                loop = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
                faces.append([a * (nv + 1) + b for a, b in loop])
                uvs.append([(xs[a, b] + 0.13 * seed, ys[a, b]) for a, b in loop])
        self.add(world, faces, uvs, 'snow', 75, 1.0)

    def settle_snow(self, height, res=0.14, min_nz=0.62, z_min=-1e9, seed=1, step=0.3):
        tree = BVHTree.FromPolygons([tuple(v) for v in self.verts],
                                    [f for f, m in zip(self.faces, self.mats) if m != 'snow' and m not in CLEAR])
        pts = np.array(self.verts)
        lo, hi = pts.min(0), pts.max(0)
        xs, ys = np.arange(lo[0], hi[0] + res, res), np.arange(lo[1], hi[1] + res, res)
        z = np.full((len(xs), len(ys)), np.nan)
        down = Vector((0, 0, -1))
        for i, x in enumerate(xs):
            for j, y in enumerate(ys):
                hit, normal, _, _ = tree.ray_cast(Vector((x, y, hi[2] + 1)), down)
                if hit and hit.z > z_min and abs(normal.z) > min_nz:
                    z[i, j] = hit.z
        cells = []
        for i in range(len(xs) - 1):
            for j in range(len(ys) - 1):
                c = [z[i, j], z[i + 1, j], z[i + 1, j + 1], z[i, j + 1]]
                if not np.isnan(c).any() and max(c) - min(c) < step:
                    cells.append((i, j))
        for _ in range(2):
            have = set(cells)
            cells = [(i, j) for i, j in cells
                     if sum(k in have for k in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1))) > 1]
        if not cells:
            return
        used = {}
        for i, j in cells:
            for key in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)):
                used[key] = used.get(key, 0) + 1
        rim = {k for k, c in used.items() if c < 4}
        depth = {k: 0 for k in rim}
        front = list(rim)
        while front:
            nxt = []
            for i, j in front:
                for k in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                    if k in used and k not in depth:
                        depth[k] = depth[(i, j)] + 1
                        nxt.append(k)
            front = nxt
        keys = list(used)
        index = {k: n for n, k in enumerate(keys)}
        verts = []
        for i, j in keys:
            d = depth.get((i, j), 3)
            t = min(d / 2.2, 1.0)
            verts.append([xs[i], ys[j], z[i, j] + height * np.sqrt(t * (2 - t)) - (0.02 if d == 0 else 0)])
        verts = np.array(verts)
        floor = np.array([z[k] for k in keys])
        inner = np.array([k not in rim for k in keys])
        for _ in range(5):
            smoothed = verts.copy()
            for i, j in keys:
                edge = (i, j) in rim
                nb = [index[k] for k in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1))
                      if k in index and (not edge or k in rim)]
                if len(nb) > 1:
                    n = index[(i, j)]
                    axes = [0, 1] if edge else [2]
                    smoothed[n, axes] = (verts[n, axes] + verts[nb][:, axes].mean(0)) / 2
            verts = smoothed
            verts[inner, 2] = np.maximum(verts[inner, 2], floor[inner] + height * 0.25)
        verts[inner, 2] += noise3(verts[inner], 0.5, seed) * height * 0.18
        faces = [[index[(i, j)], index[(i + 1, j)], index[(i + 1, j + 1)], index[(i, j + 1)]] for i, j in cells]
        self.add(verts, faces, [[(verts[k, 0], verts[k, 1]) for k in f] for f in faces], 'snow', 75, 1.0)


def noise3(p, scale, seed=0):
    q = np.asarray(p, np.float64) / scale + seed * 17.31
    i = np.floor(q).astype(np.int64)
    f = q - i
    f = f * f * (3 - 2 * f)
    out = 0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                h = ((i[..., 0] + dx) * 374761393 + (i[..., 1] + dy) * 668265263 + (i[..., 2] + dz) * 1274126177) & 0xFFFFFFFF
                h = ((h ^ (h >> 13)) * 1103515245) & 0xFFFFFFFF
                val = (h ^ (h >> 16)) / 4294967295.0
                w = (f[..., 0] if dx else 1 - f[..., 0]) * (f[..., 1] if dy else 1 - f[..., 1]) * \
                    (f[..., 2] if dz else 1 - f[..., 2])
                out = out + val * w
    return out * 2 - 1


def hemisphere(n):
    k = (np.arange(n) + 0.5) / n
    phi = np.arange(n) * np.pi * (3 - 5 ** 0.5)
    r = np.sqrt(k)
    return np.stack([r * np.cos(phi), r * np.sin(phi), np.sqrt(1 - k)], 1)


RAYS = hemisphere(22)


def bake(mesh, ground, reach, dust):
    occluders = [f for f, m in zip(mesh.faces, mesh.mats) if m not in CLEAR]
    verts = [tuple(v) for v in mesh.verts]
    if ground is not None:
        n = len(verts)
        verts += [(-60, -60, ground), (60, -60, ground), (60, 60, ground), (-60, 60, ground)]
        occluders.append([n, n + 1, n + 2, n + 3])
    tree = BVHTree.FromPolygons(verts, occluders)
    up = Vector((0, 0, 1))
    cache, out = {}, []
    for f, mat in zip(mesh.faces, mesh.mats):
        nrm = unit(mesh.face_normal(f))
        t = unit(np.cross(nrm, (0, 0, 1) if abs(nrm[2]) < 0.9 else (1, 0, 0)))
        frame = np.column_stack([t, np.cross(nrm, t), nrm])
        dirs = [Vector(d) for d in RAYS @ frame.T]
        centre = sum(mesh.verts[i] for i in f) / len(f)
        key_n = tuple(np.round(nrm * 3).astype(int))
        corners = []
        for i in f:
            key = (i, key_n)
            if key not in cache:
                for pull in (0.08, 0.3, 0.65):
                    p = mesh.verts[i] * (1 - pull) + centre * pull + nrm * 0.006
                    origin = Vector(p)
                    occ, inside = 0.0, 0
                    for d in dirs:
                        hit, hn, _, dist = tree.ray_cast(origin, d, reach)
                        if hit:
                            occ += 1 - 0.6 * dist / reach
                            inside += hn.dot(d) > 0
                    if inside < len(dirs) * 0.45:
                        break
                ao = max(1 - 0.92 * occ / len(dirs), 0.18)
                if mat == 'snow':
                    g = 1.0
                    ao = 1 - (1 - ao) * 0.6
                else:
                    g = 0.0
                    if nrm[2] > 0.6 and tree.ray_cast(origin, up)[0] is None:
                        g = dust * min((nrm[2] - 0.6) / 0.35, 1.0)
                cache[key] = (ao, g)
            ao, g = cache[key]
            if mesh.snow[i] is not None:
                g = mesh.snow[i]
            corners.append((ao, g))
        out.append(corners)
    return out


def smooth_normals(mesh):
    area = [mesh.face_normal(f) for f in mesh.faces]
    units = [unit(a) for a in area]
    around = {}
    for fi, f in enumerate(mesh.faces):
        for i in f:
            around.setdefault(i, []).append(fi)
    out = []
    for fi, f in enumerate(mesh.faces):
        limit = np.cos(np.radians(mesh.angles[fi]))
        for i in f:
            total = np.zeros(3)
            for other in around[i]:
                if units[other] @ units[fi] >= limit:
                    total += area[other]
            out.append(unit(total))
    return out


def to_object(name, mesh, materials, colours, parent=None, location=(0, 0, 0)):
    data = bpy.data.meshes.new(name)
    data.from_pydata([tuple(v) for v in mesh.verts], [], mesh.faces)
    used = list(dict.fromkeys(mesh.mats))
    for m in used:
        data.materials.append(materials[m])
    data.polygons.foreach_set('material_index', [used.index(m) for m in mesh.mats])
    layer = data.uv_layers.new(name='UVMap')
    layer.data.foreach_set('uv', np.concatenate(mesh.uvs).astype(np.float32).ravel())
    col = data.color_attributes.new('Col', 'FLOAT_COLOR', 'CORNER')
    col.data.foreach_set('color', np.array([(ao, g, 0, 1) for c in colours for ao, g in c], np.float32).ravel())
    data.color_attributes.active_color_index = 0
    data.color_attributes.render_color_index = 0
    data.normals_split_custom_set([tuple(n) for n in smooth_normals(mesh)])
    obj = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(obj)
    obj.parent = parent
    obj.location = location
    return obj


def empty(name, parent, at):
    obj = bpy.data.objects.new(f'{name}|{parent.name}', None)
    bpy.context.scene.collection.objects.link(obj)
    obj.parent = parent
    obj.location = at
    return obj
