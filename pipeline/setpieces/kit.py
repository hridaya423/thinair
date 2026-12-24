"""Mesh builder for the set pieces. All coordinates are glTF space: Y up, forward is -Z."""

import math

import numpy as np

from layout import BANDS, SHINGLE_COURSES, SIZE, band_metres, band_v, repeat_metres, swatch_uv

UP = np.array([0.0, 1.0, 0.0])


def vec(*a):
    return np.array(a, float)


def unit(v):
    return v / max(np.linalg.norm(v), 1e-9)


def rot(yaw=0.0, pitch=0.0, roll=0.0):
    cy, sy, cp, sp, cr, sr = (f(a) for a in (yaw, pitch, roll) for f in (math.cos, math.sin))
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    return ry @ rx @ rz


def steps(a, b, cell, band=None, extra=()):
    """Cut positions from a to b: no cell longer than `cell`, never across a band repeat."""
    cuts = {a, b, *[e for e in extra if a < e < b]}
    if band:
        m = band_metres(band)
        cuts.update(k * m for k in range(math.floor(a / m) + 1, math.ceil(b / m)))
    pts = sorted(cuts)
    out = [pts[0]]
    for p in pts[1:]:
        if p - out[-1] < 1e-3:
            continue
        n = max(1, math.ceil((p - out[-1]) / cell - 1e-6))
        out.extend(np.linspace(out[-1], p, n + 1)[1:])
    return np.array(out)


class Model:
    def __init__(self, lod=0, seed=1):
        self.lod = lod
        self.rng = np.random.default_rng(seed)
        self.verts = []
        self.faces = []
        self.uvs = []
        self.mats = []
        self.smooth = []
        self.collision = []
        self.panes = []
        self.empties = {}

    def vert(self, p):
        self.verts.append((float(p[0]), float(p[1]), float(p[2])))
        return len(self.verts) - 1

    def face(self, idx, uvs, mat="atlas", smooth=False):
        keep = [k for k in range(len(idx)) if idx[k] != idx[k - 1]]
        if len(keep) < 3:
            return
        self.faces.append(tuple(idx[k] for k in keep))
        self.uvs.append([uvs[k] for k in keep])
        self.mats.append(mat)
        self.smooth.append(smooth)

    def tri_count(self):
        return sum(len(f) - 2 for f in self.faces)

    def surface(self, fn, us, vs, band, mat="atlas", smooth=False, flip=False, skip=None, u_shift=0.0):
        """Grid over parameter values in metres. The face normal is dP/du x dP/dv unless flipped."""
        ids = [[self.vert(fn(u, v)) for u in us] for v in vs]
        rm, bm = repeat_metres(band), band_metres(band)
        for j in range(len(vs) - 1):
            base = math.floor((vs[j] + vs[j + 1]) / 2 / bm) * bm
            for i in range(len(us) - 1):
                if skip and skip((us[i] + us[i + 1]) / 2, (vs[j] + vs[j + 1]) / 2):
                    continue
                corners = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
                if flip:
                    corners = corners[::-1]
                self.face([ids[b][a] for a, b in corners],
                          [((us[a] + u_shift) / rm, band_v(band, np.clip((vs[b] - base) / bm, 0, 1))) for a, b in corners],
                          mat, smooth)
        return ids

    def rect(self, origin, du, dv, width, height, band, cell=1.0, mat="atlas", skip=None, ucuts=(), vcuts=(), bump=0.0):
        """Flat panel facing du x dv, with optional stone relief kept off its outline."""
        origin, du, dv = np.asarray(origin, float), unit(np.asarray(du, float)), unit(np.asarray(dv, float))
        n = unit(np.cross(du, dv))
        us, vs = steps(0, width, cell, extra=ucuts), steps(0, height, cell, band, extra=vcuts)
        jitter = {}

        def fn(u, v):
            p = origin + du * u + dv * v
            if bump and 1e-3 < u < width - 1e-3 and 1e-3 < v < height - 1e-3 and u not in ucuts and v not in vcuts:
                key = (round(u, 3), round(v, 3))
                if key not in jitter:
                    jitter[key] = self.rng.uniform(-bump, bump)
                p = p + n * jitter[key]
            return p

        self.surface(fn, us, vs, band, mat, smooth=False, skip=skip, u_shift=float(self.rng.uniform(0, 7)))

    def poly(self, points, band, mat="atlas", uv_axes=None, smooth=False):
        """One planar polygon, texture stretched to fit the band if it is taller."""
        pts = [np.asarray(p, float) for p in points]
        n = unit(np.cross(pts[1] - pts[0], pts[2] - pts[0]))
        if uv_axes:
            du, dv = (np.asarray(a, float) for a in uv_axes)
        else:
            dv = UP - n * n[1] if abs(n[1]) < 0.9 else np.cross(n, vec(1, 0, 0))
            dv = unit(dv)
            du = unit(np.cross(dv, n))
        us = [float(p @ du) for p in pts]
        vs = [float(p @ dv) for p in pts]
        bm = band_metres(band)
        lo, span = min(vs), max(max(vs) - min(vs), 1e-6)
        scale = min(1.0, bm / span)
        offset = float(self.rng.uniform(0, max(0.0, bm - span * scale)))
        uvs = [(u / repeat_metres(band), band_v(band, ((v - lo) * scale + offset) / bm)) for u, v in zip(us, vs)]
        self.face([self.vert(p) for p in pts], uvs, mat, smooth)

    def swatch_face(self, points, name, mat="atlas", smooth=False):
        u0, v0, u1, v1 = swatch_uv(name)
        corners = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
        n = len(points)
        uvs = [corners[i] for i in range(4)][:n] if n <= 4 else [
            ((u0 + u1) / 2 + math.cos(i / n * 6.283) * (u1 - u0) / 2, (v0 + v1) / 2 + math.sin(i / n * 6.283) * (v1 - v0) / 2)
            for i in range(n)]
        self.face([self.vert(p) for p in points], uvs, mat, smooth)

    def box(self, centre, size, band="larch", r=None, bevel=0.0, cell=2.0, mat="atlas", swatch=None, skip_faces=()):
        """Box with optional chamfer. `skip_faces` takes names like '-y'."""
        c = np.asarray(centre, float)
        r = np.eye(3) if r is None else r
        h = np.asarray(size, float) / 2
        b = 0.0 if self.lod else min(bevel, float(h.min()) * 0.45)
        axis_u = int(np.argmax(h))
        shift = float(self.rng.uniform(0, 9))

        def world(local):
            return c + r @ local

        def emit(local_pts, normal_axis):
            pts = [world(p) for p in local_pts]
            if swatch:
                self.swatch_face(pts, swatch, mat)
                return
            others = [a for a in range(3) if a != normal_axis]
            ua = axis_u if axis_u in others else max(others, key=lambda a: h[a])
            va = next(a for a in others if a != ua)
            bm = band_metres(band)
            span = 2 * h[va]
            scale = min(1.0, bm / max(span, 1e-6))
            base = (va * 0.29 + shift * 0.37) % 1.0 * max(0.0, bm - span * scale)
            uvs = [((p[ua] + shift) / repeat_metres(band),
                    band_v(band, np.clip(((p[va] + h[va]) * scale + base) / bm, 0, 1))) for p in local_pts]
            self.face([self.vert(p) for p in pts], uvs, mat)

        for axis in range(3):
            for sign in (-1, 1):
                if ("+" if sign > 0 else "-") + "xyz"[axis] in skip_faces:
                    continue
                a, d = (axis + 1) % 3, (axis + 2) % 3
                quad = []
                for sa, sd in ((-1, -1), (1, -1), (1, 1), (-1, 1)) if sign > 0 else ((-1, -1), (-1, 1), (1, 1), (1, -1)):
                    p = np.zeros(3)
                    p[axis], p[a], p[d] = sign * h[axis], sa * (h[a] - b), sd * (h[d] - b)
                    quad.append(p)
                big = max(2 * h[a], 2 * h[d]) > cell * 1.5 and not swatch and not self.lod
                if big and b == 0:
                    du, dv = quad[1] - quad[0], quad[3] - quad[0]
                    nu, nv = (max(1, math.ceil(np.linalg.norm(e) / cell)) for e in (du, dv))
                    for i in range(nu):
                        for j in range(nv):
                            emit([quad[0] + du * (i + x) / nu + dv * (j + y) / nv for x, y in ((0, 0), (1, 0), (1, 1), (0, 1))], axis)
                else:
                    emit(quad, axis)
        if not b:
            return

        def corner(sx, sy, sz, full):
            s = (sx, sy, sz)
            return np.array([s[k] * (h[k] if k == full else h[k] - b) for k in range(3)])

        def outward(local_pts):
            a, m, z = local_pts[0], local_pts[1], local_pts[2]
            return np.cross(m - a, z - a) @ sum(local_pts) > 0

        for k in range(3):
            i, j = (k + 1) % 3, (k + 2) % 3
            for si in (-1, 1):
                for sj in (-1, 1):
                    def pt(sk, full):
                        s = [0, 0, 0]
                        s[i], s[j], s[k] = si, sj, sk
                        return corner(*s, full)
                    q = [pt(-1, i), pt(1, i), pt(1, j), pt(-1, j)]
                    emit(q if outward(q) else q[::-1], i)
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    t = [corner(sx, sy, sz, 0), corner(sx, sy, sz, 1), corner(sx, sy, sz, 2)]
                    emit(t if outward(t) else t[::-1], 1)

    def beam(self, a, b, width, height, band="larch", bevel=0.02, swatch=None, mat="atlas"):
        a, b = np.asarray(a, float), np.asarray(b, float)
        d = b - a
        length = float(np.linalg.norm(d))
        yaw = math.atan2(d[0], d[2])
        pitch = -math.asin(np.clip(d[1] / length, -1, 1))
        self.box((a + b) / 2, (width, height, length), band, rot(yaw, pitch), bevel, mat=mat, swatch=swatch)

    def tube(self, path, radius, sides=6, band="iron", mat="atlas", swatch=None, caps=True, smooth=True):
        pts = [np.asarray(p, float) for p in path]
        radii = np.broadcast_to(np.asarray(radius, float), len(pts))
        rings, dist = [], [0.0]
        side = None
        for i, p in enumerate(pts):
            t = unit(pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)])
            if side is None:
                side = unit(np.cross(t, UP if abs(t[1]) < 0.95 else vec(1, 0, 0)))
            side = unit(side - t * (side @ t))
            other = np.cross(t, side)
            rings.append([self.vert(p + (side * math.cos(k * 2 * math.pi / sides) + other * math.sin(k * 2 * math.pi / sides)) * radii[i])
                          for k in range(sides)])
            if i:
                dist.append(dist[-1] + float(np.linalg.norm(p - pts[i - 1])))
        circ = 2 * math.pi * float(radii.max())
        if swatch:
            u0, v0, u1, v1 = swatch_uv(swatch)
        for i in range(len(pts) - 1):
            for k in range(sides):
                k2 = (k + 1) % sides
                idx = [rings[i][k], rings[i][k2], rings[i + 1][k2], rings[i + 1][k]]
                if swatch:
                    uvs = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
                else:
                    bm, rm = band_metres(band), repeat_metres(band)
                    f0, f1 = (min(1.0, circ / bm) * x / sides for x in (k, k + 1))
                    uvs = [(dist[i] / rm, band_v(band, f0)), (dist[i] / rm, band_v(band, f1)),
                           (dist[i + 1] / rm, band_v(band, f1)), (dist[i + 1] / rm, band_v(band, f0))]
                self.face(idx, uvs, mat, smooth)
        if caps:
            for order in (rings[0][::-1], rings[-1]):
                pts_ring = [np.array(self.verts[i]) for i in order]
                if swatch:
                    self.swatch_face(pts_ring, swatch, mat)
                else:
                    self.poly(pts_ring, band, mat)

    def cylinder(self, a, b, r0, r1=None, sides=12, band="iron", mat="atlas", swatch=None, caps=True):
        self.tube([a, b], [r0, r0 if r1 is None else r1], sides, band, mat, swatch, caps)

    def prism(self, points, offset, band, mat="atlas", back=True, sides=True):
        """Extrude a planar polygon (counter-clockwise seen from the offset side) by `offset`."""
        pts = [np.asarray(p, float) for p in points]
        off = np.asarray(offset, float)
        front = [p + off for p in pts]
        self.poly(front, band, mat)
        if back:
            self.poly(pts[::-1], band, mat)
        if sides:
            for i in range(len(pts)):
                j = (i + 1) % len(pts)
                self.poly([pts[i], pts[j], front[j], front[i]], band, mat)

    def stone(self, centre, right, up, width, height, depth, band="rock", sides=7):
        """A boulder face: irregular outline, chamfered front, no back."""
        c = np.asarray(centre, float)
        right, up = unit(np.asarray(right, float)), unit(np.asarray(up, float))
        out = unit(np.cross(right, up))
        sides = 5 if self.lod else sides
        angles = (np.arange(sides) + self.rng.uniform(0.2, 0.8, sides)) / sides * 2 * math.pi
        rad = self.rng.uniform(0.85, 1.08, sides)

        def ring(scale, z, jitter):
            pts = []
            for a, k in zip(angles, rad):
                ca, sa = math.cos(a), math.sin(a)
                x = math.copysign(abs(ca) ** 0.65, ca) * width / 2 * k * scale
                y = math.copysign(abs(sa) ** 0.65, sa) * height / 2 * k * scale
                pts.append(c + right * x + up * y + out * (z + float(self.rng.uniform(-jitter, jitter))))
            return pts

        back, mid, front = ring(1.0, -depth / 2, 0), ring(1.03, depth * 0.24, depth * 0.08), ring(0.7, depth / 2, depth * 0.12)
        shift = float(self.rng.uniform(0, 9))
        tone = float(self.rng.uniform(0, 0.45))
        bm, rm = band_metres(band), repeat_metres(band)

        def emit(pts, smooth):
            uvs = [(((p - c) @ right + shift) / rm,
                    band_v(band, np.clip(0.5 * tone + ((p - c) @ up + (p - c) @ out * 0.5 + height / 2) / bm, 0, 1))) for p in pts]
            self.face([self.vert(p) for p in pts], uvs, "atlas", smooth)

        for i in range(sides):
            j = (i + 1) % sides
            emit([back[i], back[j], mid[j], mid[i]], False)
            emit([mid[i], mid[j], front[j], front[i]], False)
        emit(front, False)

    def icicle(self, top, length, radius):
        if self.lod:
            return
        top = np.asarray(top, float)
        lean = vec(self.rng.uniform(-0.03, 0.03), 0, self.rng.uniform(-0.03, 0.03))
        path = [top, top - vec(0, length * 0.3, 0) + lean * 0.4, top - vec(0, length * 0.62, 0) + lean,
                top - vec(0, length, 0) + lean]
        self.tube(path, [radius, radius * 0.66, radius * 0.4, 0.004], 5, mat="ice", swatch="ice", caps=False)

    def snow_cap(self, fn, lu, lv, thickness, overhang=0.18, cell=0.9, noise=0.06, lip=True, underside=False):
        """Rounded snow pillow on the surface fn(u, v), u in [0, lu], v in [0, lv]."""
        cell = cell * (3.0 if self.lod else 1.0)
        round_r = max(thickness * 1.6, 0.35)
        us = steps(0, lu, cell, extra=(min(round_r * 0.4, lu / 3), max(lu - round_r * 0.4, lu / 1.5)))
        vs = steps(0, lv, cell, "snow", extra=(min(round_r * 0.4, lv / 3), max(lv - round_r * 0.4, lv / 1.5)))
        seed = float(self.rng.uniform(0, 100))

        def outward(u, v):
            d = vec(0, 0, 0)
            e = 0.05
            if u < 1e-4 or u > lu - 1e-4:
                t = fn(min(u + e, lu), v) - fn(max(u - e, 0), v)
                t[1] = 0
                d += unit(t) * (-1 if u < 1e-4 else 1)
            if v < 1e-4 or v > lv - 1e-4:
                t = fn(u, min(v + e, lv)) - fn(u, max(v - e, 0))
                t[1] = 0
                d += unit(t) * (-1 if v < 1e-4 else 1)
            return d

        def top(u, v):
            edge = min(u, lu - u, v, lv - v)
            k = min(max(edge / round_r, 0), 1)
            profile = 0.42 + 0.58 * math.sqrt(1 - (1 - k) ** 2)
            wob = math.sin(u * 1.7 + seed) * math.sin(v * 2.3 + seed * 1.3) + 0.5 * math.sin(u * 4.1 + v * 3.3 + seed)
            p = fn(u, v) + vec(0, thickness * profile + noise * wob, 0)
            return p + outward(u, v) * overhang * 0.55

        a, b, c = fn(0, 0), fn(lu, 0), fn(0, lv)
        flip = np.cross(b - a, c - a)[1] < 0
        ids = self.surface(top, us, vs, "snow", "snow", smooth=True, flip=flip)
        if underside:
            self.surface(lambda u, v: fn(u, v) - vec(0, 0.04, 0), us, [-overhang * 0.25, lv + overhang * 0.25], "snow", "snow", flip=not flip)
        if not lip:
            return
        ring = ([(i, 0) for i in range(len(us))] + [(len(us) - 1, j) for j in range(1, len(vs))]
                + [(i, len(vs) - 1) for i in range(len(us) - 2, -1, -1)] + [(0, j) for j in range(len(vs) - 2, 0, -1)])
        mid, low = [], []
        for i, j in ring:
            u, v = us[i], vs[j]
            out = outward(u, v)
            base = fn(u, v)
            drop = float(self.rng.uniform(0.0, 0.06))
            mid.append(self.vert(base + out * overhang + vec(0, thickness * 0.2 - drop, 0)))
            low.append(self.vert(base + out * overhang * 0.25 - vec(0, 0.04, 0)))
        top_ids = [ids[j][i] for i, j in ring]
        rm = repeat_metres("snow")
        for upper, lower, f0, f1 in ((top_ids, mid, 0.7, 0.4), (mid, low, 0.4, 0.1)):
            for k in range(len(ring)):
                m = (k + 1) % len(ring)
                idx = [upper[k], lower[k], lower[m], upper[m]]
                uvs = [(k * cell / rm, band_v("snow", f0)), (k * cell / rm, band_v("snow", f1)),
                       ((k + 1) * cell / rm, band_v("snow", f1)), ((k + 1) * cell / rm, band_v("snow", f0))]
                self.face(idx[::-1] if flip else idx, uvs[::-1] if flip else uvs, "snow", True)

    def mound(self, centre, rx, height, rz, yaw=0.0, sides=12, rings=4):
        """Soft lump of snow, open underneath, rim tucked slightly below the centre."""
        c = np.asarray(centre, float)
        turn = rot(yaw)
        if self.lod:
            sides, rings = 6, 2
        wob = self.rng.uniform(0.82, 1.18, sides)
        phase = float(self.rng.uniform(0, 6.3))
        grid = []
        for j in range(rings):
            t = j / rings
            r = math.cos(t * math.pi / 2) ** 0.7
            y = math.sin(t * math.pi / 2) ** 1.2 * height - height * 0.16 * (j == 0)
            grid.append([self.vert(c + turn @ vec(math.cos(a) * rx * r * wob[k], y + 0.07 * height * math.sin(a * 3 + phase + t * 4),
                                                  math.sin(a) * rz * r * wob[k]))
                         for k, a in enumerate(np.arange(sides) / sides * 2 * math.pi)])
        top = self.vert(c + vec(0, height, 0))
        rm = repeat_metres("snow")
        for k in range(sides):
            m = (k + 1) % sides
            u0, u1 = k / sides * 6.3 * rx / rm, (k + 1) / sides * 6.3 * rx / rm
            for j in range(rings - 1):
                f0, f1 = band_v("snow", j / rings), band_v("snow", (j + 1) / rings)
                self.face([grid[j][m], grid[j][k], grid[j + 1][k], grid[j + 1][m]], [(u1, f0), (u0, f0), (u0, f1), (u1, f1)], "snow", True)
            self.face([grid[-1][m], grid[-1][k], top], [(u1, band_v("snow", 0.8)), (u0, band_v("snow", 0.8)), (u0, band_v("snow", 1))],
                      "snow", True)

    def shingles(self, fn, lu, ls, course=0.27, lift=0.035, ucell=1.0, flip=False, skip=None):
        """Overlapping courses on fn(u, s); s climbs from the eave (0) to the top (ls)."""
        if self.lod:
            course, lift, ucell = ls, 0.0, ucell * 3
        n = max(1, round(ls / course))
        us = steps(0, lu, ucell)
        y0 = BANDS["shingle"][0]
        row_px = BANDS["shingle"][1] / SHINGLE_COURSES
        rm = repeat_metres("shingle")
        sign = -1.0 if flip else 1.0

        def normal(u, s):
            e = 0.02
            du = fn(min(u + e, lu), s) - fn(max(u - e, 0), s)
            ds = fn(u, min(s + e, ls)) - fn(u, max(s - e, 0))
            return unit(np.cross(du, ds)) * sign

        def v_at(k, local):
            return 1 - (y0 + (k % SHINGLE_COURSES + 0.02 + 0.96 * local) * row_px) / SIZE

        for c in range(n):
            s0, s1 = ls * c / n, ls * (c + 1) / n
            lower = [fn(u, s0) + normal(u, s0) * lift for u in us]
            upper = [fn(u, s1) + normal(u, s1) * 0.004 for u in us]
            under = [fn(u, s0) - normal(u, s0) * 0.002 for u in us]
            shift = float(self.rng.uniform(0, 9))
            lo_ids = [self.vert(p) for p in lower]
            up_ids = [self.vert(p) for p in upper]
            un_ids = [self.vert(p) for p in under] if lift else None
            for i in range(len(us) - 1):
                if skip and skip((us[i] + us[i + 1]) / 2, (s0 + s1) / 2):
                    continue
                u0, u1 = (us[i] + shift) / rm, (us[i + 1] + shift) / rm
                face = [lo_ids[i], lo_ids[i + 1], up_ids[i + 1], up_ids[i]]
                uvs = [(u0, v_at(c, 0.98)), (u1, v_at(c, 0.98)), (u1, v_at(c, 0.02)), (u0, v_at(c, 0.02))]
                self.face(face[::-1] if flip else face, uvs[::-1] if flip else uvs)
                if lift:
                    face = [un_ids[i], un_ids[i + 1], lo_ids[i + 1], lo_ids[i]]
                    uvs = [(u0, v_at(c, 0.9)), (u1, v_at(c, 0.9)), (u1, v_at(c, 1.0)), (u0, v_at(c, 1.0))]
                    self.face(face[::-1] if flip else face, uvs[::-1] if flip else uvs)

    def pane(self, centre, yaw, width, height, mat="pane", swatch="glass_dark"):
        c = np.asarray(centre, float)
        right = vec(math.cos(yaw), 0, -math.sin(yaw))
        pts = [c + right * (sx * width / 2) + vec(0, sy * height / 2, 0) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        self.swatch_face(pts, swatch, mat)
        self.panes.append({"x": round(float(c[0]), 3), "y": round(float(c[1]), 3), "z": round(float(c[2]), 3),
                           "yaw": round(float(yaw), 4), "w": round(float(width), 3), "h": round(float(height), 3)})

    def solid_box(self, centre, size, yaw=0.0, pitch=0.0, roll=0.0):
        item = {"type": "box", "c": [round(float(v), 3) for v in centre], "half": [round(float(v) / 2, 3) for v in size]}
        for key, value in (("yaw", yaw), ("pitch", pitch), ("roll", roll)):
            if value:
                item[key] = round(float(value), 4)
        self.collision.append(item)

    def solid_beam(self, a, b, width, height):
        a, b = np.asarray(a, float), np.asarray(b, float)
        d = b - a
        length = float(np.linalg.norm(d))
        self.solid_box((a + b) / 2, (width, height, length), math.atan2(d[0], d[2]), -math.asin(np.clip(d[1] / length, -1, 1)))

    def solid_cylinder(self, base, radius, height, axis="y"):
        self.collision.append({"type": "cylinder", "base": [round(float(v), 3) for v in base], "r": round(float(radius), 3),
                               "h": round(float(height), 3), "axis": axis})
