"""Roof snow: a wind shaped cushion per terrace that slides off some edges, droops over others and melts round chimneys."""
import numpy as np
import shapely
from scipy.spatial import Delaunay, cKDTree
from shapely.geometry import LineString, MultiLineString, Polygon

from common import ROOF_BOX, ROOF_RES
from footprints import densify, largest, parts, rings

RIM = 0.66
MIN_EDGE = 0.16
SUN = np.array([-0.9, 0.44])
WIND = np.array([-0.85, 0.53])


def value_noise(x, z, scale, seed):
    x, z = np.asarray(x) / scale, np.asarray(z) / scale
    ix, iz = np.floor(x), np.floor(z)
    fx, fz = x - ix, z - iz
    fx, fz = fx * fx * (3 - 2 * fx), fz * fz * (3 - 2 * fz)
    h = lambda a, b: np.modf(np.sin(a * 127.1 + b * 311.7 + seed * 74.7) * 43758.5453)[0] % 1.0
    top = h(ix, iz) * (1 - fx) + h(ix + 1, iz) * fx
    low = h(ix, iz + 1) * (1 - fx) + h(ix + 1, iz + 1) * fx
    return (top * (1 - fz) + low * fz) * 2 - 1


class RoofRaster:
    """Highest visible snow per 0.5 m cell over the village box."""

    def __init__(self):
        x0, x1, z0, z1 = ROOF_BOX
        self.x0, self.z0 = x0, z0
        self.y = np.full((int((z1 - z0) / ROOF_RES), int((x1 - x0) / ROOF_RES)), -np.inf, np.float32)

    def add(self, tris):
        rows, cols = self.y.shape
        for t in tris:
            u = (t[:, 0] - self.x0) / ROOF_RES - 0.5
            v = (t[:, 2] - self.z0) / ROOF_RES - 0.5
            j0, j1 = max(int(np.ceil(u.min())), 0), min(int(np.floor(u.max())), cols - 1)
            i0, i1 = max(int(np.ceil(v.min())), 0), min(int(np.floor(v.max())), rows - 1)
            if j1 < j0 or i1 < i0:
                continue
            det = (v[1] - v[2]) * (u[0] - u[2]) + (u[2] - u[1]) * (v[0] - v[2])
            if abs(det) < 1e-9:
                continue
            J, I = np.meshgrid(np.arange(j0, j1 + 1), np.arange(i0, i1 + 1))
            a = ((v[1] - v[2]) * (J - u[2]) + (u[2] - u[1]) * (I - v[2])) / det
            b = ((v[2] - v[0]) * (J - u[2]) + (u[0] - u[2]) * (I - v[2])) / det
            c = 1 - a - b
            inside = (a >= -1e-6) & (b >= -1e-6) & (c >= -1e-6)
            if inside.any():
                y = a * t[0, 1] + b * t[1, 1] + c * t[2, 1]
                np.maximum.at(self.y, (I[inside], J[inside]), y[inside].astype(np.float32))


def outline(ring, starts, ends):
    """Polygon from per edge offset points, loop by loop."""
    loops = []
    for loop in ring.loops:
        pts = []
        for i in loop:
            for p in (starts[i], ends[i]):
                if not pts or np.linalg.norm(p - pts[-1]) > 1e-3:
                    pts.append(p)
        if len(pts) > 3 and np.linalg.norm(pts[0] - pts[-1]) < 1e-3:
            pts.pop()
        if len(pts) >= 3:
            loops.append(pts)
    if not loops:
        return None
    return largest(shapely.make_valid(Polygon(loops[0], loops[1:])))


def soften(shape, blocked, radius=0.55):
    """Round the convex corners of a snow outline without pulling it away from taller walls."""
    soft = shape.buffer(-radius).buffer(radius, quad_segs=3)
    if soft.is_empty or soft.area < 0.7 * shape.area:
        return shape
    if blocked is not None:
        soft = shapely.union_all([soft, shape.intersection(blocked.buffer(radius * 1.7, join_style="mitre"))])
    out = largest(shapely.set_precision(soft, 0.02))
    return out if out is not None else shape


def boundary_points(shape, spacing):
    loops = []
    for ring in rings(shape):
        pts, _ = densify(ring, spacing)
        loops.append(pts)
    return loops


def interior_points(shape, spacing, roof, filled):
    out = []
    for depth, step in () if not filled else ((0.22, spacing[0]), (0.58, spacing[0] * 1.1), (1.15, spacing[0] * 1.4)):
        for p in shapely.get_parts(shape.buffer(-depth, join_style="mitre", mitre_limit=1.5)):
            if p.area > 0.4:
                out += boundary_points(p, step)
    core = shape.buffer(-1.7)
    if filled and not core.is_empty:
        x0, z0, x1, z1 = core.bounds
        X, Z = np.meshgrid(np.arange(x0, x1, spacing[1]), np.arange(z0, z1, spacing[1] * 0.87))
        X[1::2] += spacing[1] / 2
        keep = shapely.contains_xy(core, X, Z)
        out.append(np.c_[X[keep], Z[keep]])
    if roof.gabled:
        o, a = np.array(roof.origin), np.array([-roof.across[1], roof.across[0]])
        line = LineString([o - a * 80, o + a * 80]).intersection(shape.buffer(-0.3))
        for part in shapely.get_parts(line):
            if part.length > 0.5:
                out.append(shapely.get_coordinates(part.segmentize(spacing[0])))
    return np.concatenate(out) if out else np.empty((0, 2))


def triangulate(shape, spacing, roof, filled=True):
    """Delaunay mesh of the polygon whose boundary edges are all present."""
    loops = boundary_points(shape, spacing[0] * 0.72 if filled and spacing[0] < 0.7 else spacing[0])
    inner = interior_points(shape, spacing, roof, filled)
    shapely.prepare(shape)
    for _ in range(5):
        border = np.concatenate(loops)
        tree = cKDTree(border)
        free = inner[tree.query(inner)[0] > 0.12] if len(inner) else inner
        if len(free):
            pairs = cKDTree(free).query_pairs(0.1, output_type="ndarray")
            free = np.delete(free, np.unique(pairs[:, 1]) if len(pairs) else [], axis=0)
        pts = np.concatenate([border, free])
        tri = Delaunay(pts)
        t = tri.simplices
        c = pts[t].mean(1)
        a, b = pts[t[:, 1]] - pts[t[:, 0]], pts[t[:, 2]] - pts[t[:, 0]]
        area = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        keep = shapely.contains_xy(shape, c[:, 0], c[:, 1]) & (np.abs(area) > 2e-4)
        t, area = t[keep], area[keep]
        t[area > 0] = t[area > 0][:, ::-1]
        edges = {(min(i, j), max(i, j)) for tr in t for i, j in ((tr[0], tr[1]), (tr[1], tr[2]), (tr[2], tr[0]))}
        start, refined, missing = 0, [], False
        for loop in loops:
            n = len(loop)
            new = []
            for k in range(n):
                i, j = start + k, start + (k + 1) % n
                new.append(loop[k])
                if (min(i, j), max(i, j)) not in edges and np.linalg.norm(loop[(k + 1) % n] - loop[k]) > 0.1:
                    new.append((loop[k] + loop[(k + 1) % n]) / 2)
                    missing = True
            refined.append(np.array(new))
            start += n
        if not missing:
            break
        loops = refined
    return pts, t, [len(l) for l in loops]


def vertex_normals(pos, tris):
    n = np.zeros_like(pos)
    face = np.cross(pos[tris[:, 1]] - pos[tris[:, 0]], pos[tris[:, 2]] - pos[tris[:, 0]])
    face /= np.maximum(np.linalg.norm(face, axis=1), 1e-9)[:, None]
    for k in range(3):
        np.add.at(n, tris[:, k], face)
    return n / np.maximum(np.linalg.norm(n, axis=1), 1e-9)[:, None]


def segment_distance(points, segments):
    if not segments:
        return np.full(len(points), 99.0)
    lines = MultiLineString(segments)
    return shapely.distance(shapely.points(points), lines)


def swept(x, z, shape):
    """-1 where the wind scours the roof, +1 on its lee side."""
    c, half = shape.centroid, np.sqrt(shape.area) / 2
    return np.clip(-((x - c.x) * WIND[0] + (z - c.y) * WIND[1]) / half, -1, 1)


def cleared(shape, blocked, roof, seed):
    """Roof without snow: wind bared verges, slid eaves and the channels that divide the pillows."""
    rng = np.random.default_rng(seed)
    exposure = rng.uniform(0.25, 1.35)
    widest = 0.6 * shape.area / shape.length
    rim = shape.boundary if blocked is None else shape.boundary.difference(blocked.buffer(0.6))
    out = []
    for line in shapely.get_parts(shapely.line_merge(rim) if rim.geom_type == "MultiLineString" else rim):
        if line.length < 2.5:
            continue
        corners = shapely.line_locate_point(line, shapely.points(shapely.get_coordinates(line.simplify(0.3))))
        s = np.unique(np.r_[0, corners, np.cumsum(rng.uniform(1.2, 5.5, int(line.length / 1.2) + 1)), line.length].clip(0, line.length))
        s = s[np.r_[True, np.diff(s) > 0.35]]
        p = shapely.get_coordinates(line.interpolate(s))
        verge = exposure * (0.45 + 0.6 * value_noise(*p.T, 8.5, 21) + 0.34 * value_noise(*p.T, 3.1, 22))
        for k in range(len(p) - 1):
            along = p[k + 1] - p[k]
            length = np.linalg.norm(along)
            if length < 0.05:
                continue
            n = np.array([along[1], -along[0]]) / length
            m = (p[k] + p[k + 1]) / 2
            if shapely.contains_xy(shape, *(m + n * 0.2)):
                n = -n
            fall = float(np.clip((roof.y(*(m - n), 1.0) - roof.y(*m, 1.0)) / 0.4, -1, 1))
            loose = 0.75 * value_noise(*m, 6.5, 23) + 0.35 * value_noise(*m, 2.1, 24) + 0.22 * fall + 0.12 * (n @ SUN) - 0.3
            wide = verge[[k, k + 1]] * (1 - 0.8 * max(fall, 0))
            if loose > 0 and fall > -0.2:
                wide = wide + (0.5 + loose * (2.6 + 2.2 * max(fall, 0))) * rng.uniform(0.75, 1.25, 2)
            wide = (wide + 0.5 * (n @ WIND)).clip(0, widest)
            if wide.max() < 0.16:
                continue
            quad = Polygon([p[k] + n * 0.6, p[k + 1] + n * 0.6, p[k + 1] - n * wide[1], p[k] - n * wide[0]])
            out.append(quad if quad.is_valid else quad.convex_hull)
    return shapely.union_all(out + channels(shape, roof, rng)) if out or shape.area > 38 else Polygon()


def cracks(shape, seed):
    """Open creep cracks that follow the eave where the outer snow has begun to slip."""
    rng = np.random.default_rng(seed + 90000)
    inner = largest(shape.buffer(-rng.uniform(0.9, 1.9)))
    if inner is None or shape.area < 55 or rng.random() > 0.55:
        return []
    out = []
    for _ in range(int(rng.integers(1, 3))):
        start, reach = rng.uniform(0, inner.exterior.length), rng.uniform(4, 10)
        s = np.linspace(start, start + reach, 9) % inner.exterior.length
        line = shapely.get_coordinates(inner.exterior.interpolate(s)) + rng.normal(0, 0.13, (9, 2))
        along = np.gradient(line, axis=0)
        side = np.c_[along[:, 1], -along[:, 0]] / np.maximum(np.linalg.norm(along, axis=1), 1e-6)[:, None]
        half = (0.05 + rng.uniform(0.09, 0.26) * np.sin(np.linspace(0.05, 3.09, 9)) * rng.uniform(0.6, 1.4, 9))[:, None]
        out.append(Polygon(np.vstack([line + side * half, (line - side * half)[::-1]])).buffer(0))
    return out


def steepness(x, z, roof):
    """Rise per metre of the roof below each point."""
    return np.hypot(roof.y(x + 0.5, z, 1.0) - roof.y(x - 0.5, z, 1.0), roof.y(x, z + 0.5, 1.0) - roof.y(x, z - 0.5, 1.0))


def shed(shape, roof, seed):
    """The part of a steep roof that holds no snow: all but torn remains at the ridge and in the hollows."""
    x0, z0, x1, z1 = shape.bounds
    X, Z = np.meshgrid(np.arange(x0, x1, 0.7) + 0.35, np.arange(z0, z1, 0.7) + 0.35)
    x, z = X.ravel(), Z.ravel()
    inside = shapely.contains_xy(shape, x, z)
    x, z = x[inside], z[inside]
    if not len(x):
        return Polygon()
    steep = steepness(x, z, roof)
    if np.mean(steep > 0.58) < 0.25:
        return Polygon()
    high = roof.y(x, z, 1.0)
    level = (high - high.min()) / max(np.ptp(high), 0.1)
    bare = (steep > 0.58) & (level + 0.42 * value_noise(x, z, 4.2, seed % 17 + 40) + 0.16 * value_noise(x, z, 1.5, 41) < 0.72)
    return shapely.union_all(shapely.box(x[bare] - 0.36, z[bare] - 0.36, x[bare] + 0.36, z[bare] + 0.36)).buffer(0.4, quad_segs=2).buffer(-0.4, quad_segs=2)


def channels(shape, roof, rng):
    """Strips of bare roof that run down the slope and open towards the eave."""
    if shape.area < 38:
        return []
    corners = shapely.get_coordinates(shape.minimum_rotated_rectangle)[:3]
    sides = corners[1:] - corners[:-1]
    short = sides[int(np.argmin(np.linalg.norm(sides, axis=1)))]
    out = []
    for _ in range(int(min(rng.choice([0, 1, 1, 2]) + shape.area // 260, 4))):
        spot = shapely.get_coordinates(shape.centroid)[0] + (corners[1] - corners[0]) * rng.uniform(-0.42, 0.42) + (corners[2] - corners[1]) * rng.uniform(-0.42, 0.42)
        grade = np.array([roof.y(spot[0] + 1, spot[1], 1.0) - roof.y(spot[0] - 1, spot[1], 1.0), roof.y(spot[0], spot[1] + 1, 1.0) - roof.y(spot[0], spot[1] - 1, 1.0)])
        down = -grade if np.linalg.norm(grade) > 0.1 else short * rng.choice([-1, 1])
        turn = rng.normal(0, 0.38)
        down = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]]) @ (down / np.linalg.norm(down))
        side = np.array([down[1], -down[0]])
        reach = np.linalg.norm(short) * rng.uniform(0.95, 1.4)
        t = np.linspace(0, 1, 7)
        middle = spot + down * (t * reach)[:, None] + side * (np.cumsum(rng.uniform(-0.8, 0.8, 7)))[:, None]
        half = np.interp(t, [0, rng.uniform(0.3, 0.8), 1], [0.12, rng.uniform(0.5, 1.5), rng.uniform(0.9, 3.4)]) * rng.uniform(0.6, 1.4, 7)
        strip = Polygon([*(middle + side * half[:, None]), *(middle - side * half[:, None])[::-1]])
        out.append(strip if strip.is_valid else strip.buffer(0))
    return out


def tidy(shape):
    """The outline without pinholes and without edges too short to mesh."""
    solid = Polygon(shape.exterior, [r for r in shape.interiors if Polygon(r).area > 0.4])
    return largest(shapely.make_valid(shapely.remove_repeated_points(solid, MIN_EDGE)))


def deck(mesh, raster, area, roof, colour):
    """Bare shingles where the snow has gone."""
    for part in parts(area):
        if part.area < 0.3:
            continue
        patch = tidy(part)
        if patch is None:
            continue
        pts, tris, _ = triangulate(patch, (2.6, 4.5), roof, False)
        if not len(tris):
            continue
        pos = np.c_[pts[:, 0], roof.y(*pts.T, 1.0) + 0.02, pts[:, 1]]
        o = pts[0]
        grade = np.array([roof.y(o[0] + 1, o[1]) - roof.y(o[0] - 1, o[1]), roof.y(o[0], o[1] + 1) - roof.y(o[0], o[1] - 1)])
        up = grade / np.linalg.norm(grade) if np.linalg.norm(grade) > 1e-6 else np.array([1.0, 0.0])
        uv = np.c_[pts @ [-up[1], up[0]], pts @ up]
        mesh.add("roof", pos, vertex_normals(pos, tris), uv, np.tile(colour, (len(pts), 1)), tris.ravel(), np.tile((0.75, 0.0), (len(pts), 1)))
        if raster is not None:
            raster.add(pos[tris])


def crumbs(mesh, area, slabs, roof, seed):
    """Small angular pieces that stay on the bare roof below a fracture."""
    rng = np.random.default_rng(seed)
    x0, z0, x1, z1 = area.bounds
    spots = rng.uniform((x0, z0), (x1, z1), (min(int((x1 - x0) * (z1 - z0) * 7), 2500), 2))
    away = shapely.distance(slabs, shapely.points(spots))
    spots = spots[shapely.contains_xy(area, *spots.T) & (away > 0.03) & (away < rng.exponential(0.42, len(spots)))][:45]
    if not len(spots):
        return
    ring = np.array([[1, 0, 0], [0, 0, 1], [-1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
    size = 0.03 + 0.13 * rng.random((len(spots), 1, 1)) ** 2.4
    shapes = ring * rng.uniform(0.55, 1.25, (len(spots), 5, 1)) + rng.uniform(-0.3, 0.3, (len(spots), 5, 3)) * [1, 0.4, 1]
    turn = rng.uniform(0, np.pi, len(spots))
    c, s = np.cos(turn)[:, None], np.sin(turn)[:, None]
    pos = np.stack([shapes[..., 0] * c - shapes[..., 2] * s, shapes[..., 1] * 0.8, shapes[..., 0] * s + shapes[..., 2] * c], -1) * size
    pos += np.c_[spots[:, 0], roof.y(*spots.T, 1.0) + 0.02, spots[:, 1]][:, None]
    tris = np.array([[1, 0, 4], [2, 1, 4], [3, 2, 4], [0, 3, 4]])
    pos = pos[:, tris].reshape(-1, 3)
    faces = np.arange(len(pos)).reshape(-1, 3)
    mesh.add("roofsnow", pos, vertex_normals(pos, faces), np.tile((0.7, 0.0), (len(pos), 1)), np.tile((0.95, 1.0, 0.12, 1.0), (len(pos), 1)), faces.ravel())


def pillow(mesh, raster, building, terrace, ring, starts, ends, look, spacing, rand, chimneys, bare, street, slab):
    """Add the snow of one terrace. `starts` and `ends` trace the outline per edge."""
    shape = outline(ring, starts, ends)
    if shape is None or shape.area < 2.0:
        return
    blocked_lines = [[e.a, e.b] for _, e in ring.items if not e.free and np.linalg.norm(e.b - e.a) > 0.05]
    blocked = MultiLineString(blocked_lines) if blocked_lines else None
    shape = soften(shape, blocked)
    shape = Polygon(shape.exterior, [r for r in shape.interiors if Polygon(r).area > 0.5])
    roof = terrace.roof
    seed = 7000 + building.id * 13 + building.terraces.index(terrace)
    pits = [Polygon(np.add(c[:2], WIND * 0.25 * min(c[2], 1)) + np.c_[np.cos(turn), np.sin(turn)] * np.random.default_rng(int(abs(c[0] * 31 + c[1] * 17))).uniform(0.5, 1.05, (7, 1)) * (0.45 + 0.46 * c[2]))
            for turn in [np.arange(7) * np.pi / 3.5] for c in chimneys if shapely.contains_xy(shape, *c[:2])]
    gone = shapely.union_all([cleared(shape, blocked, roof, seed), shed(shape, roof, seed), *pits, *([] if slab is None else [slab]), *(cracks(shape, seed) if building.line_dist < 90 else [])]).simplify(0.1 if building.line_dist < 90 else 0.22)
    if shapely.dwithin(street, shape, 0.7):
        gone = gone.union(shape.intersection(street.buffer(0.7)))
    for part in parts(shape.difference(gone)):
        round_off = 0.38 if building.line_dist < 140 else 0.2
        part = part.buffer(-round_off, quad_segs=2).buffer(round_off, quad_segs=2).simplify(0.06)
        for piece in parts(part):
            if piece.area > 2.0:
                cushion(mesh, raster, building, roof, piece, shape, blocked_lines, look, spacing, rand, chimneys)
    if building.line_dist < 60 and not gone.is_empty:
        crumbs(mesh, shape.intersection(gone), shape.difference(gone), roof, 4100 + building.id)
    deck(mesh, raster, shape.intersection(gone.buffer(0.5, quad_segs=1).simplify(0.25)), roof, bare)


def cushion(mesh, raster, building, roof, shape, whole, blocked_lines, look, spacing, rand, chimneys):
    shape = tidy(shape)
    pts, tris, counts = triangulate(shape, spacing, roof)
    if not len(tris):
        return
    loops, start = [], 0
    for n in counts:
        loops.append(np.arange(start, start + n))
        start += n
    free_segments, lip_segments = [], []
    for loop in loops:
        a, b = pts[loop], pts[np.roll(loop, -1)]
        near = segment_distance((a + b) / 2, blocked_lines)
        for k in np.nonzero(near > 0.12)[0]:
            free_segments.append([a[k], b[k]])
            lip_segments.append((loop[k], loop[(k + 1) % len(loop)]))
    d_free = segment_distance(pts, free_segments)
    d_wall = segment_distance(pts, blocked_lines)
    x, z = pts[:, 0], pts[:, 1]
    width = 2 * shape.area / shape.length
    puff = np.random.default_rng(int(abs(shape.centroid.x * 31 + shape.centroid.y * 17))).uniform(0.62, 1.5)
    lee = swept(x, z, whole)
    heat = np.zeros(len(pts))
    banked = np.zeros(len(pts))
    for cx, cz, wide in chimneys:
        along, across = (x - cx) * WIND[0] + (z - cz) * WIND[1], (z - cz) * WIND[0] - (x - cx) * WIND[1]
        banked = np.maximum(banked, min(wide, 1) * np.exp(-np.square((along + 1.9) / 1.25) - np.square(across / 0.8)))
        radius = np.hypot(x - cx + 0.15, (z - cz - 0.14) * 1.07)
        heat = np.maximum(heat, np.exp(-np.square(np.maximum(0, radius - wide) / 0.64)))
    depth = look.snow * np.clip(width / 3.0, 0.6, 1.0) * (puff * (1 + 0.6 * value_noise(x, z, 6.8, 6)) + 0.55 * lee).clip(0.2, 1.9)
    reach = np.clip(width * 0.8, 0.7, 3.8) * (1 + 0.39 * value_noise(x, z, 3.7, 7))
    u = np.clip(d_free / reach, 0, 1)
    swell = np.sqrt(np.clip(1 - (1 - u) ** 2, 0, 1))
    scarp = np.clip((value_noise(x, z, 5.2, 4) - 0.12) * 5, 0, 1)
    snapped = np.clip((value_noise(x, z, 5.2, 4) - 0.02) * 5, 0, 1) if building.line_dist < 230 else 0
    rim = RIM - 0.23 + 0.23 * scarp + 0.14 * value_noise(x, z, 2.9, 8) + 0.12 + 0.18 * snapped
    lumps = 0.29 * value_noise(x, z, 5.6, 1) + 0.08 * value_noise(x, z, 2.4, 2)
    ridge = (x * WIND[0] + z * WIND[1]) * 0.88 + 1.8 * value_noise(x, z, 5.0, 9)
    ripple = 0.11 * np.sin(ridge) * (1 - lee)
    thick = depth * (rim + (1 - rim) * swell) + (lumps + ripple) * np.clip(d_free / 1.8, 0.24, 1) + 0.22 * np.exp(-((d_wall / 1.4) ** 2)) + 0.45 * banked
    edge = np.clip(1 - d_free / 1.3, 0, 1)
    chip = value_noise(x, z, 0.74, 27)
    shelf = np.clip((value_noise(x, z, 3.6, 25) + 0.14 * chip + 0.38 - d_free) * 5, 0, 1)
    thick += edge * chip * 0.105 - shelf * (0.17 + 0.06 * chip)
    thick = np.maximum(thick * (1 - 0.54 * heat), 0.12)
    base = roof.y(x, z, round_ridge=1.0)
    creep = np.exp(-3 * (base - base.min()) / max(np.ptp(base), 0.1)) - 0.25
    thick *= 1 + 0.62 * creep * np.clip(steepness(x, z, roof) / 0.4, 0, 1)
    pos = np.c_[x, base + thick, z]

    normals2d = np.zeros((len(pts), 2))
    for i, j in lip_segments:
        d = pts[j] - pts[i]
        length = np.linalg.norm(d)
        if length > 1e-6:
            normals2d[i] += np.array([d[1], -d[0]]) / length
            normals2d[j] += np.array([d[1], -d[0]]) / length
    size = np.linalg.norm(normals2d, axis=1)
    normals2d /= np.maximum(size, 1e-9)[:, None]
    rim_ids = np.unique(np.array(lip_segments).ravel()) if lip_segments else np.empty(0, int)
    droop = 0.07 + 0.06 * value_noise(x[rim_ids], z[rim_ids], 1.7, 3) + 0.39 * value_noise(x[rim_ids], z[rim_ids], 4.1, 12).clip(0)
    inset = shapely.distance(shapely.points(pts[rim_ids]), whole.boundary)
    split = np.clip((inset - 0.07) * 3, 0, 1)
    broken = np.maximum(split, 0.86 * np.clip((value_noise(x[rim_ids], z[rim_ids], 5.2, 4) - 0.02) * 5, 0, 1))
    top_thick = thick[rim_ids] * (1 - 0.12 * broken)
    low = base[rim_ids]
    bulge = (1 - 0.97 * broken) * (1.33 + 0.71 * value_noise(x[rim_ids], z[rim_ids], 2.3, 5) + 0.49 * chip[rim_ids]) * np.clip(top_thick / 0.55, 0.5, 1.9) * (1 + 0.45 * lee[rim_ids])
    droop = np.clip(droop + 0.28 * chip[rim_ids], 0.028, 0.38)
    fracture = split * (0.012 + 0.034 * chip[rim_ids])
    profile = [(0.11 * bulge, low + 0.86 * top_thick, 1.0, 0.0), (0.195 * bulge, low + 0.56 * top_thick, 0.91, 0.5),
               (0.21 * bulge + fracture, low + 0.4 * top_thick, 0.67, 0.5), (0.19 * bulge + fracture, low - 0.05 - droop * bulge, 0.83, 0.5),
               (0.06 * bulge, low - 0.1 - droop * bulge * 0.6, 0.6, 0.0), (np.full(len(rim_ids), -0.1), low - 0.06, 0.45, 0.0)]
    if building.line_dist > 230:
        profile = [profile[0], profile[3], profile[5]]
    elif building.line_dist > 90:
        profile = [profile[0], profile[2], profile[3], profile[5]]
    extra_pos, extra_ao, extra_face = [], [], []
    height = [thick]
    for offset, y, ao, face in profile:
        xz = pts[rim_ids] + normals2d[rim_ids] * offset[:, None]
        extra_pos.append(np.c_[xz[:, 0], y, xz[:, 1]])
        height.append(y - low)
        extra_ao.append(np.full(len(rim_ids), ao))
        extra_face.append(np.full(len(rim_ids), face))
    stations = len(profile)
    lookup = -np.ones((stations, len(pts)), int)
    for k in range(stations):
        lookup[k, rim_ids] = len(pos) + k * len(rim_ids) + np.arange(len(rim_ids))
    lip_tris, ledge_tris = [], []
    for i, j in lip_segments:
        chain_i = [i, *lookup[:, i]]
        chain_j = [j, *lookup[:, j]]
        for k in range(stations):
            quad = [(chain_i[k], chain_j[k + 1], chain_i[k + 1]), (chain_i[k], chain_j[k], chain_j[k + 1])]
            lip_tris += quad
            if k < (2 if stations > 4 else 1):
                ledge_tris += quad
    all_pos = np.concatenate([pos] + extra_pos) if len(rim_ids) else pos
    all_tris = np.concatenate([tris, np.array(lip_tris, int).reshape(-1, 3)])
    normals = vertex_normals(all_pos, all_tris)
    ao = np.concatenate([1 - 0.2 * np.exp(-((d_wall / 0.8) ** 2))] + extra_ao) if len(rim_ids) else 1 - 0.2 * np.exp(-((d_wall / 0.8) ** 2))
    to_rim = np.concatenate([np.clip(d_free / 4, 0, 1)] + [np.zeros(len(rim_ids))] * (stations if len(rim_ids) else 0))
    cut = np.concatenate([np.zeros(len(pos))] + extra_face) if len(rim_ids) else np.zeros(len(pos))
    melt = np.concatenate([heat] + [heat[rim_ids]] * stations)
    ao[:len(pos)] *= 1 - shelf * 0.16
    cols = np.c_[ao * (1 - melt * 0.62), 1 - melt, cut, to_rim]
    height = np.concatenate(height)
    track = np.zeros_like(height)
    if building.line_dist < 95 and whole.area > 140 and (rand < 0.24 or building.style == "service"):
        dx, dz = all_pos[:, 0] - whole.centroid.x, all_pos[:, 2] - whole.centroid.y
        track = dx * 0.38 + dz * 0.925 + 0.9 * np.sin(dx * 0.22 + rand * 6) + 1.4
    mesh.add("roofsnow", all_pos, normals, np.c_[height, track], cols, all_tris.ravel())
    if raster is not None:
        raster.add(all_pos[tris])
        if ledge_tris:
            raster.add(all_pos[np.array(ledge_tris)])
