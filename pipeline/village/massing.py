"""Buildings from data: footprint + LiDAR roof -> a stack of terraces, each a clean polygon with a planar top."""
from dataclasses import dataclass

import numpy as np
import shapely
from scipy.ndimage import distance_transform_edt, label, maximum_filter, median_filter, minimum_filter
from shapely.geometry import Polygon

from common import HALF, STOREY, World, in_village_box
from footprints import clean, largest, main_axis, orthogonalise, parts, snap

PARAPET = 0.2


@dataclass
class Roof:
    """Top surface of a terrace: y = c - s1 * max(0, -t) - s2 * max(0, t) + gx * dx + gz * dz."""
    c: float
    gx: float = 0.0
    gz: float = 0.0
    origin: tuple = (0.0, 0.0)
    across: tuple = (0.0, 0.0)
    s1: float = 0.0
    s2: float = 0.0

    def y(self, x, z, round_ridge=0.0):
        dx, dz = np.asarray(x, float) - self.origin[0], np.asarray(z, float) - self.origin[1]
        y = self.c + self.gx * dx + self.gz * dz
        if self.gabled:
            t = dx * self.across[0] + dz * self.across[1]
            soft = np.sqrt(t * t + round_ridge**2) if round_ridge else np.abs(t)
            y = y - self.s1 * (soft - t) / 2 - self.s2 * (soft + t) / 2
        return y

    @property
    def gabled(self):
        return self.s1 != 0 or self.s2 != 0

    @property
    def flat(self):
        return not (self.gabled or self.gx or self.gz)


@dataclass
class Terrace:
    poly: Polygon
    roof: Roof
    inset: float = 0.0

    @property
    def top(self):
        c = self.poly.representative_point()
        return float(self.roof.y(c.x, c.y))


@dataclass
class Building:
    id: int
    poly: Polygon
    floor0: float
    gmin: float
    height: float
    terraces: list
    style: str = ""
    name: str = ""
    line_dist: float = 0.0

    @property
    def top(self):
        return max(float(np.max(t.roof.y(*np.array(t.poly.exterior.coords).T))) for t in self.terraces)

    @property
    def centre(self):
        c = self.poly.centroid
        return c.x, c.y


def raster(poly, res):
    x0, z0, x1, z1 = poly.bounds
    xs = np.arange(np.floor(x0 / res), np.ceil(x1 / res)) * res + res / 2
    zs = np.arange(np.floor(z0 / res), np.ceil(z1 / res)) * res + res / 2
    X, Z = np.meshgrid(xs, zs)
    return X, Z, shapely.contains_xy(poly, X, Z)


def pixel_polygon(X, Z, mask, res):
    boxes = []
    for i in np.nonzero(mask.any(1))[0]:
        cols = np.nonzero(mask[i])[0]
        for run in np.split(cols, np.nonzero(np.diff(cols) > 1)[0] + 1):
            boxes.append(shapely.box(X[i, run[0]] - res / 2, Z[i, 0] - res / 2, X[i, run[-1]] + res / 2, Z[i, 0] + res / 2))
    return shapely.union_all(boxes)


def neighbour_pairs(labels):
    out = []
    for a, b in ((labels[:, :-1], labels[:, 1:]), (labels[:-1], labels[1:])):
        m = (a >= 0) & (b >= 0) & (a != b)
        out.append(np.c_[np.minimum(a[m], b[m]), np.maximum(a[m], b[m])])
    return np.concatenate(out)


def segment(h, mask, res):
    """Label roof pixels so that each label is one continuous surface; steps separate labels."""
    filled = np.where(mask, h, 0.0)
    _, (ii, jj) = distance_transform_edt(~mask, return_indices=True)
    filled = filled[ii, jj]
    relief = maximum_filter(filled, 3) - minimum_filter(filled, 3)
    smooth = mask & (relief < (1.05 if res < 0.8 else 1.9))
    if not smooth.any():
        smooth = mask
    seeds = label(smooth)[0] - 1
    _, (ii, jj) = distance_transform_edt(seeds < 0, return_indices=True)
    return np.where(mask, seeds[ii, jj], -1)


def merge_small(labels, h, res, min_area=34.0, min_radius=1.3):
    """Absorb slivers and noise into the neighbour whose height is closest."""
    while True:
        ids = np.unique(labels[labels >= 0])
        if len(ids) < 2:
            return labels
        stats = {}
        for i in ids:
            m = labels == i
            area = m.sum() * res * res
            thin = distance_transform_edt(np.pad(m, 1)).max() * res < min_radius
            stats[i] = (np.median(h[m]), area, area < min_area or thin)
        pairs = neighbour_pairs(labels)
        if not len(pairs):
            return labels
        uniq = np.unique(pairs, axis=0)
        bad = [i for i in ids if stats[i][2] and (uniq == i).any()]
        if not bad:
            return labels
        for i in sorted(bad, key=lambda k: stats[k][1]):
            if not (labels == i).any():
                continue
            near = uniq[(uniq == i).any(1)]
            others = [int(a + b - i) for a, b in near]
            others = [o for o in others if (labels == o).any()]
            if others:
                best = min(others, key=lambda o: abs(stats[o][0] - stats[i][0]))
                labels[labels == i] = best
        uniq = None


def fit_roof(x, z, h, floor0):
    """Flat, mono-pitch or gable surface, whichever explains the pixels best."""
    med = float(np.median(h))
    rms_flat = float(np.sqrt(np.mean(np.clip(h - med, -3, 3) ** 2)))
    storeys = max(1, round((med - floor0 - PARAPET) / STOREY))
    flat = Roof(floor0 + storeys * STOREY + PARAPET)
    if rms_flat < 0.45 or len(h) < 24:
        return flat
    ox, oz = float(x.mean()), float(z.mean())
    A = np.c_[np.ones_like(x), x - ox, z - oz]
    w = np.ones_like(h)
    for _ in range(3):
        coef = np.linalg.lstsq(A * w[:, None], h * w, rcond=None)[0]
        res = h - A @ coef
        w = 1 / np.maximum(1, np.abs(res) / 0.5)
    rms_pitch = float(np.sqrt(np.mean(np.clip(res, -3, 3) ** 2)))
    slope = float(np.hypot(coef[1], coef[2]))
    best, best_rms = flat, rms_flat
    if 0.1 < slope < 0.8 and rms_pitch < 0.75 * rms_flat:
        best, best_rms = Roof(float(coef[0]), float(coef[1]), float(coef[2]), (ox, oz)), rms_pitch
    P = np.c_[x - ox, z - oz]
    axis = np.linalg.svd(P, full_matrices=False)[2][0]
    across = np.array([-axis[1], axis[0]])
    t = P @ across
    if t.max() - t.min() < 4.5:
        return best
    for v0 in np.quantile(t, [0.3, 0.4, 0.5, 0.6, 0.7]):
        B = np.c_[np.ones_like(t), -np.maximum(0, v0 - t), -np.maximum(0, t - v0)]
        c = np.linalg.lstsq(B, h, rcond=None)[0]
        rms = float(np.sqrt(np.mean(np.clip(h - B @ c, -3, 3) ** 2)))
        if 0.12 < c[1] < 0.95 and 0.12 < c[2] < 0.95 and rms < 0.62 * best_rms:
            ridge = (ox + across[0] * v0, oz + across[1] * v0)
            best, best_rms = Roof(float(c[0]), origin=(float(ridge[0]), float(ridge[1])),
                                  across=(float(across[0]), float(across[1])), s1=float(c[1]), s2=float(c[2])), rms
    return best


def sample_roof(world, b_delta, poly, res, floor0):
    X, Z, mask = raster(poly, res)
    if mask.sum() < 3:
        return None
    h = np.where(mask, world.surface(X, Z) + b_delta, 0.0)
    core = mask & (distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1] * res >= 0.8)
    if core.sum() < 4:
        core = mask
    _, (ii, jj) = distance_transform_edt(~core, return_indices=True)
    h = median_filter(h[ii, jj], size=5 if res < 0.8 else 3)
    return X, Z, mask, h


def partition(footprint, X, Z, mask, h, floor0, res):
    """Split a footprint into terrace polygons following the steps of the measured roof."""
    labels = merge_small(segment(h, mask, res), h, res)
    regions = []
    for i in np.unique(labels[labels >= 0]):
        m = labels == i
        roof = fit_roof(X[m], Z[m], h[m], floor0)
        regions.append((m, roof, int(m.sum())))
    base = max(range(len(regions)), key=lambda k: regions[k][2])
    order = sorted((k for k in range(len(regions)) if k != base), key=lambda k: -float(np.median(regions[k][1].y(X[regions[k][0]], Z[regions[k][0]]))))
    remaining, out = footprint, []
    for k in order:
        m, roof, _ = regions[k]
        shape = largest(pixel_polygon(X, Z, m, res).simplify(res * 1.7))
        if shape is None or shape.area < 4:
            continue
        shape = orthogonalise(shape, footprint).buffer(res * 1.3, join_style="mitre", mitre_limit=2.0)
        piece = snap(shape.intersection(remaining))
        for p in parts(piece):
            out.append([p, roof])
        remaining = snap(remaining.difference(piece))
    out += [[p, regions[base][1]] for p in parts(remaining)]
    return out


def same_surface(a, b, line):
    pts = shapely.get_coordinates(line.segmentize(1.0))
    return np.median(np.abs(a.y(pts[:, 0], pts[:, 1]) - b.y(pts[:, 0], pts[:, 1]))) < 0.8


def longest_neighbour(piece, items, skip):
    grown = piece.buffer(0.06, join_style="mitre")
    scores = [(grown.intersection(q[0]).area, k) for k, q in enumerate(items) if k != skip]
    best = max(scores, default=(0, None))
    return best[1] if best[0] > 0.02 else None


def tidy(items):
    """Merge equal neighbouring surfaces, then hand every sliver or spur to the terrace it leans on."""
    merged = True
    while merged:
        merged = False
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                shared = items[i][0].boundary.intersection(items[j][0].buffer(0.05))
                if shared.length > 0.8 and same_surface(items[i][1], items[j][1], shared):
                    keep = items[i] if items[i][0].area >= items[j][0].area else items[j]
                    union = largest(snap(shapely.union_all([items[i][0].buffer(0.03, join_style="mitre"), items[j][0].buffer(0.03, join_style="mitre")]).buffer(-0.03, join_style="mitre")))
                    if union is None:
                        continue
                    items[i] = [union, keep[1]]
                    del items[j]
                    merged = True
                    break
            if merged:
                break
    spurs = []
    for k, (poly, roof) in enumerate(items):
        opened = poly.buffer(-0.6, join_style="mitre").buffer(0.6, join_style="mitre").intersection(poly)
        keep = largest(snap(opened))
        if keep is None or keep.area < 9:
            continue
        spurs += parts(snap(poly.difference(keep)))
        items[k] = [keep, roof]
    items += [[p, None] for p in spurs if p.area > 0.05]
    k = 0
    while k < len(items):
        poly, roof = items[k]
        sliver = roof is None or poly.area < 10 or poly.buffer(-0.75).is_empty
        if sliver and len(items) > 1:
            host = longest_neighbour(poly, items, k)
            if host is not None and items[host][1] is not None:
                union = largest(snap(shapely.union_all([items[host][0].buffer(0.03, join_style="mitre"), poly.buffer(0.03, join_style="mitre")]).buffer(-0.03, join_style="mitre")))
                if union is not None:
                    items[host][0] = union
                    del items[k]
                    continue
            if roof is None or poly.area < 1.5:
                del items[k]
                continue
        k += 1
    return [i for i in items if i[1] is not None]


def conform(items):
    """Simplify all terraces of one building together so that shared borders stay shared."""
    polys = [p for p, _ in items]
    if len(polys) > 1:
        polys = list(shapely.coverage_simplify(polys, 0.3))
    return [Terrace(largest(snap(p)), r) for p, (_, r) in zip(polys, items) if largest(snap(p)) is not None]


def ground_along(world, poly):
    pts = shapely.get_coordinates(poly.exterior.segmentize(1.0))
    g = world.ground(pts[:, 0], pts[:, 1])
    return float(np.percentile(g, 18)), float(g.min())


def build_one(world, record, poly):
    res = 0.5 if in_village_box(*poly.centroid.coords[0]) else 1.0
    floor0, gmin = ground_along(world, poly)
    sampled = sample_roof(world, record["delta"], poly, res, floor0)
    if sampled is None:
        return None
    X, Z, mask, h = sampled
    height = float(np.median(h[mask])) - floor0
    if height < 0.6 and (record["height"] or 0) < 4:
        return None
    if poly.area < 40 or height < 3.2 or len(h[mask]) < 30:
        low = Roof(floor0 + STOREY * max(1, round(height / STOREY)) + PARAPET)
        terraces = [Terrace(poly, low)]
    else:
        items = partition(poly, X, Z, mask, h, floor0, res)
        terraces = conform(tidy(items))
    if not terraces:
        return None
    return Building(record["id"], poly, floor0, gmin, height, terraces)


def build_all(world: World, only=None):
    """Clean footprints, remove overlaps (tall buildings win) and model every building."""
    cleaned = []
    for record in world.buildings:
        if only is not None and record["id"] not in only:
            continue
        poly = clean(record["footprint"])
        if poly is None or poly.area < 7 or np.abs(poly.centroid.coords[0]).max() > HALF - 12:
            continue
        cleaned.append((record, poly))
    cleaned.sort(key=lambda rp: -(rp[0]["height"] or 0))
    out = []
    tree_polys = [p for _, p in cleaned]
    tree = shapely.STRtree(tree_polys)
    placed = {}
    for k, (record, poly) in enumerate(cleaned):
        over = [placed[j] for j in tree.query(poly) if j in placed and placed[j].intersection(poly).area > 0.05]
        if over:
            cut = largest(snap(poly.difference(shapely.union_all(over))))
            if cut is None or cut.area < 9:
                continue
            poly = cut
        placed[k] = poly
        b = build_one(world, record, poly)
        if b is not None:
            out.append(b)
    out.sort(key=lambda b: b.id)
    dist = world.line_distance(np.array([b.centre[0] for b in out]), np.array([b.centre[1] for b in out]))
    for b, d in zip(out, dist):
        b.line_dist = float(d)
    return out


def shape_numbers(b):
    ring = b.poly.exterior
    compact = 4 * np.pi * b.poly.area / ring.length**2
    _, elong = main_axis(b.poly)
    return compact, elong

