"""Polygon hygiene: clean BD TOPO footprints, ring utilities and architectural regularisation."""
import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.polygon import orient


def parts(geom):
    """All non-empty polygons of any shapely geometry."""
    if geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    return [p for g in getattr(geom, "geoms", []) for p in parts(g)]


def largest(geom):
    found = parts(geom)
    return max(found, key=lambda p: p.area) if found else None


def rings(poly):
    """Exterior CCW then holes CW, each as an open (n, 2) array, so (dz, -dx) points out of the solid."""
    poly = orient(poly, 1.0)
    return [np.array(r.coords)[:-1] for r in [poly.exterior, *poly.interiors]]


def drop_redundant(ring, min_edge=0.9, min_turn=6.0):
    pts = [p for p in ring]
    changed = True
    while changed and len(pts) > 4:
        changed = False
        for i in range(len(pts)):
            a, b, c = pts[i - 1], pts[i], pts[(i + 1) % len(pts)]
            u, v = b - a, c - b
            lv = np.linalg.norm(v)
            turn = np.degrees(abs(np.arctan2(u[0] * v[1] - u[1] * v[0], u @ v)))
            if turn < min_turn or turn > 165 or lv < min_edge and turn < 100:
                del pts[i]
                changed = True
                break
    return np.array(pts)


def clean(coords, tolerance=0.4):
    poly = Polygon(coords)
    if not poly.is_valid:
        poly = largest(shapely.make_valid(poly))
    poly = largest(poly.simplify(tolerance))
    if poly is None:
        return None
    ring = drop_redundant(np.array(orient(poly, 1.0).exterior.coords)[:-1])
    out = largest(shapely.make_valid(Polygon(ring)))
    if out is None or out.area < 0.8 * poly.area:
        return orient(poly, 1.0)
    return orient(out, 1.0)


def snap(geom, grid=0.02):
    return shapely.set_precision(geom, grid)


def edge_directions(ring):
    d = np.roll(ring, -1, axis=0) - ring
    return np.arctan2(d[:, 1], d[:, 0])


def main_axis(poly):
    """Unit vector of the long side of the minimum rotated rectangle, and its length / width."""
    box = np.array(poly.minimum_rotated_rectangle.exterior.coords)[:-1]
    a, b = box[1] - box[0], box[2] - box[1]
    la, lb = np.linalg.norm(a), np.linalg.norm(b)
    long, lo, sh = (a, la, lb) if la >= lb else (b, lb, la)
    return long / max(lo, 1e-9), lo / max(sh, 1e-9)


def orthogonalise(region, reference):
    """Turn each edge of a raster-derived region parallel or square to the nearest wall of the footprint."""
    ring = np.array(orient(region, 1.0).exterior.coords)[:-1]
    ref = rings(reference)[0]
    ref_angle = edge_directions(ref)
    ref_edges = [LineString([ref[i], ref[(i + 1) % len(ref)]]) for i in range(len(ref))]
    lines = []
    for i in range(len(ring)):
        a, b = ring[i], ring[(i + 1) % len(ring)]
        mid = (a + b) / 2
        angle = np.arctan2(*(b - a)[::-1])
        nearest = min(range(len(ref_edges)), key=lambda k: ref_edges[k].distance(Point(mid)))
        step = np.round((angle - ref_angle[nearest]) / (np.pi / 2))
        snapped = ref_angle[nearest] + step * np.pi / 2
        lines.append((mid, np.array([np.cos(snapped), np.sin(snapped)]), a, b))
    pts = []
    for i, (p, d, a, _) in enumerate(lines):
        q, e, _, _ = lines[i - 1]
        cross = e[0] * d[1] - e[1] * d[0]
        if abs(cross) > 0.25:
            t = ((p - q)[0] * d[1] - (p - q)[1] * d[0]) / cross
            hit = q + e * t
            if np.linalg.norm(hit - a) < 4.0:
                pts.append(hit)
                continue
        pts.append(q + e * ((a - q) @ e))
        pts.append(p + d * ((a - p) @ d))
    if len(pts) < 3:
        return region
    out = largest(shapely.make_valid(Polygon(pts)))
    if out is None or not 0.7 < out.area / region.area < 1.35:
        return region
    return out


def densify(ring, spacing):
    """Points along a closed ring with every original vertex kept; also returns the source edge per point."""
    pts, edge = [], []
    for i in range(len(ring)):
        a, b = ring[i], ring[(i + 1) % len(ring)]
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / spacing)))
        for k in range(n):
            pts.append(a + (b - a) * k / n)
            edge.append(i)
    return np.array(pts), np.array(edge)
