"""Who touches whom: split every terrace outline into faces, bays and edges with a known neighbour."""
from dataclasses import dataclass

import numpy as np
import shapely

from common import BAY, STOREY
from footprints import rings

MANSARD_RISE = 2 * STOREY
BURY = 3.0


class Solids:
    """Point queries against every terrace of the village."""

    def __init__(self, buildings):
        self.items = [(b, t) for b in buildings for t in b.terraces]
        self.tree = shapely.STRtree([t.poly for _, t in self.items])

    def at(self, xz, exclude=None):
        """For each point: top altitude and (building, terrace) of the highest solid over it, or -inf, None."""
        xz = np.atleast_2d(xz)
        tops = np.full(len(xz), -np.inf)
        owner = [None] * len(xz)
        hits = self.tree.query(shapely.points(xz), predicate="intersects")
        for k, j in zip(*hits):
            b, t = self.items[j]
            if t is exclude:
                continue
            y = float(t.roof.y(*xz[k]))
            if y > tops[k]:
                tops[k], owner[k] = y, (b, t)
        return tops, owner


@dataclass
class Edge:
    a: np.ndarray
    b: np.ndarray
    n: np.ndarray
    u: float
    bottom_a: float
    bottom_b: float
    top_a: float
    top_b: float
    exterior: bool
    free: bool
    column: int = -1
    mansard: bool = False

    @property
    def walled(self):
        return max(self.top_a - self.bottom_a, self.top_b - self.bottom_b) > 0.12


@dataclass
class Face:
    a: np.ndarray
    b: np.ndarray
    n: np.ndarray
    length: float
    bays: int
    u: float
    edges: list
    concave_a: bool
    concave_b: bool
    index: int = 0
    main: bool = False

    @property
    def dir(self):
        return (self.b - self.a) / self.length

    @property
    def yaw(self):
        return float(np.arctan2(self.n[0], self.n[1]))

    def at(self, s):
        return self.a + self.dir * s


def straight_runs(ring, limit=np.radians(5)):
    d = np.roll(ring, -1, axis=0) - ring
    angle = np.arctan2(d[:, 1], d[:, 0])
    turn = (angle - np.roll(angle, 1) + np.pi) % (2 * np.pi) - np.pi
    corners = [i for i in range(len(ring)) if abs(turn[i]) > limit] or [0]
    runs = []
    for k, i in enumerate(corners):
        j = corners[(k + 1) % len(corners)]
        runs.append((ring[i], ring[j], turn[i] < -0.5, turn[j] < -0.5))
    return runs


def split_points(face_a, face_b, extra, length):
    d = (face_b - face_a) / length
    s = (extra - face_a) @ d
    off = np.abs((extra - face_a) @ np.array([d[1], -d[0]]))
    return s[(off < 0.05) & (s > 0.05) & (s < length - 0.05)]


def build_faces(building, terrace, solids, vertices):
    faces, u = [], 0.0
    for ring in rings(terrace.poly):
        for a, b, concave_a, concave_b in straight_runs(ring):
            length = float(np.linalg.norm(b - a))
            if length < 0.05:
                continue
            d = (b - a) / length
            n = np.array([d[1], -d[0]])
            bays = int(max(1, round(length / BAY))) if length >= 2.1 else 0
            face = Face(a, b, n, length, bays, u, [], bool(concave_a), bool(concave_b), len(faces))
            cuts = {0.0, length}
            cuts.update(length * k / bays for k in range(1, bays))
            cuts.update(float(s) for s in split_points(a, b, vertices, length))
            probes = np.arange(0.15, length, 0.3)
            if len(probes):
                _, owner = solids.at(a + probes[:, None] * d + n * 0.12, exclude=terrace)
                cuts.update(float(probes[k] - 0.15) for k in range(1, len(probes)) if (owner[k] or (0, 0))[1] is not (owner[k - 1] or (0, 0))[1])
            roof = terrace.roof
            if roof.gabled:
                t = lambda p: (p - np.array(roof.origin)) @ np.array(roof.across)
                if t(a) * t(b) < 0:
                    cuts.add(float(length * t(a) / (t(a) - t(b))))
            cuts = sorted(cuts)
            cuts = [c for i, c in enumerate(cuts) if i == 0 or c - cuts[i - 1] > 0.04]
            cuts[-1] = length
            for s0, s1 in zip(cuts, cuts[1:]):
                p, q, mid = a + d * s0, a + d * s1, a + d * (s0 + s1) / 2
                top_p, top_q = float(roof.y(*p)), float(roof.y(*q))
                _, owner = solids.at(mid + n * 0.12, exclude=terrace)
                if owner[0] is None:
                    low_p = low_q = building.gmin - BURY
                    exterior, free = True, True
                else:
                    other = owner[0][1].roof
                    low_p, low_q = float(other.y(*p)), float(other.y(*q))
                    exterior = False
                    free = (top_p + top_q) / 2 - (low_p + low_q) / 2 > 0.35
                column = min(bays - 1, int((s0 + s1) / 2 / length * bays)) if bays else -1
                edge = Edge(p, q, n, u + s0, min(low_p, top_p), min(low_q, top_q), top_p, top_q, exterior, free, column)
                edge.mansard = terrace.inset > 0 and free and max(low_p, low_q) < min(top_p, top_q) - MANSARD_RISE + 1.0
                face.edges.append(edge)
            faces.append(face)
            u += length
    return faces


def mark_main_faces(building, faces):
    """Faces that look across the long side of the building carry the balconies; ends stay calm."""
    from footprints import main_axis

    axis, elongation = main_axis(building.poly)
    for face in faces:
        along = abs(face.dir @ axis)
        face.main = face.length >= 2.4 and (elongation < 1.45 or along > 0.72)


def analyse(buildings):
    solids = Solids(buildings)
    out = {}
    for b in buildings:
        vertices = np.concatenate([r for t in b.terraces for r in rings(t.poly)])
        per_terrace = []
        for t in b.terraces:
            faces = build_faces(b, t, solids, vertices)
            mark_main_faces(b, faces)
            per_terrace.append(faces)
        out[b.id] = per_terrace
    return solids, out
