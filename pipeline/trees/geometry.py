"""Card, tube and atlas-coordinate primitives for the tree builder. Y is up."""

import math

import numpy as np

from layout import ATLAS, BARK_COLUMNS, TILES

UP = np.array((0.0, 1.0, 0.0))


def normalize(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def tile_uv(name, s, t, inset=7):
    """s runs across the tile, t from its bottom edge to its top edge."""
    (x, y, w, h), _ = TILES[name]
    s, t = np.clip(s, 0, 1), np.clip(t, 0, 1)
    return np.stack([(x + inset + s * (w - 2 * inset)) / ATLAS, (y + inset + (1 - t) * (h - 2 * inset)) / ATLAS], -1)


def bark_uv(column, s, t):
    (x, y, _, h), _ = TILES["bark"]
    x0, x1 = BARK_COLUMNS[column]
    inset = 8 if column == "snow" else 2
    return np.stack([(x + x0 + inset + s * (x1 - x0 - 2 * inset)) / ATLAS, (y + 3 + (1 - t) * (h - 6)) / ATLAS], -1)


def axis_angle(axis, angle):
    axis = normalize(axis)
    x, y, z = axis
    k = np.array(((0, -z, y), (z, 0, -x), (-y, x, 0)))
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * k @ k


class Geo:
    def __init__(self, shade):
        self.shade = shade
        self.pos, self.nrm, self.uv, self.col, self.tri = [], [], [], [], []
        self.count = 0

    def grid(self, points, uv, phase, weight, snow, face=None, ao=1.0, smooth=False):
        """Add a (rows, cols, 3) sheet. `face` is the direction its front (snowy) side points."""
        rows, cols = points.shape[:2]
        du = np.gradient(points, axis=1)
        dv = np.gradient(points, axis=0)
        normal = normalize(np.cross(du, dv))
        flip = face is not None and (normal * face).sum() < 0
        if flip:
            normal = -normal
        flat = points.reshape(-1, 3)
        vnormal, occlusion = self.shade(flat, normal.reshape(-1, 3), smooth)
        colour = np.empty((rows * cols, 4))
        colour[:, 0] = occlusion * ao
        colour[:, 1] = np.broadcast_to(snow, (rows, cols)).ravel()
        colour[:, 2] = phase
        colour[:, 3] = np.broadcast_to(weight, (rows, cols)).ravel()
        i = np.arange(rows * cols).reshape(rows, cols)
        a, b, c, d = i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]
        tri = np.concatenate([np.stack([a, b, c], -1), np.stack([a, c, d], -1)]).reshape(-1, 3)
        if flip:
            tri = tri[:, ::-1]
        self.pos.append(flat)
        self.nrm.append(vnormal)
        self.uv.append(uv.reshape(-1, 2))
        self.col.append(np.clip(colour, 0, 1))
        self.tri.append(tri + self.count)
        self.count += rows * cols

    def tube(self, path, radius, sides, column, phase=0.0, weight=0.0, snow=0.0, ao=1.0, wraps=1, v_scale=1.6):
        """Bark tube. Each path segment restarts the tile, mirrored every other time, so it never stretches."""
        path = np.asarray(path, float)
        tangent = normalize(np.gradient(path, axis=0))
        ref = np.array((1.0, 0, 0)) if abs(tangent[:, 1].mean()) > 0.7 else UP
        side = normalize(np.cross(tangent, ref))
        over = np.cross(side, tangent)
        radius = np.broadcast_to(radius, (len(path),))
        weight = np.broadcast_to(weight, (len(path),))
        snow = np.broadcast_to(snow, (len(path),))
        per = max(1, sides // wraps)
        length = np.linalg.norm(np.diff(path, axis=0), axis=1)
        for w in range(wraps):
            a = 2 * math.pi * (w * per + np.arange(per + 1)) / (per * wraps)
            ring = path[:, None] + radius[:, None, None] * (
                side[:, None] * np.cos(a)[None, :, None] + over[:, None] * np.sin(a)[None, :, None])
            for k in range(len(path) - 1):
                t = min(1.0, length[k] / v_scale)
                tt = np.array((0.0, t)) if k % 2 == 0 else np.array((t, 0.0))
                s, v = np.meshgrid(np.linspace(0, 1, per + 1), tt)
                self.grid(ring[k:k + 2], bark_uv(column, s, v), phase, weight[k:k + 2, None], snow[k:k + 2, None],
                          face=ring[k:k + 2] - path[k:k + 2, None], ao=ao, smooth=True)

    def join(self, other, offset):
        self.pos += [p + offset for p in other.pos]
        self.nrm += other.nrm
        self.uv += other.uv
        self.col += other.col
        self.tri += [t + self.count for t in other.tri]
        self.count += other.count

    def arrays(self):
        pos, nrm, uv, col, tri = (np.concatenate(a) for a in (self.pos, self.nrm, self.uv, self.col, self.tri))
        return weld(pos, nrm, uv, col, tri)


def weld(pos, nrm, uv, col, tri):
    key = np.round(np.hstack([pos * 2000, nrm * 127, uv * ATLAS * 4, col * 255])).astype(np.int64)
    _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    tri = inverse.ravel()[tri]
    tri = tri[(tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 2] != tri[:, 0])]
    return pos[first], nrm[first], uv[first], col[first], tri
