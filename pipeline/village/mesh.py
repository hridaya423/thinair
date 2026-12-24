"""Triangle soup builder: per material lists of positions, normals, UVs and packed vertex colours."""
import numpy as np

MATERIALS = ["wall", "trim", "roofsnow", "roof"]


def level_grain(uvs):
    """Board textures run their grain along v; horizontal members need it along u."""
    return [(v, u) for u, v in uvs]


class Mesh:
    def __init__(self):
        self.parts = {m: {"pos": [], "nrm": [], "uv": [], "col": [], "uv1": [], "idx": [], "count": 0} for m in MATERIALS}

    def add(self, material, pos, nrm, uv, col, idx, uv1=None):
        part = self.parts[material]
        part["pos"].append(np.asarray(pos, np.float32))
        part["nrm"].append(np.asarray(nrm, np.float32))
        part["uv"].append(np.asarray(uv, np.float32))
        part["uv1"].append(np.tile(np.float32((9.0, 0.0)), (len(pos), 1)) if uv1 is None else np.asarray(uv1, np.float32))
        part["col"].append(np.clip(np.asarray(col, np.float32), 0, 1))
        part["idx"].append(np.asarray(idx, np.uint32) + part["count"])
        part["count"] += len(pos)

    def quad(self, material, pts, uvs, cols, facing, uv1=None):
        """pts in ring order. Winding is flipped as needed so the front face looks along `facing`."""
        p = np.asarray(pts, float)
        normal = np.cross(p[2] - p[0], p[3] - p[1])
        size = np.linalg.norm(normal)
        if size < 1e-6:
            return
        normal /= size
        idx = [0, 1, 2, 0, 2, 3]
        if normal @ np.asarray(facing, float) < 0:
            normal = -normal
            idx = [0, 2, 1, 0, 3, 2]
        keep = []
        for t in range(2):
            a, b, c = (p[i] for i in idx[3 * t : 3 * t + 3])
            if np.linalg.norm(np.cross(b - a, c - a)) > 1e-5:
                keep += idx[3 * t : 3 * t + 3]
        if keep:
            self.add(material, p, np.tile(normal, (4, 1)), uvs, cols, keep, uv1)

    def box(self, material, origin, u, v, w, size, col, skip=()):
        """Box with corner `origin` and edges u*size[0] (along), v*size[1] (up), w*size[2] (out)."""
        o = np.asarray(origin, float)
        a, b, c = np.asarray(u, float) * size[0], np.asarray(v, float) * size[1], np.asarray(w, float) * size[2]
        faces = {
            "front": ([o + c, o + a + c, o + a + b + c, o + b + c], w, (size[0], size[1])),
            "back": ([o, o + a, o + a + b, o + b], -np.asarray(w), (size[0], size[1])),
            "left": ([o, o + c, o + c + b, o + b], -np.asarray(u), (size[2], size[1])),
            "right": ([o + a, o + a + c, o + a + c + b, o + a + b], u, (size[2], size[1])),
            "top": ([o + b, o + a + b, o + a + b + c, o + b + c], v, (size[0], size[2])),
            "bottom": ([o, o + a, o + a + c, o + c], -np.asarray(v), (size[0], size[2])),
        }
        for name, (pts, facing, (du, dv)) in faces.items():
            if name not in skip:
                uvs = [(0, 0), (du, 0), (du, dv), (0, dv)]
                self.quad(material, pts, level_grain(uvs) if du > 2 * dv and dv < 0.35 else uvs, [col] * 4, facing)

    def arrays(self, material):
        part = self.parts[material]
        if not part["count"]:
            return None
        return {k: np.concatenate(part[k]) for k in ("pos", "nrm", "uv", "col", "uv1", "idx")}

    def extend(self, other):
        for m, part in other.parts.items():
            if not part["count"]:
                continue
            self.add(m, *[np.concatenate(part[k]) for k in ("pos", "nrm", "uv", "col", "idx", "uv1")])
