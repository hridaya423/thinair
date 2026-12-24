"""Grow the litter meshes: python build.py <out_glb>. Stems are ribbons that the shader turns to the camera."""

import json
import math
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "trees"))
from geometry import normalize, smoothstep  # noqa: E402
from glb import FLOAT, UBYTE, USHORT, Buffer  # noqa: E402

UP = np.array((0.0, 1.0, 0.0))


def sphere(level):
    p = (1 + math.sqrt(5)) / 2
    v = [(-1, p, 0), (1, p, 0), (-1, -p, 0), (1, -p, 0), (0, -1, p), (0, 1, p), (0, -1, -p), (0, 1, -p), (p, 0, -1), (p, 0, 1), (-p, 0, -1), (-p, 0, 1)]
    v = [np.array(a) / math.hypot(1, p) for a in v]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
         (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    for _ in range(level):
        seen, out = {}, []

        def half(a, b):
            k = (min(a, b), max(a, b))
            if k not in seen:
                seen[k] = len(v)
                v.append((v[a] + v[b]) / np.linalg.norm(v[a] + v[b]))
            return seen[k]
        for a, b, c in f:
            ab, bc, ca = half(a, b), half(b, c), half(c, a)
            out += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        f = out
    return np.array(v), np.array(f)


SPHERES = [sphere(i) for i in range(4)]


class Clod:
    """A lump of snow: broken faces that meet in edges on one side, worn round on the other."""

    def __init__(self, rng, worn=0.45):
        n = int(rng.integers(9, 15))
        self.normals = normalize(rng.normal(size=(n, 3)))
        self.offsets = rng.uniform(0.45, 1.0, n)
        self.soft = normalize(rng.normal(size=3))
        self.worn = worn
        self.waves = rng.normal(0, 1, (12, 3)) * np.linspace(2, 15, 12)[:, None]
        self.phases = rng.uniform(0, 6.3, 12)
        self.squash = np.array((rng.uniform(0.85, 1.25), rng.uniform(0.6, 0.9), rng.uniform(0.75, 1.05)))

    def reach(self, d, sharp=1.0):
        plane = self.offsets / np.maximum(d @ self.normals.T, 0.12)
        smooth = smoothstep(1 - 2 * self.worn - 0.3, 1 - 2 * self.worn + 0.4, d @ self.soft)
        k = (26 - 20 * smooth) * sharp
        low = plane.min(1)
        r = low - np.log(np.exp(-(plane - low[:, None]) * k[:, None]).sum(1)) / k
        rough = (np.sin(d @ self.waves.T + self.phases) / np.linspace(2, 11, 12)).sum(1)
        return np.minimum(r, 1.25) * (1 + 0.13 * rough * (1 - 0.5 * smooth))

    def mesh(self, level):
        d, f = SPHERES[level]
        side = normalize(np.cross(d, np.where(np.abs(d[:, 1:2]) < 0.8, UP, (1.0, 0, 0))))
        over = np.cross(d, side)
        e, sharp = ((0.3, 0.2), (0.16, 0.45), (0.05, 1.0), (0.05, 1.0))[level]
        at = lambda q: normalize(q) * self.reach(normalize(q), sharp)[:, None] * (1.3, 1.12, 1, 1)[level] * self.squash
        normal = normalize(np.cross(at(d + side * e) - at(d - side * e), at(d + over * e) - at(d - over * e)))
        normal *= np.sign((normal * d).sum(1, keepdims=True))
        return at(d), normal, f


class Heap:
    def __init__(self):
        self.pos, self.nrm, self.col, self.tri, self.count = [], [], [], [], 0

    def add(self, pos, nrm, ao, tri):
        self.pos.append(pos)
        self.nrm.append(nrm)
        self.col.append(np.stack([ao, np.zeros_like(ao), np.zeros_like(ao), np.ones_like(ao)], 1))
        self.tri.append(tri + self.count)
        self.count += len(pos)

    def clod(self, clod, level, at, size, turn, sink):
        pos, nrm, tri = clod.mesh(level)
        c, s = math.cos(turn), math.sin(turn)
        spin = np.array(((c, 0, -s), (0, 1, 0), (s, 0, c)))
        pos, nrm = pos @ spin, nrm @ spin
        low = pos[:, 1].min()
        pos = pos * size + np.asarray(at) - UP * (low + sink * (pos[:, 1].max() - low)) * size
        rise = (pos[:, 1] - at[1]) / size
        ao = (0.5 + 0.5 * smoothstep(-0.1, 0.75, rise)) * (0.8 + 0.2 * nrm[:, 1])
        self.add(pos, nrm, ao, tri)

    def arrays(self):
        return tuple(np.concatenate(a) for a in (self.pos, self.nrm, self.col, self.tri))


def sizes(rng, count, lo, hi, power=2.4):
    a, b = lo ** (1 - power), hi ** (1 - power)
    return np.sort((a + rng.random(count) * (b - a)) ** (1 / (1 - power)))[::-1]


def level_of(size, lod):
    if lod == 0:
        return 2 if size > 0.1 else 1 if size > 0.045 else 0
    if lod == 1:
        return 1 if size > 0.12 else 0 if size > 0.045 else None
    return 0 if size > 0.09 else None


def berm(seed, lod):
    """Three metres of ploughed snow along x: a lumpy bank with clods in and beside it."""
    rng = np.random.default_rng(seed)
    waves = rng.normal(0, 1, (16, 2)) * np.linspace(1.5, 17, 16)[:, None]
    phases = rng.uniform(0, 6.3, 16)

    def bank(x, z):
        lump = (np.sin(np.stack([x, z], -1) @ waves.T + phases) / np.linspace(1.4, 6.5, 16)).sum(-1)
        shape = np.exp(-(np.abs(z + 0.1 * np.sin(x * 2.1 + phases[0])) / 0.5) ** 2.2)
        return (0.21 * shape * (1 + 0.4 * lump) + 0.03 * lump * shape) * (1 - 0.75 * smoothstep(1.15, 1.75, np.abs(x))) - 0.035 * smoothstep(0.6, 1.0, np.abs(z)) - 0.03 * smoothstep(1.5, 1.75, np.abs(x))

    out = Heap()
    nx, nz = ((44, 24), (20, 10), (9, 5))[lod]
    x, z = np.meshgrid(np.linspace(-1.75, 1.75, nx + 1), np.linspace(-1, 1, nz + 1), indexing="ij")
    e = 0.03
    nrm = normalize(np.stack([bank(x - e, z) - bank(x + e, z), np.full_like(x, 2 * e), bank(x, z - e) - bank(x, z + e)], -1))
    i = np.arange((nx + 1) * (nz + 1)).reshape(nx + 1, nz + 1)
    a, b, c, d = (q.ravel() for q in (i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]))
    out.add(np.stack([x, bank(x, z), z], -1).reshape(-1, 3), nrm.reshape(-1, 3), 0.72 + 0.28 * smoothstep(0.02, 0.2, bank(x, z)).ravel(),
            np.concatenate([np.stack([a, c, b], 1), np.stack([a, d, c], 1)]))
    for size in sizes(rng, 230, 0.02, 0.2, 1.75):
        clod = Clod(rng, rng.uniform(0.05, 0.6))
        px, pz, turn, sink = rng.uniform(-1.65, 1.65), rng.normal(0, 0.42 if rng.random() < 0.8 else 0.8), rng.uniform(0, 6.3), rng.uniform(0.1, 0.5)
        level = level_of(size, lod)
        if level is not None:
            out.clod(clod, level, (px, max(float(bank(np.array(px), np.array(pz))), 0), pz), size, turn, sink)
    return out.arrays()


def strewn(seed, lod):
    """Loose clods over about four metres, close together at one side."""
    rng = np.random.default_rng(seed)
    out = Heap()
    heart = rng.normal(0, 0.5, (4, 2))
    for size in sizes(rng, 95, 0.016, 0.17, 1.9):
        clod = Clod(rng, rng.uniform(0.05, 0.6))
        px, pz = heart[rng.integers(4)] + rng.normal(0, 0.75, 2)
        turn, sink = rng.uniform(0, 6.3), rng.uniform(0.1, 0.45)
        level = level_of(size, lod)
        if level is not None:
            out.clod(clod, level, (px, 0, pz), size, turn, sink)
    return out.arrays()


def single(seed, lod):
    rng = np.random.default_rng(seed)
    out = Heap()
    out.clod(Clod(rng, 0.35 + 0.1 * (seed % 3)), 3 - lod if lod else 3, (0, 0, 0), 1.0, 0, 0.25)
    if lod < 2:
        for _ in range(6):
            a, r = rng.uniform(0, 6.3), rng.uniform(1.0, 2.1)
            out.clod(Clod(rng), 1 - lod, (math.cos(a) * r, 0, math.sin(a) * r), rng.uniform(0.08, 0.22), a, 0.2)
    return out.arrays()


def rolled(seed, lod):
    """A ball at the end of the furrow that it rolled. The slope falls toward +x."""
    rng = np.random.default_rng(seed)
    out = Heap()
    out.clod(Clod(rng, 0.9), max(0, 2 - lod), (0, 0, 0), 0.16, 0, 0.12)
    if lod == 2:
        return out.arrays()
    rows, cols = (30, 9) if lod == 0 else (12, 5)
    t = np.linspace(0, 1, rows)[:, None] * np.ones((1, cols))
    z = np.linspace(-1, 1, cols)[None] * np.ones((rows, 1))
    lip = lambda t, z: 0.05 * np.exp(-((np.abs(z) - 0.6) / 0.18) ** 2) * smoothstep(1, 0.3, t) * (1 + 0.5 * np.sin(t * 37 + np.sign(z) * 2)) - 0.012 * smoothstep(0.8, 1, np.abs(z)) + 0.004
    wander = lambda t: 0.12 * np.sin(t * 5)
    e = 0.02
    nrm = normalize(np.stack([np.zeros_like(t), np.full_like(t, 2 * e * 0.2), lip(t, z - e) - lip(t, z + e)], -1))
    i = np.arange(rows * cols).reshape(rows, cols)
    a, b, c, d = (q.ravel() for q in (i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]))
    ao = 0.62 + 0.38 * smoothstep(0.1, 0.6, np.abs(z))
    out.add(np.stack([-t * 2.6, lip(t, z), z * 0.2 + wander(t)], -1).reshape(-1, 3), nrm.reshape(-1, 3), ao.ravel(),
            np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)]))
    return out.arrays()


class Stems:
    """Ribbons: centre in POSITION, direction in NORMAL, (radius, side) in TEXCOORD_0, COLOR_0 = tone, sway, root shade."""

    def __init__(self):
        self.pos, self.dir, self.uv, self.col, self.tri, self.count = [], [], [], [], [], 0

    def add(self, path, radius, tone, sway):
        path = np.asarray(path, float)
        n = len(path)
        d = normalize(np.gradient(path, axis=0))
        radius = np.broadcast_to(radius, (n,))
        both = lambda a: np.repeat(a, 2, 0)
        self.pos.append(both(path))
        self.dir.append(both(d))
        self.uv.append(np.stack([np.repeat(radius, 2), np.tile((0.0, 1.0), n)], 1))
        height = smoothstep(0, 0.25, path[:, 1])
        self.col.append(np.stack([np.full(2 * n, tone), np.repeat(np.broadcast_to(sway, (n,)), 2), np.repeat(height, 2), np.ones(2 * n)], 1))
        i = np.arange(n - 1) * 2 + self.count
        self.tri.append(np.concatenate([np.stack([i, i + 1, i + 3], 1), np.stack([i, i + 3, i + 2], 1)]))
        self.count += 2 * n

    def arrays(self):
        return tuple(np.concatenate(a) for a in (self.pos, self.dir, self.col, self.tri, self.uv))


def thinned(i, lod):
    return lod == 1 and i % 2 or lod == 2 and i % 3


def grow(rng, root, d, length, steps, curl, wild):
    path = [np.asarray(root, float)]
    d = normalize(np.asarray(d, float))
    for _ in range(steps):
        d = normalize(d + rng.normal(0, wild, 3) + UP * curl / steps)
        path.append(path[-1] + d * length / steps)
    return np.array(path)


def shrub(seed, lod, stems, spread, bushy):
    """Alder or willow without leaves, one metre high."""
    rng = np.random.default_rng(seed)
    out = Stems()
    thick, twigs = (1, 1.45, 2.6)[lod], 0
    skip = (1, 1, 2)[lod]
    lean = normalize(rng.normal(size=3) * (1, 0, 1)) * 0.25
    for _ in range(stems):
        a = rng.uniform(0, 6.3)
        out_dir = np.array((math.cos(a), 0, math.sin(a)))
        length = rng.uniform(0.55, 1.1)
        main = grow(rng, out_dir * rng.uniform(0, 0.07) - UP * 0.06, UP + out_dir * rng.uniform(0.15, spread) + lean, length, 8, 0.45, 0.11)
        tone = rng.uniform(0.2, 0.8)
        out.add(main[::skip], np.linspace(0.013, 0.0034, 9)[::skip] * thick * length, tone, np.linspace(0, 1, 9)[::skip] ** 2)
        for k in range(bushy):
            at = 2 + int(rng.integers(0, 6))
            head = normalize(main[at] - main[at - 1]) * 0.9 + normalize(rng.normal(size=3)) * 0.75
            side = grow(rng, main[at], head, length * rng.uniform(0.2, 0.5) * (1.15 - at / 9), 5, 0.5, 0.13)
            twigs += 1
            if not thinned(twigs, lod):
                out.add(side[::skip], np.linspace(0.0055, 0.002, 6)[::skip] * thick, tone + 0.15, np.linspace(at / 8, 1.1, 6)[::skip] ** 2)
            for j in (2, 3, 4):
                twig = grow(rng, side[j], normalize(side[j] - side[j - 1]) + normalize(rng.normal(size=3)) * 0.8, rng.uniform(0.05, 0.16), 2, 0.3, 0.1)
                if lod == 0:
                    out.add(twig, np.linspace(0.0028, 0.0013, 3), tone + 0.3, 1.0)
    return out.arrays()


def tuft(seed, lod, blades, tall, flop):
    """Dead alpine grass, flattened by the snow on one side."""
    rng = np.random.default_rng(seed)
    out = Stems()
    comb = normalize(rng.normal(size=3) * (1, 0, 1))
    for i in range(blades):
        a = rng.uniform(0, 6.3)
        out_dir = np.array((math.cos(a), 0, math.sin(a)))
        root = out_dir * rng.uniform(0, 0.09) - UP * 0.03
        length = rng.uniform(0.35, 1) * tall
        d = UP + out_dir * rng.uniform(0.1, 0.8) + comb * rng.uniform(0, flop)
        path = grow(rng, root, d, length, 5, -rng.uniform(0.4, 2.2) * flop, 0.07)
        path[:, 1] = np.maximum(path[:, 1], -0.03 + 0.05 * rng.random())
        if thinned(i, lod):
            continue
        skip = (1, 1, 5)[lod]
        out.add(path[::skip], (np.array((0.0022, 0.0024, 0.0021, 0.0017, 0.0012, 0.0005)) * (1, 1.6, 3.2)[lod])[::skip], rng.random(), np.linspace(0, 1, 6)[::skip] ** 2)
        if i % 7 == 0 and lod < 2:
            out.add([path[-1], path[-1] + normalize(path[-1] - path[-2]) * 0.05], (0.004, 0.001), 0.15, 1.0)
    return out.arrays()


def branch(seed, lod):
    """A dead larch branch that lies on the crust: knobbed side twigs in two rows."""
    rng = np.random.default_rng(seed)
    out = Stems()
    main = grow(rng, (-0.6, 0.035, 0), (1, 0.03, 0.1), 1.2, 10, 0, 0.09)
    main[:, 1] = 0.03 + 0.05 * np.abs(np.sin(np.linspace(0, 5, 11)))
    out.add(main, np.linspace(0.011, 0.003, 11), 0.3, 0.0)
    for i in range(26):
        at = int(rng.integers(1, 10))
        side = 1 if i % 2 else -1
        d = normalize(main[at + 1] - main[at]) * 0.6 + np.array((0, rng.uniform(-0.1, 0.55), side))
        path = grow(rng, main[at], d, rng.uniform(0.12, 0.45) * (1.1 - at / 14), 4, -0.3, 0.12)
        path[:, 1] = np.maximum(path[:, 1], 0.012)
        if thinned(i, lod):
            continue
        out.add(path, np.linspace(0.004, 0.0014, 5) * (1, 1.3, 2)[lod], 0.4, 0.0)
        if lod == 0:
            for j in (1, 2, 3):
                out.add([path[j], path[j] + rng.normal(0, 1, 3) * 0.008 + UP * 0.008], (0.004, 0.003), 0.2, 0.0)
    return out.arrays()


def melt(lod):
    n = (26, 14, 7)[lod]
    x, z = np.meshgrid(np.linspace(-1, 1, n + 1), np.linspace(-1, 1, n + 1), indexing="ij")
    i = np.arange((n + 1) ** 2).reshape(n + 1, n + 1)
    a, b, c, d = (q.ravel() for q in (i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]))
    pos = np.stack([x, np.zeros_like(x), z], -1).reshape(-1, 3)
    tri = np.concatenate([np.stack([a, c, b], 1), np.stack([a, d, c], 1)])
    return pos, np.tile(UP, (len(pos), 1)), np.ones((len(pos), 4)), tri


KINDS = {
    "shrub_alder": lambda lod: shrub(3, lod, 10, 0.8, 7), "shrub_willow": lambda lod: shrub(11, lod, 18, 0.45, 4),
    "shrub_sparse": lambda lod: shrub(23, lod, 5, 1.0, 5), "tuft_tall": lambda lod: tuft(5, lod, 46, 0.42, 0.55),
    "tuft_flat": lambda lod: tuft(9, lod, 60, 0.36, 1.25), "tuft_thin": lambda lod: tuft(14, lod, 16, 0.5, 0.4),
    "branch": lambda lod: branch(31, lod),
    "berm_a": lambda lod: berm(41, lod), "berm_b": lambda lod: berm(42, lod), "berm_c": lambda lod: berm(43, lod),
    "strewn_a": lambda lod: strewn(51, lod), "strewn_b": lambda lod: strewn(52, lod), "strewn_c": lambda lod: strewn(53, lod),
    "clod_a": lambda lod: single(60, lod), "clod_b": lambda lod: single(61, lod), "clod_c": lambda lod: single(62, lod),
    "rolled": lambda lod: rolled(71, lod), "melt": melt,
}


def main():
    buf, meshes = Buffer(), []
    for name, make in KINDS.items():
        note = []
        for lod in range(3):
            pos, nrm, col, tri, *uv = make(lod)
            note.append(len(tri))
            solid = tri.astype(np.uint16)
            assert len(pos) < 65536, name
            attributes = dict(
                POSITION=buf.accessor(pos.astype(np.float32), "VEC3", FLOAT, bounds=True),
                NORMAL=buf.accessor(nrm.astype(np.float32), "VEC3", FLOAT),
                COLOR_0=buf.accessor(np.round(np.clip(col, 0, 1) * 255).astype(np.uint8), "VEC4", UBYTE, normalized=True))
            if uv:
                attributes["TEXCOORD_0"] = buf.accessor(uv[0].astype(np.float32), "VEC2", FLOAT)
            index = buf.accessor(solid.reshape(-1), "SCALAR", USHORT, 34963)
            meshes.append(dict(name=f"{name}_lod{lod}", primitives=[dict(attributes=attributes, indices=index)]))
        print(name, note)
    root = dict(asset=dict(version="2.0", generator="whiteout pipeline/litter"), scene=0, scenes=[dict(nodes=list(range(len(meshes))))],
                nodes=[dict(name=m["name"], mesh=i) for i, m in enumerate(meshes)], meshes=meshes,
                accessors=buf.accessors, bufferViews=buf.views, buffers=[dict(byteLength=len(buf.data))])
    text = json.dumps(root, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    body = bytes(buf.data) + b"\0" * (-len(buf.data) % 4)
    Path(sys.argv[1]).write_bytes(struct.pack("<III", 0x46546C67, 2, 28 + len(text) + len(body)) + struct.pack("<II", len(text), 0x4E4F534A) + text
                                  + struct.pack("<II", len(body), 0x004E4942) + body)
    print(f"{Path(sys.argv[1]).stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
