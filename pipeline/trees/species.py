"""The eleven trees. Each grows from one random stream, so all three LODs share the same branches."""

import math

import numpy as np

from geometry import UP, Geo, axis_angle, bark_uv, normalize, smoothstep, tile_uv

SPRUCES = {
    "spruce_a": dict(height=18.0, taper=0.82, radius=3.5, base=0.21, crown=0.9, branches=190, gaps=4, lean=0.1,
                     asym=0.25, snow=1.0, droop=0.30, seed=3, rough=0.2),
    "spruce_b": dict(height=14.0, taper=0.5, radius=1.85, base=0.17, crown=1.2, branches=176, gaps=4, lean=0.2,
                     asym=0.34, snow=0.9, droop=0.34, seed=8, rough=0.26),
    "spruce_c": dict(height=6.0, radius=1.4, base=0.09, crown=0.25, branches=130, gaps=2, lean=0.06,
                     asym=0.24, snow=1.0, droop=0.20, seed=21, rough=0.2),
    "spruce_d": dict(height=9.0, taper=0.85, radius=2.4, base=0.16, crown=0.4, branches=160, gaps=3, lean=0.3,
                     asym=0.5, snow=1.0, droop=0.24, seed=34, rough=0.26),
    "spruce_old": dict(height=19.0, radius=2.7, base=0.23, crown=4.8, branches=88, gaps=9, lean=0.35,
                       asym=0.55, snow=0.8, droop=0.42, seed=52, rough=0.42, taper=0.42, bow=1.5),
    "spruce_broken": dict(height=17.0, cut=11.2, radius=2.6, base=0.22, crown=1.1, branches=130, gaps=3, lean=0.15,
                          asym=0.3, snow=0.9, droop=0.36, seed=61, rough=0.28,
                          stems=(dict(at=8.6, out=1.15, azimuth=1.1, height=3.5, radius=1.0, base=0.07, crown=0.3,
                                      branches=36, gaps=1, asym=0.3, seed=62),)),
    "spruce_twin": dict(height=15.5, radius=2.5, base=0.2, crown=0.7, branches=140, gaps=3, lean=0.3,
                        asym=0.3, snow=0.95, droop=0.3, seed=71, rough=0.24, taper=0.6,
                        stems=(dict(at=5.4, out=2.1, azimuth=2.6, height=8.6, radius=1.5, base=0.12, crown=0.8,
                                    branches=60, gaps=1, asym=0.35, seed=72),)),
    "spruce_young": dict(height=4.6, radius=1.8, base=0.08, crown=0.12, branches=118, gaps=1, lean=0.08,
                         asym=0.2, snow=1.0, droop=0.16, seed=83, rough=0.16, taper=0.85),
}


def polar(azimuth):
    return np.array((math.cos(azimuth), 0.0, math.sin(azimuth)))


def rounded(rows):
    """-1 to 1, with rows drawn toward both ends."""
    t = np.linspace(-1, 1, rows)
    return 0.4 * t + 0.6 * np.sin(t * math.pi / 2)


class Spruce:
    def __init__(self, spec):
        self.__dict__.update(dict(taper=0.68, bow=0.0, out=0.0, azimuth=0.0, cut=None, stems=()), **spec)
        shared = {k: v for k, v in spec.items() if k in ("lean", "snow", "droop", "rough")}
        self.stems = [Spruce({**shared, **stem}) for stem in self.stems]
        self.end = self.cut or self.height
        rng = np.random.default_rng(self.seed)
        self.waves = np.random.default_rng(self.seed + 9).uniform(0, 2 * math.pi, 3)
        self.wind = rng.uniform(0, 2 * math.pi) if self.asym > 0.2 else 0.0
        self.holes = [(rng.uniform(self.crown, self.height * 0.8), rng.uniform(0, 2 * math.pi))
                      for _ in range(self.gaps)]
        self.branch_list = self.plan(rng)

    def crown_radius(self, y):
        t = np.clip((self.height - y) / (self.height - self.crown), 0, 1)
        foot = 0.8 + 0.2 * smoothstep(0.0, 0.18, 1 - t)
        return np.maximum(self.radius * t ** self.taper * foot, 0.24)

    def outline(self, y, azimuth):
        """Uneven growth: how far the crown swells or thins at this height and side."""
        a, b, c = self.waves
        swell = 0.6 * math.sin(y * 1.25 + a) + 0.5 * math.sin(y * 2.9 + azimuth + b) + 0.6 * math.sin(y * 0.5 - azimuth + c)
        return (1 + self.rough * swell) * (1 - self.asym * max(0.0, math.cos(azimuth - self.wind - math.pi)))

    def trunk_at(self, y):
        y = np.asarray(y, float)
        t = np.clip(y / self.height, 0, 1)[..., None]
        sway = self.lean * polar(0.0) * np.sin(t * math.pi * 1.3)
        nod = self.bow * (polar(self.wind + 0.6) * smoothstep(0.5, 1.05, t) - UP * 0.35 * smoothstep(0.7, 1.05, t))
        elbow = self.out * polar(self.azimuth) * (1 - np.exp(-np.clip(y, 0, None) * 1.6))[..., None]
        return sway + nod + elbow + UP * y[..., None]

    def trunk_radius(self, y):
        flare = 1 + 0.35 * np.clip(1 - y / 0.7, 0, 1) ** 2
        return (self.base * np.clip(1 - y / self.height, 0, 1) ** 0.85 + 0.018) * flare

    def shade(self, points, normal, smooth):
        """Normals bent out of the crown volume, and occlusion from depth inside it."""
        axis = self.trunk_at(np.clip(points[:, 1], 0, self.height))
        radial = (points - axis) * (1, 0, 1)
        dist = np.linalg.norm(radial, axis=1)
        out = radial / np.maximum(dist, 1e-3)[:, None]
        depth = np.clip(dist / self.crown_radius(points[:, 1]), 0, 1)
        if smooth is True:
            occlusion = np.where(points[:, 1] > self.crown, 0.3 + 0.3 * depth, 0.85)
            return normalize(out + normal * 0.25), occlusion
        tip = smoothstep(self.height - 2.2, self.height, points[:, 1])
        if smooth == "mound":
            open_sky = np.maximum(0.55 + 0.45 * smoothstep(0.15, 0.8, depth), 0.9 * tip)
            return normalize(normal + UP * 0.12), open_sky * (0.72 + 0.28 * normal[:, 1])
        above = normal * np.where(normal[:, 1:2] < -0.05, -1, 1)
        occlusion = 0.12 + 0.88 * smoothstep(0.15, 0.9, depth)
        occlusion *= 0.74 + 0.26 * np.clip(points[:, 1] / self.height * 1.6, 0, 1)
        if smooth == "pad":
            return normalize(above + out * 0.45), np.maximum(0.45 + 0.55 * occlusion, 0.9 * tip)
        bent = out * (0.3 + 0.7 * depth)[:, None] + UP * (0.34 + 0.5 * tip)[:, None] + above * 0.55
        return normalize(bent), np.maximum(occlusion, 0.85 * tip)

    def plan(self, rng):
        branches = []
        top = self.cut - 0.6 if self.cut else self.height - min(1.1, self.height * 0.09)
        golden = math.pi * (3 - math.sqrt(5))
        for i in range(self.branches):
            u = (i + rng.uniform(0.1, 0.9)) / self.branches
            y = self.crown + (top - self.crown) * u ** 0.8
            azimuth = i * golden + rng.normal(0, 0.28)
            length = float(self.crown_radius(y)) * rng.uniform(0.7, 1.2) * self.outline(y, azimuth)
            if self.holed(y, azimuth) or rng.random() < 0.035:
                length *= 0.3
            rel = (y - self.crown) / (self.height - self.crown)
            load = float(np.clip(self.snow * rng.uniform(0.6, 1.15), 0, 1))
            branches.append(dict(
                y=y, azimuth=azimuth, length=max(length, 0.22), rel=rel,
                rise=rng.normal(-0.3 + 0.95 * rel ** 1.6, 0.09),
                droop=self.droop * rng.uniform(0.7, 1.4) * (1.3 - 0.75 * rel),
                lift=rng.uniform(0.14, 0.3), bend=rng.normal(0, 0.09), roll=rng.normal(0, 0.25),
                card=str(rng.choice(("a", "b", "c"))), phase=rng.random(), seed=int(rng.integers(1 << 30)),
                snow=load if rng.random() > 0.14 else 0.0, tone=rng.uniform(0.75, 1.15)))
        return branches

    def holed(self, y, azimuth):
        return any(abs(y - hy) < self.height * 0.055 and math.cos(azimuth - ha) > 0.45 for hy, ha in self.holes)

    def spine(self, b, s):
        d = polar(b["azimuth"])
        side = np.cross(d, UP)
        s = np.asarray(s, float)[:, None]
        length = b["length"]
        reach = self.trunk_radius(b["y"]) * 0.6 + length * s * math.cos(b["rise"])
        drop = length * (s * math.sin(b["rise"]) - b["droop"] * s ** 2 + b["lift"] * s ** 4)
        return self.trunk_at(b["y"]) + d * reach + side * (length * b["bend"] * s ** 2) + UP * drop

    def bend_weight(self, b, s):
        return np.clip(s, 0, 1) ** 1.4 * min(1.0, 0.35 + 0.65 * b["length"] / self.radius)

    def strip(self, geo, b, spine, width, tile, weight, rng, ao=1.0, pad=False, kind="sprig_"):
        """One bent branchlet card: a row per spine point, edges drooping below the midrib."""
        rows = len(spine)
        d = normalize(np.gradient(spine, axis=0))
        side = normalize(np.cross(d, UP))
        up = normalize(np.cross(side, d))
        roll = b["roll"] + rng.normal(0, 0.25)
        side, up = side * math.cos(roll) + up * math.sin(roll), up * math.cos(roll) - side * math.sin(roll)
        c = np.array((-1.0, 0.0, 1.0))
        width = np.broadcast_to(width, (rows,))[:, None, None]
        fold = -0.2 * np.abs(c)
        if pad:
            fold = -0.25 * np.abs(c) + 0.13 * (1 - np.abs(c))
        points = spine[:, None] + side[:, None] * (c / 2)[None, :, None] * width + up[:, None] * fold[None, :, None] * width
        if pad:
            points += UP * (0.022 + 0.03 * b["snow"])
        t = np.linspace(0, 1, rows)[:, None] * np.ones((1, 3))
        uv = tile_uv(("pad_" if pad else kind) + tile, (c[None, :] + 1) / 2 * np.ones((rows, 1)), t)
        geo.grid(points, uv, b["phase"], np.broadcast_to(weight, (rows,))[:, None], b["snow"], face=UP,
                 ao=ao if pad else ao * b["tone"], smooth="pad" if pad else False)

    def along(self, geo, b, lo, hi, rows, width, rng, pad, ao=1.0):
        s = np.linspace(lo, hi, rows + 1)
        spine = self.spine(b, s)
        tile = b["card"]
        self.strip(geo, b, spine, width, tile, self.bend_weight(b, s), rng, ao)
        if pad and b["snow"] > 0:
            self.strip(geo, b, spine, width, tile, self.bend_weight(b, s), rng, 1.05, True)

    def frond(self, geo, b, at, turn, length, rng, pad):
        """A side branchlet leaving the branch at `at`, sagging with an upturned tip."""
        root = self.spine(b, [at])[0]
        d = self.spine(b, [at + 0.05])[0] - root
        d = normalize(axis_angle(UP, turn) @ normalize(d))
        t = np.linspace(0, 1, 3)
        sag = rng.uniform(0.12, 0.34)
        spine = root + d * (length * t)[:, None] - UP * (length * sag * (t ** 2 - 0.45 * t ** 4))[:, None]
        spine[:, 1] += rng.uniform(-0.05, 0.05)
        weight = self.bend_weight(b, at + t * length / b["length"] * 0.6)
        tile = str(rng.choice(("a", "b", "c")))
        self.strip(geo, b, spine, length * 0.58, tile, weight, rng)
        if pad and b["snow"] > 0:
            self.strip(geo, b, spine, length * 0.58, tile, weight, rng, 1.0, True)
        return spine

    def mound(self, geo, phase, spine, t, half, height, rng, across=7):
        """A clump of snow on the spine: rounded top, uneven rim that rolls under. The wind channel holds the rim distance."""
        rows = len(spine)
        d = normalize(np.gradient(spine, axis=0))
        side = normalize(np.cross(d, UP))
        body = np.sqrt(np.clip(1 - np.abs(t) ** 2.6, 0, 1)) * (1 - 0.18 * t)
        beat = rng.uniform(0, 6.3) + np.arange(rows) * rng.uniform(1.0, 1.5)
        lump = 1 + 0.3 * np.stack([np.sin(beat), np.sin(beat * 0.83 + 2)], 1) + rng.uniform(-0.1, 0.1, (rows, 2))
        rim = body[:, None] * half * 1.08 * lump
        crest = body ** 0.8 * height * (0.35 + 0.65 * lump.mean(1) ** 1.5)
        lean = half * 0.22 * body * rng.uniform(-1, 1, rows)
        a = np.linspace(-1.95, 1.95, across)
        x = np.sin(a) * np.where(a < 0, rim[:, :1], rim[:, 1:]) + lean[:, None] * np.cos(a)
        lift = crest[:, None] * np.sign(np.cos(a)) * np.abs(np.cos(a)) ** 0.8
        sag = -0.55 * np.abs(x) ** 1.5 * (1 + 0.6 * rng.uniform(-1, 1, (rows, 1)))
        points = spine[:, None] + side[:, None] * x[..., None] + UP * (lift + sag + 0.012)[..., None]
        run = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(spine, axis=0), axis=1))]) * 0.05 / half
        run += rng.uniform(0, max(0.0, 1 - run[-1]))
        uv = bark_uv("snow", (a[None] / 1.95 + 1) / 2 * np.ones((rows, 1)), run[:, None] * np.ones((1, across)))
        geo.grid(points, uv, phase, body[:, None] * np.clip(1.6 - 1.6 * np.abs(a[None]) / 1.95, 0, 1), 1 - np.clip(lift, 0, 0.3), face=UP, smooth="mound")

    def snowfall(self, geo, b, lo, hi, half, height, rng):
        """Clumps with gaps along the midrib, smaller toward the tip."""
        span = (hi - lo) * b["length"]
        clumps = max(1, round(span / rng.uniform(0.55, 0.95)))
        cuts = np.linspace(lo, hi, clumps + 1)
        cuts[1:-1] += rng.normal(0, 0.12 / clumps, clumps - 1)
        for k in range(clumps):
            if clumps > 1 and rng.random() < 0.1:
                continue
            gap = rng.uniform(-0.04, 0.05) / b["length"]
            t = rounded(max(5, round((cuts[k + 1] - cuts[k]) * b["length"] / 0.105) + 1))
            s = cuts[k] + gap + (cuts[k + 1] - cuts[k] - 2 * gap) * (t + 1) / 2
            thin = (1 - 0.5 * s.mean() ** 2) * rng.uniform(0.75, 1.2)
            self.mound(geo, b["phase"], self.spine(b, s), t, half * thin, height * thin, rng)

    def lobe(self, geo, phase, spine, length, height, rng):
        """The clump on a side branchlet."""
        ends = rounded(max(5, round(length / 0.13) + 1))
        t = (ends + 1) / 2 * rng.uniform(0.75, 0.97)
        fit = np.stack([(2 * t - 1) * (t - 1), 4 * t * (1 - t), t * (2 * t - 1)], 1)
        self.mound(geo, phase, fit @ spine, ends, length * rng.uniform(0.11, 0.17), height, rng, 6)

    def keel(self, geo, b, widen, rng):
        """Twigs hanging under the midrib, so a bough never reads as one sheet from below."""
        s = np.linspace(0.2, 0.98, 3)
        top = self.spine(b, s) - UP * 0.02
        side = np.cross(polar(b["azimuth"]), UP) * rng.choice((-1.0, 1.0))
        drop = min(0.7, b["length"] * 0.3) * (1 - 0.4 * s ** 3) * widen * rng.uniform(0.8, 1.25)
        points = np.stack([top - UP * drop[:, None] + side * (drop * 0.18)[:, None], top], 1)
        uv = tile_uv("hang", 1 - (s[:, None] * np.ones((1, 2))), np.ones((3, 1)) * (0.0, 1.0))
        weight = self.bend_weight(b, s)[:, None] * np.array((1.0, 0.8))
        geo.grid(points, uv, b["phase"], weight, 0.0, face=side + UP * 0.4, ao=0.8 * b["tone"])

    def curtain(self, geo, b, side_sign, widen, rng):
        s = np.linspace(0.15, 0.95, 3)
        spine = self.spine(b, s)
        side = np.cross(polar(b["azimuth"]), UP) * side_sign
        length = b["length"]
        drop = min(0.65, length * 0.34) * (1 - 0.4 * s ** 3) * rng.uniform(0.75, 1.25) * widen
        top = spine + side * min(0.3, length * 0.13) - UP * 0.05
        foot = top + side * (drop * rng.uniform(0.2, 0.55))[:, None] - UP * (drop * 0.92)[:, None]
        uv = tile_uv("hang", s[:, None] * np.ones((1, 2)), np.ones((3, 1)) * (0.0, 1.0))
        weight = self.bend_weight(b, s)[:, None] * np.array((1.0, 0.8))
        geo.grid(np.stack([foot, top], 1), uv, b["phase"], weight, 0.0, face=side + UP * 0.4, ao=0.9 * b["tone"])

    def tuft(self, geo, y, azimuth, size, tilt, phase, snow):
        """Inner foliage that hides the trunk and stops sight lines through the crown."""
        d = polar(azimuth)
        side = np.cross(d, UP)
        out = d * math.cos(tilt) - UP * math.sin(tilt)
        lift = normalize(UP * math.cos(tilt) * 0.8 + d * 0.3 + side * 0.55 * math.sin(azimuth * 7))
        t = np.array((0.0, 0.5, 1.0))
        spine = self.trunk_at(y) + out * (size * 1.1 * t)[:, None] - UP * (size * 0.18 * t ** 2)[:, None]
        across = normalize(np.cross(out, lift))
        c = np.array((-1.0, 1.0))
        points = spine[:, None] + across * (c * size * 0.5)[None, :, None]
        points += lift * np.array((-0.05, 0.12, -0.04))[:, None, None] * size
        uv = tile_uv("clump", 0.2 + 0.32 * (c[None, :] + 1) * np.ones((3, 1)), 0.06 + 0.66 * t[:, None] * np.ones((1, 2)))
        geo.grid(points, uv, phase, (t * 0.4)[:, None], snow * 0.7, face=UP, ao=0.9)

    def leader(self, geo, planes, rows, widen):
        if self.cut:
            stub = self.trunk_at(np.array((self.cut - 0.03, self.cut + 0.1, self.cut + 0.3)))
            geo.tube(stub + np.array(((0, 0, 0), (0.02, 0, 0.01), (0.07, 0, 0.03))), self.trunk_radius(self.cut) * np.array((0.95, 0.7, 0.08)), 5, "dead")
            return
        height = max(0.9, self.height * 0.13)
        base = self.height - height * 0.92
        for k in range(planes):
            side = polar(k * math.pi / planes + 0.4)
            normal = np.cross(side, UP)
            t = np.linspace(0, 1, rows + 1)
            c = np.array((-1.0, 0.0, 1.0))
            spine = self.trunk_at(base + height * t)
            half = float(self.crown_radius(base)) * 1.15 * widen
            points = spine[:, None] + side * (c * half)[None, :, None]
            points += normal * (0.18 * half * np.abs(c))[None, :, None]
            uv = tile_uv("top", (c[None, :] + 1) / 2 * np.ones((rows + 1, 1)), t[:, None] * np.ones((1, 3)))
            geo.grid(points, uv, 0.5, (t ** 2 * 0.35)[:, None], self.snow * 0.8, face=normal, ao=1.0)

    def trunk(self, geo, sides, segments, wraps):
        y = np.linspace(0, 1, segments + 1) ** 1.15 * (self.end - (0.0 if self.cut else 0.3))
        y[0] = -0.25
        lee = 0.45 * self.snow
        geo.tube(self.trunk_at(y), self.trunk_radius(y), sides, "live", wraps=wraps, snow=lee,
                 v_scale=self.height / segments * 1.3)

    def stubs(self, geo, count, sides):
        rng = np.random.default_rng(self.seed + 7)
        for _ in range(count):
            y = rng.uniform(0.35, max(0.8, self.crown + 0.9))
            d = polar(rng.uniform(0, 2 * math.pi))
            root = self.trunk_at(y) + d * self.trunk_radius(y) * 0.8
            ln = rng.uniform(0.15, 0.6) * min(1.0, self.height / 10)
            path = [root, root + d * ln * 0.55 - UP * ln * 0.12, root + d * ln - UP * ln * 0.38]
            geo.tube(path, np.array((0.018, 0.011, 0.004)), sides, "dead", ao=0.75)

    def build(self, lod, widen, solid=False):
        geo = Geo(self.shade)
        rng = np.random.default_rng(self.seed + 100)
        if lod == 0:
            self.lod0(geo, widen, rng, solid)
        elif lod == 1:
            self.lod1(geo, widen, rng)
        else:
            self.lod2(geo, widen, rng)
        for stem in self.stems:
            geo.join(stem.build(lod, widen, solid), self.trunk_at(stem.at))
        return geo

    def lod0(self, geo, widen, rng, solid):
        self.trunk(geo, 10, 12, 2)
        self.stubs(geo, 26, 3)
        for b in self.branch_list:
            local = np.random.default_rng(b["seed"])
            length = b["length"]
            heap = np.random.default_rng(b["seed"] + 1)
            loaded = solid and b["snow"] > 0
            half, height = min(0.25, 0.07 + 0.08 * length), min(0.15, 0.05 + 0.045 * length) * (0.5 + 0.5 * b["snow"])
            if length < 0.75:
                self.along(geo, b, 0.0, 1.08, 3, max(0.42, length * 0.95) * widen, local, not solid)
                if loaded:
                    self.snowfall(geo, b, 0.12, 0.95, half, height, heap)
                continue
            if loaded:
                self.snowfall(geo, b, 0.24, 1.0, half, height, heap)
            tip = max(0.0, 1 - 1.15 / length)
            self.along(geo, b, tip, 1.07, 3, min(0.75, length * 0.55) * widen, local, not solid)
            if tip > 0:
                self.along(geo, b, 0.04, min(0.75, tip + 0.3), 2, min(0.85, length * 0.4) * widen, local, not solid, 0.85)
            pairs = 1 if length < 1.5 else 2
            snowy = local.integers(2 * pairs, size=2)
            for k in range(pairs):
                at = 0.12 + 0.62 * (k + local.uniform(0.2, 0.8)) / pairs
                reach = float(np.clip(0.4 * length * (1 - 0.45 * at) + 0.32, 0.5, 1.35))
                for j, turn in enumerate((-1, 1)):
                    turned, long = turn * local.uniform(0.6, 1.05), reach * local.uniform(0.8, 1.15)
                    frond = self.frond(geo, b, at + 0.04 * j, turned, long, local, not solid and 2 * k + j in snowy)
                    if loaded and heap.random() < 0.8:
                        self.lobe(geo, b["phase"], frond, long, height * 0.8, heap)
            self.curtain(geo, b, 1 if b["phase"] < 0.5 else -1, widen, local)
            self.keel(geo, b, widen, local)
        self.tufts(geo, rng)
        self.leader(geo, 4, 4, 1.0)

    def tufts(self, geo, rng):
        for i, y in enumerate(np.arange(self.crown + 0.4, self.end - (1.1 if self.cut else 0.9), self.height / 28)):
            for k in range(4):
                self.tuft(geo, y, i * 2.4 + k * 1.57, float(self.crown_radius(y)) * 0.66,
                          rng.uniform(0.15, 0.6), rng.random(), 0.0)

    def lod1(self, geo, widen, rng):
        self.trunk(geo, 6, 7, 1)
        for b in self.branch_list:
            local = np.random.default_rng(b["seed"])
            if b["length"] < 0.75:
                self.along(geo, b, 0.0, 1.08, 2, max(0.42, b["length"] * 0.95) * widen, local, True)
                continue
            s = np.linspace(0.0, 1.1, 4)
            spine, weight = self.spine(b, s), self.bend_weight(b, s)
            self.strip(geo, b, spine, b["length"] * 0.95 * widen, "a" if b["phase"] < 0.5 else "b", weight, local, kind="fan_")
            if b["snow"] > 0:
                s = np.linspace(0.1, 1.05, 3)
                self.strip(geo, b, self.spine(b, s), min(0.8, b["length"] * 0.42) * widen, b["card"],
                           self.bend_weight(b, s), local, 1.05, True)
            self.curtain(geo, b, 1 if b["phase"] < 0.5 else -1, widen, local)
            self.keel(geo, b, widen, local)
        self.tufts(geo, rng)
        self.leader(geo, 3, 3, 1.0)

    def lod2(self, geo, widen, rng):
        """Drooping tiers of dense tufts: volume from every side, above included, for about 200 triangles."""
        self.trunk(geo, 4, 3, 1)
        self.tiers(geo, 4 if self.out else 9 if self.stems else 10, 4 if self.out else 5, widen, rng)
        self.leader(geo, 2, 1, 1.0)

    def tiers(self, geo, tiers, around, widen, rng):
        top = self.cut - 1 if self.cut else self.height * 0.93
        spacing = (top - self.crown) / tiers
        for i in range(tiers):
            y = self.crown + spacing * (i + 0.05)
            radius = max(float(self.crown_radius(y)), self.radius * 0.24)
            for k in range(around):
                azimuth = i * 2.4 + k * 2 * math.pi / around + rng.normal(0, 0.2)
                reach = radius * rng.uniform(0.9, 1.2) * self.outline(y, azimuth) * (0.6 if self.holed(y, azimuth) else 1.0)
                drop = max(spacing, self.height / 16) * rng.uniform(0.9, 1.3)
                d = polar(azimuth)
                t = np.array((0.0, 0.5, 1.0))
                spine = self.trunk_at(y) + d * (reach * t)[:, None] + UP * (drop * np.array((0.65, 0.22, -0.3)))[:, None]
                width = reach * np.array((0.45, 1.0, 0.95)) * widen
                c = np.array((-1.0, 1.0))
                points = spine[:, None] + np.cross(d, UP) * (width[:, None] * c * 0.5)[:, :, None]
                points[:, :, 1] += c[None, :] * width[:, None] * rng.uniform(-0.3, 0.3)
                uv = tile_uv("clump", 0.22 + 0.3 * (c[None, :] + 1) * np.ones((3, 1)),
                             0.14 + 0.56 * t[:, None] * np.ones((1, 2)))
                geo.grid(points, uv, rng.random(), (t ** 1.4)[:, None], self.snow * 0.5, face=UP, ao=rng.uniform(0.8, 1.1))


class Bare:
    """Snag and mountain maple: real limbs as tubes, fine twigs as cards, snow ridges on top."""

    def __init__(self, height, seed, twig, column, centre):
        self.height, self.seed, self.twig, self.column, self.centre = height, seed, twig, column, centre
        self.limbs, self.cards, self.trunk_path, self.trunk_radii = self.plan(np.random.default_rng(seed))

    def shade(self, points, normal, smooth):
        out = points - (0, self.height * self.centre, 0)
        out[:, 1] *= 0.6
        out = normalize(out)
        if smooth:
            return normalize(normal + out * 0.2), np.full(len(points), 0.85)
        above = normal * np.where(normal[:, 1:2] < -0.05, -1, 1)
        dist = np.linalg.norm(points[:, [0, 2]], axis=1)
        return normalize(out * 0.8 + UP * 0.3 + above * 0.4), 0.65 + 0.35 * smoothstep(0.3, 3.0, dist)

    def limb(self, limbs, rng, root, direction, length, radius, level, curl):
        steps = 6
        d = normalize(np.asarray(direction, float))
        path = [np.asarray(root, float)]
        for i in range(steps):
            d = normalize(d + rng.normal(0, 0.16, 3) + UP * curl * (i / steps))
            path.append(path[-1] + d * length / steps)
        path = np.array(path)
        limbs.append(dict(path=path, radius=radius * np.linspace(1, 0.35, steps + 1), level=level,
                          phase=rng.random(), twigs=sum(m["level"] == level for m in limbs)))
        return path

    def scatter_cards(self, cards, rng, path, count, size):
        for _ in range(count):
            k = rng.integers(len(path) // 2, len(path))
            d = normalize(path[k] - path[k - 1] + rng.normal(0, 0.35, 3))
            cards.append(dict(root=path[k] - d * 0.05, d=d, size=size * rng.uniform(0.7, 1.25),
                              roll=rng.uniform(-1.4, 1.4), phase=rng.random()))

    def card(self, geo, c, rows, cols, widen, planes):
        side = normalize(np.cross(c["d"], UP) + np.array((1e-3, 0, 0)))
        for p in range(planes):
            turned = axis_angle(c["d"], c["roll"] + p * math.pi / 2) @ side
            normal = normalize(np.cross(turned, c["d"]))
            t = np.linspace(0, 1, rows + 1)
            x = np.linspace(-1, 1, cols)
            spine = c["root"] + c["d"] * (c["size"] * t)[:, None]
            points = spine[:, None] + turned * (x * c["size"] * 0.5 * widen)[None, :, None]
            points += normal * (c["size"] * (0.12 * np.abs(x)[None, :] - 0.1 * t[:, None] ** 2))[:, :, None]
            uv = tile_uv(self.twig, (x[None, :] + 1) / 2 * np.ones((rows + 1, 1)), t[:, None] * np.ones((1, cols)))
            geo.grid(points, uv, c["phase"], (0.3 + 0.7 * t)[:, None], 0.8, face=UP)

    def ridge(self, geo, limb, sides, cover, rng):
        """Snow lying along the top of a limb."""
        path, radius = limb["path"], limb["radius"]
        keep = np.flatnonzero(np.abs(normalize(np.gradient(path, axis=0))[:, 1]) < 0.8)
        keep = keep[keep > 0]
        if len(keep) < 3 or rng.random() > cover:
            return
        run = slice(keep[0], keep[-1] + 1)
        r = radius[run] * rng.uniform(0.35, 1.15, len(path[run])) + 0.008
        r[0] = r[-1] = 0.004
        geo.tube(path[run] + UP * (radius[run] + r * 0.35)[:, None], r, sides, "snow", limb["phase"],
                 np.linspace(0, 0.5, len(r)), snow=1.0, ao=1.1)

    def build(self, lod, widen, solid=False):
        geo = Geo(self.shade)
        rng = np.random.default_rng(self.seed + 5)
        sides, stride, max_level, cover = self.detail[lod]
        snowy = self.snowy[lod]
        k = np.unique(np.append(np.arange(0, len(self.trunk_path), stride[0]), len(self.trunk_path) - 1))
        geo.tube(self.trunk_path[k], self.trunk_radii[k], sides[0], self.column, snow=0.0, wraps=1 + 2 * (lod == 0))
        far = [limb for i, limb in enumerate(self.limbs) if self.kept_far(i, limb)]
        for limb in far if lod == 2 else self.limbs:
            level = limb["level"]
            if level > max_level:
                continue
            path, radius = limb["path"], limb["radius"]
            j = np.unique(np.append(np.arange(0, len(path), stride[level]), len(path) - 1))
            thin = dict(limb, path=path[j], radius=radius[j] * (1 if lod < 2 else 1.3))
            geo.tube(thin["path"], thin["radius"], sides[level], self.column, limb["phase"],
                     np.linspace(0, 0.3 * level, len(j)))
            if level <= snowy:
                self.ridge(geo, thin, 4 if lod == 0 else 3, cover, rng)
        self.add_cards(geo, lod, widen)
        self.add_details(geo, lod)
        return geo


class Snag(Bare):
    snowy = (2, 1, 0)
    def kept_far(self, i, limb):
        return i % 2 == 0
    detail = (((9, 5, 3), (1, 1, 2), 2, 0.6), ((6, 3, 3), (4, 3, 6), 2, 0.6), ((5, 3, 3), (8, 6, 6), 1, 0.0))

    def __init__(self, height=9.0, seed=17, limbs=34, reach=1.9, taper=13.0, droop=0.0):
        self.count, self.reach, self.taper, self.droop = limbs, reach, taper, droop
        super().__init__(height=height, seed=seed, twig="dead", column="dead", centre=0.55)

    def plan(self, rng):
        y = np.linspace(-0.25, self.height - 0.3, 25)
        trunk = np.column_stack([0.12 * np.sin(y * 0.5), y, 0.07 * np.sin(y * 0.8 + 2)])
        radii = 0.2 * np.clip(1 - y / self.taper, 0, 1) * (1 + 0.4 * np.clip(1 - y / 0.7, 0, 1) ** 2)
        radii *= 1 + rng.normal(0, 0.05, len(y))
        limbs, cards = [], []
        for i in range(self.count):
            at = rng.integers(6, 24)
            az = i * 2.4 + rng.normal(0, 0.3)
            root = trunk[at] + polar(az) * radii[at] * 0.6
            length = rng.uniform(0.35, self.reach) * (1.2 - trunk[at, 1] / (self.taper + 1))
            path = self.limb(limbs, rng, root, polar(az) + UP * (rng.uniform(-0.5, 0.35) - self.droop), length,
                             0.018 + 0.022 * length / 2, 1, rng.uniform(-0.25, 0.3))
            for _ in range(rng.integers(1, 4)):
                k = rng.integers(2, 6)
                head = normalize(path[k] - path[k - 1]) + rng.normal(0, 0.8, 3)
                self.limb(limbs, rng, path[k], head, length * rng.uniform(0.2, 0.45), 0.012, 2, 0.1)
            if rng.random() < 0.7:
                self.scatter_cards(cards, rng, path, 2, 0.75)
        for k in range(7):
            az = k * 0.9 + rng.uniform(0, 0.5)
            root = trunk[-1] + polar(az) * radii[-1] * 0.55 - UP * 0.08
            self.limb(limbs, rng, root, UP + polar(az) * 0.15, rng.uniform(0.18, 0.7), radii[-1] * 0.45, 1, 0.1)
        return limbs, cards, trunk, radii

    def add_cards(self, geo, lod, widen):
        if lod == 2:
            for c in self.cards[::4]:
                self.card(geo, dict(c, size=c["size"] * 1.3), 1, 2, widen, 1)
            return
        for c in self.cards:
            self.card(geo, c, 3 if lod == 0 else 1, 3 if lod == 0 else 2, widen, 2 if lod == 0 else 1)

    def add_details(self, geo, lod):
        if lod < 2:
            top = self.trunk_path[-1]
            geo.tube([top - UP * 0.05, top + UP * 0.07, top + UP * 0.12],
                     np.array((self.trunk_radii[-1] * 1.05, self.trunk_radii[-1] * 0.7, 0.01)), 8 if lod == 0 else 4,
                     "snow", snow=1.0)


class Maple(Bare):
    snowy = (2, 2, 1)
    def kept_far(self, i, limb):
        return limb["level"] < 2 or limb["twigs"] % 2 == 0
    detail = (((16, 9, 6, 3), (1, 1, 1, 2), 3, 0.9), ((7, 5, 3, 3), (2, 2, 3, 6), 2, 1.0),
              ((4, 3, 3, 3), (6, 6, 6, 6), 2, 1.0))

    def __init__(self):
        super().__init__(height=11.0, seed=44, twig="maple", column="maple", centre=0.6)

    def plan(self, rng):
        y = np.linspace(-0.2, 3.1, 7)
        trunk = np.column_stack([0.05 * y, y, 0.02 * np.sin(y * 2)])
        radii = np.linspace(0.27, 0.2, len(y)) * (1 + 0.35 * np.clip(1 - y / 0.6, 0, 1) ** 2)
        limbs, cards = [], []
        for i, (az, tilt, length) in enumerate(((0.2, 0.55, 5.4), (2.0, 0.75, 4.8), (3.5, 0.45, 5.7),
                                                (5.0, 0.9, 4.2), (1.0, 0.12, 6.0))):
            root = trunk[-1] - UP * (0.8 if i == 3 else 0.35)
            main = self.limb(limbs, rng, root, polar(az) * tilt + UP * (1 - tilt * 0.45), length, 0.15, 1, 0.12)
            for j in range(6):
                k = 2 + j * 4 // 5
                head = normalize(main[k] - main[k - 1]) * 0.6 + polar(az + rng.normal(0, 1.4)) + UP * rng.uniform(0, 0.6)
                mid = self.limb(limbs, rng, main[k], head, length * rng.uniform(0.28, 0.5), 0.045, 2, 0.15)
                for m in (2, 4, 5):
                    head = normalize(mid[m] - mid[m - 1]) + rng.normal(0, 0.7, 3) + UP * 0.2
                    twig = self.limb(limbs, rng, mid[m], head, rng.uniform(0.5, 1.1), 0.016, 3, 0.15)
                    self.scatter_cards(cards, rng, twig, 1, 1.15)
                self.scatter_cards(cards, rng, mid, 1, 1.1)
            self.scatter_cards(cards, rng, main, 2, 1.2)
        return limbs, cards, trunk, radii

    def add_cards(self, geo, lod, widen):
        if lod == 0:
            for c in self.cards:
                self.card(geo, c, 3, 3, widen, 1)
        elif lod == 1:
            for c in self.cards:
                self.card(geo, c, 1, 3, widen, 1)
        else:
            for i, limb in enumerate(self.limbs):
                if limb["level"] > 2 or not self.kept_far(i, limb):
                    continue
                path = limb["path"]
                for k, size in ((len(path) - 3, 1.7), (len(path) - 1, 1.3)):
                    d = normalize(path[k] - path[k - 2])
                    card = dict(root=path[k] - d * size * 0.3, d=d, size=size, roll=limb["phase"] * 3, phase=limb["phase"])
                    self.card(geo, card, 1, 2, widen, 1)

    def add_details(self, geo, lod):
        pass


def trees():
    grown = {name: Spruce(spec) for name, spec in SPRUCES.items()}
    grown["snag"] = Snag()
    grown["snag_tall"] = Snag(height=13.0, seed=29, limbs=54, reach=2.3, taper=13.4, droop=0.25)
    grown["broadleaf_bare"] = Maple()
    return grown
