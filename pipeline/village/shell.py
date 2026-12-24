"""Static architecture of one building: cladding, mansards, eaves, bands, fins and corner boards."""
import numpy as np
import shapely
import shapely.ops

from common import CLAD, STOREY
from mesh import level_grain
from snow import value_noise, vertex_normals
from topology import MANSARD_RISE

UP = np.array([0.0, 1.0, 0.0])
WIND = np.array([-0.85, 0.53])
SUN = np.array([-0.9, 0.44])


def v3(p, y):
    return np.array([p[0], y, p[1]])


def n3(n):
    return np.array([n[0], 0.0, n[1]])


def cladding(look, style, face, column):
    if not face.main:
        return look.gable
    if style in ("round_tower", "faceted_tower"):
        return look.accent if (face.index + look.pattern) % 5 == 0 else look.body
    return look.body


class Ring:
    """Edges of one terrace outline with the mitre offsets used by mansards, ledges and eaves."""

    def __init__(self, faces):
        self.items = [(face, edge) for face in faces for edge in face.edges]
        self.loops = []
        start = 0
        for i, (_, e) in enumerate(self.items):
            if np.linalg.norm(e.b - self.items[start][1].a) < 1e-3:
                self.loops.append(range(start, i + 1))
                start = i + 1

    def offset(self, distances):
        """Per edge (start, end) after moving each edge line outwards by its distance."""
        starts = [e.a + e.n * d for (_, e), d in zip(self.items, distances)]
        ends = [e.b + e.n * d for (_, e), d in zip(self.items, distances)]
        for loop in self.loops:
            for i in loop:
                j = loop[0] if i == loop[-1] else i + 1
                n0, n1 = self.items[i][1].n, self.items[j][1].n
                d0, d1 = distances[i], distances[j]
                det = n0[0] * n1[1] - n0[1] * n1[0]
                if abs(det) < 0.12:
                    continue
                move = np.array([d0 * n1[1] - d1 * n0[1], d1 * n0[0] - d0 * n1[0]]) / det
                cap = 2.2 * max(abs(d0), abs(d1))
                size = np.linalg.norm(move)
                if size > cap > 0:
                    move *= cap / size
                ends[i] = starts[j] = self.items[i][1].b + move
        return starts, ends

    def neighbours(self):
        for loop in self.loops:
            for i in loop:
                yield i, (loop[0] if i == loop[-1] else i + 1)


def house_number(ident, look):
    return float(np.random.default_rng(77 + ident).random()) * (0.6 if look.siding else 1)


class Shell:
    def __init__(self, world, mesh, building, look, street):
        self.street = street
        self.world, self.mesh, self.b, self.look = world, mesh, building, look
        self.rand = house_number(building.id, look)
        self.rng = np.random.default_rng(9000 + building.id)

    def colour(self, ao, clad, to_top):
        return (ao, self.rand, CLAD[clad] / 8 + 0.01, min(max(to_top, 0.0) / 4.0, 1.0))

    def sided(self, y):
        return self.look.siding is not None and y > self.b.floor0 + self.look.siding

    def ao(self, y, top, ground, corner):
        ao = 1.0
        if y > top - 0.9:
            ao -= 0.42 * min(1.0, (y - (top - 0.9)) / 0.9)
        if y < ground + 1.3:
            ao -= 0.3 * min(1.0, (ground + 1.3 - y) / 1.3)
        return ao * (0.72 if corner else 1.0)

    def wall(self, face, edge, top_a, top_b, clad, ground_a, ground_b):
        """Vertical cladding between the edge's lower neighbour and the given top line."""
        floor0 = self.b.floor0
        ends = [(edge.a, edge.bottom_a, top_a, ground_a, face.concave_a and np.linalg.norm(edge.a - face.a) < 0.02),
                (edge.b, edge.bottom_b, top_b, ground_b, face.concave_b and np.linalg.norm(edge.b - face.b) < 0.02)]
        tall = self.b.style not in ("chalet", "service")
        rows = []
        stripe = () if self.look.stripe is None else (floor0 + self.look.stripe * STOREY, floor0 + (self.look.stripe + 1) * STOREY)
        for p, bottom, top, ground, corner in ends:
            levels = [bottom, ground + 0.05, floor0 + 0.9, ground + 1.3, top - 4.0, top - 0.9, top, *stripe]
            if self.look.siding:
                levels += [ground + 0.62, floor0 + self.look.siding]
            rows.append(sorted(min(max(y, bottom), max(top, bottom)) for y in levels))
        length = float(np.linalg.norm(edge.b - edge.a))
        for k in range(len(rows[0]) - 1):
            ya0, ya1, yb0, yb1 = rows[0][k], rows[0][k + 1], rows[1][k], rows[1][k + 1]
            if ya1 - ya0 < 1e-3 and yb1 - yb0 < 1e-3:
                continue
            middle = (ya0 + ya1 + yb0 + yb1) / 4
            footing = max((ground_a + ground_b) / 2 + 1.0, floor0 + 0.9) if tall else (ground_a + ground_b) / 2 + 0.6 if self.look.siding else floor0 + 0.9
            mat = "concrete" if edge.exterior and middle < footing else clad
            if clad == "render" and mat == clad and self.sided(middle):
                mat = self.look.body
            if stripe and stripe[0] < middle < stripe[1]:
                mat = "boards_dark"
            cols = [self.colour(self.ao(y, t, g, c), mat, t - y) for y, (_, _, t, g, c) in ((ya0, ends[0]), (yb0, ends[1]), (yb1, ends[1]), (ya1, ends[0]))]
            uvs = [(edge.u, ya0 - floor0), (edge.u + length, yb0 - floor0), (edge.u + length, yb1 - floor0), (edge.u, ya1 - floor0)]
            if self.look.planks_level and mat.startswith("boards"):
                uvs = level_grain(uvs)
            high = [(min(max(y - g, 0.0), 9.0), 0.0) for y, g in ((ya0, ground_a), (yb0, ground_b), (yb1, ground_b), (ya1, ground_a))]
            self.mesh.quad("wall", [v3(edge.a, ya0), v3(edge.b, yb0), v3(edge.b, yb1), v3(edge.a, ya1)], uvs, cols, n3(edge.n), high)

    def streak(self, look, style, face, s, sill, width):
        """A decal just proud of the cladding that carries the water stain under a window."""
        edge = next((e for e in face.edges if e.walled and np.dot(e.a - face.a, face.dir) - 0.01 <= s <= np.dot(e.b - face.a, face.dir) + 0.01), None)
        if edge is None:
            return
        clad = cladding(look, style, face, edge.column)
        at = face.at(s)
        ground = float(self.world.ground(at[0] + face.n[0] * 0.2, at[1] + face.n[1] * 0.2))
        run = 1.2 + 0.54 * np.sin(s * 3.6 + sill * 1.8)
        low = max(sill - run, ground + 0.02, min(edge.bottom_a, edge.bottom_b) + 0.02)
        if clad == "render" and self.sided(sill):
            clad, low = look.body, max(low, self.b.floor0 + look.siding + 0.05)
        if sill - low < 0.25 or clad == "concrete":
            return
        floor0 = self.b.floor0
        start = np.dot(edge.a - face.a, face.dir)
        top = min(edge.top_a, edge.top_b)
        for left, right, a, b in ((-0.5, -0.2, 0.0, 1.0), (-0.2, 0.2, 1.0, 1.0), (0.2, 0.5, 1.0, 0.0)):
            u0, u1 = s + left * width, s + right * width
            p0, p1 = face.at(u0) + face.n * 0.012, face.at(u1) + face.n * 0.012
            corners = [(p0, u0, low, 0.0), (p1, u1, low, 0.0), (p1, u1, sill, b), (p0, u0, sill, a)]
            uvs = [(edge.u + u - start, y - floor0) for _, u, y, _ in corners]
            if look.planks_level and clad.startswith("boards"):
                uvs = level_grain(uvs)
            self.mesh.quad("wall", [v3(p, y) for p, _, y, _ in corners], uvs, [self.colour(0.95, clad, top - y) for _, _, y, _ in corners], n3(face.n),
                           [(min(max(y - ground, 0.0), 9.0), k) for _, _, y, k in corners])

    def steps(self, door, right, out, rng):
        angle = np.arange(8) * np.pi / 4
        ring = np.c_[np.cos(angle), np.sin(angle)]
        curl = rng.uniform(-0.08, 0.08)
        for k in range(11):
            d = 1.04 + k * 0.54 + rng.uniform(-0.055, 0.055)
            side = (-1) ** k
            toe = out + right * (d * curl + side * 0.14)
            center = door + out * d + right * (d * d * curl * 0.5 + side * rng.uniform(0.09, 0.18))
            sole = ring[:, :1] * (right - out * d * curl) * 0.09 + ring[:, 1:] * toe * 0.18
            xz = center + np.vstack([sole * 0.72, sole, sole * 1.46, np.zeros((1, 2))])
            if shapely.dwithin(self.street, shapely.Polygon(xz[16:24]), 2.0):
                break
            ground = self.world.ground(*xz.T)
            if np.ptp(ground) > 0.37:
                break
            y = ground + np.repeat([0.028, rng.uniform(0.058, 0.09), -0.035, 0.022], [8, 8, 8, 1])
            pos = np.c_[xz[:, 0], y, xz[:, 1]]
            i = np.arange(8)
            j = (i + 1) % 8
            a, b = np.r_[i, i + 8], np.r_[j, j + 8]
            tris = np.vstack([np.c_[i, j, np.full(8, 24)], np.c_[b, a, a + 8], np.c_[b, a + 8, b + 8]])
            if np.cross(pos[1] - pos[0], pos[24] - pos[0])[1] < 0:
                tris = tris[:, ::-1]
            shade = np.repeat([0.42, 1.0, 0.85, 0.27], [8, 8, 8, 1])
            cols = np.c_[shade, np.full(25, self.rand), np.full(25, 0.75), np.ones(25)]
            self.mesh.add("roofsnow", pos, vertex_normals(pos, tris), xz, cols, tris.ravel())

    def path(self, door, out, clear):
        """The shovelled gap in front of a door and the trodden lane from there to the street."""
        rng = np.random.default_rng(8000 + self.b.id)
        goal = shapely.get_coordinates(shapely.ops.nearest_points(self.street, shapely.Point(door + out * 5))[0])[0]
        reach = np.linalg.norm(goal - door)
        if reach > 45 or (goal - door) @ out < 1.2:
            side = np.array([out[1], -out[0]]) * rng.choice([-1, 1])
            goal = door + out * rng.uniform(6, 9) + side * rng.uniform(3, 7)
            reach = np.linalg.norm(goal - door)
        t = np.linspace(0, 1, 60)[:, None]
        curve = shapely.LineString((1 - t) ** 2 * door + 2 * t * (1 - t) * (door + out * min(0.45 * reach, 5)) + t ** 2 * goal)
        s = np.arange(0.12, curve.length, 0.52)
        line = shapely.get_coordinates(curve.interpolate(s))
        ahead = np.gradient(line, axis=0)
        ahead /= np.linalg.norm(ahead, axis=1)[:, None]
        stray = 0.42 * value_noise(s, np.full(len(s), self.b.id * 1.7), 5.3, 30) * np.clip((s - 2.5) / 3, 0, 1)
        line = line + np.c_[ahead[:, 1], -ahead[:, 0]] * stray[:, None]
        open_air = clear(line) & (shapely.distance(shapely.points(line), self.street) > 0.35)
        level = np.abs(np.diff(self.world.ground(*line.T), append=self.world.ground(*line[-1]))) < 0.32
        n = int(np.argmin(np.r_[open_air & level, False]))
        if n < 4:
            return
        s, line = s[:n], line[:n]
        ahead = np.gradient(line, axis=0)
        ahead /= np.linalg.norm(ahead, axis=1)[:, None]
        across = np.c_[ahead[:, 1], -ahead[:, 0]]
        gap = np.clip((3.3 - s) / 0.9, 0, 1)
        end = np.clip((s[-1] - s) / 1.6, 0, 1)
        rows = []
        for side, station in ((-1, 5), (-1, 4), (-1, 3), (-1, 2), (-1, 1), (0, 0), (1, 1), (1, 2), (1, 3), (1, 4), (1, 5)):
            ragged = value_noise(s, np.full(n, side * 9.0 + self.b.id), 1.3, 31)
            lump = value_noise(s, np.full(n, side * 9.0 + self.b.id), 0.8, 32 + station)
            half = 0.3 + 0.72 * gap + 0.13 * ragged + 0.05 * lump
            bank = (0.13 + 0.42 * gap + 0.1 * ragged + 0.07 * lump).clip(0.03) * end * np.clip((s - 0.9) / 1.1, 0, 1) ** 0.7
            offset = (0 * half, half * 0.55, half, half + 0.2 + 0.12 * gap, half + 0.42 + 0.3 * gap + 0.08 * lump, half + 0.85 + 0.5 * gap + 0.24 * ragged + 0.12 * lump)[station]
            up = (0.055 + 0.012 * lump, 0.05 + 0.02 * lump, 0.075 + 0 * bank, bank + 0.05, bank * 0.72, 0 * bank - 0.08)[station]
            ao, packed = ((0.8, 1.0), (0.82, 1.0), (0.58, 1.0), (0.96, 0.75), (1.0, 0.75), (1.0, 0.75))[station]
            xz = line + across * (side * offset)[:, None]
            pos = np.c_[xz[:, 0], self.world.ground(*xz.T) + up - 0.09 * (1 - end) * (station < 3), xz[:, 1]]
            rows.append((pos, np.c_[np.tile((ao, 1.0, packed), (n, 1)), (pos[:, 1] - self.world.ground(*xz.T) + 0.18).clip(0, 0.95)]))
        self.sheet(rows)

    def sheet(self, rows):
        """Snow surface through rows of points that run side by side."""
        pos, cols = (np.concatenate(part) for part in zip(*rows))
        m = len(rows[0][0])
        a = (np.arange(len(rows) - 1)[:, None] * m + np.arange(m - 1)).ravel()
        tris = np.vstack([np.c_[a, a + m + 1, a + 1], np.c_[a, a + m, a + m + 1]])
        if np.cross(pos[tris[:, 1]] - pos[tris[:, 0]], pos[tris[:, 2]] - pos[tris[:, 0]])[:, 1].sum() < 0:
            tris = tris[:, ::-1]
        self.mesh.add("roofsnow", pos, vertex_normals(pos, tris), pos[:, [0, 2]], cols, tris.ravel())

    def heap(self, center, along, out, width):
        """Broken slabs that slid from the roof, thrown up against each other below the eave."""
        rng = np.random.default_rng(8500 + self.b.id)
        high, deep = rng.uniform(0.6, 1.15), rng.uniform(1.3, 1.9)
        u, v = np.meshgrid(np.linspace(-1, 1, max(9, int(width / 0.42))), np.linspace(-1, 1, 9))
        xz = center + along * (u * width * 0.56)[..., None] + out * (v * deep)[..., None]
        body = np.clip(1 - np.abs(u) ** 2.6 - v ** 2 * (1 + 0.3 * u), 0, 1) ** 0.7
        blocks = np.maximum(value_noise(xz[..., 0], xz[..., 1], 0.72, 51), value_noise(xz[..., 0], xz[..., 1], 1.1, 52) - 0.2)
        y = self.world.ground(xz[..., 0], xz[..., 1]) + high * body * (0.72 + 0.42 * blocks) + 0.16 * blocks.clip(0) * (body > 0) - 0.1 * (body <= 0)
        ao = (0.93 + 0.2 * blocks).clip(0.62, 1)
        self.sheet([(np.c_[xz[k, :, 0], y[k], xz[k, :, 1]], np.c_[ao[k], np.ones((len(u[0]), 1)), np.full((len(u[0]), 1), 0.75), np.ones((len(u[0]), 1))]) for k in range(len(u))])

    def drift(self, run, doorway):
        """Snow against the foot of one run of outside wall without a sharp corner: a deep drift in the lee, a melted gap where the sun warms the wall."""
        corners = np.array([run[0].a, *(e.b for e in run)])
        ends = np.r_[0, np.cumsum(np.linalg.norm(np.diff(corners, axis=0), axis=1))]
        length = ends[-1]
        if length < 1.8 or self.b.line_dist > 230:
            return
        n = int(np.ceil(length / (0.72 if self.b.line_dist < 60 else 1.0 if self.b.line_dist < 110 else 1.8))) + 1
        t = np.linspace(-0.25, length + 0.25, n + 1)
        first, last = corners[0] - corners[1], corners[-1] - corners[-2]
        stretched = np.vstack([corners[0] + first / np.linalg.norm(first), corners[1:-1], corners[-1] + last / np.linalg.norm(last)])
        at = np.r_[-1, ends[1:-1], length + 1]
        foot = np.c_[np.interp(t, at, stretched[:, 0]), np.interp(t, at, stretched[:, 1])]
        middles = (ends[1:] + ends[:-1]) / 2
        normal = np.c_[np.interp(t, middles, [e.n[0] for e in run]), np.interp(t, middles, [e.n[1] for e in run])]
        normal /= np.linalg.norm(normal, axis=1)[:, None]
        lee, sun = np.maximum(-normal @ WIND, 0), np.clip((normal @ SUN - 0.15) / 0.4, 0, 1)
        lumps = value_noise(foot[:, 0], foot[:, 1], 4.5, 11)
        scoop = value_noise(foot[:, 0], foot[:, 1], 9.0, 12)
        crumbs = value_noise(foot[:, 0], foot[:, 1], 1.7, 13)
        melted = np.clip((value_noise(foot[:, 0], foot[:, 1], 5.5, 14) + 0.35 - 0.5 * lee) * 2.5, 0, 1)
        fall = np.clip(1.85 * crumbs + 0.57 * lumps, 0, 1)
        height = np.clip(0.49 + 0.43 * lee - 0.12 * sun + 0.19 * lumps + 0.32 * scoop + 0.4 * fall, 0.12, 1.24)
        height *= 0.2 + 0.8 * np.sqrt(np.clip(np.minimum(t + 0.3, length + 0.3 - t) / 1.6, 0, 1))
        if doorway is not None:
            height *= np.clip((np.linalg.norm(foot - doorway, axis=1) - 1.0) / 1.2, 0, 1)
        room = shapely.distance(shapely.points(foot), self.street)
        height *= np.clip((room - 0.9 - height * 2.2) / 0.9, 0, 1)
        if height.max() < 0.1:
            return
        gap = sun * np.clip(0.24 + 0.2 * scoop + 0.16 * crumbs, 0.08, 0.42) * np.clip(height / 0.25, 0, 1)
        bare = np.clip(gap / 0.12, 0, 1)
        width = np.minimum(0.62 + height * (1.72 + 0.7 * crumbs), np.maximum(room - 0.15 - gap, 0.05))
        base = self.world.ground(foot[:, 0], foot[:, 1])
        wall, ones = 1 - bare, np.ones(n + 1)
        profile = ((-0.02 * ones, (0.6 - 0.5 * melted) * wall, 0.39 - 0.31 * melted, bare),
                   (gap * 0.85, (0.66 - 0.5 * melted) * wall, 0.5 - 0.38 * melted, bare),
                   (gap + 0.08 * width, (0.74 - 0.5 * melted) * wall + (0.62 + 0.2 * fall) * bare, 0.66 - 0.52 * melted * wall, 0 * ones),
                   (gap + 0.24 * width, 0.72 + 0.16 * fall, 0.97 - 0.16 * melted, 0 * ones),
                   (gap + 0.48 * width, 0.36 + 0.34 * fall, ones, 0 * ones),
                   (gap + 0.74 * width, 0.13 + 0.13 * fall + 0.05 * lumps, 0.92 - 0.17 * fall, 0 * ones),
                   (gap + width, 0 * ones, ones, 0 * ones))
        if self.b.line_dist > 100:
            profile = [profile[k] for k in (1, 3, 4, 6)]
        rows = []
        for k, (across, up, ao, thaw) in enumerate(profile):
            xz = foot + normal * across[:, None]
            ground = self.world.ground(xz[:, 0], xz[:, 1])
            y = ground + np.maximum(base + height - ground, height * 0.6) * up + 0.035 * thaw - (0.09 if k == len(profile) - 1 else 0.0)
            rows.append((np.c_[xz[:, 0], y, xz[:, 1]], np.c_[ao, 1 - thaw, 0.75 + 0.25 * thaw, ones]))
        self.sheet(rows)

    def mansard(self, ring, i, start_in, end_in, ledge_start, ledge_end):
        face, e = ring.items[i]
        base_a, base_b = e.top_a - MANSARD_RISE, e.top_b - MANSARD_RISE
        length = float(np.linalg.norm(e.b - e.a))
        pts = [v3(e.a, base_a), v3(e.b, base_b), v3(end_in, e.top_b), v3(start_in, e.top_a)]
        slope = float(np.hypot(MANSARD_RISE, np.linalg.norm(start_in - e.a)))
        cols = [self.colour(a, "shingle", h) for a, h in ((0.85, 4), (0.85, 4), (0.8, 0), (0.8, 0))]
        self.mesh.quad("wall", pts, [(e.u, 0), (e.u + length, 0), (e.u + length, slope), (e.u, slope)], cols, n3(e.n) + UP * 0.2)
        ledge = self.colour(0.8, "boards_dark", 4)
        for y, h, facing in ((0.02, 0.0, UP), (-0.2, 0.0, -UP)):
            self.mesh.quad("trim", [v3(e.a, base_a + y), v3(e.b, base_b + y), v3(ledge_end, base_b + y), v3(ledge_start, base_a + y)],
                           level_grain([(e.u, 0), (e.u + length, 0), (e.u + length, 0.4), (e.u, 0.4)]), [ledge] * 4, facing)
        self.mesh.quad("trim", [v3(ledge_start, base_a - 0.2), v3(ledge_end, base_b - 0.2), v3(ledge_end, base_b + 0.02), v3(ledge_start, base_a + 0.02)],
                       level_grain([(e.u, 0), (e.u + length, 0), (e.u + length, 0.22), (e.u, 0.22)]), [ledge] * 4, n3(e.n))
        snow = (0.95, self.rand, 0, 0.0)
        mid_a, mid_b = e.a + (ledge_start - e.a) * 0.7, e.b + (ledge_end - e.b) * 0.7
        self.mesh.quad("roofsnow", [v3(e.a, base_a + 0.2), v3(e.b, base_b + 0.2), v3(mid_b, base_b + 0.16), v3(mid_a, base_a + 0.16)], [(e.u, 0), (e.u + length, 0), (e.u + length, 0.3), (e.u, 0.3)], [snow] * 4, UP)
        self.mesh.quad("roofsnow", [v3(mid_a, base_a + 0.16), v3(mid_b, base_b + 0.16), v3(ledge_end, base_b + 0.02), v3(ledge_start, base_a + 0.02)], [(e.u, 0.3), (e.u + length, 0.3), (e.u + length, 0.45), (e.u, 0.45)], [snow] * 4, UP + n3(e.n))

    def eave(self, e, inner_a, inner_b, outer_a, outer_b):
        fascia = self.look.fascia
        length = float(np.linalg.norm(outer_b - outer_a))
        dark = self.colour(0.9, "boards_dark", 0.2)
        under = self.colour(0.42, "boards_dark", 0.4)
        self.mesh.quad("roof", [v3(outer_a, e.top_a - fascia), v3(outer_b, e.top_b - fascia), v3(outer_b, e.top_b + 0.05), v3(outer_a, e.top_a + 0.05)],
                       level_grain([(e.u, 0), (e.u + length, 0), (e.u + length, fascia), (e.u, fascia)]), [dark] * 4, n3(e.n))
        depth = float(np.linalg.norm(outer_a - inner_a))
        self.mesh.quad("roof", [v3(inner_a, e.top_a - fascia), v3(inner_b, e.top_b - fascia), v3(outer_b, e.top_b - fascia), v3(outer_a, e.top_a - fascia)],
                       [(e.u, 0), (e.u + length, 0), (e.u + length, depth), (e.u, depth)], [under] * 4, -UP)

    def cap(self, e, p, q, top, facing):
        """Close the end of an eave that stops against a taller wall."""
        c = self.colour(0.7, "boards_dark", 0.2)
        low = top - self.look.fascia
        self.mesh.quad("roof", [v3(p, low), v3(q, low), v3(q, top + 0.05), v3(p, top + 0.05)], [(0, 0), (0.4, 0), (0.4, 0.4), (0, 0.4)], [c] * 4, facing)

    def beam(self, p, direction, normal, width, depth, y0, y1, clad, ao=0.9):
        origin = v3(p - direction * width / 2, y0)
        col = self.colour(ao, clad, 1.0)
        self.mesh.box("trim", origin, n3(direction), UP, n3(normal), (width, y1 - y0, depth), col, skip=("back", "bottom"))

    def pipe(self, p, y, high, wide):
        dark, hood = self.colour(0.8, "boards_dark", 1.0), self.colour(1.0, "boards_dark", 4.0)
        right, out = np.array([1.0, 0, 0]), np.array([0, 0, 1.0])
        self.mesh.box("trim", (p[0] - wide / 2, y, p[1] - wide / 2), right, UP, out, (wide, high, wide), dark, skip=("bottom",))
        self.mesh.box("trim", (p[0] - wide * 0.8, y + high + 0.06, p[1] - wide * 0.8), right, UP, out, (wide * 1.6, 0.05, wide * 1.6), hood)

    def band(self, face, e, ground, top):
        length = float(np.linalg.norm(e.b - e.a))
        col = self.colour(0.95, self.look.band, 1.0)
        k0 = int(np.ceil((ground + 0.4 - self.b.floor0) / STOREY))
        for k in range(k0, 40):
            y = self.b.floor0 + k * STOREY - 0.12
            if y > top - 1.0:
                return
            if y < max(e.bottom_a, e.bottom_b) + 0.6:
                continue
            self.mesh.box("trim", v3(e.a, y), n3(face.dir), UP, n3(e.n), (length, 0.22, 0.1), col, skip=("back", "left", "right"))

    def terrace(self, terrace, faces):
        ring = Ring(faces)
        if not ring.items:
            return None
        edges = [e for _, e in ring.items]
        inset_in = ring.offset([-terrace.inset if e.mansard else 0.0 for e in edges])
        ledge = ring.offset([0.34 if e.mansard else 0.0 for e in edges])
        roof_line = [list(inset_in[0]), list(inset_in[1])]
        eave = self.look.eave
        outer = self._offset_from(ring, roof_line, [eave - 0.07 if e.free else 0.0 for e in edges])
        brim = self._offset_from(ring, roof_line, [eave if e.free else 0.0 for e in edges])
        tower = self.b.style in ("round_tower", "faceted_tower")
        for i, (face, e) in enumerate(ring.items):
            ground_a, ground_b = (float(g) for g in self.world.ground([e.a[0], e.b[0]], [e.a[1], e.b[1]]))
            if e.walled:
                top_a, top_b = (e.top_a - MANSARD_RISE, e.top_b - MANSARD_RISE) if e.mansard else (e.top_a, e.top_b)
                self.wall(face, e, top_a, top_b, cladding(self.look, self.b.style, face, e.column), ground_a, ground_b)
                if self.look.band and face.main and not e.mansard:
                    self.band(face, e, max(ground_a, ground_b), min(top_a, top_b))
            if self.look.siding and e.walled and not face.main and self.sided(min(e.top_a, e.top_b)):
                y = self.b.floor0 + self.look.siding
                if y > max(ground_a, ground_b, e.bottom_a, e.bottom_b):
                    self.mesh.box("trim", v3(e.a, y - 0.04), n3(face.dir), UP, n3(e.n), (float(np.linalg.norm(e.b - e.a)), 0.17, 0.05), self.colour(0.9, "boards_dark", 1.0), skip=("back", "left", "right"))
            if e.mansard:
                self.mansard(ring, i, inset_in[0][i], inset_in[1][i], ledge[0][i], ledge[1][i])
            if e.free and e.walled:
                self.eave(e, roof_line[0][i], roof_line[1][i], outer[0][i], outer[1][i])
        for i, j in ring.neighbours():
            (face, e), (next_face, f) = ring.items[i], ring.items[j]
            if e.mansard != f.mansard:
                sloped, p_in, at = (e, inset_in[1][i], e.b) if e.mansard else (f, inset_in[0][j], f.a)
                top = sloped.top_b if e.mansard else sloped.top_a
                base = top - MANSARD_RISE
                side = face.dir if e.mansard else -next_face.dir
                self.mesh.quad("wall", [v3(at, base), v3(at, top), v3(p_in, top), v3(at, base)], [(0, 0), (0, 5.6), (1.2, 5.6), (0, 0)], [self.colour(0.7, "shingle", 1)] * 4, n3(side))
            if e.free != f.free:
                keep, k, side = (e, i, face.dir) if e.free else (f, j, -next_face.dir)
                p, q = (roof_line[1][k], outer[1][k]) if e.free else (roof_line[0][k], outer[0][k])
                self.cap(keep, p, q, keep.top_b if e.free else keep.top_a, n3(side))
            self.corner(face, e, next_face, f, tower)
        if self.look.fins:
            self.fins(faces)
        return ring, brim

    def _offset_from(self, ring, line, distances):
        saved = [(e.a, e.b) for _, e in ring.items]
        for (_, e), a, b in zip(ring.items, *line):
            e.a, e.b = a, b
        out = ring.offset(distances)
        for (_, e), (a, b) in zip(ring.items, saved):
            e.a, e.b = a, b
        return out

    def corner(self, face, e, next_face, f, tower):
        if face is next_face or not (e.walled and f.walled) or np.linalg.norm(e.b - f.a) > 0.02:
            return
        turn = face.dir[0] * next_face.dir[1] - face.dir[1] * next_face.dir[0]
        if turn < (0.12 if tower else 0.35) or min(face.length, next_face.length) < 1.2:
            return
        bisector = e.n + f.n
        bisector = bisector / np.linalg.norm(bisector)
        top = min(e.top_b, f.top_a) - self.look.fascia
        if e.mansard or f.mansard:
            top = min(e.top_b, f.top_a) - MANSARD_RISE - 0.2
        ground = float(self.world.ground(e.b[0], e.b[1]))
        low = max(e.bottom_b, f.bottom_a, ground - 0.8)
        if top - low > 0.8:
            along = np.array([-bisector[1], bisector[0]])
            self.beam(e.b - bisector * 0.09, along, bisector, 0.22, 0.22, low, top, "boards_dark")

    def fins(self, faces):
        for face in faces:
            if not face.main or face.bays < 2:
                continue
            for k in range(1, face.bays):
                if (k + self.look.pattern) % 2:
                    continue
                s = face.length * k / face.bays
                edge = next((e for e in face.edges if e.walled and np.dot(e.a - face.a, face.dir) - 0.01 <= s <= np.dot(e.b - face.a, face.dir) + 0.01), None)
                if edge is None:
                    continue
                p = face.at(s)
                top = min(edge.top_a, edge.top_b) - self.look.fascia - 0.02
                if edge.mansard:
                    top -= MANSARD_RISE
                low = max(edge.bottom_a, edge.bottom_b, float(self.world.ground(p[0], p[1])) - 0.8)
                if top - low > 2.0:
                    self.beam(p, face.dir, face.n, 0.2, 0.4, low, top, self.look.fins)
