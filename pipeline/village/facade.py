"""Bay-by-bay facade composition: which module goes where, and a record for every pane it shows."""
import numpy as np
import shapely

from common import BAY, STOREY
from kitspec import MODULES, PROTRUDING
from style import SHED_AREA
from topology import MANSARD_RISE

TOWERS = ("round_tower", "faceted_tower")
SNOW_CLEAR = 1.15
BALCONIES = ("balc_", "french")
SUN = np.array([-0.9, 0.44])


class Placements:
    def __init__(self):
        self.modules = {name: [] for name in MODULES}
        self.panes = []


class Facade:
    def __init__(self, world, solids, out, building, look, faces_by_terrace, shell):
        self.world, self.solids, self.out, self.shell = world, solids, out, shell
        self.b, self.look, self.faces = building, look, faces_by_terrace
        self.rng = np.random.default_rng(5000 + building.id)
        self.deco = np.random.default_rng(6000 + building.id)
        self.rooms = np.random.default_rng(7000 + building.id)
        self.used = {}
        self.added = {}
        self.stacks = {id(t): [] for t in building.terraces}
        self.sparse = 0 if building.line_dist < 100 else 1 if building.line_dist < 260 else 2

    def solid_top(self, xz, exclude):
        return float(self.solids.at([xz], exclude=exclude)[0][0])

    def ground(self, p):
        return float(self.world.ground(p[0], p[1]))

    def pane_records(self, name, x, y, z, yaw, sx):
        c, s = np.cos(yaw), np.sin(yaw)
        for px, py, pz, w, h, pyaw, kind in MODULES[name]["panes"]:
            px *= sx
            yield (x + px * c + pz * s, y + py, z - px * s + pz * c, (yaw + pyaw + np.pi) % (2 * np.pi) - np.pi,
                   w * sx, h, self.b.id, kind)

    def fits(self, name, face, s, y, sx, terrace):
        """True when nothing buries the module or its glass."""
        spec = MODULES[name]
        p = face.at(s)
        for x, py, z, yaw, w, h, _, _ in self.pane_records(name, p[0], y, p[1], face.yaw, sx):
            bottom = py - h / 2
            normal = np.array([np.sin(yaw), np.cos(yaw)])
            side = np.array([normal[1], -normal[0]]) * w / 2
            for reach, lateral in ((-0.02, 0), (0.12, 0), (0.6, 0), (0.12, -1), (0.12, 1)):
                out = np.array([x, z]) + normal * reach + side * lateral
                own = terrace if lateral or reach != 0.12 else None
                if bottom < self.ground(out) + 0.12 or self.solid_top(out, own) > bottom - SNOW_CLEAR:
                    return False
        if name in PROTRUDING:
            half = spec["width"] * sx / 2
            if (face.concave_a and s - half < 0.9) or (face.concave_b and face.length - s - half < 0.9):
                return False
            for lateral in (-half, 0.0, half):
                probe = face.at(s + lateral) + face.n * (spec["depth"] + 0.15)
                low = y + spec["low"]
                if low < self.ground(probe) + 0.25 or self.solid_top(probe, terrace) > low - SNOW_CLEAR:
                    return False
        return True

    def place(self, name, p, y, yaw, sx=1.0, sy=1.0, rng=None):
        self.out.modules[name].append((p[0], y, p[1], yaw, sx, sy, self.b.id, float((rng or self.deco).random())))
        self.out.panes.extend(self.pane_records(name, p[0], y, p[1], yaw, sx))

    def put(self, name, face, s, y, width, terrace, fallback=None):
        spec = MODULES[name]
        sx = min(width / BAY, 1.2)
        if spec["width"] * sx > width + 0.02:
            sx = width / spec["width"]
        if sx < 0.62:
            return False
        for choice in (name, fallback, "win_small"):
            if choice is None:
                continue
            use = sx if choice != "win_small" else min(1.0, sx)
            if self.fits(choice, face, s, y, use, terrace):
                self.place(choice, face.at(s), y, face.yaw, use)
                self.dress(choice, face, s, y, use)
                return True
        return False

    def dress(self, name, face, s, y, sx):
        """Water streaks under sills; belongings on balconies."""
        if name.startswith("win"):
            px, py, _, w, h, _, _ = MODULES[name]["panes"][0]
            for px, py, _, w, h, _, _ in MODULES[name]["panes"]:
                self.shell.streak(self.look, self.b.style, face, s + px * sx, y + py - h / 2 - 0.13, w * sx + 0.22)
        if not name.startswith(BALCONIES) or self.b.line_dist > 200:
            return
        if self.b.line_dist < 108:
            for side in (-1, 1):
                if self.rooms.random() < 0.44:
                    self.shell.streak(self.look, self.b.style, face, s + side * sx * 1.23, y - 0.17, 0.51 * sx)
        if name.startswith("french"):
            self.furnish(name, face, s, y, sx)
            return
        p, front = face.at(s), {"balc_dark": 1.0, "balc_angled": 1.19}.get(name, 1.1)
        reach = sx * (0.62 if name == "balc_angled" else 1.0)
        sunny = float(face.n @ SUN) > 0.15
        for prop, share in ((None, 0.3 + 0.3 * sunny), ("rail_snow_a", 0.06), ("rail_snow_b", 0.08), ("rail_snow_c", 1.0)):
            if self.deco.random() < share:
                if prop:
                    self.place(prop, p + face.n * front, y + 1.13, face.yaw, reach)
                break
        if self.deco.random() < (0.13 if sunny else 0.04):
            self.place("icicles" if self.deco.random() < 0.5 else "icicles_b", p + face.n * (front + 0.03), y - 0.19, face.yaw, reach * 0.9, float(self.deco.uniform(0.2, 0.75)))
        pick = self.deco.random()
        for prop, share in (("prop_skis", 0.03), ("prop_chairs", 0.03), ("prop_logs", 0.01), ("prop_dish", 0.01), ("prop_planter", 0.01), ("prop_towel", 0.02)):
            if pick < share:
                if all(np.hypot(*(p - q)) > 4.4 or abs(y - h) > 5 for q, h in self.used.setdefault(prop, [])):
                    self.used[prop].append((p, y))
                    self.place(prop, p + face.n * (front - 1.1 if prop in ("prop_planter", "prop_towel") else 0.0), y, face.yaw, sx)
                    return
                break
            pick -= share
        self.furnish(name, face, s, y, sx)

    def furnish(self, name, face, s, y, sx):
        if self.b.line_dist > 140:
            return
        rng = self.rooms
        roll = rng.random() * 27
        if roll > 0.81:
            return
        curved = name == "french_halfround"
        narrow = name == "french_box"
        front = {"balc_dark": 1.0, "balc_angled": 1.19, "french_halfround": 1.18, "french_box": 1.02}.get(name, 1.08)
        p = face.at(s)
        if roll < 0.27:
            prop = "prop_towel"
            p += face.n * (front - 1.1) + face.dir * sx * (-0.37 if narrow else 0 if curved else rng.uniform(-0.47, 0.47))
            sx *= rng.uniform(0.8, 0.95) if curved else rng.uniform(0.88, 1.35)
        elif roll < 0.5:
            prop = "prop_skis"
            p += face.dir * sx * (0.28 if curved else rng.uniform(0.01, 0.33))
        elif roll < 0.63:
            prop = "prop_dish"
        elif narrow or curved or name == "balc_angled":
            prop = "prop_logs"
            p -= face.dir * sx * (0.86 if narrow else 0.26)
        else:
            prop = "prop_planter"
            p += face.n * (front - 1.1) - face.dir * sx * rng.uniform(0, 1.43)
        if any(np.hypot(*(p - q)) < 3.8 and abs(y - h) < 4 for q, h in self.added.setdefault(prop, [])):
            return
        self.added[prop].append((p, y))
        self.place(prop, p, y, face.yaw, sx, rng=rng)

    def window(self):
        return "win" if self.look.window == "win_small" else self.look.window

    def choose(self, face, j, k, floor):
        """Module for bay column j, storey k. `floor` counts visible storeys from the ground."""
        look, style, name = self.look, self.b.style, self.b.name
        if not face.main:
            return self.gable(face, j, k, floor)
        if name == "gate_slab":
            stair = j == 0 and face.bays >= 4
            if stair:
                return "stair_glass"
            if j % 6 == 1:
                return "win"
            return "balc_plank" if (j // 2) % 2 == 0 else "french_box"
        if name == "row":
            return "french_halfround" if j % 2 == 0 else "balc_dark"
        if name == "ochre_slab":
            if k == look.stripe:
                return "win_strip"
            return "french_solid" if j % 2 == 0 else "balc_plank"
        if name == "pair":
            return "win_arch" if self.top_floor else "french_solid" if j % 3 != 2 else "balc_dark"
        if style in TOWERS:
            return self.tower(face, j, k)
        if style == "slab":
            if j % 5 == look.pattern + 1:
                return self.window()
            return look.balcony
        if style == "stepped_block":
            c = (j + face.index + look.pattern) % 5
            if c == 0:
                return self.window()
            return look.balcony
        if style == "chalet":
            if floor == 0 or (j + face.index + look.pattern) % 3 == 0:
                if look.window == "win_shutter" and self.rng.random() < 0.06:
                    return "win_half"
                return self.window()
            return look.balcony
        if self.b.poly.area < SHED_AREA:
            return "win_small" if j == 0 else None
        return "garage" if floor == 0 and j % 2 == 0 else "win_small" if j % 2 else None

    def tower(self, face, j, k):
        if face.index == self.stair_face and j == 0:
            return "stair_glass"
        c = (face.index + j + self.look.pattern) % 4
        if c == 0:
            return "win_pair"
        if c == 1:
            return "oriel"
        if face.length / max(face.bays, 1) > 2.2:
            return "balc_angled" if c == 2 else "french_halfround"
        return "win"

    def gable(self, face, j, k, floor):
        """End walls have vertical stacks of rooms and narrower stair lights."""
        stripes = {face.bays // 2} if face.bays < 3 else {1, face.bays - 2}
        if self.b.name == "plaster_house":
            return "win_shutter" if face.length / face.bays > 2.9 else "win_small"
        if self.b.style == "chalet":
            if j != face.bays // 2:
                return None
            return "win_round" if self.top_floor else "win_shutter"
        if self.b.style in TOWERS:
            return self.tower(face, j, k)
        if self.look.gable == "render" and face.bays >= 2:
            return "win_small" if (j % 2 == 0 or self.b.name == "pair") else None
        if j not in stripes:
            return "blind_louvre" if floor == 1 and j == 0 else None
        return "win_small"

    def altered(self, name, face, j, k):
        """Owners and later works change one column, one flat or one window of a repeated front."""
        if name is None or self.b.style not in ("slab", "stepped_block") or self.sparse == 2:
            return name
        def dice(*at):
            return float(np.random.default_rng([self.b.id, 31, *at]).random())
        column, flat = dice(face.index, j), dice(face.index, j, k + 20)
        shift = int(dice(face.index, j // 2, 7) * 3)
        home = dice(face.index, j // 2, (k + shift) // 2 + 60)
        if name.startswith(BALCONIES):
            if flat < 0.07 or home < 0.06:
                return "win_box"
            if flat < 0.13 or home < 0.15:
                return "loggia"
            others = [n for n in ("balc_plank", "balc_dark", "french_solid", "balc_slat") if n != name]
            if home > 0.8:
                return others[int(home * 97 % 3)]
            return others[int(dice(0) * 3)] if column < 0.2 or flat > 0.95 else name
        if name in ("win", "win_pair", "win_shutter"):
            if flat < 0.05:
                return "win_small"
            others = [n for n in ("win", "win_pair", "win_half", "win_box") if n != name]
            return others[int(dice(1) * 3)] if column < 0.22 or flat > 0.93 else name
        return name

    def dense_enough(self, face, j):
        if self.sparse == 0 or self.b.name:
            return True
        if self.sparse == 1:
            return True
        return (j + face.index) % 3 != 2

    def column(self, terrace, face, j, edge):
        width = face.length / face.bays
        s = (j + 0.5) * width
        p = face.at(s)
        floor0 = self.b.floor0
        top = float(min(terrace.roof.y(*face.at(s - width * 0.45)), terrace.roof.y(*face.at(s + width * 0.45))))
        if edge.mansard:
            self.dormer(terrace, face, s, width, top - MANSARD_RISE)
            top -= MANSARD_RISE
        low = max(self.ground(face.at(s + o) + face.n * 0.35) for o in (-width * 0.4, 0, width * 0.4))
        other = self.solid_top(p + face.n * 0.5, terrace)
        if np.isfinite(other):
            low = max(low, other + 0.75)
        k = int(np.ceil((low - 0.45 - floor0) / STOREY))
        floor = 0
        while True:
            y = floor0 + k * STOREY
            if y + 2.42 > top - self.look.fascia + 0.1:
                break
            self.top_floor = y + STOREY + 2.42 > top - self.look.fascia + 0.1
            self.cell(terrace, face, j, k, floor, s, y, width)
            k += 1
            floor += 1

    def cell(self, terrace, face, j, k, floor, s, y, width):
        if self.ground_floor(face, j, floor, s, y, width, terrace):
            return
        name = self.altered(self.choose(face, j, k, floor), face, j, k)
        if name == "win_small" and self.sparse == 0 and width > 2.25 and self.b.height > 5:
            larger = self.window()
            sx = min(width / BAY, 1.2)
            if self.fits(name, face, s, y, min(1.0, sx), terrace) and self.fits(larger, face, s, y, sx, terrace):
                name = larger
        if name is None:
            return
        essential = name.startswith(BALCONIES) or name in ("stair_glass", "blind_louvre", "garage")
        if not essential and not self.dense_enough(face, j):
            return
        if name.startswith(BALCONIES) and self.sparse == 2 and j % 2:
            name = "win"
        self.put(name, face, s, y, width, terrace, fallback="win")

    def ground_floor(self, face, j, floor, s, y, width, terrace):
        """Doors, shops and the bakery live on the first visible storey."""
        if floor != 0 or not face.main or y - self.ground(face.at(s) + face.n * 0.6) > 1.2:
            return False
        if face is self.door_face and j == self.door_column:
            name = "bakery" if self.b.name == "bakery" else "entrance"
        elif self.shops and face is self.door_face:
            name = "shopfront"
        else:
            return False
        sx = min(width / MODULES[name]["width"], 1.1)
        if sx < 0.7:
            return False
        base = max(y, self.ground(face.at(s) + face.n * 0.6) - 0.05)
        if base - y > 0.45 or not self.fits(name, face, s, base, sx, terrace):
            return False
        self.place(name, face.at(s), base, face.yaw, sx)
        if name in ("entrance", "bakery"):
            self.doorway = face.at(s + (0.92 if name == "bakery" else -0.14) * sx)
            if self.b.line_dist < 95:
                self.shell.path(self.doorway, face.n, lambda line: ~np.isfinite(self.solids.at(line)[0]))
                self.shell.steps(self.doorway, face.dir, face.n, self.rooms)
                self.lean("prop_skis", face, s + (1.2 if self.b.id % 2 else -3.0) * sx, 0.8)
        if name == "entrance":
            self.place("sconce", face.at(s - 1.35 * sx), base, face.yaw)
        return True

    def lean(self, name, face, s, chance):
        """Belongings that stand against the wall on the snow beside a door or on a calm end wall."""
        rng = np.random.default_rng([self.b.id, face.index, 17])
        p = face.at(s) + face.n * 0.05
        if rng.random() < chance and 1.4 < s < face.length - 1.4 and not np.isfinite(self.solid_top(p + face.n * 0.5, None)):
            self.place(name, p, self.ground(p + face.n * 0.3) + 0.12, face.yaw, rng=rng)

    def slide(self, terrace):
        """One roof in six has lost a slab over its lowest free eave; the slab lies broken below."""
        rng = np.random.default_rng(8200 + self.b.id)
        if self.b.line_dist > 140 or rng.random() > 1 / 6:
            return None
        best = None
        for face in self.faces[self.b.terraces.index(terrace)]:
            for e in face.edges:
                length = float(np.linalg.norm(e.b - e.a))
                if not (e.exterior and e.free) or e.mansard or length < 2:
                    continue
                middle = (e.a + e.b) / 2
                rank = (round((e.top_a + e.top_b) / 2, 1), -face.length)
                center = middle + e.n * (self.look.eave + 1.1)
                near_door = self.doorway is not None and np.linalg.norm(center - self.doorway) < 6
                if (best is None or rank < best[0]) and not near_door and not np.isfinite(self.solid_top(center, None)) and shapely.distance(shapely.Point(center), self.shell.street) > 3.2:
                    best = rank, face, middle, center
        if best is None:
            return None
        _, face, middle, center = best
        width = min(rng.uniform(4, 8), face.length * 0.7)
        inward = min(terrace.poly.area / face.length, 9) * rng.uniform(0.45, 0.85)
        self.shell.heap(center, face.dir, face.n, width)
        u = np.linspace(-0.5, 0.5, 8)
        torn = middle + face.dir * (u * width * 0.92)[:, None] - face.n * (inward * rng.uniform(0.72, 1.1, 8))[:, None]
        brim = middle + face.dir * (u[[-1, 0]] * width)[:, None] + face.n * 2
        return shapely.Polygon(np.vstack([torn, brim])).buffer(0)

    def dormer(self, terrace, face, s, width, y):
        sx = min(1.0, width / 2.4)
        if sx >= 0.62 and self.fits("dormer", face, s, y, sx, terrace):
            self.place("dormer", face.at(s), y, face.yaw, sx)

    def front(self):
        """The main face that looks towards the racing line carries the entrance."""
        line = self.world.line
        best, score = None, -1e9
        for faces in self.faces:
            for face in faces:
                if not face.main or face.bays < 1 or not any(e.walled and e.exterior for e in face.edges):
                    continue
                mid = face.at(face.length / 2)
                to = line[np.argmin(np.hypot(*(line[:, :2] - mid).T)), :2] - mid
                value = face.length * (1.5 + face.n @ to / max(np.linalg.norm(to), 1))
                if value > score:
                    best, score = face, value
        return best

    def compose(self):
        self.door_face = self.front()
        self.door_column = 0 if self.door_face is None else self.door_face.bays // 2
        self.shops = self.b.name == "bakery" or (self.b.style in ("slab", "stepped_block") and self.b.line_dist < 100 and self.look.seed % 3 != 0)
        faces = [f for per in self.faces for f in per if f.bays]
        self.stair_face = faces[(self.look.seed * 7) % len(faces)].index if faces else -1
        self.doorway = None
        for terrace, per in zip(self.b.terraces, self.faces):
            for face in per:
                for j in range(face.bays):
                    s = (j + 0.5) * face.length / face.bays
                    edge = next((e for e in face.edges if np.dot(e.a - face.a, face.dir) - 0.01 <= s <= np.dot(e.b - face.a, face.dir) + 0.01), None)
                    if edge is not None and edge.walled:
                        self.column(terrace, face, j, edge)
        self.downpipes()
        self.chimneys()
        self.eaves()
        self.fixtures()
        self.drifts()

    def downpipes(self):
        for terrace, per in zip(self.b.terraces, self.faces):
            for face in per:
                end_wall = self.sparse == 0 and not face.main
                if (not end_wall and (face.index + self.look.seed) % 5) or face.bays < 1 or face.length < 3:
                    continue
                s = face.length - 0.3
                edge = face.edges[-1]
                if not edge.walled or not edge.exterior or edge.mansard:
                    continue
                p = face.at(s)
                y = self.b.floor0 + STOREY * np.ceil((self.ground(p + face.n * 0.3) - 0.8 - self.b.floor0) / STOREY)
                top = float(terrace.roof.y(*p)) - 0.12
                y = max(self.ground(p + face.n * 0.3) + 0.08, min(y, self.ground(p) + 0.3))
                sections = max(1, round((top - y) / STOREY))
                rise = (top - y) / sections
                if rise > 0.7:
                    for i in range(sections):
                        self.place("downpipe", p, y + i * rise, face.yaw, 1.16, rise / STOREY)

    def chimneys(self):
        count = {"chalet": 1, "stepped_block": 2, "slab": 3, "round_tower": 2, "faceted_tower": 2, "service": 0}[self.b.style]
        service = self.b.style == "service"
        if service and self.sparse == 0 and self.b.poly.area > 140:
            count = 2 if self.b.poly.area < 430 else 4
        yaw = None
        for terrace in sorted(self.b.terraces, key=lambda t: -t.poly.area):
            core = terrace.poly.buffer(-(1.6 + terrace.inset))
            if count <= 0 or core.is_empty:
                continue
            face = self.faces[self.b.terraces.index(terrace)][0]
            yaw = face.yaw
            x0, z0, x1, z1 = core.bounds
            pts = self.rng.uniform((x0, z0), (x1, z1), (40, 2))
            pts = pts[shapely.contains_xy(core, pts[:, 0], pts[:, 1])]
            placed = []
            for p in pts:
                if len(placed) >= min(count, 2) or any(np.linalg.norm(p - q) < 4 for q in placed):
                    continue
                y = float(terrace.roof.y(*p))
                if self.solid_top(p, terrace) > y or self.b.line_dist < 6:
                    continue
                placed.append(p)
                self.stacks[id(terrace)].append((*p, 1.2))
                self.place("chimney", p, y - 0.05, yaw, 0.84 if service else 1.0, 0.76 if service else 1.15)
            count -= len(placed)
            self.pipes(terrace, core, placed)

    def pipes(self, terrace, core, placed):
        """Short vent pipes of kitchens and baths on the larger near roofs."""
        if self.b.line_dist > 90 or terrace.poly.area < 80:
            return
        rng = np.random.default_rng(8300 + self.b.id)
        x0, z0, x1, z1 = core.bounds
        for p in rng.uniform((x0, z0), (x1, z1), (int(rng.integers(2, 5)), 2)):
            y = float(terrace.roof.y(*p))
            if not shapely.contains_xy(core, *p) or self.solid_top(p, terrace) > y or any(np.linalg.norm(p - q) < 2.5 for q in placed):
                continue
            self.stacks[id(terrace)].append((*p, 0.3))
            self.shell.pipe(p, y, rng.uniform(0.75, 1.15), rng.uniform(0.2, 0.34))

    def eaves(self):
        if self.b.line_dist > 320:
            return
        for per in self.faces:
            for face in per:
                for e in face.edges:
                    length = float(np.linalg.norm(e.b - e.a))
                    if not (e.walled and e.free) or e.mansard or abs(e.top_a - e.top_b) > 0.12 or length < 1.0:
                        continue
                    n = max(1, int(np.ceil(length / 3.25)))
                    y = (e.top_a + e.top_b) / 2 - self.look.fascia - 0.005
                    sunny = float(e.n @ SUN) > 0.15
                    for i in range(n):
                        p = e.a + (e.b - e.a) * (i + 0.5) / n
                        self.place("rafters", p, y, face.yaw, length / n / 3.2)
                        if sunny and self.rng.random() < 0.6:
                            name = "icicles" if self.rng.random() < 0.5 else "icicles_b"
                            self.place(name, p + e.n * (self.look.eave + 0.04), y + 0.02, face.yaw, length / n / 3.2)
                        elif self.sparse == 0 and self.rooms.random() < 0.34:
                            self.place("icicles_b", p + e.n * self.look.eave, y + 0.04, face.yaw,
                                       length / n * self.rooms.uniform(0.13, 0.27), self.rooms.uniform(0.44, 1.28), self.rooms)

    def fixtures(self):
        """Vents, meter boxes and their cables on the calm end walls."""
        if self.b.line_dist > 160:
            return
        for per in self.faces:
            for face in per:
                if face.main or face.length < 3.4:
                    continue
                s = float(self.rng.uniform(1.2, max(1.3, face.length - 2.2)))
                if self.b.name == "plaster_house":
                    s = face.length / 2
                p = face.at(s)
                if self.b.line_dist < 60:
                    self.lean("prop_logs", face, face.length - 1.6 if s < face.length / 2 else 1.5, 0.45)
                floor0 = self.b.floor0
                y = floor0 + STOREY * np.ceil((self.ground(p + face.n * 0.4) - 0.6 - floor0) / STOREY)
                if y + 2.8 < self.b.top - 0.4:
                    self.place("meter" if self.rng.random() < 0.5 or self.b.name == "plaster_house" else "vent", p, y, face.yaw)

    def drifts(self):
        for per in self.faces:
            run = []
            for face in per:
                for e in [*face.edges, None]:
                    if e is not None and e.walled and e.exterior and not e.mansard:
                        if run and (run[-1].n @ e.n < 0.75 or np.linalg.norm(run[-1].b - e.a) > 0.05):
                            self.shell.drift(run, self.doorway)
                            run = []
                        run.append(e)
                    elif e is not None and run:
                        self.shell.drift(run, self.doorway)
                        run = []
            if run:
                self.shell.drift(run, self.doorway)
