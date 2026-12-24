import random
from math import cos, exp, hypot, pi, sin, tau
from pathlib import Path

import bmesh
import bpy

BLACK, GOLD, RED, EYE = 0, .33, .66, 1
BODY, TAIL, LEGS, WING = 0, .25, .5, 1
VANE = [(0, .3), (.3, .86), (.62, 1), (.84, .97), (.93, .83), (.98, .5), (1, .16)]
FINGER = [(0, .4), (.28, 1), (.46, .92), (.6, .68), (.78, .64), (.91, .58), (.97, .4), (1, .1)]
PRIMARIES = [
    ((174, 40), (226, -80), 17, 0), ((181, 43), (257, -71), 17, 0), ((188, 46), (289, -57), 17, 0), ((195, 49), (321, -38), 16.5, .2),
    ((202, 52), (354, -13), 16, .75), ((209, 55), (381, 17), 15.5, 1), ((216, 58), (397, 47), 15, 1), ((223, 61), (398, 77), 14, 1),
    ((230, 64), (376, 101), 13, 1), ((236, 67), (315, 104), 10.5, .8),
]


def rounded(rows, steps):
    out = []
    for i in range(len(rows) - 1):
        a, b, c, d = (rows[min(max(i + k, 0), len(rows) - 1)] for k in (-1, 0, 1, 2))
        for s in range(steps):
            t = s / steps
            out.append([.5 * (2 * q + (r - p) * t + (2 * p - 5 * q + 4 * r - w) * t * t + (3 * q - p - 3 * r + w) * t ** 3) for p, q, r, w in zip(a, b, c, d)])
    return out + [list(rows[-1])]


def camber(x, y):
    back = max(0, 66 - y) / 146
    return 15 - 15 * back * back + 5 * exp(-((x - 175) / 80) ** 2)


class Bird:
    def __init__(self, fine):
        self.fine = fine
        self.points, self.faces, self.parts, self.across, self.paint = [], [], [], [], []
        self.dice = random.Random(5)

    def vertex(self, x, y, z, part, flex, u, v, shade=.5, cover=1, colour=BLACK):
        self.points.append((x * .001, y * .001, z * .001))
        self.parts.append((part, flex))
        self.across.append((u, v))
        self.paint.append((shade, cover, colour, 1))
        return len(self.points) - 1

    def skin(self, rows):
        for a, b in zip(rows, rows[1:]):
            for j in range(len(a) - 1):
                self.faces.append((a[j], a[j + 1], b[j + 1], b[j]))

    def tube(self, rings, count, part=BODY, colour=BLACK, side=0, scale=0):
        rows = []
        for x, y, z, w, h in rings:
            rows.append([self.vertex(x + w * cos(tau * j / count), y, z + h * sin(tau * j / count) * (1 if sin(tau * j / count) > 0 else 1.06), part, 0, j / count * scale, y, colour=colour) for j in range(count + 1)])
        self.skin(rows)
        self.faces += [tuple(reversed(rows[0][:-1])), tuple(rows[-1][:-1])]

    def feather(self, side, start, end, width, level, part, narrow=0, cover=1, curve=.35, sag=0, free=0, soft=1):
        x, y = start
        dx, dy = end[0] - x, end[1] - y
        size = hypot(dx, dy)
        shade = self.dice.random()
        steps = 10 if self.fine else 3
        rows = []
        for k in range(steps):
            t = 1 - (1 - k / (steps - 1)) ** 1.7
            row = []
            for j in ((-1, -.5, 0, .5, 1) if self.fine and cover > .8 else (-1, 0, 1)):
                breadth = sum((1 - narrow, narrow)[i] * self.reach(shape, t) for i, shape in enumerate((VANE, FINGER)))
                lean = .78 if j < 0 and part == WING else 1
                d = (j * breadth * lean * width + curve * t * (1 - t) * width) / size
                px, py = x + dx * t - dy * d, y + dy * t + dx * d
                z = level + (camber(px, py) if part == WING else 0) - abs(j) ** 2 * width * .13 * breadth - j * width * .1 - sag * t * t
                row.append(self.vertex(side * px, py, z, part, max(0, (t - free) / (1 - free)) * soft if free else 0, j, t, shade, cover))
            rows.append(row if side > 0 else row[::-1])
        self.skin(rows)

    @staticmethod
    def reach(shape, t):
        for (a, p), (b, q) in zip(shape, shape[1:]):
            if t <= b:
                return p + (q - p) * (t - a) / (b - a)
        return shape[-1][1]

    def body(self):
        rings = rounded([
            (0, -114, 4, 5, 3), (0, -96, 3, 18, 10), (0, -70, 1, 29, 19), (0, -38, -2, 38, 30), (0, -4, -4, 43, 36), (0, 28, -3, 42, 37),
            (0, 52, 3, 35, 32), (0, 72, 10, 28, 27), (0, 88, 16, 24, 24), (0, 102, 19.5, 22, 22), (0, 114, 20, 19.5, 19.5), (0, 125, 18.5, 14.5, 15), (0, 133, 16.5, 8, 9), (0, 136, 16, 4, 5),
        ], 3 if self.fine else 1)
        self.tube(rings, 22 if self.fine else 9, scale=1)
        bill = [(0, 129, 16, 6, 6.4), (0, 137, 16.6, 5.2, 5.8), (0, 147, 16, 4, 4.8), (0, 156, 14, 2.6, 3.2), (0, 162, 11.5, .8, 1)]
        self.tube(rounded(bill, 2) if self.fine else bill[::2], 8 if self.fine else 4, colour=GOLD)

    def legs(self):
        n = 6 if self.fine else 3
        for side in (-1, 1):
            leg = [(side * 14, -40, -34, 6, 5), (side * 14, -56, -30, 2.6, 2.4), (side * 13, -84, -17, 2.2, 2.2), (side * 13, -92, -15, 3.2, 3)]
            self.tube(leg if self.fine else leg[::2], n, LEGS, RED)
            if self.fine:
                self.tube([(side * 19.4, 116 + y, 24.5, r, r) for y, r in [(-3.4, .6), (-2, 2.7), (0, 3.4), (2, 2.7), (3.4, .6)]], 8, colour=EYE)
                for j in (-1, 0, 1):
                    self.tube([(side * 13 + j * 2, -90, -15, 1.7, 1.7), (side * 13 + j * 6, -103, -18, 1.6, 1.6), (side * 13 + j * 6, -106, -25, 1.3, 1.3), (side * 13 + j * 5, -100, -29, .5, .5)], 5, LEGS, RED)

    def wing(self, side):
        rows = []
        spans = [18, 45, 80, 118, 152, 178, 204, 226, 243] if self.fine else [18, 80, 178, 243]
        for x in spans:
            front = 62 + 13 * exp(-((x - 178) / 46) ** 2) - max(0, 50 - x) * .4
            depth = 17 - x * .052
            chord = 78 - x * .14
            section = [(0, 0), (.05, .55), (.2, 1), (.5, .8), (1, .1), (.6, -.42), (.25, -.6), (.05, -.4), (0, 0)] if self.fine else [(0, 0), (.25, 1), (1, .1), (.3, -.6), (0, 0)]
            row = [self.vertex(side * x, front - t * chord, camber(x, front - t * chord) - 4 + h * depth * .62, WING, 0, h, t, .5, .1) for t, h in section]
            rows.append(row if side < 0 else row[::-1])
        self.skin(rows)
        self.faces += [tuple(rows[0][:-1]), tuple(reversed(rows[-1][:-1]))]

        for i, (root, tip, width, narrow) in enumerate(PRIMARIES):
            self.feather(side, root, tip, width * 1.12, -i * .25, WING, narrow, free=.36 + .02 * i, sag=2)
        count = 11 if self.fine else 6
        for i in range(count):
            x = 168 - i * 142 / (count - 1)
            self.feather(side, (x, 34), (x + 24 - 14 * i / count + self.dice.uniform(-2, 2), -84 - 5 * sin(pi * i / count) + self.dice.uniform(-2.5, 2.5)), 13.5 * 11 / count, .4, WING, free=.55, sag=1, soft=.4)
        if not self.fine:
            return
        for face in (1, -1):
            for i, (root, tip, _, _) in enumerate(PRIMARIES[:9]):
                share = .37 - i * .008
                self.feather(side, (root[0] - 6, root[1] + 8), (root[0] + (tip[0] - root[0]) * share, root[1] + (tip[1] - root[1]) * share), 12.5, 3.4 * face - 1, WING, cover=.6)
            for i in range(11):
                x = 172 - i * 14.6
                self.feather(side, (x, 54), (x + 14, -17 + self.dice.uniform(-2, 2)), 14.5, 3.6 * face - (face < 0), WING, cover=.6)
            for i in range(13):
                x = 184 - i * 12.6
                self.feather(side, (x, 62), (x + 8, 17 + self.dice.uniform(-3, 3)), 13, 6.4 * face - (face < 0) * 1.5, WING, cover=.4)
        for i in range(3):
            self.feather(side, (184 + i * 3, 72 - i * 2), (222 + i * 7 - i * i * 6, 74 - i * 9), 6.5, 7 - i, WING, cover=.7)

    def tail(self):
        for side in (-1, 1):
            for i in range(5, -1, -1):
                x = 4 + i * 9.6
                self.feather(side, (x * .28, -78), (x, -219 + i * i * 1.25), 10.8, 5 - i * 1.3, TAIL, curve=.12, sag=5, free=.3, soft=.4)
            if self.fine:
                for face in (1, -1):
                    for i in range(4):
                        self.feather(side, (3 + i * 4, -72), (3 + i * 7, -134 + i * 6), 10, 9 * face - i * 1.2, TAIL, cover=.6, curve=.1, sag=3 * face)

    def mesh(self, name):
        self.tail()
        self.body()
        self.legs()
        for side in (-1, 1):
            self.wing(side)
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(self.points, [], self.faces)
        for layer, values in (('Part', self.parts), ('Vane', self.across)):
            uv = mesh.uv_layers.new(name=layer)
            for loop in mesh.loops:
                u, v = values[loop.vertex_index]
                uv.data[loop.index].uv = (u, 1 - v)
        colours = mesh.color_attributes.new(name='Color', type='FLOAT_COLOR', domain='POINT')
        for i, c in enumerate(self.paint):
            colours.data[i].color = c
        shape = bmesh.new()
        shape.from_mesh(mesh)
        bmesh.ops.triangulate(shape, faces=[f for f in shape.faces if len(f.verts) > 4])
        bmesh.ops.dissolve_degenerate(shape, dist=1e-6, edges=shape.edges)
        shape.to_mesh(mesh)
        shape.free()
        for poly in mesh.polygons:
            poly.use_smooth = True
        mesh.calc_loop_triangles()
        bird = bpy.data.objects.new(name, mesh)
        bpy.context.scene.collection.objects.link(bird)
        bpy.context.view_layer.update()
        print(name, len(mesh.loop_triangles), len(mesh.vertices), [round(v, 3) for v in bird.dimensions])


bpy.ops.wm.read_factory_settings(use_empty=True)
Bird(True).mesh('Chough')
Bird(False).mesh('Distant')
out = Path(__file__).resolve().parents[2] / 'public/models/chough.glb'
bpy.ops.export_scene.gltf(filepath=str(out), export_yup=True, export_vertex_color='ACTIVE', export_materials='NONE')
print(out.stat().st_size)
