from math import atan2, cos, degrees, sin

import numpy as np

from lib import Mesh, ry

IRON = ('metal', '382e23')
SNOW = ('snow', 'f5f8fd')


def barn():
    m = Mesh(1948)
    rng = m.rng

    def timber():
        return 'timber', rng.choice(['a27e63', 'ba977e', 'd6b18f', 'd9bd9c', '977e6b', 'dbb693'])

    def plank(at, size, rot=None, bevel=0.009, mat=None):
        m.box(at, size, 'decals', rot, bevel, mat=mat or timber())

    def beam(a, b, width, height):
        m.beam(a, b, width, height, 'decals', mat=timber())

    pitch = atan2(2.4, 3.4)
    for side in [-1, 1]:
        x = side * 3.4
        cuts = [0] + [i * 0.16 + rng.uniform(-0.009, 0.009) for i in range(1, 100)] + [16]
        for i, (a, b) in enumerate(zip(cuts, cuts[1:])):
            y = (a + b) / 2
            gap = rng.uniform(0.014, 0.021) if i % 11 == 6 else rng.uniform(0.004, 0.009)
            tint = rng.choice(['938884', 'cab5a3', 'b49c89', 'c79e83', 'c9b7aa', 'a6978f', 'af937e'])
            plank((x + rng.uniform(-0.004, 0.004), y, 2.04), (0.028, b - a - gap, 6.4), bevel=0.004, mat=('timber', tint))
            if i and rng.random() < 0.55:
                top = rng.uniform(0.18, 0.51) + 0.12 * sin(a * 3)
                width = rng.uniform(0.011, 0.028)
                rows = []
                for t in [0, 0.42, 0.78, 0.93, 1]:
                    w = width * (1.14 - t) * rng.uniform(0.7, 1.4)
                    rows.append([(x + side * d, a + u * w, -0.06 + t * (top + 0.06)) for d, u in
                                 [(-0.018, 0.55), (0.016, 1), (0.018 + w * 0.6, 0), (0.016, -1), (-0.018, -0.55)]])
                m.grid(rows, 'cream', mat=SNOW, flip=side < 0)
            for z in (0.845, 3.67):
                m.rod((x + 0.039 * side, y, z), (x + 0.047 * side, y, z), 0.012, 'iron', sides=7, mat=IRON)
        for y in [0.09, 4, 8, 12, 15.91]:
            plank((x, y, 2.12), (0.092, 0.204, 6.65))
            plank((x, y, 0.66), (0.099, 0.214, 0.128), mat=IRON)
            if y > 14:
                continue
            beam((x, y, 1.14), (x, y + 3.86, 4.72), 0.09, 0.17)
        for z in [0.847, 3.665, 4.98]:
            plank((x, 8, z), (0.082, 16, 0.142))
        angle = ry(side * degrees(pitch))
        for i in range(17):
            u = (i + 0.5) * 3.8 / 17
            plank((side * u, 8, 7.64 - u * 2.4 / 3.4), (3.8 / 17 / cos(pitch) - 0.004, 17.17, 0.106), angle)
        for y in [-0.482, 0.15, 2, 4, 6, 8, 10, 12, 14, 15.85, 16.482]:
            beam((0, y, 7.392), (side * 3.79, y, 7.392 - 3.79 * 2.4 / 3.4), 0.148, 0.174)
        for x0 in [1.77, 3.49]:
            plank((side * x0, 8, 7.235 - x0 * 2.4 / 3.4), (0.22, 17.203, 0.205))
        roof = []
        for u, z in [(-0.017, -0.006), (1.16, 0), (2.52, 0), (3.6, 0), (3.758, 0), (3.807, -0.058),
                     (3.815, -0.145), (3.756, -0.242), (3.616, -0.304), (0, -0.307)]:
            row = []
            for i, y in enumerate(np.linspace(-0.583, 16.583, 63)):
                overhang = (0.029 * sin(5.31 * y) + rng.uniform(-0.016, 0.016)) if u > 3.6 else 0
                row.append((side * (u + overhang), y, 8 - u * 2.4 / 3.4 + z + rng.uniform(-0.009, 0.009)))
            roof.append(row)
        m.grid(roof, 'cream', mat=SNOW, flip=side < 0, angle=72)
        for edge in [0, -1]:
            m.add([row[edge] for row in roof], [list(range(len(roof)))[::side if edge else -side]],
                  [np.zeros((len(roof), 2))], SNOW)
        for y in rng.uniform(-0.38, 16.37, 81):
            length = rng.uniform(0.07, 0.29) * (1 + 0.6 * cos(3.4 * y))
            m.tube([(3.761 * side, y, 5.18), (3.773 * side, y, 5.116), (3.787 * side, y, 5.115 - length)],
                   [0.027, 0.024, 0.002], 5, 'cream', mat=('ice', 'c3d6de'), caps=False)
        for sign in [-1, 1]:
            rows = []
            for y in np.linspace(-0.51, 16.51, 96):
                h = 0.207 + 0.108 * cos(y * 1.48) + 0.066 * sin(3.2 * y) + rng.uniform(-0.015, 0.015)
                h *= min(1, (8.51 - abs(y - 8)) * 1.62)
                rows.append([(x + sign * u * (0.198 + h * 1.71), y, t * h - (0.16 if u == 1 else 0))
                             for u, t in [(0, 1), (0.16, 0.89), (0.38, 0.48), (0.65, 0.137), (0.86, 0.024), (1, 0)]])
            m.grid(rows, 'cream', mat=SNOW, flip=sign > 0)
    for y in [0, 4, 8, 12, 16]:
        plank((0, y, 5.319), (6.841, 0.098 if y in [0, 16] else 0.217, 0.238))
        plank((0, y, 6.415), (0.18, 0.192, 2.032))
        for side in [-1, 1]:
            beam((side * 2.851, y, 5.42), (0, y, 6.982), 0.129, 0.152)
    for y, s in [(0, -1), (16, 1)]:
        for i in range(30):
            x = (i - 14.5) * 0.214
            top = 7.62 - abs(x) * 2.4 / 3.4
            plank((x, y, (top + 5.39) / 2), (0.205, 0.078, max(0.08, top - 5.39)))
        for side in [-1, 1]:
            for i in range(5):
                plank((side * (0.109 + i * 0.193), y + s * 0.119, 6.09), (0.187, 0.077, 1.42), mat=('timber', 'cc7050'))
            beam((side * 0.876, y + 0.18 * s, 5.567), (side * 0.112, y + 0.18 * s, 6.597), 0.067, 0.093)
            for z in [5.543, 6.646]:
                plank((side * 0.535, y + s * 0.183, z), (1.086, 0.047, 0.088), mat=IRON)
                for x in [0.317, 0.776, 1.02]:
                    m.rod((side * x, y + s * 0.18, z), (side * x, y + s * 0.225, z),
                          0.026, 'iron', sides=6, mat=('chrome', '8e8170'))
        plank((0, y + s * 0.117, 6.895), (2.056, 0.226, 0.14))
        m.tube([(u, y + s * 0.18, 5.407 + 0.009 * cos(u * 12)) for u in np.linspace(-1.111, 1.111, 17)],
               [0.016, 0.052, 0.061, 0.054, 0.042, 0.038, 0.029, 0.03, 0.037, 0.05, 0.052, 0.043, 0.035, 0.026, 0.032, 0.026, 0.009],
               8, 'cream', mat=SNOW)
    return m
