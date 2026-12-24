from math import pi, sin, cos

import numpy as np

from lib import Mesh, vec
from postbus import rounded

STONE = ('stone', '8b8678')
WET = ('wet', '5a5751')
ICE = ('ice', '6faabd')
RIME = ('ice', 'afd1dd')
SNOW = ('snow', 'f7fbff')
BRONZE = ('chrome', '705337')


def pads(m):
    strap = ('rubber', '392726')
    for side in [-1, 1]:
        def at(x, y, z):
            return vec(side * (0.973 + x), -0.282 + y + x * 0.14, z)

        def rim(z, inset):
            return [at(x, y + 0.006 * sin(x * 23 + z * 5), z + 0.007 * cos(x * 7 + y))
                    for x, y in rounded(1.01 - inset, 0.46 - inset, 0.11)]

        rows = [rim(z, inset) for z, inset in [(0.996, 0.11), (1.08, 0.01), (1.21, 0.033), (1.29, 0),
                 (1.71, 0), (2.27, 0), (2.35, 0.033), (2.42, 0), (2.49, 0.036), (2.524, 0.128)]]
        red = ('paint', 'f12d14')
        m.grid([p + p[:1] for p in rows], 'cream', mat=red, flip=side > 0)
        m.add(rows[-1], [list(range(20))[::side]], [np.zeros((20, 2))], red)
        for z in [1.21, 2.35]:
            band = [rim(z + d, 0.004) for d in [-0.034, 0.034]]
            m.grid([p + p[:1] for p in band], 'iron', mat=strap, flip=side > 0)
            m.box(at(-0.28, -0.241, z), (0.101, 0.032, 0.078), 'iron', bevel=0.006, mat=('chrome', 'b8b6ac'))
        m.grid([[at(x - abs(z) * 0.86, -0.245, z + 1.78) for z in [-0.441, 0, 0.441]]
                for x in [0.007, 0.361]], 'cream', mat=('paint', 'fffef5'), flip=side < 0)
        m.rod(at(0.12, 0.27, 0.92), at(0.12, 0.27, 2.41), 0.052, 'iron', mat=strap)


def fountain():
    m = Mesh(1819)
    rng = m.rng

    def turn(profile, mat, n=64):
        m.lathe(profile, n, 'cream', mat=mat, angle=30)

    def point(a, r, z):
        return vec(r * cos(a), r * sin(a), z)

    def drip(a, r, top, h, radius):
        lean = rng.uniform(-0.13, 0.17) * h / r
        path = [point(a + lean * f, r + f * radius * 0.26, top - h * f) for f in [-0.05, 0.035, 0.15, 0.37, 0.79, 1]]
        m.tube(path, np.array([0.09, 0.97, 1.04, 0.57, 0.28, 0.078]) * radius, 6, 'cream',
               mat=RIME if rng.random() < 0.21 else ICE, angle=73, caps=False)

    def overflow(a, length, width):
        bend = rng.uniform(-0.13, 0.13) * length
        radius = rng.uniform(1.445, 1.487)
        profile = [(1.364, 1.109, 0.58), (1.429, 1.078, 0.98), (1.469, 1.006, 1),
                   (radius, 0.918, 0.98), (radius, 0.889 - length * 0.31, 0.89),
                   (radius + 0.005, 0.889 - length * 0.62, 0.69),
                   (radius + 0.013, 0.889 - length * 0.81, 0.4),
                   (radius + 0.014, 0.889 - length * 0.96, 0.12),
                   (radius + 0.013, 0.889 - length, 0.025)]
        rows = []
        for i, (r, z, scale) in enumerate(profile):
            lean = bend * (i / 8)**2 + 0.004 * sin(43 * a + i)
            rows.append([point(a + lean + width * scale * cos(t) / r,
                               r + scale * (0.051 + 0.006 * sin(3 * t + i * 0.7)) * sin(t),
                               z + 0.007 * cos(t * 2 + a)) for t in np.linspace(0, 2 * pi, 10)])
        m.grid(rows, 'cream', mat=ICE if rng.random() < 0.78 else RIME, flip=True, angle=78)

    turn([(1.41, -0.46), (1.409, 0.297), (1.34, 0.36), (1.341, 0.84), (1.443, 0.952), (0, 0.95)], WET)
    turn([(1.46, -0.37), (1.46, 0.16), (1.446, 0.21), (1.392, 0.226)], STONE)
    for i in range(22):
        rows = [[point(a, r, z) for a in np.linspace(i * pi / 11 + 0.0026, (i + 1) * pi / 11 - 0.0026, 5)]
                for r, z in [(1.335, 0.207), (1.401, 0.253), (1.401, 0.282), (1.365, 0.33),
                             (1.365, 0.73), (1.438, 0.799), (1.438, 0.831), (1.412, 0.854)]]
        m.grid(rows, 'cream', mat=('stone', rng.choice(['99968a', '847f73', 'ada696', '968e81'])), flip=True, angle=23)
    turn([(1.383, 0.836), (1.468, 0.859), (1.492, 0.891), (1.492, 1.008), (1.466, 1.04),
          (1.261, 1.04), (1.238, 1.013), (1.236, 0.961)], STONE)
    turn([(1.24, 0.983), (0.737, 1.007), (0.53, 1.058), (0, 1.073)], ICE)
    turn([(0.461, 0.961), (0.461, 1.166), (0.432, 1.191), (0.397, 1.193), (0.386, 1.261),
          (0.353, 1.272), (0.297, 1.389), (0.268, 1.765), (0.291, 1.811),
          (0.337, 1.827), (0.333, 1.877), (0.297, 1.909), (0.296, 2.084)], STONE, 12)
    turn([(0.292, 2.031), (0.376, 2.098), (0.46, 2.105), (0.47, 2.164), (0.451, 2.188),
          (0.395, 2.189), (0.351, 2.219), (0.321, 2.259), (0.2, 2.305), (0, 2.31)], STONE, 24)
    for a in np.arange(4) * pi / 2 + 0.081:
        m.rod(point(a, 0.23, 1.661), point(a, 0.326, 1.661), 0.124, 'iron', 12, mat=BRONZE)
        m.rod(point(a, 0.325, 1.661), point(a, 0.357, 1.661), 0.092, 'iron', 16, mat=BRONZE)
        m.rod(point(a, 0.669, 1.643), point(a, 0.669, 1.582), 0.069, 'iron', 16, mat=BRONZE)
        m.tube([point(a, r, z) for r, z in [(0.298, 1.66), (0.42, 1.673), (0.597, 1.702), (0.65, 1.669), (0.668, 1.601)]],
               0.051, 12, 'iron', mat=BRONZE)
        m.tube([point(a, r, z) for r, z in [(0.67, 1.62), (0.676, 1.562), (0.696, 1.471), (0.718, 1.223), (0.734, 1.034), (0.74, 0.99)]],
               [0.055, 0.074, 0.054, 0.076, 0.17, 0.235], 13, 'cream', mat=ICE)
        for i in range(8):
            drip(a + rng.uniform(-0.112, 0.112), rng.uniform(0.43, 0.662), 1.684, rng.uniform(0.127, 0.576), rng.uniform(0.018, 0.049))
    for i in range(34):
        a = rng.uniform(0, 2 * pi)
        drip(a, 0.452, 2.232, rng.uniform(0.081, 0.45), rng.uniform(0.016, 0.057))
    for centre, spread, height in [(-3, 0.21, 0.39), (-2.34, 0.14, 0.63), (-1.88, 0.08, 0.29),
                                    (-1.45, 0.26, 0.77), (-0.83, 0.055, 0.22), (-0.37, 0.14, 0.48),
                                    (0.27, 0.25, 0.78), (1.43, 0.1, 0.34), (2.12, 0.32, 0.6)]:
        overflow(centre, height, spread * 0.69)
        for i in range(int(24 * spread)):
            a = centre + spread * rng.uniform(-1, 1)
            overflow(a, height * rng.uniform(0.12, 0.87), rng.uniform(0.021, 0.083))
        for i in range(int(36 * spread)):
            a = centre + spread * rng.uniform(-1.42, 1.42)
            drip(a, 1.482, 1.048, rng.uniform(0.18, height + 0.22), rng.uniform(0.014, 0.041))
    for profile, seed, wobble in [([(0.421, 2.169), (0.489, 2.215), (0.502, 2.293), (0.477, 2.412),
                                    (0.36, 2.521), (0.194, 2.579), (0, 2.588)], 31, 0.018),
                                   ([(1.413, 1.01), (1.471, 1.048), (1.44, 1.128), (1.372, 1.173),
                                     (1.293, 1.173), (1.21, 1.129), (1.104, 1.007), (0.95, 0.988)], 4, 0.021)]:
        m.drift(vec(0, 0, 0), profile, 80, wobble, seed=seed)
        for k in range(len(m.mats) - 1, -1, -1):
            if m.mats[k] != 'snow':
                break
            m.mats[k] = SNOW
    bank = []
    for a in np.linspace(0, pi * 2, 86):
        h = 0.2 - 0.093 * sin(a) + 0.046 * cos(7 * a) + 0.019 * sin(17 * a)
        bank.append([point(a, r, h * u + r * (-0.123 * cos(a) - 0.084 * sin(a)) - (0.16 if u == 0 else 0))
                     for r, u in [(1.31, 1), (1.45, 0.93), (1.5 + h * 0.37, 0.58), (1.56 + h * 0.93, 0.17),
                                  (1.61 + h * 1.32, 0.038), (1.72 + h * 1.65, 0)]])
    m.grid(bank, 'cream', mat=SNOW, flip=True)
    pads(m)
    return m
