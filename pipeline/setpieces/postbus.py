from math import pi, sin, cos
import numpy as np

from lib import Mesh, vec, rx, rz

MAIL = ('mail', 'ffb315')
IVORY = ('paint', 'f0e7c9')
POLISH = ('chrome', 'd5d7d4')
SEAL = ('rubber', '242322')
OXIDE = ('paint', '802f20')
SNOW = ('snow', 'f3f7fb')
STEEL = ('metal', '555150')
BLACK = ('metal', '141715')


def rounded(w, d, r):
    return np.array([(sx * (w / 2 - r) + r * cos(a), sy * (d / 2 - r) + r * sin(a))
                     for i, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1)))
                     for a in np.linspace(i * pi / 2, (i + 1) * pi / 2, 5)])


def shell(m, profile, mat, close=False):
    rows = [[(x, y, z) for x, y in rounded(w, d, r)] for z, w, d, r in profile]
    m.grid([row + row[:1] for row in rows], 'cream', mat=mat, flip=True, angle=55)
    if close:
        m.add(rows[-1], [list(range(20))], [np.zeros((20, 2))], mat)


def pane(m, glass, centre, w, h, angle, vent=False):
    rot = rz(angle)
    def pt(x, y, z):
        return rot @ vec(x, y, z) + centre
    def rim(e, depth):
        return [pt(x, depth, z) for x, z in rounded(w - e * 2, h - e * 2, 0.112 - e)]
    for mat, steps in [(MAIL, [(0, 0.031), (0, 0), (0.046, -0.004)]),
                       (SEAL, [(0.045, 0.012), (0.052, -0.015), (0.079, -0.013), (0.091, 0.005)])]:
        loops = [rim(e, d) for e, d in steps]
        m.grid([p + p[:1] for p in loops], 'cream', mat=mat, flip=True)
    edge = rim(0.085, 0.002)
    glass.add(edge, [list(range(20))], [[(x / (w - 0.17) + 0.5, z / (h - 0.17) + 0.5)
                                         for x, z in rounded(w - 0.17, h - 0.17, 0.027)]], ('glass', '8ea0a6'))
    if vent:
        for mat, t, height in [(SEAL, 0.043, 0), (POLISH, 0.013, 0.018)]:
            m.box(pt(0, -height, h / 2 - 0.321), (w - 0.12, t, t), 'iron', rot, 0, mat=mat)
        m.box(pt(0.12, -0.012, h / 2 - 0.2), (0.036, 0.05, 0.2), 'iron', rot, 0, mat=POLISH)


def curtains(m, x, side, w):
    for hand in [-1, 1]:
        spread = m.rng.uniform(0.13, 0.37)
        rows = []
        for t in [0, 0.1, 0.36, 0.66, 0.86, 1]:
            width = spread * (1 - 0.56 * sin(pi * t)) + 0.055
            rows.append([(x + hand * (w * 0.5 - u * width),
                          side * (1.142 + 0.039 * sin(u * 24 + t) + 0.02 * t),
                          1.292 + t * 1.116 + 0.024 * cos(u * 11) * (1 - t))
                         for u in np.linspace(0, 1, 14)])
        m.grid(rows, 'knit', mat=('cloth', 'bb6941'), flip=side * hand > 0, angle=90)


def wheels(m, side, x):
    at = (x, side * 1.025, 0.271)
    rot = rx(-90 * side)
    for mat, profile in [
        (SEAL, [(0, -0.17), (0.43, -0.17), (0.488, -0.13), (0.503, -0.092), (0.503, 0.09),
                (0.48, 0.138), (0.41, 0.157), (0.325, 0.15), (0.27, 0.12), (0, 0.12)]),
        (STEEL, [(0.318, 0.145), (0.308, 0.166), (0.282, 0.155), (0.26, 0.124), (0, 0.123)]),
        (POLISH, [(0.18, 0.12), (0.169, 0.161), (0.116, 0.177), (0.102, 0.2), (0, 0.205)])]:
        m.lathe(profile, 32, 'iron', at, rot, mat=mat)
    for a in np.arange(10) * pi / 5:
        for r, d, mat, depth in [(0.223, 0.041, BLACK, 1.156), (0.139, 0.015, STEEL, 1.211)]:
            p = vec(x + r * cos(a), side * depth, 0.271 + r * sin(a))
            m.rod(p, p - vec(0, side * 0.018, 0), d, 'iron', 7, mat=mat)
    arch = [(x + 0.573 * cos(a), side * 1.231, 0.275 + 0.573 * sin(a)) for a in np.linspace(-0.19, pi + 0.19, 23)]
    m.tube(arch, 0.025, 6, 'iron', mat=SEAL)


def blind(m, at, angle, size):
    rot = rz(angle)
    m.box(at, (size * 7.6, 0.031, size * 1.39), 'iron', rot, 0.009, mat=BLACK)
    glyphs = {'L': [[(0, 1), (0, 0), (0.52, 0)]], 'A': [[(0, 0), (0.3, 1), (0.6, 0)], [(0.12, 0.38), (0.48, 0.38)]],
              'V': [[(0, 1), (0.3, 0), (0.6, 1)]], 'I': [[(0.26, 1), (0.26, 0)]],
              'E': [[(0.52, 1), (0, 1), (0, 0), (0.52, 0)], [(0, 0.51), (0.44, 0.51)]]}
    for i, c in enumerate('LA VEILLE'):
        for path in glyphs.get(c, []):
            pts = [rot @ vec((x - 3.43 + i * 0.79) * size, -0.035, (z - 0.5) * size) + at for x, z in path]
            for a, b in zip(pts, pts[1:]):
                d = np.cross(b - a, rot[:, 1])
                d *= 0.068 * size / np.linalg.norm(d)
                m.grid([[a - d, b - d], [a + d, b + d]], 'cream', mat=IVORY, flip=True)


def boards(m):
    for side in [-1, 1]:
        x = 4.45 * side
        for u in [x - 0.74, x + 0.74]:
            m.rod((u, 0.36, 2.64), (u, 0.36, 5.98), 0.054, 'iron', mat=('paint', 'cc9753'))
            m.rod((u, 0.36, 3.93), (u, -0.84, 2.64), 0.028, 'iron', mat=STEEL)
            for z in [3.28, 3.88, 5.86]:
                m.rod((u, 0.36, z), (u, 0.36, z + 0.075), 0.062, 'iron', mat=OXIDE)
        for i in range(6):
            z = 4.92 + (i - 2.5) * 0.3
            m.box((x, 0.279, z), (1.96, 0.06, 0.292), 'iron', bevel=0.006, mat=('paint', '0647a5'))
            for u in [x - 0.74, x + 0.74]:
                m.rod((u, 0.257, z), (u, 0.234, z), 0.027, 'iron', 6, mat=POLISH)
            rows = [[(x + side * (u - abs(h - 4.92) * 0.93), 0.243, h)
                     for h in [max(4.17, z - 0.146), min(5.67, z + 0.146)]] for u in [-0.02, 0.74]]
            m.grid(rows, 'cream', mat=('paint', 'fffdf3'), flip=side < 0)


def snowpack(m):
    profile = [(-1.08, 2.62), (-1.219, 2.732), (-1.244, 2.886), (-1.215, 2.963),
               (-1.147, 3.018), (-1, 3.059), (-0.73, 3.086), (-0.35, 3.096), (0.41, 3.097),
               (0.94, 3.084), (1.171, 3.032), (1.234, 2.956), (1.22, 2.719), (1.08, 2.62)]
    sheets = []
    rng = np.random.default_rng(48)
    for x in sorted([*np.linspace(-5.38, 5.38, 115), 1.29, 1.32, 1.34, 3.848, 3.89]):
        end = max(0, (abs(x) - 5.07) / 0.31)
        sag = np.interp(x, [-5.4, -4, -3, -2.2, -1.8, -0.3, 0.75, 1.6, 2.8, 3.9, 5.4],
                        [0.01, 0.04, 0.18, 0.05, 0.02, 0.09, 0.23, 0.07, 0.02, 0.14, 0])
        cut = np.interp(x, [3.83, 3.89, 4.24, 4.62, 4.8, 5.38], [0, 0.24, 0.3, 0.57, 0.48, 0.96])
        crack = max(0, 1 - abs(x - 1.32) * 19)
        row = []
        for y, z in profile:
            lip = max(0, -y / 1.24)
            edge = lip**4
            split = crack * max(0, min(1, -y + 0.31))
            row.append((x * (1 - end**3 * 0.034 * (y / 1.25)**6) - 0.24 * edge * (1 - end) + 0.034 * sin(y * 9),
                        y * (1 - 0.09 * end**2) + cut * lip + (rng.uniform(-0.016, 0.016) - 0.17 * sag) * edge,
                        z - sag * edge - split * 0.24 - 0.081 * end**3 + 0.023 * sin(2.7 * y + x)
                        + (rng.normal(0, 0.021) + 0.03 * sin(5 * x)) * edge))
        sheets.append(row)
    m.grid(sheets, 'cream', mat=SNOW, angle=65)
    for i in [0, -1]:
        m.add(sheets[i], [list(range(len(profile)))[::-1 if i else 1]], [np.zeros((len(profile), 2))], SNOW)


def coach():
    m, glass = Mesh(1978), Mesh()
    box = lambda p, s, mat, b=0, rot=None: m.box(p, s, 'iron', rot, b, mat=mat)
    shell(m, [(0.86, 10.71, 2.459, 0.155), (1.175, 10.747, 2.471, 0.159),
              (1.27, 10.704, 2.451, 0.141), (1.32, 10.66, 2.43, 0.14)], MAIL)
    shell(m, [(1.095, 10.764, 2.489, 0.157), (1.145, 10.77, 2.492, 0.16)], OXIDE)
    for z in [0.85, 1.144, 1.291]:
        shell(m, [(z, 10.752, 2.469, 0.169), (z + 0.011, 10.79, 2.508, 0.169),
                  (z + 0.036, 10.79, 2.508, 0.169), (z + 0.044, 10.756, 2.471, 0.169)], POLISH)
    shell(m, [(2.296, 10.66, 2.446, 0.148), (2.509, 10.722, 2.487, 0.181)], MAIL)
    shell(m, [(2.49, 10.723, 2.48, 0.181),
              (2.585, 10.694, 2.45, 0.18), (2.675, 10.56, 2.31, 0.18), (2.702, 10.34, 2.14, 0.25)], IVORY, True)
    shell(m, [(2.456, 10.735, 2.49, 0.18), (2.49, 10.764, 2.51, 0.18)], POLISH)
    snowpack(m)
    box((0, 0, 0.352), (10.24, 1.817, 1.095), BLACK)
    box((0, 0, 0.944), (10.56, 2.421, 0.331), SEAL)
    box((0, 0, 2.46), (10.54, 2.375, 0.139), ('paint', '8a7d6a'))
    for side in [-1, 1]:
        for x in [-3.12, 3.16]:
            wheels(m, side, x)
            shape = [(-0.625, 0.104), (-0.625, 0.88), (0.625, 0.88), (0.625, 0.104)]
            shape += [(0.565 * cos(t), 0.275 + 0.565 * sin(t)) for t in np.linspace(-0.27, pi + 0.27, 20)]
            m.extrude(shape, 0.047, 'cream', (x, side * 1.202, 0), bevel=0.004, mat=MAIL)
        for i, (a, b) in enumerate([(-5.235, -3.745), (-2.495, -1.296), (-1.29, -0.08), (-0.074, 1.2),
                                    (1.206, 2.535), (3.785, 5.212)]):
            x = (a + b) / 2
            box((x, side * 1.18, 0.5), (b - a, 0.094, 0.779), MAIL, 0.019)
            box((x, side * 1.211, 0.141), (b - a, 0.056, 0.068), STEEL, 0.01)
            if 0 < i < 5:
                box((x, side * 1.23, 0.751), (0.158, 0.022, 0.046), SEAL)
                box((x, side * 1.245, 0.749), (0.123, 0.019, 0.022), POLISH)
        for i in range(10):
            box((-4.495, side * 1.232, 0.329 + i * 0.048), (1.034, 0.013, 0.024), STEEL)
        for i in range(7):
            x = -4.47 + i * 1.3
            pane(m, glass, (x, side * 1.221, 1.814), 1.31, 1.116, 90 + side * 90, True)
            box((x - 0.65, side * 1.217, 1.82), (0.124, 0.027, 1.121), MAIL, 0.009)
            curtains(m, x, side, 1.21)
        for i in range(11):
            x = -4.756 + i * 0.821
            box((x, side * 0.725, 1.315), (0.151, 0.764, 0.787), ('seat', '475150'), 0.064)
            box((x, side * 0.725, 1.637), (0.169, 0.646, 0.193), ('cloth', 'c0b697'), 0.042)
        for x in [-5.133, 3.987]:
            box((x, side * 1.191, 1.845), (0.123, 0.064, 1.162), MAIL, 0.02)
        for x in [-4.99, -2.442, 0.811, 3.85]:
            box((x, side * 1.239, 0.98), (0.136, 0.037, 0.063), ('paint', 'ee6e0c'), 0.012)
        if side == -1:
            for x in [4.286, 4.81]:
                box((x, -1.243, 0.72), (0.526, 0.039, 1.22), SEAL, 0.01)
                box((x, -1.263, 0.735), (0.473, 0.028, 1.183), MAIL, 0.011)
                box((x, -1.28, 0.821), (0.33, 0.018, 0.661), SEAL, 0.008)
                box((x, -1.289, 0.823), (0.269, 0.012, 0.602), ('glass', '334441'))
                pane(m, glass, (x, -1.233, 1.846), 0.53, 1.187, 0)
            blind(m, (3.325, -1.245, 2.168), 0, 0.141)
        else:
            pane(m, glass, (4.571, 1.22, 1.842), 1.165, 1.19, 180, True)
        for x in [-1, 1]:
            box((x * 5.223, side * 1.139, 1.817), (0.338, 0.122, 1.24), MAIL, 0.039, rz(-x * side * 44))
            box((x * 5.144, side * 1.192, 1.85), (0.157, 0.073, 1.18), MAIL, 0.023)
        pane(m, glass, (5.34, side * 0.541, 1.776), 1.095, 1.113, 90)
        m.rod((5.376, side * 0.18, 1.241), (5.395, side * 0.78, 1.82), 0.017, 'iron', mat=SEAL)
        m.rod((5.406, side * 0.43, 1.681), (5.406, side * 0.99, 1.924), 0.019, 'iron', mat=BLACK)
        for y in [0.726, 0.975]:
            m.lathe([(0.129, 0), (0.124, 0.046), (0.101, 0.061), (0.09, 0.045), (0, 0.057)],
                    16, ['iron'] * 4, (5.336, side * y, 0.681), rz(90) @ rx(90), mat=POLISH)
            m.lathe([(0.098, 0), (0.085, 0.009), (0.054, 0.022), (0, 0.028)], 18,
                    'iron', (5.39, side * y, 0.681), rz(90) @ rx(90), mat=('chrome', 'c3c4b7'))
            for groove in range(-3, 4):
                u = groove * 0.02
                h = (0.085**2 - u*u)**0.5
                m.rod((5.41, side * y + u, 0.681 - h), (5.41, side * y + u, 0.681 + h),
                      0.004, 'iron', 4, mat=IVORY)
        box((-5.366, side * 0.992, 0.746), (0.06, 0.158, 0.357), OXIDE, 0.022)
        box((5.369, side * 1.002, 0.968), (0.058, 0.199, 0.073), ('paint', 'fc7c0d'), 0.018)
    pane(m, glass, (-5.326, 0, 1.845), 2.18, 1.184, -90)
    blind(m, (5.372, 0, 2.413), 90, 0.176)
    for x in [-1, 1]:
        box((x * 5.262, 0, 0.512), (0.189, 2.397, 0.752), MAIL, 0.081)
        box((x * 5.011, 0, 0.017), (0.54, 2.261, 0.349), SEAL, 0.058)
        box((x * 5.315, 0, 0.301), (0.18, 2.465, 0.197), POLISH, 0.03)
        box((x * 5.383, 0, 0.302), (0.056, 2.329, 0.066), SEAL, 0.012)
    box((5.354, 0, 0.704), (0.044, 1.122, 0.473), SEAL, 0.014)
    for i in range(8):
        box((5.386, 0, 0.495 + i * 0.06), (0.022, 1.084, 0.017), POLISH)
    box((2.035, -0.998, 2.318), (0.281, 0.162, 0.202), STEEL, 0.032)
    box((2.035, -1.025, 2.211), (0.216, 0.125, 0.086), IVORY, 0.02)
    box((4.974, 0.568, 1.285), (0.419, 1.061, 0.284), STEEL, 0.066)
    box((4.37, 0.63, 1.41), (0.186, 0.582, 0.961), SEAL, 0.074)
    box((4.96, 0.588, 2.244), (0.266, 0.729, 0.055), STEEL, 0.014)
    m.rod((4.96, 0.652, 1.37), (4.791, 0.652, 1.618), 0.042, 'iron', mat=BLACK)
    m.tube([(4.791 + 0.17 * cos(t), 0.652 + 0.21 * sin(t), 1.618 + 0.117 * cos(t))
            for t in np.arange(18) * pi / 9], 0.019, 6, 'iron', mat=BLACK, closed=True)
    for i in range(9):
        box((5.203, 0.134 * (i - 4), 0.026), (0.041, 0.055, 0.248), STEEL, 0.011)
    for side in [-1, 1]:
        box((5.412, side * 0.856, 0.295), (0.067, 0.118, 0.253), SEAL, 0.018)
        for z in [0.41, 1.31]:
            m.tube([(5.393, side * u, z + 0.009 * sin(14 * u)) for u in np.linspace(0.17, 1.021, 13)],
                   [0.008, 0.018, 0.021, 0.023, 0.036, 0.046, 0.042, 0.036, 0.029, 0.033, 0.039, 0.024, 0.011],
                   7, 'cream', mat=SNOW)
    for side in [-1, 1]:
        bank = []
        for x in np.linspace(-5.55, 5.55, 74):
            base = -0.061 * x - 0.247 * side * 1.25
            bury = max(0, min(1, (2.832 - x) * 0.54))
            height = 0.114 + 0.164 * bury + 0.23 * np.exp(-((x + 2.95) / 1.115)**2) + 0.07 * sin(x * 1.71) + 0.018 * sin(x * 6.37)
            height *= min(1, (5.55 - abs(x)) * 1.84)
            width = 0.317 + 1.22 * height
            bank.append([(x + 0.18 * u, side * (1.19 + u * width), base + t * height - side * u * width * 0.25 - (0.18 if u == 1 else 0))
                         for u, t in [(0, 1), (0.12, 0.97), (0.22, 0.87), (0.41, 0.49), (0.65, 0.18), (0.88, 0.01), (1, 0)]])
        m.grid(bank, 'cream', mat=SNOW, flip=side < 0)
    boards(m)
    return m, glass

