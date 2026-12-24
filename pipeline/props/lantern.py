import numpy as np

from lib import Mesh, vec, rx, noise3
from lift import decal_uv


def storm_lantern(m, at, scale=1.0, sides=16, guard=True):
    at = vec(*at)
    p = lambda x, y, z: at + vec(x, y, z) * scale
    turn = lambda profile, band, n=sides, **kw: m.lathe([(r * scale, z * scale) for r, z in profile], n, band, at, **kw)
    turn([(0.0, 0.0), (0.098, 0.0), (0.112, 0.008), (0.100, 0.022), (0.122, 0.034), (0.126, 0.066), (0.104, 0.092),
          (0.052, 0.102), (0.048, 0.118), (0.066, 0.122), (0.066, 0.136), (0.0, 0.136)], 'brass')
    turn([(0.056, 0.132), (0.082, 0.165), (0.096, 0.212), (0.092, 0.255), (0.072, 0.295), (0.055, 0.316)], 'brass',
         mat='lantern_glass', angle=70)
    turn([(0.0, 0.312), (0.066, 0.312), (0.082, 0.322), (0.080, 0.338), (0.052, 0.362), (0.046, 0.394),
          (0.078, 0.398), (0.080, 0.406), (0.058, 0.432), (0.022, 0.450), (0.020, 0.466), (0.0, 0.470)], 'brass')
    for side in (-1, 1):
        m.tube([p(side * 0.105, 0, 0.070), p(side * 0.142, 0, 0.108), p(side * 0.148, 0, 0.20),
                p(side * 0.140, 0, 0.300), p(side * 0.110, 0, 0.352), p(side * 0.050, 0, 0.374)],
               0.0145 * scale, 8, 'brass')
    if guard:
        for z, r in ((0.182, 0.106), (0.258, 0.108)):
            ring = [p(r * np.cos(a), r * np.sin(a), z) for a in np.linspace(0, 2 * np.pi, 19)[:-1]]
            m.tube(ring, 0.0038 * scale, 4, 'iron', closed=True)
        for a in (np.pi * 0.3, np.pi * 0.7, np.pi * 1.3, np.pi * 1.7):
            d = vec(np.cos(a), np.sin(a), 0)
            m.tube([p(*(d * r + vec(0, 0, z))) for r, z in
                    ((0.062, 0.130), (0.106, 0.182), (0.108, 0.258), (0.064, 0.320))], 0.0038 * scale, 4, 'iron',
                   caps=False)
    m.rod(p(0, -0.09, 0.108), p(0, -0.135, 0.108), 0.006 * scale, 'iron', 6)
    m.lathe([(0.0, -0.006 * scale), (0.022 * scale, -0.004 * scale), (0.022 * scale, 0.004 * scale),
             (0.0, 0.006 * scale)], 10, 'brass', p(0, -0.138, 0.108), rx(90))
    turn([(0.0, 0.136), (0.016, 0.136), (0.016, 0.152), (0.0, 0.152)], 'iron', 8)
    turn([(0.0, 0.151), (0.018, 0.162), (0.026, 0.182), (0.020, 0.205), (0.009, 0.232), (0.0, 0.262)], 'brass', 10,
         mat='flame', angle=75)
    return p(0, 0, 0.188)


def bail(m, at, scale, hook):
    at = vec(*at)
    p = lambda x, y, z: at + vec(x, y, z) * scale
    m.tube([p(-0.074, 0, 0.36), p(-0.135, 0, 0.45), p(-0.10, 0, 0.54), p(-0.02, 0, hook - 0.012),
            p(0, 0, hook), p(0.02, 0, hook - 0.012), p(0.10, 0, 0.54), p(0.135, 0, 0.45), p(0.074, 0, 0.36)],
           0.006 * scale, 6, 'iron')


def post_radius(z):
    return float(np.interp(z, [-0.3, 0.3, 1.6, 3.2], [0.112, 0.102, 0.084, 0.070]))


def post_axis(z):
    return vec(np.interp(z, [-0.3, 0.4, 1.2, 2.0, 2.7, 3.2], [0.0, 0.004, 0.045, 0.012, -0.034, -0.012]),
               np.interp(z, [-0.3, 0.4, 1.2, 2.0, 2.7, 3.2], [0.0, 0.0, -0.014, 0.018, 0.002, -0.004]), z)


def post(m):
    zs = np.linspace(-0.35, 3.2, 26)
    path = [post_axis(z) for z in zs]
    radius = [post_radius(z) * (1 + 0.09 * float(noise3(vec(z, 0.3, 0.7), 0.23, 4))) for z in zs]
    radius[-1] *= 0.86
    m.tube(path, radius, 9, 'wood_raw', angle=44, end_band='end_grain')
    for z, side, length in ((0.95, 1.9, 0.05), (2.15, 4.4, 0.035)):
        d = vec(np.cos(side), np.sin(side), 0)
        base = post_axis(z) + d * post_radius(z) * 0.8
        m.tube([base, base + d * length + vec(0, 0, length * 0.5)], [0.026, 0.018], 7, 'bark', end_band='end_grain')
    for z0, z1, a, gap in ((0.62, 1.32, 4.1, 0.007), (1.75, 2.45, 1.1, 0.006), (0.1, 0.55, 2.6, 0.006)):
        crack = []
        for z in np.linspace(z0, z1, 7):
            d = vec(np.cos(a + 0.1 * np.sin(z * 9)), np.sin(a + 0.1 * np.sin(z * 9)), 0)
            crack.append(post_axis(z) + d * (post_radius(z) * 0.93))
        m.tube(crack, [0.001] + [gap] * 5 + [0.001], 4, 'bark', caps=False)


def bracket(m):
    forged = lambda pts, r=0.02: m.tube(pts, r, 4, 'iron', angle=30, phase=45)
    top = post_axis(3.0)
    forged([top + vec(0.0, 0, 0), vec(0.16, 0, 3.005), vec(0.34, 0, 3.008), vec(0.47, 0, 3.0), vec(0.54, 0, 3.02),
            vec(0.562, 0, 3.065), vec(0.535, 0, 3.105), vec(0.495, 0, 3.09), vec(0.498, 0, 3.062)], 0.022)
    curve = [post_axis(2.42) + vec(post_radius(2.42), 0, 0)]
    curve += [vec(x, 0, z) for x, z in ((0.105, 2.50), (0.15, 2.66), (0.24, 2.82), (0.35, 2.94), (0.42, 2.99))]
    forged(curve)
    spiral = []
    for t in np.linspace(0, 1, 22):
        a = np.pi * 0.62 + t * 2 * np.pi * 1.45
        r = 0.105 * (1 - 0.72 * t)
        spiral.append(vec(0.19 + r * np.cos(a), 0, 2.89 + r * np.sin(a)))
    forged(spiral, 0.012)
    forged([curve[1], vec(0.135, 0, 2.47), vec(0.17, 0, 2.50), vec(0.165, 0, 2.545), vec(0.14, 0, 2.535)], 0.011)
    for z in (3.0, 2.42):
        c, r = post_axis(z), post_radius(z)
        m.lathe([(r * 0.97, -0.03), (r + 0.014, -0.028), (r + 0.014, 0.028), (r * 0.97, 0.03)], 9, 'iron', c,
                angle=30)
        for a in (-1.2, -2.2, 1.6):
            d = vec(np.cos(a), np.sin(a), 0)
            m.rod(c + d * r, c + d * (r + 0.026), 0.011, 'iron', 6)


def rope_wrap(m):
    turns, per = 4.6, 18
    pts = []
    for i in range(int(turns * per) + 1):
        t = i / per
        z = 0.20 + t * 0.047 + 0.004 * np.sin(t * 17)
        a = 2 * np.pi * t + 1.0
        r = post_radius(z) + 0.022
        pts.append(post_axis(z) + vec(r * np.cos(a), r * np.sin(a), 0))
    m.tube(pts, 0.021, 7, 'rope', end_band='rope')
    a = -1.75
    d = vec(np.cos(a), np.sin(a), 0)
    knot = post_axis(0.33) + d * (post_radius(0.33) + 0.045)
    ring = [knot + vec(0.034 * np.cos(t), 0.017 * np.sin(t * 2), 0.03 * np.sin(t))
            for t in np.linspace(0, 2 * np.pi, 11)[:-1]]
    m.tube(ring, 0.022, 6, 'rope', closed=True)
    m.tube([knot, knot + d * 0.05 + vec(0.03, 0, -0.09), knot + d * 0.07 + vec(0.055, -0.01, -0.21),
            knot + d * 0.12 + vec(0.10, -0.03, -0.265), knot + d * 0.19 + vec(0.19, -0.02, -0.27)], 0.019, 7,
           'rope')
    end = knot + d * 0.19 + vec(0.19, -0.02, -0.27)
    for k in range(5):
        m.tube([end, end + vec(0.05, 0.014 * (k - 2), 0.004 * (k % 2))], [0.011, 0.002], 3, 'rope')


def number_plate(m):
    z = 1.56
    front = post_axis(z) + vec(0, -post_radius(z) - 0.006, 0)
    w, h = 0.17, 0.106
    oval = [(w / 2 * np.cos(a), h / 2 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 21)[:-1]]
    m.extrude(oval, 0.016, 'brass', front, bevel=0.004, uv=lambda x, z, side: decal_uv(
        'plate', 0.5 - side * x / w * 0.96, 0.5 + z / h * 0.94))


def lantern_post():
    m = Mesh(41)
    post(m)
    bracket(m)
    rope_wrap(m)
    number_plate(m)
    hang = vec(0.505, 0, 3.0)
    scale, hook = 1.12, 0.60
    base = hang - vec(0, 0, hook * scale + 0.012)
    light = storm_lantern(m, base, scale)
    bail(m, base, scale, hook)
    top = post_axis(3.2)
    m.drift(top, [(0.070, -0.018), (0.094, -0.002), (0.094, 0.022), (0.074, 0.048), (0.040, 0.064), (0.0, 0.070)], 16,
            wobble=0.028)
    ridge = [(x, 0, 3.028 + z) for x, z in ((0.08, 0.002), (0.13, 0.013), (0.19, 0.008), (0.26, 0.017), (0.33, 0.009),
                                           (0.39, 0.012), (0.43, -0.002))]
    m.tube(ridge, [0.008, 0.028, 0.019, 0.031, 0.021, 0.025, 0.004], 8, 'cream', mat='snow', angle=75, snow=1.0,
           uv=lambda u, v: (u, v), squash=0.85)
    cap = base + vec(0, 0, 0.452 * scale)
    m.drift(cap, [(0.074, -0.052), (0.077, -0.036), (0.052, -0.006), (0.02, 0.014), (0.0, 0.018)], 14, wobble=0.004)
    m.drift((0, 0, 0), [(0.62, -0.05), (0.44, 0.035), (0.27, 0.085), (0.155, 0.115), (0.10, 0.11)], 22, wobble=0.035)
    return m, {'light': tuple(light)}


def assets():
    return [('lantern_post', lantern_post, {'ground': 0.0, 'reach': 0.45, 'dust': 0.5})]
