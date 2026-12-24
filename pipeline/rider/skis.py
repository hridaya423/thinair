import numpy as np

from body import SIDES
from lib import tube, box, rigid, mesh_object

LENGTH = 1.75
CENTER_AHEAD = 0.10
BASE_UV_SCALE = 0.3


def ski_outline(v):
    half = np.interp(v, [0, 0.07, 0.5, 0.86, 1.0], [0.0525, 0.0525, 0.047, 0.055, 0.055])
    y = v * LENGTH
    nose, tail = 0.058, 0.045
    if y > LENGTH - nose:
        half *= np.sqrt(max(1 - ((y - (LENGTH - nose)) / nose) ** 2, 0.0))
    if y < tail:
        half *= np.sqrt(max(1 - ((tail - y) / tail) ** 2, 0.0)) * 0.55 + 0.45 * np.sqrt(y / tail)
    return max(half, 0.004)


def ski_profile(y):
    ahead = LENGTH - y
    rise = 0.085 * max(1 - ahead / 0.25, 0) ** 2 + 0.016 * max(1 - y / 0.1, 0) ** 2
    thick = np.interp(y, [0, 0.1, 0.55, 1.05, LENGTH - 0.2, LENGTH], [0.006, 0.010, 0.017, 0.016, 0.008, 0.0055])
    return rise, thick


def stations():
    v = np.r_[0, 0.004, 0.012, 0.025, 0.045, np.linspace(0.08, 0.84, 18), np.linspace(0.86, 0.955, 9),
              0.968, 0.978, 0.986, 0.993, 0.998, 1.0]
    return v


def ski(s, x, y0):
    rows = []
    for v in stations():
        y = v * LENGTH
        w = ski_outline(v)
        z, t = ski_profile(y)
        edge = min(0.004, w * 0.4)
        section = [(-w, z + 0.0015), (-w, z + t * 0.55), (-w + edge, z + t), (-w * 0.33, z + t + 0.0006),
                   (w * 0.33, z + t + 0.0006), (w - edge, z + t), (w, z + t * 0.55), (w, z + 0.0015),
                   (w - 0.003 if w > 0.006 else w * 0.5, z), (-w + 0.003 if w > 0.006 else -w * 0.5, z)]
        rows.append(np.array([(x + px, y0 + y, pz) for px, pz in section]))
    n = 10
    verts = np.concatenate(rows)
    faces, uvs = [], []
    for i in range(len(rows) - 1):
        for j in range(n):
            k = (j + 1) % n
            face = [i * n + j, i * n + k, (i + 1) * n + k, (i + 1) * n + j]
            pts = verts[face]
            if j in (1, 2, 3, 4, 5):
                uv = [(p[0] - x, p[1] - y0) for p in pts]
            elif j == 8:
                uv = [(0.2 + (p[0] - x) * BASE_UV_SCALE, (p[1] - y0) * BASE_UV_SCALE) for p in pts]
            else:
                strip = {0: 0, 6: 1, 7: 2, 9: 3}[j]
                uv = [(-0.12 - strip * 0.02 + (0.014 if c in (1, 2) else 0.0), p[1] - y0) for c, p in enumerate(pts)]
            faces.append(face)
            uvs.append(uv)
    for i, rev in ((0, False), (len(rows) - 1, True)):
        face = [i * n + j for j in range(n)]
        uv = [(0.32 + verts[v_][0] - x, verts[v_][2] + (0.1 if rev else 0.0)) for v_ in face]
        if not rev:
            face, uv = face[::-1], uv[::-1]
        faces.append(face)
        uvs.append(uv)
    obj = mesh_object('ski_' + s, verts, faces, uvs, part='ski', sharp_angle=35)
    obj['ski_x'], obj['ski_y0'] = float(x), float(y0)
    return obj


def block(name, o, x, y, z, size, part='binding', bevel=0.005, pitch=0.0):
    c, s = np.cos(pitch), np.sin(pitch)
    axes = np.array([[1, 0, 0], [0, c, s], [0, -s, c]])
    return box(name, o + [x, y, z], size, axes=axes, part=part, bevel=bevel)


def binding(s, x, ankle_y):
    o = np.array([x, ankle_y, 0.0])
    parts = [block('toe_plate', o, 0, 0.215, 0.027, (0.072, 0.11, 0.022)),
             block('heel_plate', o, 0, -0.075, 0.028, (0.07, 0.11, 0.024)),
             block('rail', o, 0, 0.07, 0.0215, (0.038, 0.28, 0.008), bevel=0.002),
             block('afd', o, 0, 0.19, 0.045, (0.05, 0.055, 0.012), part='metal', bevel=0.002),
             block('toe_body', o, 0, 0.272, 0.052, (0.052, 0.05, 0.045), bevel=0.014),
             block('toe_cap', o, 0, 0.286, 0.074, (0.04, 0.05, 0.018), bevel=0.008, pitch=-0.35),
             block('heel_body', o, 0, -0.132, 0.062, (0.062, 0.062, 0.068), bevel=0.018, pitch=0.12),
             block('heel_grip', o, 0, -0.103, 0.079, (0.05, 0.022, 0.022), bevel=0.007),
             block('heel_lever', o, 0, -0.185, 0.052, (0.042, 0.088, 0.018), bevel=0.007, pitch=0.42),
             block('accent', o, 0, -0.142, 0.099, (0.028, 0.038, 0.008), part='buckle', bevel=0.003, pitch=0.12)]
    for side in (-1, 1):
        parts.append(block('toe_wing', o, side * 0.036, 0.243, 0.059, (0.012, 0.045, 0.022), bevel=0.005))
        arm = [o + [side * 0.048, -0.02, 0.033], o + [side * 0.057, -0.07, 0.038], o + [side * 0.06, -0.19, 0.027],
               o + [side * 0.056, -0.235, 0.019]]
        parts.append(tube('brake_arm', arm, 0.0045, sides=6, part='metal'))
        parts.append(tube('brake_tip', [arm[-2] + [0, 0.005, 0], arm[-1] + [0, -0.012, 0]], 0.008, sides=6, part='binding'))
    return [rigid(p, {'ski_' + s: 1.0}) for p in parts]


def build_skis(j):
    parts, ends = [], {}
    for s, side in SIDES.items():
        x, ankle_y = j['ankle_' + s][0], j['ankle_' + s][1]
        y0 = ankle_y + CENTER_AHEAD - LENGTH / 2
        parts.append(rigid(ski(s, x, y0), {'ski_' + s: 1.0}))
        parts += binding(s, x, ankle_y)
        tip_z = sum(ski_profile(LENGTH))
        ends['tip_' + s] = np.array([x, y0 + LENGTH, tip_z])
        ends['heel_' + s] = np.array([x, y0, sum(ski_profile(0))])
    return parts, ends
