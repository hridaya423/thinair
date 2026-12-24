import subprocess
from functools import partial

import bpy
import numpy as np

from arm import Arm
from cloth import crease, window
from export import skin, textured_material
from gear import capsule_chain
from geo import triangulate
from lib import (apply_modifier, box, catmull, decimate, duplicate, fbm, get_co, get_normals, join, loft, noise, ring,
                 select_only, set_co, set_weights, smooth_mesh, smoothstep, superellipse, unit, weights_array)
from paint import SIZE, dilate, raster, reject_misses, rgb, save_map
from sleeve_mesh import Sleeve

HANDLE = 0.0118
LEATHER, KNIT, SHELL, HARD = 0.33, 0.66, 0.0, 1.0


def fingers(arm):
    out = []
    for off, r, stretch in ((0.0318, 0.0113, 1.02), (0.0106, 0.0119, 1.07), (-0.0108, 0.0114, 1.03), (-0.0312, 0.0102, 0.95)):
        pts = [arm.handle - arm.along * 0.05 - arm.under * 0.028 + arm.axis * off * 0.75,
               arm.wrap(14, 0.0335 * stretch, off), arm.wrap(48, 0.0285 * stretch, off * 1.02),
               arm.wrap(84, 0.0266 * stretch, off * 1.02), arm.wrap(124, 0.0248, off), arm.wrap(164, 0.0248, off),
               arm.wrap(196, 0.0240, off * 0.99), arm.wrap(214 * stretch, 0.0240, off * 0.98)]
        r *= 0.93
        pts = [p + arm.axis * off * 0.07 for p in pts]
        out.append((pts, [r * 1.2, r * 1.14, r * 1.04, r * 1.06, r * 0.98, r * 1.0, r * 0.93, r * 0.87]))
    out.append(([arm.at(0.006, 0.020, 0.005), arm.at(0.034, 0.045, 0.017), arm.at(0.052, 0.050, 0.038),
                 arm.at(0.064, 0.043, 0.054), arm.at(0.074, 0.028, 0.059)],
                [0.023, 0.019, 0.0154, 0.0142, 0.0118]))
    return out


def glove_shape(arm, chains):
    round_chain = partial(capsule_chain, steps=72, sides=72)
    parts = [round_chain('finger', pts, radii) for pts, radii in chains]
    rings = [ring(arm.at(x, 0, z), arm.thumb, arm.palm, superellipse(112, hw, ht, 2.7)) for x, hw, ht, z in
             catmull(((-0.022, 0.031, 0.023, 0.001), (0.010, 0.042, 0.025, 0.001), (0.040, 0.049, 0.022, -0.004),
                      (0.064, 0.049, 0.018, -0.008), (0.084, 0.045, 0.0135, -0.008)), 60)]
    parts.append(loft('palm', rings, cap_start=True, cap_end=True))
    parts.append(round_chain('heel', [arm.at(0.0, -0.024, 0.007), arm.at(0.046, -0.022, 0.010)], [0.019, 0.016]))
    parts.append(round_chain('web', [arm.at(0.028, 0.030, 0.010), arm.at(0.052, 0.045, 0.028)], [0.017, 0.012]))
    for back, sink, radius in ((0.0235, -0.008, 0.0125), (0.022, 0.012, 0.013), (0.034, 0.004, 0.0135)):
        ends = [arm.handle - arm.along * back + arm.under * sink + arm.axis * off for off in (0.022, -0.020)]
        parts.append(round_chain('cushion', ends, [radius, radius * 0.9]))
    obj = join(parts, 'glove')
    mod = obj.modifiers.new('remesh', 'REMESH')
    mod.mode = 'VOXEL'
    mod.voxel_size = 0.0008
    apply_modifier(obj, mod)
    smooth_mesh(obj, 5, 0.5, -0.52)
    obj.data.shade_smooth()
    co = get_co(obj)
    rel = co - arm.handle
    off = rel @ arm.axis
    pad, back = knuckles(arm, co, off), np.sum(get_normals(obj) * unit(rel - off[:, None] * arm.axis), 1)
    ribs = 0.62 + 0.38 * np.cos((off - 0.0103) * 2 * np.pi / 0.0206)
    set_co(obj, co + get_normals(obj) * (0.0042 * smoothstep(0.0022, -0.0028, pad) * smoothstep(0.1, 0.5, back) * ribs)[:, None])
    sculpt_fingers(arm, chains, obj)
    clear_handle(arm, obj)
    return obj


def sculpt_fingers(arm, chains, obj):
    co, normals = get_co(obj), get_normals(obj)
    rel = co - arm.handle
    off = rel @ arm.axis
    radial = rel - off[:, None] * arm.axis
    reach = np.linalg.norm(radial, axis=1)
    theta = np.degrees(np.arctan2(radial @ arm.along, -(radial @ arm.under))) % 360
    _, which, s, _ = nearest_chain(co, chains)
    digits = (which < 4) * smoothstep(0.05, 0.062, s) * smoothstep(0.018, 0.022, reach) * smoothstep(232, 214, theta) * smoothstep(8, 24, theta)
    gap = sum(np.exp(-(((off - at) / 0.00135) ** 2)) for at in (0.0227, 0.0001, -0.0225))
    joint = sum(np.exp(-(((theta - at) / 6.0) ** 2)) for at in (70, 142))
    swell = sum(np.exp(-(((theta - at) / 16.0) ** 2)) for at in (44, 106))
    move = digits * (-0.0028 * gap - 0.0012 * joint + 0.0007 * swell)
    set_co(obj, co + normals * move[:, None])


def knuckles(arm, P, off):
    rel = P - arm.handle
    theta = np.degrees(np.arctan2(rel @ arm.along, -(rel @ arm.under)))
    return (np.hypot((theta - 20) * 0.00058 / 0.012, np.maximum(np.abs(off) - 0.033, 0) / 0.01) - 1) * 0.012


def clear_handle(arm, obj, gap=0.0004):
    co = get_co(obj)
    rel = co - arm.handle
    t = rel @ arm.axis
    radial = rel - t[:, None] * arm.axis
    r = np.linalg.norm(radial, axis=1)
    push = np.where((np.abs(t) < 0.07) & (r < HANDLE + gap), HANDLE + gap - r, 0)
    set_co(obj, co + radial / np.maximum(r, 1e-6)[:, None] * push[:, None])


def nearest_chain(P, chains):
    best = np.full(len(P), 9.0)
    which = np.zeros(len(P), int)
    s = np.zeros(len(P))
    for index, (pts, radii) in enumerate(chains):
        path = catmull(pts, 40)
        r = np.interp(np.linspace(0, 1, 40), np.linspace(0, 1, len(radii)), radii)
        run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        for i in range(39):
            a, ab = path[i], path[i + 1] - path[i]
            t = np.clip((P - a) @ ab / (ab @ ab), 0, 1)
            d = np.linalg.norm(P - a - t[:, None] * ab, axis=1) - r[i]
            near = d < best
            best[near], which[near], s[near] = d[near], index, (run[i] + t * (run[i + 1] - run[i]))[near]
    length = np.array([np.linalg.norm(np.diff(catmull(c[0], 40), axis=0), axis=1).sum() for c in chains])
    return best, which, s, length[which]


class Cloth:
    def __init__(self, n, colour, rough, code):
        self.colour = np.tile(colour, (n, 1))
        self.rough = np.full(n, rough)
        self.code = np.full(n, code)
        self.height = np.zeros(n)
        self.cavity = np.zeros(n)

    def paint(self, mask, colour=None, rough=None, code=None):
        m = np.clip(mask * 1.0, 0, 1)
        if colour is not None:
            self.colour += (np.asarray(colour) - self.colour) * m[:, None]
        if rough is not None:
            self.rough += (rough - self.rough) * m
        if code is not None:
            self.code = np.where(m > 0.5, code, self.code)

    def seam(self, d, along, on=1.0, thread=rgb('6D6757'), depth=0.0007, rows=(0.0023,)):
        d = np.abs(d)
        self.height -= depth * np.exp(-((d / 0.0009) ** 2)) * on
        self.height += depth * 0.55 * np.exp(-(((d - 0.0024) / 0.0014) ** 2)) * on
        valley = np.exp(-((d / 0.0008) ** 2)) * on
        self.paint(valley * 0.65, self.colour * 0.35)
        self.cavity = np.maximum(self.cavity, np.exp(-((d / 0.0016) ** 2)) * on)
        phase = (along / 0.0041) % 1
        dash = smoothstep(0.0, 0.12, phase) * smoothstep(0.82, 0.7, phase)
        for off in rows:
            off = abs(off)
            line = smoothstep(0.00062, 0.00034, np.abs(d - off)) * on
            self.paint(line * dash, thread, rough=0.55)
            self.height += 0.00034 * line * dash - 0.0003 * line * (1 - dash)


SOFT, TAN, DARK = rgb('383C44'), rgb('705035'), rgb('3A3532')


def glove_cloth(arm, chains, P, N):
    out = Cloth(len(P), SOFT, 0.72, KNIT)
    _, which, s, length = nearest_chain(P, chains)
    rel = P - arm.handle
    off = rel @ arm.axis
    radial = rel - off[:, None] * arm.axis
    radial_u = unit(radial)
    theta = np.degrees(np.arctan2(radial @ arm.along, -(radial @ arm.under)))
    x = (P - arm.wrist) @ arm.d
    y = (P - arm.wrist) @ arm.thumb
    z = (P - arm.wrist) @ arm.palm
    curl = smoothstep(0.05, 0.072, x)
    back = np.sum(N * radial_u, 1) * curl - (N @ arm.palm) * (1 - curl)
    back = np.where((which == 4) & (s > 0.02), N @ unit(arm.axis - arm.under * 0.8), back)
    finger = smoothstep(0.056, 0.064, s) * (which < 4)
    thumb = (which == 4) * smoothstep(0.022, 0.03, s)
    digit = np.maximum(finger, thumb)
    arc = np.radians(theta) * 0.028

    palm = smoothstep(-0.34, -0.4, back)
    out.paint(palm, TAN, rough=0.52, code=LEATHER)
    side = smoothstep(0.40, 0.34, back) * smoothstep(-0.4, -0.34, back) * digit
    out.paint(side, DARK, rough=0.5, code=LEATHER)
    turn = np.arccos(np.clip(back, -1, 1))
    for edge in (0.37, -0.37):
        out.seam((turn - np.arccos(edge)) * 0.0125, s, finger, rows=(0.0019,))
    tips = smoothstep(-0.0015, 0.0015, s - (length - 0.021)) * digit
    out.paint(tips, DARK, rough=0.48, code=LEATHER)
    out.seam(s - (length - 0.021), off + y, digit * smoothstep(0.0, 0.1, back))

    web = np.linalg.norm(P - arm.at(0.044, 0.038, 0.012), axis=1) - 0.024
    web = web + 0.002 * noise(P, 0.02, 7)
    out.paint(smoothstep(0.001, -0.001, web), TAN, rough=0.52, code=LEATHER)
    out.seam(web, x + z, smoothstep(0.02, 0.012, np.abs(web)))

    reach = np.linalg.norm(radial, axis=1)
    cushion = smoothstep(-0.008, -0.013, radial @ arm.along) * smoothstep(0.031, 0.027, np.abs(off)) * smoothstep(0.047, 0.043, reach)
    out.paint(cushion, TAN, rough=0.54, code=LEATHER)

    pad = knuckles(arm, P, off)
    on_back = smoothstep(0.1, 0.4, back) * (which < 4)
    inside = smoothstep(0.0008, -0.0008, pad) * on_back
    out.paint(inside, DARK, rough=0.46, code=LEATHER)
    out.seam(pad, off, smoothstep(0.012, 0.008, np.abs(pad)) * on_back)
    for gap in (0.0203, 0.0, -0.0204):
        out.height -= 0.0014 * np.exp(-(((off - gap) / 0.0017) ** 2)) * inside

    panel = smoothstep(0.2, 0.45, back) * (1 - inside) * smoothstep(0.066, 0.058, x) * smoothstep(0.006, 0.014, x)
    for centre, slope in ((0.0165, 0.16), (-0.0145, -0.08)):
        d = y - centre - slope * (x - 0.04)
        out.seam(d, x, panel)
    out.seam(x - 0.012, y + z, smoothstep(-0.1, 0.2, back), rows=(0.0023, 0.0052))

    for at, width in ((66, 3.5), (78, 3.0), (136, 4.0), (148, 3.0)):
        d = (theta - at - 5 * noise(P, 0.012, 11)) * 0.00046
        groove = np.exp(-((d / (width * 0.0003)) ** 2)) * finger * smoothstep(0.35, 0.7, back) * (1 - tips)
        out.height -= 0.00065 * groove
        out.cavity = np.maximum(out.cavity, groove * 0.6)
    wrinkle = crease(arc + 0.012 * fbm(P, 0.02, 2, 13), 0.011, 0.0) * smoothstep(0.1, 0.6, fbm(P, 0.03, 2, 17) + 0.35)
    out.height += 0.0007 * wrinkle * np.maximum(palm, side) * (1 - tips)
    ridged = 1 - np.abs(noise(P * [1, 1, 1], 0.009, 43))
    bend = smoothstep(0.03, 0.055, x) * smoothstep(0.1, 0.55, fbm(P, 0.025, 2, 45) + 0.35) * (1 - inside)
    out.height -= 0.0007 * smoothstep(0.86, 1.0, ridged) * bend
    out.cavity = np.maximum(out.cavity, smoothstep(0.93, 1.0, ridged) * bend * 0.5)
    out.height += 0.00055 * fbm(P, 0.011, 3, 19) * (out.code == LEATHER) + 0.0004 * fbm(P, 0.02, 2, 23)

    wear = smoothstep(0.25, 0.75, fbm(P, 0.016, 3, 29)) * (out.code == LEATHER)
    ridge = np.maximum(tips * smoothstep(0.2, 0.6, back), inside * 0.7)
    out.paint(wear * (0.06 + 0.2 * ridge), out.colour * 1.2 + 0.012, rough=0.6)
    out.colour *= (1 + 0.06 * fbm(P, 0.022, 3, 31) + 0.03 * fbm(P, 0.0035, 2, 37))[:, None]
    out.rough += 0.08 * fbm(P, 0.013, 2, 41)
    return out


def gauntlet_cloth(arm, P, N):
    out = Cloth(len(P), SOFT * 0.92, 0.82, KNIT)
    x = (P - arm.wrist) @ arm.d
    ang = arm.angle(P, arm.wrist)
    arc = ang * 0.052
    hem = smoothstep(-0.0935, -0.0955, x)
    out.paint(hem, DARK, rough=0.52, code=LEATHER)
    out.seam(x + 0.0945, arc, 1.0)
    out.seam(x + 0.066, arc, 1.0, rows=(0.0021,))
    turn = np.angle(np.exp(1j * (ang - arm.eye_angle - 1.35)))
    out.seam(turn * 0.05, x, smoothstep(-0.02, -0.03, x) * (1 - hem))
    gather = np.exp(-(((x + 0.034) / 0.016) ** 2))
    out.height += 0.0012 * gather * crease(arc + 0.6 * (x + 0.034) * np.sin(ang * 3), 0.0115, 3 * noise(P, 0.02, 43))
    out.height += 0.0008 * fbm(P, 0.018, 3, 47)
    out.cavity = np.maximum(out.cavity, gather * 0.4)
    out.colour *= (1 + 0.1 * fbm(P, 0.025, 3, 53))[:, None]
    return out


FLOOR = rgb('2F3033')
JACKET, PANEL, TAPE = rgb('A27E39'), rgb('3C4048'), rgb('35373D')


def sleeve_cloth(arm, P, N):
    out = Cloth(len(P), JACKET, 0.64, SHELL)
    along = (P - arm.elbow) @ arm.fore
    ang = arm.angle(P, arm.elbow)
    turn = np.angle(np.exp(1j * (ang - arm.eye_angle - 0.85)))
    edge = np.abs(turn) - (0.72 - 1.1 * np.clip(along - 0.04, -0.12, 0.2))
    fore = smoothstep(-0.001, 0.001, along + 0.012 - 0.02 * np.cos(turn))
    panel = smoothstep(0.02, -0.02, edge) * fore
    out.paint(panel, PANEL, rough=0.66)
    out.seam(edge * 0.05, along, fore, thread=rgb('6E6A5E'))
    out.seam(along + 0.012 - 0.02 * np.cos(turn), ang * 0.055, smoothstep(0.05, -0.05, edge), thread=rgb('6E6A5E'))
    under = np.angle(np.exp(1j * (ang - arm.eye_angle + 2.3)))
    tape = smoothstep(0.0075, 0.0062, np.abs(under * 0.052))
    out.paint(tape, out.colour * 0.93, rough=0.55)
    out.height += 0.00025 * tape
    for sign in (-1, 1):
        out.height -= 0.00025 * np.exp(-(((under * 0.052 - sign * 0.0085) / 0.0009) ** 2))
    out.colour *= (1 + 0.07 * fbm(P, 0.07, 3, 59) + 0.04 * fbm(P, 0.012, 2, 61))[:, None]
    pucker = np.exp(-((edge * 0.05 / 0.006) ** 2)) * fore + np.exp(-(((np.abs(under) * 0.052 - 0.0085) / 0.005) ** 2))
    out.height += 0.0004 * noise(np.c_[along, along, along], 0.009, 67) * pucker
    out.rough += 0.07 * fbm(P, 0.035, 2, 73)
    return out


def plain(colour, rough, code, stitch=None):
    def cloth(arm, P, N):
        out = Cloth(len(P), rgb(colour), rough, code)
        out.colour *= (1 + 0.12 * fbm(P, 0.012, 3, 79))[:, None]
        out.height += 0.0004 * fbm(P, 0.008, 2, 83)
        if stitch:
            x = (P - arm.wrist) @ arm.d
            for edge in stitch:
                out.seam(x - edge, arm.angle(P, arm.wrist) * 0.05, smoothstep(0.004, 0.002, np.abs(x - edge)), rows=(0.0001,), depth=0.0)
        return out
    return cloth


def tab_cloth(arm, P, N):
    out = Cloth(len(P), rgb('393C46'), 0.86, KNIT)
    along = (P - arm.elbow) @ arm.fore
    turn = np.angle(np.exp(1j * (arm.angle(P, arm.elbow) - arm.eye_angle - 0.15)))
    half = 0.0055 + 0.0045 * smoothstep(0.75, 0.62, np.abs(turn))
    out.seam(np.abs(along - 0.128) - half, turn * 0.055, smoothstep(0.7, 0.66, np.abs(turn)), thread=rgb('77725F'), rows=(0.0001,), depth=0.0004)
    out.seam((np.abs(turn) - 0.62) * 0.055, along, smoothstep(0.009, 0.007, np.abs(along - 0.128)), thread=rgb('77725F'), rows=(0.0001,), depth=0.0004)
    out.height += 0.0007 * noise(P, 0.0016, 97) + 0.0009 * fbm(P, 0.012, 2, 99)
    out.colour *= (1 + 0.2 * noise(P, 0.0018, 101) + 0.1 * fbm(P, 0.01, 2, 103))[:, None]
    return out


def fit_cuff(arm, co):
    rel = co - arm.elbow
    along = rel @ arm.fore
    radial = rel - along[:, None] * arm.fore
    r = np.linalg.norm(radial, axis=1)
    most = np.interp(along, [0.09, 0.125, 0.14, 0.165, 0.2, 0.24], [0.09, 0.056, 0.0505, 0.047, 0.040, 0.030])
    least = np.interp(along, [0.085, 0.12, 0.14, 0.165, 0.2], [0.0, 0.049, 0.049, 0.043, 0.0])
    want = np.clip(r, least, most)
    return co + radial / np.maximum(r, 1e-6)[:, None] * (want - r)[:, None]


def outward(arm, obj):
    me = obj.data
    wide = max(me.polygons, key=lambda p: np.linalg.norm(np.cross(np.array(p.center) - arm.wrist, arm.d)))
    if np.dot(np.array(wide.normal), np.array(wide.center) - arm.wrist - arm.d * np.dot(np.array(wide.center) - arm.wrist, arm.d)) < 0:
        me.flip_normals()


def band(name, arm, sections, n=56, sharp=50):
    rings = [ring(arm.wrist + x * arm.d, arm.thumb, arm.palm, superellipse(n, a, b, 2.25)) for x, a, b in sections]
    return loft(name, rings, sharp_angle=sharp)


def trims(arm):
    cam = -arm.eye_angle
    out = []
    out.append(('strap', band('cinch', arm, [(-0.042, 0.0455, 0.0400), (-0.0425, 0.0490, 0.0436), (-0.0400, 0.0500, 0.0446),
                                             (-0.0270, 0.0458, 0.0405), (-0.0250, 0.0442, 0.0390), (-0.0255, 0.0405, 0.0345)])))

    def surface(x, angle, grow):
        a, b = np.interp(x, [-0.042, -0.027], [0.0500, 0.0458]), np.interp(x, [-0.042, -0.027], [0.0446, 0.0405])
        c, s = np.cos(angle), np.sin(angle)
        r = (np.abs(c / a) ** 2.25 + np.abs(s / b) ** 2.25) ** (-1 / 2.25)
        normal = unit(c * arm.thumb + s * arm.palm)
        return arm.wrist + x * arm.d + normal * (r + grow), normal

    at = cam + 0.55
    centre, normal = surface(-0.0345, at, 0.0028)
    tangent = unit(np.cross(arm.d, normal))
    frame = np.array([tangent, arm.d, normal])
    parts = [box('b', centre + tangent * dx + arm.d * dy, size, axes=frame, bevel=0.0011, segments=2)
             for dx, dy, size in ((0, 0.0095, (0.026, 0.0042, 0.0045)), (0, -0.0095, (0.026, 0.0042, 0.0045)),
                                  (0.0112, 0, (0.0042, 0.019, 0.0045)), (-0.0112, 0, (0.0042, 0.019, 0.0045)),
                                  (0.001, 0, (0.0036, 0.019, 0.0038)))]
    out.append(('buckle', join(parts, 'buckle')))
    tail = [surface(-0.0345, at - t, 0.0022 + 0.006 * max(t - 0.45, 0))[0] for t in np.linspace(0.0, 0.85, 9)]
    out.append(('webbing', webbing('tail', arm, tail, 0.0125, 0.0022, np.tile(arm.d, (9, 1)))))

    a = cam - 0.5
    root = lambda da, x: arm.wrist + x * arm.d + unit(np.cos(a + da) * arm.thumb + np.sin(a + da) * arm.palm) * 0.055
    out_dir = unit(np.cos(a) * arm.thumb + np.sin(a) * arm.palm)
    loop = [root(-0.11, -0.100), root(-0.13, -0.112) + out_dir * 0.004, root(-0.08, -0.126) + out_dir * 0.008,
            root(0.08, -0.126) + out_dir * 0.008, root(0.13, -0.112) + out_dir * 0.004, root(0.11, -0.100)]
    path = catmull(loop, 28)
    out.append(('webbing', webbing('pull', arm, path, 0.0085, 0.0022, np.tile(arm.d, (len(path), 1)))))

    tab_at = arm.eye_angle + 0.15

    def sleeve_point(s, angle, grow):
        r = np.interp(s, [0.07, 0.12, 0.14, 0.17], [0.057, 0.054, 0.0505, 0.0465]) + grow
        return arm.elbow + arm.fore * s + arm.radial(angle) * r

    rings = []
    for k, t in enumerate(np.linspace(-0.75, 0.75, 30)):
        end = smoothstep(0.75, 0.62, abs(t))
        half = 0.008 + 0.006 * end
        mid = 0.128
        lift = 0.0045
        pts = [sleeve_point(mid - half, tab_at + t, 0.001), sleeve_point(mid - half + 0.0015, tab_at + t, lift),
               sleeve_point(mid, tab_at + t, lift + 0.001), sleeve_point(mid + half - 0.0015, tab_at + t, lift),
               sleeve_point(mid + half, tab_at + t, 0.001)]
        rings.append(np.array(pts))
    out.append(('tab', loft('tab', rings, closed=False, sharp_angle=60)))
    return out


def webbing(name, arm, path, width, thick, across):
    rings = []
    for i, p in enumerate(path):
        d = unit(path[min(i + 1, len(path) - 1)] - path[max(i - 1, 0)])
        e1 = unit(across[i] - d * (across[i] @ d))
        rings.append(ring(p, e1, np.cross(d, e1), superellipse(12, width / 2, thick / 2, 4.0)))
    return loft(name, rings, cap_start=True, cap_end=True, sharp_angle=50)


STYLES = {'glove': glove_cloth, 'gauntlet': gauntlet_cloth, 'sleeve': sleeve_cloth,
          'strap': plain('36373C', 0.62, KNIT, stitch=(-0.0395, -0.0285)), 'buckle': plain('323236', 0.36, HARD),
          'webbing': plain('383A40', 0.82, KNIT), 'tab': tab_cloth}
DENSITY = {'glove': 1.5, 'gauntlet': 1.05, 'sleeve': 0.95, 'strap': 1.1, 'buckle': 1.6, 'webbing': 1.2, 'tab': 1.3}
SNOW = {'glove': 1.15, 'gauntlet': 1.0, 'sleeve': 0.85, 'strap': 0.8, 'buckle': 0.5, 'webbing': 0.5, 'tab': 0.8}


def uv_of(obj):
    me = obj.data
    uv = np.empty(len(me.loops) * 2, np.float32)
    me.uv_layers.active.data.foreach_get('uv', uv)
    return uv.reshape(-1, 2)


def metres_per_uv(obj):
    uv = uv_of(obj)
    area2 = 0.0
    for p in obj.data.polygons:
        q = uv[list(p.loop_indices)]
        area2 += 0.5 * abs(np.dot(q[:, 0], np.roll(q[:, 1], 1)) - np.dot(q[:, 1], np.roll(q[:, 0], 1)))
    return np.sqrt(sum(p.area for p in obj.data.polygons) / area2)


def scale_uv(obj, factor):
    obj.data.uv_layers.active.data.foreach_set('uv', (uv_of(obj) * np.float32(factor)).ravel())


def smart_uv(obj):
    select_only(obj)
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.uv.smart_project(angle_limit=np.radians(62), island_margin=0.004)
    bpy.ops.object.mode_set(mode='OBJECT')


def pack(objs):
    for o in objs:
        o.data.uv_layers.active.name = 'UVMap'
        scale_uv(o, DENSITY[o['part']] * metres_per_uv(o))
    select_only(objs[0])
    for o in objs:
        o.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.uv.select_all(action='SELECT')
    bpy.ops.uv.pack_islands(rotate=False, margin_method='FRACTION', margin=0.003, shape_method='CONCAVE')
    bpy.ops.object.mode_set(mode='OBJECT')
    for o in objs:
        o['metres'] = float(metres_per_uv(o))
        metres = uv_of(o) * np.float32(o['metres'])
        o.data.uv_layers.new(name='metres', do_init=False).data.foreach_set('uv', metres.ravel())
        o.data.uv_layers.active_index = 0


def setup_cycles():
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    free = int(subprocess.run(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
                              capture_output=True, text=True).stdout.split()[0])
    scene.cycles.device = 'CPU'
    if free > 3000:
        prefs = bpy.context.preferences.addons['cycles'].preferences
        prefs.compute_device_type = 'OPTIX'
        prefs.get_devices()
        for d in prefs.devices:
            d.use = d.type == 'OPTIX'
        scene.cycles.device = 'GPU'
    scene.world = scene.world or bpy.data.worlds.new('world')
    scene.world.light_settings.distance = 0.05


def bake_image(material, name, fill):
    img = bpy.data.images.new(name, SIZE, SIZE, alpha=False)
    img.colorspace_settings.name = 'Non-Color'
    img.pixels.foreach_set(np.tile(np.array([*fill, 1.0], np.float32), SIZE * SIZE))
    nodes = material.node_tree.nodes
    node = nodes.get('bake') or nodes.new('ShaderNodeTexImage')
    node.name = 'bake'
    node.image = img
    nodes.active = node
    return img


def pixels(img):
    a = np.empty(SIZE * SIZE * 4, np.float32)
    img.pixels.foreach_get(a)
    return a.reshape(SIZE, SIZE, 4)[..., :3].copy()


def bake(objs, highs, material):
    setup_cycles()
    scene = bpy.context.scene
    for o in scene.objects:
        o.hide_render = True
    normal = bake_image(material, 'n', (0.5, 0.5, 1.0))
    scene.cycles.samples = 4
    for low in objs:
        high = highs.get(low['part'])
        if not high:
            continue
        low.hide_render = high.hide_render = False
        select_only(low)
        high.select_set(True)
        bpy.ops.object.bake(type='NORMAL', use_selected_to_active=True, cage_extrusion=0.005,
                            max_ray_distance=0.012, use_clear=False, margin=0)
        low.hide_render = high.hide_render = True
    copies = []
    for o in objs:
        c = duplicate(o, o.name + '_ao')
        c.hide_render = False
        copies.append(c)
    proxy = join(copies, 'proxy')
    ao = bake_image(material, 'ao', (1.0, 1.0, 1.0))
    scene.cycles.samples = 64
    select_only(proxy)
    bpy.ops.object.bake(type='AO', use_clear=False, margin=0)
    bpy.data.objects.remove(proxy)
    return pixels(normal) * 2 - 1, pixels(ao)[..., 0]


def paint(arm, chains, objs, sleeve, normal_map, ao_map, work):
    tex = raster(objs)
    baked = reject_misses(normal_map)
    colour, orm, normal = (np.zeros((SIZE, SIZE, 3), np.float32) for _ in range(3))
    air = np.tile(np.array([0, 0, 1], np.float32), (SIZE, SIZE, 1))
    for index, o in enumerate(objs):
        sel = tex['mask'] & (tex['obj'] == index)
        P, N, T, B = (tex[k][sel].astype(np.float64) for k in 'PNTB')
        part = o['part']
        extra = (chains,) if part == 'glove' else ()
        eps = 0.00018
        spots = [P, P + T * eps, P + B * eps]
        bases = {'normal': baked[sel]}
        if part == 'sleeve':
            y, x = np.nonzero(sel)
            uv = np.c_[x + 0.5, y + 0.5] / SIZE
            ij = sleeve.spots(uv)
            step = eps / o['metres']
            spots = [sleeve.sample(sleeve.pattern, *sleeve.spots(uv + d)) for d in ((0, 0), (step, 0), (0, step))]
            bases = {'normal': sleeve.normals('ski', *ij), 'air': sleeve.normals('flight', *ij)}
        sheets = [STYLES[part](arm, *extra, p, N) for p in spots]
        base = sheets[0]
        slope = [np.clip((sheets[k].height - base.height) / eps, -1.6, 1.6) for k in (1, 2)]
        ao = np.clip(ao_map[sel], 0, 1)

        posed_n = N @ arm.moves['forearm'][:3, :3].T
        up = smoothstep(0.0, 0.75, posed_n[:, 2])
        fold = base.cavity if part == 'sleeve' else np.maximum(base.cavity, smoothstep(0.82, 0.5, ao))
        clump = smoothstep(0.0, 0.55, fbm(P, 0.028, 3, 91))
        dust = SNOW[part] * clump * (0.75 * fold + 0.55 * up)
        grain = noise(P, 0.0011, 93) * 0.6 + noise(P, 0.0024, 95) * 0.6
        crystal = smoothstep(0.02, 0.2, grain - (0.78 - 0.6 * dust)) * smoothstep(0.04, 0.2, dust)
        base.colour += (rgb('DDE7F2') - base.colour) * (crystal * 0.9)[:, None]
        base.rough += (0.28 - base.rough) * crystal

        detail = unit(np.c_[-slope[0], -slope[1], np.ones_like(slope[0])])
        for name, target in (('normal', normal), ('air', air)):
            if name in bases:
                n = bases[name]
                target[sel] = unit(np.c_[n[:, :2] + detail[:, :2], n[:, 2] * detail[:, 2]])
        colour[sel] = np.clip(np.maximum(base.colour, FLOOR * (1 - 0.35 * base.cavity[:, None])), 0, 1)
        orm[sel] = np.c_[ao ** 0.6, np.clip(base.rough, 0.08, 1), base.code]
        print('painted', part, int(sel.sum()), flush=True)
    for name, data in (('color', colour), ('orm', orm), ('normal', normal), ('air', air)):
        out = dilate(data, tex['mask'])
        save_map(f'{work}/arms_{name}.png', out * 0.5 + 0.5 if name in ('normal', 'air') else out)


def cut_body(arm):
    rider = bpy.data.objects['rider']
    import bmesh
    names = [g.name for g in rider.vertex_groups]
    co = get_co(rider)
    w = weights_array(rider, names)
    drop = np.zeros(len(co))
    for s, side in (('L', -1.0), ('R', 1.0)):
        sh, el = arm.j['shoulder_' + s], arm.j['elbow_' + s]
        axis = el - sh
        t = (co - sh) @ axis / (axis @ axis)
        low = w[:, names.index('forearm_' + s)] + w[:, names.index('hand_' + s)]
        upper = w[:, names.index('upperarm_' + s)]
        drop = np.maximum(drop, ((low > 0.3) | ((upper + low > 0.6) & (t > 0.62))) * 1.0)
    bm = bmesh.new()
    bm.from_mesh(rider.data)
    faces = [f for f in bm.faces if np.mean([drop[v.index] for v in f.verts]) > 0.5]
    bmesh.ops.delete(bm, geom=faces, context='FACES')
    bm.to_mesh(rider.data)
    bm.free()


def offsets(obj):
    out = np.empty(len(obj.data.vertices) * 3, np.float32)
    obj.data.attributes['air'].data.foreach_get('vector', out)
    return out.reshape(-1, 3)


def add(work):
    scene = bpy.context.scene
    j = {k: np.array(v) for k, v in scene['joints'].items()}
    rig = bpy.data.objects['rider_armature']
    arm = Arm(j)
    print('eye angle', round(float(np.degrees(arm.eye_angle))), flush=True)
    chains = fingers(arm)

    glove_high = glove_shape(arm, chains)
    glove_high.name = 'glove_high'
    glove = duplicate(glove_high, 'glove')
    decimate(glove, 11000)
    glove.data.shade_smooth()
    smart_uv(glove)

    cuff_sections = [(0.017, 0.0385, 0.0235), (0.013, 0.0420, 0.0285), (-0.008, 0.0445, 0.0335), (-0.024, 0.0415, 0.0355),
                     (-0.033, 0.0440, 0.0385), (-0.046, 0.0495, 0.0445), (-0.072, 0.0535, 0.0495), (-0.094, 0.0545, 0.0510),
                     (-0.0955, 0.0568, 0.0533), (-0.108, 0.0570, 0.0537), (-0.1105, 0.0550, 0.0515), (-0.108, 0.0520, 0.0485),
                     (-0.090, 0.0490, 0.0450)]
    gauntlet = band('gauntlet', arm, cuff_sections, n=64, sharp=65)
    outward(arm, gauntlet)
    gauntlet_high = duplicate(gauntlet, 'gauntlet_high')
    mod = gauntlet_high.modifiers.new('sub', 'SUBSURF')
    mod.levels = mod.render_levels = 2
    apply_modifier(gauntlet_high, mod)
    co = get_co(gauntlet_high)
    x = (co - arm.wrist) @ arm.d
    ang = arm.angle(co, arm.wrist)
    fold = 0.0022 * window(x, -0.056, 0.018) * crease(x + 0.012 * np.sin(ang * 2), 0.024, 2 * noise(co, 0.03, 2))
    fold += 0.0016 * fbm(co, 0.03, 2, 4) * smoothstep(-0.092, -0.08, x)
    set_co(gauntlet_high, co + get_normals(gauntlet_high) * fold[:, None])
    bpy.data.objects.remove(gauntlet)
    gauntlet = duplicate(gauntlet_high, 'gauntlet')
    decimate(gauntlet, 4200)

    sleeve = Sleeve(arm, work, lambda co: fit_cuff(arm, co))

    objs = [glove, gauntlet, sleeve.low]
    for part, o in zip(('glove', 'gauntlet', 'sleeve'), objs):
        o['part'] = part
    for part, o in trims(arm):
        o['part'] = part
        if part == 'buckle':
            smart_uv(o)
        objs.append(o)
    material = bpy.data.materials.new('rider_arms')
    material.use_nodes = True
    for o in objs:
        o.data.materials.clear()
        o.data.materials.append(material)
    for o in objs:
        triangulate(o)
        if o['part'] != 'sleeve':
            set_weights(o, ['forearm_L', 'hand_L'], np.tile([0.0, 1.0] if o['part'] == 'glove' else [1.0, 0.0],
                                                            (len(o.data.vertices), 1)))
    metres = uv_of(sleeve.low).copy()
    pack(objs)
    sleeve.locate(metres)
    sleeve.low.data.uv_layers['metres'].data.foreach_set('uv', metres.ravel())
    highs = {'glove': glove_high, 'gauntlet': gauntlet_high}
    normal_map, ao_map = bake(objs, highs, material)
    paint(arm, chains, objs, sleeve, normal_map, ao_map, work)
    for h in highs.values():
        bpy.data.objects.remove(h)

    w = sleeve.blend[sleeve.kept]
    set_weights(sleeve.low, ['upperarm_L', 'forearm_L'], np.c_[1 - w, w])

    rights = []
    for o in objs:
        r = duplicate(o, o.name + '_R')
        set_co(r, get_co(r) * [-1, 1, 1])
        if 'air' in r.data.attributes:
            r.data.attributes['air'].data.foreach_set('vector', (offsets(r) * [-1, 1, 1]).astype(np.float32).ravel())
        r.data.flip_normals()
        for g in r.vertex_groups:
            g.name = g.name[:-1] + 'R'
        rights.append(r)
    arms = join(objs + rights, 'rider_arms')
    for key in list(arms.keys()):
        del arms[key]
    textured_material(material, work, 'arms', second='air')
    cut_body(arm)
    skin(arms, rig)
    flight = get_co(arms) + offsets(arms)
    arms.data.attributes.remove(arms.data.attributes['air'])
    arms.shape_key_add(name='Basis', from_mix=False)
    arms.shape_key_add(name='air', from_mix=False).data.foreach_set('co', flight.astype(np.float32).ravel())
    print('arm tris', sum(len(p.vertices) - 2 for p in arms.data.polygons), flush=True)
