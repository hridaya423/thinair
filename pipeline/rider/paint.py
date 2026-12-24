import bpy
import numpy as np

from bake import SIZE, ATLASES, parts_of
from body import SIDES
from cloth import HEM, TROUSER_HEM, spine_center
from gear import BOOT_Z, glove_frame
from graphic import ski_topsheet
from lib import smoothstep, unit, noise, fbm


def rgb(hex_colour):
    return np.array([int(hex_colour[i:i + 2], 16) for i in (0, 2, 4)]) / 255.0


OCHRE, CHARCOAL, BOOT_GREEN = rgb('C2952B'), rgb('33363C'), rgb('6FB52F')


def raster(objs):
    tex = {'mask': np.zeros((SIZE, SIZE), bool), 'P': np.zeros((SIZE, SIZE, 3), np.float32),
           'N': np.zeros((SIZE, SIZE, 3), np.float32), 'T': np.zeros((SIZE, SIZE, 3), np.float32),
           'B': np.zeros((SIZE, SIZE, 3), np.float32), 'mpp': np.zeros((SIZE, SIZE), np.float32),
           'obj': np.zeros((SIZE, SIZE), np.int32)}
    for index, o in enumerate(objs):
        me = o.data
        me.calc_loop_triangles()
        uv_layer = me.uv_layers.active.data
        co = np.array([v.co for v in me.vertices])
        corner = np.array([n.vector for n in me.corner_normals])
        for lt in me.loop_triangles:
            uv = np.array([uv_layer[i].uv for i in lt.loops]) * SIZE
            p = co[list(lt.vertices)]
            n = corner[list(lt.loops)]
            du1, du2 = uv[1] - uv[0], uv[2] - uv[0]
            det = du1[0] * du2[1] - du1[1] * du2[0]
            if abs(det) < 1e-9:
                continue
            lo = np.maximum(np.floor(uv.min(0) - 1).astype(int), 0)
            hi = np.minimum(np.ceil(uv.max(0) + 1).astype(int), SIZE)
            if np.any(hi <= lo):
                continue
            X, Y = np.meshgrid(np.arange(lo[0], hi[0]) + 0.5, np.arange(lo[1], hi[1]) + 0.5)
            dx, dy = X - uv[0, 0], Y - uv[0, 1]
            l1 = (dx * du2[1] - dy * du2[0]) / det
            l2 = (dy * du1[0] - dx * du1[1]) / det
            tol = 0.6 / np.sqrt(abs(det))
            inside = (l1 >= -tol) & (l2 >= -tol) & (l1 + l2 <= 1 + tol)
            region = (slice(lo[1], hi[1]), slice(lo[0], hi[0]))
            strict = (l1 >= 0) & (l2 >= 0) & (l1 + l2 <= 1)
            inside &= strict | ~tex['mask'][region]
            if not inside.any():
                continue
            a, b = l1[inside][:, None], l2[inside][:, None]
            d1, d2 = p[1] - p[0], p[2] - p[0]
            t = (d1 * du2[1] - d2 * du1[1]) / det
            bt = (d2 * du1[0] - d1 * du2[0]) / det
            tex['mask'][region][inside] = True
            tex['P'][region][inside] = p[0] + a * d1 + b * d2
            tex['N'][region][inside] = unit((1 - a - b) * n[0] + a * n[1] + b * n[2])
            tex['T'][region][inside] = unit(t)
            tex['B'][region][inside] = unit(bt)
            tex['mpp'][region][inside] = (np.linalg.norm(t) + np.linalg.norm(bt)) / 2
            tex['obj'][region][inside] = index
    return tex


class Sheet:
    def __init__(self, P, N, colour, rough=0.6, metal=0.0):
        self.P, self.N = P, N
        self.x, self.y, self.z = P[:, 0], P[:, 1], P[:, 2]
        n = len(P)
        self.colour = np.tile(np.asarray(colour, float), (n, 1))
        self.rough = np.full(n, rough)
        self.metal = np.full(n, metal)
        self.height = np.zeros(n)

    def paint(self, mask, colour=None, rough=None, metal=None):
        m = np.clip(mask * 1.0, 0, 1)
        if colour is not None:
            self.colour += (np.asarray(colour) - self.colour) * m[:, None]
        if rough is not None:
            self.rough += (rough - self.rough) * m
        if metal is not None:
            self.metal += (metal - self.metal) * m

    def mottle(self, scale, amount, seed):
        self.colour *= (1 + amount * fbm(self.P, scale, 3, seed))[:, None]

    def groove(self, d, on=1.0, depth=0.0009, stitched=True):
        self.height -= depth * np.exp(-((d / 0.0019) ** 2)) * on
        self.paint(0.55 * np.exp(-((d / 0.0014) ** 2)) * on, self.colour.mean(0) * 0.45)
        if stitched:
            dash = smoothstep(-0.2, 0.4, np.sin((self.x * 1.3 + self.y + self.z * 1.1) * 2 * np.pi / 0.0085))
            for off in (-0.0052, 0.0052):
                line = np.exp(-(((d - off) / 0.0009) ** 2)) * on * dash
                self.paint(line * 0.5, np.minimum(self.colour * 1.35 + 0.05, 1))
                self.height -= 0.00035 * line

    def zip(self, d, along, on):
        tape = smoothstep(0.0085, 0.0065, np.abs(d)) * on
        self.paint(tape, rgb('1B1D20'), rough=0.5)
        teeth = smoothstep(0.0034, 0.0024, np.abs(d)) * on
        tooth = smoothstep(-0.3, 0.3, np.sin(along * 2 * np.pi / 0.0055))
        self.paint(teeth * tooth, rgb('585C61'), rough=0.34, metal=0.6)
        self.height += 0.0012 * teeth * (0.4 + 0.6 * tooth) - 0.0008 * np.exp(-(((np.abs(d) - 0.0088) / 0.0015) ** 2)) * on

    def frost(self, on):
        speck = smoothstep(0.55, 0.78, noise(self.P, 0.0032, 51)) * smoothstep(0.0, 0.5, noise(self.P, 0.045, 53))
        self.paint(speck * on * 0.6, rgb('DCE6EE'), rough=0.8)
        self.height += 0.0005 * speck * on


def segment_distance(u, v, a, b):
    a, b = np.array(a), np.array(b)
    ab = b - a
    p = np.c_[u, v] - a
    t = np.clip(p @ ab / (ab @ ab), 0, 1)
    d = p - t[:, None] * ab
    return np.linalg.norm(d, axis=1), t * np.linalg.norm(ab)


def arm_coords(sheet, j, s, side):
    sh, el, wr = j['shoulder_' + s], j['elbow_' + s], j['wrist_' + s]
    du, df = unit(el - sh), unit(wr - el)
    t = (sheet.P - sh) @ du
    s_fore = (sheet.P - el) @ df
    fore = s_fore > 0
    d = np.where(fore[:, None], df, du)
    origin = np.where(fore[:, None], el, sh)
    rel = sheet.P - origin
    radial = rel - np.sum(rel * d, 1)[:, None] * d
    dist = np.linalg.norm(radial, axis=1)
    radial = radial / np.maximum(dist, 1e-6)[:, None]
    outer = unit(np.cross(du, [0, 1.0, 0]))
    outer = outer if outer[2] > 0 else -outer
    mine = smoothstep(0.155, 0.19, sheet.x * side) * (dist < 0.14) * smoothstep(0.02, 0.05, t)
    return mine, t, s_fore, radial @ outer, radial[:, 1], dist


def jacket(sheet, ctx):
    j = ctx['joints']
    x, y, z = sheet.x, sheet.y, sheet.z
    sheet.paint(np.ones_like(x), OCHRE)
    front = sheet.N[:, 1] > 0
    yoke_z = np.where(front, 1.425 + 0.05 * smoothstep(0.02, 0.16, np.abs(x)), 1.40 + 0.04 * smoothstep(0.0, 0.18, np.abs(x)))
    arm_any = np.zeros_like(x)
    caps, patches = np.zeros_like(x), np.zeros_like(x)
    seams = []
    for s, side in SIDES.items():
        mine, t, s_fore, up, fwd, dist = arm_coords(sheet, j, s, side)
        mine = smoothstep(0.4, 0.6, mine)
        arm_any = np.maximum(arm_any, mine)
        cap_line = 0.105 + 0.07 * up
        cap = mine * smoothstep(0.0015, -0.0015, t - cap_line) * smoothstep(-0.45, -0.3, up)
        fore_cos = up - 0.12
        patch = mine * smoothstep(-0.02, 0.02, fore_cos) * smoothstep(-0.052, -0.048, s_fore)
        caps += cap
        patches = np.maximum(patches, patch)
        seams += [(t - cap_line, mine * (up > -0.4)), (fore_cos * 0.055, mine * smoothstep(-0.05, -0.045, s_fore)),
                  (s_fore + 0.05, mine * (up > 0.12)), (np.arccos(np.clip(-up, -1, 1)) * np.maximum(dist, 0.04), mine)]
    torso = 1 - arm_any
    yoke = torso * smoothstep(-0.0015, 0.0015, z - yoke_z)
    dark = np.maximum(np.clip(caps + yoke, 0, 1), patches)
    sheet.paint(dark, CHARCOAL, rough=0.54)
    sheet.mottle(0.13, 0.07, 61)
    sheet.mottle(0.016, 0.028, 63)
    seams.append((z - yoke_z, torso * (z < 1.55)))
    for d, on in seams:
        sheet.groove(d, on)
    side_plane = y - spine_center(z)
    sheet.groove(side_plane, torso * (np.abs(x) > 0.12) * (z < 1.38))
    sheet.groove(z - (HEM + 0.052), torso, depth=0.0012)
    sheet.height += 0.0016 * np.exp(-(((z - HEM - 0.04) / 0.008) ** 2)) * torso
    sheet.paint(smoothstep(HEM + 0.008, HEM + 0.004, z) * torso, sheet.colour.mean(0) * 0.6)
    front_on = torso * front * (y > 0.05)
    sheet.zip(x, z, front_on)
    sheet.groove(x - 0.026, front_on, depth=0.0012)
    for side in (-1, 1):
        a, b = (0.07, 1.085), (0.150, 0.99)
        d, along = segment_distance(x * side, z, a, b)
        sheet.zip(d, along, front_on * (x * side > 0))
        puller = smoothstep(0.006, 0.004, np.hypot((x * side - b[0]) / 0.7, (z - b[1] + 0.014) / 2.4))
        sheet.paint(puller * front_on, rgb('C8401E'), rough=0.4)
        sheet.height += 0.0018 * puller * front_on
    sheet.height += 0.0011 * fbm(sheet.P * [1, 1, 2.6], 0.03, 2, 65)


def collar(sheet, ctx):
    x, y, z = sheet.x, sheet.y, sheet.z
    sheet.paint(np.ones_like(x), OCHRE)
    radial = np.c_[x, y - 0.02]
    inward = np.sum(sheet.N[:, :2] * radial, 1) < 0
    sheet.paint(inward * 1.0, CHARCOAL * 0.8, rough=0.85)
    low_front = smoothstep(1.578, 1.575, z) * (y > 0.02) * ~inward
    sheet.paint(low_front, CHARCOAL, rough=0.54)
    sheet.mottle(0.1, 0.06, 71)
    front = (y > 0.08) * ~inward
    sheet.zip(x, z, front)
    sheet.groove(z - np.interp(y - 0.02, [-0.1, 0, 0.11], [1.66, 1.64, 1.61]), ~inward * 1.0)
    sheet.height += 0.0009 * fbm(sheet.P * [1, 1, 2.0], 0.025, 2, 73)


def hood(sheet, ctx):
    x, z = sheet.x, sheet.z
    sheet.paint(np.ones_like(x), OCHRE)
    sheet.mottle(0.12, 0.07, 81)
    sheet.groove(x, depth=0.0013)
    half = np.interp(z, [1.427, 1.47, 1.53, 1.61, 1.652], [0.016, 0.084, 0.128, 0.148, 0.09])
    edge = half - np.abs(x)
    sheet.paint(smoothstep(0.014, 0.012, edge) + smoothstep(1.632, 1.636, z), CHARCOAL, rough=0.55)
    sheet.groove(edge - 0.014, z < 1.63)
    sheet.groove(np.abs(x) - 0.55 * half, z < 1.6, depth=0.0006)
    sheet.height += 0.0012 * fbm(sheet.P * [1.4, 1, 1], 0.035, 2, 83)


def trousers(sheet, ctx):
    j = ctx['joints']
    x, y, z = sheet.x, sheet.y, sheet.z
    sheet.paint(np.ones_like(x), rgb('212328'), rough=0.77)
    sheet.mottle(0.12, 0.12, 91)
    sheet.mottle(0.014, 0.07, 93)
    for s, side in SIDES.items():
        hip, knee, ankle = j['hip_' + s], j['knee_' + s], j['ankle_' + s]
        mine = (x * side > 0) * 1.0
        cx = np.interp(z, [ankle[2], knee[2], hip[2]], [ankle[0], knee[0], hip[0]])
        cy = np.interp(z, [ankle[2], knee[2], hip[2]], [ankle[1], knee[1], hip[1]])
        across, ahead = (x - cx) * side, y - cy
        leg = mine * (z < 0.92)
        sheet.groove(y - cy, mine * (across > 0) * (z < 1.05))
        sheet.groove(y - cy + 0.008, leg * (across < 0))
        sheet.groove(z - knee[2] - 0.085 + 0.25 * np.maximum(ahead, 0), leg * (ahead > 0))
        sheet.groove(z - knee[2] + 0.075 - 0.2 * np.maximum(ahead, 0), leg * (ahead > 0))
        angle = np.arctan2(across, ahead)
        sheet.zip((angle - 0.75) * 0.085 - (z - 0.76) * 0.12, z, leg * (z > 0.66) * (z < 0.86) * (np.abs(angle - 0.75) < 0.5))
        patch = leg * smoothstep(0.445, 0.44, z + 0.6 * across) * (across < 0.01)
        sheet.paint(patch, rgb('141518'), rough=0.45)
        sheet.groove(z + 0.6 * across - 0.445, leg * (across < 0.01))
    sheet.groove(z - (TROUSER_HEM + 0.028), depth=0.0012)
    sheet.height += 0.0012 * fbm(sheet.P * [1, 1, 2.4], 0.032, 2, 95)
    sheet.frost(smoothstep(0.55, 0.3, z) * 0.8)


def hem(sheet, ctx):
    sheet.paint(np.ones_like(sheet.x), rgb('17181C'), rough=0.6)
    sheet.height += 0.0004 * noise(sheet.P, 0.003, 97)


def skin(sheet, ctx):
    x, y, z = sheet.x, sheet.y, sheet.z
    sheet.paint(np.ones_like(x), rgb('B98268'), rough=0.52)
    sheet.mottle(0.02, 0.07, 101)
    cheek = np.exp(-(((np.abs(x) - 0.042) / 0.022) ** 2 + ((z - 1.708) / 0.018) ** 2))
    nose = np.exp(-((x / 0.014) ** 2 + ((z - 1.718) / 0.014) ** 2)) * smoothstep(0.15, 0.17, y)
    sheet.paint(0.45 * np.maximum(cheek, nose), rgb('B8655A'))
    lips = smoothstep(1.0, 0.6, np.hypot(x / 0.025, (z - 1.6905 - 1.0 * x * x) / 0.0095)) * smoothstep(0.13, 0.145, y)
    sheet.paint(lips * 0.85, rgb('9C5751'), rough=0.38)
    sheet.paint(np.exp(-(((z - 1.6905) / 0.0012) ** 2)) * lips, rgb('5A2C2A'))
    stubble = smoothstep(1.70, 1.66, z) * (1 - lips) * smoothstep(0.1, 0.5, noise(sheet.P, 0.0016, 103))
    sheet.paint(stubble * 0.3, rgb('5C4640'))
    sheet.height += 0.00018 * noise(sheet.P, 0.0022, 105)


def gaiter(sheet, ctx):
    sheet.paint(np.ones_like(sheet.x), rgb('1D1E23'), rough=0.85)
    sheet.mottle(0.03, 0.1, 111)
    knit = np.sin(sheet.z * 2 * np.pi / 0.0065 + 1.6 * noise(sheet.P, 0.03, 113))
    sheet.height += 0.00055 * knit
    sheet.colour *= (1 + 0.1 * knit)[:, None]


def helmet(sheet, ctx):
    x, y, z = sheet.x, sheet.y, sheet.z
    sheet.paint(np.ones_like(x), rgb('2C3036'), rough=0.34)
    sheet.mottle(0.05, 0.05, 121)
    sheet.rough += 0.1 * fbm(sheet.P, 0.02, 3, 123)
    top = smoothstep(1.77, 1.775, z)
    sheet.paint(smoothstep(0.0195, 0.0185, np.abs(x)) * top, OCHRE, rough=0.3)
    sheet.paint(smoothstep(0.0028, 0.0018, np.abs(np.abs(x) - 0.0255)) * top, rgb('D8CDB4'))
    sheet.height += 0.0003 * smoothstep(0.02, 0.017, np.abs(x)) * top
    for cx, cy, rx, ry in ((0.052, 0.075, 0.0075, 0.026), (0.058, 0.0, 0.0075, 0.03), (0.05, -0.052, 0.0075, 0.022)):
        d = np.hypot((np.abs(x) - cx) / rx, (y - cy) / ry)
        slot = smoothstep(1.05, 0.9, d) * (z > 1.82)
        sheet.paint(slot, rgb('07080A'), rough=0.9)
        sheet.height += -0.0022 * slot + 0.0007 * np.exp(-(((d - 1.25) / 0.2) ** 2)) * (z > 1.82)
    back = smoothstep(1.05, 0.9, np.hypot((np.abs(x) - 0.028) / 0.016, (z - 1.772) / 0.006)) * (y < -0.04)
    sheet.paint(back, rgb('07080A'), rough=0.9)
    sheet.height -= 0.002 * back


def rubber(sheet, ctx):
    sheet.paint(np.ones_like(sheet.x), rgb('131417'), rough=0.72)
    sheet.height += 0.00025 * noise(sheet.P, 0.0025, 131)


def frame(sheet, ctx):
    sheet.paint(np.ones_like(sheet.x), rgb('0D0E11'), rough=0.38)


def band(sheet, ctx):
    z = sheet.z
    sheet.paint(np.ones_like(z), rgb('1A1B20'), rough=0.82)
    a = np.abs(np.arctan2(sheet.x, sheet.y - 0.047))
    mid = np.interp(a, [0.86, 1.3, np.pi], [1.757, 1.768, 1.752])
    sheet.paint(smoothstep(0.0036, 0.0026, np.abs(z - mid - 0.007)), rgb('2E8C8A'))
    sheet.paint(smoothstep(0.0022, 0.0014, np.abs(z - mid + 0.008)), rgb('C2952B'))
    sheet.height += 0.0003 * np.sin((z - mid) * 2 * np.pi / 0.0042)


def patch(sheet, ctx):
    sheet.paint(np.ones_like(sheet.x), rgb('B88A55'), rough=0.62)
    sheet.mottle(0.008, 0.12, 141)
    mid = np.interp(np.abs(np.arctan2(sheet.x, sheet.y - 0.047)), [1.3, np.pi], [1.768, 1.752])
    sheet.groove(np.abs(sheet.z - mid) - 0.0095, depth=0.0006, stitched=False)


def glove_local(sheet, ctx):
    s = 'L' if np.median(sheet.x) < 0 else 'R'
    wrist, axes = glove_frame(ctx['joints'], s, SIDES[s])
    return (sheet.P - wrist) @ axes.T, sheet.N @ axes.T


def glove(sheet, ctx):
    q, n = glove_local(sheet, ctx)
    along, across, palm = q[:, 0], q[:, 1], q[:, 2]
    sheet.paint(np.ones_like(along), rgb('2B2D33'), rough=0.62)
    sheet.mottle(0.02, 0.09, 151)
    leather = smoothstep(0.0, 0.5, n[:, 2]) * smoothstep(0.075, 0.06, along) + smoothstep(0.03, 0.04, palm) * (palm > 0.035)
    sheet.paint(leather, rgb('1B1A1A'), rough=0.42)
    sheet.height += 0.0004 * noise(sheet.P, 0.0022, 153) * np.clip(leather, 0, 1)
    fingers = along > 0.074
    for line in (-0.020, 0.0, 0.0204):
        sheet.groove(across - line, fingers, depth=0.0016, stitched=False)
    back = smoothstep(0.0, -0.4, n[:, 2])
    knuckle = np.exp(-(((along - 0.082) / 0.011) ** 2)) * back
    sheet.height += 0.0022 * knuckle * (0.55 + 0.45 * np.cos(across * 2 * np.pi / 0.0204))
    sheet.paint(knuckle * 0.8, rgb('1D1E22'), rough=0.5)
    sheet.groove(along - 0.062, back, depth=0.001)
    sheet.groove(along - 0.102, back, depth=0.001)
    sheet.groove(across - 0.014 + 0.25 * (along - 0.03), back * (along < 0.062), depth=0.0008)


def gauntlet(sheet, ctx):
    q, _ = glove_local(sheet, ctx)
    sheet.paint(np.ones_like(sheet.x), rgb('31333A'), rough=0.58)
    sheet.mottle(0.02, 0.08, 155)
    sheet.paint(smoothstep(-0.097, -0.1, q[:, 0]), rgb('131417'), rough=0.7)
    sheet.groove(q[:, 0] + 0.098)
    sheet.groove(q[:, 0] + 0.062)
    sheet.groove(q[:, 1], q[:, 2] < 0)
    sheet.height += 0.0008 * fbm(sheet.P, 0.018, 2, 157)


def shell(sheet, ctx):
    y, z = sheet.y, sheet.z
    sheet.paint(np.ones_like(z), BOOT_GREEN, rough=0.36)
    sheet.mottle(0.06, 0.05, 161)
    ankle_y = ctx['joints']['ankle_L'][1]
    rel = z - BOOT_Z
    sheet.paint(smoothstep(0.042, 0.04, rel), BOOT_GREEN * 0.55)
    sheet.groove(rel - 0.043, depth=0.0014, stitched=False)
    swoop = rel - 0.075 - 0.55 * (y - ankle_y)
    sheet.paint(smoothstep(0.016, 0.013, np.abs(swoop)) * (rel < 0.14), rgb('2E3236'), rough=0.3)
    sheet.groove(np.abs(swoop) - 0.019, rel < 0.14, depth=0.0008, stitched=False)
    scuff = smoothstep(0.35, 0.7, noise(sheet.P * [1, 0.15, 1], 0.003, 163)) * smoothstep(0.1, 0.06, rel)
    sheet.paint(scuff * 0.5, rgb('C3D6B0'), rough=0.6)
    sheet.frost(smoothstep(0.09, 0.04, rel) * smoothstep(0.12, 0.2, y - ankle_y) * 0.7)


def sole(sheet, ctx):
    sheet.paint(np.ones_like(sheet.x), rgb('17181B'), rough=0.88)
    tread = smoothstep(-0.2, 0.2, np.sin(sheet.y * 2 * np.pi / 0.022))
    sheet.height += 0.0018 * tread * (sheet.z < BOOT_Z + 0.012) + 0.0002 * noise(sheet.P, 0.002, 165)
    sheet.frost((sheet.z < BOOT_Z + 0.02) * 0.6)


def buckle(sheet, ctx):
    sheet.paint(np.ones_like(sheet.x), rgb('17181C'), rough=0.34)
    sheet.mottle(0.015, 0.12, 171)
    sheet.height += 0.0005 * np.sin(sheet.x * 2 * np.pi / 0.008) * (np.abs(sheet.N[:, 2]) > 0.6)


def metal(sheet, ctx):
    sheet.paint(np.ones_like(sheet.x), rgb('B9BEC4'), rough=0.28, metal=1.0)
    sheet.mottle(0.01, 0.12, 173)
    sheet.rough += 0.12 * fbm(sheet.P, 0.006, 3, 175)


def binding(sheet, ctx):
    sheet.paint(np.ones_like(sheet.x), rgb('1A1C20'), rough=0.42)
    sheet.mottle(0.02, 0.1, 177)
    sheet.paint(smoothstep(0.0026, 0.0016, np.abs(sheet.z - 0.058)) * (np.abs(sheet.N[:, 2]) < 0.5), rgb('B9BEC4'), metal=0.8)
    sheet.frost(0.4 * (sheet.N[:, 2] > 0.6))


def strap(sheet, ctx):
    sheet.paint(np.ones_like(sheet.x), rgb('1C1E24'), rough=0.74)
    sheet.mottle(0.02, 0.08, 181)
    sheet.height += 0.00025 * noise(sheet.P, 0.0028, 183)


def webbing_pad(sheet, ctx):
    sheet.paint(np.ones_like(sheet.x), rgb('35474B'), rough=0.7)
    sheet.mottle(0.02, 0.09, 185)
    sheet.height += 0.0003 * noise(sheet.P, 0.0034, 187)


def pack(sheet, ctx):
    x, z = sheet.x, sheet.z
    sheet.paint(np.ones_like(x), rgb('2F484E'), rough=0.6)
    sheet.mottle(0.08, 0.09, 191)
    for line in (1.165, 1.375):
        sheet.groove(z - line, np.abs(x) < 0.11)
    sheet.groove(np.abs(x) - 0.074, (z > 1.27) * (sheet.N[:, 1] < -0.6))
    sheet.height += 0.0011 * fbm(sheet.P * [1, 1, 1.8], 0.035, 2, 193)


def pack_panel(sheet, ctx):
    sheet.paint(np.ones_like(sheet.x), rgb('3A575E'), rough=0.58)
    sheet.mottle(0.05, 0.08, 195)
    sheet.groove(sheet.z - 1.168, depth=0.0007)
    sheet.height += 0.0009 * fbm(sheet.P, 0.025, 2, 197)


def zip_part(sheet, ctx):
    sheet.paint(np.ones_like(sheet.x), rgb('15161A'), rough=0.46)
    tooth = smoothstep(-0.3, 0.3, np.sin((sheet.x + sheet.z) * 2 * np.pi / 0.0075))
    sheet.paint(tooth * (sheet.N[:, 1] < -0.6), rgb('575B60'), rough=0.34, metal=0.6)
    sheet.height += 0.0012 * tooth


def pull(sheet, ctx):
    sheet.paint(np.ones_like(sheet.x), rgb('C8401E'), rough=0.45)
    sheet.height += 0.0004 * np.sin(sheet.z * 2 * np.pi / 0.006)


def plastic(sheet, ctx):
    sheet.paint(np.ones_like(sheet.x), rgb('131418'), rough=0.36)


def brass(sheet, ctx):
    sheet.paint(np.ones_like(sheet.x), rgb('D6AC55'), rough=0.3, metal=1.0)
    sheet.mottle(0.012, 0.16, 201)
    sheet.rough += 0.14 * fbm(sheet.P, 0.008, 3, 203)


def glass(sheet, ctx):
    lantern = ctx['points']['lantern']
    glow = np.exp(-(((sheet.z - lantern[2] + 0.008) / 0.012) ** 2 + ((sheet.x - lantern[0]) / 0.006) ** 2))
    sheet.paint(np.ones_like(sheet.x), rgb('D98E2E'), rough=0.1)
    sheet.paint(glow, rgb('FFE2A0'))


def leather(sheet, ctx):
    lantern = ctx['points']['lantern']
    r = np.hypot(sheet.x - lantern[0], (sheet.z - lantern[2]) / 1.12)
    sheet.paint(np.ones_like(r), rgb('231C18'), rough=0.6)
    sheet.mottle(0.008, 0.14, 205)
    sheet.paint(np.exp(-(((r - 0.0415) / 0.0022) ** 2)), rgb('C2952B'), rough=0.45)
    sheet.groove(r - 0.0362, depth=0.0006)


def cord(sheet, ctx):
    sheet.paint(np.ones_like(sheet.x), rgb('D0561C'), rough=0.6)
    braid = np.sin((sheet.z + 0.9 * sheet.x + 0.7 * sheet.y) * 2 * np.pi / 0.011)
    sheet.paint(smoothstep(0.45, 0.7, braid), rgb('15161A'))
    sheet.height += 0.0005 * braid


def ski(sheet, ctx):
    ski_topsheet(sheet, ctx, rgb)


PAINTERS = {'hem': hem, 'jacket': jacket, 'collar': collar, 'hood': hood, 'trousers': trousers, 'skin': skin, 'gaiter': gaiter,
            'helmet': helmet, 'rubber': rubber, 'frame': frame, 'band': band, 'patch': patch, 'glove': glove,
            'gauntlet': gauntlet, 'shell': shell, 'sole': sole, 'buckle': buckle, 'metal': metal,
            'binding': binding, 'strap': strap, 'webbing_pad': webbing_pad, 'pack': pack, 'pack_panel': pack_panel,
            'zip': zip_part, 'pull': pull, 'plastic': plastic, 'brass': brass, 'glass': glass, 'leather': leather,
            'cord': cord, 'ski': ski}

WEAVE = {'jacket': (0.0065, 0.00022), 'collar': (0.0065, 0.0002), 'hood': (0.0065, 0.00022),
         'trousers': (0.0065, 0.00022), 'pack': (0.0055, 0.00022), 'pack_panel': (0.0055, 0.0002),
         'gauntlet': (0.0055, 0.00018), 'strap': (0.0042, 0.0003), 'webbing_pad': (0.0048, 0.00028)}


def weave_slope(tx, ty, mpp, period, depth):
    out = []
    for coord in (tx, ty):
        steps = period / mpp
        phase = 2 * np.pi * coord / steps
        ridge = np.maximum(np.cos(phase), 0) ** 6
        slope = -6 * np.maximum(np.cos(phase), 0) ** 5 * np.sin(phase) * 2 * np.pi / period
        out.append((depth * slope, ridge))
    return out[0][0], out[1][0], np.maximum(out[0][1], out[1][1])


def dilate(img, mask, steps=12):
    img, mask = img.copy(), mask.copy()
    for _ in range(steps):
        acc = np.zeros_like(img)
        count = np.zeros(mask.shape, np.float32)
        for axis, shift in ((0, 1), (0, -1), (1, 1), (1, -1)):
            m = np.roll(mask, shift, axis)
            acc += np.roll(img, shift, axis) * m[..., None]
            count += m
        grow = ~mask & (count > 0)
        img[grow] = acc[grow] / count[grow][:, None]
        mask |= grow
    return img


def reject_misses(normal):
    trust = smoothstep(0.62, 0.86, normal[..., 2])
    for _ in range(5):
        trust = np.minimum.reduce([trust] + [np.roll(trust, s, a) for a in (0, 1) for s in (1, -1)])
    for _ in range(5):
        trust = sum(np.roll(trust, s, a) for a in (0, 1) for s in (1, -1)) / 4
    flat = np.array([0.0, 0.0, 1.0])
    return unit(flat + (normal - flat) * trust[..., None])


def save_map(path, data):
    img = bpy.data.images.new('out', SIZE, SIZE, alpha=False)
    img.pixels.foreach_set(np.dstack([np.clip(data, 0, 1), np.ones((SIZE, SIZE))]).astype(np.float32).ravel())
    img.file_format = 'PNG'
    img.filepath_raw = path
    img.save()
    bpy.data.images.remove(img)


def paint_all(work):
    scene = bpy.context.scene
    ctx = {'joints': {k: np.array(v) for k, v in scene['joints'].items()},
           'points': {k: np.array(v) for k, v in scene['points'].items()}}
    for atlas in ATLASES:
        objs = parts_of(atlas)
        tex = raster(objs)
        baked = reject_misses(np.load(f'{work}/{atlas}_normal.npy') * 2 - 1)
        ao_map = np.load(f'{work}/{atlas}_ao.npy')
        colour = np.zeros((SIZE, SIZE, 3), np.float32)
        orm = np.zeros((SIZE, SIZE, 3), np.float32)
        normal = np.zeros((SIZE, SIZE, 3), np.float32)
        for index, o in enumerate(objs):
            sel = tex['mask'] & (tex['obj'] == index)
            if not sel.any():
                continue
            P, N, T, B = (tex[k][sel].astype(np.float64) for k in 'PNTB')
            mpp = tex['mpp'][sel].astype(np.float64)
            part = o['part']
            ctx['object'] = o
            eps = 0.0007
            sheets = []
            for offset in (0, T * eps, B * eps):
                sheet = Sheet(P + offset, N, (0.5, 0.5, 0.5))
                PAINTERS[part](sheet, ctx)
                sheets.append(sheet)
            base = sheets[0]
            slope_x = (sheets[1].height - base.height) / eps
            slope_y = (sheets[2].height - base.height) / eps
            if part in WEAVE:
                ty, tx = np.nonzero(sel)
                wx, wy, ridge = weave_slope(tx + 0.5, ty + 0.5, mpp, *WEAVE[part])
                slope_x += wx
                slope_y += wy
                base.colour *= (1 + 0.075 * (ridge - 0.3))[:, None]
            detail = unit(np.c_[-np.clip(slope_x, -1.4, 1.4), -np.clip(slope_y, -1.4, 1.4), np.ones_like(slope_x)])
            n_base = baked[sel]
            normal[sel] = unit(np.c_[n_base[:, :2] + detail[:, :2], n_base[:, 2] * detail[:, 2]])
            ao = np.clip(ao_map[sel], 0, 1) ** 0.85
            colour[sel] = base.colour * (0.7 + 0.3 * ao)[:, None]
            orm[sel] = np.c_[ao, np.clip(base.rough, 0.05, 1), np.clip(base.metal, 0, 1)]
        save_map(f'{work}/{atlas}_color.png', dilate(colour, tex['mask']))
        save_map(f'{work}/{atlas}_orm.png', dilate(orm, tex['mask']))
        save_map(f'{work}/{atlas}_normal.png', dilate(normal, tex['mask']) * 0.5 + 0.5)
        print('painted', atlas, round(float(tex['mask'].mean()), 3), flush=True)
