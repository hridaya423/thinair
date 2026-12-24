import numpy as np

from lib import smoothstep, noise, fbm

SKI_HALF = 0.0525

CHOUGH_RIGHT_HALF_XY = [
    (0.000, 1.545), (0.010, 1.530), (0.019, 1.505), (0.023, 1.470), (0.021, 1.445), (0.030, 1.425),
    (0.052, 1.415), (0.075, 1.385), (0.091, 1.335), (0.099, 1.265), (0.099, 1.185), (0.096, 1.085),
    (0.085, 1.160), (0.080, 1.070), (0.069, 1.160), (0.062, 1.085), (0.052, 1.185), (0.043, 1.130),
    (0.034, 1.225), (0.022, 1.250), (0.018, 1.180), (0.027, 1.085), (0.041, 0.990), (0.020, 1.025),
    (0.000, 0.975)]
BEAK = [(-0.009, 1.536), (0.000, 1.615), (0.009, 1.536), (0.000, 1.546)]


def polygon(points):
    return np.array(points, float)


def inside(x, y, poly):
    result = np.zeros(len(x), bool)
    for (x0, y0), (x1, y1) in zip(poly, np.roll(poly, -1, 0)):
        if y0 == y1:
            continue
        crosses = ((y0 > y) != (y1 > y)) & (x < (x1 - x0) * (y - y0) / (y1 - y0) + x0)
        result ^= crosses
    return result


def edge_distance(x, y, poly):
    best = np.full(len(x), 1e9)
    p = np.c_[x, y]
    for a, b in zip(poly, np.roll(poly, -1, 0)):
        ab = b - a
        if ab @ ab < 1e-10:
            continue
        t = np.clip((p - a) @ ab / (ab @ ab), 0, 1)
        best = np.minimum(best, np.linalg.norm(p - a - t[:, None] * ab, axis=1))
    return best


def signed(x, y, poly):
    return np.where(inside(x, y, poly), -1.0, 1.0) * edge_distance(x, y, poly)


def fill(d):
    return smoothstep(0.0008, -0.0008, d)


def ski_topsheet(sheet, ctx, rgb):
    o = ctx['object']
    x, y = sheet.x - o['ski_x'], sheet.y - o['ski_y0']
    nz = sheet.N[:, 2]
    top = smoothstep(0.35, 0.6, nz)
    bottom = smoothstep(-0.4, -0.7, nz)
    red, black, cream = rgb('CF2D19'), rgb('121316'), rgb('EBDFC2')
    sheet.paint(np.ones_like(x), rgb('1B1C20'), rough=0.4)

    across = x + np.sign(o['ski_x']) * SKI_HALF
    sheet.paint(top, red, rough=0.26)
    shade = fbm(np.c_[across * 2.5, y * 0.35, y * 0], 0.05, 3, 211)
    sheet.colour *= (1 + 0.07 * shade * top)[:, None]

    for k, (start, width) in enumerate(((0.80, 0.012), (0.76, 0.006), (0.735, 0.003))):
        line = y - start - 0.9 * np.abs(across)
        sheet.paint(fill(np.abs(line) - width / 2) * top, cream if k != 1 else rgb('E8892B'))
    tail = y - 0.40 - 0.9 * np.abs(across)
    sheet.paint(fill(tail) * top, black)
    sheet.paint(fill(np.abs(tail - 0.012) - 0.004) * top, cream)
    for k in range(5):
        chevron = np.abs(y - 0.10 - 0.052 * k - 0.9 * np.abs(across)) - (0.010 - 0.0015 * k)
        sheet.paint(fill(chevron) * top, red)

    right = polygon(CHOUGH_RIGHT_HALF_XY)
    mirrored = np.abs(across)
    bird = signed(mirrored, y, np.r_[right, [(-0.01, right[-1, 1]), (-0.01, right[0, 1])]])
    sheet.paint(fill(bird - 0.0055) * top, cream)
    sheet.paint(fill(bird) * top, black, rough=0.3)
    for a, b in (((0.028, 1.405), (0.092, 1.27)), ((0.028, 1.375), (0.078, 1.245)), ((0.026, 1.343), (0.062, 1.225))):
        a, b = np.array(a), np.array(b)
        p = np.c_[mirrored, y]
        t = np.clip((p - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
        feather = np.linalg.norm(p - a - t[:, None] * (b - a), axis=1) - 0.0018
        sheet.paint(fill(feather) * top * fill(bird), rgb('3A4250'))
    beak = signed(across, y, polygon(BEAK))
    sheet.paint(fill(beak - 0.0025) * top, black)
    sheet.paint(fill(beak) * top, rgb('F2B81E'))
    for side in (-1, 1):
        eye = np.hypot(across - side * 0.009, y - 1.506)
        sheet.paint(fill(eye - 0.0048) * top, cream)
        sheet.paint(fill(eye - 0.0026) * top, black)

    sheet.paint(bottom, black, rough=0.2)
    sheet.paint(bottom * fill(np.abs(y - 1.45 - 0.9 * np.abs(across)) - 0.018), red)
    sheet.paint(bottom * fill(np.abs(y - 1.39 - 0.9 * np.abs(across)) - 0.006), cream)

    base_z = np.interp(y, [0, 0.1, 1.5, 1.75], [0.016, 0.0, 0.0, 0.085])
    edge = fill(np.abs(sheet.z - base_z - 0.0022) - 0.0017) * smoothstep(0.6, 0.35, np.abs(nz))
    sheet.paint(edge, rgb('C4C8CD'), rough=0.24, metal=1.0)

    scratch = smoothstep(0.6, 0.8, noise(sheet.P * [1, 0.05, 1], 0.0014, 213)) * smoothstep(0.2, 0.6, noise(sheet.P, 0.07, 215))
    sheet.paint(scratch * top * 0.3, rgb('E5C9C0'), rough=0.5)
    sheet.height -= 0.00012 * scratch * top
    sheet.frost(top * smoothstep(0.35, 0.05, np.abs(y - 0.62)) * 0.55)
