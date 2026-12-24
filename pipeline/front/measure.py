"""One head for every part of the title scene. Metres, Blender axes: +X is the viewer's right, +Y goes into the head, +Z is up.
The origin is the point of the glass that is nearest to the camera."""
import numpy as np

GLASS_RADIUS = 0.115
GLASS_CROWN = 0.30
GLASS_HALF = np.array([
    (0, 44), (30, 43.6), (57, 40.5), (76, 32), (86.5, 17), (89, 0), (86, -18), (76, -33), (60, -42.5),
    (43, -45), (30, -40.5), (21.5, -29), (12, -18.5), (0, -15),
]) / 1000
RIM = dict(width=0.009, proud=0.003, depth=0.026)
FOAM = dict(width=0.013)

CRANIUM = dict(at=(0, 0.140, 0.015), size=(0.078, 0.102, 0.108))
JAW = dict(at=(0, 0.108, -0.082), size=(0.060, 0.080, 0.062))
NOSE = dict(a=(0, 0.036, -0.012), b=(0, 0.016, -0.050), ra=0.010, rb=0.0125)
MOUTH = dict(at=(0, 0.050, -0.090), size=(0.030, 0.024, 0.020))
NECK = dict(a=(0, 0.150, -0.10), b=(0, 0.175, -0.30), r=0.064)
KNIT = 0.0045

HELMET = dict(at=(0, 0.152, 0.040), size=(0.121, 0.150, 0.130), wall=0.016)
BROW = [(0.000, 0.0560), (0.040, 0.0550), (0.070, 0.0480), (0.090, 0.0360), (0.101, 0.012), (0.106, -0.020), (0.108, -0.060)]

COLLAR = dict(at=(0, 0.160), size=(0.100, 0.106), top=-0.118, bottom=-0.215, wall=0.012, slit=0.018)
SHOULDERS = dict(at=(0, 0.180, -0.325), size=(0.255, 0.125, 0.125))
STRAPS = dict(x=0.098, width=0.045)

CAMERA = dict(
    rest=dict(fov=20, distance=0.363, target=(0, 0, -0.004)),
    wide=dict(fov=28, distance=1.15, target=(0, 0.05, -0.05)),
    swing=25,
)


def glass_y(x, z):
    x, z = np.asarray(x, float), np.asarray(z, float)
    return GLASS_RADIUS - np.sqrt(np.maximum(GLASS_RADIUS ** 2 - x ** 2, 1e-8)) + z ** 2 / (2 * GLASS_CROWN)


def glass_normal(x, z):
    x, z = np.asarray(x, float), np.asarray(z, float)
    dx = x / np.sqrt(np.maximum(GLASS_RADIUS ** 2 - x ** 2, 1e-8))
    n = np.stack([dx, -np.ones_like(dx), z / GLASS_CROWN], -1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def glass_uv(x, z):
    """Texture coordinates of the glass: u runs along the bend from the viewer's left to the right, v runs upwards."""
    reach = np.arcsin(GLASS_HALF[:, 0].max() / GLASS_RADIUS)
    lo, hi = GLASS_HALF[:, 1].min(), GLASS_HALF[:, 1].max()
    return np.stack([np.arcsin(np.asarray(x, float) / GLASS_RADIUS) / reach * 0.5 + 0.5, (np.asarray(z, float) - lo) / (hi - lo)], -1)


def outline(count=400, grow=0.0):
    """Closed outline of the glass in (x, z), clockwise from the top middle, optionally grown outwards."""
    right = GLASS_HALF
    left = right[1:-1][::-1] * (-1, 1)
    p = np.concatenate([right, left])
    n, t = len(p), np.linspace(0, 1, 40, endpoint=False)[:, None]
    dense = np.concatenate([
        0.5 * (2 * p[i] + (p[(i + 1) % n] - p[i - 1]) * t + (2 * p[i - 1] - 5 * p[i] + 4 * p[(i + 1) % n] - p[(i + 2) % n]) * t ** 2
               + (3 * p[i] - p[i - 1] - 3 * p[(i + 1) % n] + p[(i + 2) % n]) * t ** 3) for i in range(n)])
    step = np.linalg.norm(np.roll(dense, -1, 0) - dense, axis=1)
    s = np.concatenate([[0], np.cumsum(step)])
    at = np.linspace(0, s[-1], count, endpoint=False)
    closed = np.concatenate([dense, dense[:1]])
    q = np.stack([np.interp(at, s, closed[:, k]) for k in (0, 1)], -1)
    if grow:
        d = np.roll(q, -1, 0) - np.roll(q, 1, 0)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        q = q + np.stack([-d[:, 1], d[:, 0]], -1) * grow
    return q


def rim_point(x, z, out=0.0):
    """A point on the glass surface, moved `out` metres along its normal. Works outside the outline too."""
    return np.stack([np.asarray(x, float), glass_y(x, z), np.asarray(z, float)], -1) + glass_normal(x, z) * np.asarray(out)[..., None]
