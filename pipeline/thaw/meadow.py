"""Thawed alpine meadow, 6 m square: grass that a winter of snow pressed flat, low shrubs, mud, puddles and stones. python meadow.py <textures dir> [size]"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, zoom

sys.path.append(str(Path(__file__).resolve().parents[1] / "textures"))
from pack import pack

OUT = sys.argv[1]
SIZE = int(sys.argv[2]) if len(sys.argv) > 2 else 2048
N = 4096
METRES = 6.0
PX = N / METRES
RELIEF = 0.3
rng = np.random.default_rng(7319)
blur = lambda a, metres: gaussian_filter(a, metres * PX, mode="wrap")


def field(metres):
    k = max(1, int(metres * PX / 6))
    n = N // k if N % k == 0 else N // (k := 2 ** int(np.log2(k)))
    a = gaussian_filter(rng.standard_normal((n, n)).astype("f4"), metres * PX / k / 2.5, mode="wrap")
    a = zoom(a, k, order=1, mode="grid-wrap", grid_mode=True)
    return (a / a.std()).astype("f4")


wide, middle, small, fine = field(1.5), field(0.55), field(0.16), field(0.03)
mud = np.clip((wide * 0.8 + middle * 0.55 - 0.75) * 2.2, 0, 1)
height = 0.024 * wide + 0.02 * middle + 0.004 * small + 0.002 * fine - 0.03 * mud

colour = np.empty((N, N, 3), "f4")
earth = np.array([0.062, 0.043, 0.029]) * (1 + 0.22 * small[..., None] + 0.2 * fine[..., None]).clip(0.3, 1.9)
colour[:] = earth
low = blur(height, 0.1)
pool = np.clip((mud - 0.93) * 12 - middle * 0.9 - 0.8, 0, 1)
level = np.percentile(height[pool > 0.5], 45) if (pool > 0.5).any() else 0
height = height * (1 - pool) + level * pool
colour = colour * (1 - pool[..., None]) + np.array([0.03, 0.026, 0.022]) * pool[..., None]

top = height.copy()


def blades(x, y, angle, length, width, lift, tint, shade):
    steps = 90
    bend = rng.normal(0, 0.3, len(x))
    px, py = x.copy(), y.copy()
    start = height[py.astype(int) % N, px.astype(int) % N]
    for k in range(steps):
        t = k / steps
        a = angle + bend * t
        px += np.cos(a) * length / steps
        py += np.sin(a) * length / steps
        z = np.maximum(start, height[py.astype(int) % N, px.astype(int) % N]) + lift * t * (1 - t) * 4 + 0.004
        w = width * (1 - t * 0.8)
        for s in (-1, -0.33, 0.33, 1):
            i = np.round(px - np.sin(a) * w * s).astype(int) % N
            j = np.round(py + np.cos(a) * w * s).astype(int) % N
            high = z - abs(s) * 0.001
            on = high > top[j, i]
            i, j, high = i[on], j[on], high[on]
            top[j, i] = high
            colour[j, i] = tint[on] * (shade + (1 - shade) * min(1, t * 2.4)) * (1.12 - 0.3 * (s > 0))


PALE, STRAW, RUST, DEAD, GREEN = [np.array(c) for c in ([0.42, 0.315, 0.165], [0.29, 0.185, 0.082], [0.19, 0.092, 0.037], [0.13, 0.092, 0.058], [0.1, 0.098, 0.036])]


def tints(n, shares):
    base = np.array([PALE, STRAW, RUST, DEAD, GREEN])[rng.choice(5, n, p=shares)]
    return base * (0.65 + 0.7 * rng.random((n, 1)))


lay = 1.25
for size, shares in ((52000, [0.05, 0.22, 0.32, 0.36, 0.05]), (46000, [0.16, 0.36, 0.26, 0.17, 0.05])):
    x, y = rng.random((2, size)) * N
    i, j = x.astype(int), y.astype(int)
    on = rng.random(size) > mud[j, i] * 1.25 + 0.06
    x, y, i, j = x[on], y[on], i[on], j[on]
    n = len(x)
    angle = lay + 0.55 * wide[j, i] + 0.6 * middle[j, i] + rng.normal(0, 0.3, n)
    blades(x, y, angle, (0.09 + 0.17 * rng.random(n)) * PX, (0.0011 + 0.0016 * rng.random(n)) * PX, 0.006 + 0.02 * rng.random(n) ** 2, tints(n, shares), 0.5)

count, each = 4200, 46
cx, cy = rng.random((2, count)) * N
at = cy.astype(int), cx.astype(int)
keep = (mud[at] < 0.35) & (rng.random(count) < 0.72 + 0.2 * middle[at])
cx, cy, at = cx[keep], cy[keep], (at[0][keep], at[1][keep])
turn = lay + 0.6 * wide[at] + 0.75 * middle[at] + rng.normal(0, 0.22, len(cx))
broad = (0.012 + 0.03 * rng.random(len(cx)) ** 1.5) * PX
long = (0.12 + 0.24 * rng.random(len(cx))) * PX
kin = tints(len(cx), [0.24, 0.4, 0.2, 0.13, 0.03])
kin = kin * 0.42 + kin.mean(0) * 0.58 * (1 + 0.16 * middle[at] + 0.12 * wide[at])[:, None].clip(0.5, 1.6)
order = np.argsort(rng.random(len(cx)))
for part in np.array_split(order, 6):
    height = np.maximum(height, top - 0.004)
    share = rng.normal(0, 1, (len(part), each))
    x = (cx[part, None] - np.sin(turn[part, None]) * share * broad[part, None]).ravel()
    y = (cy[part, None] + np.cos(turn[part, None]) * share * broad[part, None]).ravel()
    gather = np.arctan2(share * broad[part, None] * 0.75, long[part, None])
    angle = (turn[part, None] - gather).ravel() + rng.normal(0, 0.07, len(x))
    tint = np.repeat(kin[part], each, 0) * (0.72 + 0.56 * rng.random((len(x), 1)))
    blades(x, y, angle, np.repeat(long[part], each) * (0.75 + 0.45 * rng.random(len(x))), (0.0011 + 0.0014 * rng.random(len(x))) * PX, 0.004 + 0.011 * rng.random(len(x)), tint, 0.42)

shrub = np.clip((field(0.9) * 0.8 + middle * 0.5 - 1.15) * 3, 0, 1)
x, y = rng.random((2, 90000)) * N
on = rng.random(len(x)) < shrub[y.astype(int), x.astype(int)]
x, y = x[on], y[on]
twig = np.array([[0.085, 0.038, 0.022], [0.06, 0.05, 0.024], [0.13, 0.075, 0.04]])[rng.choice(3, len(x), p=[0.5, 0.3, 0.2])] * (0.6 + 0.8 * rng.random((len(x), 1)))
blades(x, y, rng.normal(lay, 1.3, len(x)), (0.02 + 0.06 * rng.random(len(x))) * PX, (0.0014 + 0.0022 * rng.random(len(x))) * PX, 0.012 + 0.035 * rng.random(len(x)), twig, 0.4)

for _ in range(330):
    x, y = rng.random(2) * N
    if rng.random() > 0.3 + mud[int(y), int(x)]:
        continue
    r = min(0.016 * (1 - rng.random()) ** -0.62, 0.17) * PX
    reach = int(r * 1.5)
    if reach < 3:
        continue
    j, i = np.mgrid[-reach:reach + 1, -reach:reach + 1] / r
    solid = np.full(i.shape, 9.0)
    for a in np.sort(rng.random(7)) * 2 * np.pi:
        slope = 0.35 + 0.9 * rng.random()
        solid = np.minimum(solid, (0.72 + 0.3 * rng.random() - np.cos(a) * i - np.sin(a) * j) * slope)
    solid = np.minimum(solid, 0.42 + 0.12 * i * rng.normal() + 0.12 * j * rng.normal())
    rows, cols = (int(y) + np.arange(-reach, reach + 1)) % N, (int(x) + np.arange(-reach, reach + 1)) % N
    at = np.ix_(rows, cols)
    z = height[int(y), int(x)] + (solid - 0.08) * r / PX
    z += 0.004 * small[at] + 0.002 * fine[at]
    on = (solid > 0) & (z > top[at] - 0.012)
    grey = np.array([0.17, 0.162, 0.15]) * (0.6 + 0.75 * rng.random())
    skin = grey * (1 + 0.16 * small[at][..., None] + 0.14 * fine[at][..., None])
    colour[at] = np.where(on[..., None], skin, colour[at])
    top[at] = np.where(on, z, top[at])

shade = np.ones((N, N), "f4")
for metres, depth in ((0.012, 0.008), (0.04, 0.02), (0.12, 0.06)):
    shade *= 1 - 0.55 * np.clip((blur(top, metres) - top) / depth, 0, 1)
colour *= shade[..., None]

k = N // SIZE
less = lambda a: a.reshape(SIZE, k, SIZE, k, -1).mean((1, 3)).squeeze()
colour, top = less(colour), less(gaussian_filter(top, 0.8, mode="wrap"))
srgb = np.where(colour < 0.0031308, colour * 12.92, 1.055 * colour.clip(1e-6) ** (1 / 2.4) - 0.055)
step = METRES / SIZE * 2
dx = (np.roll(top, -1, 1) - np.roll(top, 1, 1)) / step
dy = (np.roll(top, -1, 0) - np.roll(top, 1, 0)) / step
long = np.sqrt(1 + dx * dx + dy * dy)
lo, hi = np.percentile(top, [0.3, 99.7])
print("height", lo, hi, "mean colour", colour.mean((0, 1)))
normal = np.stack([0.5 - dx / long / 2, 0.5 - dy / long / 2, ((top - lo) / (hi - lo)).clip(0, 1)], -1)
colour, slope = ((a.clip(0, 1) * 255).round().astype("u1") for a in (srgb, normal))
Image.fromarray(colour).save(f"{OUT}/thaw_albedo.webp", quality=88, method=5)
pack(Path(OUT) / "thaw_normal", slope)
