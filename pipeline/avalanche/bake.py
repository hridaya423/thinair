from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import zoom


N = 256
D = 80
SHAPE = (D, N, N)
Z, Y, X = np.ogrid[-1:1:complex(D), 1:-1:complex(N), -1:1:complex(N)]
Z, Y, X = [v.astype('f') for v in (Z, Y, X)]


def bake(index):
    rng = np.random.default_rng(index + 8326)
    density = np.full(SHAPE, -1, dtype='f')
    parents = [(np.zeros(3), 0.58)]
    for children in (15, 7, 5, 0):
        sprouts = []
        for centre, radius in parents:
            slices = tuple(slice(max(0, int((1 + c - radius - .14) * n / 2)),
                                 min(n, int((1 + c + radius + .14) * n / 2)))
                           for c, n in zip(centre * [1, -1, 1], SHAPE))
            z, y, x = slices
            distance = np.sqrt((Z[z] - centre[0])**2 + (Y[:, y] - centre[1])**2 + (X[:, :, x] - centre[2])**2)
            np.maximum(density[slices], radius - distance, out=density[slices])
            for _ in range(children):
                direction = rng.normal(size=3)
                origin = centre + direction / np.linalg.norm(direction) * radius * rng.uniform(.70, 1.01)
                if np.linalg.norm(origin) < .8:
                    sprouts.append((origin, radius * rng.uniform(.26, .56)))
        parents = sprouts
    for n, amplitude in [(7, .064), (15, .046), (32, .032), (67, .021), (130, .013), (256, .008)]:
        noise = rng.standard_normal((min(n, D), n, n), dtype='f')
        density += zoom(noise, np.array(SHAPE) / noise.shape, order=1) * amplitude
    edge = np.maximum(np.abs(X), np.abs(Y))
    density = np.clip((density + .06) * 6, 0, 1) * np.clip((.976 - edge) * 9, 0, 1)
    tau = density * (22 / D)
    weight = np.exp(tau - tau.cumsum(0)) * (-np.expm1(-tau))
    alpha = weight.sum(0)
    weight /= np.maximum(alpha, 1e-6)

    def transmission(axis, sign):
        along = np.flip(density, axis) if sign else density
        t = np.exp(along.cumsum(axis) * (-13 / N))
        return (weight * (np.flip(t, axis) if sign else t)).sum(0)

    left, right = transmission(2, False), transmission(2, True)
    top, bottom = transmission(1, False), transmission(1, True)
    ambient = (top + bottom + left + right) * .25
    rgba = np.stack([.5 + .5 * (right - left), .5 + .5 * (top - bottom), ambient, alpha], axis=-1)
    return np.rint(rgba.clip(0, 1) * 255).astype('uint8')


if __name__ == '__main__':
    with ThreadPoolExecutor(3) as pool:
        tiles = list(pool.map(bake, range(16)))
    atlas = np.vstack([np.hstack(tiles[i:i+4]) for i in range(0, 16, 4)])
    Image.fromarray(atlas).save(Path(__file__).resolve().parents[2] / 'public/textures/avalanche_density.png')
