"""Layer 2 of the rock arrays: 256 m of jointed wall, grained with layers 0 and 1.

python cliff.py <public/textures> <public/textures/rock_cliff> [preview.png]
"""

import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.append(str(Path(__file__).resolve().parents[1] / "textures"))
from pack import pack

N = 2048
METRES = 256.0
STEP = METRES / N
DEEP = 32.0

scans, stem = Path(sys.argv[1]), sys.argv[2]
rng = np.random.default_rng(23)
row, col = np.mgrid[0:N, 0:N].astype(np.float32) * STEP
freq = np.fft.fftfreq(N, STEP)
FU, FY = np.meshgrid(freq, freq)


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def noise(across, up, power=3.2):
    spectrum = np.fft.fft2(rng.standard_normal((N, N)))
    k2 = (FU * across) ** 2 + (FY * up) ** 2
    out = np.real(np.fft.ifft2(spectrum * (1 + k2) ** (-power / 2))).astype(np.float32)
    return (out - out.mean()) / out.std()


def blur(a, metres):
    k = np.exp(-2 * (np.pi * metres) ** 2 * (FU ** 2 + FY ** 2))
    if a.ndim == 3:
        return np.stack([blur(a[..., i], metres) for i in range(3)], -1)
    return np.real(np.fft.ifft2(np.fft.fft2(a) * k)).astype(np.float32)


def scan(name, times, shift, flip=False):
    def tile(file):
        a = np.asarray(Image.open(scans / f"rock_{name}_{file}").convert("RGB"), np.float32)
        a = cv2.resize(a, (N // times, N // times), interpolation=cv2.INTER_AREA)
        a = np.roll(np.tile(a, (times, times, 1)), (int(shift[1] * N), int(shift[0] * N)), (0, 1))
        return a[:, ::-1] if flip else a

    albedo = tile("albedo.webp") / 255
    albedo = np.where(albedo <= 0.04045, albedo / 12.92, ((albedo + 0.055) / 1.055) ** 2.4)
    height = tile("normal.avif")[..., 2]
    return albedo, (height - height.mean()) / height.std()


def between(a, b, w):
    return a + (b - a) * (w[..., None] if a.ndim == 3 else w)


def quilt(name, times, across, up):
    one, two = scan(name, times, (0, 0)), scan(name, times, (0.37, 0.61), True)
    w = smooth(-0.12, 0.12, noise(across, up) + (two[1] - one[1]) * 0.35)
    return [between(a, b, w) for a, b in zip(one, two)]


slab, slab_height = quilt("face", 8, 34, 34)
wall, wall_height = quilt("strata", 4, 40, 60)


def cut(along, length, sizes, odds):
    edges = [0.0]
    while edges[-1] < length - sizes[-1]:
        edges.append(edges[-1] + rng.choice(sizes, p=odds) * rng.uniform(0.8, 1.25))
    edges = np.array(edges[:-1] + [length], np.float32)
    at = np.clip(np.searchsorted(edges, along) - 1, 0, len(edges) - 2)
    return at, along - edges[at], edges[at + 1] - along


def blocks(tall, wide, wander, step, lean):
    level = (row + noise(90, 90) * wander + noise(11, 11) * 0.5) % METRES
    bed, down, up = cut(level, METRES, *tall)
    side = col + noise(60, 60) * wander * 0.6 + noise(7, 7) * 0.35
    out, joint = np.zeros((N, N), np.float32), np.zeros((N, N), np.float32)
    proud = rng.uniform(-1, 1, bed.max() + 1)
    for i in range(bed.max() + 1):
        here = bed == i
        across = (side[here] + rng.uniform(0, METRES) + down[here] * rng.uniform(-0.3, 0.3)) % METRES
        block, left, right = cut(across, METRES, *wide)
        count = block.max() + 1
        rise = proud[i] * 0.8 + rng.uniform(-1, 1, count) * rng.choice([0.25, 1], count)
        tip, turn = rng.uniform(-1, 1, count) * lean, rng.uniform(-1, 1, count) * lean
        out[here] = rise[block] * step + tip[block] * (down[here] - up[here]) / 2 + turn[block] * (left - right) / 2
        joint[here] = np.minimum(np.minimum(left, right) * 1.3, np.minimum(down[here], up[here]))
    return out, joint


major, seam = blocks(([5, 8, 13, 20], [0.3, 0.35, 0.25, 0.1]), ([5, 9, 15, 24], [0.3, 0.35, 0.25, 0.1]), 3, 1.45, 0.24)
minor, chink = blocks(([1.6, 2.7, 4.4], [0.35, 0.4, 0.25]), ([1.8, 3.4, 6.2], [0.35, 0.4, 0.25]), 1.6, 0.5, 0.2)
broken = smooth(-0.5, 0.7, noise(30, 30) + noise(6, 6) * 0.3)
worn = noise(1.3, 1.3)

round_off = smooth(-0.1, 1.2, noise(9, 9) + noise(2, 2) * 0.3)
height = between(blur(major, 0.2), blur(major, 0.65), round_off) + between(blur(minor, 0.1), blur(minor, 0.3), round_off) * broken + noise(38, 130) * 2.3 + noise(90, 150) * 2.2 + noise(6, 9) * 0.35
height -= np.exp(-seam / (0.22 + 0.3 * smooth(0, 2, worn))) * smooth(0, 1.2, noise(7, 7)) * 0.55
height -= np.exp(-chink / 0.16) * broken * smooth(0, 1.4, noise(4, 4)) * 0.2
height += slab_height * 0.08 + wall_height * 0.3 + worn * 0.05
fallen = smooth(0.95, 1.1, noise(26, 40) + noise(4, 6) * 0.12)
height -= fallen * 0.8
height -= height.mean()

slope_u = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) / (2 * STEP)
slope_y = (np.roll(height, 1, 0) - np.roll(height, -1, 0)) / (2 * STEP)
cavity = np.ones_like(height)
for metres, depth in ((0.35, 0.5), (1.1, 1.3), (3.6, 3.4)):
    cavity *= 1 - 0.2 * np.clip((blur(height, metres) - height) / depth, 0, 1)

luma = np.array((0.2126, 0.7152, 0.0722), np.float32)


def flatten(a):
    return a / np.maximum(blur(a @ luma, 9), 1e-3)[..., None]


rock = between(flatten(slab), flatten(wall), smooth(0.35, 1.2, noise(44, 60) + slab_height * 0.12) * 0.75)
grey = (rock @ luma)[..., None]
ochre = smooth(0.6, 1.9, noise(38, 44) + noise(5, 9) * 0.3 + fallen * 1.6)
rock = grey * (np.array((1.09, 0.995, 0.885), np.float32) + (rock / np.maximum(grey, 1e-3) - 1) * 0.25)
rock *= between(np.ones((N, N, 3), np.float32) * (1.0, 1.0, 1.0), np.array((1.1, 1.0, 0.86), np.float32), ochre)
grime = smooth(0.2, 1.5, noise(24, 30) + noise(3, 5) * 0.35) * (1 - fallen)
tone = 1 + 0.07 * np.tanh(major) + 0.05 * np.tanh(minor * 2) * broken
albedo = 0.165 * rock ** 0.7 * (cavity * tone * (1 - grime * 0.16) * (1 + noise(60, 60) * 0.07))[..., None]
albedo = np.clip(albedo, 0.02, 0.62)
encoded = np.where(albedo <= 0.0031308, albedo * 12.92, 1.055 * albedo ** (1 / 2.4) - 0.055)


def save(path, rgb, quality):
    cv2.imwrite(path, np.clip(rgb[..., ::-1] * 255 + 0.5, 0, 255).astype(np.uint8), [cv2.IMWRITE_WEBP_QUALITY, quality])


save(stem + "_albedo.webp", encoded, 80)
normal = np.stack((0.5 - slope_u / 5, 0.5 - slope_y / 5, height / DEEP + 0.5), -1)
pack(Path(stem + "_normal"), np.clip(normal * 255 + 0.5, 0, 255).astype(np.uint8))
print("albedo", albedo.mean((0, 1)).round(3), "height", float(height.min()), float(height.max()), "slope", float(np.abs(slope_y).mean()))

if len(sys.argv) > 3:
    normal = np.stack((-slope_u, -slope_y, np.ones_like(height)), -1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    sun = np.array((0.55, 0.45, 0.7), np.float32)
    lit = np.clip(normal @ (sun / np.linalg.norm(sun)), 0, 1) * 1.6 + 0.35
    cv2.imwrite(sys.argv[3], np.clip((albedo * lit[..., None] / 0.9) ** (1 / 2.2) * 255, 0, 255).astype(np.uint8)[..., ::-1])
