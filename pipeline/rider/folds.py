"""Simulate a nylon sleeve on two bent arms and bake DIR/folds.png for embed.py.

blender --background --factory-startup --python folds.py -- --work DIR --arm left|right
python folds.py --work DIR
Red and green hold the normal, blue holds the height from -8 to 8 mm. The left arm is the lower half.
"""
import argparse
import os
import sys

import numpy as np

RING, FROM, TO = 0.366, -0.24, 0.16
AROUND, ALONG = 156, 170
RADIUS = RING / (2 * np.pi)
ARMS = {
    'left': dict(bend=48, twist=23, squeeze=0.92, seed=3),
    'right': dict(bend=44, twist=-22, squeeze=0.91, seed=8),
}
SIZE = 1024
DEEP = 0.008


def centre(bend):
    s = np.linspace(-0.3, 0.3, 601)
    angle = np.radians(bend) * (0.5 + 0.5 * np.tanh(s / 0.035))
    step = np.c_[np.sin(angle), np.zeros_like(s), np.cos(angle)] * (s[1] - s[0])
    path = np.cumsum(step, axis=0)
    return s, path - path[300], angle


def tube(s, theta, radius, bend):
    at, path, angle = centre(bend)
    p = np.stack([np.interp(s, at, path[:, k]) for k in range(3)], -1)
    a = np.interp(s, at, angle)
    x = np.stack([np.cos(a), np.zeros_like(a), -np.sin(a)], -1)
    y = np.array([0, 1, 0])
    return p + (x * np.cos(theta)[..., None] + y * np.sin(theta)[..., None]) * np.asarray(radius)[..., None]


def simulate(work, name, stiff):
    import bpy
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    v = ARMS[name]
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    rng = np.random.default_rng(v['seed'])
    s, t = np.meshgrid(np.linspace(FROM, TO, ALONG), np.arange(AROUND) / AROUND * 2 * np.pi, indexing='ij')
    i, j = np.meshgrid(np.arange(ALONG - 1), np.arange(AROUND), indexing='ij')
    k = (j + 1) % AROUND
    faces = np.stack([i * AROUND + j, i * AROUND + k, (i + 1) * AROUND + k, (i + 1) * AROUND + j], -1).reshape(-1, 4)

    def solid(label, co, shape):
        me = bpy.data.meshes.new(label)
        me.from_pydata(co.reshape(-1, 3).tolist(), [], shape.tolist())
        o = bpy.data.objects.new(label, me)
        bpy.context.scene.collection.objects.link(o)
        o.shape_key_add(name='Basis', from_mix=False)
        return o

    def move(o, co, last):
        key = o.shape_key_add(name='move', from_mix=False)
        key.data.foreach_set('co', co.astype(np.float32).ravel())
        for frame, value in ((1, 0.0), (last, 1.0)):
            key.value = value
            key.keyframe_insert('value', frame=frame)

    lump = 0.0025 * np.sin(t * 2 + s * 30 + v['seed']) + 0.002 * np.sin(t * 3 - s * 47)
    pad = solid('pad', tube(s, t, np.full_like(s, RADIUS * 0.83) + lump, 0), faces)
    move(pad, tube(s, t, np.full_like(s, RADIUS * 0.83) + lump, v['bend']), 26)
    pad.modifiers.new('collision', 'COLLISION')
    pad.collision.thickness_outer = 0.001
    pad.collision.cloth_friction = 6

    start = tube(s, t, np.full_like(s, RADIUS) + rng.normal(0, 0.0002, s.shape), 0)
    sleeve = solid('sleeve', start, faces)
    u = (s - FROM) / (TO - FROM)
    end = tube(FROM + (u + (1 - v['squeeze']) * (0.5 - u)) * (TO - FROM), t + np.radians(v['twist']) * (0.5 - u), np.full_like(s, RADIUS * 0.985), v['bend'])
    move(sleeve, end, 26)
    pin = sleeve.vertex_groups.new(name='pin')
    ends = np.nonzero((u < 0.012) | (u > 0.988))
    pin.add([int(a * AROUND + b) for a, b in zip(*ends)], 1.0, 'REPLACE')
    mod = sleeve.modifiers.new('cloth', 'CLOTH')
    c = mod.settings
    c.quality = 7
    c.mass = 0.12 * 0.0024 ** 2 / 0.0048 ** 2
    c.air_damping = 1
    c.tension_stiffness = c.compression_stiffness = 60
    c.shear_stiffness = 25
    c.bending_model = 'ANGULAR'
    c.bending_stiffness = stiff
    c.tension_damping = c.compression_damping = c.shear_damping = 8
    c.bending_damping = 1
    c.vertex_group_mass = 'pin'
    mod.collision_settings.distance_min = 0.001
    mod.collision_settings.use_self_collision = True
    mod.collision_settings.self_distance_min = 0.0012
    mod.point_cache.frame_end = 36
    for frame in range(1, 37):
        bpy.context.scene.frame_set(frame)
        if frame % 8 == 0:
            print(name, frame, flush=True)
    me = sleeve.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get('co', co)
    if not np.isfinite(co).all():
        raise RuntimeError('the cloth blew up')
    np.savez_compressed(f'{work}/folds_{name}.npz', co=co.reshape(ALONG, AROUND, 3))


def height(work, name):
    import cv2
    co = np.load(f'{work}/folds_{name}.npz')['co'].astype(float)
    at, path, _ = centre(ARMS[name]['bend'])
    far = np.stack([np.linalg.norm(co - p, axis=-1) for p in path[::4]])
    h = far.min(0)
    level = np.median(h, axis=1, keepdims=True)
    h = h - cv2.GaussianBlur(level, (1, 31), 6, borderType=cv2.BORDER_REPLICATE)
    wide = np.concatenate([h, h, h], 1)
    big = cv2.resize(wide, (SIZE * 3, SIZE), interpolation=cv2.INTER_CUBIC)
    broad = cv2.GaussianBlur(big, (0, 0), SIZE * 0.17, borderType=cv2.BORDER_REPLICATE)
    fine = cv2.GaussianBlur(big - broad, (0, 0), 2.2)
    return fine[:, SIZE:SIZE * 2]


def crumple(seed):
    import cv2
    rng = np.random.default_rng(seed)
    out = np.zeros((SIZE, SIZE))
    for cells, deep in ((9, 0.00042), (21, 0.00022), (47, 0.00009)):
        fields = []
        for _ in range(2):
            g = np.tile(rng.normal(size=(cells, cells)), (3, 3))
            fields.append(cv2.resize(g, (SIZE * 3, SIZE * 3), interpolation=cv2.INTER_CUBIC)[SIZE:SIZE * 2, SIZE:SIZE * 2])
        out -= deep * np.exp(-np.abs(fields[0]) * 7) * np.clip(fields[1] + 0.5, 0, 1.4)
    return cv2.GaussianBlur(out, (0, 0), 0.9)


def bake(work):
    from PIL import Image
    halves = []
    for name, v in ARMS.items():
        h = height(work, name) + crumple(v['seed'])
        print(name, 'mm', (np.percentile(h, [1, 50, 99]) * 1000).round(2))
        dx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) / (2 * RING / SIZE)
        ds = np.gradient(h, (TO - FROM) / SIZE, axis=0)
        print(name, 'slope', np.hypot(dx, ds).mean().round(3))
        n = np.stack([-dx, -ds, np.ones_like(h)], -1)
        n /= np.linalg.norm(n, axis=-1, keepdims=True)
        halves.append(np.dstack([n[..., :2] * 0.5 + 0.5, np.clip(h / DEEP * 0.5 + 0.5, 0, 1)]))
    image = Image.fromarray((np.concatenate(halves) * 255 + 0.5).astype(np.uint8))
    image.save(f'{work}/folds.png')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--work', required=True)
    p.add_argument('--arm', choices=ARMS)
    p.add_argument('--bend', type=float, default=500)
    a = p.parse_args(sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else None)
    simulate(a.work, a.arm, a.bend) if a.arm else bake(a.work)
