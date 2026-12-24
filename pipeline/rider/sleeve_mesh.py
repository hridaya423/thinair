import numpy as np

from lib import get_co, get_normals, mesh_object, set_co, smoothstep, unit
from sleeve import ALONG, AROUND, SHELL, STRIDE, cubic, moves, stations, tube

RING = 0.366
ROWS = np.r_[np.arange(0, ALONG - 1, STRIDE), ALONG - 1]


def blended(m, w):
    return m['upperarm'] * (1 - w)[:, None, None] + m['forearm'] * w[:, None, None]


def forward(m, p):
    return np.einsum('nij,nj->ni', m[:, :3, :3], p) + m[:, :3, 3]


def turned(m, v):
    return np.einsum('nij,nj->ni', m[:, :3, :3], v)


def facing(co):
    grid = co.reshape(ALONG, AROUND, 3)
    return unit(np.cross(np.roll(grid, -1, 1) - np.roll(grid, 1, 1), np.gradient(grid, axis=0))).reshape(-1, 3)


class Sleeve:
    def __init__(self, arm, work, tuck):
        self.pattern = tube(arm, stations())
        self.blend = None
        self.rest, self.world = {}, {}
        for pose in ('ski', 'flight'):
            saved = np.load(f'{work}/sleeve_{pose}.npz')
            posed = saved['posed'].astype(float)
            bones = moves(pose)
            if self.blend is None:
                guess = self.pattern
                for _ in range(6):
                    guess = forward(np.linalg.inv(blended(bones, arm.blend(guess))), posed)
                self.blend = arm.blend(tuck(guess))
            m = blended(bones, self.blend)
            self.rest[pose] = tuck(forward(np.linalg.inv(m), posed))
            self.world[pose] = facing(forward(m, self.rest[pose]))
        middle = self.pattern.reshape(ALONG, AROUND, 3)[ALONG * 3 // 4, ::STRIDE]
        cut = np.exp(1j * arm.angle(middle, arm.elbow)) - np.exp(1j * (arm.eye_angle - 2.3))
        self.first = STRIDE * int(np.argmin(np.abs(cut)))
        self.kept = (ROWS[:, None] * AROUND + (self.first + np.arange(0, AROUND, STRIDE))[None] % AROUND).ravel()
        self.low = self.build()

    def build(self):
        n, rows = AROUND // STRIDE, len(ROWS)
        faces, uvs = [], []
        s = stations()[ROWS]
        for i in range(rows - 1):
            for j in range(n):
                k = (j + 1) % n
                faces.append([i * n + j, i * n + k, (i + 1) * n + k, (i + 1) * n + j])
                a, b = j / n * RING, (j + 1) / n * RING
                uvs.append([(a, s[i]), (b, s[i]), (b, s[i + 1]), (a, s[i + 1])])
        low = mesh_object('sleeve', self.rest['ski'][self.kept], faces, uvs, sharp_angle=180)
        air = low.data.attributes.new('air', 'FLOAT_VECTOR', 'POINT')
        air.data.foreach_set('vector', (self.rest['flight'] - self.rest['ski'])[self.kept].astype(np.float32).ravel())
        return low

    def locate(self, uv_layout):
        flat = np.empty(len(self.low.data.loops) * 2, np.float32)
        self.low.data.uv_layers[0].data.foreach_get('uv', flat)
        self.affine = np.linalg.lstsq(np.c_[flat.reshape(-1, 2), np.ones(len(flat) // 2)], uv_layout, rcond=None)[0]

    def spots(self, uv):
        at = np.c_[uv, np.ones(len(uv))] @ self.affine
        j = at[:, 0] / RING * AROUND
        i = (at[:, 1] - stations()[0]) / (stations()[-1] - stations()[0]) * (ALONG - 1)
        return np.clip(i, 0, ALONG - 1), j

    def sample(self, values, i, j, step=1):
        grid = values.reshape(-1, AROUND // step, values.shape[-1])
        rows = np.interp(i, ROWS, np.arange(len(ROWS))) if step > 1 else i
        cols = j / step + (0 if step > 1 else self.first)
        a, b = np.minimum(rows.astype(int), len(grid) - 2), np.floor(cols).astype(int)
        f, g = (rows - a)[:, None], (cols - b)[:, None]
        n = grid.shape[1]
        return ((grid[a, b % n] * (1 - g) + grid[a, (b + 1) % n] * g) * (1 - f)
                + (grid[a + 1, b % n] * (1 - g) + grid[a + 1, (b + 1) % n] * g) * f)

    def tangents(self):
        me = self.low.data
        me.calc_tangents(uvmap=me.uv_layers[0].name)
        flat = np.empty(len(me.loops) * 3, np.float32)
        me.loops.foreach_get('tangent', flat)
        sign = me.loops[0].bitangent_sign
        vertex = np.empty(len(me.loops), np.int32)
        me.loops.foreach_get('vertex_index', vertex)
        out = np.zeros((len(me.vertices), 3))
        np.add.at(out, vertex, flat.reshape(-1, 3))
        me.free_tangents()
        return unit(out), sign

    def normals(self, pose, i, j):
        base = get_co(self.low)
        tangent, sign = self.tangents()
        set_co(self.low, self.rest[pose][self.kept])
        normal = get_normals(self.low)
        set_co(self.low, base)
        m = blended(moves(pose), self.blend[self.kept])
        n = unit(self.sample(turned(m, normal), i, j, STRIDE))
        t = unit(self.sample(turned(m, tangent), i, j, STRIDE))
        frame = np.stack([t, unit(np.cross(n, t)) * sign, n], -1)
        want = unit(self.sample(self.world[pose], i, j))
        out = np.linalg.solve(frame, want[..., None])[..., 0]
        out[:, 2] = np.maximum(out[:, 2], 0.15)
        return unit(out)
