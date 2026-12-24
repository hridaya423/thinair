import * as THREE from 'three/webgpu';
import * as BufferGeometryUtils from 'three/addons/utils/BufferGeometryUtils.js';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import { rebound, SNOW, tsl, type N } from '../core/tsl';
import { worldMotion } from '../engine/motion';
import type { Environment } from './env';
import { turned } from './propmesh';
import { CRUST, type Terrain } from './terrain';

const {
  abs, attribute, cos, cameraPosition, cameraProjectionMatrix, cameraViewMatrix, clamp, cross, dot, faceDirection, float, Fn, fract, length, max, min, mix, mrt,
  normalize, normalGeometry, normalLocal, normalWorldGeometry, positionGeometry, positionWorld, pow, reflect, sign, sin, smoothstep, step, texture,
  transformNormalToView, uv, varying, vec2, vec3, vec4,
} = tsl;

const WIDE = 1.25, LONG = 1.85, FLOOR = -4.75;
const RISE = [[0.02, 0], [0.02, 0.6], [0.025, 0.875], [0.06, 0.92], [0.13, 0.955], [0.24, 0.982], [0.42, 0.996], [0.7, 1], [1, 1.001], [1.3, 1.003], [1.6, 1.002], [1.86, 0.995], [2.02, 0.984], [2.14, 0.967], [2.25, 0.935], [2.36, 0.88], [2.45, 0.8], [2.53, 0.67], [2.59, 0.48], [2.63, 0.24], [2.645, 0]];

const enum Part { Skin, Snow, Carriage, Steel, Rubber, Board, Trim, Lamp }

const RING = (() => {
  const points = Array.from({ length: 1441 }, (_, i) => {
    const t = (i / 1440) * Math.PI * 2 - Math.PI;
    const c = Math.cos(t), s = Math.sin(t);
    return [WIDE * Math.sign(c) * Math.sqrt(Math.abs(c)), LONG * Math.sign(s) * Math.sqrt(Math.abs(s))];
  });
  const run = [0];
  for (let i = 1; i < points.length; i++) run.push(run[i - 1] + Math.hypot(points[i][0] - points[i - 1][0], points[i][1] - points[i - 1][1]));
  return { points, run, round: run[1440] };
})();
const ROUND = RING.round;
const QUARTER = ROUND / 4;
const LOW = 1.06, HIGH = 1.97, CORNER = 0.085;
const HINGE = 0.635;
const PIVOT = -0.3;
const WINDOWS = { leaf: [0.05, 0.56], side: [0.74, 1.4], back: [0.05, 1.4], end: [1.8, QUARTER * 2 - 1.8] };

function around(u: number) {
  const { points, run, round } = RING;
  const at = Math.min(Math.max(u + round / 2, 0), round - 1e-6);
  let lo = 0, hi = run.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (run[mid] <= at) lo = mid; else hi = mid;
  }
  const t = (at - run[lo]) / (run[hi] - run[lo]);
  return [points[lo][0] + (points[hi][0] - points[lo][0]) * t, points[lo][1] + (points[hi][1] - points[lo][1]) * t];
}

function breadth(h: number) {
  const i = Math.max(1, RISE.findIndex((r, k) => k > 1 && r[0] >= h));
  const [a, b] = [RISE[i - 1], RISE[i]];
  return a[1] + (b[1] - a[1]) * Math.min(Math.max((h - a[0]) / (b[0] - a[0] || 1), 0), 1);
}

function outward(u: number) {
  const [x, z] = around(u);
  return new THREE.Vector3((x / WIDE) ** 3 / WIDE, 0, (z / LONG) ** 3 / LONG).normalize();
}

function on(u: number, h: number, off = 0) {
  const [x, z] = around(u);
  const s = breadth(h);
  return new THREE.Vector3(x * s, FLOOR + h, z * s).addScaledVector(outward(u), off);
}

interface Look { part: Part; ao?: number }

function finish(g: THREE.BufferGeometry, { part, ao = 0.9 }: Look) {
  const n = g.attributes.position.count;
  if (!g.index) g.setIndex(Array.from({ length: n }, (_, i) => i));
  for (const name of Object.keys(g.attributes)) if (!['position', 'normal', 'uv'].includes(name)) g.deleteAttribute(name);
  g.setAttribute('shade', new THREE.BufferAttribute(new Float32Array(n * 2).map((_, i) => (i % 2 ? 1 : ao)), 2));
  g.setAttribute('tag', new THREE.BufferAttribute(new Float32Array(n).fill(part), 1));
  return g;
}

function skin(columns: number, rows: number[][], inset = 0) {
  const position: number[] = [], normal: number[] = [], at: number[] = [], index: number[] = [];
  rows.forEach(([h, s], j) => {
    const below = rows[Math.max(j - 1, 0)], over = rows[Math.min(j + 1, rows.length - 1)];
    const up = over[0] - below[0], out = over[1] - below[1];
    for (let i = 0; i <= columns; i++) {
      const u = (i / columns - 0.5) * ROUND;
      const [x, z] = around(u);
      const n = outward(u);
      const reach = Math.abs(x * n.x + z * n.z);
      const tilt = new THREE.Vector3(n.x * up, -out * reach, n.z * up);
      if (j === 0) tilt.set(0, -1, 0);
      if (j === rows.length - 1 && s === 0) tilt.set(0, 1, 0);
      tilt.normalize();
      position.push(x * s - n.x * inset, FLOOR + h, z * s - n.z * inset);
      normal.push(tilt.x, tilt.y, tilt.z);
      at.push(u, h);
      if (!i || !j) continue;
      const c = j * (columns + 1) + i, d = c - columns - 1;
      index.push(d - 1, c - 1, c, d - 1, c, d);
    }
  });
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(position, 3));
  g.setAttribute('normal', new THREE.Float32BufferAttribute(normal, 3));
  g.setAttribute('uv', new THREE.Float32BufferAttribute(at, 2));
  g.setIndex(index);
  return g;
}

function swept(path: THREE.Vector3[], facing: THREE.Vector3[], profile: number[][], closed = true) {
  const position: number[] = [], normal: number[] = [], at: number[] = [], index: number[] = [];
  const n = path.length, k = profile.length;
  let run = 0;
  for (let i = 0; i < n + (closed ? 1 : 0); i++) {
    const here = path[i % n];
    const along = path[closed ? (i + 1) % n : Math.min(i + 1, n - 1)].clone().sub(path[closed ? (i + n - 1) % n : Math.max(i - 1, 0)]).normalize();
    const out = facing[i % n], side = new THREE.Vector3().crossVectors(along, out).normalize();
    if (i) run += here.distanceTo(path[i - 1]);
    for (let j = 0; j < k; j++) {
      const [a, b] = profile[j];
      const p = here.clone().addScaledVector(side, a).addScaledVector(out, b);
      const m = side.clone().multiplyScalar(a).addScaledVector(out, b).normalize();
      position.push(p.x, p.y, p.z);
      normal.push(m.x, m.y, m.z);
      at.push(run, j / k);
      if (!i) continue;
      const q = i * k + j, r = i * k + ((j + 1) % k);
      index.push(q - k, r - k, r, q - k, r, q);
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(position, 3));
  g.setAttribute('normal', new THREE.Float32BufferAttribute(normal, 3));
  g.setAttribute('uv', new THREE.Float32BufferAttribute(at, 2));
  return g.setIndex(index);
}

const oval = (a: number, b: number, n: number) => Array.from({ length: n }, (_, i) => [a * Math.cos((i / n) * Math.PI * 2), b * Math.sin((i / n) * Math.PI * 2)]);

function band(h: number, tall: number, deep: number, columns: number) {
  const us = Array.from({ length: columns }, (_, i) => (i / columns - 0.5) * ROUND);
  return swept(us.map((u) => on(u, h, 0.002)), us.map(outward), oval(tall / 2, deep, 6));
}

function seals() {
  const parts: THREE.BufferGeometry[] = [];
  const { leaf, side, back, end } = WINDOWS;
  const spans = [leaf, side, end, [2 * QUARTER - back[1], 2 * QUARTER - back[0]]].flatMap(([a, b]) => [[a, b], [-b, -a]]);
  for (const [a, b] of spans) {
    const us: [number, number][] = [];
    const turns = [[b - CORNER, HIGH - CORNER, 0], [a + CORNER, HIGH - CORNER, 1], [a + CORNER, LOW + CORNER, 2], [b - CORNER, LOW + CORNER, 3]];
    turns.forEach(([u, h, q], k) => {
      for (let i = 0; i <= 5; i++) {
        const t = (q + i / 5) * Math.PI / 2;
        us.push([u + CORNER * Math.cos(t), h + CORNER * Math.sin(t)]);
      }
      const [from, to] = [us[us.length - 1], turns[(k + 1) % 4]];
      const goal = k % 2 ? [from[0], k === 1 ? LOW + CORNER : HIGH - CORNER] : [k === 0 ? a + CORNER : b - CORNER, from[1]];
      if (!to) return;
      for (let i = 1; i < 6; i++) us.push([from[0] + (goal[0] - from[0]) * i / 6, from[1] + (goal[1] - from[1]) * i / 6]);
    });
    parts.push(swept(us.map(([u, h]) => on(u, h, 0.001)), us.map(([u]) => outward(u)), oval(0.0145, 0.008, 6)));
  }
  return parts;
}

const block = (w: number, h: number, d: number, x: number, y: number, z: number, r = 0.008) => new RoundedBoxGeometry(w, h, d, 1, r).translate(x, y, z);
const pin = (r: number, l: number, axis: 'x' | 'y' | 'z', x: number, y: number, z: number, n = 12) => {
  const g = new THREE.CylinderGeometry(r, r, l, n);
  if (axis === 'x') g.rotateZ(Math.PI / 2);
  if (axis === 'z') g.rotateX(Math.PI / 2);
  return g.translate(x, y, z);
};
const pipe = (points: number[][], r: number, steps: number, sides: number) => new THREE.TubeGeometry(new THREE.CatmullRomCurve3(points.map((p) => new THREE.Vector3(...p))), steps, r, sides);
const strut = (a: number[], b: number[], w: number, d: number) => {
  const from = new THREE.Vector3(...a), to = new THREE.Vector3(...b);
  const g = new RoundedBoxGeometry(w, from.distanceTo(to), d, 1, 0.006);
  return g.applyQuaternion(new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), to.clone().sub(from).normalize())).translate((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2);
};

function cap(columns: number, rings: number, seed: number) {
  const position: number[] = [], at: number[] = [], index: number[] = [];
  const top = (s: number) => {
    const i = RISE.findIndex((r, k) => k > 8 && r[1] <= s);
    const [a, b] = [RISE[i - 1], RISE[i]];
    return a[0] + (b[0] - a[0]) * (a[1] - s) / (a[1] - b[1]);
  };
  for (let j = 0; j <= rings; j++) for (let i = 0; i <= columns; i++) {
    const t = (i / columns) * Math.PI * 2, u = (i / columns - 0.5) * ROUND;
    const wave = Math.sin(t * 2 + seed) * 0.5 + Math.sin(t * 5 + seed * 3) * 0.3 + Math.sin(t * 11 + seed * 7) * 0.2;
    const edge = 0.87 + wave * 0.055;
    const q = Math.min(j / (rings - 1), 1);
    const s = edge * Math.sin(q * Math.PI / 2) ** 0.8;
    const [x, z] = around(u);
    const heap = 0.15 + 0.045 * Math.sin(x * s * 2.3 + seed) * Math.cos(z * s * 1.7 + seed * 2) + 0.02 * Math.sin(x * s * 6 + z * s * 5);
    const drop = j === rings ? -0.02 : heap * Math.sqrt(Math.max(1 - (q * 0.97) ** 5, 0));
    position.push(x * s, FLOOR + top(Math.max(s, 0.001)) + drop, z * s);
    at.push(u, s);
    if (!i || !j) continue;
    const c = j * (columns + 1) + i, d = c - columns - 1;
    index.push(d - 1, c, c - 1, d - 1, d, c);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(position, 3));
  g.setAttribute('uv', new THREE.Float32BufferAttribute(at, 2));
  g.setIndex(index).computeVertexNormals();
  const n = g.attributes.normal;
  for (let j = 0; j <= rings; j++) {
    const a = j * (columns + 1), b = a + columns;
    const v = new THREE.Vector3().fromBufferAttribute(n, a).add(new THREE.Vector3().fromBufferAttribute(n, b)).normalize();
    if (!j) for (let i = a; i <= b; i++) n.setXYZ(i, 0, 1, 0);
    else for (const k of [a, b]) n.setXYZ(k, v.x, v.y, v.z);
  }
  return g;
}

export function cabinBody(near: boolean, stretch: number) {
  const parts: THREE.BufferGeometry[] = [];
  const add = (look: Look, ...gs: THREE.BufferGeometry[]) => { for (const g of gs) parts.push(finish(g, look)); };
  const columns = near ? 72 : 36;
  add({ part: Part.Skin, ao: 1 }, skin(columns, near ? RISE : RISE.filter((_, i) => i % 2 === 0)));
  add({ part: Part.Trim }, band(0.965, 0.026, 0.009, columns), band(2.075, 0.022, 0.016, columns));
  add({ part: Part.Board, ao: 0.4 }, skin(near ? 40 : 20, [[0.14, 0.94], [0.141, 0]]));
  for (const x of [-0.98, 0.98]) {
    for (const k of near ? [-0.12, 0, 0.12] : [0]) add({ part: Part.Board, ao: 0.5 }, block(near ? 0.1 : 0.34, 0.03, 2.3, x + k, FLOOR + 0.6, 0));
    if (near) for (const z of [-0.95, 0.95]) add({ part: Part.Steel, ao: 0.4 }, block(0.3, 0.44, 0.03, x, FLOOR + 0.36, z));
  }
  for (const z of [-0.62, 0.62]) add({ part: Part.Trim, ao: 0.5 }, pin(0.019, 2.45, 'y', 0, FLOOR + 1.36, z, near ? 10 : 5));
  if (near) {
    add({ part: Part.Rubber, ao: 0.8 }, ...seals());
    add({ part: Part.Trim, ao: 0.55 }, pipe([[0.72, FLOOR + 2.12, -1.3], [0.72, FLOOR + 2.12, 1.3]], 0.015, 2, 8), pipe([[-0.72, FLOOR + 2.12, -1.3], [-0.72, FLOOR + 2.12, 1.3]], 0.015, 2, 8));
    for (const u of [-HINGE, HINGE]) for (const h of [0.34, 1.02, 1.88]) {
      const p = on(u, h, 0.011);
      add({ part: Part.Steel }, pin(0.0115, 0.105, 'y', p.x, p.y, p.z, 10));
    }
    const grip = on(0.1, 0.86, 0);
    add({ part: Part.Trim }, block(0.012, 0.15, 0.05, grip.x + 0.004, grip.y, grip.z, 0.004), pin(0.011, 0.05, 'x', grip.x + 0.028, grip.y + 0.035, grip.z),
      pipe([[grip.x + 0.052, grip.y + 0.035, grip.z - 0.012], [grip.x + 0.058, grip.y + 0.034, grip.z + 0.05], [grip.x + 0.047, grip.y + 0.03, grip.z + 0.13]], 0.0095, 8, 8));
    for (const x of [-0.62, 0.62]) add({ part: Part.Steel, ao: 0.6 }, block(0.07, 0.075, 3.0, x, FLOOR - 0.018, 0));
    for (const z of [-1.2, -0.4, 0.4, 1.2]) add({ part: Part.Steel, ao: 0.55 }, block(1.5, 0.05, 0.05, 0, FLOOR - 0.01, z));
    for (const z of [-1.42, 1.42]) add({ part: Part.Rubber, ao: 0.7 }, pin(0.055, 0.05, 'y', -0.62, FLOOR - 0.075, z), pin(0.055, 0.05, 'y', 0.62, FLOOR - 0.075, z));
  }
  add({ part: Part.Steel }, block(0.3, 0.07, 1.5, 0, FLOOR + 2.69, 0, 0.012));
  for (const z of [-0.62, 0.62]) {
    add({ part: Part.Steel }, strut([0, FLOOR + 2.7, z], [0, -1.93, z * 0.12], 0.055, 0.075));
    if (near) for (const x of [-0.095, 0.095]) for (const k of [-0.05, 0.05]) add({ part: Part.Trim }, pin(0.014, 0.022, 'y', x, FLOOR + 2.733, z + k, 6));
  }
  add({ part: Part.Steel }, pipe([[0, -0.3, 0], [0, -0.62, 0], [0.05, -0.9, 0], [0.12, -1.18, 0], [0.14, -1.45, 0], [0.11, -1.7, 0], [0.04, -1.9, 0], [0, -2.04, 0]], 0.068, near ? 24 : 8, near ? 14 : 6));
  add({ part: Part.Steel }, block(0.2, 0.2, 0.3, 0, -0.3, 0, 0.02), block(0.16, 0.17, 0.2, 0, -1.98, 0, 0.02));
  for (const x of [-0.1, 0.1]) {
    add({ part: Part.Carriage }, block(0.022, 0.13, 1.6, x, 0.045, 0), strut([x, 0.02, -0.78], [x, -0.3, -0.03], 0.02, 0.085), strut([x, 0.02, 0.78], [x, -0.3, 0.03], 0.02, 0.085));
    if (near) for (const y of [-0.24, -0.36]) add({ part: Part.Trim }, pin(0.02, 0.03, 'x', x * 1.15, y, 0, 6));
  }
  if (near) {
    add({ part: Part.Trim }, pin(0.034, 0.26, 'x', 0, -1.98, 0, 14), pin(0.052, 0.018, 'x', 0.09, -1.98, 0, 6), pin(0.052, 0.018, 'x', -0.09, -1.98, 0, 6));
    add({ part: Part.Steel }, block(0.13, 0.11, 0.34, 0, -0.075, 0, 0.015), block(0.05, 0.14, 0.2, 0.115, -0.02, 0, 0.01));
    for (const z of [-0.46, 0.46]) add({ part: Part.Steel }, block(0.15, 0.05, 0.1, 0, -0.035, z), pin(0.017, 0.12, 'y', 0.05, -0.02, z, 6), pin(0.017, 0.12, 'y', -0.05, -0.02, z, 6));
    for (const z of [-0.13, 0.13]) add({ part: Part.Rubber }, strut([0.03, -0.5, z * 0.7], [0.09, -1.22, z], 0.036, 0.036));
    for (const z of [-0.13, 0.13]) add({ part: Part.Trim }, strut([0.09, -1.22, z], [0.13, -1.62, z * 0.8], 0.02, 0.02));
    add({ part: Part.Steel }, block(0.1, 0.06, 0.3, 0.03, -0.5, 0), block(0.1, 0.06, 0.3, 0.13, -1.62, 0));
    for (let y = -0.72; y > -1.9; y -= 0.24) add({ part: Part.Steel }, pin(0.011, 0.36, 'z', 0.06 + 0.09 * Math.sin((-0.3 - y) * 1.8), y, 0, 6));
    add({ part: Part.Rubber }, pipe([[-0.05, -0.32, 0.05], [-0.03, -0.9, 0.08], [0.04, -1.5, 0.09], [-0.07, -1.95, 0.12], [-0.12, FLOOR + 2.66, 0.3]], 0.011, 16, 5));
  }
  const wheel = [[0, -0.034], [0.075, -0.034], [0.085, -0.022], [0.112, -0.022], [0.122, -0.04], [0.142, -0.04], [0.142, -0.027], [0.118, 0], [0.142, 0.027], [0.142, 0.04], [0.122, 0.04], [0.112, 0.022], [0.085, 0.022], [0.075, 0.034], [0, 0.034]];
  for (const z of [-0.68, -0.24, 0.24, 0.68]) {
    add({ part: Part.Steel }, new THREE.LatheGeometry(wheel.map(([r, y]) => new THREE.Vector2(r, y)), near ? 24 : 8).rotateZ(Math.PI / 2).translate(0, 0.118, z));
    add({ part: Part.Trim }, pin(0.021, 0.27, 'x', 0, 0.118, z, near ? 6 : 4));
  }
  add({ part: Part.Lamp }, pin(0.13, 0.05, 'y', 0, FLOOR + 2.5, 0, near ? 14 : 6));
  add({ part: Part.Snow, ao: 1 }, cap(near ? 72 : 30, near ? 12 : 5, stretch * 9));
  const g = BufferGeometryUtils.mergeGeometries(parts);
  return stretched(g, stretch);
}

function stretched(g: THREE.BufferGeometry, stretch: number) {
  g.scale(1, 1, stretch);
  const shade = g.attributes.shade as THREE.BufferAttribute;
  for (let i = 0; i < shade.count; i++) shade.setY(i, stretch);
  return g;
}

export function cabinPanes(stretch: number) {
  const rows = [1.04, 1.18, 1.36, 1.56, 1.76, 1.9, 2].map((h) => [h, breadth(h)]);
  return stretched(finish(skin(64, rows, 0.006), { part: Part.Skin, ao: 1 }), stretch);
}

function opening(at: N) {
  const v = abs(at.x), w = min(v, float(2 * QUARTER).sub(v));
  const door = step(v, QUARTER);
  const box = ([a, b]: number[]) => {
    const q = abs(vec2(w, at.y).sub(vec2((a + b) / 2, (LOW + HIGH) / 2))).sub(vec2((b - a) / 2 - CORNER, (HIGH - LOW) / 2 - CORNER));
    return length(max(q, 0)).add(min(max(q.x, q.y), 0)).sub(CORNER);
  };
  const front = min(box(WINDOWS.leaf), box(WINDOWS.side));
  return { hole: min(mix(box(WINDOWS.back), front, door), box(WINDOWS.end)), w, door };
}

function carried(p: N, time: N) {
  const own = attribute('extra', 'vec4');
  const gust = sin(time.mul(0.31).add(own.x.mul(0.13))).mul(0.45).add(1).mul(own.y);
  const pitch = mix(sin(time.mul(1.1).add(own.x.mul(1.7))).mul(gust), own.w, step(PIVOT, p.y));
  const roll = sin(time.mul(1.45).add(own.x)).add(sin(own.x.mul(5.3)).mul(0.6)).mul(gust);
  const pivot = float(PIVOT).mul(step(PIVOT, p.y).oneMinus());
  const y = p.y.sub(pivot).mul(cos(pitch)).sub(p.z.mul(sin(pitch))).add(pivot);
  const z = p.y.sub(pivot).mul(sin(pitch)).add(p.z.mul(cos(pitch)));
  return vec3(p.x.mul(cos(roll)).sub(y.mul(sin(roll))), p.x.mul(sin(roll)).add(y.mul(cos(roll))), z);
}

function hung(m: THREE.NodeMaterial, env: Environment, past: N) {
  const stand = (time: N) => turned(carried(positionGeometry, time)).add(attribute('place', 'vec4').xyz);
  m.positionNode = Fn(() => {
    normalLocal.assign(turned(normalGeometry));
    return stand(env.time);
  })();
  const project = cameraProjectionMatrix.mul(cameraViewMatrix);
  const here = varying(project.mul(vec4(stand(env.time), 1)));
  const there = varying(project.mul(vec4(stand(env.time.sub(past)), 1)));
  m.mrtNode = mrt({ motion: worldMotion.add(vec4(here.xy.div(here.w).sub(there.xy.div(there.w)), 0, 0)) });
}

export function cabinMaterial(snow: THREE.DataArrayTexture, env: Environment, terrain: Terrain, past: N) {
  const m = new THREE.MeshStandardNodeMaterial({ side: THREE.DoubleSide });
  hung(m, env, past);
  const at = uv();
  const shape = varying(vec4(positionGeometry, attribute('tag', 'float')));
  const own = attribute('extra', 'vec4'), dim = attribute('shade', 'vec2');
  const traits = varying(vec4(dim, fract(own.x.mul(0.731)), own.z));
  const light = varying(vec4(turnedBack(env.sunDir), turned(normalGeometry).z));
  const p = shape.xyz, shade = traits.xy, seed = traits.z;
  const part = shape.w.add(0.5).floor();
  const is = (k: Part) => step(abs(part.sub(k)), 0.4);
  const hide = is(Part.Skin), white = is(Part.Snow), bulb = is(Part.Lamp);
  const { hole, w, door } = opening(at);
  const h = at.y;
  const px = length(positionWorld.sub(cameraPosition)).mul(terrain.pixel).max(0.0004);
  const inner = step(faceDirection, 0).mul(hide);
  const noise = (x: N, y: N) => texture(env.noise, vec2(x, y).add(seed.mul(7.3))).rg as N;
  const line = (d: N, wide: number) => clamp(px.mul(0.5).add(wide / 2).sub(abs(d)).div(px), 0, 1).mul(min(float(wide).div(px), 1));

  const broad = noise(at.x.div(3.1), h.div(2.3));
  const fine = noise(at.x.div(0.47), h.div(0.41));
  const drip = noise(at.x.div(0.62), h.div(7));
  const thread = noise(at.x.div(0.17), h.div(3.3));
  const grit = noise(at.x.div(0.093), h.div(0.09));
  const scrape = noise(at.x.div(1.7).add(h.mul(0.09)), h.div(0.071));

  const belt = step(0.965, h);
  const flat = step(0.03, h).mul(step(h, 2.3));
  const doorEdge = mix(float(9), w.sub(HINGE), door);
  const meeting = mix(float(9), w, door);
  const corner = w.sub(1.6);
  const pan = mix(w, float(9), door);
  const hem = h.sub(0.17);
  const roofline = h.sub(2.2);
  const upright = [doorEdge, corner, pan];
  const gap = upright.map((d) => line(d, 0.0045)).reduce((a, b) => max(a, b)).max(line(hem, 0.004)).max(line(roofline, 0.004)).mul(flat);
  const gasket = line(meeting, 0.026).mul(flat).mul(step(0.17, h)).mul(step(h, 2.06));

  const crease = (d: N) => sign(d).mul(smoothstep(0.012, 0.002, abs(d))).mul(0.55);
  const visible = smoothstep(0.02, 0.005, px);
  const folds = vec2(upright.map(crease).reduce((a, b) => a.add(b)).mul(sign(at.x)).add(crease(meeting.sub(0.014)).mul(sign(at.x))), crease(hem).add(crease(roofline))).mul(flat).mul(visible);
  const rivet = (d: N, off: number, other: N) => {
    const q = vec2(abs(d).sub(off), fract(other.div(0.088)).sub(0.5).mul(0.088));
    const r = length(q);
    return { q, on: smoothstep(px.mul(0.7).add(0.0056), float(0.0056).sub(px.mul(0.7)).max(0), r), ring: smoothstep(0.011, 0.005, r) };
  };
  const heads = [rivet(corner, 0.019, h), rivet(pan, 0.019, h), rivet(hem, 0.022, at.x)];
  const sharp = smoothstep(0.009, 0.003, px).mul(flat).mul(step(0.012, abs(hole)));
  const head = heads.map((k) => k.on).reduce((a, b) => max(a, b)).mul(sharp);
  const halo = heads.map((k) => k.ring).reduce((a, b) => max(a, b)).mul(sharp);
  const domes = vec2(heads[0].q.x.mul(sign(corner)).mul(heads[0].on).add(heads[1].q.x.mul(heads[1].on)), heads[2].q.x.mul(sign(hem)).mul(heads[2].on).add(heads[0].q.y.mul(heads[0].on)).add(heads[1].q.y.mul(heads[1].on))).mul(-95).mul(sharp);

  const e = 0.05;
  const buckle = (x: N, y: N) => texture(env.noise, vec2(x.div(5.7), y.div(3.9)).add(seed.mul(3.1))).r.add(texture(env.noise, vec2(x.div(1.9), y.div(1.7)).add(0.37)).g.mul(0.22));
  const b0 = buckle(at.x, h);
  const wavy = vec2(buckle(at.x.add(e), h).sub(b0), buckle(at.x, h.add(e)).sub(b0)).div(e).mul(0.017);
  const knock = smoothstep(0.7, 0.84, noise(at.x.div(2.2), h.div(1.4)).g);
  const knocked = vec2(fine.r.sub(0.5), fine.g.sub(0.5)).mul(knock).mul(0.16).mul(step(h, 1));

  const south = light.w.mul(0.5).add(0.5);
  const bleach = smoothstep(0.25, 0.95, south.mul(0.35).add(broad.r.mul(0.5)).add(smoothstep(0.1, 0.95, h).mul(0.25)));
  const green = step(0.3, seed);
  const repainted = door.mul(step(w, HINGE)).mul(step(0, at.x.mul(seed.sub(0.2))));
  const coat = mix(mix(vec3(0.19, 0.034, 0.024), vec3(0.28, 0.125, 0.092), bleach), mix(vec3(0.035, 0.066, 0.062), vec3(0.115, 0.155, 0.142), bleach), green);
  const red = coat.mul(repainted.mul(0.38).oneMinus());
  const cream = mix(vec3(0.36, 0.32, 0.235), vec3(0.47, 0.45, 0.385), broad.g).mul(repainted.mul(-0.14).add(1));
  const enamel = mix(red, cream, belt).mul(fine.r.sub(0.5).mul(0.12).add(1));
  const film = smoothstep(0.32, 0.72, broad.g.mul(0.5).add(fine.g.mul(0.25)).add(drip.g.mul(0.25))).mul(0.42).add(smoothstep(0.5, 0.08, h.add(fine.r.sub(0.5).mul(0.35))).mul(0.62)).min(0.85);
  const rinsed = smoothstep(0.55, 0.68, drip.r.mul(0.7).add(thread.r.mul(0.3)));
  const below = smoothstep(0.75, 0, float(LOW).sub(h)).mul(step(h, LOW));
  const weep = smoothstep(0.53, 0.7, thread.g.mul(0.5).add(drip.g.mul(0.5))).mul(below.mul(0.55).add(0.12)).mul(smoothstep(0.03, 0.12, abs(float(LOW).sub(h))));
  const eaves = smoothstep(1.75, 2.35, h).mul(smoothstep(0.4, 0.62, drip.r));
  const splash = smoothstep(0.75, 0.1, h.add(broad.r.sub(0.5).mul(0.7)));
  const dirty = mix(enamel, vec3(0.115, 0.098, 0.08), film.mul(rinsed.mul(0.75).oneMinus()).mul(0.72).add(weep.mul(0.62)).add(eaves.mul(0.42)).add(splash.mul(0.34)).min(0.9));
  const seamy = upright.map((d) => smoothstep(0.05, 0.004, abs(d))).reduce((a, b) => max(a, b)).max(smoothstep(0.05, 0.004, abs(hem))).mul(flat);
  const sore = smoothstep(0.5, 0.78, broad.g.mul(0.55).add(noise(at.x.div(1.13), h.div(0.83)).r.mul(0.45)));
  const chip = smoothstep(0.71, 0.75, grit.r.mul(0.3).add(fine.g.mul(0.7)).add(seamy.mul(0.08)).add(smoothstep(0.3, 0.1, h).mul(0.1)).add(sore.mul(0.11)).sub(belt.mul(0.03)));
  const nicked = smoothstep(0.69, 0.75, scrape.r.mul(0.6).add(scrape.g.mul(0.4))).mul(smoothstep(0.5, 0.75, broad.r.add(smoothstep(0.7, 0.2, h).mul(0.2)))).mul(step(h, 0.95));
  const bared = mix(vec3(0.33, 0.31, 0.28), vec3(0.17, 0.068, 0.03), smoothstep(0.42, 0.6, grit.g.mul(0.5).add(fine.r.mul(0.5))));
  const rust = smoothstep(0.56, 0.74, thread.r.mul(0.5).add(fine.g.mul(0.5)).add(seamy.mul(0.1))).mul(smoothstep(0.65, 0.1, h.sub(0.17).abs().add(0.05))).mul(0.5);
  const label = vec2(abs(at.x.sub(1.02)).sub(0.095), abs(h.sub(0.8)).sub(0.06));
  const torn = smoothstep(0.004, -0.004, max(label.x, label.y).add(grit.r.sub(0.5).mul(0.02)));
  const residue = torn.mul(smoothstep(0.46, 0.56, fine.r.mul(0.6).add(grit.g.mul(0.4))));
  const worn = mix(mix(mix(mix(dirty, vec3(0.2, 0.085, 0.036), rust), bared, chip.max(nicked.mul(0.7))), vec3(0.5, 0.48, 0.43).mul(fine.g.mul(0.4).add(0.7)), residue.mul(0.85)), vec3(0.012), gap.mul(0.92));
  const panel = mix(mix(worn, vec3(0.018), gasket), worn.mul(0.72), halo.mul(head.oneMinus()).mul(0.6));
  const under = step(h, 0.055);
  const pressed = sin(p.x.mul(38)).mul(0.5);
  const chassis = mix(vec3(0.1, 0.092, 0.082), vec3(0.17, 0.075, 0.035), smoothstep(0.45, 0.62, noise(p.x.div(0.9), p.z.div(0.8)).r.mul(0.6).add(noise(p.x.div(0.21), p.z.div(0.19)).g.mul(0.4))));
  const lining = mix(vec3(0.24, 0.225, 0.19), vec3(0.34, 0.33, 0.3), smoothstep(0.9, 1, h)).mul(fine.r.mul(0.25).add(0.85)).mul(gap.mul(0.7).oneMinus());
  const hull = mix(mix(panel, chassis, under), lining, inner);

  const spot = p.xz.add(p.y.mul(vec2(0.7, 0.31)));
  const patina = noise(spot.x.div(0.9), spot.y.div(0.8));
  const speck = noise(spot.x.div(0.13), spot.y.div(0.11));
  const rusty = smoothstep(0.52, 0.72, patina.r.mul(0.55).add(speck.g.mul(0.45)));
  const oily = smoothstep(-0.75, -0.05, p.y);
  const ribs = fract(spot.x.mul(3)).mul(0.1);
  const colours: N[] = [
    vec3(0), vec3(0),
    mix(mix(vec3(0.115, 0.045, 0.034), vec3(0.1, 0.055, 0.034), rusty), vec3(0.035, 0.03, 0.026), oily.mul(patina.g.mul(0.5).add(0.45))),
    mix(mix(vec3(0.3, 0.3, 0.29), vec3(0.19, 0.085, 0.04), rusty.mul(0.7)), vec3(0.04, 0.036, 0.03), oily.mul(patina.g).mul(0.8)),
    vec3(0.022).mul(patina.g.mul(0.9).add(0.7)),
    mix(vec3(0.24, 0.145, 0.075), vec3(0.13, 0.085, 0.05), patina.r).mul(speck.r.mul(0.3).add(0.8)).mul(ribs.oneMinus()),
    vec3(0.44, 0.44, 0.43).mul(patina.g.mul(0.4).add(0.68)),
    vec3(0.5, 0.48, 0.42),
  ];
  const plain = colours.reduce((sum, c, k) => sum.add(c.mul(is(k as Part))), vec3(0) as N);
  const grain = texture(snow, positionWorld.xz.add(positionWorld.y.mul(0.6)).div(2.1)).depth(CRUST);
  m.colorNode = vec4(mix(plain.add(hull.mul(hide)), mix(SNOW.old, SNOW.fresh, grain.b), white), 1);

  const metal = is(Part.Trim).mul(0.85).add(is(Part.Steel).mul(rusty.mul(0.8).oneMinus()).mul(0.55));
  const gloss = mix(mix(float(0.34), 0.66, film.mul(rinsed.mul(0.6).oneMinus()).add(bleach.mul(0.3)).min(1)), 0.8, chip.max(rust).max(gap).max(under).max(inner.mul(0.6)));
  m.roughnessNode = mix(mix(float(0.62).sub(is(Part.Trim).mul(0.22)).add(patina.r.sub(0.5).mul(0.2)), gloss, hide), 0.82, white);
  m.metalnessNode = metal;
  const inside = inner.max(is(Part.Board)).max(step(length(p.xz.div(vec2(1.2, 1.7))), 1).mul(step(FLOOR + 0.1, p.y)).mul(step(p.y, FLOOR + 2.5)).mul(is(Part.Trim).max(is(Part.Steel))));
  const lit = shade.x.mul(mix(1, 0.5, inner)).mul(mix(1, 0.45, under.mul(hide))).mul(gap.mul(hide).mul(0.5).oneMinus());
  m.aoNode = mix(lit, rebound(lit, float(0.9)), white);

  const n = normalWorldGeometry;
  const east = normalize(cross(vec3(0, 1, 0.001), n));
  const north = cross(n, east);
  const tilt = folds.add(domes).add(wavy.mul(flat)).add(knocked).add(vec2(0, pressed.mul(under)));
  const bent = normalize(n.sub(east.mul(tilt.x)).sub(north.mul(tilt.y)));
  const rough = normalize(n.add(vec3(speck.r.sub(0.5), 0, speck.g.sub(0.5)).mul(rusty.mul(0.3).add(0.05))));
  const powder = normalize(n.add(vec3(grain.r.sub(0.5), 0, grain.g.sub(0.5)).mul(0.7)));
  m.normalNode = transformNormalToView(mix(mix(rough, bent, hide), powder, white)).mul(faceDirection);
  m.maskNode = hide.lessThan(0.5).or(hole.greaterThan(0));
  m.envNode = env.mirror;
  m.emissiveNode = vec3(1, 0.62, 0.26).mul(bulb.mul(2.2).add(inside.mul(0.06))).mul(step(traits.w, env.time)).mul(env.lamp).mul(smoothstep(0, 3.2, env.sunEl).oneMinus());

  terrain.shade(m);
  const open = (m as N).sunlightNode;
  const sun = light.xyz;
  const reach = min(float(WIDE).sub(p.x.mul(sign(sun.x))).div(abs(sun.x).max(0.001)), shade.y.mul(LONG).sub(p.z.mul(sign(sun.z))).div(abs(sun.z).max(0.001)));
  const leaves = p.y.sub(FLOOR).add(sun.y.mul(reach));
  const beam = smoothstep(LOW - 0.03, LOW + 0.03, leaves).mul(smoothstep(HIGH + 0.03, HIGH - 0.03, leaves)).mul(0.8);
  (m as N).sunlightNode = Fn(([shadow]: N[]) => open(shadow).mul(mix(1, beam, inside)));
  return m;
}

function turnedBack(v: N) {
  const yaw = attribute('place', 'vec4').w;
  const c = cos(yaw), s = sin(yaw);
  return vec3(v.x.mul(c).sub(v.z.mul(s)), v.y, v.x.mul(s).add(v.z.mul(c)));
}

export function paneMaterial(env: Environment, terrain: Terrain, past: N) {
  const m = new THREE.MeshBasicNodeMaterial({ side: THREE.DoubleSide, transparent: true, depthWrite: false });
  hung(m, env, past);
  const at = uv();
  const { hole } = opening(at);
  const seed = fract(varying(attribute('extra', 'vec4')).x.mul(0.731));
  const noise = (x: number, y: number) => texture(env.noise, at.div(vec2(x, y)).add(seed.mul(5.1))).rg as N;
  const broad = noise(1.9, 1.3), fine = noise(0.31, 0.27), run = noise(0.53, 2.7);
  const slant = texture(env.noise, vec2(at.x.mul(0.8).add(at.y), at.y.mul(0.8).sub(at.x)).div(vec2(2.3, 0.057)).add(seed)).r;
  const front = step(0, faceDirection);
  const view = normalize(positionWorld.sub(cameraPosition));
  const n = normalize(normalWorldGeometry.add(vec3(broad.r.sub(0.5), fine.r.sub(0.5).mul(0.15), broad.g.sub(0.5)).mul(0.05))).mul(faceDirection);
  const facing = dot(view.negate(), n).max(0.02);
  const fresnel = pow(facing.oneMinus(), 5).mul(0.85).add(0.15).min(0.95);
  const bounce = reflect(view, n);
  const sun = env.sunColor.mul(terrain.sunlit(positionWorld));
  const field = env.ambientUp.add(sun.mul(env.sunDir.y.max(0)).mul(0.5)).mul(0.82 / Math.PI);
  const seen = mix(field, env.skyRadiance(normalize(vec3(bounce.x, bounce.y.max(0.02), bounce.z))), smoothstep(-0.06, 0.05, bounce.y));
  const glint = sun.mul(pow(dot(bounce, env.sunDir).max(0), 220)).mul(9).mul(front);
  const rim = smoothstep(-0.13, 0, hole.add(broad.r.sub(0.5).mul(0.22)));
  const sill = smoothstep(LOW + 0.17, LOW, at.y.add(broad.g.sub(0.5).mul(0.3)));
  const rime = smoothstep(0.46, 1.05, rim.mul(0.42).add(sill.mul(0.42)).add(fine.g.mul(0.42))).mul(0.72);
  const haze = smoothstep(0.72, 0.8, slant).mul(smoothstep(0.45, 0.65, broad.r)).mul(0.1).add(smoothstep(0.45, 0.75, run.r.mul(0.6).add(broad.g.mul(0.4))).mul(0.16)).add(smoothstep(0.35, 0.75, broad.r).mul(0.1)).add(0.05);
  const veil = rime.max(haze);
  const forward = dot(view, env.sunDir).max(0).pow(6).mul(0.7);
  const glow = env.ambientUp.add(sun.mul(dot(n, env.sunDir).abs().mul(0.5).add(forward))).mul(0.75 / Math.PI);
  const cover = float(1).sub(fresnel.oneMinus().mul(veil.oneMinus()).mul(0.93));
  m.colorNode = seen.mul(fresnel).mul(mix(0.25, 1, front)).add(glint.mul(fresnel)).add(glow.mul(veil)).div(cover);
  m.opacityNode = cover.mul(step(hole, 0.004));
  return m;
}
