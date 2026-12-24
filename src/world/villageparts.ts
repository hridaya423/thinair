import * as THREE from 'three/webgpu';
import * as BufferGeometryUtils from 'three/addons/utils/BufferGeometryUtils.js';
import { clamp, lerp, mulberry, smoothstep } from '../core/math';
import type { Heightfield } from './heightfield';

export type Rgb = [number, number, number];
type Shade = (x: number, y: number, z: number) => Rgb;

const SNOW: Rgb = [0.82, 0.86, 0.92];
const PLAIN = -1;

const blend = (a: Rgb, b: Rgb, t: number) => a.map((v, i) => v + (b[i] - v) * t) as Rgb;
const lumps = (x: number, z: number) => Math.sin(x * 5.1 + z * 3.7) * 0.5 + Math.sin(x * 11.3 - z * 7.9) * 0.3 + Math.sin(x * 23 + z * 17) * 0.2;

export function dressed(g: THREE.BufferGeometry, shade: Shade | Rgb, kind = PLAIN, open = 0.9) {
  const { position } = g.attributes;
  const paint = new Float32Array(position.count * 4);
  const spot = new Float32Array(position.count * 4);
  for (let i = 0; i < position.count; i++) {
    const x = position.getX(i), y = position.getY(i), z = position.getZ(i);
    paint.set([...(typeof shade === 'function' ? shade(x, y, z) : shade), 0.86], i * 4);
    spot.set([x, y, kind, open], i * 4);
  }
  g.setAttribute('paint', new THREE.BufferAttribute(paint, 4));
  g.setAttribute('spot', new THREE.BufferAttribute(spot, 4));
  g.deleteAttribute('uv');
  if (!g.index) g.setIndex([...Array(position.count).keys()]);
  return g;
}

function sheet(xs: number[], ys: number[], at: (x: number, y: number) => number[]) {
  const position = ys.flatMap((y) => xs.flatMap((x) => at(x, y)));
  const index: number[] = [];
  for (let j = 1; j < ys.length; j++) for (let i = 1; i < xs.length; i++) {
    const b = j * xs.length + i, a = b - 1, d = b - xs.length, c = d - 1;
    index.push(c, d, a, d, b, a);
  }
  const g = new THREE.BufferGeometry().setIndex(index);
  g.setAttribute('position', new THREE.Float32BufferAttribute(position, 3));
  g.computeVertexNormals();
  return g;
}

const steps = (from: number, to: number, n: number) => Array.from({ length: n + 1 }, (_, i) => from + (to - from) * i / n);

export function cordwood(seed: number, top: (x: number) => number) {
  const random = mulberry(seed);
  const position: number[] = [], colour: number[] = [];
  const point = (p: number[], c: Rgb) => { position.push(...p); colour.push(...c, 0.88); };
  const crest = new Map<number, number>();
  for (let y = 0.09, row = 0; y < 1.7; y += 0.1, row++) {
    for (let x = 0.44 + (row % 2) * 0.05; x < 1.14;) {
      const size = 0.052 + random() * 0.042;
      const cx = x + size * 0.8;
      x += size * 1.62;
      if (y > top(cx) + random() * 0.07) continue;
      const cy = y + (random() - 0.5) * 0.045;
      const sweep = [Math.PI / 2, Math.PI * 0.72, Math.PI, Math.PI * 2][Math.floor(random() ** 1.4 * 4)];
      const round = sweep > 6;
      const turn = random() * 6.28, n = round ? 9 : Math.ceil(sweep / 0.42);
      const reach = size * (round ? 0.94 : sweep < 2.5 ? 1.42 : 1.12);
      const rim = Array.from({ length: n + (round ? 0 : 1) }, (_, k) => {
        const a = turn + sweep * k / n, r = reach * (0.93 + random() * 0.13);
        return [Math.cos(a) * r, Math.sin(a) * r];
      });
      if (!round) rim.push([0, 0]);
      const middle = rim.reduce((s, p) => [s[0] + p[0] / rim.length, s[1] + p[1] / rim.length], [0, 0]);
      const front = 0.56 + random() * 0.11, tilt = (random() - 0.5) * 0.09;
      const grey = random() ** 1.6, tone = 0.72 + random() * 0.42;
      const cut = blend([0.43, 0.27, 0.13], [0.27, 0.235, 0.19], grey).map((v) => v * tone) as Rgb;
      const heart = cut.map((v) => v * 0.63) as Rgb;
      const bark = blend([0.082, 0.056, 0.04], [0.17, 0.155, 0.135], random());
      const cleft = blend([0.4, 0.24, 0.11], [0.24, 0.21, 0.17], grey).map((v) => v * tone * 0.86) as Rgb;
      const place = (p: number[], z: number) => [cx + p[0] - middle[0] + tilt * (z - 0.4), cy + p[1] - middle[1], z];
      const grains = rim.map(() => random()), split = Math.floor(random() * rim.length * 1.6);
      rim.forEach((p, k) => {
        const q = rim[(k + 1) % rim.length];
        const inner = (v: number[]) => [middle[0] + (v[0] - middle[0]) * 0.86, middle[1] + (v[1] - middle[1]) * 0.86];
        const [a, b] = [inner(p), inner(q)];
        const half = (v: number[]) => [(v[0] + middle[0]) / 2, (v[1] + middle[1]) / 2];
        const ring = (j: number) => cut.map((v) => v * (0.8 + 0.34 * grains[j % rim.length])) as Rgb;
        const pith = k === split ? heart.map((v) => v * 0.3) as Rgb : heart;
        point(place(middle, front), pith); point(place(half(a), front), ring(k + 3)); point(place(half(b), front), ring(k + 4));
        for (const [v, c] of [[half(a), ring(k + 3)], [a, ring(k)], [b, ring(k + 1)], [half(a), ring(k + 3)], [b, ring(k + 1)], [half(b), ring(k + 4)]] as [number[], Rgb][]) point(place(v, front), c);
        const flank = round || k < n ? bark : cleft;
        for (const v of [a, p, q, a, q, b]) point(place(v, v === p || v === q ? front - 0.004 : front), flank === bark ? bark : cut);
        for (const [v, z] of [[p, front - 0.004], [p, 0.16], [q, 0.16], [p, front - 0.004], [q, 0.16], [q, front - 0.004]] as [number[], number][]) point(place(v, z), flank);
      });
      const cell = Math.round(cx * 10);
      crest.set(cell, Math.max(crest.get(cell) ?? 0, cy + reach * 0.85));
    }
  }
  const wood = new THREE.BufferGeometry();
  wood.setAttribute('position', new THREE.Float32BufferAttribute(position, 3));
  wood.computeVertexNormals();
  dressed(wood, [0, 0, 0]);
  wood.setAttribute('paint', new THREE.Float32BufferAttribute(colour, 4));
  const peak = (x: number) => Math.max(...[...crest].map(([cell, y]) => y - Math.max(0, Math.abs(x - cell / 10) - 0.07) * 1.3));
  const level = (x: number) => (peak(x - 0.09) + peak(x) * 2 + peak(x + 0.09)) / 4;
  const cap = sheet(steps(0.38, 1.24, 22), steps(0.68, 0.14, 9), (x, z) => {
    const lip = 0.62 + lumps(x * 1.1, seed) * 0.04;
    const edge = smoothstep(0, 0.13, Math.min(x - 0.38, 1.24 - x, z - 0.1)) * smoothstep(0.09, -0.06, z - lip);
    const deep = 0.12 + lumps(x + seed, z * 2) * 0.035;
    return [x, level(x) - 0.05 + edge * deep, Math.min(z, lip + 0.05)];
  });
  const back = new THREE.PlaneGeometry(0.72, 1).translate(0.82, 0.5, 0.2).scale(1, Math.max(0.3, top(0.85) - 0.05), 1);
  return BufferGeometryUtils.mergeGeometries([wood, dressed(cap, SNOW, PLAIN, 0.96), dressed(back, [0.018, 0.013, 0.01])]);
}

interface Door { colour?: Rgb; boards?: string; open?: number; snow: number; dents: number }

export const DOORS: Door[] = [
  { colour: [0.052, 0.105, 0.072], snow: 0.3, dents: 3 },
  { colour: [0.42, 0.385, 0.31], snow: 0, dents: 5 },
  { colour: [0.215, 0.05, 0.036], snow: 0.17, dents: 2 },
  { colour: [0.13, 0.16, 0.185], snow: 0.08, dents: 4, open: 0.62 },
  { boards: 'boards_dark', snow: 0.24, dents: 0 },
  { boards: 'boards_silver', snow: 0.4, dents: 0 },
  { colour: [0.33, 0.34, 0.33], snow: 0.12, dents: 1 },
];

export function garageDoor([near, far]: THREE.BufferGeometry[], wooden: number[], door: Door, cladding: string[], seed: number) {
  const random = mulberry(seed);
  const frame = near.clone();
  const { spot, position } = near.attributes;
  const index = near.index!;
  const keep: number[] = [];
  const low = door.open ?? 0;
  for (let i = 0; i < index.count; i += 3) {
    const v = [0, 1, 2].map((k) => index.getX(i + k));
    const handle = low && position.getZ(v[0]) > 0.085 && Math.abs(position.getX(v[0])) < 0.2;
    if (!wooden.includes(Math.round(spot.getZ(v[0]))) && !handle) keep.push(...v);
  }
  frame.setIndex(keep);
  const parts = [frame];
  const kind = door.boards ? cladding.indexOf(door.boards) : PLAIN;
  const dents = Array.from({ length: door.dents }, () => [random() * 2.1 - 1.05, low + 0.15 + random() * 0.8, 0.09 + random() * 0.2, 0.012 + random() * 0.026]);
  const joints = [0.55, 1.1, 1.65];
  const rows = door.boards ? steps(0, 2.2, 6) : [...steps(0, 2.2, 22), ...joints.flatMap((y) => [y - 0.018, y + 0.018])].sort((a, b) => a - b);
  const base = door.colour ?? [0, 0, 0];
  const mud: Rgb = [0.17, 0.145, 0.115];
  const chalk = blend(base, [0.4, 0.39, 0.37], 0.24);
  const leaf = sheet(steps(-1.25, 1.25, door.boards ? 8 : 25), rows.filter((y) => y >= low), (x, y) => {
    const dent = dents.reduce((s, [u, v, r, d]) => s + d * Math.exp(-((x - u) ** 2 + (y - v) ** 2) / (r * r)), 0);
    const joint = door.boards ? 0 : joints.some((j) => Math.abs(y - j) < 0.004) ? 0.022 : 0;
    const warped = door.boards ? lumps(x * 0.6, seed) * 0.012 : Math.sin(x * 1.9 + seed) * 0.006;
    return [x, y, 0.076 + warped - dent - joint];
  });
  parts.push(dressed(leaf, (x, y) => {
    const splash = smoothstep(0.75, 0.05, y - low + lumps(x, seed) * 0.28);
    const faded = smoothstep(0.1, 0.8, lumps(x * 0.5 + seed, y * 0.7) + y * 0.18);
    const scuffed = dents.some(([u, v, r]) => Math.hypot(x - u, y - v) < r * 0.55) ? 0.35 : 0;
    return blend(blend(base, chalk, Math.max(faded, scuffed)), mud, splash * 0.6);
  }, kind));
  if (low) parts.push(dressed(new THREE.PlaneGeometry(2.5, low).translate(0, low / 2, 0.016), [0.012, 0.012, 0.013], PLAIN, 0.25));
  if (door.snow) {
    const heap = sheet(steps(-1.44, 1.44, 26), steps(0.95, 0.06, 7), (x, z) => {
      const side = (lumps(x * 0.22 + seed, 1) * 0.6 + 0.8) * smoothstep(1.44, 0.95, Math.abs(x));
      const fall = smoothstep(0.42 + side * 0.4, 0.06, z);
      return [x, door.snow * side * fall * (1 + lumps(x * 0.7, z + seed) * 0.16) - 0.42 * smoothstep(0.7, 0.95, z) - 0.05 - 0.4 * smoothstep(1.3, 1.44, Math.abs(x)), z];
    });
    parts.push(dressed(heap, SNOW, PLAIN, 0.92));
  }
  const distant = far.clone();
  if (door.colour) {
    const { count } = distant.attributes.position;
    dressed(distant, door.colour);
    distant.attributes.spot = far.attributes.spot.clone();
    for (let i = 0; i < count; i++) distant.attributes.spot.setZ(i, PLAIN);
  }
  return [BufferGeometryUtils.mergeGeometries(parts), distant];
}

function counted(index: ArrayLike<number>, count: number) {
  const uses = new Uint32Array(count);
  for (let i = 0; i < index.length; i++) uses[index[i]]++;
  return uses;
}

function plain(a: THREE.BufferAttribute | THREE.InterleavedBufferAttribute) {
  const out: number[] = [];
  for (let i = 0; i < a.count; i++) for (let k = 0; k < a.itemSize; k++) out.push(a.getComponent(i, k));
  return out;
}

function refined(g: THREE.BufferGeometry, span: number) {
  const names = Object.keys(g.attributes);
  const sizes = names.map((name) => g.attributes[name].itemSize);
  const rows = names.map((name) => plain(g.attributes[name]));
  const p = rows[names.indexOf('position')], c = rows[names.indexOf('color')];
  let index = Array.from(g.index!.array);
  const rim = Array.from(counted(index, p.length / 3), (n, i) => n > 2 && c[i * 4 + 2] <= 0.7 && c[i * 4 + 3] < 0.05);
  for (let pass = 0; pass < 4; pass++) {
    const middle = new Map<number, number>();
    const halved = (a: number, b: number) => {
      if (!rim[a] || !rim[b] || Math.hypot(p[a * 3] - p[b * 3], p[a * 3 + 2] - p[b * 3 + 2]) < span) return -1;
      const key = Math.min(a, b) * 2 ** 26 + Math.max(a, b);
      if (!middle.has(key)) {
        rows.forEach((row, j) => { for (let k = 0; k < sizes[j]; k++) row.push((row[a * sizes[j] + k] + row[b * sizes[j] + k]) / 2); });
        middle.set(key, rim.push(true) - 1);
      }
      return middle.get(key)!;
    };
    const next: number[] = [];
    for (let i = 0; i < index.length; i += 3) {
      const v = [index[i], index[i + 1], index[i + 2]];
      const m = [halved(v[0], v[1]), halved(v[1], v[2]), halved(v[2], v[0])];
      if (m[0] < 0 && m[1] < 0 && m[2] < 0) {
        next.push(v[0], v[1], v[2]);
        continue;
      }
      const loop = v.flatMap((a, k) => m[k] < 0 ? [a] : [a, m[k]]);
      const cut = m.filter((k) => k >= 0).length;
      if (cut === 3) next.push(v[0], m[0], m[2], m[0], v[1], m[1], m[2], m[1], v[2], m[0], m[1], m[2]);
      else {
        const from = loop.indexOf(m.find((k) => k >= 0)!);
        for (let k = 1; k < loop.length - 1; k++) next.push(loop[from], loop[(from + k) % loop.length], loop[(from + k + 1) % loop.length]);
      }
    }
    index = next;
    if (!middle.size) break;
  }
  names.forEach((name, j) => g.setAttribute(name, new THREE.BufferAttribute(new Float32Array(rows[j]), sizes[j])));
  g.setIndex(index);
}

function sagged(g: THREE.BufferGeometry, uses: Uint32Array) {
  const { position, uv, color } = g.attributes;
  const at = new Float32Array(position.array);
  for (let i = 0; i < position.count; i++) {
    if (color.getZ(i) > 0.7 || color.getW(i) > 0.2 || uses[i] < 3) continue;
    const x = at[i * 3], z = at[i * 3 + 2], h = uv.getX(i);
    const roll = lumps(x * 0.31, z * 0.31), chip = lumps(x * 1.1 + 4, z * 1.1);
    const gone = smoothstep(0.34, 0.6, lumps(x * 0.17 + 9, z * 0.17));
    const rim = smoothstep(0.2, 0.02, color.getW(i));
    if (h < 0) at[i * 3 + 1] -= h * (1 - Math.max(0, 0.22 + roll * 0.4 + chip * 0.25) * (1 - gone));
    else at[i * 3 + 1] += Math.min(h, 0.8) * rim * ((1 + roll * 0.42 + chip * 0.2) * (1 - gone * 0.78) - 1);
  }
  return at;
}

export function weathered(g: THREE.BufferGeometry) {
  refined(g, 1.4);
  const { position, uv, color } = g.attributes;
  const index = g.index!;
  const uses = counted(index.array, position.count);
  const at = sagged(g, uses);
  const strips: number[][] = [];
  const keep: number[] = [];
  for (let i = 0; i < index.count; i += 3) {
    const v = [index.getX(i), index.getX(i + 1), index.getX(i + 2)];
    const flat = v.every((k) => uses[k] < 3 && color.getZ(k) < 0.1 && color.getW(k) < 0.02 && uv.getY(k) >= -0.01 && uv.getY(k) < 0.46);
    if (!flat) { keep.push(...v); continue; }
    const last = strips.at(-1);
    if (last?.length === 3 && v.filter((k) => last.includes(k)).length === 2) last.push(...v);
    else strips.push(v);
  }
  const added = new Map(Object.entries(g.attributes).map(([name, a]) => [name, { size: a.itemSize, rows: [] as number[] }]));
  let count = position.count;
  for (const faces of strips) {
    const strip = [...new Set(faces)];
    const near = strip.filter((k) => uv.getY(k) < 0.29 || (uv.getY(k) < 0.35 && strip.some((q) => uv.getY(q) > 0.4)));
    const outer = strip.filter((k) => !near.includes(k));
    if (strip.length !== 4 || near.length !== 2) { keep.push(...faces); continue; }
    const order = (pair: number[]) => pair.sort((a, b) => uv.getX(a) - uv.getX(b));
    const [[a, b], [c, d]] = [order(near), order(outer)];
    const length = Math.hypot(at[b * 3] - at[a * 3], at[b * 3 + 2] - at[a * 3 + 2]);
    const n = Math.max(1, Math.round(length / 0.4));
    const across = [at[c * 3] - at[a * 3], at[c * 3 + 2] - at[a * 3 + 2]];
    const wide = Math.hypot(...across) || 1;
    for (let i = 0; i <= n; i++) for (const [from, to] of [[a, b], [c, d]]) {
      const t = i / n;
      for (const [name, { size, rows }] of added) {
        const source = g.attributes[name];
        for (let k = 0; k < size; k++) rows.push(source.getComponent(from, k) * (1 - t) + source.getComponent(to, k) * t);
      }
      const rows = added.get('position')!.rows, o = rows.length - 3;
      const x = rows[o], z = rows[o + 2], row = uv.getY(from);
      const gone = smoothstep(0.2, 0.5, lumps(x * 0.21 + 2, z * 0.21));
      const swell = lumps(x * 0.37, z * 0.37) * 0.5 + 0.5;
      rows[o + 1] += (row > 0.4 ? 0.015 : row > 0.2 ? 0.05 : 0.09) * swell - gone * (row > 0.4 ? 0.03 : row > 0.2 ? 0.17 : 0.13);
      const reach = row > 0.4 ? swell * 0.09 - gone * 0.12 : 0;
      rows[o] += across[0] / wide * reach;
      rows[o + 2] += across[1] / wide * reach;
    }
    const up = (new THREE.Vector3(at[b * 3] - at[a * 3], 0, at[b * 3 + 2] - at[a * 3 + 2])).cross(new THREE.Vector3(across[0], 0, across[1])).y > 0;
    for (let i = 0; i < n; i++) {
      const p = count + i * 2;
      keep.push(...(up ? [p, p + 2, p + 1, p + 1, p + 2, p + 3] : [p, p + 1, p + 2, p + 1, p + 3, p + 2]));
    }
    count += (n + 1) * 2;
  }
  g.setAttribute('position', new THREE.BufferAttribute(at, 3));
  for (const [name, { size, rows }] of added) {
    const old = g.attributes[name];
    const whole = new Float32Array(count * size);
    whole.set(old.array);
    whole.set(rows, old.count * size);
    g.setAttribute(name, new THREE.BufferAttribute(whole, size));
  }
  return g.setIndex(keep);
}

// Bake the same bilinear surface as Terrain.quickHeight. The loose edges
// of paths settle into the slope, while the snow on roofs stays in place.
// Culling and lighting now see the actual settled mesh from the first frame.
export function settleSnow(g: THREE.BufferGeometry, { heights: h, size, half }: Heightfield) {
  const { position, color } = g.attributes;
  const above = new Float32Array(position.count);
  for (let i = 0; i < position.count; i++) {
    const x = clamp(position.getX(i) + half - 0.5, 1, size - 3);
    const z = clamp(position.getZ(i) + half - 0.5, 1, size - 3);
    const u = Math.floor(x), v = Math.floor(z), k = v * size + u;
    const floor = lerp(lerp(h[k], h[k + 1], x - u), lerp(h[k + size], h[k + size + 1], x - u), z - v);
    const depth = color.getW(i);
    if (color.getZ(i) >= 0.7 && depth <= 0.97) position.setY(i, floor + depth - 0.18);
    above[i] = position.getY(i) - floor;
  }
  g.setAttribute('clearance', new THREE.BufferAttribute(above, 1));
  g.computeBoundingBox();
  g.boundingSphere = g.boundingBox!.getBoundingSphere(new THREE.Sphere());
}

export function shadowed(g: THREE.BufferGeometry) {
  const { position, color } = g.attributes;
  const at = sagged(g, counted(g.index!.array, position.count));
  for (let i = 0; i < position.count; i++) at[i * 3 + 1] -= color.getZ(i) > 0.7 ? (color.getW(i) < 0.97 ? 5 : 0.35) : smoothstep(0.2, 0.02, color.getW(i)) * 0.08;
  return new THREE.BufferAttribute(at, 3);
}
