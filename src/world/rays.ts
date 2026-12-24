import * as THREE from 'three/webgpu';
import { dither, rebound, SNOW, tsl, type N } from '../core/tsl';
import type { Environment } from './env';
import { BALCONY, type Ground, type Tree, type VillageData } from './ground';
import { GRID, HALF } from './heightfield';
import { spend } from './stack';
import type { Terrain } from './terrain';

const {
  abs, Break, cameraPosition, clamp, cubeTexture, dot, exp2, float, Fn, floor, fract, If, int, ivec2, length, log2, Loop, max, min, mix, normalize, positionWorld, select, sin,
  smoothstep, step, texture, textureLoad, uvec2, vec2, vec3, vec4,
} = tsl;

const CELL = 2;
const SIDE = GRID / CELL;
const LEVELS = 9;
const LOW = 1050;
const TICK = 0.025;
const TREE = { spread: 0.17, ragged: 0.24 };
const EAVE = 2.5;
const RECORDS = 1024;
const TEXEL = 0.25;
const ATLAS = 4096;
const PAD = 2;
const STEPS = 112;
const OVERHANG = 0.7;
const FINE = 4;
const SLICE = 8;
const FADE = 130;
const TWIN = 40;
const CRISP = 160;
export const SKYWARD = 4000;
const BELOW = 2;
const FAR = { size: 1024, wide: 3072, tall: 512, low: -0.3, high: 0.6, at: [700, 1950, -800] } as const;
const CLAD = [
  [0.27, 0.2, 0.13], [0.12, 0.075, 0.05], [0.34, 0.19, 0.1], [0.72, 0.7, 0.64], [0.3, 0.29, 0.26], [0.09, 0.05, 0.03], [0.4, 0.25, 0.12], [0.28, 0.245, 0.2],
];
const RAILS: Record<string, number> = { balc_plank: 2, balc_dark: 1, balc_slat: 7, balc_angled: 2, gallery: 7 };

type Rgb = readonly number[];

interface Edge {
  id: number;
  ax: number;
  az: number;
  tx: number;
  tz: number;
  length: number;
  y0: number;
  rows: number;
  u: number;
  v: number;
}

const encode = (h: number) => Math.min(65535, Math.max(0, Math.ceil((h - LOW) / TICK)));
const slopeOf = (dir: N) => dir.y.div(length(dir.xz).max(1e-3));
const seeded = (a: number, b: number) => Math.abs(Math.sin(a * 12.9898 + b * 78.233) * 43758.5453) % 1;
const toByte = (c: number) => Math.round(255 * (c < 0.0031308 ? c * 12.92 : 1.055 * Math.min(c, 1) ** (1 / 2.4) - 0.055));

function outlines(buildings: VillageData['buildings']) {
  const edges: Edge[] = [];
  for (const { id, base, top, footprint } of buildings) {
    const area = footprint.reduce((sum, [x, z], i) => {
      const [u, w] = footprint[(i + 1) % footprint.length];
      return sum + x * w - u * z;
    }, 0);
    footprint.forEach((p, i) => {
      const q = footprint[(i + 1) % footprint.length];
      const [a, b] = area > 0 ? [p, q] : [q, p];
      const length = Math.hypot(b[0] - a[0], b[1] - a[1]);
      if (length < 0.3) return;
      edges.push({ id, ax: a[0], az: a[1], tx: (b[0] - a[0]) / length, tz: (b[1] - a[1]) / length, length, y0: base - BELOW, rows: Math.ceil((top - base + BELOW + 1) / TEXEL), u: 0, v: 0 });
    });
  }
  let u = 0, v = 0, tall = 0;
  for (const e of [...edges].sort((a, b) => b.rows - a.rows)) {
    const wide = Math.ceil(e.length / TEXEL) + PAD * 2;
    if (u + wide > ATLAS) {
      u = 0;
      v += tall;
      tall = 0;
    }
    tall ||= e.rows + PAD * 2;
    e.u = u + PAD;
    e.v = v + PAD;
    u += wide;
  }
  return { edges, height: Math.ceil((v + tall) / 4) * 4 };
}

function nearestEdges(edges: Edge[], { x0, z0, cols, rows, cell, data }: NonNullable<Ground['field']['roofs']>) {
  const out = new Uint32Array(cols * rows);
  const best = new Float32Array(cols * rows).fill(EAVE);
  out.set(data);
  edges.forEach((e, n) => {
    const span = (from: number, along: number, zero: number, most: number) => [
      Math.max(0, Math.floor((Math.min(from, from + along * e.length) - EAVE - zero) / cell)),
      Math.min(most - 1, Math.ceil((Math.max(from, from + along * e.length) + EAVE - zero) / cell)),
    ];
    const [i0, i1] = span(e.ax, e.tx, x0, cols);
    const [j0, j1] = span(e.az, e.tz, z0, rows);
    for (let j = j0; j <= j1; j++) {
      for (let i = i0; i <= i1; i++) {
        const k = j * cols + i;
        if (!data[k]) continue;
        const x = x0 + (i + 0.5) * cell - e.ax;
        const z = z0 + (j + 0.5) * cell - e.az;
        const along = Math.min(Math.max(x * e.tx + z * e.tz, 0), e.length);
        const d = Math.hypot(x - along * e.tx, z - along * e.tz);
        if (d >= best[k]) continue;
        best[k] = d;
        out[k] = data[k] | ((n + 1) << 16);
      }
    }
  });
  return out;
}

class Facades {
  readonly pixels: Uint8Array<ArrayBuffer>;
  private readonly owners: Map<number, Edge[]>;

  constructor(private readonly edges: Edge[], readonly height: number) {
    this.pixels = new Uint8Array(ATLAS * height * 4);
    this.owners = Map.groupBy(edges, (e) => e.id);
    for (const e of edges) this.fill(e, -1, e.length + 1, e.y0 - 1, e.y0 + e.rows * TEXEL + 1, CLAD[1]);
  }

  fill(e: Edge, from: number, to: number, low: number, high: number, colour: Rgb, glass = 0) {
    const wide = Math.ceil(e.length / TEXEL);
    const [i0, i1] = [from, to].map((u) => Math.min(Math.max(Math.round(u / TEXEL), -PAD), wide + PAD));
    const [j0, j1] = [low, high].map((y) => Math.min(Math.max(Math.round((y - e.y0) / TEXEL), -PAD), e.rows + PAD));
    const [r, g, b] = colour.map(toByte);
    for (let j = j0; j < j1; j++) {
      for (let k = ((e.v + j) * ATLAS + e.u + i0) * 4, end = k + (i1 - i0) * 4; k < end; k += 4) {
        this.pixels[k] = r;
        this.pixels[k + 1] = g;
        this.pixels[k + 2] = b;
        this.pixels[k + 3] = glass;
      }
    }
  }

  private wallOf(owner: number, x: number, z: number, yaw: number) {
    let found: Edge | undefined;
    let nearest = 3;
    for (const e of this.owners.get(owner) ?? []) {
      if (Math.sin(yaw) * e.tz - Math.cos(yaw) * e.tx < 0.7) continue;
      const u = (x - e.ax) * e.tx + (z - e.az) * e.tz;
      const d = Math.abs((x - e.ax) * e.tz - (z - e.az) * e.tx) + Math.max(-u, u - e.length, 0);
      if (d >= nearest) continue;
      nearest = d;
      found = e;
    }
    return found && { e: found, u: (x - found.ax) * found.tx + (z - found.az) * found.tz };
  }

  *clad(faces: Float32Array, near: Uint32Array, { x0, z0, cols, rows, cell }: NonNullable<Ground['field']['roofs']>) {
    for (let k = 0; k < faces.length; k += 13) {
      if (k % 26000 === 0) yield;
      const [ax, ay, az, bx, by, bz, cx, cy, cz, nx, nz, own, paint] = faces.subarray(k, k + 13);
      const x = (ax + bx + cx) / 3 - nx * 0.2;
      const z = (az + bz + cz) / 3 - nz * 0.2;
      const i = Math.floor((x - x0) / cell);
      const j = Math.floor((z - z0) / cell);
      if (i < 0 || j < 0 || i >= cols || j >= rows) continue;
      const e = this.edges[(near[j * cols + i] >>> 16) - 1];
      if (!e || nx * e.tz - nz * e.tx < 0.9 || Math.abs((x - e.ax) * e.tz - (z - e.az) * e.tx) > 0.9) continue;
      const [u, v, w] = [[ax, az], [bx, bz], [cx, cz]].map(([px, pz]) => (px - e.ax) * e.tx + (pz - e.az) * e.tz);
      const layer = Math.round(paint * 8);
      const tone = 0.85 + seeded(own, Math.round(u / 3)) * 0.3;
      const kind = own > 0.89 && layer !== 4 ? 3 : layer === 2 && own > 0.65 ? 7 : layer;
      this.fill(e, Math.min(u, v, w), Math.max(u, v, w), Math.min(ay, by, cy), Math.max(ay, by, cy), CLAD[kind].map((c) => c * tone));
    }
  }

  furnish({ modules }: VillageData, kit: Float32Array, panes: Float32Array) {
    const each = (match: RegExp, visit: (name: string, e: Edge, u: number, y: number, wide: number, own: number) => void) => {
      for (const [name, { offset, count }] of Object.entries(modules)) {
        if (!match.test(name)) continue;
        for (let i = offset * 8; i < (offset + count) * 8; i += 8) {
          const at = this.wallOf(kit[i + 6], kit[i], kit[i + 2], kit[i + 3]);
          if (at) visit(name, at.e, at.u, kit[i + 1], kit[i + 4], kit[i + 7]);
        }
      }
    };
    each(BALCONY, (_, e, u, y, wide) => this.fill(e, u - 1.5 * wide, u + 1.5 * wide, y, y + 2.6, [0.075, 0.055, 0.042]));
    each(/^garage/, (_, e, u, y, wide) => this.fill(e, u - 1.3 * wide, u + 1.3 * wide, y, y + 2.1, CLAD[6].map((c) => c * 0.7)));
    each(/^win_shutter/, (_, e, u, y, wide, own) => this.fill(e, u - 1.1 * wide, u + 1.1 * wide, y - 0.6, y + 0.7, own > 0.5 ? [0.21, 0.05, 0.03] : [0.06, 0.09, 0.09]));
    for (let i = 0; i < panes.length; i += 8) {
      const [x, y, z, yaw, wide, tall, owner] = panes.subarray(i, i + 7);
      const at = this.wallOf(owner, x, z, yaw);
      if (!at) continue;
      const { e, u } = at;
      const drawn = seeded(x + y, z);
      this.fill(e, u - wide / 2 - 0.14, u + wide / 2 + 0.14, y - tall / 2 - 0.14, y + tall / 2 + 0.14, drawn > 0.5 ? [0.3, 0.27, 0.22] : [0.1, 0.07, 0.05]);
      this.fill(e, u - wide / 2, u + wide / 2, y - tall / 2, y + tall / 2, drawn < 0.3 ? [0.34, 0.32, 0.28] : [0.02, 0.02, 0.02], 255);
      this.fill(e, u - 0.05, u + 0.05, y - tall / 2, y + tall / 2, drawn > 0.5 ? [0.3, 0.27, 0.22] : [0.1, 0.07, 0.05]);
    }
    each(BALCONY, (name, e, u, y, wide) => {
      const [from, to] = [u - 1.5 * wide, u + 1.5 * wide];
      this.fill(e, from, to, y - 0.2, y + 0.1, CLAD[4]);
      this.fill(e, from, to, y + 0.1, y + 1, CLAD[RAILS[name] ?? 2]);
    });
    each(/^rail_snow/, (_, e, u, y, wide) => this.fill(e, u - 1.4 * wide, u + 1.4 * wide, y + 1, y + 1.2, [0.88, 0.88, 0.88]));
    each(/^win/, (_, e, u, y, wide) => this.fill(e, u - 0.6 * wide, u + 0.6 * wide, y - 0.75, y - 0.55, [0.8, 0.8, 0.8]));
  }
}

function levels(beside: number) {
  return Array.from({ length: LEVELS + 1 }, (_, i) => {
    const width = (SIDE + beside) >> i;
    return { data: new Uint32Array(width * (SIDE >> i)), width, height: SIDE >> i };
  });
}

function* pile({ field, trees }: Ground, homes: Uint32Array, mipmaps: ReturnType<typeof levels>) {
  const { heights, roofs } = field;
  const [{ data: first, width: stride }] = mipmaps;
  const base = new Uint16Array(first.buffer);
  const ridge = Array.from({ length: CELL + 2 }, () => new Float32Array(SIDE));
  const scan = (v: number) => {
    const out = ridge[(v + 4) % ridge.length];
    const row = Math.min(Math.max(v, 0), GRID - 1) * GRID;
    for (let i = 0; i < SIDE; i++) {
      const u = row + i * CELL;
      out[i] = Math.max(heights[i ? u - 1 : u], heights[u], heights[u + 1], heights[i < SIDE - 1 ? u + 2 : u + 1]);
    }
  };
  scan(-1);
  scan(0);
  for (let j = 0; j < SIDE; j++) {
    scan(j * CELL + 1);
    scan(j * CELL + 2);
    const [a, b, c, d] = ridge;
    for (let i = 0; i < SIDE; i++) base[(j * stride + i) * 2] = encode(Math.max(a[i], b[i], c[i], d[i]));
    if (j % 64 === 0) yield;
  }
  const { x0, z0, cols, rows, cell } = roofs!;
  for (let j = 0; j < rows; j++) {
    first.set(homes.subarray(j * cols, (j + 1) * cols), j * stride + SIDE);
    const row = Math.floor((z0 + (j + 0.5) * cell + HALF) / CELL) * stride;
    for (let i = 0; i < cols; i++) {
      const h = homes[j * cols + i] & 0xffff;
      const k = (row + Math.floor((x0 + (i + 0.5) * cell + HALF) / CELL)) * 2;
      if (h > base[k]) base[k] = h;
    }
    if (j % 256 === 0) yield;
  }
  const crowns = new Float32Array(SIDE * SIDE);
  for (const [n, t] of trees.entries()) {
    const reach = t.height * TREE.spread * (1 + TREE.ragged);
    const [i0, i1, j0, j1] = [t.x - reach, t.x + reach, t.z - reach, t.z + reach].map((v) => Math.min(SIDE - 1, Math.max(0, Math.floor((v + HALF) / CELL))));
    for (let j = j0; j <= j1; j++) {
      for (let i = i0; i <= i1; i++) {
        const away = Math.max(0, Math.hypot((i + 0.5) * CELL - HALF - t.x, (j + 0.5) * CELL - HALF - t.z) - CELL * 0.71);
        const top = t.y + t.height * (1 - away / reach);
        const k = j * SIDE + i;
        if (away > reach || top < crowns[k]) continue;
        crowns[k] = top;
        base[(j * stride + i) * 2 + 1] = n + 1;
      }
    }
    if (n % 4096 === 0) yield;
  }
  crowns.forEach((top, k) => {
    const at = (Math.floor(k / SIDE) * stride + (k % SIDE)) * 2;
    if (top) base[at] = Math.max(base[at], encode(top));
  });
  for (let level = 1; level < mipmaps.length; level++) {
    yield;
    const { data, width, height } = mipmaps[level];
    const { data: from, width: wide } = mipmaps[level - 1];
    for (let j = 0; j < height; j++) {
      for (let i = 0; i < height; i++) {
        const k = (j * wide + i) * 2;
        const under = k + wide;
        data[j * width + i] = Math.max(from[k] & 0xffff, from[k + 1] & 0xffff, from[under] & 0xffff, from[under + 1] & 0xffff);
      }
    }
  }
}

function records(edges: Edge[], trees: Tree[]) {
  const first = edges.length * 2;
  const data = new Float32Array(Math.ceil((first + trees.length) / RECORDS) * RECORDS * 4);
  edges.forEach((e, i) => data.set([e.ax, e.az, e.tx, e.tz, e.y0, e.length, e.u, e.v], i * 8));
  trees.forEach((t, i) => data.set([t.x, t.y, t.z, t.height], (first + i) * 4));
  return { data, first };
}

const low = (v: N) => float(v.bitAnd(0xffff)).mul(TICK).add(LOW);
const high = (v: N) => int(v.shiftRight(16));

function mountainView(renderer: THREE.WebGPURenderer, mountains: THREE.Object3D) {
  const seen = new THREE.CubeRenderTarget(FAR.size, { type: THREE.HalfFloatType, generateMipmaps: false, minFilter: THREE.LinearFilter });
  const eye = new THREE.CubeCamera(100, 90000, seen);
  eye.position.set(...FAR.at);
  const m = new THREE.NodeMaterial();
  m.side = THREE.DoubleSide;
  m.fragmentNode = Fn(() => {
    const n = normalize(tsl.cross(tsl.dFdx(positionWorld), tsl.dFdy(positionWorld)));
    const up = n.mul(tsl.sign(n.y));
    return vec4(up.xz, up.y, length(positionWorld.sub(vec3(...FAR.at))));
  })();
  const scene = new THREE.Scene();
  mountains.traverse((o) => {
    if ((o as THREE.Mesh).isMesh) scene.add(new THREE.Mesh((o as THREE.Mesh).geometry, m));
  });
  eye.update(renderer, scene);
  const flat = new THREE.RenderTarget(FAR.wide, FAR.tall, { type: THREE.HalfFloatType, depthBuffer: false, minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter });
  const unroll = new THREE.NodeMaterial();
  const turn = tsl.uv().x.mul(Math.PI * 2);
  unroll.fragmentNode = cubeTexture(seen.texture, vec3(sin(turn), mix(FAR.low, FAR.high, tsl.uv().y.oneMinus()), tsl.cos(turn)));
  const quad = new THREE.QuadMesh(unroll);
  renderer.setRenderTarget(flat);
  quad.render(renderer);
  renderer.setRenderTarget(null);
  seen.dispose();
  return flat.texture;
}

class Rays {
  private readonly tops: THREE.DataTexture;
  private readonly records: THREE.DataTexture;
  private readonly facades: THREE.DataTexture;
  private readonly firstTree: number;
  readonly surveyed: Promise<void>;
  private readonly far: THREE.Texture;
  private readonly grid: NonNullable<Ground['field']['roofs']>;

  constructor(renderer: THREE.WebGPURenderer, private readonly env: Environment, private readonly terrain: Terrain, ground: Ground, village: VillageData, faces: Float32Array, kit: Float32Array, panes: Float32Array, mountains: THREE.Object3D) {
    const roofs = ground.field.roofs!;
    this.grid = roofs;
    const { edges, height } = outlines(village.buildings);
    const near = nearestEdges(edges, roofs);
    const paint = new Facades(edges, height);
    const mipmaps = levels(roofs.cols);
    this.facades = new THREE.DataTexture(paint.pixels, ATLAS, height, THREE.RGBAFormat);
    this.facades.colorSpace = THREE.SRGBColorSpace;
    this.facades.minFilter = this.facades.magFilter = THREE.NearestFilter;
    this.facades.generateMipmaps = true;
    const { data, first } = records(edges, ground.trees);
    this.records = new THREE.DataTexture(data, RECORDS, data.length / RECORDS / 4, THREE.RGBAFormat, THREE.FloatType);
    this.firstTree = first;
    this.tops = new THREE.DataTexture(mipmaps[0].data, SIDE + roofs.cols, SIDE, THREE.RedIntegerFormat, THREE.UnsignedIntType);
    this.tops.mipmaps = mipmaps;
    this.far = mountainView(renderer, mountains);
    this.records.needsUpdate = true;
    this.surveyed = this.survey(function* () {
      yield* pile(ground, near, mipmaps);
      yield* paint.clad(faces, near, roofs);
      paint.furnish(village, kit, panes);
    }());
  }

  private async survey(work: Iterator<void>) {
    for (let began = performance.now(); !work.next().done;) {
      if (performance.now() - began < SLICE) continue;
      await new Promise((resolve) => setTimeout(resolve));
      began = performance.now();
    }
    for (const t of [this.tops, this.facades]) spend(t).needsUpdate = true;
  }

  private record(i: N) {
    const k = int(i);
    return textureLoad(this.records, ivec2(k.mod(RECORDS), k.div(RECORDS)), int(0)) as N;
  }

  private readonly home = Fn(([xz]: N[]) => {
    const { x0, z0, cols, rows, cell } = this.grid;
    const at = ivec2(floor(xz.sub(vec2(x0, z0)).div(cell)));
    const inside = at.x.greaterThanEqual(0).and(at.y.greaterThanEqual(0)).and(at.x.lessThan(cols)).and(at.y.lessThan(rows));
    const read = textureLoad(this.tops, clamp(at, ivec2(0), ivec2(cols - 1, rows - 1)).add(ivec2(SIDE, 0)), int(0)).r.toVar();
    const out = vec2(0).toVar();
    If(inside.and(read.bitAnd(0xffff).greaterThan(0)), () => {
      const edge = high(read).toVar();
      const line = this.record(edge.max(1).sub(1).mul(2)).toVar();
      const past = dot(xz.sub(line.xy), vec2(line.w, line.z.negate())).greaterThan(OVERHANG).and(edge.greaterThan(0));
      out.assign(select(past, vec2(0), vec2(low(read), float(edge))));
    });
    return out;
  });

  private crown(xz: N, tree: N) {
    const ragged = sin(xz.x.mul(5.1)).mul(sin(xz.y.mul(4.3))).mul(TREE.ragged).add(1);
    return tree.y.add(tree.w.mul(length(xz.sub(tree.xz)).div(tree.w.max(0.1).mul(TREE.spread).mul(ragged)).oneMinus()));
  }

  private readonly top = Fn(([xz, tree]: N[]) => max(max(this.terrain.quickHeight(xz), this.home(xz).x), this.crown(xz, tree)));

  private tree(n: N) {
    return select(n.greaterThan(0), this.record(n.max(1).add(this.firstTree - 1)), vec4(0));
  }

  private treeAt(xz: N) {
    const n = textureLoad(this.tops, ivec2(clamp(xz.add(HALF).div(CELL), 0, SIDE - 1)), int(0)).r;
    return this.tree(high(n));
  }

  readonly march = Fn(([origin, dir, start, reach]: N[]) => {
    const slope = select(abs(dir.xz).lessThan(1e-5), vec2(1e-5), dir.xz).toVar();
    const t = float(start).toVar();
    const level = int(1).toVar();
    const found = float(-1).toVar();
    const lost = float(1).toVar();
    Loop(STEPS, () => {
      const p = origin.add(dir.mul(t)).toVar();
      const at = p.xz.add(HALF).div(CELL);
      If(t.greaterThan(reach).or(min(at.x, at.y).lessThan(0)).or(max(at.x, at.y).greaterThanEqual(SIDE)), () => {
        lost.assign(0);
        Break();
      });
      const size = exp2(float(level)).toVar();
      const cell = floor(at.div(size)).toVar();
      const walls = cell.add(step(0, slope)).mul(size.mul(CELL)).sub(HALF).sub(origin.xz).div(slope);
      const leave = max(min(walls.x, walls.y), t).add(0.004).toVar();
      const seen = textureLoad(this.tops, ivec2(cell), level).r.toVar();
      const roof = low(seen).toVar();
      If(origin.y.add(dir.y.mul(select(dir.y.greaterThan(0), t, leave))).greaterThan(roof), () => {
        t.assign(leave);
        level.assign(min(level.add(1), int(LEVELS)));
      }).ElseIf(level.greaterThan(0), () => {
        level.subAssign(1);
        If(dir.y.lessThan(-1e-4), () => {
          t.assign(max(t, roof.sub(origin.y).div(dir.y).sub(0.01)));
        });
      }).Else(() => {
        const tree = this.tree(high(seen)).toVar();
        const over = (d: N) => this.top(origin.xz.add(dir.xz.mul(d)), tree).greaterThan(origin.y.add(dir.y.mul(d)));
        const stride = leave.sub(t).div(FINE).toVar();
        const near = t.toVar();
        Loop(FINE, () => {
          const next = near.add(stride);
          If(over(next), () => {
            const deep = next.toVar();
            Loop(4, () => {
              const mid = near.add(deep).mul(0.5).toVar();
              If(over(mid), () => {
                deep.assign(mid);
              }).Else(() => {
                near.assign(mid);
              });
            });
            found.assign(deep);
            Break();
          });
          near.assign(next);
        });
        If(found.greaterThanEqual(0), () => {
          Break();
        });
        t.assign(leave);
      });
    });
    return select(lost.greaterThan(0).and(found.lessThan(0)), t, found);
  });

  private panorama(dir: N) {
    const slope = slopeOf(dir);
    return vec2(fract(tsl.atan(dir.x, dir.z).div(Math.PI * 2)).mul(FAR.wide), slope.sub(FAR.low).div(FAR.high - FAR.low).oneMinus().mul(FAR.tall));
  }

  private smooth(map: THREE.Texture, at: N, level: N, size: N) {
    const p = at.sub(0.5).toVar();
    const i = ivec2(floor(p)).toVar();
    const f = fract(p).toVar();
    const read = (x: number, y: number) => textureLoad(map, clamp(i.add(ivec2(x, y)), ivec2(0), size.sub(1)), level) as N;
    return mix(mix(read(0, 0), read(1, 0), f.x), mix(read(0, 1), read(1, 1), f.x), f.y);
  }

  private readonly mountains = Fn(([origin, dir]: N[]) => {
    const { env } = this;
    const centre = vec3(...FAR.at);
    const size = ivec2(FAR.wide, FAR.tall);
    const guess = (textureLoad(this.far, clamp(ivec2(this.panorama(dir)), ivec2(0), size.sub(1)), int(0)) as N).w;
    const seen = this.smooth(this.far, this.panorama(origin.add(dir.mul(guess.max(3000).min(60000))).sub(centre)), int(0), size).toVar();
    const cover = seen.w.div(guess.max(3000)).clamp(0, 1).mul(step(slopeOf(dir), FAR.high));
    const n = normalize(seen.xzy.add(vec3(0, 1e-3, 0)));
    const p = origin.add(dir.mul(max(guess, 3000)));
    const rough = texture(env.noise, p.xz.add(p.y).div(870), 0).rg.sub(0.5);
    const snowy = smoothstep(0.62, 0.8, n.y.add(rough.x.mul(0.5)));
    const albedo = mix(vec3(0.2, 0.19, 0.18), vec3(0.86), snowy).mul(smoothstep(1900, 1500, p.y).mul(smoothstep(0.4, 0.6, rough.y.add(0.5))).mul(0.8).oneMinus());
    const light = env.sunColor.mul(dot(n, env.sunDir).max(0)).add(env.around(n));
    const land = env.aerialFrom(origin, albedo.div(Math.PI).mul(light), p);
    const sky = env.highCloud.reflection(origin, dir, env.heavens(dir, float(0.5)));
    return mix(sky, land, smoothstep(0.2, 0.8, cover));
  });

  readonly shade = Fn(([origin, dir, found]: N[]) => {
    const { env, terrain } = this;
    const t = float(found).toVar();
    const out = vec3(0).toVar();
    If(t.lessThan(0), () => {
      out.assign(this.mountains(origin, dir));
    }).Else(() => {
      const p = origin.add(dir.mul(t)).toVar();
      const ground = terrain.quickHeight(p.xz).toVar();
      const home = this.home(p.xz.add(dir.xz.mul(0.02))).toVar();
      const tree = this.treeAt(p.xz).toVar();
      const n = vec3(0, 1, 0).toVar();
      const albedo = vec3(0.88).toVar();
      const open = float(1).toVar();
      const shine = vec3(0).toVar();
      const pane = float(0).toVar();
      const lift = float(0.3).toVar();
      If(home.x.greaterThan(ground.add(0.4)).and(home.x.greaterThan(p.y.sub(0.1))), () => {
        const drop = home.x.sub(p.y).toVar();
        If(drop.greaterThan(0.5).and(home.y.greaterThan(0)), () => {
          const k = int(home.y).sub(1).mul(2);
          const line = this.record(k).toVar();
          const plan = this.record(k.add(1)).toVar();
          n.assign(vec3(line.w, 0, line.z.negate()));
          const facing = dot(dir, n).toVar();
          const plane = dot(vec2(line.x, line.y).sub(origin.xz), n.xz).div(min(facing, -0.02));
          t.assign(select(facing.lessThan(-0.05), clamp(plane, t, t.add(4)), t));
          p.assign(origin.add(dir.mul(t)));
          const at = vec2(clamp(dot(p.xz.sub(line.xy), line.zw), 0, plan.y), max(p.y.sub(plan.x), 0)).div(TEXEL).add(plan.zw);
          const level = int(log2(max(t.div(70), 1)).min(3)).toVar();
          const paint = this.smooth(this.facades, at.div(exp2(float(level))), level, ivec2(ATLAS, this.facades.image.height).shiftRight(uvec2(level))).toVar();
          const grain = texture(env.noise, vec2(dot(p.xz, line.zw).div(1.7), p.y.div(11)), 0).r as N;
          albedo.assign(paint.rgb.mul(grain.mul(0.5).add(0.75)));
          open.assign(smoothstep(-0.3, 2.2, drop).mul(0.6).add(0.4));
          const bounced = normalize(vec3(n.x, 0.12, n.z));
          pane.assign(smoothstep(0.4, 0.6, paint.a));
          shine.assign(env.skyRadiance(bounced).mul(0.17).mul(pane));
          lift.assign(1.4);
        }).ElseIf(drop.greaterThan(0.5), () => {
          n.assign(normalize(vec3(dir.x, 0, dir.z)).negate());
          albedo.assign(vec3(0.2, 0.14, 0.1));
          lift.assign(1.4);
        }).Else(() => {
          n.assign(normalize(vec3(dir.x.mul(-0.2), 1, dir.z.mul(-0.2))));
          lift.assign(0.9);
        });
      }).ElseIf(this.crown(p.xz, tree).greaterThan(max(ground, p.y.sub(0.4))), () => {
        const spray = texture(env.noise, vec2(p.x.add(p.z).div(3.1), p.y.div(2.3)), 0).rg as N;
        const side = p.xz.sub(tree.xz);
        n.assign(normalize(vec3(side.x, tree.w.mul(0.05).add(spray.g.sub(0.3)), side.y)));
        albedo.assign(mix(vec3(0.028, 0.04, 0.02), vec3(0.7), smoothstep(0.62, 0.78, spray.r)));
        open.assign(spray.g.mul(0.8).add(0.2));
        lift.assign(0.9);
      }).Else(() => {
        const cover = texture(terrain.ground, p.xz.add(HALF).div(GRID)).depth(0).level(0) as N;
        const strata = abs((texture(env.noise, vec2(p.x.add(p.z).div(47), p.y.div(23)), 0).rgb as N).add(texture(env.noise, vec2(p.x.sub(p.z).div(13), p.y.div(17)), 0).gbr).sub(1)).mul(2.2).oneMinus().toVar();
        const rock = smoothstep(0.35, 0.62, cover.r.add(strata.g.sub(0.5).mul(0.5)));
        n.assign(normalize(terrain.sampleNormal(p.xz, float(0)).add(strata.sub(0.5).mul(rock.mul(0.75).add(0.35)))));
        albedo.assign(mix(SNOW.fresh, vec3(0.33, 0.31, 0.29).mul(strata.r.mul(1.4).add(0.3)), rock));
        open.assign(rebound(terrain.openness(p.xz).sky, float(0.88)));
      });
      if (env.glow) shine.addAssign(env.glow(p).mul(albedo.add(pane.mul(5))));
      const facing = dot(n, env.sunDir).max(0).mul(terrain.sunlit(p)).toVar();
      If(facing.greaterThan(0.01).and(t.lessThan(CRISP)), () => {
        const ragged = (texture(env.noise, vec2(p.x.add(p.y).div(5.3), p.z.sub(p.y).div(5.3)), 0).rgb as N).sub(0.5).mul(0.16);
        If(this.march(p.add(n.mul(lift)), normalize(env.sunDir.add(ragged)), float(0.2), float(110)).greaterThanEqual(0), () => {
          facing.assign(0);
        });
      });
      const light = env.sunColor.mul(facing).add(env.lit(n, p).mul(open));
      out.assign(env.aerialFrom(origin, albedo.div(Math.PI).mul(light).add(shine), p));
    });
    return out;
  });
}

export let rays: Rays | undefined;

export async function layRays(...parts: ConstructorParameters<typeof Rays>) {
  rays = new Rays(...parts);
  await rays.surveyed;
}

export const mirrored = (dir: N, out: N, seed: N, rough: N, glass: N, frame: N, cheap: () => N): N => rays ? Fn(() => {
  const seen = vec3(0).toVar();
  const away = length(positionWorld.sub(cameraPosition)).toVar();
  const near = smoothstep(FADE, FADE * 0.7, away).mul(step(rough, 0.4)).mul(step(0.01, glass)).toVar();
  If(near.greaterThan(0), () => {
    const inner = step(dither(frame), smoothstep(TWIN, TWIN * 0.7, away).mul(0.42));
    const lean = vec3(out.z, 0, out.x.negate()).mul(seed.sub(0.5).mul(0.022)).add(vec3(0, seed.mul(0.011).add(0.004), 0));
    const ray = normalize(dir.add(lean.mul(inner))).toVar();
    const origin = positionWorld.add(out.mul(0.05)).toVar();
    seen.assign(rays!.shade(origin, ray, rays!.march(origin, ray, float(1.6).div(max(dot(dir, out), 0.16)), float(SKYWARD))));
  });
  If(near.lessThan(1), () => {
    seen.assign(mix(cheap(), seen, near));
  });
  return seen;
})() : cheap();
