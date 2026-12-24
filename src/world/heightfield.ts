import { Vector3 } from 'three';
import { bend, type Station } from './track';
import type { Assets } from './world';

export const GRID = 4096;
export const HALF = GRID / 2;

export interface WorldMeta {
  lo: number;
  step: number;
  lake: { x: number; z: number; a: number; b: number; y: number };
  line: Station[];
  trees: number;
}

interface RoofGrid {
  data: Uint16Array;
  x0: number;
  z0: number;
  cols: number;
  rows: number;
  cell: number;
}

const w = new Float64Array(8);
function weights(f: number, o: number) {
  const g = 1 - f;
  w[o] = (g * g * g) / 6;
  w[o + 1] = (3 * f * f * f - 6 * f * f + 4) / 6;
  w[o + 2] = (3 * g * g * g - 6 * g * g + 4) / 6;
  w[o + 3] = (f * f * f) / 6;
}

const crestAt = (x: number, z: number) => (Math.floor(x * 2) + 8192) * 16384 + Math.floor(z * 2) + 8192;

export class Heightfield {
  roofs: RoofGrid | null = null;
  private readonly crests = new Map<number, number>();

  constructor(readonly heights: Float32Array, readonly size = GRID, readonly half = HALF) {}

  height(x: number, z: number) {
    const n = this.size;
    const u = Math.min(Math.max(x + this.half - 0.5, 1), n - 3);
    const v = Math.min(Math.max(z + this.half - 0.5, 1), n - 3);
    const i = Math.floor(u);
    const j = Math.floor(v);
    weights(u - i, 0);
    weights(v - j, 4);
    const h = this.heights;
    let sum = 0;
    for (let r = 0; r < 4; r++) {
      const k = (j + r - 1) * n + i - 1;
      sum += w[4 + r] * (w[0] * h[k] + w[1] * h[k + 1] + w[2] * h[k + 2] + w[3] * h[k + 3]);
    }
    return sum;
  }

  normal(x: number, z: number, out: Vector3, e = 0.6) {
    const dx = this.height(x + e, z) - this.height(x - e, z);
    const dz = this.height(x, z + e) - this.height(x, z - e);
    return out.set(-dx, 2 * e, -dz).normalize();
  }

  cover(x: number, z: number, y: number) {
    const g = this.roofs!;
    const k = Math.floor((z - g.z0) / g.cell) * g.cols + Math.floor((x - g.x0) / g.cell);
    g.data[k] = Math.max(g.data[k], Math.round((y - 1050) / 0.025));
  }

  pile(x: number, z: number, y: number) {
    const k = crestAt(x, z);
    this.crests.set(k, Math.max(this.crests.get(k) ?? -Infinity, y));
  }

  crest(x: number, z: number, under = Infinity) {
    const y = this.crests.get(crestAt(x, z));
    return y !== undefined && y < under ? y : 0;
  }

  top(x: number, z: number, under: number) {
    return Math.max(this.height(x, z), this.roof(x, z, under), this.crest(x, z, under));
  }

  roof(x: number, z: number, under = Infinity) {
    const g = this.roofs;
    if (!g) return 0;
    const u = (x - g.x0) / g.cell - 0.5;
    const v = (z - g.z0) / g.cell - 0.5;
    const i = Math.floor(u);
    const j = Math.floor(v);
    if (i < 0 || j < 0 || i >= g.cols - 1 || j >= g.rows - 1) return 0;
    const k = j * g.cols + i;
    const limit = (under - 1050) / 0.025;
    const low = (i: number) => (g.data[i] < limit ? g.data[i] : 0);
    const a = low(k);
    const b = low(k + 1);
    const c = low(k + g.cols);
    const d = low(k + g.cols + 1);
    if (!a || !b || !c || !d) {
      const m = Math.max(a, b, c, d);
      return m ? 1050 + m * 0.025 : 0;
    }
    const fu = u - i;
    const fv = v - j;
    return 1050 + 0.025 * ((a * (1 - fu) + b * fu) * (1 - fv) + (c * (1 - fu) + d * fu) * fv);
  }
}

export async function inflate(url: string) {
  const res = await fetch(url);
  if (!res.ok || !res.body) throw new Error(`${url}: ${res.status}`);
  const stream = res.body.pipeThrough(new DecompressionStream('deflate'));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

export function decodeHeights(planes: Uint8Array, lo: number, step: number, size = GRID) {
  const n = size * size;
  const out = new Float32Array(n);
  for (let j = 0; j < size; j++) {
    let acc = 0;
    for (let i = 0; i < size; i++) {
      const k = j * size + i;
      acc = (acc + planes[k] + (planes[k + n] << 8)) & 0xffff;
      out[k] = lo + acc * step;
    }
  }
  return out;
}

export async function loadHeightfield({ json, base }: Assets) {
  const [meta, planes] = await Promise.all([
    json<Omit<WorldMeta, 'line'> & { line: [number, number, number][] }>('data/world.json'),
    inflate(`${base}data/height.bin`),
  ]);
  return { meta: { ...meta, line: bend(meta.line) }, field: bore(new Heightfield(decodeHeights(planes, meta.lo, meta.step))) };
}

export function bore(field: Heightfield) {
  const lean = 0.0615;
  const run = Math.hypot(1, lean);
  const from = field.height(992.5, -591);
  const to = field.height(988.57, -654.88);
  const ease = (a: number, b: number, v: number) => {
    const t = Math.min(Math.max((v - a) / (b - a), 0), 1);
    return t * t * (3 - 2 * t);
  };
  for (let z = -662; z < -585; z++) {
    for (let x = 976; x < 1006; x++) {
      const px = x + 0.5 - 992.5;
      const pz = -591 - z - 0.5;
      const along = (pz - px * lean) / run;
      const across = Math.abs(px + pz * lean) / run;
      const k = (z + HALF) * GRID + x + HALF;
      const floor = from + ((to - from) * along) / 64 + 0.3 * ease(2.5, 5, across);
      field.heights[k] += (floor - field.heights[k]) * ease(7.4, 5.4, across) * ease(-2, 3, along) * ease(66, 61, along);
    }
  }
  return field;
}
