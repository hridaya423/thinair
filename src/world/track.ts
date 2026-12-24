import { clamp, lerp, noise1, saturate, smoothstep } from '../core/math';
import type { Heightfield } from './heightfield';
import { PILLAR, ramp } from './hurdles';
import type { Obstacles } from './obstacles';

export type Station = [x: number, z: number, y: number, s: number];
type Knots = [s: number, value: number][];

interface Lip {
  s: number;
  length: number;
  height: number;
  reach: number;
}

const OFFSET: Knots = [
  [1880, 0], [2004, 0], [2042, 8.5], [2106, -8.5], [2168, 7.5], [2226, -1], [2270, -4], [2330, 5], [2392, 0], [2520, 0], [2600, 6], [2660, 4], [2696, 6],
  [2756, -6], [2812, 6], [2880, 0], [2990, 0], [3050, -9], [3112, 7], [3180, -4], [3250, 0], [3312, -1.6], [3366, 0.2], [3404, 4], [3450, 0], [3560, 0], [3630, 9], [3710, -8], [3790, 6],
  [3870, 0], [3930, 8], [3990, -8], [4050, 8], [4120, 0], [4290, 0], [4350, 5], [4410, -5], [4470, 0],
];
const HALF: Knots = [
  [1868, 7], [1990, 9], [2020, 6.4], [2100, 5.8], [2170, 5.4], [2224, 6.5], [2262, 8], [2330, 8], [2400, 6], [2438, 5.2], [2506, 5.6], [2540, 10], [2620, 9], [2690, 6.6], [2800, 6],
  [2890, 6.5], [2925, 7], [3010, 11], [3060, 6.4], [3170, 6], [3300, 6.2], [3430, 7], [3500, 11], [3570, 9], [3640, 7], [3780, 6.5], [3880, 8], [3930, 6], [4110, 5.6], [4180, 8],
  [4280, 9], [4330, 6.5], [4440, 6], [4500, 8],
];
const LEFT: Knots = [
  [1994, 0], [2040, 5], [2100, 7.5], [2190, 8.5], [2222, 4], [2240, 0], [2330, 0], [2390, 3.2], [2432, 4.2], [2437, 0], [2508, 0], [2516, 3], [2536, 0], [2668, 0], [2686, 2.6], [2800, 3],
  [2895, 2.6], [2915, 0], [3030, 0], [3060, 3], [3170, 3.4], [3330, 2.8], [3400, 2.8], [3440, 0], [3550, 0], [3572, 4], [3625, 11], [3720, 13], [3790, 9], [3840, 0], [4300, 0], [4340, 2.2], [4440, 2.6], [4490, 0],
];
const RIGHT: Knots = [
  [1994, 0], [2030, 6], [2090, 8], [2180, 7], [2222, 4], [2240, 0], [2330, 0], [2390, 3.2], [2432, 4.2], [2437, 0], [2508, 0], [2516, 3], [2546, 0], [2560, 1.5], [2600, 4.6], [2670, 4.2],
  [2720, 2.8], [2800, 2.6], [2895, 3], [2915, 0], [3030, 0], [3060, 3.6], [3170, 3], [3330, 3], [3400, 2.6], [3440, 0], [3550, 0], [3572, 5], [3625, 12], [3700, 9], [3790, 12], [3840, 0], [4300, 0], [4340, 2.6],
  [4440, 2.2], [4490, 0],
];
export const LIPS: Lip[] = [
  { s: 1914, length: 15, height: 1.6, reach: 8 }, { s: 1952, length: 18, height: 2, reach: 8 }, { s: 1990, length: 20, height: 2.3, reach: 8 },
  { s: 2240, length: 24, height: 2.4, reach: 6.5 }, { s: 2524, length: 26, height: 1.7, reach: 6 }, { s: 2694, length: 16, height: 1.1, reach: 6 }, { s: 2858, length: 16, height: 1.1, reach: 6 },
  { s: 3142, length: 20, height: 1.5, reach: 6 }, { s: 3300, length: 18, height: 1.2, reach: 6 }, { s: 3410, length: 18, height: 1.2, reach: 6 },
  { s: 3846, length: 22, height: 1.8, reach: 6.5 }, { s: 4188, length: 24, height: 2.4, reach: 7 }, { s: 4330, length: 16, height: 1, reach: 6 }, { s: 4400, length: 16, height: 1.1, reach: 6 },
];

const CLIFF = 4;
const SHAPED = [2912, 2940];
const RAMPS: [from: number, to: number][] = [[3556, 3694]];

const BRIM = 1.5;
const CREST = { edge: 0.45, flat: 1.5, back: 2.65, along: 0.4 };
const FALL = { base: 5, per: 1.9 };
const FROM = 1880;
const TO = 4510;
const STEP = 2;
const MARGIN = 0.15;

function reader(knots: Knots) {
  return (s: number) => {
    if (s <= knots[0][0]) return knots[0][1];
    for (let i = 1; i < knots.length; i++) {
      const [b, y] = knots[i];
      if (s >= b) continue;
      const [a, x] = knots[i - 1];
      return lerp(x, y, 0.5 - 0.5 * Math.cos((Math.PI * (s - a)) / (b - a)));
    }
    return knots[knots.length - 1][1];
  };
}

export const offset = reader(OFFSET);
export const half = reader(HALF);
const left = reader(LEFT);
const right = reader(RIGHT);
const planned = (s: number, side: number) => (side < 0 ? left(s) : right(s));

const TIGHT: [side: number, from: number, to: number][] = [
  [0, 2350, 2520], [0, PILLAR.s - 12, PILLAR.s + 12], [-1, 2700, 2712], [-1, 2798, 2808], [-1, 2824, 2830], [-1, 2850, 2870], [-1, 3200, 3228], [-1, 3298, 3332], [-1, 3422, 3432],
  [1, 2708, 2740], [1, 2798, 2808], [1, 2822, 2858], [1, 3188, 3218], [1, 3358, 3376],
];
const LEAST = 2.3;
const FINE = 4;
const sections = (side: number, seed: number, least: number, most: number, value: (roll: (n: number) => number) => number, turn: (roll: (n: number) => number) => number) => {
  const out = new Float32Array((TO - FROM) * FINE + 1);
  let from = FROM, before = 0;
  for (let i = 0; from < TO; i++) {
    const roll = (n: number) => 0.5 + 0.5 * noise1(i, side + seed + n * 7);
    const to = from + least * (most / least) ** roll(1);
    const now = value(roll);
    const over = turn(roll);
    for (let k = Math.ceil((from - FROM) * FINE); k < out.length && k <= (to - FROM) * FINE; k++) out[k] = lerp(before, now, smoothstep(0, over, k / FINE + FROM - from));
    before = now;
    from = to;
  }
  return out;
};
const both = (make: (side: number) => Float32Array) => {
  const rows = [make(-1), make(1)];
  return (s: number, side: number) => {
    const t = clamp((s - FROM) * FINE, 0, rows[0].length - 1.001);
    const i = Math.floor(t);
    const row = rows[side < 0 ? 0 : 1];
    return lerp(row[i], row[i + 1], t - i);
  };
};
const lowered = both((side) => sections(side, 501, 5, 34, (roll) => (roll(2) < 0.4 ? 0.08 * roll(3) : 0.12 + 0.4 * roll(3)), (roll) => 1.6 + 5 * roll(4) ** 2));
const shifted = both((side) => sections(side, 531, 5, 27, (roll) => 1.75 * roll(2) ** 1.4, (roll) => 3 + 5 * roll(4)));
const GAPS: [side: number, at: number, wide: number][] = [[-1, 2068, 2.2], [1, 2137, 2.8], [1, 3588, 2.4], [-1, 3668, 2.7], [1, 3772, 2.3]];
const gap = (s: number, side: number) => GAPS.reduce((most, [hand, at, wide]) => (hand === side ? Math.max(most, 1 - smoothstep(wide - 1, wide + 1.8, Math.abs(s - at + 0.4 * noise1(s, 577)))) : most), 0);

export function wall(s: number, side: number) {
  const height = planned(s, side);
  const cut = lerp(height * (1 - lowered(s, side)), LEAST, gap(s, Math.sign(side)));
  return Math.min(height, Math.max(cut, LEAST));
}
export const opening = (s: number, side: number) => side < 0 && s > 2354 && s < 2410
  ? smoothstep(2354, 2366, s) * (1 - smoothstep(2396, 2410, s)) : 0;

export function slump(s: number, side: number) {
  let fell = 0;
  for (let i = Math.floor(s / 23) - 1; i <= s / 23 + 1; i++) {
    if (noise1(i, side + 301) < -0.3) continue;
    const t = (s - (i + 0.5 + 0.32 * noise1(i, side + 317)) * 23) / (3.4 + 1.7 * noise1(i, side + 331));
    fell = Math.max(fell, (0.78 + 0.22 * noise1(i, side + 347)) * saturate(1 - t * t));
  }
  return fell * smoothstep(1.1, 2.3, planned(s, side) * (1 - opening(s, side)));
}

const roomy = both((side) => Float32Array.from({ length: (TO - FROM) * FINE + 1 }, (_, i) => {
  const s = FROM + i / FINE;
  return TIGHT.reduce((room, [hand, from, to]) => (hand && hand !== side ? room : Math.min(room, smoothstep(0, 6, Math.max(from - s, s - to)))), smoothstep(1, 2.2, planned(s, side)));
}));
export const setback = (s: number, side: number) => roomy(s, side) * Math.min(1.9, shifted(s, side) + 0.4 * slump(s, side));
export const verge = (s: number, side: number) => half(s) + setback(s, side);

interface Chip {
  at: number;
  wide: number;
  drop: number;
  back: number;
  tall: number;
  tip: number;
  step: number;
  sag: number;
}

const CHIPS = [-1, 1].map((side) => {
  const found: Chip[] = [];
  let at = 1981;
  for (let i = 0; at < 4498; i++) {
    const roll = (seed: number) => 0.5 + 0.5 * noise1(i, side + seed);
    const wide = 0.75 * 4 ** (roll(407) ** 1.35);
    at += wide + 1.6 * 42 ** roll(401);
    const height = wall(at, side) * (1 - opening(at, side));
    const size = Math.min(1, (height - 0.9) / 2);
    if (size > 0.1 && (at < 2396 || at > 2520)) {
      const leans = wide < 1.1 && roll(405) < 0.25;
      const drop = size * (leans ? 0.04 + roll(411) * 0.1 : Math.min(0.14 + 0.95 * roll(411) ** 1.4 * (1 + 0.12 * height), 0.3 + 0.45 * height - 0.7, 0.35 + wide * 1.6));
      found.push({
        at, wide, drop, step: (roll(409) - 0.5) * 1.4, sag: roll(419),
        back: size * (leans ? -0.02 : 0.1 + roll(413) * 0.4),
        tall: leans ? size * (0.45 + roll(415) * 0.75) : drop + size * (0.08 + roll(415) * 0.6), tip: leans ? size * (0.1 + roll(417) * 0.17) : 0,
      });
    }
    at += wide;
  }
  return found;
});
export const chips = (side: number) => CHIPS[side < 0 ? 0 : 1];
const NEAR = CHIPS.map((list) => {
  const cells: (Chip | undefined)[] = [];
  for (const chip of list) for (let k = Math.floor((chip.at - chip.wide - 1980) * 20); k <= (chip.at + chip.wide - 1980) * 20 + 1; k++) cells[k] = chip;
  return cells;
});

export function bite(s: number, side: number) {
  const chip = NEAR[side < 0 ? 0 : 1][Math.round((s - 1980) * 20)];
  if (!chip || Math.abs(s - chip.at) > chip.wide) return;
  const x = (s - chip.at) / chip.wide;
  const low = (x > chip.step ? 1 : 0.62) * (1 - chip.sag * Math.abs(x) ** 2.4) * smoothstep(1, 0.1, chip.step > 0 ? -x : x);
  return { ...chip, drop: chip.drop * low, back: chip.back * (1 - 0.3 * x * x) * (chip.tip ? 1 : low), tall: chip.tall * (chip.tip ? 1 : low) };
}

const FILL = [-1, 1].map((side) => {
  const out = new Float32Array((TO - FROM) * FINE + 1);
  for (const { at, wide, drop } of chips(side)) {
    const reach = wide + 1.8;
    for (let k = Math.ceil((at - reach - FROM) * FINE); k <= (at + reach - FROM) * FINE; k++) {
      const x = (k / FINE + FROM - at) / reach;
      out[k] = Math.max(out[k], Math.min(0.24, drop * 0.4 * Math.min(1, wide)) * (1 - x * x) ** 2);
    }
  }
  return out;
});
const fallen = both((side) => FILL[side < 0 ? 0 : 1]);

export function footing(s: number, side: number) {
  const height = wall(s, side) * (1 - opening(s, side));
  const drifted = smoothstep(-0.45, 0.8, noise1(s / 6.3, side + 13) + 0.35 * noise1(s / 1.9, side + 29));
  const fill = 0.03 + 0.3 * drifted * drifted + fallen(s, side) + slump(s, side) * Math.min(0.9, height * 0.3);
  return { fill: fill * smoothstep(0.4, 1.6, height) * smoothstep(0, 8, Math.max(2412 - s, s - 2516)), reach: Math.min(1, 0.5 + 1.3 * fill) + setback(s, side) };
}

function crumbled(s: number, side: number, height: number) {
  const rise = (d: number) => wall(s + d, side) * (1 - opening(s + d, side));
  const steep = smoothstep(0.16, 0.4, Math.abs(rise(1) - rise(-1)) / 2);
  return steep * Math.min(1, height) * (0.45 * noise1(s * 0.9, side + 751) + 0.28 * noise1(s * 2.3, side + 757));
}

export function brink(s: number, side: number, floor: number, behind: number) {
  const height = wall(s, side) * (1 - opening(s, side));
  const mask = smoothstep(0.38, 1.4, height);
  const wind = smoothstep(-0.4, 0.85, noise1(s * 0.065, side + 42));
  const broken = smoothstep(0.18, 0.76, noise1(s * 0.15, side + 39));
  const rough = 0.08 + 0.92 * smoothstep(0.22, 0.6, noise1(s / 14, side + 37));
  const nick = (noise1(s * 0.71, side + 11) * 0.12 + noise1(s * 1.1, side + 23) * 0.07) * rough;
  const drift = wind * (1 - broken) * (0.66 + nick + noise1(s * 0.55, side + 10) * 0.17 * rough);
  const swell = Math.max(0, 0.3 + 0.4 * noise1(s / 15, side + 71) + 0.15 * noise1(s * 0.43, side + 83) * rough) * Math.min(1, height / 3) * (1 - slump(s, side));
  const settled = 0.55 * Math.max(0, noise1(s / 2.4, side + 61) + 0.1) + 0.12 * noise1(s / 0.95, side + 67) + 0.06 * noise1(s / 0.41, side + 73);
  const chipped = 0.2 * smoothstep(-0.05, 0.15, noise1(s / 0.62, side + 97)) * smoothstep(-0.25, 0.2, noise1(s / 5.3, side + 103));
  const worn = ((settled + chipped) * Math.min(1, height / 2.6) + crumbled(s, side, height)) * smoothstep(0, 8, Math.max(2396 - s, s - 2520));
  const top = lerp(floor - 0.15, Math.max(behind, floor + height) + 0.14 + nick + drift + swell - worn - (bite(s, side)?.drop ?? 0), mask);
  return { height, mask, wind, broken, nick, drift, rough, top, worn: worn * mask };
}

const lift = (s: number) => LIPS.reduce((sum, { s: at, length, height }) => {
  const a = (s - at) / length + 1;
  return a <= 0 || s > at + 1.8 ? sum : sum + height * Math.min(a, 1) ** 1.9 * (1 - smoothstep(0, 1.8, s - at));
}, 0);

export function bend(line: [number, number, number][]): Station[] {
  const at = [0];
  for (let i = 1; i < line.length; i++) at.push(at[i - 1] + Math.hypot(line[i][0] - line[i - 1][0], line[i][1] - line[i - 1][1]));
  const out: Station[] = [];
  let i = 0;
  for (let s = 0; s < at[at.length - 1]; s += STEP) {
    while (at[i + 1] < s) i++;
    const spline = (k: 0 | 1 | 2) => {
      const t = (s - at[i]) / (at[i + 1] - at[i]);
      const p = (j: number) => line[clamp(j, 0, line.length - 1)][k];
      const [a, b, c, d] = [p(i - 1), p(i), p(i + 1), p(i + 2)];
      return b + 0.5 * t * (c - a + t * (2 * a - 5 * b + 4 * c - d + t * (3 * (b - c) + d - a)));
    };
    out.push([spline(0), spline(1), spline(2), s]);
  }
  return out.map(([x, z, y, s], k) => {
    const a = out[Math.max(k - 1, 0)];
    const b = out[Math.min(k + 1, out.length - 1)];
    const run = Math.hypot(b[0] - a[0], b[1] - a[1]);
    const shift = offset(s);
    return [x - ((b[1] - a[1]) / run) * shift, z + ((b[0] - a[0]) / run) * shift, y, s];
  });
}

interface Rib {
  x: number;
  z: number;
  ux: number;
  uz: number;
  s: number;
  floor: number;
  tilt: number;
}

function ribs(field: Heightfield, line: Station[]): Rib[] {
  const inside = line.filter(([, , , s]) => s >= FROM && s <= TO);
  const raw = inside.map(([x, z]) => field.height(x, z));
  for (const [from, to] of RAMPS) {
    const a = inside.findIndex(([, , , s]) => s >= from);
    const b = inside.findIndex(([, , , s]) => s >= to);
    for (let i = a + 1; i < b; i++) raw[i] = lerp(raw[a], raw[b], (i - a) / (b - a));
  }
  const heading = inside.map(([x, z], i) => {
    const [ax, az] = inside[Math.max(i - 1, 0)];
    const [bx, bz] = inside[Math.min(i + 1, inside.length - 1)];
    return i ? Math.atan2(bx - ax, -(bz - az)) : Math.atan2(bx - x, -(bz - z));
  });
  return inside.map(([x, z, , s], i) => {
    let sum = 0;
    let weight = 0;
    for (let k = -6; k <= 6; k++) {
      const j = clamp(i + k, 0, raw.length - 1);
      const w = 1 - Math.abs(k) / 7;
      sum += raw[j] * w;
      weight += w;
    }
    const a = heading[Math.max(i - 4, 0)];
    const b = heading[Math.min(i + 4, heading.length - 1)];
    const h = heading[i];
    return { x, z, ux: Math.sin(h), uz: -Math.cos(h), s, floor: sum / weight + lift(s), tilt: clamp((b - a) / (8 * STEP), -0.03, 0.03) * -7 };
  });
}

const frayed = (s: number, side: number) => noise1(s * 0.42, side + 51) * 0.85 + noise1(s * 1.2, side + 57) * 0.4;

function fray(field: Heightfield, spine: Rib[]) {
  const { size, half: origin } = field;
  const [from, to] = SHAPED;
  const moved = new Map<number, number>();
  for (const { x, z, ux, uz, s } of spine) {
    if (s < from || s > to) continue;
    for (let across = -10; across <= 10; across += 0.5) {
      const i = Math.floor(x - uz * across + origin);
      const j = Math.floor(z + ux * across + origin);
      const dx = i + 0.5 - origin - x;
      const dz = j + 0.5 - origin - z;
      const along = s + dx * ux + dz * uz;
      const out = dz * ux - dx * uz;
      const shift = frayed(along, Math.sign(out)) * smoothstep(3.2, 5, Math.abs(out)) * smoothstep(10, 7, Math.abs(out)) * smoothstep(from, from + 6, along);
      moved.set(j * size + i, field.height(x + dx - uz * shift, z + dz + ux * shift));
    }
  }
  for (const [k, y] of moved) field.heights[k] = y;
}

const cutting = (s: number) => saturate(Math.max(left(s), right(s)) / 1.2);

export function carve(field: Heightfield, line: Station[]) {
  const { heights, size, half: origin } = field;
  const spine = ribs(field, line);
  fray(field, spine);
  // A strip of the course covers the same snow many times. Find the
  // closest rib along one scanline at a time, then carve each cell once.
  // The first rib still wins a tie, including at switchbacks.
  type Span = { index: number; lo: number; hi: number };
  const rows: Span[][] = Array.from({ length: size }, () => []);
  for (let index = 0; index < spine.length; index++) {
    const rib = spine[index];
    const reach = half(rib.s) + BRIM + FALL.base + FALL.per * Math.max(left(rib.s), right(rib.s)) + 5;
    const lo = Math.max(-origin, Math.ceil(rib.x - reach));
    const hi = Math.min(size - origin - 1, Math.floor(rib.x + reach));
    const span = { index, lo, hi };
    for (let j = Math.max(-origin, Math.ceil(rib.z - reach)); j <= rib.z + reach && j + origin < size; j++) {
      rows[j + origin].push(span);
    }
  }
  const nearest = new Int32Array(size);
  const distance = new Float64Array(size);
  for (let row = 0; row < size; row++) {
    const spans = rows[row];
    if (!spans.length) continue;
    const z = row - origin + 0.5;
    distance.fill(Infinity);
    for (const { index, lo, hi } of spans) {
      const rib = spine[index];
      const dz = z - rib.z;
      for (let i = lo; i <= hi; i++) {
        const dx = i + 0.5 - rib.x;
        const d2 = dx * dx + dz * dz;
        if (distance[i + origin] <= d2) continue;
        distance[i + origin] = d2;
        nearest[i + origin] = index;
      }
    }
    for (let col = 0; col < size; col++) {
      if (distance[col] === Infinity) continue;
      const k = row * size + col;
      const index = nearest[col];
      const rib = spine[index];
      const on = spine[index + 1] ?? rib;
      const dx = col - origin + 0.5 - rib.x;
      const dz = z - rib.z;
      const along = dx * rib.ux + dz * rib.uz;
      const across = dx * -rib.uz + dz * rib.ux;
      const t = clamp(along / STEP, -0.5, 1);
      const s = rib.s + along;
      const floor = lerp(rib.floor, on.floor, t) + lerp(rib.tilt, on.tilt, t) * clamp(across, -9, 9);
      const w = half(s);
      const a = Math.abs(across);
      const side = Math.sign(across);
      const edge = verge(s, side);
      const h = wall(s, side);
      const { fill, reach } = footing(s, side);
      const bed = floor + fill * saturate(1 + (a - edge) / reach) ** 1.9;
      const cut = cutting(s);
      const natural = heights[k];
      if (a <= edge) {
        heights[k] = lerp(natural + lift(s) * (1 - smoothstep(w - 2, w, a + frayed(s, side))), bed, cut) + ramp(s, across);
      } else if (cut > 0) {
        const back = lerp(floor + h, natural, smoothstep(0, FALL.base + FALL.per * h, a - edge - BRIM));
        heights[k] = lerp(natural, lerp(bed, Math.max(natural, back), smoothstep(MARGIN, BRIM, a - edge)), cut);
      }
      const open = opening(s, across);
      if (open && a > w - 2.3 && a < w + 11) {
        const rise = smoothstep(2365, 2390, s) * 2.95;
        const lip = rise * smoothstep(-2.3, 2.1, a - w) * (1 - smoothstep(4, 10, a - w));
        const packed = floor + lip - Math.max(0, a - w - 4) * 0.24;
        heights[k] = lerp(heights[k], Math.max(natural, packed), open * (1 - smoothstep(6, 11, a - w)));
      }
    }
  }
}

function beside(line: Station[], i: number, side: number, out: number) {
  const [x, z, , s] = line[i];
  const [ax, az] = line[i - 1];
  const [bx, bz] = line[i + 1];
  const run = Math.hypot(bx - ax, bz - az);
  const d = side * (out < 0 ? half(s) + out : verge(s, side) + out);
  return { x: x - ((bz - az) / run) * d, z: z + ((bx - ax) / run) * d, s };
}

export function pile(field: Heightfield, line: Station[]) {
  for (const side of [-1, 1]) {
    for (let i = 1; i < line.length - 2; i++) {
      const s = line[i][3];
      if (s < FROM || s > TO) continue;
      const at = (out: number, t: number) => {
        const a = beside(line, i, side, out);
        const b = beside(line, i + 1, side, out);
        return { x: lerp(a.x, b.x, t), z: lerp(a.z, b.z, t) };
      };
      const ground = (out: number, t: number) => {
        const { x, z } = at(out, t);
        return field.height(x, z);
      };
      for (let t = 0; t < 1; t += CREST.along / STEP) {
        const { mask, top } = brink(s + t * STEP, side, ground(-1, t), ground(2.2, t));
        if (mask < 1) continue;
        const back = ground(CREST.back, t);
        for (let out = CREST.edge; out < CREST.back; out += CREST.along) {
          const { x, z } = at(out, t);
          field.pile(x, z, lerp(top, back, smoothstep(CREST.flat, CREST.back, out)));
        }
      }
    }
  }
}

export function fence(field: Heightfield, line: Station[], obstacles: Obstacles) {
  const edge = (i: number, side: number, out: number) => beside(line, i, side, out);
  for (const side of [-1, 1]) {
    for (let i = 1; i < line.length - 3; i += 2) {
      const underRamp = side < 0 && line[i][3] === 2406;
      const a = edge(underRamp ? i - 12 / STEP : i, side, MARGIN);
      const b = edge(i + 2, side, MARGIN);
      if (a.s < FROM || b.s > TO) continue;
      const crest = edge(i + 1, side, BRIM + 0.6);
      const foot = edge(i + 1, side, -1);
      const low = field.height(foot.x, foot.z);
      const high = lerp(field.height(crest.x, crest.z), low, opening(crest.s, side));
      const steep = high - low > (Math.min(wall(a.s, side), wall(b.s, side)) < 0.9 ? CLIFF : 0);
      if (steep) obstacles.addWall({ ax: a.x, az: a.z, bx: b.x, bz: b.z, y0: low - 3, y1: Math.max(high, brink(crest.s, side, low, high).top), owner: -3 });
    }
  }
}

export function within(line: Station[]) {
  const cell = 16;
  const grid = new Map<number, Station[]>();
  const key = (x: number, z: number) => Math.floor(x / cell) * 4096 + Math.floor(z / cell);
  for (const p of line) {
    if (p[3] < FROM - 20 || p[3] > TO) continue;
    const k = key(p[0], p[1]);
    grid.set(k, [...(grid.get(k) ?? []), p]);
  }
  return (x: number, z: number, margin: number) => {
    for (let i = -1; i <= 1; i++) {
      for (let j = -1; j <= 1; j++) {
        for (const [px, pz, , s] of grid.get(key(x + i * cell, z + j * cell)) ?? []) if (Math.hypot(px - x, pz - z) < half(s) + margin) return true;
      }
    }
    return false;
  };
}
