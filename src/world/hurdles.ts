import { clamp, lerp, noise1, smoothstep } from '../core/math';
import type { Heightfield } from './heightfield';
import type { Obstacles, Post } from './obstacles';
import type { Station } from './track';

interface Hurdle {
  name: string;
  s: number;
  length: number;
  lanes: number[];
  sure: number;
}

export const PORTALS = { mouth: { x: 992.5, z: -591 }, end: { x: 988.5, z: -656 }, length: 64 };
export const PYLONS = [
  { name: 'the first pylon', s: 2060, length: 0, lanes: [-3.4, 3.4], sure: 2, at: 0, radius: 0.85, height: 14 },
  { name: 'the second pylon', s: 2146, length: 0, lanes: [-2.7, 3.3], sure: 2, at: 0.7, radius: 0.85, height: 14 },
];
export const SHED = { name: 'the shed', s: 2300, length: 16, lanes: [-4.4, 3.8], sure: 2, centre: 3.8, width: 6.8, door: 5.2, eaves: 5.6, ridge: 8 };
export const FOUNTAIN = { name: 'the fountain', s: 2752, length: 0, lanes: [-3.6, 4.1], sure: 2, centre: 0.3, radius: 1.5, height: 2.6 };
export const KICKER = { from: 2985, to: 3002, centre: -0.8, width: 5.4, rise: 3.4 };
export const BUS = { name: 'the bus', s: 3010, length: 2, lanes: [KICKER.centre, -8.6, 8.4], sure: 3, centre: -0.4, half: 5.4, deep: 1.25, height: 3.1, yaw: 0.22 };
export const BALES = { name: 'the bales', s: 3365, length: 0, lanes: [-3.9, 3.9], sure: 2, rows: [[-1.5, 0], [-0.5, 0], [0.5, 0], [1.5, 0], [-1, 1.1], [0, 1.1], [1, 1.1]], radius: 0.62, height: 1.5 };
export const PILLAR = { name: 'the ice pillar', s: 3735, length: 0, lanes: [-3.9, 3.9], sure: 2, radius: 1.35, height: 16, arch: 10 };
export const LOG = { name: 'the log', s: 4060, length: 0, lanes: [2.8, -3.8], sure: 1, from: -8, to: 8, low: 1, high: 5.6, thick: 0.9, skew: 0.12 };
export const TRUNKS = [{ s: 3936, at: 2.5 }, { s: 3994, at: -2.6 }];
export const CHAIRS = [
  { name: 'the chairlift', s: 3126, d: 161, length: 0, lanes: [-2.2], sure: 1 },
  { name: 'the chairlift', s: 3173, d: 210, length: 0, lanes: [2.5], sure: 1 },
  { name: 'the chairlift', s: 3195, d: 233, length: 0, lanes: [2.5], sure: 1 },
];
export const HURDLES: Hurdle[] = [...PYLONS, SHED, FOUNTAIN, BUS, ...CHAIRS, BALES, PILLAR, LOG];

const STEP = 2;
const OWNER = -3;

export function hurdleAhead(s: number, reach: number) {
  for (const h of HURDLES) if (h.s + h.length + 2 > s && h.s - reach < s) return h;
}

export function ramp(s: number, across: number) {
  if (s < KICKER.from || s > KICKER.to + 1.2) return 0;
  const along = clamp((s - KICKER.from) / (KICKER.to - KICKER.from), 0, 1);
  const out = across - KICKER.centre;
  const edge = KICKER.width / 2 + (noise1(s * 0.5, Math.sign(out) + 61) * 0.5 + noise1(s * 1.3, Math.sign(out) + 67) * 0.25) * smoothstep(0.1, 0.4, along);
  return KICKER.rise * along ** 1.5 * (1 - smoothstep(edge - 0.4, edge + 0.9, Math.abs(out))) * (1 - smoothstep(KICKER.to, KICKER.to + 1.2, s));
}

export function spot(line: Station[], s: number, across: number) {
  const i = clamp(Math.floor(s / STEP), 1, line.length - 3);
  const t = s / STEP - i;
  const [x, z] = [0, 1].map((k) => lerp(line[i][k], line[i + 1][k], t));
  const [a, b] = [line[i - 1], line[i + 2]];
  const heading = Math.atan2(b[0] - a[0], a[1] - b[1]);
  return { x: x + Math.cos(heading) * across, z: z + Math.sin(heading) * across, heading };
}

export function block(field: Heightfield, line: Station[], obstacles: Obstacles) {
  const post = (s: number, across: number, trunk: number, height: number, kind: Post['kind'], id?: number) => {
    const { x, z } = spot(line, s, across);
    obstacles.addPost({ x, z, y0: field.height(x, z), height, trunk, crown: 0, kind, id });
  };
  const wall = (a: { x: number; z: number }, b: { x: number; z: number }, y0: number, y1: number) => obstacles.addWall({ ax: a.x, az: a.z, bx: b.x, bz: b.z, y0, y1, owner: OWNER });
  const floor = (s: number, across: number) => {
    const { x, z } = spot(line, s, across);
    return field.height(x, z);
  };

  for (const { s, at, radius, height } of PYLONS) post(s, at, radius, height, 'pylon');
  post(FOUNTAIN.s, FOUNTAIN.centre, FOUNTAIN.radius, FOUNTAIN.height, 'stone');
  BALES.rows.forEach(([across, back], i) => post(BALES.s + back, across, BALES.radius, BALES.height, 'bale', i));

  post(PILLAR.s, 0, PILLAR.radius, PILLAR.height, 'ice');
  const crown = floor(PILLAR.s, 0) + PILLAR.arch;
  wall(spot(line, PILLAR.s, -11), spot(line, PILLAR.s, 11), crown, crown + 3);

  const { centre, width, door, eaves } = SHED;
  const end = SHED.s + SHED.length;
  const base = Math.max(floor(SHED.s, centre), floor(end, centre));
  const low = Math.min(floor(SHED.s, centre), floor(end, centre));
  for (const side of [-1, 1]) wall(spot(line, SHED.s, centre + side * width / 2), spot(line, end, centre + side * width / 2), low - 2, base + eaves);
  for (const s of [SHED.s, end]) wall(spot(line, s, centre - width / 2), spot(line, s, centre + width / 2), floor(s, centre) + door, base + eaves + 1.4);

  for (let s = SHED.s - 0.6; s <= end + 0.6; s += 0.25) {
    for (let u = -1.12; u <= 1.12; u += 0.06) {
      const p = spot(line, s, centre + (u * width) / 2);
      field.cover(p.x, p.z, base + lerp(SHED.ridge, eaves, Math.abs(u)));
    }
  }

  const bus = spot(line, BUS.s, BUS.centre);
  const under = field.height(bus.x, bus.z);
  const across = bus.heading + BUS.yaw;
  const corner = (u: number, v: number) => ({ x: bus.x + Math.cos(across) * u * BUS.half + Math.sin(across) * v * BUS.deep, z: bus.z + Math.sin(across) * u * BUS.half - Math.cos(across) * v * BUS.deep });
  const box = [corner(-1, -1), corner(1, -1), corner(1, 1), corner(-1, 1)];
  for (let u = -1; u <= 1; u += 0.04) {
    for (let v = -1; v <= 1; v += 0.15) {
      const p = corner(u, v);
      field.cover(p.x, p.z, under + BUS.height);
    }
  }
  box.forEach((a, i) => wall(a, box[(i + 1) % 4], under - 1.5, under + BUS.height));

  const pieces = 24;
  for (let i = 0; i < pieces; i++) {
    const at = (k: number) => {
      const t = k / pieces;
      const d = lerp(LOG.from, LOG.to, t);
      const p = spot(line, LOG.s + d * LOG.skew, d);
      return { ...p, y: lerp(field.height(p.x, p.z) + lerp(LOG.low, LOG.high, t), floor(LOG.s, 0) + lerp(LOG.low, LOG.high, t), 0.5) };
    };
    const [a, b] = [at(i), at(i + 1)];
    const top = (a.y + b.y) / 2;
    wall(a, b, top - LOG.thick, top + 0.4);
  }
}
