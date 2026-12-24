import { clamp, lerp } from '../core/math';
import type { Station } from '../world/track';

interface LinePoint {
  x: number;
  z: number;
  y: number;
  s: number;
}

export const START = 1868;
export const FINISH = 4520;
export const SPLITS = [
  { name: 'The north face', s: 2250 }, { name: 'The tunnel', s: 2800 }, { name: 'The high street', s: 3480 }, { name: 'The rim', s: 3900 }, { name: 'The forest', s: 4270 }, { name: 'The lake', s: FINISH },
];
const GATE = 80;

export class Course {
  readonly points: LinePoint[] = [];
  readonly length: number;
  private readonly gate: LinePoint;
  private readonly out: { x: number; z: number };

  constructor(line: Station[]) {
    for (const [x, z, y, s] of line) this.points.push({ x, z, y, s });
    this.length = this.points[this.points.length - 1].s;
    this.gate = this.at(FINISH);
    const a = this.heading(FINISH);
    this.out = { x: Math.sin(a), z: -Math.cos(a) };
  }

  finished(p: { x: number; z: number }) {
    const dx = p.x - this.gate.x;
    const dz = p.z - this.gate.z;
    return dx * this.out.x + dz * this.out.z >= 0 && Math.hypot(dx, dz) < GATE;
  }

  at(s: number, out: LinePoint = { x: 0, z: 0, y: 0, s: 0 }) {
    const p = this.points;
    const c = clamp(s, 0, this.length);
    let lo = 0;
    let hi = p.length - 1;
    while (hi - lo > 1) {
      const m = (lo + hi) >> 1;
      if (p[m].s <= c) lo = m;
      else hi = m;
    }
    const t = (c - p[lo].s) / (p[hi].s - p[lo].s);
    out.x = lerp(p[lo].x, p[hi].x, t);
    out.z = lerp(p[lo].z, p[hi].z, t);
    out.y = lerp(p[lo].y, p[hi].y, t);
    out.s = c;
    return out;
  }

  heading(s: number) {
    const a = this.at(s - 6, back);
    const b = this.at(s + 6, ahead);
    return Math.atan2(b.x - a.x, -(b.z - a.z));
  }

  beside(s: number, offset: number) {
    const { x, z } = this.at(s);
    const heading = this.heading(s);
    return { x: x + Math.cos(heading) * offset, z: z + Math.sin(heading) * offset, heading };
  }

  project(x: number, z: number, near: number, window = 90) {
    const p = this.points;
    const pitch = p[1].s - p[0].s;
    const from = clamp(Math.floor((near - window) / pitch), 0, p.length - 2);
    const to = clamp(Math.ceil((near + window) / pitch), 1, p.length - 1);
    let best = Infinity;
    for (let i = from; i < to; i++) {
      const a = p[i];
      const ex = p[i + 1].x - a.x;
      const ez = p[i + 1].z - a.z;
      const t = clamp(((x - a.x) * ex + (z - a.z) * ez) / (ex * ex + ez * ez), 0, 1);
      const dx = x - a.x - ex * t;
      const dz = z - a.z - ez * t;
      const d = dx * dx + dz * dz;
      if (d >= best) continue;
      best = d;
      nearest.s = lerp(a.s, p[i + 1].s, t);
      nearest.across = Math.sign(dz * ex - dx * ez) * Math.sqrt(d);
    }
    nearest.distance = Math.sqrt(best);
    return nearest;
  }
}

const nearest = { s: 0, distance: 0, across: 0 };
const back: LinePoint = { x: 0, z: 0, y: 0, s: 0 };
const ahead: LinePoint = { x: 0, z: 0, y: 0, s: 0 };
