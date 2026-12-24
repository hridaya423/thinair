import { clamp, lerp, wrapAngle } from '../core/math';
import { HURDLES, TRUNKS } from '../world/hurdles';
import { half } from '../world/track';
import { type Course, FINISH, START } from './course';

const STEP = 4;
const SWEEPS = 1500;
const ROOM = 1.7;
const LANE = 0.5;
const G = 9.81;
const SLOWING = { flat: 5.5, steep: 9, from: 0.25, least: 1.5 };
const FASTEST = 70;

export class Apex {
  private readonly across: Float64Array;
  private readonly pace: Float64Array;

  constructor(course: Course, lanes: number[], grip: number, line = 1) {
    const count = Math.ceil((FINISH + 40 - START) / STEP);
    const at = { x: 0, y: 0, z: 0, s: 0 };
    const middle = Array.from({ length: count }, (_, i) => {
      const { x, y, z } = course.at(START + i * STEP, at);
      const h = course.heading(START + i * STEP);
      return { x, y, z, rx: Math.cos(h), rz: Math.sin(h) };
    });
    const bounds = middle.map((_, i) => {
      const s = START + i * STEP;
      const w = Math.max(half(s) - ROOM, 0.5) * line;
      const k = HURDLES.findIndex((h) => s > h.s - 3 && s < h.s + h.length + 3);
      if (k >= 0) return [lanes[k] - LANE, lanes[k] + LANE];
      const trunk = TRUNKS.find((t) => Math.abs(t.s - s) < 4);
      return !trunk ? [-w, w] : trunk.at > 0 ? [-w, trunk.at - ROOM] : [trunk.at + ROOM, w];
    });
    const o = (this.across = Float64Array.from(bounds, ([a, b]) => (a + b) / 2));
    const px = (i: number) => middle[i].x + middle[i].rx * o[i];
    const pz = (i: number) => middle[i].z + middle[i].rz * o[i];
    for (let k = 0; k < SWEEPS; k++) {
      for (let i = 2; i < count - 2; i++) {
        const x = (4 * (px(i - 1) + px(i + 1)) - px(i - 2) - px(i + 2)) / 6;
        const z = (4 * (pz(i - 1) + pz(i + 1)) - pz(i - 2) - pz(i + 2)) / 6;
        const m = middle[i];
        o[i] = clamp((x - m.x) * m.rx + (z - m.z) * m.rz, bounds[i][0], bounds[i][1]);
      }
    }
    this.pace = new Float64Array(count).fill(FASTEST);
    const course2 = (i: number) => Math.atan2(px(i + 1) - px(i - 1), -(pz(i + 1) - pz(i - 1)));
    for (let i = 3; i < count - 3; i++) {
      const bend = Math.abs(wrapAngle(course2(i + 2) - course2(i - 2))) / (4 * STEP);
      this.pace[i] = Math.min(FASTEST, Math.sqrt((grip * G) / Math.max(bend, 1e-4)));
    }
    for (let i = count - 2; i >= 0; i--) {
      const drop = (middle[i].y - middle[i + 1].y) / STEP;
      const slowing = Math.max(SLOWING.least, SLOWING.flat - SLOWING.steep * Math.max(0, drop - SLOWING.from));
      this.pace[i] = Math.min(this.pace[i], Math.sqrt(this.pace[i + 1] ** 2 + 2 * slowing * STEP));
    }
  }

  private read(a: Float64Array, s: number) {
    const u = clamp((s - START) / STEP, 0, a.length - 1.001);
    const i = Math.floor(u);
    return lerp(a[i], a[i + 1], u - i);
  }

  at(s: number) {
    return this.read(this.across, s);
  }

  speed(s: number) {
    return this.read(this.pace, s);
  }
}
