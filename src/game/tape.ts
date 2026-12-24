import { Vector3 } from 'three';
import { clamp, lerp } from '../core/math';
import { TRICKS, type Mode } from '../rider/flight';
import { Pose } from '../rider/pose';

export const TAPE_STEP = 0.1;
const STRIDE = 5;
const MODES: Mode[] = ['snow', 'air', 'wall', 'cable', 'crash'];
const GRAIN = 32;
const AXES = ['x', 'y', 'z'] as const;
const LONGEST = 6000;

interface Ridden {
  pos: { x: number; y: number; z: number };
  bank: number;
  mode: Mode;
  trick: { kind: 'roll' | 'loop'; dir: number; time: number; duration: number } | null;
}

export class Tape {
  overflow = false;

  constructor(private readonly rows: number[] = [], private last = TAPE_STEP) {}

  get count() {
    return this.rows.length / STRIDE;
  }

  get duration() {
    return Math.max(0, (this.count - 2) * TAPE_STEP + this.last);
  }

  add(f: Ridden) {
    if (this.count >= LONGEST) {
      this.overflow = true;
      return;
    }
    const k = f.trick;
    const trick = k ? (k.kind === 'loop' ? 1 : k.dir > 0 ? 2 : 3) : 0;
    this.rows.push(f.pos.x, f.pos.y, f.pos.z, f.bank, Math.max(0, MODES.indexOf(f.mode)) + trick * 8);
  }

  close(f: Ridden, time: number) {
    this.last = clamp(time - (this.count - 1) * TAPE_STEP, 0, TAPE_STEP);
    this.add(f);
  }

  clear() {
    this.rows.length = 0;
    this.overflow = false;
    this.last = TAPE_STEP;
  }

  point(i: number, out: Vector3) {
    const o = clamp(i, 0, this.count - 1) * STRIDE;
    return out.set(this.rows[o], this.rows[o + 1], this.rows[o + 2]);
  }

  mode(i: number) {
    return MODES[this.rows[clamp(i, 0, this.count - 1) * STRIDE + 4] & 7] ?? 'air';
  }

  private trick(i: number) {
    return this.rows[clamp(i, 0, this.count - 1) * STRIDE + 4] >> 3;
  }

  private bank(i: number) {
    return this.rows[clamp(i, 0, this.count - 1) * STRIDE + 3];
  }

  sample(time: number) {
    const last = this.count - 2;
    if (time < last * TAPE_STEP) return Math.max(0, time / TAPE_STEP);
    return last + (this.last ? clamp((time - last * TAPE_STEP) / this.last, 0, 1) : 1);
  }

  read(time: number, pose: Pose, vel: Vector3, u = this.sample(time)) {
    const i = Math.min(Math.floor(u), this.count - 2);
    const step = i === this.count - 2 ? this.last : TAPE_STEP;
    const f = u - i;
    const a = this.point(i - 1, p0);
    const b = this.point(i, p1);
    const c = this.point(i + 1, p2);
    const d = this.point(i + 2, p3);
    for (const k of AXES) {
      const m0 = (c[k] - a[k]) * step / (TAPE_STEP + step);
      const m1 = (d[k] - b[k]) / 2;
      const q = 2 * b[k] - 2 * c[k] + m0 + m1;
      const r = -3 * b[k] + 3 * c[k] - 2 * m0 - m1;
      pose.pos[k] = ((q * f + r) * f + m0) * f + b[k];
      vel[k] = ((3 * q * f + 2 * r) * f + m0) / (step || TAPE_STEP);
    }
    const flat = Math.hypot(vel.x, vel.z);
    if (flat > 0.5) pose.heading = Math.atan2(vel.x, -vel.z);
    pose.climb = Math.atan2(vel.y, flat);
    pose.bank = lerp(this.bank(i), this.bank(i + 1), f);
    pose.load = 1;
    pose.spin = pose.flip = 0;
    const kind = this.trick(i);
    if (!kind) return i;
    let first = i;
    while (first > 0 && this.trick(first - 1) === kind) first--;
    const duration = kind === 1 ? TRICKS.loop : TRICKS.roll;
    const w = clamp(((i - first + f) * TAPE_STEP) / duration, 0, 1);
    const turn = w * w * (3 - 2 * w) * Math.PI * 2;
    if (kind === 1) pose.flip = turn;
    else pose.spin = kind === 2 ? turn : -turn;
    return i;
  }

  encode() {
    if (this.overflow) throw new Error('incomplete tape');
    const out: number[] = [];
    const put = (v: number) => {
      let n = v < 0 ? -v * 2 - 1 : v * 2;
      while (n > 127) {
        out.push((n & 127) | 128);
        n = Math.floor(n / 128);
      }
      out.push(n);
    };
    put(this.count);
    const before = [0, 0, 0];
    const rate = [0, 0, 0];
    let bank = 0;
    for (let i = 0; i < this.count; i++) {
      const o = i * STRIDE;
      for (let k = 0; k < 3; k++) {
        const q = Math.round(this.rows[o + k] * GRAIN);
        const v = q - before[k];
        put(v - rate[k]);
        rate[k] = v;
        before[k] = q;
      }
      const b = Math.round(clamp(this.rows[o + 3], -2, 2) * 60);
      put(b - bank);
      bank = b;
      put(this.rows[o + 4]);
    }
    put(Math.round(this.last * 1000));
    return new Uint8Array(out);
  }

  static decode(data: Uint8Array) {
    let at = 0;
    const get = () => {
      let n = 0;
      let scale = 1;
      for (;;) {
        if (scale > 2 ** 28 || at >= data.length) throw new Error('short tape');
        const b = data[at++];
        n += (b & 127) * scale;
        if (b < 128) break;
        scale *= 128;
      }
      return n % 2 ? -(n + 1) / 2 : n / 2;
    };
    const count = get();
    if (count < 2 || count > LONGEST) throw new Error('bad tape');
    const rows: number[] = [];
    const now = [0, 0, 0];
    const rate = [0, 0, 0];
    let bank = 0;
    for (let i = 0; i < count; i++) {
      for (let k = 0; k < 3; k++) {
        rate[k] += get();
        now[k] += rate[k];
        if (Math.abs(now[k]) > 8192 * GRAIN) throw new Error('bad position');
        rows.push(now[k] / GRAIN);
      }
      bank += get();
      const flags = get();
      if (Math.abs(bank) > 120 || flags < 0 || flags > 28 || (flags & 7) >= MODES.length) throw new Error('bad pose');
      rows.push(bank / 60, flags);
    }
    const last = at < data.length ? get() / 1000 : TAPE_STEP;
    if (last < 0 || last > TAPE_STEP || at !== data.length) throw new Error('bad duration');
    return new Tape(rows, last);
  }
}

const p0 = new Vector3();
const p1 = new Vector3();
const p2 = new Vector3();
const p3 = new Vector3();
