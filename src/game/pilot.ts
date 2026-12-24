import { clamp, damp, lerp, mulberry, noise1, saturate, wrapAngle } from '../core/math';
import { type Controls, type Flight, GRIP } from '../rider/flight';
import { hurdleAhead, HURDLES, LOG } from '../world/hurdles';
import { half, LIPS } from '../world/track';
import { Apex } from './apex';
import type { Course } from './course';

export interface Habits {
  bold: number;
  drift: number;
  seed: number;
  height: number;
  burn: number;
  line: number;
  grip: number;
  most: number;
}

const UNDER = 0.7;
const CALM: Habits = { bold: 0.5, drift: 0.2, seed: 2, height: 1.6, burn: 0.55, line: 0.7, grip: 0.83, most: Infinity };
const known = new WeakMap<Course, Map<string, Apex>>();

function apex(course: Course, { line, grip, seed }: Habits) {
  const lanes = HURDLES.map((h, i) => {
    const draw = mulberry(seed * 31 + i)();
    return h.lanes[h.sure === 1 || draw < 0.5 ? 0 : 1 + Math.floor((draw - 0.5) * 2 * (h.sure - 1))];
  });
  const key = [line, grip, lanes].join();
  let all = known.get(course);
  if (!all) known.set(course, (all = new Map()));
  let made = all.get(key);
  if (!made) all.set(key, (made = new Apex(course, lanes, grip * GRIP.snow, line)));
  return made;
}

export class Pilot {
  readonly controls: Controls = { steer: 0, pitch: 0, hold: false, pressed: false, released: false };
  calling = false;
  private readonly habits: Habits;
  private readonly line: Apex;
  private clock = 0;
  private lag = 0;

  constructor(private readonly course: Course, habits: Partial<Habits> = {}) {
    this.habits = { ...CALM, ...habits };
    this.line = apex(course, this.habits);
  }

  update(f: Flight, s: number, dt: number, light = 0) {
    const { bold, drift, seed, height, burn, most } = this.habits;
    const c = this.controls;
    this.clock += dt;
    c.pressed = c.released = this.calling = false;
    const look = clamp(f.speed * lerp(0.75, 0.5, bold), 10, 34);
    const next = hurdleAhead(s, f.speed * 1.4);
    const w = half(s + look);
    const wander = next ? 0 : noise1(s / 45, seed) * drift * (w - 2);
    const aim = this.course.at(s + look, target);
    const h = this.course.heading(s + look);
    const aside = clamp(this.line.at(s + look) + wander, -w + 1.3, w - 1.3);
    const course = f.speed > 4 ? Math.atan2(f.vel.x, -f.vel.z) : f.heading;
    let error = wrapAngle(Math.atan2(aim.x + Math.cos(h) * aside - f.pos.x, -(aim.z + Math.sin(h) * aside - f.pos.z)) - course);
    if (f.sideGap < 1.6 && !f.tube) error -= f.sideSign * 0.2 * (1 - f.sideGap / 1.6) ** 2;
    this.lag = damp(this.lag, error, lerp(9, 24, bold), dt);
    c.steer = clamp((this.lag * 2 * f.speed) / look * lerp(0.9, 1.15, bold) * Math.max(f.speed / 20, 1), -1, 1);
    const fast = f.speed / Math.min(most, this.line.speed(s + f.speed * 0.25), this.line.speed(s + f.speed * 0.8));
    const calm = Math.abs(c.steer) < 0.45 && fast < 1;
    const lip = LIPS.find((l) => s < l.s && s > l.s - 24);
    if (f.mode === 'air') {
      const want = next === LOG ? UNDER : height * (1 + 0.6 * noise1(s / 60, seed + 9));
      const over = f.altitude - want;
      const soon = over + f.vel.y * 0.35 - (this.course.at(s + f.speed * 0.35, target).y - this.course.at(s, spare).y);
      c.pitch = clamp(soon * 0.2, -1, calm ? 1 : 0.35);
      if (fast > 1.12) c.pitch = Math.min(c.pitch, -0.7);
      c.hold = false;
    } else {
      const press = lip && lip.s - s < f.speed * 0.5;
      const due = lip && lip.s - s < Math.max(f.speed * 0.03, 0.8);
      c.hold = !!press && !due;
      c.released = !!due && f.charge > 0.05;
      c.pitch = fast > 1.15 && !lip && f.speed > 17 ? -1 : calm ? 1 : 0;
      if (!lip && calm && f.speed > 17 && f.modeTime > 1.1 && noise1(s / 25, seed + 4) > 0.25) c.pitch = -1;
    }
    if (f.mode === 'wall') c.pitch = -0.3;
    this.calling = light > burn && fast < 0.85 && this.line.speed(s + f.speed * 1.8) > f.speed * 1.12 && saturate(f.speed / 20) === 1;
    return c;
  }
}

const target = { x: 0, z: 0, y: 0, s: 0 };
const spare = { x: 0, z: 0, y: 0, s: 0 };
