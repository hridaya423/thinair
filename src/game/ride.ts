import type { Vector3 } from 'three';
import { clamp, damp, lerp, saturate, smoothstep, wrapAngle } from '../core/math';
import { Flight, type Controls, type RideEvent } from '../rider/flight';
import { BUS, hurdleAhead } from '../world/hurdles';
import { half } from '../world/track';
import { barrier, Contact } from '../world/course/contacts';
import { type Course, FINISH, START } from './course';
import type { Pose } from '../rider/pose';
import type { Launch } from './gate';

export interface LampField {
  forNear(x: number, z: number, radius: number, visit: (i: number, d: number) => void): void;
  light(i: number, at: number): boolean;
  isLit(i: number): boolean;
  readonly seeds: { x: number; y: number; z: number }[];
}

export const CHAIR = 't02';
export const BELL = 't05';

export interface Landmark {
  id: string;
  x: number;
  y: number;
  z: number;
  reach: number;
}

export type Cue =
  | { type: 'ride'; event: RideEvent }
  | { type: 'wake'; x: number; y: number; z: number; order: number }
  | { type: 'call'; radius: number; light: number; x: number; y: number; z: number }
  | { type: 'full' }
  | { type: 'empty' }
  | { type: 'trick'; kind: string; gain: number }
  | { type: 'near'; label: string; gap: number; side: -1 | 0 | 1 }
  | { type: 'clip' | 'burst'; id: number; vx: number; vz: number }
  | { type: 'bell'; vx: number; vz: number; x: number; y: number; z: number }
  | { type: 'landmark'; mark: Landmark }
  | { type: 'respawn' }
  | { type: 'launch'; grade: Launch }
  | { type: 'pass' | 'lost'; bib: number; x: number; y: number; z: number }
  | { type: 'caught' }
  | { type: 'leap' }
  | { type: 'doors' }
  | { type: 'flock' }
  | { type: 'count'; n: 3 | 2 | 1 | 0 };

export const ROOF = START + 7;
const LAUNCH: Record<Launch, { speed: number; burn: number }> = { perfect: { speed: 16, burn: 1 }, good: { speed: 12, burn: 0.45 }, plain: { speed: 9, burn: 0 } };
export const BURN = { seconds: 2.1, push: 12, fade: 0.35, gain: 1.6 };
const FILL = { thin: 0.17, snow: 0.02, wall: 0.2, cable: 0.2, tube: 0.12, near: 0.075, leap: 0.2, soft: 0.07, carve: 0.08, full: 0.11, pass: 0.2, bell: 0.35 };
const SOFT = 5;
const CLOSE = 5;
export const CALL_MIN = 0.25;
export const CALL_SPEED = 150;
const RESPAWN = { after: 0.9, speed: 18, high: 1.6 };
const FREE = { seconds: 2.5, path: 64, step: 0.7, low: 0.5, high: 5.4, body: 0.75, edge: 1.9, lanes: [0, -1.7, 1.7, -3.2, 3.2, -4.6, 4.6, -6.6, 6.6, -8.4, 8.4], next: 4, tries: 12, look: 11, grip: 5, steer: 0.2 };
const DRAFT = 2.2;
const GUIDE = { grip: 0.9, ahead: 0.4, bend: 0.15, centre: 0.14, peel: 0.4, touch: 0.5, out: 7, high: 16, slow: 3, full: 10, mercy: 0.15 };
const CHOICE = { steer: 0.15, see: 1.6, sure: 0.7, pull: 0.34, lead: 3, wake: 12, fade: 1.1 };
const LOST = { out: 10, high: 9, slack: 0.5, ahead: 45, grip: 1.6, patience: 2 };
const WIDE = { from: 10, full: 50, grip: 1.1 };
const MISSED = { by: 10, back: 60 };
const LEAP = { from: 9, past: 5, clean: 0.92 };
const HALF_FULL = 0.5;
const SLOWEST = 16;
const STUCK = { step: 3, patience: 2.4, after: 4, pinned: 0.12 };

const met = new Contact();

function nearest(lanes: number[], across: number) {
  let best = lanes[0];
  for (const lane of lanes) if (Math.abs(lane - across) < Math.abs(best - across)) best = lane;
  return best;
}

export class Ride {
  s = 0;
  across = 0;
  light = 0;
  calls = 0;
  crashes = 0;
  rescues = 0;
  time = 0;
  topSpeed = 0;
  close = 0;
  draft = 0;
  burning = 0;
  pops = 0;
  readonly found = new Set<string>();
  readonly tricks = new Set<string>();
  readonly cues: Cue[] = [];
  private wakeTimer = 0;
  private wakeOrder = 0;
  private wakeGap = 0;
  private wasFull = false;
  private leap: 'ahead' | 'over' | 'done' = 'ahead';
  private runUp = 0;
  private stuck = 0;
  private furthest = 0;
  private intent = 0;
  private readonly aim = { at: 0, grip: 0 };
  private furthestOut = 0;
  private astray = 0;
  private readonly free = { lane: 0, until: 0 };
  private readonly home = { x: 0, z: 0, y: 0, s: 0 };

  constructor(
    readonly flight: Flight,
    readonly course: Course,
    private readonly lamps: LampField,
    private readonly landmarks: Landmark[],
  ) {}

  start(s: number, speed: number) {
    const p = this.course.at(s);
    this.flight.reset(p.x, p.z, this.course.heading(s), speed);
    this.clear(s);
  }

  private clear(s: number) {
    this.s = s;
    this.light = this.calls = this.crashes = this.rescues = this.time = this.topSpeed = this.close = this.draft = this.burning = 0;
    this.furthest = s;
    this.wakeTimer = this.wakeOrder = this.wakeGap = this.stuck = this.astray = this.furthestOut = this.pops = this.free.until = this.intent = this.runUp = 0;
    this.wasFull = false;
    this.leap = s > BUS.s ? 'done' : 'ahead';
    this.found.clear();
    this.cues.length = 0;
  }

  resume(time: number, { pos, heading }: Pose, velocity: Vector3, near: number, airborne?: boolean) {
    const speed = Math.max(velocity.length(), SLOWEST);
    const { s } = this.course.project(pos.x, pos.z, near);
    this.clear(s);
    const { field } = this.flight;
    this.flight.reset(pos.x, pos.z, heading, speed, Math.max(0, pos.y - field.height(pos.x, pos.z)), airborne);
    if (this.flight.mode === 'air') {
      const { vel } = this.flight;
      if (velocity.lengthSq()) vel.copy(velocity).setLength(speed);
      else vel.set(Math.sin(heading) * speed, 0, -Math.cos(heading) * speed);
      this.flight.climb = Math.atan2(vel.y, Math.hypot(vel.x, vel.z));
    }
    this.time = time;
    this.light = HALF_FULL;
  }

  get reach() {
    return 11 + 19 * this.light;
  }

  step(dt: number, controls: Controls, now: number) {
    const f = this.flight;
    this.time += dt;
    f.push = this.draft * DRAFT + (this.burning > 0 ? BURN.push * Math.min(1, this.burning / BURN.fade) : 0);
    this.burning = Math.max(0, this.burning - dt);
    if (this.s < ROOF) f.charge = 0;
    f.step(dt, controls);
    this.steady(dt, controls.steer);
    this.topSpeed = Math.max(this.topSpeed, f.speed);
    this.drain();
    if (f.mode === 'crash') {
      if (f.modeTime > RESPAWN.after) this.respawn();
      return;
    }
    if (this.s > this.furthest + STUCK.step || (f.mode === 'snow' && controls.pitch < -0.5) || this.time < STUCK.after) {
      this.furthest = this.s;
      this.stuck = 0;
    } else this.stuck += dt;
    if (this.s > FINISH + MISSED.by || this.stuck > STUCK.patience || this.astray > LOST.patience || f.pinned > STUCK.pinned) return this.respawn();
    this.gather(dt);
    this.cross();
    this.wakeGap += dt;
    this.wakeTimer -= dt;
    if (this.wakeTimer <= 0) {
      this.wakeTimer = 0.034;
      this.wake(now);
    }
  }

  private choose(s: number, across: number, steer: number, dt: number) {
    const chosen = Math.abs(steer) > CHOICE.steer;
    this.intent = damp(this.intent, chosen ? 1 : 0, chosen ? CHOICE.wake : CHOICE.fade, dt);
    const { speed } = this.flight;
    const next = hurdleAhead(s, speed * CHOICE.see);
    this.aim.grip = next ? this.intent * (1 - smoothstep(speed * CHOICE.sure, speed * CHOICE.see, next.s - s)) : 0;
    this.aim.at = next ? nearest(next.lanes, across + steer * CHOICE.lead) : 0;
  }

  private steady(dt: number, steer: number) {
    const f = this.flight;
    const { s, across } = this.course.project(f.pos.x, f.pos.z, this.s);
    this.s = s;
    this.across = across;
    f.guide.course = this.course.heading(s);
    const w = half(s);
    const out = Math.abs(across) - w;
    if (Math.abs(steer) > FREE.steer) this.free.until = 0;
    const low = f.altitude < LOST.high && f.field.roof(f.pos.x, f.pos.z) < f.ground + 1;
    this.astray = out > LOST.out && low && out > this.furthestOut - LOST.slack ? this.astray + dt : 0;
    this.furthestOut = out > LOST.out ? Math.max(out, this.furthestOut) : 0;
    if (this.time < this.free.until) {
      const aim = this.beside(s + FREE.look, this.free.lane);
      f.guide.firm = true;
      f.guide.heading = Math.atan2(aim.x - f.pos.x, -(aim.z - f.pos.z));
      f.guide.grip = FREE.grip;
      return;
    }
    f.guide.firm = out > (low ? GUIDE.out : WIDE.from);
    if (f.guide.firm) {
      const aim = this.course.at(s + LOST.ahead, this.home);
      f.guide.heading = Math.atan2(aim.x - f.pos.x, -(aim.z - f.pos.z));
      f.guide.grip = low ? LOST.grip : WIDE.grip * smoothstep(WIDE.from, WIDE.full, out);
      return;
    }
    const near = s + f.speed * GUIDE.bend;
    f.guide.bend = wrapAngle(this.course.heading(near + 8) - this.course.heading(near - 8)) / 16;
    this.choose(s, across, steer, dt);
    const { at, grip } = this.aim;
    const pull = f.mode === 'snow' && f.sideSign !== 0 && f.sideGap < GUIDE.touch ? GUIDE.peel : lerp(GUIDE.centre, CHOICE.pull, grip);
    f.guide.heading = this.course.heading(s + f.speed * GUIDE.ahead) - clamp((across - at * grip) / w, -1, 1) * pull;
    f.guide.grip = GUIDE.grip * (1 + GUIDE.mercy * Math.min(this.crashes, 3)) * (1 - smoothstep(w, w + GUIDE.out, Math.abs(across))) * (1 - smoothstep(GUIDE.high, GUIDE.high * 2, f.altitude)) * smoothstep(GUIDE.slow, GUIDE.full, f.speed);
  }

  private gather(dt: number) {
    const f = this.flight;
    const pace = saturate((f.speed - 9) / 24);
    if (f.gap < CLOSE) this.close += dt;
    let gain = f.thin * FILL.thin;
    if (f.mode === 'snow') gain += (FILL.snow + Math.abs(f.slip) * FILL.snow * 2) * pace;
    if (f.mode === 'wall') gain += FILL.wall;
    if (f.mode === 'cable') gain += FILL.cable;
    if (f.tube) gain += FILL.tube;
    this.fill(gain * dt);
  }

  private cross() {
    const { mode, pos, speed, field } = this.flight;
    if (this.leap === 'done' || this.s < BUS.s - LEAP.from) return;
    if (this.s < BUS.s - BUS.deep) this.runUp = Math.max(this.runUp, speed);
    if (this.leap === 'ahead' && mode === 'air' && field.roof(pos.x, pos.z) > field.height(pos.x, pos.z) + BUS.height / 2) this.leap = 'over';
    if (this.s < BUS.s + LEAP.past) return;
    const clean = this.leap === 'over' && speed > this.runUp * LEAP.clean;
    this.leap = 'done';
    if (!clean) return;
    this.fill(FILL.leap);
    this.cues.push({ type: 'leap' });
  }

  private fill(amount: number) {
    this.light = clamp(this.light + amount, 0, 1);
    if (this.light >= 1 && !this.wasFull) {
      this.wasFull = true;
      this.cues.push({ type: 'full' });
    } else if (this.light < 0.9) this.wasFull = false;
  }

  drain() {
    const { events } = this.flight;
    for (const e of events) this.react(e);
    events.length = 0;
  }

  private react(e: RideEvent) {
    if (e.type !== 'near') this.cues.push({ type: 'ride', event: e });
    const { pos, vel } = this.flight;
    switch (e.type) {
      case 'near':
        this.fill(FILL.near * (1.3 - e.value * 0.5));
        this.cues.push({ type: 'near', label: e.label, gap: e.value, side: e.side });
        break;
      case 'clip':
      case 'burst':
        this.cues.push({ type: e.type, id: Number(e.label), vx: vel.x, vz: vel.z });
        break;
      case 'bell':
        this.fill(FILL.bell);
        this.cues.push({ type: 'bell', vx: vel.x, vz: vel.z, x: pos.x, y: pos.y, z: pos.z });
        break;
      case 'carve':
        this.fill(FILL.carve * e.value);
        break;
      case 'pop':
        this.pops++;
        break;
      case 'wallOn':
        this.fill(0.07);
        break;
      case 'cableOn':
        this.fill(0.08);
        break;
      case 'trickDone':
        {
          const before = this.light;
          this.fill(0.09 + 0.05 * (1 - smoothstep(4, 30, e.value)));
          this.tricks.add(e.label);
          this.cues.push({ type: 'trick', kind: e.label, gain: this.light - before });
        }
        break;
      case 'touch':
      case 'land':
        if (e.label === 'roof') {
          this.fill(FILL.full);
        } else if (e.value < SOFT && this.flight.speed > 18) {
          this.fill(FILL.soft);
        }
        break;
      case 'heavy':
        this.fill(-0.15);
        break;
      case 'crash':
        this.crashes++;
        this.light = this.burning = 0;
        break;
    }
  }

  launch(grade: Launch) {
    const { speed, burn } = LAUNCH[grade];
    const { vel } = this.flight;
    vel.setLength(Math.max(vel.length(), speed));
    this.burning = Math.max(this.burning, burn);
    this.cues.push({ type: 'launch', grade });
  }

  swallow() {
    this.cues.push({ type: 'caught' });
    this.crashes++;
    this.respawn();
  }

  beside(s: number, lane: number) {
    const at = this.course.at(s, this.home);
    const heading = this.course.heading(s);
    at.x += Math.cos(heading) * lane;
    at.z += Math.sin(heading) * lane;
    return at;
  }

  private open(from: number, lane: number) {
    const { field, obstacles: { contacts } } = this.flight;
    for (let d = 0; d < FREE.path && from + d < FINISH; d += FREE.step) {
      const { x, z } = this.beside(from + d, lane);
      const y = field.height(x, z);
      if (Math.abs(lane) > half(from + d) - FREE.edge || contacts?.capsule(x, y + FREE.low + FREE.body, z, x, y + FREE.high, z, FREE.body, met, barrier)) return d;
    }
    return FREE.path;
  }

  clearing(s: number) {
    const best = { s, lane: 0, path: -1 };
    for (let i = 0; i < FREE.tries; i++) {
      const from = Math.min(s + i * FREE.next, FINISH - MISSED.back);
      for (const lane of FREE.lanes) {
        const path = this.open(from, lane);
        if (path > best.path) Object.assign(best, { s: from, lane, path });
        if (path >= FREE.path) return best;
      }
    }
    return best;
  }

  private respawn() {
    this.rescues++;
    const { s, lane } = this.clearing(this.s + 5);
    const p = this.beside(s, lane);
    this.flight.reset(p.x, p.z, this.course.heading(s), RESPAWN.speed, RESPAWN.high);
    this.free.lane = lane;
    this.free.until = this.time + FREE.seconds;
    this.s = this.furthest = s;
    this.stuck = this.astray = this.furthestOut = 0;
    this.light = 0.12;
    this.cues.push({ type: 'respawn' });
  }

  private wake(now: number) {
    const { pos } = this.flight;
    const reach = this.reach;
    const lamps = this.lamps;
    lamps.forNear(pos.x, pos.z, reach, (i, d) => {
      if (lamps.isLit(i)) return;
      const p = lamps.seeds[i];
      const full = Math.hypot(d, p.y - pos.y - 1.5);
      if (full > reach) return;
      if (!lamps.light(i, now + full * 0.006 + 0.02)) return;
      this.fill(0.0011);
      if (this.wakeGap < 0.075) return;
      this.wakeOrder = this.wakeGap > 1.4 ? 0 : this.wakeOrder + 1;
      this.wakeGap = 0;
      this.cues.push({ type: 'wake', x: p.x, y: p.y, z: p.z, order: this.wakeOrder });
    });
    for (const m of this.landmarks) {
      if (this.found.has(m.id)) continue;
      if (Math.hypot(m.x - pos.x, m.y - pos.y - 1.5, m.z - pos.z) < reach + m.reach) this.discover(m);
    }
  }

  pass() {
    this.fill(FILL.pass);
  }

  private discover(m: Landmark) {
    this.found.add(m.id);
    this.fill(0.12);
    this.cues.push({ type: 'landmark', mark: m });
  }

  get callRadius() {
    return 65 + 145 * this.light;
  }

  call(now: number, forced = 0) {
    if (this.flight.mode === 'crash') return false;
    if (!forced && this.light < CALL_MIN) {
      this.cues.push({ type: 'empty' });
      return false;
    }
    const { pos } = this.flight;
    const radius = forced || this.callRadius;
    const lamps = this.lamps;
    lamps.forNear(pos.x, pos.z, radius, (i, d) => {
      const p = lamps.seeds[i];
      const full = Math.hypot(d, p.y - pos.y);
      if (full < radius) lamps.light(i, now + full / CALL_SPEED);
    });
    for (const m of this.landmarks) {
      if (!this.found.has(m.id) && Math.hypot(m.x - pos.x, m.y - pos.y, m.z - pos.z) < radius) this.discover(m);
    }
    this.calls++;
    this.burning = BURN.seconds * this.light ** BURN.gain;
    this.cues.push({ type: 'call', radius, light: this.light, x: pos.x, y: pos.y, z: pos.z });
    this.light = 0;
    return true;
  }
}
