import { Vector3 } from 'three';
import { Impact } from '../world/course/impact';
import { clamp, damp, DEG, lerp, saturate, smoothstep, Spring, wrapAngle } from '../core/math';
import type { Heightfield } from '../world/heightfield';
import type { Cable, Obstacles, Post, Tube, WallHit } from '../world/obstacles';
import { RISE, SAIL } from './sail';

export const TRICKS = { roll: 0.86, loop: 1.12 } as const;

export type Mode = 'wait' | 'snow' | 'air' | 'wall' | 'cable' | 'crash';

export interface Controls {
  steer: number;
  pitch: number;
  hold: boolean;
  pressed: boolean;
  released: boolean;
}

type RideEventType =
  | 'takeoff' | 'pop' | 'touch' | 'land' | 'heavy' | 'trick' | 'trickDone' | 'wallOn' | 'wallOff'
  | 'cableOn' | 'cableOff' | 'carve' | 'near' | 'clip' | 'burst' | 'bell' | 'brush' | 'rub' | 'glance' | 'crash';

export interface RideEvent {
  type: RideEventType;
  value: number;
  label: string;
  side: -1 | 0 | 1;
}

const G = 9.81;
const CONTACT = 0.9;
const VTRIM = 22;
const HOME = { sink: 0, fall: 0.3, low: 6, high: 40, steepest: -0.95, load: 0.12 };
const STALL = { from: 10, full: 17, drop: -0.6 };
const STORM = { from: 38, full: 52, drag: 1.1 };
export const THIN = { reach: 5, thrust: 5.4, from: 12, full: 26 };
const DRAG = { air: 0.0027, tuck: 0.0003, skim: 0.4, snow: 0.002, crouch: 0.001, rub: 0.05 };
const GRACE = { lip: 0.13, landing: 0.3 };
const ASSIST = 0.35;
export const GRIP = { snow: 2.05, tuck: 1.05, air: 1.95, dive: 1.1, over: 1.25, bite: 7, most: 0.6, scrub: 2.8, edge: 0.3, settle: 5.5, light: 0.35, heavy: 1.35 };
const HIT = { slam: 19, cost: 0.03, most: 0.5 };
const TRICK = { high: 3, hard: 0.6 };
const HURT = { crash: 36, trunk: 0.62, round: 0.75, bale: 0.7, keep: 0.72 };
const HARD = { from: 13, heavy: 15, full: 18, loss: 0.2 };
const LEDGE = { steep: 0.6, keep: 0.7 };
const PILE = 0.5;
const TALL = 1.7;
const DUCK = { room: 1.9, reach: 0.6 };
const SCRAPE = { apart: 0.2, drag: 0.7, slow: 12, fast: 26, climb: 16, scrub: 0.08 };
const CARVE = { lean: 0.2, full: 0.62, soft: 0.003, sharp: 0.012, fill: 1.5, least: 0.25, push: 11, seconds: 0.42 };
const SKATE = { from: 10, full: 21, push: 3 };
const REST = { input: 0.05, from: 2.5, full: 7, drag: 0.006 };
const MOUTH = { reach: 10, open: 0.72, flare: 0.46, over: 2, crown: 2.5 };
const ARCH = [[-8, -0.2], [-7.75, 2], [-7.1, 4.8], [-5.9, 7.7], [-4.1, 9.55], [-2.1, 10.35], [0, 10.55], [2.4, 10.4], [4.5, 9.7], [6.1, 8.6], [7.2, 7.55], [8, 6.75]];
const BLUNT = { into: 0.5, along: 0.8 };
const VAULT = { clear: 0.2, lift: 13, drop: 30, up: 2.5 };
const EDGE = 0.6;
const STEP = 1.4;
const TOUCH = 0.05;
const TIP = { out: Math.sin(SAIL.arc) * SAIL.radius, up: Math.cos(SAIL.arc) * SAIL.radius + RISE, back: 0.44, size: 0.13 };
const FALL = { back: 3.2, up: 1.4 };
const ASIDE = 35 * DEG;
const BRUSH = { near: 1.3, clear: 2.4 };

const n = new Vector3();
const t = new Vector3();
const p = new Vector3();

export class Flight {
  readonly impact = new Impact();
  readonly pos = new Vector3();
  readonly vel = new Vector3();
  readonly normal = new Vector3(0, 1, 0);
  readonly blow = new Vector3();
  mode: Mode = 'wait';
  heading = 0;
  speed = 0;
  climb = 0;
  load = 1;
  altitude = 0;
  ground = 0;
  charge = 0;
  slip = 0;
  airTime = 0;
  modeTime = 0;
  private late = 0;
  private scraping = 0;
  private piling = 0;
  private vaulting = 0;
  private rise = 0;
  pinned = 0;
  private readonly pushed = { x: 0, z: 0 };
  braking = false;
  private rest = 0;
  push = 0;
  readonly guide = { heading: 0, grip: 0, bend: 0, firm: false, course: 0 };
  edge = 0;
  private kick = 0;
  private fall = 0;
  gap = 99;
  trick: { kind: 'roll' | 'loop'; dir: number; time: number; duration: number } | null = null;
  readonly events: RideEvent[] = [];
  readonly wall: WallHit = { distance: 99, nx: 0, nz: 0, tx: 0, tz: 0, top: 0, base: 0, owner: 0 };
  sideGap = 99;
  sideSign = 0;
  wingRoom = 0;
  tube: Tube | null = null;
  cable: Cable | null = null;
  cableS = 0;
  private cableDir = 1;
  private readonly cableHit = { cable: null as Cable | null, s: 0, distance: 0 };
  private cableCooldown = 0;
  private wallCooldown = 0;
  private brushCooldown = 0;
  private grazing = 99;
  private readonly bankSpring = new Spring(130, 19.5);
  private readonly passing = new Map<object, number>();

  constructor(readonly field: Heightfield, readonly obstacles: Obstacles) {}

  get bank() {
    return this.bankSpring.value;
  }

  reset(x: number, z: number, heading: number, speed: number, lift = 0, airborne = lift > 0.5) {
    this.impact.reset();
    this.pos.set(x, this.field.height(x, z) + lift, z);
    this.heading = this.guide.course = heading;
    this.speed = speed;
    this.tube = null;
    this.ground = this.surface(x, this.pos.y, z);
    this.altitude = this.pos.y - this.ground;
    this.sideSign = 0;
    this.wingRoom = 0;
    this.normalAt(x, this.pos.y, z, this.normal);
    this.vel.set(Math.sin(heading), 0, -Math.cos(heading)).multiplyScalar(speed);
    this.vel.addScaledVector(this.normal, -this.vel.dot(this.normal));
    this.climb = 0;
    this.load = 1;
    this.charge = this.push = this.late = this.slip = this.guide.grip = this.guide.bend = this.edge = this.kick = this.rise = this.vaulting = this.pinned = this.scraping = this.piling = this.rest = 0;
    this.gap = this.sideGap = this.grazing = 99;
    this.airTime = 0;
    this.trick = null;
    this.cable = null;
    this.bankSpring.reset();
    this.events.length = 0;
    this.passing.clear();
    this.cableCooldown = this.wallCooldown = this.brushCooldown = 0;
    this.setMode(airborne ? 'air' : 'snow');
  }

  surface(x: number, y: number, z: number) {
    const floor = this.field.top(x, z, y + STEP);
    if (this.tube) return floor;
    const roof = this.arch(x, z);
    return roof <= y + STEP ? Math.max(floor, roof) : floor;
  }

  private arch(x: number, z: number) {
    for (const k of this.obstacles.tubes) {
      const along = (x - k.x) * k.dx + (z - k.z) * k.dz;
      if (along < 0 || along > k.length) continue;
      const side = (x - k.x) * -k.dz + (z - k.z) * k.dx;
      if (Math.abs(side) > 8) continue;
      let i = 1;
      while (side > ARCH[i][0]) i++;
      const a = ARCH[i - 1], b = ARCH[i];
      return k.y0 + k.slope * along + lerp(a[1], b[1], (side - a[0]) / (b[0] - a[0]));
    }
    return -Infinity;
  }

  step(dt: number, c: Controls) {
    this.impact.begin(this);
    this.modeTime += dt;
    this.rest = c.hold || Math.abs(c.steer) > REST.input || Math.abs(c.pitch) > REST.input ? 0 : this.rest + dt;
    this.cableCooldown -= dt;
    this.wallCooldown -= dt;
    this.brushCooldown -= dt;
    this.scraping -= dt;
    this.piling -= dt;
    this.vaulting -= dt;
    this.pinned = Math.max(0, this.pinned - dt * 0.3);
    if (this.rise) {
      const up = clamp(this.rise, -VAULT.drop * dt, VAULT.lift * dt);
      this.pos.y += up;
      this.rise -= up;
    }
    if (this.mode === 'wait' || this.mode === 'crash') {
      if (this.mode === 'crash') {
        this.tumble(dt);
        this.impact.resolve(this, dt, HIT.slam);
      }
      return;
    }
    const { x, z } = this.pos;
    this.follow(dt, c.steer);
    if (this.kick > 0) {
      this.kick -= dt;
      this.push += CARVE.push;
    }
    this.late = this.mode === 'air' ? this.late - dt : this.charge > 0.05 ? GRACE.lip : 0;
    if (this.mode === 'air' && this.late > 0 && c.released) {
      this.pop();
      c.released = false;
    }
    this.charge = c.hold && this.mode !== 'air' ? Math.min(1, this.charge + dt * 2.7) : this.late > 0 ? this.charge : damp(this.charge, 0, 9, dt);
    if (this.mode === 'air') this.fly(dt, c);
    else if (this.mode === 'snow') this.ski(dt, c);
    else if (this.mode === 'wall') this.rideWall(dt, c);
    else if (this.mode === 'cable') this.grind(dt, c);
    if (this.trick) this.turnTrick(dt);
    this.collide(dt, c, x, z);
    const struck = this.impact.resolve(this, dt, HIT.slam);
    if (struck) this.crash(struck, this.impact.spot);
    this.carve(dt);
    this.speed = this.vel.length();
    this.ground = this.surface(this.pos.x, this.pos.y, this.pos.z);
    this.altitude = this.pos.y - this.ground;
    if (this.altitude < -STEP && !this.tube) this.pinned = 1;
    this.gap = this.mode === 'air' ? Math.min(this.altitude, this.sideGap) : this.sideGap;
    this.graze();
  }

  get rubbing() {
    return this.scraping > 0;
  }

  get thin() {
    if (this.rubbing) return 0;
    return (1 - saturate(this.gap / THIN.reach)) ** 2 * smoothstep(THIN.from, THIN.full, this.speed);
  }

  face() {
    const { vel, guide: { course } } = this;
    const off = wrapAngle(Math.atan2(vel.x, -vel.z) - course);
    this.heading = course + clamp(off, -ASIDE, ASIDE);
    if (Math.abs(off) <= ASIDE) return;
    const x = Math.sin(this.heading), z = -Math.cos(this.heading);
    const ahead = Math.max(0, vel.x * x + vel.z * z);
    vel.x = x * ahead;
    vel.z = z * ahead;
  }

  private follow(dt: number, steer: number) {
    const { heading, grip } = this.guide;
    if (grip <= 0 || this.mode === 'wall' || this.mode === 'cable') return;
    const off = wrapAngle(heading - this.heading);
    this.heading += off * (1 - Math.exp(-grip * (this.guide.firm ? 1 : ASSIST * Math.max(steer * Math.sign(off), 0)) * dt));
  }

  private carve(dt: number) {
    if (this.rubbing || (this.mode !== 'snow' && this.mode !== 'air')) {
      this.edge = 0;
      return;
    }
    const { bend } = this.guide;
    const held = smoothstep(CARVE.lean, CARVE.full, this.bank * Math.sign(bend)) * smoothstep(CARVE.soft, CARVE.sharp, Math.abs(bend)) * smoothstep(12, 22, this.speed);
    if (held > 0.1) {
      this.edge = Math.min(1, this.edge + held * CARVE.fill * dt);
      return;
    }
    if (this.edge > CARVE.least) {
      this.kick = CARVE.seconds * this.edge;
      this.emit('carve', this.edge, '', Math.sign(this.bank));
    }
    this.edge = 0;
  }

  private storm(V: number) {
    return 1 + STORM.drag * smoothstep(STORM.from, STORM.full, V);
  }

  private graze() {
    if (this.tube || this.wall.distance - CONTACT > this.sideGap + 0.01 || this.mode === 'wall') return;
    if (this.sideGap < BRUSH.near) this.grazing = Math.min(this.grazing, this.sideGap);
    else if (this.sideGap > BRUSH.clear && this.grazing < 99) {
      if (this.speed > 15 && this.grazing > TOUCH) this.emit('near', this.grazing, 'wall', this.sideSign);
      this.grazing = 99;
    }
  }

  private setMode(mode: Mode) {
    this.mode = mode;
    this.modeTime = 0;
  }

  private emit(type: RideEventType, value = 0, label = '', side = 0) {
    this.events.push({ type, value, label, side: Math.sign(side) as -1 | 0 | 1 });
  }

  private normalAt(x: number, y: number, z: number, out: Vector3) {
    const e = 0.7;
    const dx = this.surface(x + e, y, z) - this.surface(x - e, y, z);
    const dz = this.surface(x, y, z + e) - this.surface(x, y, z - e);
    return out.set(-clamp(dx, -4, 4), 2 * e, -clamp(dz, -4, 4)).normalize();
  }

  private slopeAhead(time: number) {
    const d = Math.max(5, Math.hypot(this.vel.x, this.vel.z) * time);
    const sx = Math.sin(this.heading);
    const sz = -Math.cos(this.heading);
    const here = this.surface(this.pos.x, this.pos.y, this.pos.z);
    const there = this.surface(this.pos.x + sx * d, this.pos.y + 1, this.pos.z + sz * d);
    return Math.atan2(there - here, d);
  }

  private fly(dt: number, c: Controls) {
    this.airTime += dt;
    let V = Math.max(this.vel.length(), 5);
    let gamma = Math.asin(clamp(this.vel.y / V, -0.999, 0.999));
    const dive = Math.max(c.pitch, 0);
    const limit = this.tube ? 0.75 : Math.atan(lerp(GRIP.air, GRIP.dive, dive));
    const bank = this.bankSpring.step(c.steer * limit, dt);
    const authority = saturate((V / 14) ** 2);
    const rate = Math.tan(bank) * G * authority / Math.max(V, 14);
    this.heading += rate * dt;

    const flare = Math.max(-c.pitch, 0);
    const h = this.pos.y - this.surface(this.pos.x, this.pos.y, this.pos.z);
    let target = clamp(this.slopeAhead(0.6) - lerp(HOME.sink, HOME.fall, smoothstep(HOME.low, HOME.high, h)), HOME.steepest, 0);
    target = lerp(target, -1.12, dive);
    target = lerp(target, 0.66, flare);
    target = lerp(STALL.drop, target, smoothstep(STALL.from, STALL.full, V));
    target -= (1 - Math.cos(bank)) * 0.34;

    const cushion = (1 - smoothstep(0.6, 7.5, h)) * (1 - flare) * (1 - dive * 0.7);
    if (cushion > 0) target = lerp(target, this.slopeAhead(0.45) - 0.05 - dive * 0.1, cushion * 0.92);

    const maxLoad = Math.min(3.6, 1.75 * (V / VTRIM) ** 2);
    const wanted = (V * (target - gamma) * 4.4) / G + Math.cos(gamma);
    const load = clamp(wanted, HOME.load - dive * 1.9, maxLoad);
    this.load = damp(this.load, load, 16, dt);
    gamma += ((this.load - Math.cos(gamma)) * G * dt) / V;

    const skim = 1 - smoothstep(0.8, 6, h);
    const parasite = (DRAG.air - dive * DRAG.tuck) * (1 - skim * DRAG.skim) * this.storm(V) + flare * (V < 17 ? 0.009 : 0.0016);
    const induced = 0.32 * Math.max(0, this.load - 1) ** 2 + 0.5 * Math.abs(Math.sin(bank)) ** 3;
    V += (-G * Math.sin(gamma) - parasite * V * V - induced + this.thin * THIN.thrust + this.push) * dt;
    V = Math.max(V, 6);

    const ch = Math.cos(gamma) * V;
    this.vel.set(Math.sin(this.heading) * ch, Math.sin(gamma) * V, -Math.cos(this.heading) * ch);
    this.climb = gamma;
    this.magnet(dt, c);
    this.pos.addScaledVector(this.vel, dt);
    this.slip = 0;

    if (c.pressed && !this.trick && h > TRICK.high && (Math.abs(c.steer) > TRICK.hard || c.pitch < -TRICK.hard)) this.startTrick(c);

    const ground = this.surface(this.pos.x, this.pos.y, this.pos.z);
    if (this.pos.y <= ground && this.rise <= 0) this.touchDown(ground, c);
  }

  private startTrick(c: Controls) {
    const roll = Math.abs(c.steer) > TRICK.hard;
    const kind = roll ? 'roll' : 'loop';
    this.trick = { kind, dir: roll && c.steer < -0.05 ? -1 : 1, time: 0, duration: TRICKS[kind] };
    if (this.vel.y < 3) this.vel.y += roll ? 1.6 : 3.2;
    this.emit('trick', this.altitude, this.trick.kind);
  }

  private turnTrick(dt: number) {
    const k = this.trick!;
    k.time += dt;
    if (k.time < k.duration) return;
    this.trick = null;
    this.emit('trickDone', this.altitude, k.kind);
  }

  get inverted() {
    if (!this.trick) return false;
    const a = this.trick.time / this.trick.duration;
    return a > 0.24 && a < 0.72;
  }

  private touchDown(ground: number, c: Controls) {
    this.normalAt(this.pos.x, ground + 0.5, this.pos.z, this.normal);
    const roof = this.field.roof(this.pos.x, this.pos.z);
    const clipped = roof > this.field.height(this.pos.x, this.pos.z) && this.normal.y < LEDGE.steep;
    if (clipped) this.normal.set(0, 1, 0);
    const into = -this.vel.dot(this.normal);
    if (into > HURT.crash || (this.inverted && this.airTime > 0.3)) return this.crash('snow');
    this.pos.y = ground;
    this.vel.addScaledVector(this.normal, into);
    this.vel.multiplyScalar((1 - HARD.loss * saturate((into - HARD.from) / (HARD.full - HARD.from))) * (clipped ? LEDGE.keep : 1));
    const heavy = clipped || into > HARD.heavy;
    const type = heavy ? 'heavy' : this.airTime < 0.35 ? 'touch' : 'land';
    if (this.airTime > 0.12) this.emit(type, into, roof > ground - 0.6 ? 'roof' : 'snow');
    if (this.trick) this.trick = null;
    this.setMode('snow');
    if (c.hold) this.charge = GRACE.landing;
  }

  private ski(dt: number, c: Controls) {
    this.normalAt(this.pos.x, this.pos.y + 0.3, this.pos.z, this.normal);
    n.copy(this.normal);
    let V = this.vel.length();
    const lean = this.bankSpring.step(c.steer * 0.98, dt);
    const agility = lerp(2.1, 1.3, saturate((V - 7) / 36));
    const weight = clamp(this.load - Math.abs(lean) * 0.8, GRIP.light, GRIP.heavy);
    const bite = (lerp(GRIP.snow, GRIP.tuck, Math.max(c.pitch, 0)) * weight * G) / Math.max(V, 6);
    this.heading += Math.sin(clamp(lean * 1.35, -1.5, 1.5)) * Math.min(agility, bite * GRIP.over) * dt;
    const course = V > 1 ? Math.atan2(this.vel.x, -this.vel.z) : this.heading;
    const slide = clamp(wrapAngle(this.heading - course), -GRIP.most, GRIP.most);
    const swing = clamp(slide * GRIP.bite, -bite, bite);
    const along = course + swing * dt;
    this.heading = course + slide * Math.exp(-GRIP.settle * (1 - Math.abs(c.steer)) * dt);
    this.slip = damp(this.slip, clamp(slide / GRIP.most, -1, 1), 14, dt);
    const scrub = (this.rubbing ? SCRAPE.scrub : 1) * (GRIP.scrub * G * Math.sin(Math.max(Math.abs(slide) - bite / GRIP.bite, 0)) + GRIP.edge * ((swing * V) / G) ** 2);

    t.set(Math.sin(along), 0, -Math.cos(along));
    t.setY(-(t.x * n.x + t.z * n.z) / n.y).normalize();
    const crouch = Math.max(Math.max(c.pitch, 0), this.charge);
    this.braking = c.pitch < -0.4 && V < 15;
    const glide = DRAG.rub + 0.05 * Math.abs(lean) ** 2 + (this.braking ? 0.5 : 0);
    const upright = smoothstep(REST.from, REST.full, this.rest);
    const drag = DRAG.snow - crouch * DRAG.crouch + upright * REST.drag;
    const wing = Math.min(0.5, 0.26 * (V / VTRIM) ** 2);
    const free = (this.modeTime > dt * 1.5 ? this.fall : this.vel.y) - G * (1 - wing) * dt;
    V += (-G * t.y - scrub - Math.sign(V) * glide * G * n.y * (1 - wing) - drag * this.storm(V) * V * V + this.push) * dt;
    if (!this.braking) V += SKATE.push * (1 - smoothstep(SKATE.from, SKATE.full, V * (1 + upright))) * dt;
    V = Math.max(V, 0);
    this.vel.copy(t).multiplyScalar(V);
    const climb = Math.asin(clamp(t.y, -1, 1));
    const press = this.modeTime > 0.1 ? (V * (climb - this.climb)) / dt / G : 0;
    this.climb = climb;
    this.load = damp(this.load, clamp(n.y + press + Math.abs(lean) * 0.8, 0, 3.6), 12, dt);

    const vy = Math.max(this.vel.y, free);
    this.fall = vy;
    this.pos.x += this.vel.x * dt;
    this.pos.z += this.vel.z * dt;
    const floating = this.pos.y + vy * dt - 0.5 * G * (1 - wing) * dt * dt;
    const ground = this.surface(this.pos.x, this.pos.y, this.pos.z);
    this.airTime = 0;

    if (c.released && this.charge > 0.05) {
      this.pos.y = Math.max(ground, floating) + 0.05;
      this.pop();
      this.setMode('air');
      return;
    }
    if (c.pitch < -0.55 && V > 13 && this.modeTime > 0.14) {
      this.pos.y = Math.max(ground, floating) + 0.08;
      this.vel.y += 3.6;
      this.setMode('air');
      this.emit('takeoff', V);
      return;
    }
    if (floating > ground + 0.02) {
      const ahead = this.surface(this.pos.x + this.vel.x * 0.12, this.pos.y, this.pos.z + this.vel.z * 0.12);
      const gap = this.pos.y + vy * 0.12 - 0.5 * G * (1 - wing) * 0.0144 - ahead;
      if (gap > 0.16 || floating > ground + EDGE) {
        this.pos.y = floating;
        this.vel.y = vy;
        this.setMode('air');
        this.emit('takeoff', V);
        return;
      }
    }
    this.pos.y = ground;
  }

  private pop() {
    const strength = lerp(4.6, 9.2, this.charge);
    this.vel.addScaledVector(this.normal, strength * 0.55);
    this.vel.y += strength * 0.6;
    this.charge = this.late = 0;
    this.emit('pop', strength);
  }

  private rideWall(dt: number, c: Controls) {
    const w = this.wall;
    const found = this.obstacles.nearestWall(this.pos.x, this.pos.y, this.pos.z, 2.6, w, this.pos.y);
    const along = Math.sign(this.vel.x * w.tx + this.vel.z * w.tz) || 1;
    const right = (w.tx * along * -w.nz - w.tz * along * -w.nx) > 0 ? 1 : -1;
    const away = c.steer * right < -0.45;
    const past = this.vel.x * w.nx + this.vel.z * w.nz > Math.hypot(this.vel.x, this.vel.z) * BLUNT.into;
    if (!found || past || away || this.modeTime > 2.4 || c.released) {
      const push = past ? 0 : c.released ? 9 : 4;
      this.vel.x += w.nx * push;
      this.vel.z += w.nz * push;
      if (c.released) this.vel.y += lerp(5, 8, this.charge);
      this.heading = Math.atan2(this.vel.x, -this.vel.z);
      this.wallCooldown = 0.5;
      this.charge = 0;
      this.airTime = 0;
      this.setMode('air');
      this.emit('wallOff', this.modeTime, c.released ? 'pop' : '');
      return;
    }
    let V = Math.hypot(this.vel.x, this.vel.z);
    const fall = G * lerp(0.12, 0.7, saturate(this.modeTime / 2.4));
    let vy = this.vel.y - fall * dt;
    vy = damp(vy, -c.pitch * 8, 2.4, dt);
    V += (-vy * 0.12 - 0.0012 * V * V) * dt;
    this.vel.set(w.tx * along * V, vy, w.tz * along * V);
    this.pos.addScaledVector(this.vel, dt);
    this.pos.x += w.nx * (CONTACT - w.distance);
    this.pos.z += w.nz * (CONTACT - w.distance);
    this.heading = Math.atan2(this.vel.x, -this.vel.z);
    this.bankSpring.step(right * 0.85, dt);
    if (this.pos.y > w.top - 0.5) {
      this.vel.x -= w.nx * 4;
      this.vel.z -= w.nz * 4;
      this.heading = Math.atan2(this.vel.x, -this.vel.z);
      return this.vault(w.top + 0.6);
    }
    const ground = this.field.height(this.pos.x, this.pos.z);
    if (this.pos.y <= ground) {
      this.airTime = 1;
      this.touchDown(ground, c);
    }
  }

  private magnet(dt: number, c: Controls) {
    if (this.cableCooldown > 0 || this.vel.lengthSq() < 80) return;
    const hit = this.cableHit;
    if (!this.obstacles.nearestCable(this.pos, 6, hit)) return;
    hit.cable!.sample(hit.s, p, t);
    const dir = Math.sign(this.vel.dot(t));
    const aligned = Math.abs(this.vel.dot(t)) / this.vel.length();
    if (aligned < 0.8) return;
    const above = this.pos.y - p.y;
    const dx = p.x - this.pos.x;
    const dz = p.z - this.pos.z;
    const side = Math.hypot(dx, dz);
    if (above > -0.9 && above < 1.2 && side < 1.5 && this.vel.y < 7) {
      this.cable = hit.cable;
      this.cableS = hit.s;
      this.cableDir = dir || 1;
      this.trick = null;
      this.setMode('cable');
      this.emit('cableOn', this.vel.length(), hit.cable!.id);
      return;
    }
    if (above > -1.5 && Math.abs(c.steer) < 0.6) {
      const pull = (1 - side / 6) * 9 * dt;
      this.pos.x += dx * pull * 0.35;
      this.pos.z += dz * pull * 0.35;
    }
  }

  private grind(dt: number, c: Controls) {
    const cable = this.cable!;
    cable.sample(this.cableS, p, t);
    t.multiplyScalar(this.cableDir);
    let V = Math.max(this.vel.dot(t), 6);
    V += (-G * t.y * 1.05 - 0.0007 * V * V) * dt;
    this.cableS += V * this.cableDir * dt;
    cable.sample(this.cableS, p, t);
    t.multiplyScalar(this.cableDir);
    this.pos.copy(p);
    this.pos.y += 0.04;
    this.vel.copy(t).multiplyScalar(V);
    this.heading = Math.atan2(t.x, -t.z);
    this.climb = Math.asin(t.y);
    this.bankSpring.step(c.steer * 0.45 + Math.sin(this.modeTime * 3.1) * 0.05, dt);
    const ended = this.cableS <= 1 || this.cableS >= cable.length - 1;
    const leave = c.released || c.pitch < -0.8 || Math.abs(c.steer) > 0.92;
    if (!ended && !(leave && this.modeTime > 0.18)) return;
    this.vel.y += c.released ? lerp(5.5, 9.5, this.charge) : ended ? 3 : 3.5;
    const side = c.steer * 5;
    this.vel.x += Math.cos(this.heading) * side;
    this.vel.z += Math.sin(this.heading) * side;
    this.heading = Math.atan2(this.vel.x, -this.vel.z);
    this.cable = null;
    this.cableCooldown = 0.9;
    this.charge = 0;
    this.airTime = 0;
    this.setMode('air');
    this.emit('cableOff', this.modeTime, cable.id);
  }

  private collide(dt: number, c: Controls, x: number, z: number) {
    if (this.mode === 'crash') return;
    this.sideGap = 99;
    this.sideSign = 0;
    this.insideTubes(x, z);
    if (this.mode !== 'wall' && this.vaulting <= 0 && this.obstacles.nearestWall(this.pos.x, this.pos.y + 0.9, this.pos.z, 12, this.wall, this.pos.y)) {
      const w = this.wall;
      if (w.distance - CONTACT < this.sideGap) {
        this.sideGap = w.distance - CONTACT;
        this.sideSign = Math.sign(-w.nx * Math.cos(this.heading) - w.nz * Math.sin(this.heading));
      }
      if (w.distance < CONTACT) this.hitWall(dt, c);
    }
    if (this.mode === ('crash' as Mode)) return;
    this.passPosts();
  }

  private hitWall(dt: number, c: Controls) {
    const w = this.wall;
    this.passEnd(w);
    const into = -(this.vel.x * w.nx + this.vel.z * w.nz);
    const flat = Math.hypot(this.vel.x, this.vel.z);
    this.pos.x += w.nx * (CONTACT - w.distance);
    this.pos.z += w.nz * (CONTACT - w.distance);
    if (w.nx * this.pushed.x + w.nz * this.pushed.z < -0.2) this.pinned += dt * 1.3;
    this.pushed.x = w.nx;
    this.pushed.z = w.nz;
    if (into <= 0) return;
    if (this.pos.y > w.top - 1.6 && this.mode === 'air' && this.vel.y > -6) return this.vault(w.top + 0.5);
    if (w.base - this.field.height(this.pos.x, this.pos.z) > DUCK.room && this.pos.y < w.base + DUCK.reach) {
      this.pos.x -= w.nx * (CONTACT - w.distance);
      this.pos.z -= w.nz * (CONTACT - w.distance);
      this.rise = Math.min(0, w.base - TALL - 0.05 - this.pos.y);
      this.vaulting = VAULT.clear;
      this.vel.y = Math.min(this.vel.y, -2);
      this.vel.multiplyScalar(HURT.keep);
      this.emit('glance', into, 'cabin');
      return;
    }
    const angle = Math.asin(clamp(into / Math.max(flat, 1), 0, 1));
    this.vel.x += w.nx * into;
    this.vel.z += w.nz * into;
    if (into > HIT.slam) return this.crash('wall', n.set(this.pos.x - w.nx * CONTACT, this.pos.y + 1, this.pos.z - w.nz * CONTACT));
    const fresh = this.scraping <= 0;
    this.scraping = SCRAPE.apart;
    const slide = Math.hypot(this.vel.x, this.vel.z);
    if (slide > 0.1) {
      const keep = fresh ? 1 - Math.min(into * HIT.cost, HIT.most) : 1 - SCRAPE.drag * smoothstep(SCRAPE.slow, SCRAPE.fast, flat) * dt;
      const k = Math.min((flat * keep) / slide, 1.3);
      this.vel.x *= k;
      this.vel.z *= k;
    }
    this.face();
    if (this.mode === 'air' && angle < 0.72 && flat > SCRAPE.climb && this.wallCooldown <= 0 && w.top - this.pos.y > 1) {
      this.vel.y = Math.max(this.vel.y * 0.35, 1.2 - c.pitch * 2);
      this.trick = null;
      this.setMode('wall');
      this.emit('wallOn', flat, String(w.owner));
    } else if (fresh && angle > 0.2) {
      this.vel.x += w.nx * 3;
      this.vel.z += w.nz * 3;
      this.emit('glance', into, 'wall');
    }
  }

  private passEnd(w: WallHit) {
    const { x, z } = this.vel;
    const flat = Math.hypot(x, z);
    if (-(x * w.nx + z * w.nz) < flat * BLUNT.into || Math.abs(x * w.tx + z * w.tz) < flat * BLUNT.along) return;
    const off = w.nz * w.tx - w.nx * w.tz;
    const side = Math.sign(off) || 1;
    w.distance *= Math.abs(off);
    w.nx = -w.tz * side;
    w.nz = w.tx * side;
  }

  private insideTubes(x: number, z: number) {
    const inside = this.tube;
    this.tube = null;
    for (const k of this.obstacles.tubes) {
      const dx = this.pos.x - k.x;
      const dz = this.pos.z - k.z;
      const along = dx * k.dx + dz * k.dz;
      if (along < -MOUTH.reach || along > k.length) continue;
      const side = dx * -k.dz + dz * k.dx;
      if (along < 0) {
        this.funnel(k, side, k.radius * MOUTH.open - along * MOUTH.flare);
        continue;
      }
      const cy = k.y0 + k.slope * along + k.lift;
      const up = this.pos.y + 0.9 - cy;
      const r = Math.hypot(side, up);
      const before = (x - k.x) * k.dx + (z - k.z) * k.dz;
      if (inside !== k && ((before >= 0 && before <= k.length) || r > k.radius + 1.2)) {
        const gap = this.pos.y - this.arch(this.pos.x, this.pos.z);
        if (gap >= 0) this.sideGap = Math.min(this.sideGap, gap);
        continue;
      }
      this.tube = k;
      const limit = k.radius - CONTACT;
      if (r > limit) {
        const nx = (-side / r) * -k.dz;
        const nz = (-side / r) * k.dx;
        const ny = -up / r;
        const push = r - limit;
        this.pos.x += nx * push;
        this.pos.y += ny * push;
        this.pos.z += nz * push;
        const into = -(this.vel.x * nx + this.vel.y * ny + this.vel.z * nz);
        if (into > 0) {
          this.vel.x += nx * into;
          this.vel.y += ny * into;
          this.vel.z += nz * into;
          this.face();
          if (into > 3) this.emit('glance', into, 'wall');
        }
      }
      this.sideGap = limit - r;
      this.sideSign = Math.sign(side * (-k.dz * Math.cos(this.heading) + k.dx * Math.sin(this.heading)));
      return;
    }
  }

  private funnel(k: Tube, side: number, limit: number) {
    const over = Math.abs(side) - limit;
    if (over <= 0 || over > MOUTH.over || this.ground > k.y0 + MOUTH.crown || this.pos.y > k.y0 + k.radius) return;
    const nx = Math.sign(side) * k.dz;
    const nz = -Math.sign(side) * k.dx;
    this.pos.x += nx * over;
    this.pos.z += nz * over;
    const into = -(this.vel.x * nx + this.vel.z * nz);
    if (into <= 0) return;
    this.vel.x += nx * into;
    this.vel.z += nz * into;
    this.face();
  }

  private vault(top: number) {
    this.rise = Math.max(0, top - this.pos.y);
    this.vaulting = VAULT.clear;
    this.vel.y = Math.max(this.vel.y, VAULT.up);
    this.setMode('air');
    this.emit('wallOff', 0, 'vault');
  }

  private passPosts() {
    this.obstacles.forPosts(this.pos.x, this.pos.z, 7, this.pass);
    if (this.passing.size > 160) this.passing.clear();
  }

  private readonly pass = (post: Post, d: number) => {
    const { y } = this.pos;
    const top = post.y0 + post.height;
    if (post.kind === 'bell') return this.ring(post);
    if (y > top + 1 || y + TALL < post.y0) return;
    const up = saturate((y + 0.8 - post.y0) / post.height);
    const crown = post.kind === 'tree' ? post.crown * (1 - up) + 0.25 : 0;
    if (post.kind === 'flex' && d < post.trunk + 0.5) {
      if (this.passing.get(post) !== -999) this.emit('clip', this.speed, String(post.id), this.sideOf(post));
      this.passing.set(post, -999);
      return;
    }
    if (post.kind === 'bale') {
      if (d > post.trunk + 0.5 || y > top || this.passing.get(post) === -999) return;
      this.passing.set(post, -999);
      if (this.piling <= 0) this.vel.multiplyScalar(HURT.bale);
      this.piling = PILE;
      this.emit('burst', this.speed, String(post.id), this.sideOf(post));
      return;
    }
    if (d < post.trunk + 0.42 && y < post.y0 + post.height * (post.kind === 'tree' ? 0.78 : 1)) {
      if (this.obstacles.backed(this.pos.x, y, this.pos.z) || this.impact.post(this, post, d)) this.strike(post, d);
      return;
    }
    if (!this.obstacles.contacts && crown > 0 && d < crown + 0.4 && this.brushCooldown <= 0) {
      this.brushCooldown = 0.28;
      this.vel.multiplyScalar(0.955);
      this.emit('brush', 1 - d / (crown + 0.4), post.kind);
    }
    const gap = d - Math.max(crown, post.trunk) - 0.5;
    const before = this.passing.get(post);
    if (before === undefined || gap < before) this.passing.set(post, gap);
    else if (gap > before + 0.4 && before < 2 && before > -900) {
      if (before > TOUCH) this.emit('near', before, post.kind, this.sideOf(post));
      this.passing.set(post, -999);
    }
    if (gap >= this.sideGap) return;
    this.sideGap = Math.max(gap, 0);
    this.sideSign = this.sideOf(post);
  };

  private ring(bell: Post) {
    if (this.passing.get(bell) === -999 || this.trick) return;
    const side = this.sideOf(bell);
    const air = this.mode === 'air';
    const bank = this.bank * (air ? 1.06 : 0.72);
    const pitch = air ? this.climb * 0.8 : -0.02;
    const reach = TIP.out * side * Math.cos(bank) + TIP.up * Math.sin(bank);
    const rise = TIP.up * Math.cos(bank) - TIP.out * side * Math.sin(bank);
    const tip = this.pos.y + (air ? 1.28 : 1.18) + rise * Math.cos(pitch) - TIP.back * Math.sin(pitch);
    if (tip < bell.y0 - TIP.size || tip > bell.y0 + bell.height + TIP.size) return;
    const back = rise * Math.sin(pitch) + TIP.back * Math.cos(pitch);
    const dx = bell.x - this.pos.x;
    const dz = bell.z - this.pos.z;
    const c = Math.cos(this.heading);
    const s = Math.sin(this.heading);
    const radius = bell.trunk * lerp(1, 0.55, smoothstep(0, 0.75, tip - bell.y0));
    if (Math.hypot(dx * c + dz * s - reach, dz * c - dx * s - back) > radius + TIP.size) return;
    this.emit('bell', this.speed, '', side);
    this.passing.set(bell, -999);
  }

  private strike(post: Post, d: number) {
    const nx = (this.pos.x - post.x) / Math.max(d, 0.01);
    const nz = (this.pos.z - post.z) / Math.max(d, 0.01);
    const into = -(this.vel.x * nx + this.vel.z * nz);
    const deep = post.kind === 'tree' || post.kind === 'pole' ? HURT.trunk : HURT.round;
    if (into > deep * Math.hypot(this.vel.x, this.vel.z)) return this.crash(post.kind, n.set(post.x, this.pos.y + 1, post.z));
    const out = post.trunk + 0.44 - d;
    this.pos.x += nx * out;
    this.pos.z += nz * out;
    if (into <= 0) return;
    this.vel.x += nx * (into + 3);
    this.vel.z += nz * (into + 3);
    this.vel.multiplyScalar(HURT.keep);
    this.face();
    this.emit('glance', into, post.kind);
  }

  private sideOf(post: Post) {
    return Math.sign((post.x - this.pos.x) * Math.cos(this.heading) + (post.z - this.pos.z) * Math.sin(this.heading));
  }

  private crash(what: string, at = n.copy(this.pos).addScaledVector(this.vel, 0.1)) {
    if (this.mode === 'crash') return;
    this.blow.copy(at);
    this.emit('crash', this.vel.length(), what);
    const back = what === 'snow' ? -FALL.back : FALL.back;
    this.vel.set(-Math.sin(this.heading) * back, FALL.up, Math.cos(this.heading) * back);
    this.trick = null;
    this.cable = null;
    this.setMode('crash');
  }

  private tumble(dt: number) {
    this.vel.y -= G * dt;
    this.vel.multiplyScalar(Math.exp(-1.6 * dt));
    this.pos.addScaledVector(this.vel, dt);
    const ground = this.surface(this.pos.x, this.pos.y, this.pos.z);
    if (this.pos.y < ground) {
      this.pos.y = ground;
      this.vel.y = Math.abs(this.vel.y) * 0.25;
    }
  }

  coast(dt: number, heading: number, pace: number, rate: number, lift = 0) {
    this.setModeOnce(lift ? 'air' : 'snow');
    const V = damp(Math.hypot(this.vel.x, this.vel.z), pace, rate, dt);
    const turn = wrapAngle(heading - this.heading) * (1 - Math.exp(-1.5 * dt));
    this.heading += turn;
    const course = Math.atan2(this.vel.x, -this.vel.z);
    const drift = course + wrapAngle(this.heading - course) * (1 - Math.exp(-0.9 * dt));
    this.vel.set(Math.sin(drift) * V, lift, -Math.cos(drift) * V);
    this.pos.addScaledVector(this.vel, dt);
    this.ground = this.field.height(this.pos.x, this.pos.z);
    this.pos.y = lift ? Math.max(this.pos.y, this.ground) : this.ground;
    this.normalAt(this.pos.x, this.pos.y + 0.3, this.pos.z, this.normal);
    this.slip = saturate(Math.abs(wrapAngle(this.heading - drift)) * (V / 9));
    this.bankSpring.step(clamp((turn / Math.max(dt, 1e-3)) * V * 0.05, -0.5, 0.5), dt);
    this.speed = V;
    this.climb = 0;
    this.load = damp(this.load, 1, 6, dt);
    this.altitude = this.pos.y - this.ground;
    this.airTime = lift ? this.airTime + dt : 0;
    this.modeTime += dt;
    this.sideGap = 99;
  }

  private setModeOnce(mode: Mode) {
    if (this.mode !== mode) this.setMode(mode);
  }

  hold() {
    this.vel.set(0, 0, 0);
    this.speed = 0;
    this.setMode('wait');
  }
}
