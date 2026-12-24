import { clamp, damp, smoothstep } from '../core/math';
import type { Flight } from '../rider/flight';
import { Pose } from '../rider/pose';
import { Vector3 } from 'three';
import type { Tape } from './tape';
import { Contact, solid } from '../world/course/contacts';

const ROOM = { side: 2.2, near: 1.6, far: 4.5, low: 1.8, high: 3.6, most: 3.5, give: 8, back: 1.4 };
const BODY = { feet: 0.5, head: 1.3, radius: 0.43, wall: 0.38 };
const LANE = { rate: 60, step: 0.35, cross: 6, margin: 0.14, window: 64 };
const LEAN = { gain: 0.09, most: 0.45 };
const TOUCH = { width: 1.8, give: 7, least: 0.12, again: 0.9 };
const STAGGER = { width: 1.48, offset: 1.24, rate: 12 };
const FIXED = new Set<Flight['mode']>(['wall', 'cable', 'crash']);
const hit = new Contact();
const sight = new Pose(), velocity = new Vector3();
const origin = new Vector3();

export class Shoulder {
  private aside = 0;
  private flank = 0;
  private rest = 0;
  private stagger = 0;

  private readonly widths = new Float32Array(LANE.window);
  private readonly sample = new Int32Array(LANE.window);
  private looking = 0;

  constructor(private readonly tape: Tape) {}

  reset() {
    this.looking = 0;
    this.aside = this.flank = this.rest = this.stagger = 0;
  }

  meet(me: Flight, pose: Pose, dt: number, time: number) {
    const { pos, heading } = pose;
    const right = Math.cos(heading), back = Math.sin(heading);
    const dx = pos.x - me.pos.x, dz = pos.z - me.pos.z;
    const across = dx * right + dz * back;
    const along = dx * back - dz * right;
    const close = smoothstep(ROOM.far, ROOM.near, Math.abs(along)) * smoothstep(ROOM.high, ROOM.low, Math.abs(pos.y - me.pos.y));
    if (!close) this.flank = 0;
    else this.flank ||= across + this.aside < 0 ? -1 : 1;
    const before = this.aside;
    const want = this.flank * clamp(ROOM.side * close - across * this.flank, 0, ROOM.most);
    this.aside = damp(before, want, Math.abs(want) > Math.abs(before) ? ROOM.give : ROOM.back, dt);
    if (Math.abs(this.aside) <= 0.002) this.aside = 0;
    else {
      const room = this.clearance(me, time, Math.sign(this.aside));
      this.aside = clamp(this.aside, -room, room);
    }

    // If a bank or wall closes the passing lane, the two skiers need
    // longitudinal room as well. Keep the rider ahead in front through
    // the pinch, then ease back onto the tape without changing its clock.
    const overlap = smoothstep(STAGGER.width, 0.42, Math.abs(across + this.aside));
    const leader = Math.abs(this.stagger) > 0.12 ? Math.sign(this.stagger) : along > 0.05 ? 1 : -1;
    const target = leader * STAGGER.offset * overlap * close;
    this.stagger = damp(this.stagger, target, target ? STAGGER.rate : ROOM.back, dt);
    if (Math.abs(this.stagger) < 0.001) this.stagger = 0;
    if (this.stagger) {
      this.tape.read(time, sight, velocity);
      origin.copy(sight.pos);
      const offset = this.stagger / Math.max(Math.hypot(velocity.x, velocity.z), 9);
      this.tape.read(Math.max(time + offset, 0), sight, velocity);
      pos.add(sight.pos.sub(origin));
    }
    pos.x += right * this.aside;
    pos.z += back * this.aside;
    if (dt > 0) pose.bank += clamp(((this.aside - before) / dt) * LEAN.gain, -LEAN.most, LEAN.most);
    this.rest -= dt;
    const over = TOUCH.width * close - Math.hypot(across + this.aside, along + this.stagger);
    if (over <= 0 || !close || FIXED.has(me.mode)) return;
    const give = -this.flank * over * (1 - Math.exp(-TOUCH.give * dt));
    me.pos.x += right * give;
    me.pos.z += back * give;
    if (over < TOUCH.least || this.rest > 0) return;
    this.rest = TOUCH.again;
    me.events.push({ type: 'rub', value: clamp(over / TOUCH.width, 0, 1), label: 'rider', side: this.flank < 0 ? -1 : 1 });
  }

  // Cache a short stretch of clear lane, only while somebody is beside
  // us. A narrow spot 0.3 seconds ahead bounds how far we can safely
  // lean out now and still get back in time. Include the stagger at both ends.
  private clearance(me: Flight, time: number, side: number) {
    if (side !== this.looking) {
      this.looking = side;
      this.sample.fill(-1);
    }
    let room = ROOM.most;
    const from = Math.max(0, Math.floor((time - LANE.margin) * LANE.rate));
    const to = Math.ceil((time + LANE.margin + room / LANE.cross) * LANE.rate);
    for (let i = from; i <= to; i++) {
      const k = i % LANE.window;
      if (this.sample[k] !== i) {
        this.sample[k] = i;
        this.widths[k] = this.width(me, side, i / LANE.rate);
      }
      const left = Math.max(0, Math.abs(i / LANE.rate - time) - LANE.margin);
      room = Math.min(room, this.widths[k] + LANE.cross * left);
    }
    return room;
  }

  private width({ field, obstacles }: Flight, side: number, time: number) {
    const i = this.tape.read(time, sight, velocity);
    const { pos, heading } = sight;
    const right = Math.cos(heading) * side, back = Math.sin(heading) * side;
    const skiing = this.tape.mode(i) === 'snow' && Math.abs(field.height(pos.x, pos.z) - pos.y) < 0.8;
    for (let d = LANE.step; d <= ROOM.most + 1e-4; d += LANE.step) {
      const x = pos.x + right * d, z = pos.z + back * d;
      const bed = field.height(x, z);
      if (bed > pos.y + BODY.wall || skiing && bed < pos.y - BODY.wall) return d - LANE.step;
      const y = skiing ? bed : pos.y;
      if (obstacles.contacts?.capsule(x, y + BODY.feet, z, x, y + BODY.head, z, BODY.radius, hit, solid)) return d - LANE.step;
    }
    return ROOM.most;
  }
}
