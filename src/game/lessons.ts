import { type Controls, type Flight, TRICKS } from '../rider/flight';
import type { Prompt } from '../ui/ui';
import { hurdleAhead } from '../world/hurdles';
import { lerp } from '../core/math';
import { LIPS } from '../world/track';
import type { Ride } from './ride';

interface Lesson {
  id: Prompt;
  hold?: boolean;
  once?: boolean;
  begun?: (c: Controls) => boolean;
  ready: (f: Flight, ride: Ride, c: Controls) => boolean;
  done: (f: Flight, ride: Ride, c: Controls) => boolean;
}

export const TAUGHT = 3;

const LIP = { soon: 1.9, late: 0.3 };
const SINK = { low: 2.5, high: 9, rate: 3 };
const SLOW = 0.2;
const PATIENCE = 2.2;
const LONGEST = 5;
const REST = 3;
const CLEAR = 2.4;
const LAST = 3440;
const AGAIN = 9;

const EYE = 1.7;
const ROOM = { time: TRICKS.loop + 0.5, high: 4, speed: 15 };

function open({ pos, field }: Flight, to: { x: number; y: number; z: number }) {
  for (let t = 0.1; t < 1; t += 0.1) {
    const [x, z] = [lerp(pos.x, to.x, t), lerp(pos.z, to.z, t)];
    if (Math.max(field.height(x, z), field.roof(x, z)) > lerp(pos.y + EYE, to.y + 0.2, t)) return false;
  }
  return true;
}

function nearLip(f: Flight, { s, course }: Ride) {
  const speed = Math.max(f.speed, 12);
  const lip = LIPS.find((l) => l.s > s);
  return !!lip && lip.s - s < speed * LIP.soon && lip.s - s > speed * LIP.late && open(f, course.at(lip.s));
}

function lofty(f: Flight) {
  if (f.mode !== 'air' || f.tube || f.trick || f.speed < ROOM.speed) return false;
  const x = f.pos.x + f.vel.x * ROOM.time, z = f.pos.z + f.vel.z * ROOM.time;
  return f.altitude > ROOM.high && f.pos.y + f.vel.y * ROOM.time - Math.max(f.field.height(x, z), f.field.roof(x, z)) > ROOM.high;
}

const LESSONS: Lesson[] = [
  { id: 'roll', hold: true, once: true, ready: lofty, begun: (c) => c.pressed, done: (_, ride) => ride.tricks.has('roll') },
  { id: 'loop', hold: true, once: true, ready: lofty, begun: (c) => c.pressed, done: (_, ride) => ride.tricks.has('loop') },
  { id: 'dive', hold: true, ready: (f) => f.mode === 'air' && f.altitude > 5, done: (_, __, c) => c.pitch > 0.5 },
  { id: 'pop', hold: true, ready: (f, ride) => f.mode === 'snow' && nearLip(f, ride), begun: (c) => c.hold, done: (_, ride) => ride.pops > 0 },
  { id: 'ease', ready: (f, _, c) => f.speed > 22 && c.pitch > 0.5 && Math.abs(c.steer) > 0.5 && Math.abs(f.slip) > 0.3, done: (f, _, c) => f.speed > 22 && c.pitch < 0.2 && Math.abs(c.steer) > 0.5 },
  { id: 'release', hold: true, ready: (_, ride) => ride.light > 0.5, done: (_, ride) => ride.calls > 0 },
  { id: 'steer', ready: () => true, done: (_, __, c) => Math.abs(c.steer) > 0.5 },
  { id: 'lift', ready: (f) => f.mode === 'air' && f.altitude > SINK.low && f.altitude < SINK.high && f.vel.y < -SINK.rate, done: (f, _, c) => f.mode === 'air' && c.pitch < -0.5 },
  { id: 'close', ready: (f, ride) => f.speed > 18 && ride.light < 0.3, done: (_, ride) => ride.light > 0.35 },
];

export class Lessons {
  private readonly learned = new Set<Prompt>();
  private readonly rest = new Map<Prompt, number>();
  private readonly held = new Set<Prompt>();
  private wanted = false;
  private shown: Lesson | null = null;
  private age = 0;
  private quiet = 0;

  constructor(private readonly prompt: (id: Prompt | null) => void) {}

  hush(until: number) {
    this.quiet = until;
  }

  begin(wanted: boolean, quiet: number, steered = false) {
    this.wanted = wanted;
    this.quiet = quiet;
    if (steered) this.learned.add('steer');
    for (const lesson of LESSONS) if (!lesson.once) this.rest.delete(lesson.id);
    this.show(null);
  }

  get pace() {
    return this.waits ? SLOW : 1;
  }

  private get waits() {
    return !!this.shown?.hold && !this.held.has(this.shown.id) && this.age < PATIENCE;
  }

  update(real: number, f: Flight, ride: Ride, c: Controls) {
    if (!this.wanted) return;
    this.age += real;
    for (const lesson of LESSONS) if (lesson.done(f, ride, c)) this.learned.add(lesson.id);
    const { shown } = this;
    if (shown?.begun?.(c)) this.held.add(shown.id);
    if (f.mode === 'crash') this.quiet = ride.time + REST;
    const busy = ride.s > LAST || !!hurdleAhead(ride.s, f.speed * CLEAR);
    if (shown) {
      const learned = this.learned.has(shown.id);
      if (!learned && (this.waits || (!busy && this.age < LONGEST && shown.ready(f, ride, c)))) return;
      if (shown.hold) this.held.add(shown.id);
      this.rest.set(shown.id, shown.once ? Infinity : ride.time + AGAIN);
      this.quiet = shown.id === 'pop' && learned ? 0 : Math.max(this.quiet, ride.time + REST);
      this.show(null);
    }
    if (busy || ride.time < this.quiet) return;
    this.show(LESSONS.find((l) => !this.learned.has(l.id) && ride.time > (this.rest.get(l.id) ?? 0) && l.ready(f, ride, c)) ?? null);
  }

  private show(lesson: Lesson | null) {
    if (lesson === this.shown) return;
    this.shown = lesson;
    this.age = 0;
    this.prompt(lesson?.id ?? null);
  }
}
