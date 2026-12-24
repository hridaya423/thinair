import { damp, noise1, wrapAngle } from '../src/core/math';
import { START } from '../src/game/course';
import { type Habits, Pilot } from '../src/game/pilot';
import { CALL_MIN, Ride } from '../src/game/ride';
import { type Controls, Flight } from '../src/rider/flight';
import { hurdleAhead } from '../src/world/hurdles';
import { headless } from './headless';
import { dark } from './pulse';

export const { ground, course } = headless();
const DT = 1 / 120;
const LIMIT = 200;
const still: Controls = { steer: 0, pitch: 0, hold: false, pressed: false, released: false };

type Brain = (ride: Ride, seed: number) => { controls: Controls; call: boolean };

interface Player {
  delay: number;
  every: number;
  press: number;
  analog?: boolean;
  brain: () => Brain;
}

const pilot = (habits: Partial<Habits>) => () => {
  let p: Pilot | null = null;
  return (ride: Ride, seed: number) => {
    p ??= new Pilot(course, { ...habits, seed });
    return { controls: p.update(ride.flight, ride.s, DT, ride.light), call: p.calling };
  };
};

const lazy = (steers: boolean, dives: boolean) => () => (ride: Ride, seed: number) => {
  const f = ride.flight;
  const look = Math.max(f.speed * 0.7, 12);
  const aim = course.at(ride.s + look);
  const h = course.heading(ride.s + look);
  const next = hurdleAhead(ride.s, f.speed * 1.4);
  const aside = next ? next.lanes.reduce((a, b) => (Math.abs(b - ride.across) < Math.abs(a - ride.across) ? b : a)) : noise1(ride.s / 40, seed) * 1.5;
  const way = f.speed > 4 ? Math.atan2(f.vel.x, -f.vel.z) : f.heading;
  const error = wrapAngle(Math.atan2(aim.x + Math.cos(h) * aside - f.pos.x, -(aim.z + Math.sin(h) * aside - f.pos.z)) - way);
  return { controls: { ...still, steer: steers ? error * 6 : 0, pitch: dives ? 1 : 0 }, call: ride.light >= CALL_MIN };
};

const PLAYERS: Record<string, Player> = {
  'W and Shift, no steering': { delay: 0.15, every: 0.1, press: 0.3, brain: lazy(false, true) },
  'W and Shift, steers to the middle': { delay: 0.15, every: 0.1, press: 0.3, brain: lazy(true, true) },
  'steers only': { delay: 0.15, every: 0.1, press: 0.3, brain: lazy(true, false) },
  'learning': { delay: 0.16, every: 0.11, press: 0.35, brain: pilot({ bold: 0.3, drift: 0.35, line: 0.3, grip: 0.65, height: 2.2, burn: 0.35 }) },
  'good': { delay: 0.1, every: 0.07, press: 0.28, brain: pilot({ bold: 0.5, drift: 0.12, line: 0.75, grip: 0.78, height: 1.6, burn: 0.6 }) },
  'expert': { delay: 0.05, every: 0.04, press: 0.2, brain: pilot({ bold: 0.75, drift: 0.04, line: 1, grip: 0.88, height: 1.3, burn: 0.8 }) },
  'machine': { delay: 0, every: 0, press: 0, analog: true, brain: pilot({ bold: 0.9, drift: 0, line: 1, grip: 0.93, height: 1.1, burn: 0.85 }) },
};

const STEER = Number(process.env.STEER ?? 12);
const tap = (now: number, want: number, rate: number, held: number) => [-1, 0, 1].reduce((a, b) => (Math.abs(damp(now, b, rate, held) - want) < Math.abs(damp(now, a, rate, held) - want) ? b : a));

export function play({ delay, every, press, analog, brain }: Player, seed: number, watch?: (ride: Ride) => void) {
  const ride = new Ride(new Flight(ground.field, ground.obstacles), course, dark, []);
  const f = ride.flight;
  const think = brain();
  const line: { controls: Controls; call: boolean }[] = [];
  const keys = { x: 0, y: 0 };
  const c: Controls = { ...still };
  const crashes: string[] = [];
  const hits: string[] = [];
  let next = 0;
  let top = 0;
  ride.start(START, 9);
  if (seed % 2) ride.launch('good');
  while (ride.time < LIMIT && !course.finished(f.pos)) {
    const wish = think(ride, seed);
    line.push({ controls: { ...wish.controls }, call: wish.call });
    const old = line.length > delay / DT ? line.shift()! : { controls: still, call: false };
    if (analog) Object.assign(c, old.controls);
    else {
      if (ride.time > next) {
        next = ride.time + every;
        keys.x = tap(c.steer, old.controls.steer, STEER, Math.max(every, 0.06));
        keys.y = Math.abs(old.controls.pitch) > press ? Math.sign(old.controls.pitch) : 0;
      }
      c.steer = damp(c.steer, keys.x, STEER, DT);
      c.pitch = damp(c.pitch, keys.y, 24, DT);
      c.released = !old.controls.hold && c.hold;
      c.hold = old.controls.hold;
      c.pressed = false;
    }
    const before = ride.s;
    ride.step(DT, c, ride.time);
    if (old.call) ride.call(ride.time);
    top = Math.max(top, f.speed);
    for (const q of ride.cues) {
      if (q.type !== 'ride') continue;
      if (q.event.type === 'crash') crashes.push(`${q.event.label}@${Math.round(before / 10) * 10}`);
      if (q.event.type === 'glance') hits.push(`${q.event.value.toFixed(0)}@${Math.round(before / 10) * 10}`);
    }
    watch?.(ride);
    ride.cues.length = 0;
  }
  return { time: ride.time, crashes, hits, rescues: ride.rescues, top: top * 3.6 };
}

if (import.meta.main) {
  const runs = Number(process.argv[2] ?? 8);
  const only = process.argv[3];
  for (const [name, player] of Object.entries(PLAYERS)) {
    if (only && !name.includes(only)) continue;
    const all = Array.from({ length: runs }, (_, seed) => play(player, seed)).sort((a, b) => a.time - b.time);
    const mean = (pick: (r: (typeof all)[number]) => number) => (all.reduce((sum, r) => sum + pick(r), 0) / runs).toFixed(1);
    console.log(`${name.padEnd(36)} ${all.map((r) => r.time.toFixed(0)).join(' ')} | median ${all[runs >> 1].time.toFixed(1)} | crashes ${mean((r) => r.crashes.length)} | rescues ${mean((r) => r.rescues)} | wall hits ${mean((r) => r.hits.length)} | top ${mean((r) => r.top)}`);
    if (only) for (const r of all) console.log('   ', r.time.toFixed(1), r.crashes.join(' '), '|', r.hits.join(' '));
  }
}
