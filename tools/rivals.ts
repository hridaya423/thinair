import { writeFileSync } from 'node:fs';
import { START } from '../src/game/course';
import { type Habits, Pilot } from '../src/game/pilot';
import type { RivalFile } from '../src/game/race';
import { LEVELS } from '../src/game/riders';
import { Ride } from '../src/game/ride';
import { pack } from '../src/game/save';
import { Tape, TAPE_STEP } from '../src/game/tape';
import { Flight } from '../src/rider/flight';
import { Pose } from '../src/rider/pose';
import { Vector3 } from 'three';
import { entries } from './body';
import { headless } from './headless';
import { dark } from './pulse';

const DT = 1 / 120;
const LIMIT = 150;
const TRIES = Number(process.argv[2] ?? 60);
// Times are fixed for saved medals and splits. These three control profiles
// were selected for low, clean passes through the village and forest.
interface Line extends Habits {
  high: number;
  dive: number;
  caution: number;
  tuck: number;
  delay: number;
  release: number;
}

const PLAN = [112, 92, 78];
const LINES: Line[] = [
  { seed: 5346, most: 27.82, bold: 0.58, drift: 0.13, line: 0.79, grip: 0.6, height: 1.03, burn: 1.3,
    high: 9.03, dive: 0.84, caution: 14.15, tuck: -0.47, delay: 13, release: 12.08 },
  { seed: 5415, most: 31.42, bold: 0.59, drift: 0.33, line: 0.71, grip: 0.67, height: 0.73, burn: 1.3,
    high: 6.35, dive: 0.76, caution: 18.22, tuck: -0.61, delay: 10, release: 12.94 },
  { seed: 2329, most: 41.82, bold: 0.67, drift: 0.1, line: 0.92, grip: 0.86, height: 0.52, burn: 1.3,
    high: 11.9, dive: 0.76, caution: 17.13, tuck: -0.62, delay: 0, release: 0 },
];

const end = new Vector3();
const { ground, course } = headless();

function run(habits: Line) {
  const { high, dive, caution, tuck, delay, release } = habits;
  const pitch: number[] = [], steer: number[] = [];
  const ride = new Ride(new Flight(ground.field, ground.obstacles), course, dark, []);
  const f = ride.flight;
  const pilot = new Pilot(course, habits);
  const tape = new Tape();
  ride.start(START, 9);
  ride.launch('good');
  tape.add(f);
  while (ride.time < LIMIT) {
    const c = pilot.update(f, ride.s, DT, ride.light);
    // Braking a wing to hold a speed limit can leave it hundreds of
    // metres above a steep descent. Give up speed control to follow it.
    if (f.mode === 'air') {
      if (f.altitude > high) c.pitch = Math.max(c.pitch, Math.min(1, (f.altitude - high) * 0.06 + 0.18));
      else if (c.pitch > 0) c.pitch *= dive;
    } else if (f.mode === 'snow') {
      if (f.speed > caution && c.pitch > 0) c.pitch = tuck;
      c.hold = c.released = false;
    }
    if (delay) {
      pitch.push(c.pitch);
      steer.push(c.steer);
      c.pitch = pitch.length > delay ? pitch.shift()! : 0;
      c.steer = steer.length > delay ? steer.shift()! : 0;
    }
    if (c.pitch < -0.4 && f.mode === 'snow' && f.modeTime > 1.3 && f.speed < release) c.pitch = 0;
    ride.step(DT, c, ride.time);
    if (pilot.calling) ride.call(ride.time);
    ride.cues.length = 0;
    if (ride.crashes || ride.rescues) return null;
    if (ride.time >= tape.count * TAPE_STEP) tape.add(f);
    if (!course.finished(f.pos)) continue;
    tape.add(f);
    return course.finished(Tape.decode(tape.encode()).point(tape.count - 1, end)) ? tape : null;
  }
  return null;
}

function stretch(tape: Tape, seconds: number) {
  const pose = new Pose();
  const vel = new Vector3();
  const out = new Tape();
  const steps = Math.round(seconds / TAPE_STEP);
  for (let k = 0; k <= steps; k++) {
    const i = tape.read((tape.duration * k) / steps, pose, vel);
    out.add({ pos: k < steps ? pose.pos : tape.point(tape.count - 1, pose.pos), bank: pose.bank, mode: tape.mode(i), trick: null });
  }
  return out;
}

function choose(profile: Line, wanted: number) {
  const pose = new Pose(), velocity = new Vector3();
  for (let i = 0; i < TRIES; i++) {
    const tape = run({ ...profile, seed: profile.seed + i });
    if (!tape || Math.abs(tape.duration / wanted - 1) > 0.05) continue;
    const bytes = stretch(tape, wanted).encode();
    const final = Tape.decode(bytes);
    let low = 0;
    for (let k = 0; k < final.count; k++) {
      final.read(k * TAPE_STEP, pose, velocity);
      const { x, y, z } = pose.pos;
      if (y - ground.field.height(x, z) < 4) low++;
    }
    if (low / final.count < 0.4 || entries(final, ground.obstacles).length) continue;
    return { time: tape.duration, bytes, low: Math.round(low * 100 / final.count) };
  }
  return null;
}

const file: RivalFile = LEVELS.map(({ name }, i) => {
  const bib = i + 1;
  const wanted = PLAN[i];
  const best = choose(LINES[i], wanted);
  if (!best) throw new Error(`no clean run for ${name}`);
  console.log(`${name}: ${best.time.toFixed(2)} s for ${wanted} s, ${best.low}% below four metres`);
  return { bib, tape: pack(best.bytes) };
});
writeFileSync('public/data/rivals.json', JSON.stringify(file));
