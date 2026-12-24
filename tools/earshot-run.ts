import { readFileSync } from 'node:fs';
import { damp, lerp, noise1, saturate, smoothstep } from '../src/core/math';
import { START } from '../src/game/course';
import { Epilogue } from '../src/game/epilogue';
import { Hunt } from '../src/game/hunt';
import { Pilot } from '../src/game/pilot';
import { Race } from '../src/game/race';
import { Ride, type Cue } from '../src/game/ride';
import { Flight } from '../src/rider/flight';
import { headless } from './headless';

const { ground, course } = headless();
const flight = new Flight(ground.field, ground.obstacles);
const lamps = { forNear() {}, light: () => false, isLit: () => true, seeds: [], count: 800, litCount: 100 };
const ride = new Ride(flight, course, lamps, []);
const pilot = new Pilot(course);
const handsOff = process.argv.includes('--coast');
const still = { steer: 0, pitch: 0, hold: false, pressed: false, released: false };
const hunt = new Hunt(null);
const events: Cue[] = [];
const rivals = JSON.parse(readFileSync('public/data/rivals.json', 'utf8'));
const race = new Race(rivals, course, ground.field, (r, passed) => {
  events.push({ type: passed ? 'pass' : 'lost', bib: r.bib, ...r.pose.pos });
  if (passed) ride.pass();
});
const eyes = { gaze: { yaw: 0, pitch: 0, weight: 0 } };
const end = new Epilogue(flight, ride, eyes as never, lamps as never, null, () => {}, () => {});
const frames = [];
let finish = 0, bucket = 0, slow = 1, hold = 0, cake = 0;
ride.start(START, 8);
race.begin(race.target(0));
const dt = 1 / 60;
const step = dt / 2;
for (let i = 0; i < 60 * 165; i++) {
  const t = i * dt;
  if (!i) events.push({ type: 'doors' });
  if (i <= 72 && i % 24 === 0) events.push({ type: 'count', n: (3 - i / 24) as 0 | 1 | 2 | 3 });
  if (i === 72) ride.launch('perfect');
  hold -= dt;
  slow = damp(slow, hold > 0 ? finish ? 0.3 : 0.42 : 1, hold > 0 ? 40 : 6, dt);
  const flow = dt * slow;
  const f = flight;
  if (finish) {
    end.update(flow, t, 0, false);
    if (t - finish > 10) break;
  } else if (i >= 72) {
    bucket += flow;
    while (bucket >= step) {
      bucket -= step;
      const c = handsOff ? still : pilot.update(f, ride.s, step, ride.light);
      if (!handsOff && pilot.calling) ride.call(t);
      ride.draft = race.draft;
      ride.step(step, c, t);
      if (hunt.run(step, ride.s, course.project(f.pos.x, f.pos.z, ride.s).across, f.speed) && f.mode !== 'crash') {
        ride.swallow();
        hunt.spare(ride.s);
      }
      race.run(ride.time, ride.s, f, step, f.mode === 'crash' || hunt.blind || cake > 0.5);
      if (course.finished(f.pos)) {
        finish = t;
        hold = 0.5;
        end.begin();
        break;
      }
    }
  }
  for (const e of ride.cues) {
    if (e.type === 'near' && e.gap < 0.35 && f.speed > 24) hold = 0.07;
    if (e.type === 'respawn') cake = 1;
    events.push(e);
  }
  ride.cues.length = 0;
  cake = f.mode === 'crash' ? 1 : Math.max(0, cake - dt * 0.95);
  const near = !finish && race.rival?.seen && race.rival.fray < 0.5 ? race.rival : null;
  const off = course.project(f.pos.x, f.pos.z, ride.s, 30).distance;
  frames.push({
    t, events: events.splice(0), finish: t === finish && t > 0,
    ghost: near && [near.pose.pos.x, near.pose.pos.y, near.pose.pos.z, near.state.speed, near.state.mode],
    mode: i < 72 ? 'wait' : f.mode, speed: i < 72 ? 0 : f.speed, steer: f.bank, slip: f.slip, load: f.load,
    hard: ride.s > 4420 ? 1 : lerp(0.42 + 0.19 * (noise1(f.pos.x * 0.013 + f.pos.z * 0.017, 4) + 1), 0.12, smoothstep(13, 24, off)),
    gap: f.sideGap, side: f.sideSign, tube: !!f.tube, light: ride.light, s: ride.s, night: end.dusk,
    slow, buried: Math.max(cake, end.white * 0.85), burn: saturate(ride.burning * 3), draft: race.draft, fear: hunt.near,
    yaw: f.heading, x: f.pos.x, y: f.pos.y + 1, z: f.pos.z,
  });
}
if (!finish) throw Error('Pilot did not finish');
console.log(JSON.stringify(frames));
