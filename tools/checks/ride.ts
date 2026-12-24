import { readFileSync } from 'node:fs';
import assert from 'node:assert/strict';
import { Vector3 } from 'three';
import { Game } from '../../src/game/game';
import { Gate, PACE } from '../../src/game/gate';
import { Lessons } from '../../src/game/lessons';
import { Hunt } from '../../src/game/hunt';
import { FINISH, SPLITS, START } from '../../src/game/course';
import { Epilogue } from '../../src/game/epilogue';
import { Pilot } from '../../src/game/pilot';
import { Ride, ROOF } from '../../src/game/ride';
import { Race, slump, type Trace, trace } from '../../src/game/race';
import { Retake, RUN_UP } from '../../src/game/retake';
import { half, LIPS } from '../../src/world/track';
import { BALES, BUS, HURDLES, LOG, PYLONS } from '../../src/world/hurdles';
import { clamp, wrapAngle } from '../../src/core/math';
import { ghostly } from '../../src/game/riders';
import { tip } from '../../src/game/tip';
import { told } from '../../src/ui/words';
import { pack, sharedTape } from '../../src/game/save';
import { Tape, TAPE_STEP } from '../../src/game/tape';
import { Flight } from '../../src/rider/flight';
import type { WallHit } from '../../src/world/obstacles';
import { Pose, PoseTrack } from '../../src/rider/pose';
import { dark } from '../pulse';
import { ground, course, field, obstacles, still, check, rivals, tapes, noop } from './base';

check('a lesson slows time once for each move, briefly, never in front of an obstacle', () => {
  const shown: (string | null)[] = [];
  const lessons = new Lessons((id) => shown.push(id));
  const f = { mode: 'air', altitude: 9, speed: 30, tube: null, pos: new Vector3(), vel: new Vector3(), field: { height: () => 0, roof: () => 0 } } as unknown as Flight;
  const ride = { s: 1960, time: 4, light: 0.4, pops: 0, calls: 0, tricks: new Set() } as unknown as Ride;
  lessons.begin(true, 2);
  lessons.update(0.1, f, { ...ride, s: PYLONS[0].s - 30 } as Ride, { ...still, steer: 1 });
  assert.equal(lessons.pace, 1);
  lessons.update(0.1, f, ride, still);
  assert.equal(shown.at(-1), 'dive');
  let slow = 0;
  for (let i = 0; i < 300; i++) {
    ride.time += 0.1 * lessons.pace;
    if (lessons.pace < 1) slow += 0.1;
    lessons.update(0.1, f, ride, still);
  }
  assert.ok(slow > 1.5 && slow < 2.6, `${slow.toFixed(1)} s of slow time`);
  assert.ok(shown.filter((id) => id === 'dive').length > 1, 'the words come back without the slow time');
  lessons.update(0.1, f, ride, { ...still, pitch: 1 });
  assert.notEqual(shown.at(-1), 'dive');
  lessons.begin(true, 2);
  lessons.update(0.1, f, { ...ride, s: 3700 } as Ride, still);
  assert.equal(shown.at(-1), null, 'no lesson after the rim');
});

check('one release at the start does one thing: it launches, and the jump lesson stays', () => {
  for (const late of [0, 0.06, 0.12, 0.19, 0.5]) {
    const ride = new Ride(new Flight(field, obstacles), course, dark, []);
    ride.start(START, 9);
    let top = 0;
    for (let t = 0; ride.s < ROOF; t += 1 / 120) {
      ride.step(1 / 120, { ...still, hold: t < late, released: t >= late && t < late + 1 / 120 }, t);
      top = Math.max(top, ride.flight.altitude);
    }
    assert.equal(ride.pops, 0, `${late} s: a jump under the roof`);
    assert.ok(top < 0.4, `${late} s: ${top.toFixed(2)} m up under the roof`);
  }
});

check('a wall costs the line, not half a minute', () => {
  for (const from of [2100, 2620, 3080, 3200, 3340]) {
    for (const side of [-1, 1]) {
      for (const steer of [0, side]) {
        const ride = new Ride(new Flight(field, obstacles), course, dark, []);
        const f = ride.flight;
        const p = course.at(from);
        const h = course.heading(from);
        ride.start(from, 11);
        f.reset(p.x + Math.cos(h) * side * (half(from) - 1.2), p.z + Math.sin(h) * side * (half(from) - 1.2), h + side * 0.4, 11);
        ride.time = 9;
        let slow = 0;
        for (let i = 0; i < 720; i++) {
          ride.step(1 / 120, { ...still, steer }, 0);
          if (f.speed < 9) slow += 1 / 120;
        }
        assert.ok(slow < 3, `s ${from}, side ${side}, steer ${steer}: ${slow.toFixed(1)} s below 9 m/s`);
      }
    }
  }
});

check('a rider who slides along the wall passes the opening at the ramp', () => {
  for (const speed of [22, 28, 34, 42]) {
    for (const from of [2330, 2354, 2372]) {
      for (let angle = -0.12; angle <= 0; angle += 0.012) {
        const ride = new Ride(new Flight(field, obstacles), course, dark, []);
        const p = course.at(from);
        const h = course.heading(from);
        const out = half(from) - 1.2;
        ride.start(from, speed);
        ride.flight.reset(p.x - Math.cos(h) * out, p.z - Math.sin(h) * out, h + angle, speed);
        while (ride.time < 6 && ride.s < 2440) ride.step(1 / 120, still, ride.time);
        assert.ok(ride.s >= 2440 && !ride.crashes, `s ${from}, ${speed} m/s, ${angle.toFixed(3)} rad stops at ${ride.s.toFixed(0)}`);
      }
    }
  }
});

check('after a fall a rider without hands meets nothing solid for 2.5 s, at every 20 m', () => {
  const struck: string[] = [];
  for (let s = START + 12; s < FINISH - 30; s += 20) {
    const ride = new Ride(new Flight(field, obstacles), course, dark, []);
    const f = ride.flight;
    ride.start(s, 15);
    ride.time = 9;
    ride.swallow();
    ride.cues.length = 0;
    for (let t = 0; t < 2.5 && !course.finished(f.pos); t += 1 / 120) {
      ride.step(1 / 120, still, t);
      const hit = ride.cues.find((c) => c.type === 'respawn' || (c.type === 'ride' && (['crash', 'glance', 'burst', 'wallOn'].includes(c.event.type) || c.event.label === 'net')));
      ride.cues.length = 0;
      if (!hit && !f.rubbing) continue;
      struck.push(`s ${s}: ${hit?.type === 'ride' ? hit.event.label : 'rub'} at ${ride.s.toFixed(0)} after ${t.toFixed(1)} s`);
      break;
    }
  }
  assert.equal(struck.length, 0, struck.join('; '));
});

check('a net holds the rider, keeps the speed along it and leaves him within 35 degrees of the course', () => {
  for (const [s, side] of [[1976, 1], [2268, -1], [2337, 1], [2572, 1], [3446, 1], [3457, -1], [3854, 1], [4490, -1], [4490, 1]]) {
    for (const speed of [16, 29]) for (const angle of [0.1, 0.35, 1]) {
      const ride = new Ride(new Flight(field, obstacles), course, dark, []);
      const f = ride.flight;
      const p = course.at(s);
      const h = course.heading(s);
      const line = half(s) - 0.53;
      ride.start(s, speed);
      f.reset(p.x + Math.cos(h) * side * (line - 1.3), p.z + Math.sin(h) * side * (line - 1.3), h + side * angle, speed);
      let held = false;
      const name = `s ${s}, side ${side}, ${speed} m/s, ${angle} rad`;
      for (let i = 0; i < 60; i++) {
        ride.step(1 / 120, still, 0);
        held ||= ride.cues.some((c) => c.type === 'ride' && c.event.label === 'net');
        assert.ok(ride.across * side < half(ride.s) - 0.53 + 1.3 || f.altitude > 1.2, `${name}: through the net`);
        if (held) assert.ok(Math.abs(wrapAngle(f.heading - course.heading(ride.s))) < 0.7, `${name}: turned round`);
      }
      if (held && angle < 0.2) assert.ok(f.speed > speed * 0.85, `${name}: ${f.speed.toFixed(1)} m/s left`);
    }
  }
});

check('a trick is taught once, only with room for it, and never after it was done', () => {
  const shown: (string | null)[] = [];
  const lessons = new Lessons((id) => shown.push(id));
  const f = { mode: 'air', altitude: 3, speed: 30, tube: null, trick: null, pos: new Vector3(0, 3, 0), vel: new Vector3(), field: { height: () => 0, roof: () => 0 } } as unknown as Flight;
  const ride = { s: 1960, time: 4, light: 0.4, pops: 1, calls: 1, tricks: new Set() } as unknown as Ride;
  const ride20 = () => {
    for (let i = 0; i < 200; i++) {
      ride.time += 0.1;
      lessons.update(0.1, f, ride, still);
    }
  };
  lessons.begin(true, 0);
  ride20();
  assert.ok(!shown.includes('roll') && !shown.includes('loop'), 'taught too low');
  Object.assign(f, { altitude: 20, pos: new Vector3(0, 20, 0) });
  ride20();
  assert.deepEqual(['roll', 'loop'].map((id) => shown.filter((x) => x === id).length), [1, 1]);
});

check('a wall that is touched pays nothing', () => {
  const ride = new Ride(new Flight(field, obstacles), course, dark, []);
  const f = ride.flight;
  const p = course.at(2100);
  const h = course.heading(2100);
  ride.start(2100, 32);
  f.reset(p.x + Math.cos(h) * (half(2100) - 1), p.z + Math.sin(h) * (half(2100) - 1), h + 0.25, 32);
  let rubbed = 0;
  for (let i = 0; i < 120; i++) {
    ride.step(1 / 120, { ...still, steer: 1 }, 0);
    if (!f.rubbing) continue;
    rubbed++;
    assert.equal(f.thin, 0);
    assert.equal(f.edge, 0);
  }
  assert.ok(rubbed > 20 && f.speed < 30, `${rubbed} steps at the wall, ${f.speed.toFixed(1)} m/s after it`);
});

check('a clean bend throws the rider out, and swinging on a straight does not', () => {
  const kicks = (bend: number, steer: (time: number) => number) => {
    const f = new Flight(field, obstacles);
    const p = course.at(1895);
    f.reset(p.x, p.z, course.heading(1895), 25);
    f.guide.bend = bend;
    let count = 0;
    for (let i = 0; i < 240; i++) {
      f.push = 0;
      f.step(1 / 120, { ...still, steer: steer(i / 120) });
      count += f.events.filter((e) => e.type === 'carve').length;
      f.events.length = 0;
    }
    return count;
  };
  assert.equal(kicks(0.015, (t) => (t < 0.9 ? 1 : 0)), 1);
  assert.equal(kicks(-0.015, (t) => (t < 0.9 ? 1 : 0)), 0);
  assert.equal(kicks(0, (t) => Math.sign(Math.sin(t * 9))), 0);
});

check('a shared run keeps its exact time', () => {
  const tape = new Tape();
  for (let i = 0; i <= 74; i++) tape.add({ pos: { x: i, y: 0, z: 0 }, bank: 0, mode: 'snow', trick: null });
  tape.close({ pos: { x: 75, y: 0, z: 0 }, bank: 0, mode: 'snow', trick: null }, 7.437);
  assert.ok(Math.abs(sharedTape(`#r=${pack(tape.encode())}`)!.duration - 7.437) < 0.001);
});

check('a rescue gives no reward', () => {
  const seen: number[] = [];
  const race = new Race(rivals, course, field, (r) => seen.push(r.bib));
  const me = new Flight(field, obstacles);
  const rival = race.ladder[2];
  const at = (s: number, blind: boolean) => race.run(rival.timeAt(3900), s, me, 0.1, blind);
  race.begin(rival);
  at(3930, false);
  assert.deepEqual(seen, [rival.bib]);
  seen.length = 0;
  race.begin(rival);
  for (const s of [3880, 3915, 3880, 3930]) at(s, true);
  at(3930, false);
  assert.deepEqual(seen, []);
});

check('the worst part starts again from the recorded entry, with the others in their places', () => {
  const race = new Race(rivals, course, field, () => {});
  const rival = race.ladder[2];
  const own = tapes[1].tape;
  const stations = trace(own, course);
  const timeAt = (s: number) => stations.findIndex((at) => at >= s) * TAPE_STEP;
  const marks = SPLITS.map(({ s }) => (s === FINISH ? own.duration : timeAt(s)));
  const loss = race.loss(marks, race.parts(marks, rival))!;
  assert.ok(loss.from >= START && loss.to > loss.from && Math.abs(loss.took - (marks[SPLITS.findIndex((s) => s.name === loss.name)] - loss.clock)) < 1e-9);
  const part = { ...loss, from: 3480, to: 3900, clock: timeAt(3480), took: timeAt(3900) - timeAt(3480) };
  const pose = new Pose();
  const vel = new Vector3();
  own.read(part.clock - RUN_UP.least, pose, vel);
  const ride = new Ride(new Flight(field, obstacles), course, dark, []);
  ride.resume(part.clock - RUN_UP.least, pose, vel, part.from);
  assert.ok(ride.s < part.from && ride.s > part.from - 90, `starts at ${ride.s}`);
  assert.ok(ride.flight.pos.distanceTo(pose.pos) < 0.5);
  pose.pos.y = field.height(pose.pos.x, pose.pos.z) + 0.3;
  vel.set(Math.sin(pose.heading) * 32, -21, -Math.cos(pose.heading) * 32);
  ride.resume(part.clock - RUN_UP.least, pose, vel, part.from, true);
  assert.equal(ride.flight.mode, 'air');
  assert.ok(ride.flight.vel.distanceTo(vel) < 1e-8);
  assert.ok(Math.abs(ride.flight.altitude - 0.3) < 1e-8);
  assert.ok(Math.abs(ride.flight.climb - Math.atan2(-21, 32)) < 1e-8);
  ride.resume(part.clock - RUN_UP.least, pose, vel.set(0, 0, 0), part.from, true);
  assert.ok(Math.abs(ride.flight.vel.length() - 16) < 1e-8);
  race.begin(race.runner(own));
  race.run(ride.time, ride.s + 40, ride.flight, 0.1);
  assert.ok(ghostly(race.rival!.bib));
  const retake = new Retake(part);
  assert.equal(retake.update(part.from, part.clock, false), null);
  assert.equal(retake.update(part.to - 1, part.clock + 9, false), null);
  assert.ok(Math.abs(retake.update(part.to, part.clock + 10, false)! - (10 - part.took)) < 1e-9);
  assert.equal(retake.update(part.to + 9, part.clock + 11, false), null);
});

check('the results name the part of the course that cost most', () => {
  const race = new Race(rivals, course, field, () => {});
  const rival = race.ladder[2];
  const marks = SPLITS.map(({ s }, i) => rival.timeAt(s) + (i > 0 ? 3 : 0) + (i > 2 ? 0.4 : 0));
  const parts = race.parts(marks, rival);
  const loss = race.loss(marks, parts)!;
  assert.equal(loss.name, SPLITS[1].name);
  assert.ok(Math.abs(loss.by - 3) < 0.01, `${loss.by}`);
  assert.ok(Math.abs(parts.reduce((sum, by) => sum + by, 0) - (marks.at(-1)! - rival.time)) < 1e-9);
  assert.deepEqual(parts.map((by) => by > 0.01), [false, true, false, true, false, false]);
  const gaps: Trace = Array.from({ length: 400 }, (_, i) => [2300 + i * 3, i > 142 ? Math.min(2, (i - 142) / 10) : 0]);
  const drop = slump(gaps, { ...loss, from: 2250, to: 3480 })!;
  assert.ok(Math.abs(drop.by - 2) < 0.01 && Math.abs(drop.s - 2752) < 60, `${drop.by} at ${drop.s}`);
  const tie = race.ladder[1];
  const even = SPLITS.map(({ s }) => s === FINISH ? tie.time : tie.timeAt(s));
  assert.equal(race.loss(even, race.parts(even, tie)), null);
  const lake = new Retake({ ...loss, from: 4270, to: FINISH });
  lake.update(4270, 70, false);
  assert.equal(lake.update(FINISH, 79, false), null);
  assert.ok(Math.abs(lake.update(FINISH, 80, true)! - (10 - loss.took)) < 1e-9);
});

check('the tip names the hit and the free side', () => {
  const race = new Race(rivals, course, field, noop);
  const rival = race.ladder[2];
  const blow = Math.round(rival.timeAt(2500) / TAPE_STEP);
  const tape = new Tape();
  const p = new Vector3();
  let u = 0;
  for (let i = 0; u < rival.tape.count - 1; i++) {
    const at = Math.floor(u);
    rival.tape.point(at, p).lerp(rival.tape.point(at + 1, new Vector3()), u - at);
    const heading = course.heading(rival.stations[at]);
    const aside = Math.abs(i - blow) < 20 ? 3 : 0;
    tape.add({ pos: { x: p.x + Math.cos(heading) * aside, y: p.y, z: p.z + Math.sin(heading) * aside }, bank: 0, mode: 'snow', trick: null });
    u += i >= blow && i < blow + 20 ? 0.3 : 1;
  }
  const own = race.runner(tape);
  const drop = { s: 2500, time: (blow + 10) * TAPE_STEP, gap: 1, by: 1 };
  const found = tip(own, rival, course, drop, [{ time: 3, what: 'wall' }, { time: blow * TAPE_STEP, what: 'tree' }]);
  assert.deepEqual([found.cause, found.at, found.way], ['hit', 'tree', 'left']);
  assert.ok(Math.abs(found.s - 2500) < 12, `${found.s}`);
  assert.match(told(found, 'Your rival', (v) => `${Math.round(v * 3.6)} km/h`), /^You hit a tree at \d+ km\/h\. Keep left\.$/);
  const same = tip(rival, rival, course, drop, []);
  assert.deepEqual([same.cause, Math.round(same.faster)], ['line', 0]);
});

check('one release never beats Easy at any refresh rate, steering alone beats it', () => {
  const race = new Race(rivals, course, field, noop);
  const raceTime = (hz: number, steer: boolean) => {
    const f = new Flight(field, obstacles);
    const ride = new Ride(f, course, dark, []);
    const gate = new Gate(noop);
    const c = { ...still, hold: true };
    const input = { buttons: noop, controls: c, poll: () => c, consume: () => { c.released = false; } };
    const stage = {
      input, save: { runs: 9, time: 0 }, post: { lens: { cake: { value: 0 } } }, smoke: { update: noop, stop: noop, leave: noop },
      blast: { update: noop, send: noop, clear: noop },
      world: { lamps: {}, env: { shelter: 1 }, props: { course: { start: { doors: noop, lamps: noop } } } },
      ui: { prompt: noop, ride: noop, launch: { countdown: noop }, pass: noop, part: noop }, sound: { phase: noop, ghost: noop, cue: noop },
    };
    const game = Object.assign(Object.create(Game.prototype), {
      stage, course, race, ride, flight: f, gate, hunt: new Hunt(null), tape: new Tape(), track: new PoseTrack(), marks: [], hits: [],
      phase: 'gate', now: 0, slow: 1, slowHold: 0, bucket: 0, blind: 0,
      lessons: { begin: noop, update: noop, pace: 1 },
      show: { leave: noop, wait: noop, crust: { update: noop }, frame() { ride.cues.length = 0; } },
      finish() { this.phase = 'end'; },
    });
    ride.start(START, 0);
    f.hold();
    race.begin(null);
    gate.begin(true, PACE.again);
    while (game.phase === 'gate' && game.now < 4) game.update(1 / hz);
    c.hold = false;
    c.released = true;
    const pilot = new Pilot(course);
    while (game.phase === 'ride' && ride.time < 180) {
      if (steer) c.steer = pilot.update(f, ride.s, 1 / hz, ride.light).steer;
      game.update(1 / hz);
    }
    assert.ok(course.finished(f.pos));
    assert.equal(ride.time < race.ladder[0].time, steer);
    return ride.time;
  };
  const times = [20, 30, 60].map((hz) => raceTime(hz, false));
  assert.ok(times[0] > 110 && new Set(times).size === 1, times.join(', '));
  assert.ok(raceTime(60, true) < 108);
});

check('without hands the rider comes last, and a rider far off the course comes back', () => {
  const ride = new Ride(new Flight(field, obstacles), course, dark, []);
  const f = ride.flight;
  ride.start(START, 9);
  const stuck = 260;
  while (ride.time < stuck && !course.finished(f.pos)) ride.step(1 / 120, still, ride.time);
  assert.ok(ride.time > 110 && ride.time < stuck, `without hands ${ride.time.toFixed(1)} s`);
  for (const speed of [9, 12, 16]) {
    let furthest = 0;
    let where = 0;
    ride.start(START, speed);
    while (ride.time < 180 && !course.finished(f.pos)) {
      ride.step(1 / 120, still, ride.time);
      if (Math.abs(ride.across) - half(ride.s) <= furthest) continue;
      furthest = Math.abs(ride.across) - half(ride.s);
      where = ride.s;
    }
    assert.ok(furthest < 45, `a start at ${speed} m/s drifts ${furthest.toFixed(1)} m past the edge at ${where.toFixed(0)}`);
  }
  for (const s of [2100, 2300, 3100, 4000]) {
    for (const side of [-1, 1]) {
      ride.start(s, 20);
      const h = course.heading(s);
      f.reset(f.pos.x + Math.cos(h) * side * 34, f.pos.z + Math.sin(h) * side * 34, h + side * 0.6, 20);
      let away = 0;
      while (away < 12 && (away < 1 || course.project(f.pos.x, f.pos.z, ride.s).distance > 12)) {
        ride.step(1 / 120, still, ride.time);
        away += 1 / 120;
      }
      assert.ok(away < 10, `s ${s}, side ${side}: ${away.toFixed(1)} s off the course`);
    }
  }
});

const drive = (from: number, to: number, speed: number, across: number, pitch: number, see: (ride: Ride) => void = () => {}) => {
  const ride = new Ride(new Flight(field, obstacles), course, dark, []);
  const f = ride.flight;
  ride.start(from, speed);
  while (ride.s < to && ride.time < 9) {
    const aim = course.at(ride.s + 18);
    const h = course.heading(ride.s + 18);
    const error = wrapAngle(Math.atan2(aim.x + Math.cos(h) * across - f.pos.x, -(aim.z + Math.sin(h) * across - f.pos.z)) - Math.atan2(f.vel.x, -f.vel.z));
    ride.step(1 / 120, { ...still, steer: clamp((error * 2 * f.speed) / 18, -1, 1), pitch: f.mode === 'air' ? pitch : 0 }, ride.time);
    see(ride);
  }
  return ride;
};

check('dives ride or clear the arch, and low entries follow the bore with the right clearance', () => {
  const k = obstacles.tubes[0];
  let rode = 0;
  for (const s of [2433, 2436, 2400]) for (const offset of [0, 4]) for (const speed of [24, 36, 48]) {
    const f = new Flight(field, obstacles);
    const ride = new Ride(f, course, dark, []);
    ride.start(s, speed);
    const h = course.heading(s);
    const low = s === 2400;
    f.reset(f.pos.x + Math.cos(h) * offset, f.pos.z + Math.sin(h) * offset, h, speed, low ? 0 : 17);
    const c = { ...still, pitch: low ? 0 : 1 };
    let touched = false, through = false;
    while (ride.s < 2520 && ride.time < 7) {
      const { x, z } = f.pos;
      ride.step(1 / 120, c, ride.time);
      const a = (f.pos.x - k.x) * k.dx + (f.pos.z - k.z) * k.dz;
      if (a < 0 || a > k.length) continue;
      const side = (f.pos.x - k.x) * -k.dz + (f.pos.z - k.z) * k.dx;
      const height = f.pos.y - k.y0 - k.slope * a;
      if (low) {
        const gap = k.radius - 0.9 - Math.hypot(side, height + 0.9 - k.lift);
        if (f.tube && a > 50 && gap > 0 && Math.abs(f.sideGap - gap) < 0.01 && f.sideSign === Math.sign(side)) through = true;
      } else {
        assert.equal(f.tube, null);
        if (Math.abs(side) <= 8) assert.ok(height >= 6.74, `through roof from ${s} +${offset} at ${speed}`);
        assert.ok(Math.abs((f.pos.x - x) * -k.dz + (f.pos.z - z) * k.dx) < 0.22);
        if (f.altitude < 0.1 && height > 6.74 && f.sideGap < 0.1) touched = true;
      }
    }
    assert.ok(ride.s >= 2520 && !ride.rescues, `from ${s} +${offset} at ${speed}: ${ride.s.toFixed(0)}, ${ride.rescues} rescues`);
    if (low) assert.ok(through, `no bore from ${s} +${offset} at ${speed}`);
    else if (touched && ride.light > 0) rode++;
  }
  assert.ok(rode >= 6, `${rode} of 12 dives ride the arch`);
});

check('the spruces leave both boards visible down the line before the log', () => {
  const s = LOG.s - 28;
  const eye = course.at(s - 20);
  const board = course.at(s);
  const h = course.heading(s);
  for (const sign of [-1, 1]) {
    const dx = board.x + Math.cos(h) * sign * (half(s) - 0.69) - eye.x;
    const dz = board.z + Math.sin(h) * sign * (half(s) - 0.69) - eye.z;
    for (const tree of ground.trees) {
      const x = tree.x - eye.x, z = tree.z - eye.z;
      if (Math.abs(x) > 35 || Math.abs(z) > 35) continue;
      const t = clamp((x * dx + z * dz) / (dx * dx + dz * dz), 0, 1);
      assert.ok(Math.hypot(x - t * dx, z - t * dz) > tree.height * 0.32, `branch at ${tree.x}, ${tree.z}`);
    }
  }
});

check('each choice can be ridden on every sure side, slow and fast', () => {
  const failed: string[] = [];
  for (const { s, length, lanes, sure } of HURDLES) {
    const from = Math.max(s - 60, ...HURDLES.filter((h) => h.s > s - 60 && h.s < s - 40).map((h) => h.s + h.length + 4));
    for (const lane of lanes.slice(0, sure)) {
      for (const speed of [24, 34]) if (drive(from, s + length + 6, speed, lane, 0.6).crashes) failed.push(`s ${s}, lane ${lane}, ${speed} m/s`);
    }
  }
  assert.equal(failed.length, 0, failed.join('; '));
});

check('the ramp carries the rider over the bus without a key', () => {
  const leaps = (ride: Ride) => ride.cues.filter((c) => c.type === 'leap').length;
  for (const speed of [17, 22, 28, 34, 40]) {
    const ride = drive(2960, 3030, speed, BUS.lanes[0], 0);
    assert.equal(leaps(ride), 1, `${speed} m/s`);
    assert.equal(ride.crashes, 0);
  }
  assert.equal(leaps(drive(2994, 3030, 7, BUS.lanes[0], 0)), 0, 'a slow rider who hits the bus is paid');
  for (const lane of BUS.lanes.slice(1)) assert.equal(leaps(drive(2960, 3030, 30, lane, 0)), 0, 'a rider beside the bus is paid');
});

check('one strike of the bales costs one time, and a hard landing has no step', () => {
  const ride = new Ride(new Flight(field, obstacles), course, dark, []);
  const f = ride.flight;
  ride.start(BALES.s - 14, 38);
  let before = 0;
  let burst = 0;
  while (ride.s < BALES.s + 6) {
    if (!burst) before = f.speed;
    ride.step(1 / 120, still, ride.time);
    burst = ride.cues.filter((c) => c.type === 'burst').length;
  }
  assert.ok(burst > 2 && f.speed > before * 0.62, `${burst} bales, ${before.toFixed(1)} to ${f.speed.toFixed(1)} m/s`);
  const land = (sink: number) => {
    const at = course.at(4460);
    f.reset(at.x, at.z, course.heading(4460), 35, 1);
    f.vel.y = -sink;
    const start = f.vel.length();
    while (f.mode === 'air') f.step(1 / 120, still);
    return f.vel.length() / start;
  };
  for (let sink = 8; sink < 26; sink += 0.25) assert.ok(Math.abs(land(sink) - land(sink + 0.25)) < 0.03, `a step at ${sink} m/s`);
});

check('every lip throws the rider into the air', () => {
  for (const { s } of LIPS) {
    let aloft = 0;
    let high = 0;
    drive(s - 45, s + 60, 30, 0, 0, ({ flight, s: at }) => {
      if (at < s - 4 || flight.mode !== 'air') return;
      aloft += 1 / 120;
      high = Math.max(high, flight.altitude);
    });
    assert.ok(aloft > 0.7 && high > 1.2, `lip ${s}: ${aloft.toFixed(2)} s, ${high.toFixed(1)} m`);
  }
});

check('the ghosts take a side and touch nothing', () => {
  const p = new Vector3();
  const q = new Vector3();
  const struck = new Set<string>();
  for (const { bib, tape } of tapes) {
    for (let i = 1; i < tape.count; i++) {
      tape.point(i - 1, q);
      tape.point(i, p);
      for (let k = 0; k < 4; k++) {
        const at = q.clone().lerp(p, k / 4);
        obstacles.forPosts(at.x, at.z, 3, (post, d) => {
          if (['pylon', 'stone', 'ice', 'bale'].includes(post.kind) && d < post.trunk + 0.2 && at.y < post.y0 + post.height) struck.add(`bib ${bib}: ${post.kind}`);
        });
      }
    }
  }
  assert.equal(struck.size, 0, [...struck].join('; '));
});

check('a rider who stays low beats the same rider who only steers', () => {
  const seeds = [1, 4, 10];
  const mean = (low: boolean) => {
    let sum = 0;
    for (const seed of seeds) {
      const ride = new Ride(new Flight(field, obstacles), course, dark, []);
      const pilot = new Pilot(course, { bold: 0.6, drift: 0.2, seed, height: 1.4, burn: 0.6 });
      ride.start(START, 9);
      while (ride.time < 120 && !course.finished(ride.flight.pos)) {
        const c = pilot.update(ride.flight, ride.s, 1 / 120, ride.light);
        ride.step(1 / 120, low ? c : { ...still, steer: c.steer }, ride.time);
      }
      sum += ride.time;
    }
    return sum / seeds.length;
  };
  const [low, high] = [mean(true), mean(false)];
  assert.ok(high > low + 3, `${low.toFixed(1)} s low, ${high.toFixed(1)} s high`);
});

check('restart gives the same run again', () => {
  const run = () => {
    const f = new Flight(field, obstacles);
    const ride = new Ride(f, course, dark, []);
    const out: number[] = [];
    for (let round = 0; round < 2; round++) {
      const pilot = new Pilot(course);
      ride.start(START, 8);
      for (let i = 0; i < 120 * 12; i++) ride.step(1 / 120, pilot.update(f, ride.s, 1 / 120), i / 120);
      out.push(f.pos.x, f.pos.y, f.pos.z, f.speed, ride.light);
    }
    return out;
  };
  const r = run();
  for (let i = 0; i < 5; i++) assert.equal(r[i], r[i + 5]);
});

check('a rescue near the finish measures progress from the new start', () => {
  const f = new Flight(field, obstacles);
  const ride = new Ride(f, course, dark, []);
  ride.start(FINISH - 1, 20);
  ride.swallow();
  while (ride.time < 4 && !course.finished(f.pos)) ride.step(1 / 120, still, ride.time);
  assert.ok(course.finished(f.pos));
  assert.equal(ride.rescues, 1);
});

check('a rider who makes no way returns to the line', () => {
  const ride = new Ride(new Flight(field, obstacles), course, dark, []);
  ride.start(2760, 34);
  let returns = 0;
  for (let i = 0; i < 120 * 9; i++) {
    ride.flight.vel.set(0, 0, 0);
    ride.step(1 / 120, still, i / 120);
    returns += ride.cues.filter((c) => c.type === 'respawn').length;
    ride.cues.length = 0;
  }
  assert.ok(returns > 0, 'no return');
});

check('a rider who hangs in the air at a wall returns to the line, also with the brake held', () => {
  const ride = new Ride(new Flight(field, obstacles), course, dark, []);
  ride.start(2760, 34);
  const { pos } = ride.flight;
  const { x, z } = pos;
  const y = pos.y + 3;
  let returns = 0;
  for (let i = 0; i < 120 * 9 && !returns; i++) {
    pos.set(x, y, z);
    ride.step(1 / 120, { ...still, pitch: -1 }, i / 120);
    returns += ride.cues.filter((c) => c.type === 'respawn').length;
    ride.cues.length = 0;
  }
  assert.ok(returns > 0, 'no return');
});

check('a rider who gives no input finishes behind the slowest rival', () => {
  const slowest = Math.max(...rivals.map((r) => r.time));
  const ride = new Ride(new Flight(field, obstacles), course, dark, []);
  ride.start(START, 9);
  ride.launch('good');
  while (ride.time < slowest && !course.finished(ride.flight.pos)) ride.step(1 / 120, still, ride.time);
  assert.ok(!course.finished(ride.flight.pos), `finished after ${ride.time.toFixed(1)} s, the slowest rival needs ${slowest}`);
});

check('far from every surface nothing pushes the rider', () => {
  const f = new Flight(field, obstacles);
  const p = course.at(2060);
  f.reset(p.x, p.z, course.heading(2060), 30, 60);
  let e = 0.5 * f.speed ** 2 + 9.81 * f.pos.y;
  for (let i = 0; i < 120 * 3; i++) {
    f.step(1 / 120, { ...still, pitch: i % 120 > 60 ? -0.4 : 0.1 });
    const now = 0.5 * f.vel.lengthSq() + 9.81 * f.pos.y;
    assert.ok(now < e + 1.2, `gain ${now - e} at ${i / 120}`);
    e = now;
  }
});

check('the rider cannot fly through a balcony', () => {
  const { modules } = JSON.parse(readFileSync('public/data/village.json', 'utf8'));
  const kit = new Float32Array(readFileSync('public/data/village_kit.bin').buffer);
  const hit = {} as WallHit;
  let open = 0;
  let all = 0;
  for (const name of ['balc_plank', 'balc_dark', 'balc_slat', 'balc_angled', 'french_solid', 'gallery']) {
    const { offset, count } = modules[name];
    for (let i = offset * 8; i < (offset + count) * 8; i += 8) {
      const [x, y, z, yaw] = kit.subarray(i, i + 4);
      all++;
      if (!obstacles.nearestWall(x + Math.sin(yaw) * 1.6, y + 0.6, z + Math.cos(yaw) * 1.6, 0.9, hit)) open++;
    }
  }
  assert.ok(open < all * 0.02, `${open} of ${all} balconies are open`);
});

check('take-off drops the load below half a g within a third of a second', () => {
  const f = new Flight(field, obstacles);
  const p = course.at(2060);
  f.reset(p.x, p.z, course.heading(2060), 30);
  for (let i = 0; i < 80; i++) f.step(1 / 120, { ...still, hold: true });
  f.step(1 / 120, { ...still, released: true });
  assert.equal(f.mode, 'air');
  let low = 9;
  for (let i = 0; i < 40; i++) {
    f.step(1 / 120, still);
    low = Math.min(low, f.load);
  }
  assert.ok(low < 0.5, `load ${low}`);
});

check('the line, the splits and the finish are in order', () => {
  const marks = [START, ...SPLITS.map((s) => s.s)];
  for (let i = 1; i < marks.length; i++) assert.ok(marks[i] > marks[i - 1]);
  assert.ok(!course.finished(course.at(FINISH - 30)));
  assert.ok(course.finished(course.at(FINISH + 5)));
});

check('the front advances throughout the last turn and reaches the rider under cover at every frame rate', () => {
  for (const fps of [24, 60, 144]) {
    const flight = new Flight(field, obstacles);
    const ride = new Ride(flight, course, dark, []);
    const eyes = { gaze: { yaw: 0, pitch: 0, weight: 0 } };
    let progress = 0, reached = false;
    const fall = {
      engulf(white: number, approach: number) {
        assert.ok(approach >= progress && approach <= 1);
        if (white > 0 && white < 0.416) assert.ok(approach > progress);
        if (!reached && approach === 1) {
          assert.ok(white >= 0.416 && white < 0.45);
          reached = true;
        }
        progress = approach;
      },
    };
    const end = new Epilogue(flight, ride, eyes as never, {} as never, fall as never, () => {}, () => {});
    flight.reset(-850, -563, -1.4, 18);
    end.begin();
    for (let i = 0; i < fps * 4; i++) {
      end.update(1 / fps, i / fps, 0, false);
      if (i + 1 === fps * 1.5) assert.ok(progress > 0.1 && progress < 0.45);
    }
    assert.ok(reached);
  }
});

check('the cloud lifts the rider above the valley, then the results come', () => {
  const flight = new Flight(field, obstacles);
  const ride = new Ride(flight, course, dark, []);
  flight.reset(-850, -563, -1.4, 18);
  let shown = false;
  const eyes = { gaze: { yaw: 0, pitch: 0, weight: 0 } };
  const end = new Epilogue(flight, ride, eyes as never, { count: 9, litCount: 3 } as never, null, () => {}, () => (shown = true));
  end.begin();
  let top = 0;
  for (let i = 0; i < 60 * 90 && !shown; i++) {
    const { altitude, pos: { y } } = flight;
    end.update(1 / 60, i / 60, 0, false);
    if (altitude > 200) assert.ok(flight.pos.y >= y - 0.01, `sinks at ${(i / 60).toFixed(1)}`);
    top = Math.max(top, flight.altitude);
  }
  assert.ok(shown && top > 300, `results ${shown}, top ${top}`);
});
