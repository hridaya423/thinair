import assert from 'node:assert/strict';
import { Vector3 } from 'three';
import { Game } from '../../src/game/game';
import { BAY } from '../../src/world/course/bay';
import { Contact, solid } from '../../src/world/course/contacts';
import { Gate } from '../../src/game/gate';
import { Hunt } from '../../src/game/hunt';
import { FINISH, START } from '../../src/game/course';
import { Ride } from '../../src/game/ride';
import { Race } from '../../src/game/race';
import { LEVELS, OWN, SHARED } from '../../src/game/riders';
import { pack } from '../../src/game/save';
import { Tape, TAPE_STEP } from '../../src/game/tape';
import { Flight } from '../../src/rider/flight';
import { Pose, PoseTrack } from '../../src/rider/pose';
import { Tips } from '../../src/rider/sail';
import { dark } from '../pulse';
import { ground, course, field, obstacles, still, check, rivals, tapes, noop } from './base';

check('the rivals finish in order, each one faster by a step that can be learned', () => {
  assert.deepEqual(tapes.map((t) => t.bib), LEVELS.map((_, i) => i + 1));
  const p = new Vector3();
  let last = 160;
  for (const { bib, tape } of tapes) {
    const time = tape.duration;
    assert.ok(time < last - 2.5 && time > last - 60 && time > 70, `bib ${bib} takes ${time}`);
    last = time;
    assert.ok(course.finished(tape.point(tape.count - 1, p)), `bib ${bib} does not finish`);
    for (let i = 0; i < tape.count; i++) assert.notEqual(tape.mode(i), 'crash');
  }
});

check('the ghosts stay above the snow and move without jumps', () => {
  const pose = new Pose();
  const vel = new Vector3();
  const last = new Vector3();
  for (const { bib, tape } of tapes) {
    tape.read(0, pose, vel);
    last.copy(pose.pos);
    for (let s = 1 / 60; s < tape.duration; s += 1 / 60) {
      tape.read(s, pose, vel);
      assert.ok(pose.pos.y > field.height(pose.pos.x, pose.pos.z) - 1.2, `bib ${bib} is below the snow at ${s.toFixed(2)}`);
      assert.ok(pose.pos.distanceTo(last) < 1.6, `bib ${bib} jumps at ${s.toFixed(2)}`);
      last.copy(pose.pos);
    }
  }
});

check('rival boot clearance follows the terrain even when landing between two tape samples', () => {
  const race = new Race(rivals, course, field, noop);
  const me = new Flight(field, obstacles);
  for (const runner of race.ladder) {
    runner.begin();
    assert.equal(runner.state.field, field);
    let low = 0, high = 0, touch = 0;
    for (let time = 0; time < runner.time; time += 1 / 30) {
      runner.run(time, START, me, 1 / 30);
      const { x, y, z } = runner.pose.pos;
      const gap = y - field.height(x, z);
      assert.equal(runner.state.altitude, gap);
      if (runner.state.mode !== 'air') continue;
      if (gap < 0.8) low++;
      if (gap > 3) high++;
      if (runner.state.landing) touch++;
    }
    assert.ok(low && high && touch);
  }
});

check('a brake loads only its own wingtip and the cloth settles identically after reset', () => {
  const cloth = new Tips(), free = new Tips();
  const pull = (hz: number) => {
    for (let i = 0; i < hz; i++) {
      cloth.update(1 / hz, 5, 1, -1, 4, 1, 1, 0);
      free.update(1 / hz, 5, 1, -1, 4, 1, 0, 0);
      assert.equal(cloth.right.value, free.right.value);
      assert.ok(Math.abs(cloth.left.value) < 0.24);
    }
    return cloth.left.value - free.left.value;
  };
  const deflection = pull(60);
  assert.ok(deflection > 0.12 && deflection < 0.13);
  cloth.reset();
  free.reset();
  assert.equal(cloth.left.velocity, 0);
  assert.equal(cloth.right.value, 0);
  assert.equal(pull(30), deflection);
});

check('the ghosts pass no trunk', () => {
  const p = new Vector3();
  const struck = new Set<string>();
  const cell = (x: number, z: number) => `${Math.floor(x / 4)},${Math.floor(z / 4)}`;
  const near = new Map<string, Set<(typeof ground.trees)[number]>>();
  for (const tree of ground.trees) {
    const reach = 0.5 + tree.height * 0.012;
    assert.ok(reach < 2);
    for (const dx of [-reach, reach]) {
      for (const dz of [-reach, reach]) {
        const at = cell(tree.x + dx, tree.z + dz);
        near.set(at, (near.get(at) ?? new Set()).add(tree));
      }
    }
  }
  for (const { bib, tape } of tapes) {
    for (let i = 0; i < tape.count; i++) {
      tape.point(i, p);
      for (const tree of near.get(cell(p.x, p.z)) ?? []) {
        if (Math.hypot(tree.x - p.x, tree.z - p.z) < 0.5 + tree.height * 0.012 && p.y < tree.y + tree.height) struck.add(`bib ${bib} at ${(i * TAPE_STEP).toFixed(1)} s`);
      }
    }
  }
  assert.equal(struck.size, 0, [...struck].join('; '));
});

check('a rival level between samples never counts as passed, including on a short last step', () => {
  const race = new Race(rivals, course, field, () => {});
  const runner = race.ladder[1];
  const f = new Flight(field, obstacles);
  const u = 706.9;
  const a = runner.stations[706], b = runner.stations[707];
  runner.run(u * TAPE_STEP, a + (b - a) * 0.9, f, 1 / 60);
  assert.ok(Math.abs(runner.ahead) < 1e-6);
  const tape = new Tape();
  const ride = new Ride(f, course, dark, []);
  ride.start(START, 30);
  tape.add(f);
  ride.start(START + 2, 30);
  tape.close(f, 0.05);
  const own = race.runner(tape);
  own.run(0.025, START + 1, f, 1 / 60);
  assert.ok(Math.abs(own.ahead) < 0.01);
  assert.ok(Math.abs(own.timeAt(START + 1) - 0.025) < 0.001);
  own.run(0.05, START + 2, f, 1 / 60);
  assert.ok(own.pose.pos.distanceTo(f.pos) < 1e-6);
});

check('a rival touches nobody before the clock starts or after his finish', () => {
  const race = new Race(rivals, course, field, () => assert.fail('pass outside the race'));
  const me = new Flight(field, obstacles);
  const guest = race.runner(race.ladder[0].tape, SHARED);
  const seat = new Vector3();
  for (const [runner, clock] of [[guest, -1], [race.ladder[0], race.ladder[0].time + 1]] as const) {
    race.begin(runner);
    race.run(clock, START, me, 0);
    me.reset(runner.pose.pos.x + 0.6, runner.pose.pos.z, runner.pose.heading, 0);
    seat.copy(me.pos);
    for (let i = 0; i < 60; i++) race.run(clock, START, me, 1 / 60);
    assert.ok(me.pos.distanceTo(seat) < 1e-9 && !me.events.some((e) => e.type === 'rub'), `${runner.bib} at ${clock}`);
  }
  race.run(race.rival!.time + 1, FINISH + 10, me, 1 / 60);
  assert.ok(!race.rival!.seen && race.draft === 0);
});

check('a shared opponent survives a personal best, the finish and a restart', () => {
  const race = new Race(rivals, course, field, noop);
  const guest = race.guest = race.runner(tapes[0].tape, SHARED);
  const flight = new Flight(field, obstacles);
  const ride = new Ride(flight, course, dark, []);
  const save = { time: 0, runs: 2, store: () => true };
  const stage = {
    save, input: { still: noop, controls: { hold: false } }, sound: { pause: noop, reset: noop, phase: noop },
    ui: { title: noop, launch: { open: noop }, prompt: noop, ride: noop, finish: noop, over: noop, hide: noop },
    world: { env: {}, lamps: { snapshot: noop }, props: { course: { start: { doors: noop, lamps: noop } } } },
  };
  const game = Object.assign(Object.create(Game.prototype), {
    stage, race, flight, ride, course, phase: 'title', marks: [], hits: [], tape: new Tape(), track: new PoseTrack(),
    show: { reset: noop, hut: noop, leave: noop, pack: { reset: noop } }, lessons: { begin: noop }, gate: new Gate(noop),
    epilogue: { begin: noop, reset: noop }, hunt: new Hunt(null),
  });
  game.start();
  assert.equal(race.rival, guest);
  game.begin(FINISH - 1, 30);
  flight.wingRoom = 0.4;
  ride.time = 0.05;
  game.finish();
  game.results();
  assert.deepEqual([race.rival, race.gap, flight.wingRoom], [null, 0, 0]);
  assert.equal(game.outcome.against.bib, SHARED);
  assert.equal(race.own?.bib, OWN);
  game.restart();
  assert.equal(race.rival, guest);
  game.title();
  assert.equal(race.rival, null);
  game.start('self');
  assert.equal(race.rival, race.own);
});

check('a rival is a person: he steps aside, a touch pushes both, your own ghost does not', () => {
  const race = new Race(rivals, course, field, noop);
  const rival = race.ladder[0];
  const me = new Flight(field, obstacles);
  const seat = new Vector3();
  let nearest = Infinity;
  let touched = 0;
  for (const t of [12, 20, 34, 41, 55, 63]) {
    const u = t / TAPE_STEP;
    const s = rival.stations[Math.floor(u)];
    rival.begin();
    for (let i = 0; i < 90; i++) {
      const clock = t + i / 60;
      rival.tape.read(clock, rival.pose, rival.vel);
      const { pos, heading } = rival.pose;
      const offset = 3 - i * 0.06;
      me.pos.set(pos.x + Math.cos(heading) * offset, pos.y, pos.z + Math.sin(heading) * offset);
      seat.copy(me.pos);
      rival.run(clock, s, me, 1 / 60);
      touched += me.events.splice(0).filter((e) => e.type === 'rub').length;
      nearest = Math.min(nearest, rival.pose.pos.distanceTo(me.pos));
      assert.ok(me.pos.distanceTo(seat) < 0.3, 'the push is a jump');
      assert.ok(field.height(rival.pose.pos.x, rival.pose.pos.z) < rival.pose.pos.y + 1, 'he steps into a bank');
    }
  }
  assert.ok(nearest > 0.5, `the bodies meet at ${nearest.toFixed(2)} m`);
  assert.ok(touched >= 3, `${touched} touches`);
});

check('passes on both sides stay clear of the bank, the other skier and solid geometry', () => {
  const me = new Flight(field, obstacles);
  const last = new Vector3();
  const seat = new Vector3();
  const hit = new Contact();
  for (const rival of new Race(rivals, course, field, noop).ladder) {
    for (const side of [-1, 1]) for (let t = 0; t < rival.time - 1.6; t += 0.5) {
      rival.begin();
      for (let i = 0; i < 90; i++) {
        const time = t + i / 60;
        rival.tape.read(time, rival.pose, rival.vel);
        const { pos, heading } = rival.pose;
        const cross = side * (3 - i * 0.06);
        me.pos.set(pos.x + Math.cos(heading) * cross, pos.y, pos.z + Math.sin(heading) * cross);
        seat.copy(me.pos);
        rival.run(time, rival.stations[Math.floor(time / TAPE_STEP)], me, 1 / 60);
        const label = `bib ${rival.bib}, side ${side} at ${time.toFixed(3)}s`;
        const { x, y, z } = pos;
        assert.ok(!i || pos.distanceTo(last) < 1.21, `jump at ${label}`);
        assert.ok(pos.distanceTo(me.pos) > 0.5 && me.pos.distanceTo(seat) < 0.3, `overlap or shove at ${label}`);
        assert.ok(y > field.height(x, z) - 0.5, `underground at ${label}`);
        assert.ok(!obstacles.contacts!.capsule(x, y + 0.52, z, x, y + 1.32, z, 0.22, hit, solid), `solid at ${label}`);
        last.copy(pos);
        me.events.length = 0;
      }
    }
  }
});

check('everybody leaves the same line at the same moment', () => {
  const line = course.at(START);
  const race = new Race(rivals, course, field, noop);
  const me = new Flight(field, obstacles);
  me.pos.set(line.x, 0, line.z);
  for (const { bib, tape } of tapes) {
    const p = tape.point(0, new Vector3());
    assert.ok(Math.hypot(p.x - line.x, p.z - line.z) < 0.2, `bib ${bib} starts elsewhere`);
    const rival = race.ladder.find((r) => r.bib === bib)!;
    race.begin(rival);
    race.run(-2, START, me, 1 / 60);
    assert.ok(rival.seen && rival.fray < 0.1, `bib ${bib} is not in his bay`);
    assert.ok(Math.abs(Math.hypot(rival.pose.pos.x - line.x, rival.pose.pos.z - line.z) - BAY) < 0.2);
  }
});

check('a run equal to a ghost has no gap to it, and nobody is passed', () => {
  const passes: number[] = [];
  const race = new Race(rivals, course, field, (r) => passes.push(r.bib));
  const me = new Flight(field, obstacles);
  const { tape, bib } = tapes[2];
  race.begin(race.ladder.find((r) => r.bib === bib)!);
  let s = START;
  for (let i = 0; i < tape.count; i++) {
    tape.point(i, me.pos);
    s = Math.max(s, course.project(me.pos.x, me.pos.z, s).s);
    race.run(i * TAPE_STEP, s, me, TAPE_STEP);
    assert.ok(Math.abs(race.gap) < 0.35, `gap ${race.gap} at ${i}`);
  }
  assert.deepEqual(passes, []);
});

check('one rival rides the whole race: passed, lost and passed again', () => {
  const seen: [number, boolean][] = [];
  const race = new Race(rivals, course, field, (r, passed) => seen.push([r.bib, passed]));
  const me = new Flight(field, obstacles);
  const rival = race.target(0);
  race.begin(rival);
  const at = (s: number) => race.run(rival.timeAt(2700), s, me, 0.1);
  for (const s of [2690, 2703, 2707, 2703, 2697, 2694, 2707]) at(s);
  assert.deepEqual(seen, [true, false, true].map((passed) => [rival.bib, passed]));
  assert.equal(race.rival, rival);
});
