import { readFileSync } from 'node:fs';
import assert from 'node:assert/strict';
import { Color, PerspectiveCamera, Vector3 } from 'three';
import { Game } from '../../src/game/game';
import { Gate, PACE } from '../../src/game/gate';
import { gamepad, Input } from '../../src/game/input';
import { Iris } from '../../src/game/iris';
import { LEFT, RIGHT, TUCK, LIFT } from '../../src/game/practice';
import { Eyes } from '../../src/rider/eyes';
import { DEFAULTS } from '../../src/ui/settings';
import { Ui } from '../../src/ui/ui';
import { Race } from '../../src/game/race';
import { pack, Save, sharedTape, unpack } from '../../src/game/save';
import { Tape, TAPE_STEP } from '../../src/game/tape';
import { Flight } from '../../src/rider/flight';
import { Pose, PoseTrack } from '../../src/rider/pose';
import { credits } from '../interface';
import { course, field, obstacles, still, check, rivals, tapes, noop, replace } from './base';

check('tape survives encode, link and decode', () => {
  const a = tapes[0].tape;
  const b = sharedTape(`#r=${pack(a.encode())}`)!;
  assert.equal(b.count, a.count);
  const p = new Vector3();
  const q = new Vector3();
  for (let i = 0; i < a.count; i++) assert.ok(a.point(i, p).distanceTo(b.point(i, q)) < 0.05);
  assert.deepEqual(unpack(pack(new Uint8Array([0, 255, 62, 63]))), new Uint8Array([0, 255, 62, 63]));
  assert.equal(sharedTape('#r=broken'), null);
});

check('shared runs bound coordinates and duration, including legacy endings', () => {
  const rows = [4, ...Array(10).fill(0)];
  const read = (bytes: number[]) => sharedTape('#r=' + pack(Uint8Array.from(bytes)));
  const long = [...Array(150).fill(129), 1];
  assert.equal(read(rows)?.duration, TAPE_STEP);
  for (const tail of [long, [1], [202, 1], [2, 0]]) assert.equal(read([...rows, ...tail]), null);
  assert.equal(read([4, ...long, ...rows.slice(2)]), null);
  assert.equal(read([4, 128, 128, 64, ...rows.slice(2)]), null);
});

check('an overlong run cannot be shared as a complete ghost and the next run can', () => {
  const tape = new Tape();
  const f = new Flight(field, obstacles);
  f.reset(0, 0, 0, 10);
  for (let i = 0; i < 6000; i++) tape.add(f);
  const save = { time: 0, tape: null, store: () => true };
  const stage = {
    save, input: {}, world: { lamps: { litCount: 0, snapshot: noop } }, ui: { finish: noop, over: noop, prompt: noop }, sound: { phase: noop },
  };
  const game = Object.assign(Object.create(Game.prototype), {
    stage, tape, flight: f, track: new PoseTrack(), ride: { time: 601 }, race: new Race(rivals, course, field, noop), epilogue: { begin: noop }, marks: [], mode: 'alone', against: null,
  });
  game.finish();
  game.results();
  assert.ok(tape.overflow);
  assert.deepEqual([save.time, save.tape, game.outcome.loss, game.outcome.kept], [601, null, null, false]);
  assert.throws(() => tape.encode());
  tape.clear();
  tape.add(f);
  tape.close(f, 0.075);
  assert.equal(Tape.decode(tape.encode()).duration, 0.075);
});


check('an older save, a damaged recording and a full store preserve usable progress', () => {
  let stored = JSON.stringify({ lit: '', time: 72, runs: 3 });
  const restore = replace(globalThis, 'localStorage', {
    getItem: () => stored,
    setItem: () => { throw new Error('quota'); },
  });
  try {
    const old = new Save();
    assert.deepEqual([old.time, old.runs, old.kit], [0, 3, 0]);
    stored = JSON.stringify({ lit: '?', time: 72, tape: '?', runs: -3, kit: 500 });
    const save = new Save();
    assert.deepEqual([save.time, save.runs, save.kit], [0, 0, 0]);
    save.tape = tapes[0].tape;
    save.time = save.tape.duration;
    let notices = 0;
    const stage = { save, world: { lamps: { snapshot: () => save.lit } }, ui: { sessionOnly: () => notices++ } };
    Object.assign(Object.create(Game.prototype), { stage }).keep();
    assert.equal(notices, 1);
    assert.equal(save.tape, tapes[0].tape);
    stored = JSON.stringify({ tape: pack(save.tape.encode()), time: save.time, lit: '?' });
    assert.equal(new Save().time, save.time);
  } finally {
    restore();
  }
});

check('the title offers the first level that is faster than the best run', () => {
  const race = new Race(rivals, course, field, noop);
  const offered = (time: number, chosen = 0) => {
    let bib = -1;
    const stage = { save: { time }, input: { still: noop }, sound: { phase: noop }, ui: { title: (info: { rival: number }) => { bib = info.rival; } } };
    Object.assign(Object.create(Game.prototype), { phase: 'title', race, stage, stand: noop, chosen }).title();
    return bib;
  };
  assert.equal(offered(0), 1);
  race.ladder.forEach((r, i) => assert.equal(offered(r.time - 0.01), Math.min(i + 2, race.ladder.length)));
  race.ladder.forEach((r) => assert.equal(offered(r.time + 0.01), r.bib));
  race.ladder.forEach((r) => assert.equal(offered(0, r.bib), r.bib));
});

check('reduced trick rotations come home smoothly, including at zero roll', () => {
  const f = new Flight(field, obstacles);
  const camera = new PerspectiveCamera();
  const eyes = new Eyes(camera);
  const pose = new Pose();
  const avatar = { eyePoint: (v: Vector3) => v.set(0, 0, 0) } as Parameters<Eyes['update']>[2];
  f.reset(0, 0, 0, 30, 15);
  for (const roll of [0, 0.25, 1]) for (const axis of ['spin', 'flip'] as const) {
    eyes.roll = roll;
    pose[axis] = 0;
    eyes.update(pose, f, avatar, 0, 0);
    const initial = camera.quaternion.clone();
    pose[axis] = Math.PI / 2;
    eyes.update(pose, f, avatar, 0, 0);
    const lean = camera.quaternion.angleTo(initial);
    assert.ok(Math.abs(lean - (roll === 1 ? Math.PI / 2 : roll * 0.5)) < 1e-5);
    pose[axis] = Math.PI * 2 - 0.001;
    eyes.update(pose, f, avatar, 0, 0);
    assert.ok(camera.quaternion.angleTo(initial) < 0.002);
    pose[axis] = 0;
  }
});

check('daylight through the start doors lowers exposure smoothly and resets on every retry', () => {
  const sky = new Color(1, 1, 1);
  const sun = new Color(9, 7, 5);
  const env = {
    sunDir: { value: new Vector3(0, 1, 0) }, ambientUp: { value: sky }, sunColor: { value: sun },
    probes: { above: () => sky }, exposure: 0.26, mood: { elevation: 17, night: 0 },
    shelter: 0.05, tunnel: 0, outside: false,
  };
  const camera = new PerspectiveCamera();
  const iris = new Iris(env as unknown as ConstructorParameters<typeof Iris>[0], field);
  const closed = iris.adapt(camera, 0, 1);
  for (const hz of [30, 60, 144]) {
    iris.reset();
    env.shelter = 0.05;
    let previous = iris.adapt(camera, 0, 1);
    assert.equal(previous, closed);
    for (let i = 1; i <= hz * 2; i++) {
      env.shelter = 0.05 + 0.95 * (1 - Math.max(0, 1 - i / (hz * 0.6)) ** 3);
      const next = iris.adapt(camera, 1 / hz, 1);
      assert.ok(next <= previous + 1e-8 && next > previous * 0.87, `${hz} Hz frame ${i}: ${previous} -> ${next}`);
      previous = next;
    }
    assert.ok(previous < closed * 0.7 && previous > closed * 0.35);
  }
});

check('the first lesson survives quick taps and a pause without moving the start clock', () => {
  const gate = new Gate(() => assert.fail('countdown during practice'));
  const { practice } = gate;
  gate.begin(true, PACE.first, true);
  const before = gate.left;
  const events = new Map<string, (event: object) => void>();
  const addEventListener = (name: string, listener: (event: object) => void) => events.set(name, listener);
  const undo = [
    replace(globalThis, 'addEventListener', addEventListener), replace(globalThis, 'HTMLInputElement', class {}),
    replace(navigator, 'getGamepads', () => []),
  ];
  try {
    const input = new Input({ addEventListener } as HTMLElement);
    input.enabled = input.atGate = true;
    const tap = (code: string) => {
      events.get('keydown')!({ code, preventDefault: noop });
      events.get('keyup')!({ code });
    };
    const advance = (frames: number) => {
      for (let i = 0; i < frames; i++) {
        const c = input.poll(1 / 60);
        practice.update(1 / 60, input.moves, input.skipped);
        assert.ok(!gate.update(1 / 60, c));
        input.consume();
      }
    };
    events.get('pointerdown')!({ pointerType: 'mouse', buttons: 1 });
    assert.equal(input.device, 'keys');
    tap('KeyA');
    tap('ArrowRight');
    advance(1);
    assert.equal(practice.tried, LEFT | RIGHT);
    assert.equal(input.moves, 0);
    input.still();
    advance(30);
    assert.equal(practice.drill, 'pitch');
    input.invert = true;
    tap('KeyW');
    assert.equal(input.moves, LIFT);
    tap('ArrowDown');
    assert.equal(input.moves, LIFT | TUCK);
    advance(40);
    assert.equal(practice.drill, 'ready');
    assert.ok(practice.steered && gate.waiting && gate.doors === 0 && gate.left === before);
    gate.begin(true, PACE.first, true);
    assert.equal(practice.tried, 0);
    tap('Enter');
    advance(1);
    assert.ok(!practice.active && !practice.steered && gate.waiting);
    gate.begin(true, PACE.calm);
    assert.equal(practice.drill, 'ready');
  } finally {
    undo.forEach((restore) => restore());
  }
});

check('a menu confirmation on a controller cannot start or release the next run', () => {
  const button = { pressed: true };
  const pad = { mapping: 'standard', connected: true, axes: [0, 0, 0, 0], buttons: [button] };
  const restore = replace(navigator, 'getGamepads', () => [pad]);
  const events = replace(globalThis, 'addEventListener', noop);
  try {
    const input = new Input({ addEventListener: noop } as HTMLElement);
    input.use('pad');
    input.still();
    for (const pressed of [true, true, false]) {
      button.pressed = pressed;
      input.buttons();
      assert.deepEqual(input.poll(1 / 60), still);
    }
    button.pressed = true;
    input.buttons();
    const c = input.poll(1 / 60);
    assert.ok(c.hold && c.pressed && !c.released);
  } finally {
    restore();
    events();
  }
});

check('finishing or skipping practice is saved without replacing old times or equipment', () => {
  let data = JSON.stringify({ runs: 5, time: 91.32, unrecorded: true, kit: 1 });
  const restore = replace(globalThis, 'localStorage', {
    getItem: () => data, setItem: (_key: string, value: string) => { data = value; },
  });
  try {
    const first = new Save();
    assert.ok(!first.practiced);
    first.practiced = true;
    assert.ok(first.store());
    const next = new Save();
    assert.deepEqual([next.practiced, next.time, next.runs, next.kit], [true, 91.32, 5, 1]);
  } finally {
    restore();
  }
});

check('quick taps latch both edges once, cancellation and pause clear held controls', () => {
  const events = new Map<string, (event: object) => void>();
  const addEventListener = (name: string, listener: (event: object) => void) => events.set(name, listener);
  const undo = [
    replace(globalThis, 'addEventListener', addEventListener), replace(globalThis, 'HTMLInputElement', class {}),
    replace(globalThis, 'innerWidth', 900), replace(globalThis, 'innerHeight', 500),
    replace(navigator, 'getGamepads', () => { throw new Error('denied'); }),
  ];
  try {
    const input = new Input({ addEventListener } as HTMLElement);
    input.enabled = true;
    assert.equal(gamepad(), null);
    const send = (type: string, data: object = {}) => events.get(type)!({ type, preventDefault: noop, ...data });
    const key = { code: 'Space' };
    const touch = { pointerId: 2, pointerType: 'touch', clientX: 800, clientY: 200 };
    for (const data of [key, touch, { pointerId: 3, pointerType: 'mouse', buttons: 1 }]) {
      input.still();
      const kind = data === key ? 'key' : 'pointer';
      send(kind + 'down', data);
      send(kind + 'up', data);
      const c = input.poll(1 / 60);
      assert.ok(c.pressed && c.released && !c.hold);
      input.consume();
      input.poll(1 / 60);
      assert.ok(!c.pressed && !c.released);
      send(kind + 'down', data);
      input.poll(1 / 60);
      input.consume();
      send(kind === 'key' ? 'blur' : 'pointercancel', data);
      assert.ok(!input.poll(1 / 60).released);
    }
    send('pointerdown', { ...touch, clientX: 10 });
    send('pointermove', { ...touch, clientX: 80, clientY: 130 });
    assert.ok(input.poll(1 / 60).steer > 0);
    input.still();
    send('pointerup', touch);
    const mouse = { pointerId: 3, pointerType: 'mouse' };
    const calls: string[] = [];
    input.onAction = (a) => calls.push(a);
    for (const [type, buttons] of [['pointerdown', 1], ['pointermove', 3], ['pointermove', 2]] as const) send(type, { ...mouse, buttons, clientX: 450, clientY: 260 });
    assert.deepEqual(calls, ['call']);
    assert.ok(input.controls.released && !input.poll(1 / 60).hold);
    send('pointerup', { ...mouse, buttons: 0 });
    input.still();
    input.buttons();
    assert.deepEqual(input.poll(1 / 60), still);
    assert.deepEqual(input.look, { x: 0, y: 0 });
  } finally {
    undo.forEach((restore) => restore());
  }
});

check('Start on Go freezes the gate and a results retake skips the old glide', () => {
  const gate = new Gate(noop);
  gate.begin(false, PACE.again);
  for (let i = 0; i < 71; i++) gate.update(1 / 60, still);
  const buttons = Array.from({ length: 17 }, () => ({ pressed: false }));
  const pad = { mapping: 'standard', connected: true, axes: [0, 0, 0, 0], buttons };
  let reads = 0;
  const restore = replace(navigator, 'getGamepads', () => { reads++; return [pad]; });
  const events = replace(globalThis, 'addEventListener', noop);
  try {
    const input = new Input({ addEventListener: noop } as HTMLElement);
    const stage = { input, ui: { pause: noop }, sound: { pause: noop } };
    const game = Object.assign(Object.create(Game.prototype), {
      phase: 'gate', gate, stage, course: { points: [] }, against: null, ride: { s: 0 }, paused: false, show: { avatar: { snap: noop }, pack: { snap: noop } },
    });
    input.onAction = (a) => {
      if (a === 'pause') game.pause(true);
      if (a === 'retake') game.phase = 'ride';
    };
    const before = gate.left;
    buttons[9].pressed = true;
    game.update(1 / 60);
    assert.ok(game.paused && game.phase === 'gate' && gate.left === before);
    buttons[9].pressed = false;
    game.pause(false);
    assert.ok(!game.paused);
    game.phase = 'over';
    buttons[4].pressed = true;
    reads = 0;
    game.update(1 / 60);
    assert.ok(game.phase === 'ride' && game.flow === 0);
    input.poll(1 / 60);
    assert.equal(reads, 1);
  } finally {
    restore();
    events();
  }
});

check('reload is offered only for a saved change on the title screen', () => {
  let full = false;
  const restore = replace(globalThis, 'localStorage', { setItem: () => { if (full) throw new Error('quota'); } });
  try {
    const settings = { ...DEFAULTS };
    const ui = Object.assign(Object.create(Ui.prototype), {
      settings, initialQuality: settings.quality, view: 'pause', panel: 'picture', anims: new Map(),
      screen: { querySelector: () => null }, root: { classList: { toggle: noop } }, unit: {}, launch: { controls: noop }, host: { change: noop }, sessionOnly: noop,
    });
    ui.commit('quality', 'low');
    assert.ok(!ui.renewed('picture'));
    ui.view = 'title';
    const offered = () => /<button(?![^>]*hidden)[^>]*>[^<]*Reload now/.test(ui.shell('picture'));
    assert.ok(ui.reload && offered() && !ui.renewed('sound'));
    full = true;
    ui.commit('quality', 'high');
    assert.ok(!ui.reload && !offered());
  } finally {
    restore();
  }
});

check('a denied clipboard leaves a selected read-only link', async () => {
  let focused = false, selected = false;
  const input = { readOnly: false, value: '', setAttribute: noop, focus: () => focused = true, select: () => selected = true };
  const restore = replace(globalThis, 'document', { createElement: () => input });
  const clipboard = replace(navigator, 'clipboard', { writeText: () => Promise.reject(new Error('denied')) });
  try {
    const link = 'https://example.org/#r=ABC';
    const ui = Object.assign(Object.create(Ui.prototype), { host: { share: async () => link } });
    const out = { replaceChildren: (child: unknown) => assert.equal(child, input) };
    await ui.share({ parentElement: { querySelector: () => out } });
    assert.ok(focused && selected && input.readOnly && input.value === link);
  } finally {
    restore();
    clipboard();
  }
});

check('the credits page matches its sources', () => {
  assert.deepEqual(JSON.parse(readFileSync('public/credits.json', 'utf8')), credits());
});
