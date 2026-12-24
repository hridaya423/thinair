import * as THREE from 'three/webgpu';
import type { Sound } from '../audio/sound';
import { damp, lerp, smoothstep } from '../core/math';
import type { Post } from '../engine/post';
import { Flight } from '../rider/flight';
import { Pose, PoseTrack } from '../rider/pose';
import type { Halt } from '../ui/route';
import type { Result, Ui } from '../ui/ui';
import type { Blast } from '../world/blast';
import type { Flurry } from '../world/flurry';
import { hurdleAhead } from '../world/hurdles';
import type { Smoke } from '../world/smoke';
import type { Spray } from '../world/spray';
import type { World } from '../world/world';
import { Course, FINISH, SPLITS, START } from './course';
import { Epilogue } from './epilogue';
import { Gate, grade, PACE } from './gate';
import { Hunt, type Slab } from './hunt';
import type { Input } from './input';
import { Lessons, TAUGHT } from './lessons';
import type { Pilot } from './pilot';
import { type Loss, Race, type RivalFile, type Runner, slump } from './race';
import { REST, RUN_UP, Retake } from './retake';
import { Ride, ROOF } from './ride';
import { called, LAST, SHARED } from './riders';
import type { Save } from './save';
import { Show } from './show';
import { Tape, TAPE_STEP } from './tape';
import { type Hit, thing, tip } from './tip';

const STEP = 1 / 120;
const DIP = { gap: 0.35, speed: 24, hold: 0.07, slow: 0.42 };
const LATE = 0.3;
const UNSEEN = { cake: 0.5, rest: 0.3 };
const ALONE = 2.6;
const QUIET = 2.4;
const WARN = 2.4;
const EASE = 1.2;
const GLIDE = { rate: 1.5, look: 14, sink: 1.5, least: 3 };
const STANDS = 0.4;
const CAKED = { start: 0.18, finish: 1 };
const AIR = { s: 2085, speed: 27, lift: 9 };

export type Phase = 'title' | 'gate' | 'ride' | 'rest' | 'end' | 'over';
export type Mode = 'rival' | 'guest' | 'self' | 'alone';

export interface Stage {
  world: World;
  camera: THREE.PerspectiveCamera;
  post: Post;
  spray: Spray;
  blast: Blast;
  birds: Map<string, THREE.Mesh>;
  smoke: Smoke;
  flurry: Flurry;
  input: Input;
  ui: Ui;
  sound: Sound;
  save: Save;
  rider: THREE.Object3D;
  rivals: RivalFile;
  slab: ((course: Course) => Slab) | null;
  shared: Tape | null;
  detail: 0 | 1;
}

export class Game {
  phase: Phase = 'title';
  paused = false;
  hanging = false;
  bot: Pilot | null = null;
  now = 0;
  slow = 1;
  flow = 0;
  watch: (() => void) | null = null;
  readonly course: Course;
  readonly flight: Flight;
  readonly ride: Ride;
  readonly show: Show;
  readonly race: Race;
  readonly track = new PoseTrack();
  private readonly tape = new Tape();
  private readonly gate: Gate;
  private readonly hunt: Hunt;
  private readonly lessons: Lessons;
  private readonly epilogue: Epilogue;
  private mode: Mode = 'rival';
  private against: Runner | null = null;
  private chosen = 0;
  private blind = 0;
  private previous: number | null = null;
  private bucket = 0;
  private slowHold = 0;
  private dip = 0.3;
  private ease = 0;
  private stands = 0;
  private lane = 0;
  private launched = false;
  private readonly marks: number[] = [];
  private readonly hits: Hit[] = [];
  private warned = false;
  private part: Retake | null = null;
  private outcome: Result | null = null;
  private readonly entry = { pose: new Pose(), vel: new THREE.Vector3() };

  constructor(readonly stage: Stage) {
    const { world, sound, save, rivals, ui, slab, shared } = stage;
    this.course = new Course(world.meta.line);
    this.flight = new Flight(world.ground.field, world.ground.obstacles);
    this.ride = new Ride(this.flight, this.course, world.lamps, world.landmarks);
    this.race = new Race(rivals, this.course, world.ground.field, (r, passed) => this.meet(r, passed));
    if (save.tape) this.race.own = this.race.runner(save.tape);
    if (shared) this.race.guest = this.race.runner(shared, SHARED);
    this.gate = new Gate((n) => {
      world.props.course.start.lamps(n ? 4 - n : 3, !n);
      sound.cue({ type: 'count', n });
    });
    this.show = new Show(stage, this.ride, this.race, this.track.view, this.gate);
    const cloud = slab?.(this.course) ?? null;
    this.hunt = new Hunt(cloud);
    this.lessons = new Lessons((id) => ui.prompt(id));
    this.epilogue = new Epilogue(this.flight, this.ride, this.show.eyes, world.lamps, cloud, () => this.show.kindle(this.tape), () => this.results());
    if (save.lit.length) world.lamps.restore(save.lit);
  }

  kit(bib: number) {
    const { save } = this.stage;
    save.kit = bib;
    this.show.avatar.wear(bib);
    if (!save.store()) this.stage.ui.sessionOnly();
  }

  parade() {
    this.hunt.expose();
    this.show.parade();
    this.race.begin(this.race.ladder[0]);
    this.race.run(4, START, this.flight, 0);
    this.show.pack.update(this.race.rival, this.flight.pos, 0);
  }

  stand() {
    this.place(() => this.ride.start(START, 0));
    this.flight.hold();
  }

  private get opponent() {
    const { race, mode } = this;
    if (mode === 'alone') return null;
    return mode === 'self' ? race.own : mode === 'guest' ? race.guest : race.target(this.stage.save.time, this.chosen);
  }

  title() {
    const { ui, save, input, sound } = this.stage;
    if (this.phase !== 'title') {
      this.keep();
      sound.reset();
      sound.pause(false);
    }
    this.phase = 'title';
    this.part = null;
    this.race.begin(null);
    this.stand();
    input.enabled = input.atGate = false;
    input.still();
    this.paused = false;
    sound.phase('title');
    const { bib } = this.race.target(save.time, this.chosen);
    ui.title({
      rivals: this.race.ladder, rival: bib, guest: this.race.guest, own: this.race.own,
      kit: save.kit, kits: save.time ? this.race.beaten(save.time).map((r) => r.bib) : [],
    });
  }

  start(mode: Mode = this.race.guest ? 'guest' : 'rival', level = this.chosen, practice = false) {
    const { save } = this.stage;
    this.mode = mode;
    this.chosen = level;
    this.line(save.runs && !practice ? PACE.calm : PACE.first, true, practice);
  }

  private line(pace: number, waiting = false, replay = false) {
    const { ui, sound, input, world } = this.stage;
    this.phase = 'gate';
    this.part = null;
    this.paused = false;
    input.enabled = true;
    input.atGate = true;
    input.still();
    sound.pause(false);
    sound.reset();
    ui.hide();
    this.stand();
    this.race.begin(this.opponent);
    this.show.pack.reset();
    this.gate.begin(waiting, pace, replay || !this.stage.save.practiced);
    const { start } = world.props.course;
    start.doors(0);
    start.lamps(0, false);
    this.show.hut();
    if (waiting) ui.launch.open(this.gate.practice, this.race.rival, replay);
  }

  begin(s = START, speed = 8) {
    const { ui, sound, save, input } = this.stage;
    if (this.phase === 'gate') {
      this.ride.start(s, speed);
      this.track.reset(this.flight);
    } else this.place(() => this.ride.start(s, speed));
    this.show.leave();
    this.race.begin(this.opponent);
    this.against = this.race.rival;
    this.part = null;
    save.runs++;
    this.phase = 'ride';
    input.enabled = true;
    input.atGate = false;
    sound.phase('ride');
    this.tape.clear();
    this.tape.add(this.flight);
    this.marks.length = this.hits.length = 0;
    ui.ride(input.controls.hold);
    this.lessons.begin(save.runs <= TAUGHT && !this.bot, QUIET, this.gate.practice.steered);
    this.remind();
    this.launched = this.gate.launch !== 'plain';
    if (this.launched) this.ride.launch(this.gate.launch);
  }

  private place(enter: () => void) {
    enter();
    this.track.reset(this.flight);
    this.epilogue.reset();
    this.hunt.reset();
    this.show.reset();
    this.blind = 0;
    this.slow = 1;
    this.slowHold = this.bucket = 0;
    this.warned = false;
    this.ease = 0;
  }

  restart() {
    if (this.phase === 'title' || this.phase === 'gate') return;
    this.keep();
    this.line(PACE.again);
  }

  retake() {
    const { ride, race, entry: { pose, vel } } = this;
    const loss = this.outcome?.loss;
    if (this.paused || !loss || loss.from === START || (this.phase !== 'over' && !this.part)) return;
    const { ui, sound, input } = this.stage;
    const time = this.entrance(loss);
    const sample = this.tape.read(time, pose, vel);
    ui.hide();
    sound.reset();
    this.place(() => ride.resume(time, pose, vel, loss.from, this.tape.mode(sample) === 'air'));
    race.begin(race.runner(this.tape, LAST));
    this.show.pack.reset();
    this.part = new Retake(loss);
    this.phase = 'ride';
    this.launched = true;
    this.lessons.begin(false, 0);
    input.enabled = true;
    input.still();
    sound.phase('ride');
    ui.ride();
    this.ease = EASE;
    ui.say(loss.name, `Last run ${loss.took.toFixed(2)} s`);
  }

  private entrance({ clock, from }: Loss) {
    const { pose, vel } = this.entry;
    let time = Math.max(clock - RUN_UP.least, 0);
    for (; time > 0 && time > clock - RUN_UP.most; time -= TAPE_STEP) {
      this.tape.read(time, pose, vel);
      const { s } = this.course.project(pose.pos.x, pose.pos.z, from);
      if (!hurdleAhead(s, vel.length() * RUN_UP.clear)) break;
    }
    return Math.max(time, 0);
  }

  private judge(finished: boolean) {
    const { part, ride } = this;
    const by = part!.update(ride.s, ride.time, finished);
    if (by === null) return;
    const { ui, sound } = this.stage;
    ui.took(part!.part.name, part!.took, part!.part.took);
    sound.cue({ type: 'launch', grade: by < 0 ? 'perfect' : 'plain' });
    this.slowHold = 0.35;
    this.dip = 0.3;
  }

  call() {
    if (this.paused) return;
    if (this.phase === 'gate' && this.stage.input.device === 'pad') this.stage.input.skipped = true;
    else if (this.phase === 'ride') this.ride.call(this.now);
    else if (this.phase === 'end' || this.phase === 'over') this.epilogue.call(this.now);
  }

  private standing(): Halt {
    const { against, ride, race, marks } = this;
    const at = this.phase === 'gate' ? START : ride.s;
    const rival = against && { name: called(against.bib), at: against.stations[Math.min(Math.floor(ride.time / TAPE_STEP), against.stations.length - 1)] };
    return { hud: this.show.hud, line: this.course.points, at, rival, parts: against ? race.parts(marks, against) : [] };
  }

  pause(on: boolean) {
    if (this.phase === 'title' || this.phase === 'rest' || this.phase === 'over' || this.paused === on) return;
    const { ui, sound, input } = this.stage;
    this.paused = on;
    input.enabled = !on;
    input.still();
    if (!on && this.phase === 'ride') this.ease = EASE;
    ui.pause(on, on ? this.standing() : undefined, this.phase !== 'gate');
    sound.pause(on);
  }

  hang(on: boolean) {
    if (this.hanging === on) return;
    const { ui, input } = this.stage;
    const { show, flight, ride, course, phase } = this;
    this.hanging = on;
    input.still();
    input.enabled = on;
    input.atGate = !on && phase === 'gate';
    if (on) {
      if (phase === 'title') {
        this.place(() => {
          const { x, z } = course.at(AIR.s);
          ride.start(AIR.s, AIR.speed);
          flight.reset(x, z, course.heading(AIR.s), AIR.speed, AIR.lift);
        });
        this.frame(0, 0, 'ride');
      }
      show.still.begin(this.track.view);
      return ui.hang();
    }
    show.still.end();
    if (phase === 'title') this.title();
    else ui.pause(true, this.standing(), phase !== 'gate');
  }

  get caked() {
    return this.phase === 'gate' ? CAKED.start : lerp(CAKED.start, CAKED.finish, smoothstep(START, FINISH, this.ride.s));
  }

  link() {
    return this.tape;
  }

  update(real: number) {
    const dt = Math.min(real, 0.05);
    const { phase, paused, part } = this;
    if (phase !== 'title' || this.hanging) this.stage.input.buttons();
    if (this.hanging) return this.show.hang(dt);
    if (this.paused || paused || phase !== this.phase || part !== this.part) {
      this.flow = 0;
      this.show.avatar.snap();
      this.show.pack.snap();
      return;
    }
    this.slowHold -= dt;
    const pace = Math.min(this.slowHold > 0 ? this.dip : 1, this.phase === 'ride' ? this.lessons.pace : 1);
    this.slow = damp(this.slow, pace, this.slowHold > 0 ? 40 : 6, dt);
    if (this.ease > 0) {
      this.ease -= dt;
      this.slow = Math.min(this.slow, smoothstep(EASE, 0, this.ease));
    }
    const flow = dt * this.slow;
    this.flow = flow;
    this.now += flow;
    if (this.phase === 'ride') this.advance(flow, dt);
    else if (this.phase === 'rest') this.glide(flow, dt);
    else if (this.phase === 'gate') this.wait(flow);
    else if (this.phase !== 'title') this.close(flow, dt);
    this.track.blend(this.bucket / STEP);
    for (const cue of this.ride.cues) {
      if (cue.type === 'respawn') this.track.reset(this.flight);
      this.log(cue);
      if (cue.type === 'near' && this.blind <= 0 && cue.gap < DIP.gap && this.flight.speed > DIP.speed) {
        this.slowHold = DIP.hold;
        this.dip = DIP.slow;
      }
    }
    this.frame(dt, flow, this.phase);
  }

  private frame(dt: number, flow: number, phase: Phase) {
    const { controls } = this.bot ?? this.stage.input;
    this.show.frame(phase, controls, this.hunt, this.epilogue, this.part, this.now, dt, flow, this.slow, this.blind > 0);
  }

  private log(cue: Ride['cues'][number]) {
    if (this.part) return;
    const { ride: { time, s }, flight } = this;
    if (cue.type === 'respawn') this.hits.push({ time, what: 'off' });
    else if (cue.type === 'ride' && (cue.event.type === 'crash' || cue.event.type === 'glance')) this.hits.push({ time, what: thing(cue.event.label, s, flight.wall) });
  }

  private advance(flow: number, real: number) {
    const { flight: f, ride, bot, hunt, race } = this;
    const { input } = this.stage;
    const c = bot ? bot.controls : input.poll(flow);
    if (c.released && !this.launched) {
      this.launched = true;
      if (ride.time < LATE) ride.launch(grade(ride.time));
      if (ride.s < ROOF) c.released = false;
    }
    this.bucket += flow;
    while (this.bucket >= STEP) {
      this.bucket -= STEP;
      bot?.update(f, ride.s, STEP, ride.light);
      if (bot?.calling) this.call();
      ride.draft = race.draft;
      const { rescues } = ride;
      ride.step(STEP, c, this.now);
      this.show.crust.update(STEP, f, ride.s, c.hold);
      if (ride.rescues > rescues) hunt.spare(ride.s);
      if (!bot) input.consume();
      if (hunt.run(STEP, ride.s, ride.across, f.speed) && f.mode !== 'crash') {
        ride.swallow();
        hunt.spare(ride.s, true);
      }
      const covered = f.mode === 'crash' || hunt.blind || ride.rescues > rescues || (this.stage.post.lens.cake.value as number) > UNSEEN.cake;
      this.blind = covered ? UNSEEN.rest : this.blind - STEP;
      race.run(ride.time, ride.s, f, STEP, this.blind > 0);
      if (f.events.length) ride.drain();
      if (!this.part && !this.tape.overflow && ride.time >= this.tape.count * TAPE_STEP) this.tape.add(f);
      this.track.push(f, STEP);
      if (this.course.finished(f.pos)) return this.finish();
      if (this.part) this.judge(false);
      else {
        const next = SPLITS[this.marks.length];
        if (next.s !== FINISH && ride.s >= next.s) {
          this.marks.push(ride.time);
          this.duel(next.name);
          this.remind();
        }
      }
    }
    this.warn();
    if (this.part && this.part.by !== null) return this.settle(real);
    if (this.part) return;
    this.lessons.update(real, f, ride, c);
  }

  private settle(real: number) {
    const part = this.part!;
    const before = part.rested;
    part.rested += real;
    if (part.rested < REST || before >= REST) return;
    if (this.phase === 'ride') this.halt();
    this.stage.input.enabled = false;
    this.stage.ui.offer(part.part.name, part.took, part.part.took);
  }

  private halt() {
    this.phase = 'rest';
    this.lane = this.ride.clearing(this.ride.s).lane;
    this.bucket = 0;
    this.track.reset(this.flight);
  }

  private glide(flow: number, real: number) {
    const { flight: f, ride, course } = this;
    ride.s = course.project(f.pos.x, f.pos.z, ride.s).s;
    const aim = ride.beside(ride.s + GLIDE.look, this.lane);
    const heading = ride.s > FINISH - GLIDE.look ? f.heading : Math.atan2(aim.x - f.pos.x, -(aim.z - f.pos.z));
    f.coast(flow, heading, 0, GLIDE.rate, f.altitude > 0.1 ? -Math.max(GLIDE.least, f.altitude * GLIDE.sink) : 0);
    this.track.reset(f);
    this.settle(real);
  }

  private duel(name: string) {
    const { race, marks } = this;
    const mark = this.against ?? race.own;
    if (mark) this.stage.ui.part(this.against ? name : `${name}, against your best`, race.parts(marks, mark).at(-1)!);
  }

  private remind() {
    const loss = this.outcome?.loss;
    if (!loss || SPLITS[this.marks.length]?.name !== loss.name) return;
    this.stage.ui.say(loss.name, `It cost you ${loss.by.toFixed(2)} s last run`);
    this.lessons.hush(this.ride.time + ALONE);
  }

  private warn() {
    const { ride, flight } = this;
    const tip = this.outcome?.loss?.tip;
    if (!tip || this.warned || ride.s < tip.s - flight.speed * WARN) return;
    this.warned = true;
    if (ride.s < tip.s && this.stage.ui.warn(tip)) this.lessons.hush(ride.time + ALONE);
  }

  private meet({ bib, pose: { pos } }: Runner, passed: boolean) {
    if (this.phase !== 'ride') return;
    const { ui, sound } = this.stage;
    sound.cue({ type: passed ? 'pass' : 'lost', bib, x: pos.x, y: pos.y, z: pos.z });
    ui.pass(bib, passed);
    if (!passed) return;
    this.ride.pass();
    this.show.eyes.leave(0.3);
  }

  private finish() {
    const { save, ui, sound } = this.stage;
    const { ride, race } = this;
    this.phase = 'end';
    race.begin(null);
    this.flight.wingRoom = 0;
    this.bucket = 0;
    this.track.reset(this.flight);
    if (this.part) {
      this.judge(true);
      return this.halt();
    }
    this.tape.close(this.flight, ride.time);
    this.slowHold = 0.5;
    this.dip = 0.3;
    ui.finish(ride.time);
    ui.prompt('result');
    this.stands = STANDS;
    sound.phase('over');
    this.previous = save.time || null;
    this.epilogue.begin();
    if (!this.previous || ride.time < this.previous) {
      save.time = ride.time;
      if (!this.tape.overflow) {
        save.tape = Tape.decode(this.tape.encode());
        race.own = race.runner(save.tape);
      }
    }
    this.keep();
  }

  keep() {
    const { save, world } = this.stage;
    save.lit = world.lamps.snapshot();
    if (!save.store()) this.stage.ui.sessionOnly();
  }

  private close(flow: number, real: number) {
    const { input } = this.stage;
    this.epilogue.update(flow, this.now, input.poll(flow).steer, this.phase === 'over');
    this.stands -= real;
    if (this.phase === 'end' && this.stands < 0 && input.skip) this.results();
    input.consume();
    this.track.reset(this.flight);
  }

  private wait(flow: number) {
    const { input, ui, world, save, sound } = this.stage;
    const { flight: f, gate } = this;
    const c = input.poll(flow);
    const { start } = world.props.course;
    if (this.bot) c.hold = true;
    const { waiting, practice } = gate;
    if (waiting && practice.active) {
      const before = practice.tried;
      practice.update(flow, input.moves, input.skipped || c.pressed || c.hold);
      if (practice.tried !== before) sound.tap('ui_move');
      if (!practice.active && !save.practiced && !this.bot) {
        save.practiced = true;
        if (!save.store()) ui.sessionOnly();
      }
      ui.launch.update();
    }
    f.charge = damp(f.charge, c.hold ? 1 : 0, 12, flow);
    const go = gate.update(flow, c);
    if (!gate.waiting && (waiting || c.pressed || c.released)) ui.launch.countdown(c.hold);
    this.show.wait();
    start.doors(gate.doors);
    input.consume();
    this.race.run(-gate.left, this.ride.s, f, flow);
    this.track.reset(f);
    if (go) this.begin();
  }

  private results() {
    const { ui, save, input } = this.stage;
    const { ride, race, against, mode } = this;
    while (this.marks.length < SPLITS.length) this.marks.push(ride.time);
    const own = against && !this.tape.overflow ? race.runner(this.tape) : null;
    const parts = against ? race.parts(this.marks, against) : [];
    const loss = own && race.loss(this.marks, parts);
    this.phase = 'over';
    input.enabled = false;
    this.keep();
    if (mode === 'rival' && against && ride.time <= against.time) this.chosen = 0;
    const next = race.target(save.time, this.chosen);
    const gaps = own ? Array.from(own.stations, (s, i): [number, number] => [s, Math.min(i * TAPE_STEP, own.time) - against!.timeAt(s)]) : [];
    const drop = loss && slump(gaps, loss);
    this.outcome = {
      mode, time: ride.time, best: this.previous, last: this.outcome?.time ?? null, against: against && { bib: against.bib, by: ride.time - against.time, gaps, parts },
      next: { bib: next.bib, time: next.time }, kept: !this.tape.overflow,
      loss: loss && { ...loss, slump: drop, tip: drop && tip(own!, against!, this.course, drop, this.hits) }, top: ride.topSpeed, share: ride.close / ride.time,
    };
    ui.over(this.outcome);
  }
}
