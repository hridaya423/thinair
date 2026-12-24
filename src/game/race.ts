import { Vector3 } from 'three';
import { clamp, damp, lerp, smoothstep, Spring } from '../core/math';
import type { RiderState } from '../rider/avatar';
import type { Flight } from '../rider/flight';
import { Pose } from '../rider/pose';
import { BAY } from '../world/course/bay';
import type { Heightfield } from '../world/heightfield';
import { type Course, FINISH, SPLITS, START } from './course';
import { unpack } from './save';
import { Tape, TAPE_STEP } from './tape';
import { ghostly, OWN } from './riders';
import { Shoulder } from './shoulder';

const VISIBLE = 900;
const BEHIND = -30;
const SLACK = 5;
const FRAY = { ghost: { clear: 9, inside: 6 }, person: { clear: 0.9, inside: 0.4 }, out: 12, back: 4 };
const WAKE = { near: 3, full: 13, end: 27, side: 3.2, spread: 0.08, height: 5 };
const MERGE = { from: START + 45, to: START + 115 };
const SET = { from: -0.95, low: 0.1, loaded: 1, riding: 0.45 };

export interface Loss {
  name: string;
  by: number;
  from: number;
  to: number;
  clock: number;
  took: number;
}

export type Trace = [s: number, value: number][];

export interface Slump {
  s: number;
  time: number;
  gap: number;
  by: number;
}

export const SLUMP = 3;

export function slump(gaps: Trace, { from, to }: Loss): Slump | null {
  const span = SLUMP / TAPE_STEP;
  let worst: Slump | null = null;
  for (let i = 0; i + span < gaps.length; i++) {
    const [s, gap] = gaps[i];
    const [end, later] = gaps[i + span];
    if (s < from || end > to || later - gap <= (worst?.by ?? 0)) continue;
    worst = { s: (s + end) / 2, time: i * TAPE_STEP + SLUMP / 2, gap: (gap + later) / 2, by: later - gap };
  }
  return worst;
}

export type RivalFile = { bib: number; tape: string }[];

export function trace(tape: Tape, course: Course) {
  const p = new Vector3();
  let s = START;
  const stations = new Float64Array(tape.count);
  for (let i = 0; i < stations.length; i++) {
    tape.point(i, p);
    stations[i] = s = Math.max(s, course.project(p.x, p.z, s).s);
  }
  return stations;
}

export class Runner {
  readonly pose = new Pose();
  readonly vel = new Vector3();
  readonly state: RiderState;
  readonly stations: Float64Array;
  seen = false;
  fray = 1;
  ahead = 0;
  slip = 0;
  private readonly shoulder: Shoulder | null;
  private readonly recoil = new Spring(230, 14);

  constructor(readonly bib: number, readonly tape: Tape, private readonly course: Course, private readonly field: Heightfield) {
    this.state = { mode: 'snow', speed: 0, charge: 0, normal: new Vector3(0, 1, 0), trick: null, field };
    this.stations = trace(tape, course);
    this.shoulder = ghostly(bib) ? null : new Shoulder(tape);
  }

  get time() {
    return this.tape.duration;
  }

  begin() {
    this.seen = false;
    this.fray = this.shoulder ? 0 : 1;
    this.shoulder?.reset();
    this.recoil.reset();
    this.state.rub = 0;
    this.state.wingRoom = 0;
  }

  run(clock: number, s: number, me: Flight, dt: number, beside = 0) {
    const time = Math.max(clock, 0);
    const u = this.tape.sample(time);
    const i = this.tape.read(time, this.pose, this.vel, u);
    const { state, pose } = this;
    const at = lerp(this.stations[i], this.stations[i + 1], u - i);
    const aside = beside * BAY * (1 - smoothstep(MERGE.from, MERGE.to, at));
    this.ahead = at - s;
    const home = time >= this.tape.duration;
    if (aside) this.shift(aside, at);
    if (this.shoulder && !home) {
      if (clock > 0) {
        const next = me.events.length;
        this.shoulder.meet(me, pose, dt, time);
        const hit = me.events[next];
        if (hit?.type === 'rub') this.recoil.velocity += hit.side * (2.2 + 5 * hit.value);
      }
      state.rub = this.recoil.step(0, clamp(dt, 0, 0.033));
      const x = pose.pos.x - me.pos.x, z = pose.pos.z - me.pos.z;
      const c = Math.cos(pose.heading), sn = Math.sin(pose.heading);
      const across = x * c + z * sn;
      const near = smoothstep(5.6, 2.3, Math.abs(x * sn - z * c)) * smoothstep(4.5, 2, Math.abs(pose.pos.y - me.pos.y));
      const room = near * clamp(across * 1.5, -1, 1) * clamp(0.92 - Math.asin(Math.min(1, Math.abs(across) / 9)), 0, 0.74);
      state.wingRoom = damp(state.wingRoom ?? 0, room, 10, clamp(dt, 0, 0.05));
      me.wingRoom = -state.wingRoom;
    } else me.wingRoom = 0;
    state.mode = this.tape.mode(i);
    state.speed = clock > 0 ? this.vel.length() : 0;
    // Tapes store the flight path, not the clearance. Use the actual bed
    // at the interpolated position so the boots reach for the slope in time.
    const ground = this.field.height(pose.pos.x, pose.pos.z);
    if (state.mode === 'snow') {
      // A sample may span a lip. Only plant the edges (and emit spray)
      // while the skis still have a supporting surface under them.
      const bed = pose.pos.y > ground + 0.22 ? this.field.top(pose.pos.x, pose.pos.z, pose.pos.y + 0.22) : ground;
      if (pose.pos.y > bed + 0.22) state.mode = 'air';
      else pose.pos.y = bed;
    }
    state.altitude = pose.pos.y - ground;
    state.landing = state.mode === 'air' && this.tape.mode(i + 1) === 'snow' ? smoothstep(0.23, 1, u - i) : 0;
    state.charge = clock < 0 ? lerp(SET.low, SET.loaded, smoothstep(SET.from, 0, clock)) : state.mode === 'snow' ? SET.riding : 0;
    if (state.mode === 'snow' || state.landing) this.field.normal(pose.pos.x, pose.pos.z, state.normal);
    this.slip = Math.abs(pose.bank) * 0.4;
    const { inside, clear } = this.shoulder ? FRAY.person : FRAY.ghost;
    const want = 1 - smoothstep(inside, clear, pose.pos.distanceTo(me.pos));
    this.fray = clock > 0 ? damp(this.fray, want, want > this.fray ? FRAY.out : FRAY.back, dt) : want;
    this.seen = !home && this.ahead > BEHIND && this.ahead < VISIBLE && this.fray < 0.995;
  }

  private shift(aside: number, s: number) {
    const { pos } = this.pose;
    const heading = this.course.heading(s);
    const before = this.field.height(pos.x, pos.z);
    pos.x += Math.cos(heading) * aside;
    pos.z += Math.sin(heading) * aside;
    pos.y += this.field.height(pos.x, pos.z) - before;
  }

  timeAt(s: number) {
    const a = this.stations;
    let lo = 0;
    let hi = a.length - 1;
    if (s >= FINISH || s > a[hi]) return this.time;
    while (hi - lo > 1) {
      const m = (lo + hi) >> 1;
      if (a[m] < s) lo = m;
      else hi = m;
    }
    const fraction = clamp((s - a[lo]) / Math.max(a[hi] - a[lo], 1e-3), 0, 1);
    return lerp(lo * TAPE_STEP, hi === a.length - 1 ? this.tape.duration : hi * TAPE_STEP, fraction);
  }
}

export class Race {
  readonly ladder: Runner[];
  rival: Runner | null = null;
  own: Runner | null = null;
  guest: Runner | null = null;
  draft = 0;
  gap = 0;
  private blind = false;
  private leads = false;
  private beside = 0;
  private reached = 0;

  constructor(
    file: RivalFile,
    private readonly course: Course,
    private readonly field: Heightfield,
    private readonly change: (rival: Runner, passed: boolean) => void,
  ) {
    this.ladder = file.map(({ bib, tape }) => new Runner(bib, Tape.decode(unpack(tape)), course, field));
  }

  runner(tape: Tape, bib = OWN) {
    return new Runner(bib, tape, this.course, this.field);
  }

  beaten(time: number) {
    return this.ladder.filter((r) => time < r.time);
  }

  target(best: number, chosen = 0) {
    return this.ladder.find((r) => (chosen ? r.bib === chosen : !best || r.time <= best)) ?? this.ladder.at(-1)!;
  }

  parts(marks: number[], rival: Runner) {
    const behind = marks.map((mark, i) => mark - rival.timeAt(SPLITS[i].s));
    return behind.map((by, i) => by - (behind[i - 1] ?? 0));
  }

  loss(marks: number[], parts: number[]): Loss | null {
    const by = Math.max(...parts);
    if (by <= 0) return null;
    const i = parts.indexOf(by);
    const { name, s: to } = SPLITS[i];
    const clock = marks[i - 1] ?? 0;
    return { name, by, from: SPLITS[i - 1]?.s ?? START, to, clock, took: marks[i] - clock };
  }

  begin(rival: Runner | null) {
    this.draft = this.reached = this.gap = 0;
    this.beside = rival && ghostly(rival.bib) ? 0 : 1;
    this.blind = this.leads = false;
    rival?.begin();
    this.rival = rival;
  }

  run(clock: number, s: number, me: Flight, dt: number, blind = false) {
    const { rival } = this;
    if (!rival) return;
    this.reached = Math.max(s, this.reached);
    rival.run(clock, s, me, dt, this.beside);
    this.gap = clock - rival.timeAt(this.reached);
    const pull = rival.seen ? this.shelter(rival, me) : 0;
    this.draft = damp(this.draft, pull, pull > this.draft ? 6 : 3, dt);
    const earned = !this.blind;
    this.blind = blind;
    if (clock <= 0 || clock >= rival.time) return;
    if (this.leads ? rival.ahead < SLACK : rival.ahead > -SLACK) return;
    if (blind) return;
    this.leads = !this.leads;
    if (earned) this.change(rival, this.leads);
  }

  private shelter(r: Runner, me: Flight) {
    const dx = r.pose.pos.x - me.pos.x;
    const dz = r.pose.pos.z - me.pos.z;
    const along = dx * Math.sin(me.heading) - dz * Math.cos(me.heading);
    if (along < WAKE.near || along > WAKE.end || Math.abs(r.pose.pos.y - me.pos.y) > WAKE.height) return 0;
    const side = Math.abs(dx * Math.cos(me.heading) + dz * Math.sin(me.heading));
    return side < WAKE.side + along * WAKE.spread ? 1 - smoothstep(WAKE.full, WAKE.end, along) : 0;
  }
}
