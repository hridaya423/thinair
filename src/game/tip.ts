import { Vector3 } from 'three';
import { wrapAngle } from '../core/math';
import { HURDLES } from '../world/hurdles';
import type { WallHit } from '../world/obstacles';
import type { Course } from './course';
import { type Runner, SLUMP, type Slump } from './race';
import { TAPE_STEP } from './tape';

export interface Hit {
  time: number;
  what: string;
}

export interface Tip {
  s: number;
  speed: number;
  cause: 'hit' | 'pace' | 'line';
  at: string | null;
  way: 'left' | 'right' | 'over' | 'under' | 'fly' | 'ski' | 'glide' | null;
  faster: number;
}

const CAUSE = { before: 4, after: 1.5, share: 0.15 };
const FEEL = 5;
const LAG = 1.5;
const BESIDE = 8;
const WALLS = new Set(['wall', 'edge']);
const WALLED = { near: 2.5, snow: -3, tall: 14 };
const PLAIN = new Set(['tree', 'rock', 'net', 'snow', 'off']);
const TALL = new Set(['tree', 'pole', 'pylon', 'ice', 'wall', 'snow wall', 'chalet', 'building', 'rail', 'off']);
const APART = { hit: { across: 0.8, height: 3 }, line: { across: 3, height: 4 }, bend: 0.12, dive: 15 };

const mine = new Vector3();
const theirs = new Vector3();
const next = new Vector3();

function pace({ tape }: Runner, i: number) {
  return tape.point(i + 1, next).distanceTo(tape.point(i, theirs)) / TAPE_STEP;
}

function mean(runner: Runner, from: number, to: number) {
  let path = 0;
  for (let i = from; i < to; i++) path += pace(runner, i);
  return path / Math.max(to - from, 1);
}

function blow(own: Runner, time: number, hits: readonly Hit[]) {
  let worst: { i: number; speed: number; lost: number; what: string } | null = null;
  for (const hit of hits) {
    const i = Math.floor(hit.time / TAPE_STEP);
    if (hit.time < time - CAUSE.before || hit.time > time + CAUSE.after || i < 3 || i + FEEL >= own.tape.count - 1) continue;
    const speed = Math.min(pace(own, i - 3), pace(own, i - 2));
    let least = speed;
    for (let k = 1; k <= FEEL; k++) least = Math.min(least, pace(own, i + k));
    const lost = speed - least;
    if (lost > Math.max(speed * CAUSE.share, worst?.lost ?? 0)) worst = { i, speed, lost, what: hit.what };
  }
  return worst;
}

export function thing(what: string, s: number, { distance, owner, top, base }: WallHit) {
  const near = PLAIN.has(what) ? null : hurdle(s);
  if (near) return near;
  if (!WALLS.has(what) || distance > WALLED.near || (owner < 0 && owner !== WALLED.snow)) return what;
  return owner < 0 ? 'snow wall' : top - base > WALLED.tall ? 'building' : 'chalet';
}

function hurdle(s: number) {
  return HURDLES.find((h) => s > h.s - BESIDE && s < h.s + h.length + BESIDE)?.name ?? null;
}

function passing(what: string, across: number, height: number): Tip['way'] {
  if (!TALL.has(what) && Math.abs(height) > Math.max(APART.hit.height, Math.abs(across))) return height < 0 ? 'under' : 'over';
  return beside(across, APART.hit.across);
}

function beside(across: number, least: number) {
  if (Math.abs(across) < least) return null;
  return across > 0 ? 'right' : 'left';
}

export function tip(own: Runner, rival: Runner, course: Course, slump: Slump, hits: readonly Hit[]): Tip {
  const struck = blow(own, slump.time, hits);
  const i = struck?.i ?? Math.round(slump.time / TAPE_STEP);
  const s = own.stations[i];
  const j = Math.round(rival.timeAt(s) / TAPE_STEP);
  own.tape.point(i, mine);
  rival.tape.point(j, theirs);
  const across = course.project(theirs.x, theirs.z, s).across - course.project(mine.x, mine.z, s).across;
  const height = theirs.y - mine.y;
  if (struck) {
    const { speed, what } = struck;
    return { s, speed, cause: 'hit', at: what, way: passing(what, across, height), faster: 0 };
  }

  const from = Math.round((slump.time - SLUMP / 2) / TAPE_STEP);
  const to = from + SLUMP / TAPE_STEP;
  const [start, end] = [from, to].map((k) => Math.round(rival.timeAt(own.stations[k]) / TAPE_STEP));
  const faster = mean(rival, start, end) - mean(own, from, to);
  const place = { s, speed: 0, at: hurdle(s), faster };
  if (faster < LAG) {
    const bend = wrapAngle(course.heading(own.stations[to]) - course.heading(own.stations[from]));
    return { ...place, cause: 'line', way: height > APART.dive ? 'glide' : beside(bend, APART.bend) ?? beside(across, APART.line.across) };
  }
  const mode = rival.tape.mode(j);
  const other = mode === own.tape.mode(i) ? null : mode === 'air' ? 'fly' : 'ski';
  return { ...place, cause: 'pace', way: height < -APART.line.height ? 'under' : beside(across, APART.line.across) ?? other };
}
