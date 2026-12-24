import { CatmullRomCurve3, Vector3 } from 'three';
import { WIND_DIR } from './wind';
import { PISTE_BOX } from './snowpack';
import { GRID, HALF, type Heightfield } from './heightfield';
import { drift as mottle, lerp, mulberry, smoothstep, TAU } from '../core/math';
import type { Cover } from './patches';
import { PAW, RUT, TAIL } from './tracks';
import type { Site } from './site';
import { KICKER } from './hurdles';
import { half, LIPS } from './track';
import { Paint } from './course/layout';

const LANE = 8.6;
const STEP = 6.8;
const SHARE = { middle: [0.42, 0.24, 0.26, 0.08], edge: [0.14, 0.34, 0.3, 0.22] };
const STRIDE = 1.6;
const TIGHT = 0.2;
const CLIMBS = [...LIPS.map(({ s, length }) => [s - length - 3, s + 2]), [2908, 2941], [KICKER.from - 6, KICKER.to + 2]];
const RACED = 0, PLOUGHED = 3;

export function pisteCover(site: Site): Cover {
  const random = mulberry(9127);
  const rows: number[][] = [];
  for (let s = 1846; s < 4540; s += STEP) {
    const reach = half(s) + 5;
    const lanes = Math.ceil((reach * 2) / LANE);
    const climb = CLIMBS.some(([from, to]) => s > from && s < to);
    for (let i = 0; i < lanes; i++) {
      const offset = ((i + 0.5) / lanes - 0.5) * reach * 2 + (random() - 0.5) * 3;
      const p = site.beside(s + (random() - 0.5) * 3, offset);
      const heading = p.heading + (random() - 0.5) * 0.34;
      const share = smoothstep(half(s) * 0.45, half(s), Math.abs(offset));
      const used = mottle(p.x, p.z, 21) * 0.62 + mottle(p.x, p.z, 57) * 0.38;
      let pick = random();
      const kind = climb ? (share < 0.6 ? RACED : PLOUGHED) : SHARE.middle.findIndex((m, k) => (pick -= m + (SHARE.edge[k] - m) * share) < 0);
      rows.push([p.x, p.z, Math.sin(heading), -Math.cos(heading), Math.max(0, kind), random() < 0.5 ? -1 : 1, lerp(climb ? 0.85 : 0.42, 1.15, smoothstep(0.42, 0.64, used + (random() - 0.5) * 0.12)), random()]);
    }
  }
  rows.sort((a, b) => a[7] - b[7]);
  return { place: rows.flatMap((r) => r.slice(0, 4)), form: rows.flatMap((r) => r.slice(4, 7)) };
}

export function pisteWear(site: Site, poles: number[]) {
  const random = mulberry(5494);
  const ends: number[] = [], form: number[] = [];
  const finish = site.beside(4520, 0);
  const [wx, wz] = WIND_DIR;
  const drift = (x: number, z: number, r: number) => {
    if (Math.hypot(x - finish.x, z - finish.z) > 165) return;
    const w = Math.min(1.7, r * 1.2 + 0.24);
    const l = w * (4.5 + random() * 3.8);
    const d = (random() - 0.5) * w;
    ends.push(x - wx * w, z - wz * w, x + wx * l - wz * d, z + wz * l + wx * d);
    form.push(w, Math.min(1.45, w * 2.55), TAIL, 0);
  };
  const planted = (x: number, z: number) => {
    const from = random() * TAU;
    for (let k = 0, steps = 3 + Math.floor(random() * 4); k < steps; k++) {
      const a = from + k * (0.5 + random() * 0.4);
      const r = 0.34 + random() * 0.3;
      const toe = a + Math.PI + (random() - 0.5) * 1.2;
      const px = x + Math.cos(a) * r, pz = z + Math.sin(a) * r;
      ends.push(px - Math.cos(toe) * 0.15, pz - Math.sin(toe) * 0.15, px + Math.cos(toe) * 0.15, pz + Math.sin(toe) * 0.15);
      form.push(0.066, 0.55 + random() * 0.5, PAW, k % 2 ? 1 : -1);
    }
    for (let k = 0, lumps = 5 + Math.floor(random() * 6); k < lumps; k++) {
      const a = random() * TAU, r = 0.13 + random() ** 2 * 0.62, size = 0.03 + random() * 0.075, turn = random() * TAU;
      const px = x + Math.cos(a) * r, pz = z + Math.sin(a) * r;
      ends.push(px - Math.cos(turn) * size, pz - Math.sin(turn) * size, px + Math.cos(turn) * size, pz + Math.sin(turn) * size);
      form.push(size * 0.55, 0.6 + random() * 0.7, TAIL, 0.1 + random() * 0.12);
    }
  };
  for (let i = 0; i < poles.length; i += 6) {
    drift(poles[i], poles[i + 2], Math.abs(poles[i + 4]));
    if (poles[i + 5] !== Paint.Steel) planted(poles[i], poles[i + 2]);
  }
  site.obstacles.forPosts(finish.x, finish.z, 165, (p) => {
    if (p.kind !== 'flex' && p.kind !== 'pole') drift(p.x, p.z, p.trunk);
  });
  for (const item of site.items) {
    if (Math.abs(item.x - finish.x) > 165 || Math.abs(item.z - finish.z) > 165) continue;
    if (Math.abs(site.field.height(item.x, item.z) - item.y) > 1) continue;
    drift(item.x, item.z, item.name === 'groomer' ? 2.2 : 0.45 * item.scale);
  }
  const rolls = site.terrain.rolls;
  for (let i = 0; i < rolls.length; i += 5) {
    let x = rolls[i], z = rolls[i + 1];
    for (let j = 0; j < 5; j++) {
      const u = x + rolls[i + 2] * (0.8 + random() * 0.55);
      const v = z + rolls[i + 3] * (0.8 + random() * 0.55);
      ends.push(x, z, u, v);
      form.push(rolls[i + 4] * (0.8 - j * 0.09), 0.93 - j * 0.17, RUT, random() - 0.5);
      x = u;
      z = v;
    }
  }
  rolls.length = 0;
  site.terrain.tracks.scuff(ends, form);
}

export function wear(field: Heightfield, ground: Uint8Array, groundSize: number, piste: Float32Array) {
  const random = mulberry(907);
  const ends: number[] = [];
  const form: number[] = [];
  const [px0, pz0, pw, ph] = PISTE_BOX;
  const cols = pw / 2;
  const away = (x: number, z: number) => {
    const i = Math.floor((x - px0) / 2);
    const j = Math.floor((z - pz0) / 2);
    return i < 0 || j < 0 || i >= cols || j >= ph / 2 ? 1e4 : piste[(j * cols + i) * 2 + 1];
  };
  const rocky = (x: number, z: number) => {
    const i = Math.min(Math.max(Math.floor(((x + HALF) / GRID) * groundSize), 0), groundSize - 1);
    const j = Math.min(Math.max(Math.floor(((z + HALF) / GRID) * groundSize), 0), groundSize - 1);
    return ground[(j * groundSize + i) * 4] > 90;
  };
  const add = (x0: number, z0: number, x1: number, z1: number, width: number, depth: number, bend: number, kind = RUT) => {
    ends.push(x0, z0, x1, z1);
    form.push(width, depth, kind, bend);
  };

  const extend = (rail: number[], x: number, z: number, depth: number, bend: number) => {
    rail.push(x, z);
    if (rail.length < 6) return;
    const [ax, az, bx, bz] = rail;
    rail.splice(0, 2);
    const parts = Math.abs(bend) > 0.3 ? 3 : 1;
    let u = (ax + bx) / 2, v = (az + bz) / 2;
    for (let k = 1; k <= parts; k++) {
      const t = k / parts;
      const [a, c] = [(1 - t) ** 2 / 2, t ** 2 / 2];
      const px = ax * a + bx * (1 - a - c) + x * c, pz = az * a + bz * (1 - a - c) + z * c;
      add(u, v, px, pz, 0.055, depth, bend);
      u = px;
      v = pz;
    }
  };

  const run = (x: number, z: number, length: number, traverse: number, depth: number) => {
    const left: number[] = [], right: number[] = [];
    const turn = 5 + random() * 16;
    const swing = 0.25 + random() * 0.9;
    const side = random() < 0.5 ? -1 : 1;
    const stance = 0.13 + random() * 0.12;
    const phase = random() * 6.3;
    let dx = 0;
    let dz = 0;
    for (let s = 0, first = true; s < length; s += STRIDE) {
      const gx = (field.height(x + 4, z) - field.height(x - 4, z)) / 8;
      const gz = (field.height(x, z + 4) - field.height(x, z - 4)) / 8;
      const steep = Math.hypot(gx, gz);
      if (steep < 0.07 || steep > 1.1 || rocky(x, z) || Math.abs(x) > HALF - 8 || Math.abs(z) > HALF - 8) return;
      const fx = -gx / steep;
      const fz = -gz / steep;
      const s1 = Math.sin(s / turn + phase) * swing;
      let wx = traverse ? -fz * side + fx * 0.22 : fx - fz * s1;
      let wz = traverse ? fx * side + fz * 0.22 : fz + fx * s1;
      const w = Math.hypot(wx, wz);
      wx /= w;
      wz /= w;
      const want = Math.atan2(dx * wz - dz * wx, dx * wx + dz * wz);
      const yaw = first ? Math.atan2(wz, wx) : Math.atan2(dz, dx) + Math.max(-TIGHT, Math.min(TIGHT, want * 0.4));
      const bend = first ? 0 : Math.max(-1, Math.min(1, Math.sin(yaw - Math.atan2(dz, dx)) * 6));
      dx = Math.cos(yaw);
      dz = Math.sin(yaw);
      x += dx * STRIDE;
      z += dz * STRIDE;
      first = false;
      if (traverse && away(x, z) < 11) {
        left.length = right.length = 0;
        continue;
      }
      extend(left, x - dz * stance, z + dx * stance, depth, bend);
      extend(right, x + dz * stance, z - dx * stance, depth, bend);
    }
  };

  const pick = (wanted: (x: number, z: number) => boolean): [number, number] => {
    for (let tries = 0; tries < 40; tries++) {
      const x = px0 + random() * pw;
      const z = pz0 + random() * ph;
      if (wanted(x, z)) return [x, z];
    }
    return [px0 + random() * pw, pz0 + random() * ph];
  };

  for (let i = 0; i < 170; i++) run(...pick((x, z) => away(x, z) < 20), 30 + random() * 160, 0, 0.12 + random() * 0.14);
  for (let i = 0; i < 300; i++) run(...pick((x, z) => away(x, z) > 18 && away(x, z) < 150), 60 + random() * 240, 0, 0.45 + random() * 0.6);
  for (let i = 0; i < 160; i++) run((random() - 0.5) * 3200, (random() - 0.5) * 3200, 80 + random() * 260, 0, 0.6 + random() * 0.6);
  for (let i = 0; i < 40; i++) run(...pick((x, z) => away(x, z) > 25 && away(x, z) < 300), 90 + random() * 250, 1, 0.6 + random() * 0.4);

  for (let i = 0; i < 90; i++) {
    let [x, z] = pick((qx, qz) => away(qx, qz) > 9 && away(qx, qz) < 45);
    let heading = random() * 6.3;
    const gait = 0.32 + random() * 0.45;
    for (let k = 0; k < 110; k++) {
      heading += (random() - 0.5) * 0.35;
      x += Math.cos(heading) * gait;
      z += Math.sin(heading) * gait;
      if (rocky(x, z)) break;
      const off = k % 2 ? 0.07 : -0.07;
      const ax = x - Math.sin(heading) * off;
      const az = z + Math.cos(heading) * off;
      add(ax, az, ax + Math.cos(heading) * 0.09, az + Math.sin(heading) * 0.09, 0.038, away(x, z) < 9 ? 0.26 : 0.6, 0, PAW);
    }
  }
  const traverse = new CatmullRomCurve3([
    [997, -474], [1016, -524], [1059, -574], [1067, -643], [1064, -691], [1044, -752],
    [998, -787], [953, -821], [916, -849], [869, -866], [828, -869], [757, -897], [700, -951],
  ].map(([x, z]) => new Vector3(x, 0, z)));
  const road = traverse.getSpacedPoints(320);
  for (const side of [-1, 1]) {
    let x = 0, z = 0;
    for (let i = 0; i < road.length; i++) {
      const p = road[i];
      const dir = traverse.getTangentAt(i / (road.length - 1));
      const a = p.x - dir.z * 2.15 * side, b = p.z + dir.x * 2.15 * side;
      if (i && !rocky(a, b)) add(x, z, a, b, 0.135, Math.min(1, i / 10, (road.length - i) / 15), side);
      x = a;
      z = b;
    }
  }
  for (let i = 0; i < 17; i++) {
    const p = traverse.getPointAt(random());
    run(p.x + random() * 64, p.z - random() * 70, 54 + random() * 150, 0, 0.85 + random() * 0.45);
  }
  return { ends: new Float32Array(ends), form: new Float32Array(form) };
}
