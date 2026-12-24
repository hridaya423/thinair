import { Vector3 } from 'three';
import { clamp } from '../core/math';
import { CHAIRS } from './hurdles';
import { Cable } from './obstacles';
import type { Item, Site } from './site';

const TOP = new Vector3(1172, 0, 1218);
const BOTTOM = new Vector3(982, 0, -382);
const ROPE = { x: 2.25, y: 11.65 };
const STATION = { x: 2.25, y: 4.6, z: -7 };
const CHAIR_GAP = 15;
const CAR = { x: 3, y: 25 };

const CLEARINGS = [[992.5, -591, 988.5, -656, 11], [TOP.x, TOP.z, BOTTOM.x, BOTTOM.z, 6], [484, -930, 484, -930, 11], [80, -900, 80, -900, 13]];

export function cleared(x: number, z: number) {
  return CLEARINGS.some(([ax, az, bx, bz, reach]) => {
    const ex = bx - ax;
    const ez = bz - az;
    const t = clamp(((x - ax) * ex + (z - az) * ez) / (ex * ex + ez * ez || 1), 0, 1);
    return Math.hypot(x - ax - ex * t, z - az - ez * t) < reach;
  });
}

function span(a: Vector3, b: Vector3, radius: number, out: Vector3[]) {
  const length = a.distanceTo(b);
  const sag = (length * length) / (8 * radius);
  const n = Math.ceil(length / 6);
  for (let i = out.length ? 1 : 0; i <= n; i++) {
    const t = i / n;
    const p = new Vector3().lerpVectors(a, b, t);
    p.y -= 4 * sag * t * (1 - t);
    out.push(p);
  }
  return out;
}

function streetLift(site: Site, ropes: Cable[]) {
  const dx = -7 / Math.sqrt(50), dz = 1 / Math.sqrt(50);
  const yaw = Math.atan2(-dx, -dz);
  const at = (d: number, x: number, y: number) => new Vector3(640 + dx * d - dz * x, y, -988 + dz * d + dx * x);
  const support = (d: number, height: number, wheel = 0) => {
    const p = at(d, 0, 0);
    const ground = site.field.height(p.x, p.z);
    site.put(wheel ? 'lift_return' : 'lift_pylon', p.x, ground, p.z, yaw + (wheel < 0 ? Math.PI : 0) + Math.sin(d * 1.7) * 0.03, { scale: height / (wheel ? STATION.y : ROPE.y), phase: height, sway: wheel ? 0 : 0.016 });
    return ground + height;
  };
  const upper = [{ d: 27, y: support(27, 6, -1) }, { d: 36, y: support(36, ROPE.y) }, { d: 88, y: support(88, ROPE.y) }];
  const start = 140, end = 256;
  const head = support(start, 7.15);
  const foot = support(end, 3.96, 1);
  upper.push({ d: start, y: head });
  const low = (d: number, side: number) => {
    const t = (d - start) / (end - start);
    return at(d, side, head + (foot - head) * t - 4 * 6.29 * t * (1 - t));
  };
  for (const side of [-ROPE.x, ROPE.x]) {
    const points: Vector3[] = [];
    for (let i = 1; i < upper.length; i++) span(at(upper[i - 1].d, side, upper[i - 1].y), at(upper[i].d, side, upper[i].y), 600, points);
    for (let d = start + 1; d <= end; d++) points.push(low(d, side));
    const rope = new Cable(side < 0 ? 'street_L' : 'street_R', points);
    ropes.push(rope);
    const p = new Vector3();
    for (const s of side < 0 ? [27, 57, 85, 105] : [21, 49, 78, 98]) {
      rope.sample(s, p);
      site.put('lift_chair', p.x, p.y, p.z, yaw + (side < 0 ? 0 : Math.PI) + Math.sin(s) * 0.05, { phase: s * 2.4, sway: 0.02 });
    }
  }
  return CHAIRS.map(({ d }, i) => {
    const p = low(d, ROPE.x);
    return site.put('lift_chair', p.x, p.y, p.z, yaw + Math.PI + Math.sin(i * 2.3 + 1) * 0.07, { phase: 0.7 + 2.6 * i, sway: 0.014 + 0.007 * i });
  });
}

export function buildLift(site: Site) {
  const { field } = site;
  const d = new Vector3().subVectors(BOTTOM, TOP).normalize();
  const total = TOP.distanceTo(BOTTOM);
  const yaw = Math.atan2(-d.x, -d.z);
  const at = (s: number, side: number) => ({ x: TOP.x + d.x * s - d.z * side, z: TOP.z + d.z * s + d.x * side });
  const ground = (s: number, side = 0) => {
    const p = at(s, side);
    return field.height(p.x, p.z);
  };

  const station = (near: number, facing: number) => {
    let best = near;
    let rough = Infinity;
    for (let s = near - (facing < 0 ? 90 : 30); s <= near + 30; s += 3) {
      const p = at(s, 0);
      const q = at(s + 7 * facing, 0);
      const r = Math.abs(ground(s - 7) - ground(s + 7)) + Math.abs(ground(s, -4) - ground(s, 4));
      const cost = r + Math.abs(s - near) * 0.01 + Math.max(0, ground(s - 9 * facing + 16 * facing) - ground(s)) * 3 + (site.lineDistance(p.x, p.z) < 14 || site.lineDistance(q.x, q.z) < 14 ? 100 : 0);
      if (cost < rough) {
        rough = cost;
        best = s;
      }
    }
    const p = at(best, 0);
    const turn = facing > 0 ? yaw : yaw + Math.PI;
    const item = site.put('lift_station', p.x, site.floor(p.x, p.z, turn, 3.6, 7) + 0.3, p.z, turn);
    site.box(p.x, p.z, turn, 3.6, 7, item.y - 1, item.y + 5.4);
    site.lamps(item, 0.4);
    return { s: best - STATION.z * facing, y: item.y + STATION.y };
  };
  const top = station(0, 1);
  const bottom = station(total, -1);

  const cost = (s: number) => {
    const p = at(s, 0);
    if (site.lineDistance(p.x, p.z) < 9 || site.wallWithin(p.x, p.z, 6)) return Infinity;
    const steep = site.slope(p.x, p.z);
    return steep > 40 ? Infinity : steep * 0.02;
  };
  const samples = [-ROPE.x, ROPE.x].map((side) => Array.from({ length: Math.ceil((bottom.s - top.s) / 4) + 1 }, (_, i) => {
    const p = at(top.s + i * 4, side);
    return { ground: field.height(p.x, p.z), near: site.lineDistance(p.x, p.z) < 8 };
  }));
  const clearance = (a: number, ya: number, b: number, yb: number) => {
    const sag = ((b - a) * (b - a)) / 4800;
    let penalty = 0;
    for (let k = 1; k < 16; k++) {
      const t = k / 16;
      const s = a + (b - a) * t;
      const rope = ya + (yb - ya) * t - 4 * sag * t * (1 - t);
      for (const side of samples) {
        const under = side[Math.round((s - top.s) / 4)];
        const clear = rope - under.ground;
        penalty += Math.max(0, 6.5 - clear) * 2;
        if (under.near) penalty += Math.max(0, 7.5 - clear) * 6 + Math.max(0, clear - 14.5) * 6;
      }
    }
    return penalty;
  };

  const step = 2;
  const nodes = Math.floor((bottom.s - top.s) / step);
  const best = new Array<number>(nodes + 1).fill(Infinity);
  const from = new Array<number>(nodes + 1).fill(-1);
  const scales = [0.8, 1, 1.25, 1.55];
  const scaled = new Array<number>(nodes + 1).fill(1);
  best[0] = 0;
  const height = (i: number, scale: number) => ground(top.s + i * step) + ROPE.y * scale;
  for (let i = 1; i <= nodes; i++) {
    const last = i === nodes;
    const own = last ? 0 : cost(top.s + i * step);
    if (own === Infinity) continue;
    for (const scale of last ? [1] : scales) {
      for (let j = Math.max(0, i - 60); j <= i - 20; j++) {
        if (best[j] === Infinity) continue;
        const length = (i - j) * step;
        const loose = Math.max(0, 85 - length) + Math.max(0, length - 95);
        const c = best[j] + own + Math.abs(scale - 1) * 6 + loose * (last ? 0.2 : 1.5)
          + clearance(top.s + j * step, j ? height(j, scaled[j]) : top.y, top.s + i * step, last ? bottom.y : height(i, scale));
        if (c < best[i]) {
          best[i] = c;
          from[i] = j;
          scaled[i] = scale;
        }
      }
    }
  }
  const chain: number[] = [];
  for (let i = from[nodes]; i > 0; i = from[i]) chain.unshift(i);

  const supports = [{ s: top.s, y: top.y }];
  for (const i of chain) {
    const s = top.s + i * step;
    const p = at(s, 0);
    const scale = scaled[i];
    const item = site.put('lift_pylon', p.x, ground(s), p.z, yaw + Math.sin(s * 1.3) * 0.022, { scale, phase: ROPE.y * scale, sway: 0.013 });
    site.post(p.x, p.z, item.y, ROPE.y * scale, 0.5);
    site.lamps(item, 0.34);
    supports.push({ s, y: item.y + ROPE.y * scale });
  }
  supports.push({ s: bottom.s, y: bottom.y });

  const ropes = [-1, 1].map((side) => {
    const pts: Vector3[] = [];
    for (let i = 1; i < supports.length; i++) {
      const [a, b] = [supports[i - 1], supports[i]];
      const p = at(a.s, side * ROPE.x);
      const q = at(b.s, side * ROPE.x);
      span(new Vector3(p.x, a.y, p.z), new Vector3(q.x, b.y, q.z), 600, pts);
    }
    return new Cable(side < 0 ? 'lift_L' : 'lift_R', pts);
  });

  const chairs: { item: Item; distance: number }[] = [];
  const hang = new Vector3();
  ropes.forEach((rope, k) => {
    for (let s = 9 + k * 8; s < rope.length - 9; s += CHAIR_GAP) {
      rope.sample(s, hang);
      if (hang.y - field.height(hang.x, hang.z) < 4.8) continue;
      const turn = k ? yaw : yaw + Math.PI;
      const phase = chairs.length * 2.4;
      const item = site.put('lift_chair', hang.x, hang.y, hang.z, turn + Math.sin(phase * 1.9) * 0.05, { phase, sway: 0.03 + 0.021 * Math.sin(chairs.length * 7.1) });
      chairs.push({ item, distance: site.lineDistance(hang.x, hang.z) + Math.abs(hang.y - 4 - field.height(hang.x, hang.z) - 5) });
    }
  });
  const famous = chairs.reduce((a, b) => (b.distance < a.distance ? b : a)).item;
  famous.name = 'lift_chair19';
  for (const c of chairs) site.lamps(c.item, 0.22, 'chair');

  return { ropes, parked: streetLift(site, ropes), chair19: new Vector3(famous.x, famous.y - 3.6, famous.z) };
}

export function buildCableCar(site: Site, dock: Vector3[] | null) {
  const { field } = site;
  const a = new Vector3(80, 0, -900);
  const b = new Vector3(-780, 0, -590);
  const d = new Vector3().subVectors(b, a).normalize();
  const yaw = Math.atan2(-d.x, -d.z);
  const flat = a.distanceTo(b);
  const tower = (t: number) => {
    const x = a.x + (b.x - a.x) * t;
    const z = a.z + (b.z - a.z) * t;
    const item = site.put('cablecar_pylon', x, site.floor(x, z, yaw, 2, 2) + 0.2, z, yaw);
    site.post(x, z, item.y, CAR.y, 1.6);
    site.lamps(item, 0.4);
    return item;
  };
  const towers = (dock ? [0.75, 1] : [0, 0.1, 0.75, 1]).map(tower);

  const ropes = [-1, 1].map((side, k) => {
    const supports = towers.map((t) => new Vector3(t.x - d.z * side * CAR.x, t.y + CAR.y, t.z + d.x * side * CAR.x));
    if (dock) supports.unshift(dock[k]);
    const pts: Vector3[] = [];
    for (let i = 1; i < supports.length; i++) span(supports[i - 1], supports[i], 2600, pts);
    return new Cable(k ? 'cablecar_R' : 'cablecar_L', pts);
  });

  const at = new Vector3();
  const along = new Vector3();
  const cabins = ropes.map((rope, k) => {
    let s = 0;
    const want = clamp((k ? 0.9 : 0.34) * flat, 0, flat);
    while (s < rope.length && Math.hypot(rope.sample(s, at).x - a.x, at.z - a.z) < want) s += 2;
    rope.sample(s, at, along);
    const facing = -along.x * Math.sin(yaw) - along.z * Math.cos(yaw);
    const item = site.put('cablecar_cabin', at.x, at.y, at.z, yaw, { phase: k * 1.9, sway: 0.008, slope: Math.atan2(along.y, facing) });
    site.lamps(item, 0.3);
    return new Vector3(at.x, Math.max(at.y - 3.4, field.height(at.x, at.z)), at.z);
  });
  return { ropes, gorgeCabin: cabins[0] };
}
