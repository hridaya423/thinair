import { readFileSync, writeFileSync } from 'node:fs';
import { Vector3 } from 'three';
import { mulberry, smoothstep } from '../../src/core/math';
import { Tape } from '../../src/game/tape';
import { headless } from '../../tools/headless';

const KINDS = ['shrub_alder', 'shrub_willow', 'shrub_sparse', 'tuft_tall', 'tuft_flat', 'tuft_thin', 'branch', 'berm', 'berm', 'berm', 'strewn', 'strewn', 'strewn', 'clod', 'clod', 'clod', 'rolled', 'melt'];
const [ALDER, WILLOW, SPARSE, TALL, FLAT, THIN, BRANCH, BERM] = KINDS.keys();
const [STREWN, CLOD, ROLLED, MELT] = ['strewn', 'clod', 'rolled', 'melt'].map((k) => KINDS.indexOf(k));
const MOST = 60000;
const SIZE = 3.2;
const NEAR = 260;
const GORGE = 3480;
const SUN = 240 * (Math.PI / 180);
const PLOUGHED = [[420, 640, 17], [880, 1130, -18], [1180, 1420, 24], [1500, 1760, -21], [1840, 2170, 15], [1900, 2130, -27], [2080, 2300, -14], [2240, 2480, 19], [2560, 2760, 16], [2700, 2960, -15], [2960, 3130, 17], [3080, 3330, -17], [3280, 3520, 18], [3400, 3640, -16], [3500, 3700, 24]];

const { ground, course } = headless();
const { field, obstacles, trees } = ground;
const planes = readFileSync(process.argv[2]);
const at = (x: number, z: number, plane: number) => planes[plane * 2048 * 2048 + Math.floor((z + 2048) / 2) * 2048 + Math.floor((x + 2048) / 2)] / 255;
const [ROCK, GROOMED, SHADE, PATH] = [0, 1, 2, 3];

const hashed = (cell: number) => {
  const map = new Map<number, [number, number][]>();
  const key = (i: number, j: number) => i * 8192 + j;
  const slot = (v: number) => Math.floor((v + 2048) / cell);
  return {
    add(x: number, z: number) {
      const k = key(slot(x), slot(z));
      const list = map.get(k);
      if (list) list.push([x, z]);
      else map.set(k, [[x, z]]);
    },
    gap(x: number, z: number, reach: number) {
      let best = reach;
      const n = Math.ceil(reach / cell);
      for (let i = -n; i <= n; i++) for (let j = -n; j <= n; j++) {
        for (const [a, b] of map.get(key(slot(x) + i, slot(z) + j)) ?? []) best = Math.min(best, Math.hypot(x - a, z - b));
      }
      return best;
    },
  };
};

const line = hashed(12);
for (let s = 0; s < course.length; s += 1) {
  const p = course.at(s);
  line.add(p.x, p.z);
}
const marks = Array.from({ length: Math.floor(course.length / 10) }, (_, i) => {
  const c = course.at(i * 10);
  return { s: i * 10, x: c.x, z: c.z };
});
const along = (x: number, z: number) => marks.reduce((a, b) => (Math.hypot(b.x - x, b.z - z) < Math.hypot(a.x - x, a.z - z) ? b : a)).s;
const flown = hashed(12);
const landings = hashed(24);
const tape = Tape.decode(new Uint8Array(readFileSync('public/data/record.bin')));
const p = new Vector3();
const q = new Vector3();
for (let i = 0; i < tape.count - 1; i++) {
  tape.point(i, p);
  tape.point(i + 1, q);
  for (let t = 0; t < 1; t += 0.25) flown.add(p.x + (q.x - p.x) * t, p.z + (q.z - p.z) * t);
  if (tape.mode(i) === 'air' && tape.mode(i + 1) === 'snow') landings.add(q.x, q.z);
}
const wood = hashed(12);
for (const t of trees) if (t.height > 4) wood.add(t.x, t.z);
const stones = hashed(6);
const blocks = new Float32Array(new Uint8Array(readFileSync('public/data/boulders.bin')).buffer);
for (let o = 0; o < blocks.length; o += 14) stones.add(blocks[o], blocks[o + 2]);

const random = mulberry(4127);
const gauss = () => Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(6.2832 * random());
const pick = (from: number, count = 3) => from + Math.floor(random() * count);
const power = (lo: number, hi: number, k: number) => {
  const a = lo ** (1 - k);
  return (a + random() * (hi ** (1 - k) - a)) ** (1 / (1 - k));
};
const wave = (x: number, z: number, cell: number, seed: number) => {
  const u = x / cell;
  const v = z / cell;
  const i = Math.floor(u);
  const j = Math.floor(v);
  const h = (a: number, b: number) => {
    const s = Math.sin((i + a) * 127.1 + (j + b) * 311.7 + seed * 74.7) * 43758.5453;
    return s - Math.floor(s);
  };
  const fu = smoothstep(0, 1, u - i);
  const fv = smoothstep(0, 1, v - j);
  return (h(0, 0) * (1 - fu) + h(1, 0) * fu) * (1 - fv) + (h(0, 1) * (1 - fu) + h(1, 1) * fu) * fv;
};

const normal = new Vector3();
const wall = { distance: 0, nx: 0, nz: 0, tx: 0, tz: 0, top: 0, base: 0, owner: 0 };
const land = (x: number, z: number) => {
  field.normal(x, z, normal, 1.5);
  const slope = Math.acos(normal.y);
  const flat = Math.hypot(normal.x, normal.z) + 1e-6;
  return { slope: slope * 180 / Math.PI, sunny: (normal.x * Math.sin(SUN) - normal.z * Math.cos(SUN)) / flat, fall: Math.atan2(normal.z, normal.x) };
};
const open = (x: number, z: number, room: number) => {
  if (Math.max(Math.abs(x), Math.abs(z)) > 2030) return false;
  const y = field.height(x, z);
  if (field.roof(x, z) > y - 0.5 || at(x, z, ROCK) > 0.4) return false;
  if (obstacles.nearestWall(x, y + 0.5, z, room, wall)) return false;
  let clear = true;
  obstacles.forPosts(x, z, room, (post, d) => {
    if (d < post.trunk + room * 0.6) clear = false;
  });
  return clear;
};

const rib = (x: number, z: number) => {
  const around = [[5, 0], [-5, 0], [0, 5], [0, -5]].reduce((sum, [a, b]) => sum + field.height(x + a, z + b), 0) / 4;
  return field.height(x, z) - around > 0.45 && land(x, z).slope > 30;
};
const rows: { x: number; z: number; kind: number; size: number; yaw: number; aux: number }[] = [];
const tally: Record<string, number> = {};
const put = (kind: number, x: number, z: number, size: number, yaw = random() * Math.PI * 2, aux = random()) => {
  const name = KINDS[kind];
  const berm = name === 'berm';
  const melt = name === 'melt';
  const plant = kind < BERM;
  if (Math.max(Math.abs(x), Math.abs(z)) > 2030) return false;
  const groomed = at(x, z, GROOMED);
  if ((plant || melt) && groomed > 0.06 || (plant && at(x, z, PATH) > 0.3)) return false;
  const tall = plant ? size * (kind === BRANCH ? 0.3 : kind >= TALL ? 0.6 : 1) : berm ? 0.5 * size : 0;
  const wild = (tall > 0.35 || melt) && along(x, z) > GORGE;
  if (tall > 0.35 && Math.min(line.gap(x, z, 10), flown.gap(x, z, 10)) < (wild ? 8.5 : 5.5)) return false;
  if (melt && wild) {
    if (Math.min(line.gap(x, z, 13), flown.gap(x, z, 13)) < 12 || landings.gap(x, z, 48) < 45) return false;
    if (stones.gap(x, z, 4) > 3 && wood.gap(x, z, 4) > 2.6 && !rib(x, z)) return false;
    size = Math.min(size, 1.5);
  }
  const gap = Math.min(line.gap(x, z, 9), flown.gap(x, z, 9));
  if (gap < (berm ? 3 + size * 5 : melt ? 6 : name === 'strewn' ? 3.2 : 1.2 + size * 6)) return false;
  if ((berm || melt) && landings.gap(x, z, 24) < 22) return false;
  if ((berm || name === 'strewn') && land(x, z).slope > (berm ? 34 : 40)) return false;
  if (!open(x, z, berm ? 1.4 : plant ? 0.35 : 0.7)) return false;
  rows.push({ x, z, kind, size, yaw: ((yaw / (Math.PI * 2)) % 1 + 1) % 1, aux });
  tally[name] = (tally[name] ?? 0) + 1;
  return true;
};
const clods = (x: number, z: number, count: number, spread: number, most = 0.3) => {
  for (let i = 0; i < count; i++) put(pick(CLOD), x + gauss() * spread, z + gauss() * spread, power(0.04, most, 2.3));
};
const bank = (points: [number, number][], scale: number, seed: number, share: number) => {
  let left = 0;
  for (let i = 1; i < points.length; i++) {
    const [ax, az] = points[i - 1];
    const [bx, bz] = points[i];
    const step = Math.hypot(bx - ax, bz - az);
    const yaw = Math.atan2(bz - az, bx - ax);
    for (left += step; left > 0; ) {
      const x = bx - Math.cos(yaw) * left;
      const z = bz - Math.sin(yaw) * left;
      const heavy = wave(x, z, 16, seed);
      const size = scale * (0.7 + heavy * 0.65);
      left -= 2.55 * size;
      if (heavy < 1 - share) continue;
      put(pick(BERM), x, z, size, yaw + (random() < 0.5 ? Math.PI : 0) + gauss() * 0.06);
      const thick = Math.round(random() * 2.4 * heavy);
      for (let k = 0; k < thick; k++) {
        const off = (random() < 0.5 ? -1 : 1) * (0.8 + Math.abs(gauss()) * 1.6);
        put(pick(STREWN), x - Math.sin(yaw) * off, z + Math.cos(yaw) * off, 0.65 + random() * 0.75);
      }
      if (random() < 0.5) clods(x, z, 2, 2.2, 0.35);
    }
  }
};
const beside = (s: number, offset: number): [number, number] => {
  const c = course.at(s);
  const h = course.heading(s);
  return [c.x + Math.cos(h) * offset, c.z + Math.sin(h) * offset];
};

PLOUGHED.forEach(([from, to, offset], n) => {
  const middle = (s: number) => offset + (wave(s, n * 50, 60, 3) - 0.5) * 9 + (wave(s, n * 50, 19, 5) - 0.5) * 2;
  const width = 2.1 + random() * 0.5;
  for (const side of [-1, 1]) {
    const points: [number, number][] = [];
    for (let s = from; s <= to; s += 2) points.push(beside(s, middle(s) + side * width));
    bank(points, side * offset > 0 ? 1.05 : 0.8, n * 2 + side, side * offset > 0 ? 0.93 : 0.75);
  }
  for (let s = from; s < to; s += 1.2) {
    const [x, z] = beside(s, middle(s));
    for (const wheel of [-0.8, 0.8]) {
      if (wave(x, z, 11, 21 + wheel) < 0.62 || random() > 0.55) continue;
      const [a, b] = beside(s, middle(s) + wheel + gauss() * 0.15);
      const [c, d] = beside(s + 1, middle(s + 1) + wheel);
      put(MELT, a, b, 0.5 + random() * 1.2, Math.atan2(d - b, c - a) + gauss() * 0.15, 0.1 + random() * 0.3);
    }
    if (random() < 0.4) {
      const away = Math.sign(offset) * (width + 1 + Math.abs(gauss()) * 4);
      const [a, b] = beside(s, middle(s) + away);
      put(pick(STREWN), a, b, 0.7 + random() * 0.8);
    }
  }
});

for (const side of [-1, 1]) {
  let run: [number, number][] = [];
  for (let s = 40; s < 3600; s += 2) {
    let d = 6;
    while (d < 60 && at(...beside(s, side * d), GROOMED) > 0.3) d += 0.5;
    const point = beside(s, side * (d + (wave(s, side * 9, 23, 8) - 0.5) * 2.4));
    if (d < 60 && (!run.length || Math.hypot(point[0] - run[run.length - 1][0], point[1] - run[run.length - 1][1]) < 6)) run.push(point);
    else {
      bank(run, 0.62, 40 + side, 0.55);
      run = [point];
    }
  }
  bank(run, 0.62, 40 + side, 0.55);
}

for (let x = -1100; x < 1100; x += 2.2) {
  for (let z = -1500; z < -300; z += 2.2) {
    const here = at(x, z, PATH);
    if (here < 0.12 || here > 0.45) continue;
    const gx = at(x + 2, z, PATH) - at(x - 2, z, PATH);
    const gz = at(x, z + 2, PATH) - at(x, z - 2, PATH);
    if (Math.hypot(gx, gz) < 0.25 || wave(x, z, 14, 61) < 0.4) continue;
    if (random() < 0.42) put(pick(BERM), x, z, 0.45 + random() * 0.35, Math.atan2(gx, -gz));
    if (random() < 0.3) put(pick(STREWN), x + gauss(), z + gauss(), 0.5 + random() * 0.6);
  }
}

for (const b of (JSON.parse(readFileSync('public/data/village.json', 'utf8')) as { buildings: { footprint: [number, number][] }[] }).buildings) {
  b.footprint.forEach(([ax, az], i) => {
    const [bx, bz] = b.footprint[(i + 1) % b.footprint.length];
    const length = Math.hypot(bx - ax, bz - az);
    for (let d = random() * 6; d < length; d += 2 + random() * 9) {
      const t = d / length;
      for (const out of [-1.7, 1.7]) {
        const x = ax + (bx - ax) * t - (bz - az) / length * out;
        const z = az + (bz - az) * t + (bx - ax) / length * out;
        if (line.gap(x, z, 200) < 200 && put(pick(STREWN), x, z, 0.6 + random() * 0.6)) clods(x, z, 3, 1.2, 0.35);
      }
    }
  });
}

for (const offset of [-12.6, -7.4, 7.4, 12.6, 17.8]) {
  const points: [number, number][] = [];
  for (let s = 60; s < 3640; s += 2) points.push(beside(s, offset + (wave(s, offset * 9, 31, 71) - 0.5) * 1.6));
  bank(points, 0.3, 80 + offset, 0.34);
}
for (let s = 60; s < course.length - 40; s += 0.8) {
  const offset = (random() < 0.5 ? -1 : 1) * (3.5 + random() ** 1.4 * 22);
  const [x, z] = beside(s, offset);
  const heavy = smoothstep(0.5, 0.78, wave(x, z, 19, 91) * 0.65 + wave(x, z, 6, 92) * 0.35);
  if (random() < heavy * 0.75) put(pick(STREWN), x, z, 0.35 + random() ** 2 * 0.75);
  if (random() < heavy * 0.6) clods(x, z, 2, 1.4, 0.28);
}

for (let s = 60; s < course.length - 40; s += 1.5) {
  const offset = (random() < 0.5 ? -1 : 1) * (5 + random() ** 1.3 * 26);
  const [x, z] = beside(s, offset);
  const heavy = smoothstep(0.45, 0.75, wave(x, z, 23, 95) * 0.65 + wave(x, z, 7, 96) * 0.35) * (1 - at(x, z, SHADE) * 0.4);
  if (random() > heavy) continue;
  const woody = random() < 0.5;
  const kind = pick(ALDER);
  for (let k = 2 + Math.floor(random() * 4); k > 0; k--) {
    const a = x + gauss() * 1.3;
    const b = z + gauss() * 1.3;
    put(woody ? kind : pick(TALL), a, b, woody ? 0.35 + random() * 0.8 : 0.5 + random() * 0.7);
  }
  if (random() < 0.12) put(BRANCH, x, z, 0.5 + random() * 0.8);
}

for (let s = 3480; s < course.length - 30; s += 0.7) {
  const offset = (random() < 0.5 ? -1 : 1) * (3.4 + random() ** 1.3 * 9);
  const [x, z] = beside(s, offset);
  const heavy = smoothstep(0.38, 0.7, wave(x, z, 15, 101) * 0.6 + wave(x, z, 5, 102) * 0.4);
  if (random() > heavy * 0.8) continue;
  const what = random();
  if (what < 0.3) for (let k = 0; k < 3; k++) put(pick(TALL), x + gauss() * 0.7, z + gauss() * 0.7, 0.35 + random() * 0.35);
  else if (what < 0.5) put(BRANCH, x, z, 0.35 + random() * 0.6);
  else if (what < 0.75) clods(x, z, 6, 0.8, 0.22);
  else put(pick(STREWN), x, z, 0.35 + random() * 0.4);
}

const cells = new Set<number>();
for (let s = 0; s < course.length; s += 12) {
  const c = course.at(s);
  for (let dx = -NEAR; dx <= NEAR; dx += 4) for (let dz = -NEAR; dz <= NEAR; dz += 4) {
    if (dx * dx + dz * dz < NEAR * NEAR) cells.add((Math.floor((c.x + dx) / 4) + 600) * 1200 + Math.floor((c.z + dz) / 4) + 600);
  }
}
const spots = [...cells].map((k) => ({ x: (Math.floor(k / 1200) - 600 + random()) * 4, z: ((k % 1200) - 600 + random()) * 4 }));
for (const { x, z } of spots) {
  if (Math.max(Math.abs(x), Math.abs(z)) > 2020 || at(x, z, ROCK) > 0.4) continue;
  const far = line.gap(x, z, NEAR);
  const close = 0.3 * Math.exp(-far / 130) + 1.5 * Math.exp(-far / 42);
  const { slope, sunny, fall } = land(x, z);
  const y = field.height(x, z);
  const steep = smoothstep(14, 32, slope) * (1 - smoothstep(54, 66, slope));
  const warm = steep * (0.3 + 0.7 * smoothstep(-0.2, 0.7, sunny));
  const tree = wood.gap(x, z, 16);
  const edge = smoothstep(16, 7, tree) * smoothstep(1, 3, tree) * (1 - at(x, z, SHADE) * 0.6);
  const rocky = smoothstep(7, 1.5, stones.gap(x, z, 7));
  const groomed = at(x, z, GROOMED);
  const piste = groomed < 0.06 && Math.max(at(x + 9, z, GROOMED), at(x - 9, z, GROOMED), at(x, z + 9, GROOMED), at(x, z - 9, GROOMED)) > 0.06 ? 1 : 0;
  const high = smoothstep(2500, 2150, y);
  const thicket = smoothstep(0.5, 0.82, wave(x, z, 27, 1) * 0.65 + wave(x, z, 9, 2) * 0.35);
  const meadow = smoothstep(0.48, 0.8, wave(x, z, 33, 11) * 0.6 + wave(x, z, 8, 12) * 0.4);

  const woody = (0.06 + warm * 0.7 + edge * 0.5 + rocky * 0.8 + piste * 0.5) * thicket * high * close * 2.1;
  if (random() < woody) {
    const kind = pick(ALDER);
    for (let k = 2 + Math.floor(random() * 5); k > 0; k--) {
      const a = x + gauss() * 1.5;
      const b = z + gauss() * 1.5;
      const size = 0.35 + random() ** 0.8 * 0.85;
      if (put(random() < 0.75 ? kind : pick(ALDER), a, b, size) && random() < 0.3) put(MELT, a, b, 0.16 + size * 0.3, undefined, 0.8 + random() * 0.2);
    }
  }
  const grassy = (0.05 + warm * 0.9 + rocky * 0.7 + piste * 0.35 + edge * 0.15) * meadow * high * close * 2.1;
  if (random() < grassy) {
    for (let k = 2 + Math.floor(random() * 5); k > 0; k--) put([TALL, FLAT, THIN][Math.floor(random() * 3)], x + gauss() * 1.1, z + gauss() * 1.1, 0.5 + random() * 0.75);
    if (random() < 0.15) put(MELT, x, z, 0.3 + random() * 0.5, undefined, 0.5 + random() * 0.5);
  }
  const bare = (warm * smoothstep(0.25, 0.8, sunny) * 0.1 + rocky * 0.12) * meadow * high * close;
  if (random() < bare) {
    for (let k = 1 + Math.floor(random() * 2); k > 0; k--) {
      const size = power(0.8, 3, 1.7);
      const a = x + gauss() * 2.2;
      const b = z + gauss() * 2.2;
      if (!put(MELT, a, b, size, fall + Math.PI / 2 + gauss() * 0.4, 0.1 + random() * 0.45)) continue;
      for (let g = Math.round(size * 6 * random()); g > 0; g--) put(pick(TALL), a + gauss() * size * 0.6, b + gauss() * size * 0.6, 0.45 + random() * 0.6);
    }
  }
  if (tree < 12 && random() < 0.1 * close) put(BRANCH, x, z, 0.5 + random() * 0.8);
  if (tree < 5 && random() < 0.3 * close) put(pick(STREWN), x, z, 0.45 + random() * 0.5);

  const above = field.height(x - Math.cos(fall) * 14, z - Math.sin(fall) * 14);
  const under = at(x - Math.cos(fall) * 14, z - Math.sin(fall) * 14, ROCK);
  const drop = smoothstep(9, 16, above - y) * (slope < 40 ? 1 : 0.4) + under * 0.6;
  if (random() < drop * 0.3 * close * smoothstep(0.4, 0.7, wave(x, z, 21, 31))) {
    if (random() < 0.45) put(ROLLED, x, z, 0.6 + random() * 1.3, fall + gauss() * 0.12);
    else put(pick(STREWN), x, z, 0.6 + random());
    clods(x, z, 3, 2.5);
  }
  if (groomed < 0.5 && random() < 0.16 * close * smoothstep(0.55, 0.8, wave(x, z, 24, 41))) {
    if (random() < 0.5) put(pick(STREWN), x, z, 0.45 + random() * 0.6);
    else clods(x, z, 3, 1.5, 0.2);
  }
}

const kept = rows.length > MOST ? rows.map((r) => ({ r, far: line.gap(r.x, r.z, NEAR) * (0.6 + random() * 0.8) })).sort((a, b) => a.far - b.far).slice(0, MOST).map((o) => o.r) : rows;
const out = Buffer.alloc(kept.length * 8);
kept.forEach(({ x, z, kind, size, yaw, aux }, i) => {
  out.writeUInt16LE(Math.round((x + 2048) * 16), i * 8);
  out.writeUInt16LE(Math.round((z + 2048) * 16), i * 8 + 2);
  out.writeUInt8(kind, i * 8 + 4);
  out.writeUInt8(Math.min(255, Math.round(Math.sqrt(size / SIZE) * 255)), i * 8 + 5);
  out.writeUInt8(Math.floor(yaw * 256) & 255, i * 8 + 6);
  out.writeUInt8(Math.round(aux * 255), i * 8 + 7);
});
writeFileSync('public/data/litter.bin', out);
console.log(rows.length, 'placed', kept.length, 'kept', JSON.stringify(tally));
