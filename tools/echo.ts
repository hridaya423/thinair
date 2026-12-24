import { execFileSync } from 'node:child_process';
import { mkdirSync, writeFileSync } from 'node:fs';
import { cpus } from 'node:os';
import { isMainThread, parentPort, Worker } from 'node:worker_threads';
import { clamp, lerp, mulberry, saturate, smoothstep, TAU } from '../src/core/math';
import type { Course } from '../src/game/course';
import type { Ground } from '../src/world/ground';
import { GRID, HALF } from '../src/world/heightfield';
import type { Wall } from '../src/world/obstacles';
import { headless } from './headless';

const OUT = 'public/audio/space';
const RATE = 48000;
const SPEED = 325;
const BANDS = [125, 250, 500, 1000, 2000, 4000, 8000];
const RAYS = 48000;
const PARTS = 8;
const REACH = 1500;
const LIVE_ECHO = 12;
const EAR = 1.8;
const LONGEST = 1.6;
const FLOOR = 10 ** -5.8;
const HEAD = 0.0875;
const PLACES = [
  { name: 'start', at: 1925, from: 1868 },
  { name: 'slope', at: 2150, from: 2010 },
  { name: 'tunnel', at: 2470, from: 2436 },
  { name: 'houses', at: 2720, from: 2504 },
  { name: 'street', at: 3040, from: 2890 },
  { name: 'bridge', at: 3234, from: 3205 },
  { name: 'rim', at: 3510, from: 3400, floor: 0, far: 28 },
  { name: 'forest', at: 4070, from: 3850 },
  { name: 'finish', at: 4470, from: 4330 },
];

const MATERIALS = {
  fresh: { absorb: [0.45, 0.75, 0.9, 0.95, 0.95, 0.95, 0.95], scatter: 0.9 },
  packed: { absorb: [0.15, 0.4, 0.65, 0.75, 0.8, 0.85, 0.85], scatter: 0.6 },
  wood: { absorb: [0.15, 0.11, 0.1, 0.07, 0.06, 0.07, 0.08], scatter: 0.35 },
  lining: { absorb: [0.05, 0.05, 0.06, 0.08, 0.09, 0.1, 0.12], scatter: 0.3 },
  rock: { absorb: [0.03, 0.03, 0.04, 0.05, 0.06, 0.08, 0.1], scatter: 0.7 },
  tree: { absorb: [0.05, 0.08, 0.15, 0.3, 0.45, 0.55, 0.6], scatter: 1 },
};
type Material = keyof typeof MATERIALS;
const FOLIAGE = 0.12;
const LOBE = 40;
const EAVES = 0.6;
const STEEP = Math.cos(52 * Math.PI / 180);
const BLOCK = 32;
const LOT = 8;
const COPSE = 2;

function airLoss(f: number) {
  const kelvin = 265, humid = 70, pressure = 0.82;
  const t = kelvin / 293.15;
  const vapour = humid * 10 ** (-6.8346 * (273.16 / kelvin) ** 1.261 + 4.6151) / pressure;
  const oxygen = pressure * (24 + 4.04e4 * vapour * (0.02 + vapour) / (0.391 + vapour));
  const nitrogen = pressure * t ** -0.5 * (9 + 280 * vapour * Math.exp(-4.17 * (t ** (-1 / 3) - 1)));
  return 8.686 * f * f * (1.84e-11 / pressure * Math.sqrt(t) + t ** -2.5
    * (0.01275 * Math.exp(-2239.1 / kelvin) / (oxygen + f * f / oxygen) + 0.1068 * Math.exp(-3352 / kelvin) / (nitrogen + f * f / nitrogen)));
}

interface Hit { t: number; nx: number; ny: number; nz: number; material: Material; clear: number }

function scene({ field, obstacles, trees }: Ground, course: Course) {
  const heights = field.heights;
  const canopy = new Float32Array((GRID / COPSE) ** 2);
  for (const tree of trees) {
    const r = Math.max(1, tree.height * 0.15);
    for (let x = tree.x - r; x <= tree.x + r; x += COPSE) for (let z = tree.z - r; z <= tree.z + r; z += COPSE) {
      const i = Math.floor((x + HALF) / COPSE), j = Math.floor((z + HALF) / COPSE);
      if (i < 0 || j < 0 || i >= GRID / COPSE || j >= GRID / COPSE) continue;
      const k = j * GRID / COPSE + i;
      canopy[k] = Math.max(canopy[k], tree.y + tree.height);
    }
  }
  const n = GRID / BLOCK;
  const tops = new Float32Array(n * n);
  const raise = (x: number, z: number, y: number) => {
    const i = Math.floor((x + HALF) / BLOCK), j = Math.floor((z + HALF) / BLOCK);
    if (i < 0 || j < 0 || i >= n || j >= n) return;
    tops[j * n + i] = Math.max(tops[j * n + i], y);
  };
  for (let j = 0; j < GRID; j++) for (let i = 0; i < GRID; i++) raise(i - HALF, j - HALF, heights[j * GRID + i]);
  canopy.forEach((y, k) => raise(k % (GRID / COPSE) * COPSE - HALF, Math.floor(k / (GRID / COPSE)) * COPSE - HALF, y));
  const g = field.roofs!;
  g.data.forEach((v, k) => { if (v) raise(g.x0 + k % g.cols * g.cell, g.z0 + Math.floor(k / g.cols) * g.cell, 1050 + v * 0.025); });
  const lot = (x: number, z: number) => Math.floor((x + HALF) / LOT) * 1024 + Math.floor((z + HALF) / LOT);
  const lots = new Map<number, Set<Wall>>();
  for (const wall of new Set([...obstacles['walls'].values()].flat())) {
    const steps = Math.ceil(Math.hypot(wall.bx - wall.ax, wall.bz - wall.az));
    for (let i = 0; i <= steps; i++) {
      const x = lerp(wall.ax, wall.bx, i / steps), z = lerp(wall.az, wall.bz, i / steps);
      raise(x, z, wall.y1);
      const key = lot(x, z);
      lots.set(key, (lots.get(key) ?? new Set()).add(wall));
    }
  }
  const [tube] = obstacles.tubes;
  for (let s = 0; s <= tube.length; s += 4) {
    for (const side of [-tube.radius, 0, tube.radius]) raise(tube.x + tube.dx * s - tube.dz * side, tube.z + tube.dz * s + tube.dx * side, tube.y0 + tube.slope * s + tube.lift + tube.radius);
  }
  const piste = new Uint8Array((GRID / 4) ** 2);
  for (let s = 0; s < course.length; s += 4) {
    const p = course.at(s);
    for (let x = -16; x <= 16; x += 4) for (let z = -16; z <= 16; z += 4) {
      const i = Math.floor((p.x + x + HALF) / 4), j = Math.floor((p.z + z + HALF) / 4);
      if (i >= 0 && j >= 0 && i < GRID / 4 && j < GRID / 4) piste[j * GRID / 4 + i] = 1;
    }
  }
  const ground = (x: number, z: number) => {
    const u = clamp(x + HALF - 0.5, 0, GRID - 2), v = clamp(z + HALF - 0.5, 0, GRID - 2);
    const i = Math.floor(u), j = Math.floor(v), k = j * GRID + i;
    return lerp(lerp(heights[k], heights[k + 1], u - i), lerp(heights[k + GRID], heights[k + GRID + 1], u - i), v - j);
  };
  const bore = (x: number, y: number, z: number) => {
    const ox = x - tube.x, oz = z - tube.z;
    const along = ox * tube.dx + oz * tube.dz;
    if (along < 0 || along > tube.length) return 0;
    const side = ox * tube.dz - oz * tube.dx;
    return Math.hypot(side, y - tube.y0 - along * tube.slope - tube.lift) < tube.radius ? 1 : -1;
  };
  const sheet = (x: number, y: number, z: number) => {
    const roof = field.roof(x, z);
    return !roof ? 0 : y > roof ? 1 : y > roof - EAVES ? 2 : 3;
  };

  return function cast(x: number, y: number, z: number, dx: number, dy: number, dz: number, far: number, random: (() => number) | null, hit: Hit) {
    hit.clear = 1;
    hit.t = far;
    let t = 0.02;
    let shell = bore(x, y, z);
    let layer = sheet(x, y, z);
    while (t < far) {
      const px = x + dx * t, py = y + dy * t, pz = z + dz * t;
      const i = Math.floor((px + HALF) / BLOCK), j = Math.floor((pz + HALF) / BLOCK);
      if (i < 0 || j < 0 || i >= n || j >= n || py > 2700) return false;
      const ex = dx > 0 ? ((i + 1) * BLOCK - HALF - px) / dx : dx < 0 ? (i * BLOCK - HALF - px) / dx : Infinity;
      const ez = dz > 0 ? ((j + 1) * BLOCK - HALF - pz) / dz : dz < 0 ? (j * BLOCK - HALF - pz) / dz : Infinity;
      const exit = Math.min(ex, ez) + 0.01;
      const top = tops[j * n + i];
      if (py > top && py + dy * exit > top) {
        t += exit;
        shell = layer = 0;
        continue;
      }
      const step = Math.min(clamp((py - ground(px, pz)) * 0.25, 0.4, 0.8), far - t + 1e-3);
      const qx = px + dx * step, qy = py + dy * step, qz = pz + dz * step;
      let best = Infinity;
      for (const key of [lot(px, pz), lot(qx, qz)]) for (const w of lots.get(key) ?? []) {
        const wx = w.bx - w.ax, wz = w.bz - w.az;
        const cross = dx * wz - dz * wx;
        if (Math.abs(cross) < 1e-6) continue;
        const reach = ((w.ax - px) * wz - (w.az - pz) * wx) / cross;
        if (reach < 0 || reach > step || reach >= best) continue;
        const along = ((w.ax - px) * dz - (w.az - pz) * dx) / cross;
        const at = py + dy * reach;
        if (along < 0 || along > 1 || at < w.y0 || at > w.y1) continue;
        best = reach;
        const flip = cross > 0 ? -1 : 1;
        const length = Math.hypot(wx, wz);
        hit.nx = flip * wz / length; hit.ny = 0; hit.nz = -flip * wx / length;
        hit.material = 'wood';
      }
      if (best < Infinity) {
        hit.t = t + best;
        return true;
      }
      const inside = bore(qx, qy, qz);
      if (inside && shell && inside !== shell) {
        const along = (qx - tube.x) * tube.dx + (qz - tube.z) * tube.dz;
        const cx = qx - tube.x - tube.dx * along, cy = qy - tube.y0 - tube.slope * along - tube.lift, cz = qz - tube.z - tube.dz * along;
        const length = -shell * Math.hypot(cx, cy, cz);
        hit.nx = cx / length; hit.ny = cy / length; hit.nz = cz / length;
        hit.material = shell > 0 ? 'lining' : 'fresh';
        hit.t = t;
        return true;
      }
      shell = inside;
      const next = sheet(qx, qy, qz);
      if (next && layer !== 2 && (next === 2 || layer && next !== layer)) {
        const above = layer ? layer === 1 : dy < 0;
        hit.nx = 0; hit.ny = above ? 1 : -1; hit.nz = 0;
        hit.material = above ? 'fresh' : 'wood';
        hit.t = t;
        return true;
      }
      layer = next;
      if (qy < ground(qx, qz)) {
        const slopeX = ground(qx + 1, qz) - ground(qx - 1, qz), slopeZ = ground(qx, qz + 1) - ground(qx, qz - 1);
        const length = Math.hypot(slopeX, 2, slopeZ);
        hit.nx = -slopeX / length; hit.ny = 2 / length; hit.nz = -slopeZ / length;
        const lane = piste[Math.floor((qz + HALF) / 4) * GRID / 4 + Math.floor((qx + HALF) / 4)];
        hit.material = hit.ny < STEEP ? 'rock' : lane ? 'packed' : 'fresh';
        hit.t = t;
        return true;
      }
      const leaves = canopy[Math.floor((qz + HALF) / COPSE) * GRID / COPSE + Math.floor((qx + HALF) / COPSE)];
      if (qy < leaves) {
        if (!random) hit.clear *= Math.exp(-FOLIAGE * step);
        else if (random() < 1 - Math.exp(-FOLIAGE * step)) {
          hit.nx = -dx; hit.ny = -dy; hit.nz = -dz;
          hit.material = 'tree';
          hit.t = t + step;
          return true;
        }
      }
      t += step;
    }
    return false;
  };
}

function trace({ ground, course }: ReturnType<typeof headless>, cast: ReturnType<typeof scene>, place: (typeof PLACES)[number], part: number) {
  const random = mulberry(1000 * part + place.at);
  const p = course.at(place.at);
  const x = p.x, z = p.z;
  const y = Math.max(ground.field.height(x, z), p.y) + EAR;
  const yaw = course.heading(place.at);
  const rx = Math.cos(yaw), rz = Math.sin(yaw);
  const loss = BANDS.map(f => 10 ** (-airLoss(f) / 10));
  const echoes: number[] = [];
  const hit: Hit = { t: 0, nx: 0, ny: 0, nz: 0, material: 'fresh', clear: 1 };
  const block: Hit = { ...hit };
  const count = RAYS / PARTS;
  let first = Infinity;
  for (let i = 0; i < count; i++) {
    let dy = random() * 2 - 1;
    const angle = random() * TAU, flat = Math.sqrt(1 - dy * dy);
    let dx = Math.cos(angle) * flat, dz = Math.sin(angle) * flat;
    let ox = x, oy = y, oz = z, path = 0;
    const energy = BANDS.map(() => 1 / RAYS);
    for (let bounce = 0; bounce < 40 && path < REACH; bounce++) {
      if (!cast(ox, oy, oz, dx, dy, dz, REACH - path, random, hit)) break;
      const { nx, ny, nz, material } = hit;
      const { absorb, scatter } = MATERIALS[material];
      path += hit.t;
      ox += dx * hit.t + nx * 0.03; oy += dy * hit.t + ny * 0.03; oz += dz * hit.t + nz * 0.03;
      for (let b = 0; b < BANDS.length; b++) energy[b] *= 1 - absorb[b];
      const away = -2 * (dx * nx + dy * ny + dz * nz);
      const mx = dx + away * nx, my = dy + away * ny, mz = dz + away * nz;
      const hx = x - ox, hy = y - oy, hz = z - oz;
      const d = Math.max(0.5, Math.hypot(hx, hy, hz));
      const ux = hx / d, uy = hy / d, uz = hz / d;
      const facing = ux * nx + uy * ny + uz * nz;
      const near = !bounce && material !== 'lining' && hit.t < LIVE_ECHO;
      if (!near && path + d < REACH && (facing > 0 || material === 'tree')) {
        const lobe = Math.max(0, ux * mx + uy * my + uz * mz) ** LOBE * (LOBE + 1) * 2;
        const gain = (material === 'tree' ? 1 : scatter * 4 * facing + (1 - scatter) * lobe) / (d * d);
        if (gain * energy[1] > 1e-14 && !cast(ox, oy, oz, ux, uy, uz, d - 0.05, null, block)) {
          const right = -(ux * rx + uz * rz), front = -(ux * Math.sin(yaw) - uz * Math.cos(yaw));
          first = Math.min(first, path + d);
          echoes.push(path + d, right, front, ...energy.map((e, b) => e * gain * block.clear * loss[b] ** (path + d)));
        }
      }
      if (material === 'tree' || random() < scatter) {
        const turn = random() * TAU, up = random() * 2 - 1, r = Math.sqrt(1 - up * up);
        const own = material === 'tree' ? 0 : 1.0001;
        dx = r * Math.cos(turn) + nx * own; dy = up + ny * own; dz = r * Math.sin(turn) + nz * own;
      } else {
        const wide = 1 / Math.sqrt(LOBE);
        dx = mx + (random() - 0.5) * wide; dy = my + (random() - 0.5) * wide; dz = mz + (random() - 0.5) * wide;
      }
      const length = Math.hypot(dx, dy, dz);
      dx /= length; dy /= length; dz /= length;
      if (dx * nx + dy * ny + dz * nz < 0 && material !== 'tree') break;
    }
  }
  return new Float32Array(echoes);
}

function fft(re: Float64Array, im: Float64Array, inverse = false) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      [re[i], re[j]] = [re[j], re[i]];
      [im[i], im[j]] = [im[j], im[i]];
    }
  }
  for (let size = 2; size <= n; size <<= 1) {
    const turn = (inverse ? TAU : -TAU) / size;
    for (let k = 0; k < size / 2; k++) {
      const c = Math.cos(turn * k), s = Math.sin(turn * k);
      for (let a = k; a < n; a += size) {
        const b = a + size / 2;
        const r = re[b] * c - im[b] * s, q = re[b] * s + im[b] * c;
        re[b] = re[a] - r; im[b] = im[a] - q;
        re[a] += r; im[a] += q;
      }
    }
  }
  if (inverse) for (let i = 0; i < n; i++) re[i] /= n;
}

function shadow(cos: number, f: number) {
  const alpha = 1.05 + 0.95 * Math.cos(Math.min(Math.PI, Math.acos(clamp(cos, -1, 1)) * 1.2));
  const w = Math.PI * f * HEAD / SPEED;
  return Math.sqrt((1 + (alpha * w) ** 2) / (1 + w * w));
}

const weight = (f: number, b: number) => {
  const octave = Math.log2(Math.max(f, 1) / BANDS[b]);
  const rise = b ? smoothstep(-1, 0, octave) : smoothstep(40, 80, f);
  return Math.sqrt(rise * (b < BANDS.length - 1 ? smoothstep(1, 0, octave) : smoothstep(18000, 13000, f)));
};

function binaural(echoes: Float32Array, seed: number) {
  const n = 1 << 18;
  const random = mulberry(seed);
  const ears = [0, 1].map(() => BANDS.map(() => new Float64Array(n)));
  const stride = 3 + BANDS.length;
  for (let i = 0; i < echoes.length; i += stride) {
    const right = echoes[i + 1];
    const sign = random() < 0.5 ? -1 : 1;
    const angle = Math.asin(clamp(right, -1, 1));
    const late = HEAD / SPEED * (Math.abs(angle) + Math.abs(right));
    for (let ear = 0; ear < 2; ear++) {
      const toward = ear ? right : -right;
      const k = Math.round((echoes[i] / SPEED + (toward < 0 ? late : 0)) * RATE);
      if (k >= n) continue;
      for (let b = 0; b < BANDS.length; b++) ears[ear][b][k] += sign * Math.sqrt(echoes[i + 3 + b]) * shadow(toward, BANDS[b]);
    }
  }
  return ears.map(bands => {
    const sum = new Float64Array(n), rest = new Float64Array(n);
    bands.forEach((re, b) => {
      const im = new Float64Array(n);
      fft(re, im);
      for (let i = 0; i < n; i++) {
        const g = weight(Math.min(i, n - i) * RATE / n, b);
        sum[i] += re[i] * g;
        rest[i] += im[i] * g;
      }
    });
    fft(sum, rest, true);
    return sum;
  });
}

function decay(echoes: Float32Array, band: number) {
  const slots = new Float64Array(400);
  const stride = 3 + BANDS.length;
  for (let i = 0; i < echoes.length; i += stride) slots[Math.min(399, Math.floor(echoes[i] / SPEED / 0.01))] += echoes[i + 3 + band];
  let left = slots.reduce((a, b) => a + b, 0);
  const total = left;
  let from = -1, to = -1;
  for (let i = 0; i < 400; i++) {
    left -= slots[i];
    const level = 10 * Math.log10(left / total + 1e-12);
    if (from < 0 && level < -5) from = i;
    if (to < 0 && level < -25) to = i;
  }
  return { level: 10 * Math.log10(total + 1e-20), seconds: (to - from) * 0.03 };
}

function write(name: string, ears: Float64Array[], floor = FLOOR, far = 0) {
  for (const ear of ears) for (let i = Math.round(RATE * 0.9); i < ear.length; i++) ear[i] *= 10 ** (far * saturate(i / RATE - 0.9) / 20);
  let peak = 0;
  for (const ear of ears) for (const v of ear) peak = Math.max(peak, Math.abs(v));
  const n = LONGEST * RATE;
  let total = 0;
  for (let i = 0; i < n; i++) total += ears[0][i] ** 2 + ears[1][i] ** 2;
  let left = 0, end = n - 1;
  while (end > 0 && left < Math.max(total * (floor ? 1e-4 : 1e-5), floor)) left += ears[0][end] ** 2 + ears[1][end--] ** 2;
  const length = Math.min(n, end + Math.round(RATE * 0.05));
  const pcm = new Float32Array(length * 2);
  for (let i = 0; i < length; i++) {
    const fade = Math.min(1, (length - i) / (RATE * 0.05));
    for (let c = 0; c < 2; c++) pcm[i * 2 + c] = ears[c][i] / peak * 0.8 * fade;
  }
  execFileSync('ffmpeg', ['-v', 'error', '-y', '-f', 'f32le', '-ar', `${RATE}`, '-ac', '2', '-i', '-', '-map_metadata', '-1', '-c:a', 'libvorbis', '-q:a', '5', `${OUT}/${name}.ogg`], { input: Buffer.from(pcm.buffer) });
  return { gain: peak / 0.8, seconds: length / RATE };
}

if (isMainThread) {
  const jobs = PLACES.flatMap(place => Array.from({ length: PARTS }, (_, part) => ({ place, part })));
  const heard = PLACES.map(() => [] as Float32Array[]);
  await Promise.all(Array.from({ length: Math.min(8, cpus().length) }, async () => {
    const worker = new Worker(new URL(import.meta.url));
    for (let job = jobs.shift(); job; job = jobs.shift()) {
      const { place } = job;
      heard[PLACES.indexOf(place)].push(await new Promise<Float32Array>((resolve, reject) => {
        worker.removeAllListeners().once('message', resolve).once('error', reject);
        worker.postMessage(job);
      }));
    }
    await worker.terminate();
  }));
  mkdirSync(OUT, { recursive: true });
  const stride = 3 + BANDS.length;
  const index = PLACES.map(({ name, from, at, floor, far }, i) => {
    const echoes = new Float32Array(heard[i].reduce((sum, e) => sum + e.length, 0));
    let k = 0;
    for (const e of heard[i]) { echoes.set(e, k); k += e.length; }
    const { gain, seconds } = write(name, binaural(echoes, at), floor, far);
    const total = new Float64Array(500);
    for (let j = 0; j < echoes.length; j += stride) total[Math.floor(echoes[j] / SPEED / 0.01)] += echoes[j + 5];
    const strong = total.reduce((a, v, j) => v > total[a] ? j : a, 0);
    const late = total.reduce((a, v, j) => j >= 30 && v > total[a] ? j : a, 30);
    const bands = BANDS.map((_, b) => decay(echoes, b));
    console.log(`| ${name} | ${at} | ${echoes.length / stride} | ${strong * 10} | ${late * 10} (${(10 * Math.log10(total[late] + 1e-20)).toFixed(0)}) | ${seconds.toFixed(2)} | ${bands.map(b => `${b.level.toFixed(0)} / ${b.seconds.toFixed(2)}`).join(' | ')} |`);
    return { name, from, gain: +gain.toPrecision(4), seconds: +seconds.toFixed(2) };
  });
  writeFileSync(`${OUT}/space.json`, `${JSON.stringify(index, null, 2)}\n`);
} else {
  const land = headless();
  const cast = scene(land.ground, land.course);
  parentPort!.on('message', ({ place, part }) => {
    const echoes = trace(land, cast, place, part);
    parentPort!.postMessage(echoes, [echoes.buffer]);
  });
}
