import { readFileSync, writeFileSync } from 'node:fs';
import { Matrix4, Quaternion, Vector3 } from 'three';
import { drift, mulberry } from '../../src/core/math';
import { headless } from '../../tools/headless';

const FILE = process.argv[2] ?? 'public/data/boulders.bin';
const STRIDE = 14;
const MARK = 9;
const FROM = 2100;
const TO = 2700;
const REACH = 380;
const CLEAR = 26;
const STEP = 2.5;
const TALL = [0.53, 0.34, 0.48, 0.39];

const old = new Float32Array(new Uint8Array(readFileSync(FILE)).buffer);
const rows: number[] = [];
for (let o = 0; o < old.length; o += STRIDE) {
  if (old[o + MARK] !== 1 || old[o + STRIDE - 1]) rows.push(...old.subarray(o, o + STRIDE));
}
const kept = rows.length / STRIDE;

const { ground, course } = headless();
const { field } = ground;
const path: [number, number][] = [];
for (let s = FROM - REACH; s < TO + REACH; s += 6) path.push([course.at(s).x, course.at(s).z]);
const line = path.slice(REACH / 6, (TO - FROM + REACH) / 6);
const xs = line.map(([x]) => x);
const zs = line.map(([, z]) => z);
const near = (from: [number, number][], x: number, z: number, d: number) => from.some(([a, b]) => Math.hypot(a - x, b - z) < d);

const random = mulberry(5150);
const n = new Vector3();
const upright = (x: number, z: number, e: number) => field.normal(x, z, n, e).y;
const UP = new Vector3(0, 1, 0);
const tally = [0, 0];

function drop(x: number, z: number, size: number, sink: number) {
  const kind = Math.floor(random() * TALL.length);
  if (field.roof(x, z) > field.height(x, z) - 0.5) return;
  const normal = field.normal(x, z, n, Math.max(1.5, size * 0.5)).clone();
  if (normal.y < 0.7) return;
  const turn = new Quaternion().setFromAxisAngle(UP, random() * Math.PI * 2)
    .premultiply(new Quaternion().setFromUnitVectors(UP, normal))
    .premultiply(new Quaternion().setFromRotationMatrix(new Matrix4().makeRotationX((random() - 0.5) * 1.5)));
  rows.push(x, field.height(x, z) - TALL[kind] * size * sink, z, size * 2, turn.x, turn.y, turn.z, turn.w, 4 + kind, 1, 0, 0, 0, 0);
  tally[size > 1.2 ? 0 : 1]++;
}

for (let gx = Math.max(-2020, Math.min(...xs) - REACH); gx < Math.min(2020, Math.max(...xs) + REACH); gx += STEP) {
  for (let gz = Math.max(-2020, Math.min(...zs) - REACH); gz < Math.min(2020, Math.max(...zs) + REACH); gz += STEP) {
    const x = gx + random() * STEP;
    const z = gz + random() * STEP;
    const luck = random();
    if (upright(x, z, 1.5) < 0.74) continue;
    field.normal(x, z, n, 7);
    const flat = Math.hypot(n.x, n.z);
    if (flat < 0.12) continue;
    const ux = -n.x / flat;
    const uz = -n.z / flat;
    let away = 0;
    for (const d of [5, 9, 14, 21, 30]) {
      if (upright(x + ux * d, z + uz * d, 4) < 0.62) {
        away = d;
        break;
      }
    }
    if (!away || upright(x - ux * 14, z - uz * 14, 5) < 0.76) continue;
    const fan = drift(x, z, 38) * 0.7 + drift(x, z, 11) * 0.3;
    if (luck > Math.max(fan - 0.36, 0) * 2.6 * (6 / away) ** 0.8) continue;
    if (near(path, x, z, CLEAR) || !near(line, x, z, REACH)) continue;
    const size = Math.min(0.8 * (1 - random()) ** -0.62, 2.6 + away * 0.15);
    drop(x, z, size, random() * 0.38);
  }
}

writeFileSync(FILE, new Uint8Array(new Float32Array(rows).buffer));
console.log(`${kept} blocks kept, ${tally[0]} large and ${tally[1]} small blocks at the wall foot`);
