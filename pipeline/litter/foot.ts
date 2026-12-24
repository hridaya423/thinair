import { readFileSync, writeFileSync } from 'node:fs';
import { Vector3 } from 'three';
import { mulberry } from '../../src/core/math';
import { headless } from '../../tools/headless';

const FILE = process.argv[2] ?? 'public/data/litter.bin';
const PLACED = 60000 * 8;
const SIZE = 3.2;
const STRIDE = 14;
const REACH = 70;
const CLEAR = 7;
const [BRANCH, MELT, STONE] = [6, 17, 18];

const { ground, course } = headless();
const { field } = ground;
const random = mulberry(7311);
const path = Array.from({ length: Math.floor(course.length / 3) }, (_, i) => course.at(i * 3)).map(({ x, z }) => [x, z]);
const gap = (x: number, z: number) => path.reduce((least, [a, b]) => Math.min(least, Math.hypot(a - x, b - z)), Infinity);
const n = new Vector3();
const steep = (x: number, z: number, e: number) => field.normal(x, z, n, e).y;
const small = () => Math.min(0.06 * (1 - random()) ** -0.6, 0.55);
const rows: number[][] = [];
const count = [0, 0, 0];

function put(kind: number, x: number, z: number, size: number, turn = random(), aux = random()) {
  if (field.roof(x, z) > field.height(x, z) - 0.5 || steep(x, z, 0.8) < 0.72) return;
  rows.push([(x + 2048) * 16, (z + 2048) * 16, kind, Math.sqrt(size / SIZE) * 255, turn * 256, aux * 255]);
  count[[BRANCH, MELT, STONE].indexOf(kind)]++;
}

function around(x: number, z: number, radius: number) {
  const fall = steep(x, z, 2) && Math.atan2(n.z, n.x);
  for (let i = 0; i < 5 + radius * 9; i++) {
    const a = random() < 0.65 ? fall + (random() + random() - 1) * 1.7 : random() * Math.PI * 2;
    const d = radius * (0.8 + random() * 0.4) - Math.log(1 - random()) * (0.25 + radius * 0.4);
    put(i % 9 === 8 ? BRANCH : STONE, x + Math.cos(a) * d, z + Math.sin(a) * d, i % 9 === 8 ? 0.35 + random() * 0.4 : small());
  }
}

const blocks = new Float32Array(new Uint8Array(readFileSync('public/data/boulders.bin')).buffer);
for (let o = 0; o < blocks.length; o += STRIDE) {
  const [x, , z, width] = blocks.subarray(o, o + 4);
  const radius = width / 2;
  if (radius < 0.35 || radius > 5) continue;
  const away = gap(x, z);
  if (away > REACH || away < CLEAR + radius) continue;
  if (radius < 2.2) put(MELT, x, z, Math.min(radius * 1.35 + 0.15, 3.1), random(), 0.8 + random() * 0.2);
  around(x, z, radius);
}

for (const [px, pz] of path) {
  for (let i = 0; i < 14; i++) {
    const a = random() * Math.PI * 2;
    const d = CLEAR + random() * (REACH - 20 - CLEAR);
    const x = px + Math.cos(a) * d;
    const z = pz + Math.sin(a) * d;
    if (steep(x, z, 0.8) < 0.76) continue;
    field.normal(x, z, n, 4);
    const flat = Math.hypot(n.x, n.z);
    const [ux, uz] = [-n.x / flat, -n.z / flat];
    if (flat < 0.1 || Math.min(...[3, 6].map((d) => steep(x + ux * d, z + uz * d, 1.5))) > 0.7 || gap(x, z) < CLEAR) continue;
    for (let k = 0; k < 5; k++) put(k === 4 ? BRANCH : STONE, x + (random() + random() - 1) * 1.6, z + (random() + random() - 1) * 1.6, k === 4 ? 0.35 + random() * 0.4 : small() * 1.2);
  }
}

const out = Buffer.alloc(PLACED + rows.length * 8);
readFileSync(FILE).copy(out, 0, 0, PLACED);
rows.forEach(([x, z, kind, size, turn, aux], i) => {
  const o = PLACED + i * 8;
  out.writeUInt16LE(Math.round(x), o);
  out.writeUInt16LE(Math.round(z), o + 2);
  [kind, size, turn, aux].forEach((v, k) => out.writeUInt8(Math.min(255, Math.floor(v)), o + 4 + k));
});
writeFileSync(FILE, out);
console.log(`${count[0]} twigs, ${count[1]} melt rings, ${count[2]} stones`);
