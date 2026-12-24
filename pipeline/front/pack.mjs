import { execFileSync } from 'node:child_process';
import { copyFileSync, mkdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { deflateSync } from 'node:zlib';

const from = '.cache/front/';
const to = process.argv[2] ?? 'public/front/';
const tool = '.cache/tools/node_modules/gltfpack/cli.js';
mkdirSync(to, { recursive: true });
const bits = new Float32Array(1);
const raw = new Uint32Array(bits.buffer);
const half = (v) => {
  bits[0] = v;
  const x = raw[0];
  const sign = (x >>> 16) & 0x8000;
  const e = ((x >>> 23) & 255) - 112;
  if (e <= 0) return e < -10 ? sign : sign | Math.round(((x & 0x7fffff) | 0x800000) / 2 ** (14 - e));
  return e >= 31 ? sign | 0x7bff : Math.min(sign | 0x7bff, (sign | (e << 10)) + Math.round((x & 0x7fffff) / 8192));
};
for (const part of ['shell', 'cloth', 'ice']) {
  execFileSync('node', [tool, '-i', `${from}${part}.glb`, '-o', `${to}${part}.glb`, '-cc', '-kn', '-km', '-kv', '-vpf', '-vp', '16', '-vtf', '-vt', '15', '-vn', '10', '-vc', '8']);
}
for (const part of ['shell', 'cloth']) execFileSync('python', ['pipeline/textures/pack.py', `${to}${part}.glb`, `${from}${part}`, '95']);
for (const [name, stride, file] of [['fuzz', 12, 'fuzz'], ['drift', 20, 'snow.body'], ['flakes', 28, 'snow.flakes']]) {
  const b = readFileSync(`${from}${name}.bin`);
  const values = new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4);
  const small = Uint16Array.from(values, half);
  const planes = Buffer.alloc(small.length * 2);
  const rows = small.length / stride;
  for (let i = 0; i < small.length; i++) {
    const at = (i % stride) * rows + Math.floor(i / stride);
    planes[at] = small[i] & 255;
    planes[at + small.length] = small[i] >> 8;
  }
  writeFileSync(`${to}${file}.bin`, deflateSync(planes, { level: 9 }));
}
const steps = readFileSync(`${from}drift.index.bin`);
const bytes = Buffer.alloc(steps.length);
for (let i = 0; i < steps.length; i++) bytes[(i % 4) * (steps.length / 4) + (i >> 2)] = steps[i];
writeFileSync(`${to}snow.index.bin`, deflateSync(bytes, { level: 9 }));
const range = readFileSync(`${from}range.bin`);
const planes = Buffer.alloc(range.length);
const count = range.length / 4;
for (let i = 0; i < range.length; i++) planes[(i % 4) * count + (i >> 2)] = range[i];
writeFileSync(`${to}range.bin`, deflateSync(planes, { level: 9 }));
copyFileSync(`${from}flowers.webp`, `${to}flowers.webp`);
copyFileSync(`${from}shell/glass_wear.avif`, `${to}wear.avif`);
const names = ['shell.glb', 'cloth.glb', 'ice.glb', 'flowers.webp', 'wear.avif', 'fuzz.bin', 'snow.body.bin', 'snow.index.bin', 'snow.flakes.bin', 'range.bin'];
console.log(names.map((n) => `${n} ${(statSync(to + n).size / 1e6).toFixed(2)}`).join('  '), 'total', (names.reduce((s, n) => s + statSync(to + n).size, 0) / 1e6).toFixed(1), 'MB');
