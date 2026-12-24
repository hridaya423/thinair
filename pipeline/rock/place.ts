import { readFileSync, writeFileSync } from 'node:fs';
import { Matrix4, Quaternion, Vector3 } from 'three';
import { mulberry } from '../../src/core/math';
import { Tape } from '../../src/game/tape';
import { headless } from '../../tools/headless';

const CLIFFS = 4;
const DEBRIS = 8;
const CLEAR = 9;
const LOW = 0.35;
const STRIDE = 14;

const { ground, course } = headless();
const { field, obstacles } = ground;
const mask = readFileSync(process.argv[2]);
const at = (x: number, z: number, channel: number) => mask[channel * 2048 * 2048 + Math.floor((z + 2048) / 2) * 2048 + Math.floor((x + 2048) / 2)] / 255;

const glb = readFileSync('public/models/boulders.glb');
const chunk = 20 + glb.readUInt32LE(12) + 8;
const json = JSON.parse(glb.subarray(20, chunk - 8).toString()) as {
  meshes: { name: string; primitives: { attributes: { POSITION: number } }[] }[];
  accessors: { bufferView: number; count: number }[];
  bufferViews: { byteOffset: number }[];
};
const shapes = json.meshes.filter((m) => m.name.endsWith('lod2')).map((m) => {
  const { bufferView, count } = json.accessors[m.primitives[0].attributes.POSITION];
  const start = chunk + json.bufferViews[bufferView].byteOffset;
  const points = Array.from({ length: count }, (_, i) => new Vector3(...[0, 2, 4].map((c) => glb.readInt16LE(start + i * 16 + c) / 32767)));
  return { points, height: Math.max(...points.map((v) => v.y)) };
});

const tape = Tape.decode(new Uint8Array(readFileSync('public/data/record.bin')));
const near = new Map<string, [number, number][]>();
const landings: [number, number][] = [];
const key = (x: number, z: number) => `${Math.floor(x / 24)},${Math.floor(z / 24)}`;
const mark = (x: number, z: number) => {
  const k = key(x, z);
  if (!near.has(k)) near.set(k, []);
  near.get(k)!.push([x, z]);
};
for (let s = 0; s < course.length; s += 1) {
  const p = course.at(s);
  mark(p.x, p.z);
}
const p = new Vector3();
const q = new Vector3();
for (let i = 0; i < tape.count - 1; i++) {
  tape.point(i, p);
  tape.point(i + 1, q);
  for (let t = 0; t < 1; t += 0.25) mark(p.x + (q.x - p.x) * t, p.z + (q.z - p.z) * t);
  if (tape.mode(i) === 'air' && tape.mode(i + 1) === 'snow') landings.push([q.x, q.z]);
}
const pathGap = (x: number, z: number, reach: number) => {
  let best = reach;
  const span = Math.ceil(reach / 24);
  for (let i = -span; i <= span; i++) {
    for (let j = -span; j <= span; j++) {
      for (const [a, b] of near.get(key(x + i * 24, z + j * 24)) ?? []) best = Math.min(best, Math.hypot(x - a, z - b));
    }
  }
  return best;
};

const normal = new Vector3();
const wall = { distance: 0, nx: 0, nz: 0, tx: 0, tz: 0, top: 0, base: 0, owner: 0 };
const taken = new Map<string, { x: number; z: number; r: number }[]>();
const free = (x: number, z: number, r: number) => {
  for (let i = -1; i <= 1; i++) {
    for (let j = -1; j <= 1; j++) {
      for (const o of taken.get(`${Math.floor(x / 10) + i},${Math.floor(z / 10) + j}`) ?? []) {
        if (Math.hypot(x - o.x, z - o.z) < (r + o.r) * 0.62) return false;
      }
    }
  }
  return true;
};
const take = (x: number, z: number, r: number) => {
  const k = `${Math.floor(x / 10)},${Math.floor(z / 10)}`;
  if (!taken.has(k)) taken.set(k, []);
  taken.get(k)!.push({ x, z, r });
};

const UP = new Vector3(0, 1, 0);
const rows: number[] = [];
let large = 0;

function place(random: () => number, x: number, z: number, kind: number, size: number, sink: number) {
  if (Math.abs(x) > 2040 || Math.abs(z) > 2040) return false;
  const y = field.height(x, z);
  field.normal(x, z, normal, Math.max(1.2, size * 0.35));
  const radius = size * 0.5;
  if (at(x, z, 1) > 0.25 || field.roof(x, z) > y - 0.5 || !free(x, z, radius)) return false;
  if (size > 1 && obstacles.nearestWall(x, y + 1, z, radius + 1.5, wall)) return false;
  let blocked = false;
  obstacles.forPosts(x, z, radius + 1, (post, d) => {
    if (d < radius * 0.7 + post.trunk) blocked = true;
  });
  if (blocked || landings.some(([a, b]) => Math.hypot(x - a, z - b) < 22 + radius)) return false;

  const rotation = new Quaternion();
  const position = new Vector3(x, y, z);
  const height = shapes[kind].height * size * 2;
  const jitter = () => new Quaternion().setFromAxisAngle(new Vector3(random() - 0.5, random() - 0.5, random() - 0.5).normalize(), (random() - 0.5) * 0.3);
  if (kind < CLIFFS) {
    const up = UP.clone().addScaledVector(normal, -normal.y).normalize();
    rotation.setFromRotationMatrix(new Matrix4().makeBasis(up.clone().cross(normal), up, normal.clone()));
    rotation.premultiply(jitter());
    position.addScaledVector(up, -height * 0.5).addScaledVector(normal, -size * sink * 0.35);
  } else {
    const tilt = new Quaternion().slerp(new Quaternion().setFromUnitVectors(UP, normal), 0.7);
    rotation.setFromAxisAngle(UP, random() * Math.PI * 2).premultiply(tilt).premultiply(jitter());
    position.addScaledVector(UP.clone().applyQuaternion(rotation), -height * sink);
  }

  const hull = () => shapes[kind].points.map((v) => v.clone().multiplyScalar(size * 2).applyQuaternion(rotation).add(position));
  const out = normal.clone();
  const lack = size * (kind < CLIFFS ? 0.24 : 0.16) - Math.max(...hull().map((v) => v.y - field.height(v.x, v.z))) * out.y;
  if (lack > 0) position.addScaledVector(out, lack);
  const world = hull();
  const above = world.map((v) => v.y - field.height(v.x, v.z));
  const tall = world.filter((_, i) => above[i] > LOW);
  if (tall.some((v) => pathGap(v.x, v.z, CLEAR) < CLEAR)) return false;

  let post = [0, 0, 0, 0, 0];
  const solid = world.filter((_, i) => above[i] > 0.5);
  if (size > 1.2 && kind !== DEBRIS && solid.length > 3) {
    const cx = solid.reduce((a, v) => a + v.x, 0) / solid.length;
    const cz = solid.reduce((a, v) => a + v.z, 0) / solid.length;
    const reach = solid.map((v) => Math.hypot(v.x - cx, v.z - cz)).sort((a, b) => a - b)[Math.floor(solid.length * 0.7)];
    const floor = field.height(cx, cz);
    post = [cx, cz, floor - 1, Math.max(...solid.map((v) => v.y)) - floor + 1, Math.min(reach, 4)];
    large++;
  }
  take(x, z, radius);
  rows.push(position.x, position.y, position.z, size * 2, rotation.x, rotation.y, rotation.z, rotation.w, kind, ...post);
  return true;
}

const power = (random: () => number, lo: number, hi: number, k: number) => {
  const a = lo ** (1 - k);
  return (a + random() * (hi ** (1 - k) - a)) ** (1 / (1 - k));
};

const random = mulberry(2207);
const cells = new Set<string>();
for (let s = 0; s < course.length; s += 6) {
  const c = course.at(s);
  for (let dx = -130; dx <= 130; dx += 3.5) {
    for (let dz = -130; dz <= 130; dz += 3.5) {
      const x = Math.floor((c.x + dx) / 3.5);
      const z = Math.floor((c.z + dz) / 3.5);
      if (dx * dx + dz * dz < 130 * 130) cells.add(`${x},${z},${s > 3420 && s < 3900 ? 1 : 0}`);
    }
  }
}
const spots = new Map<string, number>();
for (const c of cells) {
  const [i, j, gorge] = c.split(',').map(Number);
  spots.set(`${i},${j}`, Math.max(gorge, spots.get(`${i},${j}`) ?? 0));
}
const candidates = [...spots].map(([k, gorge]) => {
  const [i, j] = k.split(',').map(Number);
  return { x: (i + random()) * 3.5, z: (j + random()) * 3.5, gorge, order: random() };
}).sort((a, b) => a.order - b.order);

const seeds = candidates.flatMap(({ x, z, gorge }) => {
  if (Math.abs(x) > 2000 || Math.abs(z) > 2000) return [];
  field.normal(x, z, normal, 2);
  const slope = Math.acos(normal.y) * 180 / Math.PI;
  const rock = at(x, z, 0);
  if (!(rock > 0.45 || (slope > 46 && rock > 0.15))) return [];
  const y = field.height(x, z);
  const crest = y - (field.height(x + 5, z) + field.height(x - 5, z) + field.height(x, z + 5) + field.height(x, z - 5)) / 4;
  const foot = slope < 42 && Math.max(field.height(x + 7, z), field.height(x - 7, z), field.height(x, z + 7), field.height(x, z - 7)) - y > 6;
  const chance = (gorge ? 0.4 : 0.1) * (crest > 0.5 ? 2.6 : 1) * (foot ? 5 : 1) / Math.max(normal.y, 0.3);
  if (random() > chance) return [];
  const big = slope > 38 && random() < (crest > 0.5 ? 0.7 : 0.45);
  const kind = big ? Math.floor(random() * CLIFFS) : CLIFFS + Math.floor(random() * (DEBRIS - CLIFFS));
  const size = big ? power(random, 2.5, 9, 2) : power(random, 0.4, 3.6, 2.1);
  if (!big && slope > 52) return [];
  return [{ x, z, kind, size, sink: big ? random() * 0.4 : 0.12 + random() * 0.22 }];
}).sort((a, b) => b.size - a.size);

for (const { x, z, kind, size, sink } of seeds) {
  if (!place(random, x, z, kind, size, sink) || size < 1.8) continue;
  for (let k = 0; k < 6; k++) {
    const a = random() * Math.PI * 2;
    const d = size * (0.5 + random() * 0.6);
    const small = random() < 0.35;
    field.normal(x + Math.cos(a) * d, z + Math.sin(a) * d, normal, 2);
    if (normal.y < 0.6) continue;
    place(random, x + Math.cos(a) * d, z + Math.sin(a) * d, small ? DEBRIS : CLIFFS + Math.floor(random() * 4), small ? power(random, 1, 3, 2) : power(random, 0.4, 1.3, 2), small ? 0.05 : 0.2);
  }
}

const aisle = course.length;
for (let x = -1850; x < 90; x += 17) {
  for (let z = -1450; z < -560; z += 17) {
    const px = x + random() * 13;
    const pz = z + random() * 13;
    if (at(px, pz, 0) < 0.55 || random() > 0.22) continue;
    field.normal(px, pz, normal, 7);
    if (normal.y > 0.66) continue;
    let south = Infinity;
    for (let s = 3300; s < aisle; s += 25) {
      const c = course.at(s);
      if (Math.abs(c.x - px) < 30) south = Math.min(south, c.z);
    }
    if (pz > south || pathGap(px, pz, 40) < 40) continue;
    place(random, px, pz, Math.floor(random() * CLIFFS), power(random, 8, 24, 2.2), 0.55 + random() * 0.35);
  }
}

writeFileSync('public/data/boulders.bin', new Uint8Array(new Float32Array(rows).buffer));
console.log(`${rows.length / STRIDE} blocks, ${large} large`);
