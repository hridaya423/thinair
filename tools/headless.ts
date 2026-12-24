import { readFileSync } from 'node:fs';
import { inflateSync } from 'node:zlib';
import { Course } from '../src/game/course';
import { layGround } from '../src/world/ground';
import { bend } from '../src/world/track';
import { Vector3 } from 'three';
import { bore, decodeHeights, Heightfield } from '../src/world/heightfield';
import { Cable, type Obstacles, type Post, type Tube, type Wall } from '../src/world/obstacles';

interface Extras {
  walls: Wall[];
  posts: Post[];
  cables: { id: string; points: [number, number, number][] }[];
  tubes: Tube[];
  roofs: number[];
}

const bytes = (path: string) => {
  const b = readFileSync(`public/data/${path}`);
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer;
};
const json = (path: string) => JSON.parse(readFileSync(`public/data/${path}`, 'utf8'));

export function headless() {
  const meta = json('world.json');
  const field = bore(new Heightfield(decodeHeights(new Uint8Array(inflateSync(new Uint8Array(bytes('height.bin')))), meta.lo, meta.step)));
  const line = bend(meta.line);
  const ground = layGround(field, line, bytes('trees.bin'), json('village.json'), bytes('village_roofs.bin'), new Float32Array(bytes('village_kit.bin')));
  furnish(field, ground.obstacles, JSON.parse(readFileSync('tools/extras.json', 'utf8')));
  return { ground, course: new Course(line) };
}

function furnish(field: Heightfield, obstacles: Obstacles, extras: Extras) {
  extras.walls.forEach((w) => obstacles.addWall(w));
  extras.posts.forEach((p) => obstacles.addPost(p));
  extras.cables.forEach((c) => obstacles.addCable(new Cable(c.id, c.points.map((p) => new Vector3(...p)))));
  obstacles.tubes.push(...extras.tubes);
  for (let i = 0; i < extras.roofs.length; i += 2) field.roofs!.data[extras.roofs[i]] = extras.roofs[i + 1];
}
