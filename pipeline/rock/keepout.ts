import { readFileSync, writeFileSync } from 'node:fs';
import { Vector3 } from 'three';
import { Tape } from '../../src/game/tape';

const meta = JSON.parse(readFileSync('public/data/world.json', 'utf8')) as { line: [number, number, number][] };
const tape = Tape.decode(new Uint8Array(readFileSync('public/data/record.bin')));
const p = new Vector3();
const points = meta.line.map(([x, z]) => [x, z]);
for (let i = 0; i < tape.count; i++) {
  tape.point(i, p);
  points.push([p.x, p.z]);
}
writeFileSync(process.argv[2], JSON.stringify(points));
