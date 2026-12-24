import { readFileSync } from 'node:fs';
import { HURDLES, spot } from '../../src/world/hurdles';
import { bend } from '../../src/world/track';

const line = bend(JSON.parse(readFileSync('public/data/world.json', 'utf8')).line);
const street = line.map(([x, z]) => [x, z]);
const lanes = HURDLES.flatMap((h) =>
  h.lanes.map((d) => Array.from({ length: 41 + h.length }, (_, i) => {
    const { x, z } = spot(line, h.s + i - 20, d);
    return [x, z];
  })),
);
console.log(JSON.stringify({ street, lanes }));
