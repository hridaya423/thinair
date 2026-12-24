import { readFileSync } from 'node:fs';
import { headless } from './headless';
import { entries } from './body';
import { unpack } from '../src/game/save';
import { Tape } from '../src/game/tape';

const { course, ground: { obstacles } } = headless();
const rivals = JSON.parse(readFileSync('public/data/rivals.json', 'utf8'));
let failures = 0;
for (const { bib, tape } of rivals) {
  for (const { t, x, y, z, matter, height } of entries(Tape.decode(unpack(tape)), obstacles)) {
    const { s, across } = course.project(x, z, 3200, 1500);
    console.log('bib', bib, 't', t.toFixed(3), 's', s.toFixed(1), 'across', across.toFixed(1), 'feet', y.toFixed(2), 'material', matter, 'height', height.toFixed(2));
    failures++;
  }
}
if (process.argv.includes('--stats')) console.log(rivals.length, 'rivals', failures, 'entries');
if (failures) process.exitCode = 1;
