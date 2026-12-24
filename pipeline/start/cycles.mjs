import { slot } from '../../tools/gpu.mjs';
import { execFileSync } from 'node:child_process';
import { resolve } from 'node:path';

const [work, state = 'model', samples = '24'] = process.argv.slice(2);
const free = await slot();
try {
  execFileSync('C:/Program Files/Blender Foundation/Blender 4.2/blender.exe', [
    '-b', '--factory-startup', '-t', '6', '--python-exit-code', '1', '-P', 'pipeline/start/bake.py', '--', resolve(work), state, samples,
  ], { stdio: 'inherit' });
} finally {
  free();
}
