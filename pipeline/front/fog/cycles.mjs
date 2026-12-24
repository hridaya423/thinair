import { execFileSync } from 'node:child_process';
import { slot } from '../../../tools/gpu.mjs';

const free = await slot();
try {
  const blender = process.env.BLENDER ?? 'C:/Program Files/Blender Foundation/Blender 4.2/blender.exe';
  execFileSync(blender, ['-b', '--factory-startup', '--python-exit-code', '1', '-P', 'pipeline/front/fog/render.py'], { stdio: 'inherit' });
} finally {
  free();
}
