import * as THREE from 'three/webgpu';
import { mulberry } from '../core/math';
import { tsl, type N } from '../core/tsl';

const SIDE = 48;
const CELLS = 6;

function volume() {
  const layer = (cells: number, seed: number) => {
    const rand = mulberry(seed);
    const lattice = Float32Array.from({ length: cells ** 3 }, rand);
    const out = new Float32Array(SIDE ** 3);
    const low = new Uint8Array(SIDE);
    const high = new Uint8Array(SIDE);
    const share = new Float32Array(SIDE);
    for (let i = 0; i < SIDE; i++) {
      const at = ((i + 0.5) / SIDE) * cells;
      const f = at - Math.floor(at);
      low[i] = Math.floor(at) % cells;
      high[i] = (low[i] + 1) % cells;
      share[i] = f * f * (3 - 2 * f);
    }
    for (let z = 0, k = 0; z < SIDE; z++) for (let y = 0; y < SIDE; y++) for (let x = 0; x < SIDE; x++, k++) {
      const at = (i: number, j: number, l: number) => lattice[(l * cells + j) * cells + i];
      const row = (j: number, l: number) => at(low[x], j, l) + (at(high[x], j, l) - at(low[x], j, l)) * share[x];
      const face = (l: number) => row(low[y], l) + (row(high[y], l) - row(low[y], l)) * share[y];
      out[k] = face(low[z]) + (face(high[z]) - face(low[z])) * share[z];
    }
    return out;
  };
  const [a, b, c] = [layer(CELLS, 3), layer(CELLS * 2, 5), layer(CELLS * 4, 8)];
  const data = new Uint8Array(SIDE ** 3 * 2);
  for (let k = 0; k < a.length; k++) {
    data[k * 2] = 255 * Math.min(1, Math.max(0, 0.5 + (a[k] * 0.56 + b[k] * 0.29 + c[k] * 0.15 - 0.5) * 1.5));
    data[k * 2 + 1] = 255 * c[k];
  }
  const t = new THREE.Data3DTexture(data, SIDE, SIDE, SIDE);
  t.format = THREE.RGFormat;
  t.minFilter = t.magFilter = THREE.LinearFilter;
  t.wrapS = t.wrapT = t.wrapR = THREE.RepeatWrapping;
  t.needsUpdate = true;
  return t;
}

const table = volume();
const read = (p: N, cells: number): N => tsl.texture3D(table, p.div(cells), tsl.float(0));

export const clouded = (p: N): N => read(p, CELLS).r.mul(2).sub(1);
export const fine = (p: N): N => read(p, CELLS * 4).g.mul(2).sub(1);
