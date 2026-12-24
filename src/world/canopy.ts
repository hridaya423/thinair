import type { Tree, VillageData } from './ground';
import { CANOPY } from './umbra';
import { GRID, HALF, type Heightfield } from './heightfield';

type Outline = VillageData['buildings'][number]['footprint'];

const covers = (outline: Outline, x: number, z: number) => outline.reduce((odd, [ax, az], i) => {
  const [bx, bz] = outline[(i + 1) % outline.length];
  return (az > z) !== (bz > z) && x < ax + ((z - az) / (bz - az)) * (bx - ax) ? !odd : odd;
}, false);

const CROWN = { far: 12, dense: 0.012, fall: -0.022 };

export function canopyMap(field: Heightfield, trees: Tree[], buildings: VillageData['buildings']) {
  const out = new Float32Array(CANOPY * CANOPY);
  const cell = GRID / CANOPY;
  const put = (x: number, z: number, top: number) => {
    const i = Math.floor((x + HALF) / cell);
    const j = Math.floor((z + HALF) / cell);
    if (i < 0 || j < 0 || i >= CANOPY || j >= CANOPY) return;
    const k = j * CANOPY + i;
    if (top > out[k]) out[k] = top;
  };
  for (const t of trees) put(t.x, t.z, t.y + t.height * 0.8);
  for (const { footprint, top } of buildings) {
    const xs = footprint.map(([x]) => x);
    const zs = footprint.map(([, z]) => z);
    const start = (v: number[]) => (Math.floor(Math.min(...v) / cell) + 0.5) * cell;
    for (let z = start(zs); z < Math.max(...zs); z += cell) {
      for (let x = start(xs); x < Math.max(...xs); x += cell) if (covers(footprint, x, z)) put(x, z, top);
    }
  }
  const g = field.roofs;
  if (g) {
    for (let j = 0; j < g.rows; j++) {
      for (let i = 0; i < g.cols; i++) {
        const v = g.data[j * g.cols + i];
        if (v) put(g.x0 + (i + 0.5) * g.cell, g.z0 + (j + 0.5) * g.cell, 1050 + v * 0.025);
      }
    }
  }
  return out;
}

export function thicket(ground: Uint8Array, size: number, trees: Tree[]) {
  const cell = GRID / size;
  const reach = Math.ceil(CROWN.far / cell);
  const span = reach * 2;
  const cover = new Float32Array(size * size);
  const [wide, deep] = [new Float32Array(span), new Float32Array(span)];
  for (const t of trees) {
    const [u, v] = [(t.x + HALF) / cell - 0.5, (t.z + HALF) / cell - 0.5];
    const [i0, j0] = [Math.floor(u) - reach + 1, Math.floor(v) - reach + 1];
    if (i0 < 0 || j0 < 0 || i0 + span > size || j0 + span > size) continue;
    for (let k = 0; k < span; k++) {
      wide[k] = Math.exp((i0 + k - u) ** 2 * cell * cell * CROWN.fall);
      deep[k] = Math.exp((j0 + k - v) ** 2 * cell * cell * CROWN.fall) * t.height ** 2 * CROWN.dense;
    }
    for (let j = 0; j < span; j++) for (let i = 0, at = (j0 + j) * size + i0; i < span; i++) cover[at + i] += deep[j] * wide[i];
  }
  for (let k = 0; k < cover.length; k++) ground[k * 4 + 2] = Math.min(ground[k * 4 + 2], cover[k] * 255);
}
