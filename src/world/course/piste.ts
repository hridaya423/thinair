import type { BufferGeometry } from 'three';
import type { VillageData } from '../ground';
import type { Heightfield } from '../heightfield';

const lots = [
  { id: 134, x0: 908, x1: 922, z0: -457, z1: -433 },
  { id: 135, x0: 922, x1: 932, z0: -459, z1: -450 },
];
export const removed = new Set(lots.map(lot => lot.id));

export function clearPiste(data: VillageData, kit: Float32Array, field: Heightfield) {
  data.buildings = data.buildings.filter(b => !removed.has(b.id));
  let put = 0;
  for (const section of Object.values(data.modules).sort((a,b) => a.offset-b.offset)) {
    const { offset, count } = section;
    section.offset = put;
    for (let i=offset; i<offset+count; i++) {
      if (removed.has(kit[i*8+6])) continue;
      if (put !== i) kit.copyWithin(put*8,i*8,i*8+8);
      put++;
    }
    section.count = put-section.offset;
  }
  const g = field.roofs!;
  for (const lot of lots) {
    const x = Math.floor((lot.x0-g.x0)/g.cell), end = Math.ceil((lot.x1-g.x0)/g.cell);
    for (let z=Math.floor((lot.z0-g.z0)/g.cell); z<(lot.z1-g.z0)/g.cell; z++) g.data.fill(0,z*g.cols+x,z*g.cols+end);
  }
}

export function clearShell(g: BufferGeometry) {
  const p = g.attributes.position;
  g.computeBoundingBox();
  const box = g.boundingBox!;
  for (const lot of lots) {
    if (box.max.x<lot.x0 || box.min.x>lot.x1 || box.min.z>lot.z1 || box.max.z<lot.z0) continue;
    const index = g.index;
    if (!index) return g;
    const keep: number[] = [];
    for (let i=0; i<index.count; i+=3) {
      const a = index.getX(i), b = index.getX(i+1), c = index.getX(i+2);
      const x = (p.getX(a)+p.getX(b)+p.getX(c))/3, z = (p.getZ(a)+p.getZ(b)+p.getZ(c))/3;
      if (x<lot.x0 || x>lot.x1 || z<lot.z0 || z>lot.z1) keep.push(a,b,c);
    }
    g.setIndex(keep);
  }
  return g;
}
