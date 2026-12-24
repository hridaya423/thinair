import { mulberry, noise1, smoothstep } from '../../core/math';
import { Course } from '../../game/course';
import type { BoulderAssets } from '../boulders';
import type { Tree } from '../ground';
import { HALF, type Heightfield } from '../heightfield';
import { LOG, TRUNKS } from '../hurdles';
import { CLODS, KINDS } from '../litter';
import { half, opening, slump, wall, type Station } from '../track';
import { byway } from './line';

const BAYS = [{ s: LOG.s + 31, half: 34, deep: 4.6, side: 1 }, { s: LOG.s + 92, half: 31, deep: 4.4, side: -1 }];

export function forestLane(trees: Tree[], field: Heightfield, line: Station[]) {
  const course = new Course(line);
  const random = mulberry(1941);
  const lane: Tree[] = [];
  const add = (s: number, offset: number, height: number) => {
    if (s > LOG.s - 56 && s < LOG.s - 20) offset += Math.sign(offset) * 4.5;
    else if (s > LOG.s - 20 && s < LOG.s + 85) offset += Math.sign(offset) * 1.4;
    for (const bay of BAYS) if (offset * bay.side > 0) offset += bay.side * bay.deep * smoothstep(0, 10, bay.half - Math.abs(s - bay.s));
    const p = course.at(s);
    const h = course.heading(s);
    const x = p.x + Math.cos(h) * offset;
    const z = p.z + Math.sin(h) * offset;
    lane.push({ x, z, y: field.height(x, z), height, r: 0.16 + random() * 0.38, lane: true });
  };
  for (const side of [-1, 1]) {
    for (let s = 3900 + random() * 3; s < 4180; s += 5.7 + random() * 2.4) {
      add(s, side * (half(s) + 1.25 + random() * 1.65), 13.6 + random() * 3.7);
    }
  }
  for (const { s, at } of TRUNKS) add(s, at, 14.5 + random() * 2);
  const a = course.at(3900), b = course.at(4180);
  let next = 0, kept = 0;
  for (const tree of trees) {
    if (byway(tree.x, tree.z, 5)) continue;
    if (tree.x > b.x - 22 && tree.x < a.x + 22 && tree.z > a.z - 22 && tree.z < b.z + 22) {
      const nearest = course.project(tree.x, tree.z, 4040, 165);
      if (nearest.s >= 3900 && nearest.s <= 4180 && nearest.distance < 22) {
        if (next < lane.length) trees[kept++] = lane[next++];
        continue;
      }
    }
    trees[kept++] = tree;
  }
  trees.length = kept;
  while (next < lane.length) trees.push(lane[next++]);
}

export function clearRoad(rocks: BoulderAssets, scraps: { data: DataView }, near: (x: number, z: number, rock: boolean) => boolean) {
  const { items } = rocks;
  let end = 0;
  for (let i = 0; i < items.length; i += 14) {
    if (near(items[i], items[i + 2], true) || byway(items[i], items[i + 2], 4 + items[i + 3] * 0.5)) continue;
    items.copyWithin(end, i, i + 14);
    end += 14;
  }
  rocks.items = items.subarray(0, end);
  const view = scraps.data;
  const bytes = new Uint8Array(view.buffer, view.byteOffset, view.byteLength);
  end = 0;
  for (let i = 0; i < bytes.length; i += 8) {
    const x = view.getUint16(i, true) / 16 - HALF, z = view.getUint16(i + 2, true) / 16 - HALF;
    if (near(x, z, false) || byway(x, z, 2.4)) continue;
    bytes.copyWithin(end, i, i + 8);
    end += 8;
  }
  scraps.data = new DataView(view.buffer, view.byteOffset, end);
}

export function crumble(scraps: { data: DataView }, line: Station[]) {
  const course = new Course(line);
  const random = mulberry(2193);
  const rows: number[][] = [];
  for (const side of [-1, 1]) {
    for (let s = 1980; s < 4500; s += 0.25) {
      if (wall(s, side) < 1 || opening(s, side) || random() > slump(s, side) * 0.6 + 0.08 * smoothstep(0.3, 0.8, noise1(s * 0.19, side + 61))) continue;
      const p = course.at(s);
      const h = course.heading(s);
      const size = 0.025 + random() ** 4 * 0.085;
      const out = side * (half(s) - 0.35 - size * 1.5 - random() ** 2 * 0.5);
      rows.push([p.x + Math.cos(h) * out, p.z + Math.sin(h) * out, KINDS.indexOf(CLODS[Math.floor(random() * 3)]), size, random(), random()]);
    }
  }
  const { data } = scraps;
  const bytes = new Uint8Array(data.byteLength + rows.length * 8);
  bytes.set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
  scraps.data = new DataView(bytes.buffer);
  rows.forEach(([x, z, kind, size, yaw, extra], i) => {
    const o = data.byteLength + i * 8;
    scraps.data.setUint16(o, Math.round((x + HALF) * 16), true);
    scraps.data.setUint16(o + 2, Math.round((z + HALF) * 16), true);
    bytes.set([kind, Math.round(Math.sqrt(size / 3.2) * 255), yaw * 256, extra * 256], o + 4);
  });
}
