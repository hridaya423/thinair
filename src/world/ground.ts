import { drift, mulberry } from '../core/math';
import { forestLane } from './course/clearance';
import { clearPiste } from './course/piste';
import { HALF, type Heightfield } from './heightfield';
import { block } from './hurdles';
import { carve, fence, pile, type Station, within } from './track';
import { cleared } from './lift';
import { Obstacles } from './obstacles';

export interface Tree {
  lane?: boolean;
  x: number;
  z: number;
  y: number;
  height: number;
  r: number;
}

interface Building {
  id: number;
  base: number;
  top: number;
  rand: number;
  footprint: [number, number][];
  name?: string;
}

export interface VillageData {
  modules: Record<string, { offset: number; count: number }>;
  buildings: Building[];
  cladding: string[];
}

interface Ledge {
  x: number;
  y: number;
  z: number;
  yaw: number;
  half: number;
}

interface Face {
  x: number;
  z: number;
  tx: number;
  tz: number;
}

export const BALCONY = /^(balc|french|gallery)/;
const REACH = 1.15;
const DROP = 0.3;
const RAIL = 1.4;
const JOIN = 4;
const TAPER = 3.4;
const LONE = { within: 14, stand: 70, bare: 0.52, kin: 4 };
const ROOFS = { x0: 0, z0: -1260, cols: 2200, rows: 1740, cell: 0.5 };

export interface Ground {
  field: Heightfield;
  obstacles: Obstacles;
  trees: Tree[];
}

export function layGround(field: Heightfield, line: Station[], treeData: ArrayBuffer, village: VillageData, roofs: ArrayBuffer, kit: Float32Array): Ground {
  field.roofs = { data: new Uint16Array(roofs), ...ROOFS };
  clearPiste(village, kit, field);
  const obstacles = new Obstacles();
  carve(field, line);
  pile(field, line);
  fence(field, line, obstacles);
  block(field, line, obstacles);
  const onTrack = within(line);
  const trees = groves(decodeTrees(treeData, field), field).filter((t) => !cleared(t.x, t.z) && !onTrack(t.x, t.z, 1.6));
  forestLane(trees, field, line);
  for (const t of trees) {
    obstacles.addPost({ x: t.x, z: t.z, y0: t.y, height: t.height, trunk: 0.12 + t.height * 0.012, crown: t.height * 0.15, kind: 'tree' });
  }
  const ledges = balconies(village, kit);
  for (const b of village.buildings) raise(b, ledges.get(b.id) ?? [], field, obstacles);
  return { field, obstacles, trees };
}

function decodeTrees(buffer: ArrayBuffer, field: Heightfield) {
  const n = buffer.byteLength / 6;
  const view = new DataView(buffer);
  const trees: Tree[] = new Array(n);
  for (let i = 0; i < n; i++) {
    const x = view.getUint16(i * 6, true) / 16 - HALF;
    const z = view.getUint16(i * 6 + 2, true) / 16 - HALF;
    trees[i] = { x, z, y: field.height(x, z), height: view.getUint8(i * 6 + 4) / 7, r: view.getUint8(i * 6 + 5) / 255 };
  }
  return trees;
}

function groves(trees: Tree[], field: Heightfield) {
  const { within, stand, bare, kin } = LONE;
  const key = (x: number, z: number) => Math.floor(x / within) * 4096 + Math.floor(z / within);
  const cells = Map.groupBy(trees, (t) => key(t.x, t.z));
  const random = mulberry(7);
  const lone = (t: Tree) => {
    let near = 0;
    for (let i = -1; i <= 1; i++) {
      for (let j = -1; j <= 1; j++) {
        for (const u of cells.get(key(t.x + i * within, t.z + j * within)) ?? []) if (Math.hypot(u.x - t.x, u.z - t.z) < within && ++near > 2) return false;
      }
    }
    return true;
  };
  return trees.flatMap((t) => {
    if (!lone(t)) return [t];
    if (drift(t.x, t.z, stand) < bare) return [];
    return [t, ...Array.from({ length: Math.floor(random() * kin) }, () => {
      const turn = random() * Math.PI * 2;
      const away = 1.2 + t.height * (0.08 + random() * 0.2);
      const x = t.x + Math.cos(turn) * away;
      const z = t.z + Math.sin(turn) * away;
      return { x, z, y: field.height(x, z), height: t.height * (0.3 + random() * 0.55), r: random() };
    })];
  }).filter((t) => Math.max(Math.abs(t.x), Math.abs(t.z)) < HALF);
}

function balconies({ modules }: VillageData, kit: Float32Array) {
  const byBuilding = new Map<number, Ledge[]>();
  for (const [name, { offset, count }] of Object.entries(modules)) {
    if (!BALCONY.test(name)) continue;
    for (let i = offset * 8; i < (offset + count) * 8; i += 8) {
      const id = kit[i + 6];
      const list = byBuilding.get(id) ?? [];
      byBuilding.set(id, list);
      list.push({ x: kit[i], y: kit[i + 1], z: kit[i + 2], yaw: kit[i + 3], half: 1.5 * kit[i + 4] });
    }
  }
  return byBuilding;
}

function raise(b: Building, ledges: Ledge[], field: Heightfield, obstacles: Obstacles) {
  const loose = new Set(ledges);
  const f = b.footprint;
  for (let i = 0; i < f.length; i++) {
    const [ax, az] = f[i];
    const [bx, bz] = f[(i + 1) % f.length];
    const length = Math.hypot(bx - ax, bz - az);
    if (length < 0.05) continue;
    const face = { x: ax, z: az, tx: (bx - ax) / length, tz: (bz - az) / length };
    const here = [...loose].filter((l) => onFace(face, l) && along(face, l) > 0 && along(face, l) < length);
    for (const l of here) loose.delete(l);
    const roof = field.roof((ax + bx) / 2, (az + bz) / 2);
    const top = Math.max(roof ? Math.min(roof, b.top + 1.5) : b.top, ...here.map((l) => l.y + RAIL));
    obstacles.addWall({ ax, az, bx, bz, y0: Math.min(b.base, field.height(ax, az)) - 2, y1: top, owner: b.id });
    if (here.length) hang(here, face, 0, length, top, b.id, obstacles);
  }
  while (loose.size) {
    const [first] = loose;
    const face = { x: first.x, z: first.z, tx: Math.cos(first.yaw), tz: -Math.sin(first.yaw) };
    const here = [...loose].filter((l) => onFace(face, l));
    for (const l of here) loose.delete(l);
    hang(here, face, -Infinity, Infinity, b.top, b.id, obstacles);
  }
}

const along = (f: Face, l: Ledge) => (l.x - f.x) * f.tx + (l.z - f.z) * f.tz;
const onFace = (f: Face, l: Ledge) => Math.abs((l.x - f.x) * f.tz - (l.z - f.z) * f.tx) < 0.4 && Math.abs(Math.sin(l.yaw) * f.tx + Math.cos(l.yaw) * f.tz) < 0.1;

function hang(ledges: Ledge[], face: Face, from: number, to: number, y1: number, owner: number, obstacles: Obstacles) {
  const { yaw } = ledges[0];
  const point = (at: number, out: number) => [face.x + face.tx * at + Math.sin(yaw) * out, face.z + face.tz * at + Math.cos(yaw) * out];
  for (const run of runs(ledges, face)) {
    const path = [point(Math.max(run.from - TAPER, from), 0), point(run.from, REACH), point(run.to, REACH), point(Math.min(run.to + TAPER, to), 0)];
    for (let k = 0; k < 3; k++) {
      obstacles.addWall({ ax: path[k][0], az: path[k][1], bx: path[k + 1][0], bz: path[k + 1][1], y0: run.y - DROP, y1, owner });
    }
  }
}

function runs(ledges: Ledge[], face: Face) {
  const out: { from: number; to: number; y: number }[] = [];
  for (const l of [...ledges].sort((a, b) => along(face, a) - along(face, b))) {
    const from = along(face, l) - l.half;
    const to = along(face, l) + l.half;
    const last = out.at(-1);
    if (last && from - last.to < JOIN) {
      last.to = Math.max(last.to, to);
      last.y = Math.min(last.y, l.y);
    } else out.push({ from, to, y: l.y });
  }
  return out;
}
