import type { Heightfield } from '../world/heightfield';

export interface Point { x: number; y: number; z: number }
type Pane = Point & { kind: string; owner: number };

const CELL = 100;
const CLEAR = 3;
const THICK = 3;
const key = (x: number, z: number) => x * 65536 + z;

export class SoundField {
  private readonly forest = new Map<number, Point[]>();
  private readonly glass: Pane[] = [];

  constructor(trees: readonly Point[], panes: readonly Pane[], readonly bell?: Point, private readonly ground?: Heightfield) {
    for (const tree of trees) {
      const cell = key(Math.floor(tree.x / CELL), Math.floor(tree.z / CELL));
      const group = this.forest.get(cell);
      if (group) group.push(tree);
      else this.forest.set(cell, [tree]);
    }
    const seen = new Set<number>();
    for (const pane of panes) {
      if (pane.kind !== 'window') continue;
      const cell = key(Math.floor(pane.x / 8), Math.floor(pane.z / 8));
      if (seen.has(cell)) continue;
      seen.add(cell);
      this.glass.push(pane);
    }
  }

  hides(from: Point, to: Point) {
    const { ground } = this;
    if (!ground) return false;
    const dx = to.x - from.x, dy = to.y - from.y, dz = to.z - from.z;
    const d = Math.hypot(dx, dy, dz);
    const step = Math.max(1, d / 160);
    let solid = 0;
    for (let t = CLEAR; t < d - CLEAR; t += step) {
      const k = t / d;
      if (ground.top(from.x + dx * k, from.z + dz * k, Infinity) > from.y + dy * k) solid += step;
      if (solid > THICK) return true;
    }
    return false;
  }

  scatter(at: Point, yaw: number, reply: (p: Point, name: string, gain: number, rate: number, length: number) => void) {
    const col = Math.floor(at.x / CELL), row = Math.floor(at.z / CELL);
    const cos = Math.cos(yaw), sin = Math.sin(yaw);
    let left: Point | undefined, right: Point | undefined;
    let dl = CELL ** 2, dr = dl;
    for (let i = col - 1; i <= col + 1; i++) {
      for (let j = row - 1; j <= row + 1; j++) {
        const trees = this.forest.get(key(i, j));
        if (!trees) continue;
        for (const tree of trees) {
          const x = tree.x - at.x, z = tree.z - at.z;
          const d = x * x + z * z + (tree.y - at.y) ** 2;
          if (d < 64 || d >= Math.max(dl, dr)) continue;
          const side = x * cos + z * sin;
          if (side * side < 0.12 * d) continue;
          if (side < 0 && d < dl) { left = tree; dl = d; }
          if (side > 0 && d < dr) { right = tree; dr = d; }
        }
      }
    }
    if (left) reply(left, 'branch_brush', 1.05, 0.76, 0.73);
    if (right) reply(right, 'branch_brush', 1.05, 0.91, 0.66);
    let glass: Pane | undefined, shutter: Pane | undefined;
    let dg = 900 ** 2, ds = dg;
    for (const pane of this.glass) {
      const d = (pane.x - at.x) ** 2 + (pane.y - at.y) ** 2 + (pane.z - at.z) ** 2;
      if (d < dg) { glass = pane; dg = d; }
    }
    if (glass) {
      reply(glass, 'glass', 1.85, 1.15, 0.55);
      for (const pane of this.glass) {
        if (pane.owner === glass.owner) continue;
        const d = (pane.x - at.x) ** 2 + (pane.y - at.y) ** 2 + (pane.z - at.z) ** 2;
        if (d > dg + 42 ** 2 && d < ds) { shutter = pane; ds = d; }
      }
      if (shutter) reply(shutter, 'timber', 1.25, 0.89, 0.68);
    }
    const b = this.bell;
    if (b && Math.hypot(b.x - at.x, b.y - at.y, b.z - at.z) < 900) reply(b, 'bell_toll', 1.2, 0.92, 4.5);
  }
}
