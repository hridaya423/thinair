import { Vector3 } from 'three';
import { clamp } from '../core/math';
import { Contact, contacts, solid } from './course/contacts';

export interface Wall {
  ax: number;
  az: number;
  bx: number;
  bz: number;
  y0: number;
  y1: number;
  owner: number;
}

export interface Post {
  x: number;
  z: number;
  y0: number;
  height: number;
  trunk: number;
  crown: number;
  kind: 'tree' | 'pole' | 'rock' | 'flex' | 'bell' | 'pylon' | 'stone' | 'ice' | 'bale';
  id?: number;
}

export interface Tube {
  x: number;
  z: number;
  dx: number;
  dz: number;
  length: number;
  y0: number;
  slope: number;
  radius: number;
  lift: number;
}

export class Cable {
  readonly points: Vector3[];
  readonly at: number[] = [0];
  readonly length: number;

  constructor(readonly id: string, points: Vector3[]) {
    this.points = points;
    for (let i = 1; i < points.length; i++) this.at.push(this.at[i - 1] + points[i].distanceTo(points[i - 1]));
    this.length = this.at[points.length - 1];
  }

  private segment(s: number) {
    let lo = 0;
    let hi = this.at.length - 1;
    while (hi - lo > 1) {
      const m = (lo + hi) >> 1;
      if (this.at[m] <= s) lo = m;
      else hi = m;
    }
    return lo;
  }

  sample(s: number, out: Vector3, tangent?: Vector3) {
    const c = clamp(s, 0, this.length);
    const i = this.segment(c);
    const a = this.points[i];
    const b = this.points[i + 1];
    out.lerpVectors(a, b, (c - this.at[i]) / (this.at[i + 1] - this.at[i]));
    if (tangent) tangent.subVectors(b, a).normalize();
    return out;
  }
}

export interface WallHit {
  distance: number;
  nx: number;
  nz: number;
  tx: number;
  tz: number;
  top: number;
  base: number;
  owner: number;
}

const HEAD = 0.8;
const face = new Contact();
const CELL = 12;
const key = (i: number, j: number) => (i + 512) * 1024 + (j + 512);

export class Obstacles {
  get contacts() { return contacts; }

  backed(x: number, y: number, z: number) {
    return !contacts || !!contacts.capsule(x, y + 0.16, z, x, y + 1.54, z, 0.39, face, solid);
  }

  readonly cables: Cable[] = [];
  readonly tubes: Tube[] = [];
  private readonly walls = new Map<number, Wall[]>();
  private readonly posts = new Map<number, Post[]>();
  private readonly cableCells = new Map<number, { cable: Cable; i: number }[]>();

  addWall(wall: Wall) {
    const n = Math.max(1, Math.ceil(Math.hypot(wall.bx - wall.ax, wall.bz - wall.az) / (CELL / 2)));
    const seen = new Set<number>();
    for (let i = 0; i <= n; i++) {
      const k = key(
        Math.floor((wall.ax + ((wall.bx - wall.ax) * i) / n) / CELL),
        Math.floor((wall.az + ((wall.bz - wall.az) * i) / n) / CELL),
      );
      if (seen.has(k)) continue;
      seen.add(k);
      push(this.walls, k, wall);
    }
  }

  addPost(post: Post) {
    push(this.posts, key(Math.floor(post.x / CELL), Math.floor(post.z / CELL)), post);
  }

  addCable(cable: Cable) {
    this.cables.push(cable);
    for (let i = 0; i < cable.points.length - 1; i++) {
      const p = cable.points[i];
      push(this.cableCells, key(Math.floor(p.x / CELL), Math.floor(p.z / CELL)), { cable, i });
    }
  }

  nearestWall(x: number, y: number, z: number, reach: number, out: WallHit, feet?: number) {
    out.distance = reach;
    const r = Math.ceil(reach / CELL);
    const ci = Math.floor(x / CELL);
    const cj = Math.floor(z / CELL);
    for (let i = ci - r; i <= ci + r; i++) {
      for (let j = cj - r; j <= cj + r; j++) {
        const list = this.walls.get(key(i, j));
        if (!list) continue;
        for (const w of list) {
          if (y > w.y1 - 0.25 || y < w.y0 - HEAD) continue;
          const ex = w.bx - w.ax;
          const ez = w.bz - w.az;
          const l2 = ex * ex + ez * ez;
          const t = clamp(((x - w.ax) * ex + (z - w.az) * ez) / l2, 0, 1);
          const dx = x - (w.ax + ex * t);
          const dz = z - (w.az + ez * t);
          const d = Math.hypot(dx, dz);
          if (d >= out.distance || d < 1e-5) continue;
          if (feet !== undefined && d < 1 && (w.owner === -101 || !this.backed(x - dx, feet, z - dz))) continue;
          const l = Math.sqrt(l2);
          out.distance = d;
          out.nx = dx / d;
          out.nz = dz / d;
          out.tx = ex / l;
          out.tz = ez / l;
          out.top = w.y1;
          out.base = w.y0;
          out.owner = w.owner;
        }
      }
    }
    return out.distance < reach;
  }

  forPosts(x: number, z: number, reach: number, visit: (post: Post, distance: number) => void) {
    const r = Math.ceil(reach / CELL);
    const ci = Math.floor(x / CELL);
    const cj = Math.floor(z / CELL);
    for (let i = ci - r; i <= ci + r; i++) {
      for (let j = cj - r; j <= cj + r; j++) {
        const list = this.posts.get(key(i, j));
        if (!list) continue;
        for (const p of list) {
          const d = Math.hypot(x - p.x, z - p.z);
          if (d < reach) visit(p, d);
        }
      }
    }
  }

  nearestCable(p: Vector3, reach: number, out: { cable: Cable | null; s: number; distance: number }) {
    out.cable = null;
    out.distance = reach;
    const ci = Math.floor(p.x / CELL);
    const cj = Math.floor(p.z / CELL);
    for (let i = ci - 1; i <= ci + 1; i++) {
      for (let j = cj - 1; j <= cj + 1; j++) {
        const list = this.cableCells.get(key(i, j));
        if (!list) continue;
        for (const { cable, i: k } of list) {
          const a = cable.points[k];
          const b = cable.points[k + 1];
          const ex = b.x - a.x;
          const ey = b.y - a.y;
          const ez = b.z - a.z;
          const l2 = ex * ex + ey * ey + ez * ez;
          const t = clamp(((p.x - a.x) * ex + (p.y - a.y) * ey + (p.z - a.z) * ez) / l2, 0, 1);
          const d = Math.hypot(p.x - a.x - ex * t, p.y - a.y - ey * t, p.z - a.z - ez * t);
          if (d < out.distance) {
            out.distance = d;
            out.cable = cable;
            out.s = cable.at[k] + Math.sqrt(l2) * t;
          }
        }
      }
    }
    return out.cable !== null;
  }
}

function push<T>(map: Map<number, T[]>, k: number, v: T) {
  const list = map.get(k);
  if (list) list.push(v);
  else map.set(k, [v]);
}
