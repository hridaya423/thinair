import * as THREE from 'three/webgpu';
import type { Course } from '../game/course';
import type { Heightfield } from './heightfield';
import type { LampKind, LampSeed } from './lamps';
import type { Obstacles, Post } from './obstacles';
import type { Terrain } from './terrain';

export const NEVER = 1e9;

export interface Item {
  name: string;
  x: number;
  y: number;
  z: number;
  yaw: number;
  phase: number;
  sway: number;
  scale: number;
  slope: number;
  lit: number;
  seed: LampSeed | null;
}

export class Site {
  readonly items: Item[] = [];
  readonly seeds: LampSeed[] = [];
  readonly lampPoints = new Map<string, THREE.Vector3[]>();
  readonly normal = new THREE.Vector3();
  private readonly hit = { distance: 0, nx: 0, nz: 0, tx: 0, tz: 0, top: 0, base: 0, owner: 0 };

  constructor(
    readonly field: Heightfield,
    readonly obstacles: Obstacles,
    readonly terrain: Terrain,
    readonly course: Course,
  ) {}

  put(name: string, x: number, y: number, z: number, yaw: number, more: Partial<Item> = {}) {
    const item: Item = { name, x, y, z, yaw, phase: 0, sway: 0, scale: 1, slope: 0, lit: NEVER, seed: null, ...more };
    this.items.push(item);
    return item;
  }

  world(item: Item, p: THREE.Vector3) {
    const c = Math.cos(item.yaw);
    const s = Math.sin(item.yaw);
    return new THREE.Vector3(item.x + p.x * c + p.z * s, item.y + p.y * item.scale, item.z - p.x * s + p.z * c);
  }

  lamps(item: Item, size: number, kind: LampKind = 'lamp') {
    for (const p of this.lampPoints.get(item.name) ?? []) {
      const w = this.world(item, p);
      const seed: LampSeed = { x: w.x, y: w.y, z: w.z, yaw: item.yaw, width: size, height: size, kind, owner: -1 };
      this.seeds.push(seed);
      item.seed ??= seed;
    }
  }

  post(x: number, z: number, y0: number, height: number, trunk: number, kind: Post['kind'] = 'pole') {
    this.obstacles.addPost({ x, z, y0, height, trunk, crown: 0, kind });
  }

  box(x: number, z: number, yaw: number, hx: number, hz: number, y0: number, y1: number) {
    const c = Math.cos(yaw);
    const s = Math.sin(yaw);
    const corner = [[-hx, -hz], [hx, -hz], [hx, hz], [-hx, hz]].map(([a, b]) => [x + a * c + b * s, z - a * s + b * c]);
    corner.forEach(([ax, az], i) => {
      const [bx, bz] = corner[(i + 1) % 4];
      this.obstacles.addWall({ ax, az, bx, bz, y0, y1, owner: -2 });
    });
  }

  floor(x: number, z: number, yaw: number, hx: number, hz: number) {
    const c = Math.cos(yaw);
    const s = Math.sin(yaw);
    let low = this.field.height(x, z);
    for (const [a, b] of [[-hx, -hz], [hx, -hz], [hx, hz], [-hx, hz]]) low = Math.min(low, this.field.height(x + a * c + b * s, z - a * s + b * c));
    return low;
  }

  slope(x: number, z: number) {
    return (Math.acos(this.field.normal(x, z, this.normal, 1.5).y) * 180) / Math.PI;
  }

  lineDistance(x: number, z: number) {
    const p = this.course.points;
    let best = Infinity;
    for (let i = 1; i < p.length; i++) {
      const ex = p[i].x - p[i - 1].x;
      const ez = p[i].z - p[i - 1].z;
      const t = Math.min(1, Math.max(0, ((x - p[i - 1].x) * ex + (z - p[i - 1].z) * ez) / (ex * ex + ez * ez)));
      const d = (x - p[i - 1].x - ex * t) ** 2 + (z - p[i - 1].z - ez * t) ** 2;
      if (d < best) best = d;
    }
    return Math.sqrt(best);
  }

  wallWithin(x: number, z: number, reach: number) {
    return this.obstacles.nearestWall(x, this.field.height(x, z) + 0.8, z, reach, this.hit);
  }

  free(x: number, z: number, line: number, clear: number) {
    if (this.field.roof(x, z) > this.field.height(x, z) + 0.3 || this.wallWithin(x, z, clear) || this.lineDistance(x, z) < line) return false;
    if (this.obstacles.tubes.some((t) => {
      const along = (x - t.x) * t.dx + (z - t.z) * t.dz;
      return along > -4 && along < t.length + 4 && Math.abs((x - t.x) * -t.dz + (z - t.z) * t.dx) < 10;
    })) return false;
    let open = true;
    this.obstacles.forPosts(x, z, clear + 0.4, (post) => (open &&= post.kind === 'tree'));
    return open;
  }

  beside(s: number, offset: number) {
    return this.course.beside(s, offset);
  }
}
