import * as THREE from 'three/webgpu';
import { mulberry, TAU } from '../core/math';

type Point = [number, number, number];

class Ice {
  private readonly points: number[] = [];
  private readonly rims: number[] = [];
  private readonly round: [number, Point][] = [];

  face(a: Point, b: Point, c: Point, ra: number, rb: number, rc: number) {
    this.points.push(...a, ...b, ...c);
    this.rims.push(ra, rb, rc);
  }

  bar(a: Point, b: Point, wide: number, narrow: number, high: number, tip = 0) {
    const dx = b[0] - a[0];
    const dy = b[1] - a[1];
    const far = Math.hypot(dx, dy) || 1;
    const [sx, sy] = [-dy / far, dx / far];
    const ring = (p: Point, w: number, h: number): Point[] => [[p[0] + sx * w, p[1] + sy * w, p[2]], [p[0], p[1], p[2] + h], [p[0] - sx * w, p[1] - sy * w, p[2]]];
    const from = ring(a, wide, high);
    const to = ring(b, narrow, high * 0.8);
    const end: Point = [b[0] + (dx / far) * tip, b[1] + (dy / far) * tip, b[2]];
    for (let i = 0; i < 2; i++) {
      const j = i + 1;
      const [p, q] = [i % 2 ? 0.45 : 1, j % 2 ? 0.45 : 1];
      this.face(from[i], from[j], to[j], p, q, q);
      this.face(from[i], to[j], to[i], p, q, p);
      if (tip) this.face(to[i], to[j], end, p, q, 1);
    }
  }

  arm(angle: number, reach: number, rand: () => number, broken: number, fern: number) {
    const turned = (x: number, y: number, z: number): Point => [x * Math.cos(angle) - y * Math.sin(angle), x * Math.sin(angle) + y * Math.cos(angle), z];
    const lift = (rand() - 0.5) * 0.22;
    this.bar([0, 0, 0], turned(reach * 0.93, 0, lift), 0.05, 0.022, 0.05, 0.07);
    const pairs = fern ? 7 : 4;
    for (let k = 0; k < pairs; k++) {
      const at = 0.16 + ((k + rand() * 0.5) * 0.8) / pairs;
      if (at > reach) break;
      for (const side of [-1, 1]) {
        if (rand() < broken) continue;
        const long = (at < 0.35 ? at * 0.7 : (1.08 - at) * 0.52) * (0.6 + rand() * 0.6);
        const slant = 1.047 + (rand() - 0.5) * 0.1;
        const root = turned(at, 0, lift * at);
        const top = turned(at + long * Math.cos(slant), side * long * Math.sin(slant), lift * at + (rand() - 0.5) * 0.14);
        this.bar(root, top, 0.024, fern ? 0.012 : 0.062, fern ? 0.024 : 0.034, fern ? 0.05 : 0.055);
      }
    }
  }

  plate(rand: () => number, sides: number) {
    const ring = (r: number, z: number): Point[] => Array.from({ length: 7 }, (_, i) => [Math.cos((i / 6) * TAU) * r, Math.sin((i / 6) * TAU) * r, z]);
    const wide = 0.5 + rand() * 0.2;
    const layers = [ring(wide * 0.42, 0.075), ring(wide * 0.84, 0.045), ring(wide, 0), ring(wide * 0.84, -0.045)];
    const rims = [0.35, 0.5, 1, 0.5];
    for (let i = 0; i < sides; i++) {
      this.face([0, 0, 0.03], layers[0][i], layers[0][i + 1], 0.1, 0.35, 0.35);
      for (let l = 0; l < 3; l++) {
        this.face(layers[l][i], layers[l + 1][i], layers[l + 1][i + 1], rims[l], rims[l + 1], rims[l + 1]);
        this.face(layers[l][i], layers[l + 1][i + 1], layers[l][i + 1], rims[l], rims[l + 1], rims[l]);
      }
      const [x, y] = ring(wide, 0.03)[i];
      this.bar([x * 0.2, y * 0.2, 0.05], [x, y, 0], 0.03, 0.045, 0.06, 0.06);
    }
  }

  lump(rand: () => number, at: Point, r: number) {
    const source = new THREE.IcosahedronGeometry(r, 0).getAttribute('position');
    const moved = new Map<string, Point>();
    const corner = (i: number): Point => {
      const key = [source.getX(i), source.getY(i), source.getZ(i)].map((v) => v.toFixed(4)).join();
      if (!moved.has(key)) {
        const s = 0.6 + rand() * 0.75;
        moved.set(key, [at[0] + source.getX(i) * s, at[1] + source.getY(i) * s, at[2] + source.getZ(i) * s]);
      }
      return moved.get(key)!;
    };
    this.round.push([this.points.length / 3, at]);
    for (let i = 0; i < source.count; i += 3) this.face(corner(i), corner(i + 1), corner(i + 2), 0.55 + rand() * 0.45, 0.8, 0.6);
  }

  build() {
    const g = new THREE.InstancedBufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(this.points, 3));
    g.setAttribute('rim', new THREE.Float32BufferAttribute(this.rims, 1));
    g.computeVertexNormals();
    const [p, n] = [g.getAttribute('position'), g.getAttribute('normal')];
    const v = new THREE.Vector3();
    for (const [start, at] of this.round) {
      for (let i = start; i < start + 60; i++) {
        v.set(p.getX(i) - at[0], p.getY(i) - at[1], p.getZ(i) - at[2]).normalize();
        n.setXYZ(i, v.x, v.y, v.z);
      }
    }
    return g;
  }
}

export function crystals() {
  const shapes = Array.from({ length: 15 }, (_, kind) => {
    const rand = mulberry(kind * 71 + 9);
    const ice = new Ice();
    if (kind < 3) {
      for (let i = 0; i < 6; i++) ice.arm((i / 6) * TAU, 0.7 + rand() * 0.3, rand, 0.08 + kind * 0.12, kind % 2);
      ice.plate(rand, 1);
    } else if (kind < 9) {
      const arms = 1 + (kind % 3);
      for (let i = 0; i < arms; i++) ice.arm((Math.floor(rand() * 2) + i * 1.5) * (TAU / 6), 0.55 + rand() * 0.45, rand, 0.25, kind % 2);
    } else if (kind < 11) {
      ice.plate(rand, kind === 9 ? 6 : 4);
    } else if (kind < 13) {
      for (let i = 0; i < 4; i++) {
        const a = (rand() - 0.5) * 1.3;
        const [x, y] = [(rand() - 0.5) * 0.5, (rand() - 0.5) * 0.5];
        ice.bar([x - Math.cos(a) * 0.7, y - Math.sin(a) * 0.7, (rand() - 0.5) * 0.5], [x + Math.cos(a) * 0.6, y + Math.sin(a) * 0.6, (rand() - 0.5) * 0.5], 0.05, 0.05, 0.05, 0.1);
      }
    } else {
      for (let i = 0; i < 5; i++) ice.lump(rand, [(rand() - 0.5) * 1.1, (rand() - 0.5) * 1.1, (rand() - 0.5) * 0.7], 0.14 + rand() * 0.2);
    }
    return ice.build();
  });
  const bead = new THREE.InstancedBufferGeometry();
  const dome = new THREE.SphereGeometry(1, 10, 5, 0, TAU, 0, TAU / 4).rotateX(TAU / 4);
  for (const name of ['position', 'normal']) bead.setAttribute(name, dome.getAttribute(name));
  bead.setIndex(dome.getIndex());
  return [...shapes, bead];
}
