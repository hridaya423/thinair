import { Vector3 } from 'three';
import { mulberry, noise1 } from '../../core/math';
import { Cable } from '../obstacles';
import { HURDLES, LOG, TRUNKS } from '../hurdles';
import type { Site } from '../site';
import { half, LIPS, wall } from '../track';

export const enum Kind { Gate, Sail, Net, Pendant, Over, Under }
export const enum Paint { Blue, Red, Steel, Cream }
export const STREET_SCALE = 0.88;

const LIT = new Map([[3836, 1], [3862, -1], [3888, 1], [3953, 1], [3966, -1], [4018, -1]]);
const JUMPS = [...LIPS.map((l) => l.s), 2925, 3480];
const NETS = [
  [1881, 1910, -1], [1955, 1997, 1], [2242, 2295, -1], [2312, 2363, 1], [2532, 2612, 1], [2616, 2653, -1], [2892, 2924, -1],
  [3005, 3057, 1], [3412, 3481, 1], [3434, 3481, -1], [3832, 3876, 1], [4160, 4187, -1], [4458, 4523, -1], [4458, 4523, 1],
];
const WIRES = [[2708, 7, 0], [2736, 2.6, -4.2], [2772, 3.7, 4.2], [2804, 4, 0], [2826, 3.1, -4.2], [2869, 2.6, 4.3]];

class Street {
  readonly poles: number[] = [];
  readonly cloth: number[] = [];
  readonly nets: number[] = [];
  readonly flags: number[] = [];
  readonly lanterns: { id: number; yaw: number; side: number; foot?: Vector3 }[] = [];
  readonly cables: Cable[] = [];
  private readonly random = mulberry(41);

  constructor(private readonly site: Site) {}

  sails() {
    for (const s of JUMPS) {
      for (const side of [-1, 1]) this.gate(s - 0.6, side * (half(s) - 1.18), Paint.Red, Kind.Sail);
    }
  }

  gates() {
    for (let s = 1886, i = 0; s < 4516; s += 13, i++) {
      if ((s > 2435 && s < 2510) || JUMPS.some((l) => Math.abs(l - s) < 7)) continue;
      const side = i % 2 ? 1 : -1;
      const color = i % 2 ? Paint.Red : Paint.Blue;
      if ((s > 3900 && s < 4180) || s >= 4270) {
        this.gate(s, side * (1.55 + this.random() * 1.08), color, Kind.Gate);
        if (s >= 4270 && i % 4 === 1) this.gate(s, -side * (half(s) - 1.05), Paint.Blue, Kind.Sail);
      } else this.gatePair(s, i, side, color);
    }
  }

  private gatePair(s: number, i: number, side: number, color: Paint) {
    for (const hand of [-1, 1]) {
      if (wall(s, hand) > 1.1 && side !== hand) continue;
      const panel = i % 3 === 0 || wall(s, hand) > 1.1;
      if (s === 2380 && hand < 0) this.gate(2387, -13, Paint.Red, Kind.Sail);
      else if (s === 2666 && hand < 0) this.gate(2651, -half(2651) + 1.05, color, Kind.Gate);
      else this.gate(s, hand * (half(s) - (panel ? 1.05 : 0.78)), color, panel ? Kind.Gate : undefined);
    }
  }

  safetyNets() {
    for (const [start, end, side] of NETS) {
      let prev: Vector3 | undefined;
      for (let s = start; s <= end; s += 2.5 + this.random() * 1.7) {
        const p = this.ground(s, side * (half(s) - 0.53 + noise1(s * 0.9, 313) * 0.16));
        const h = 1.5 + this.random() * 0.42;
        this.pole(p, h + 0.08, 0.041, Paint.Red);
        const top = p.clone().setY(p.y + h);
        if (prev) this.panel(prev, top, 1.4, Kind.Net, Paint.Red);
        prev = top;
      }
    }
  }

  wires() {
    for (const [s, clearance, offset] of WIRES) {
      const car = offset !== 0;
      const at = this.ground(s, offset);
      const low = at.y + clearance + (car ? 4.75 : 0);
      const points = this.wire(s, offset, low, car ? 0.28 : 0.79);
      this.cables.push(new Cable('street_' + s, points));
      if (car) this.cabin(s, at, low);
      else this.bunting(points);
    }
  }

  private wire(s: number, offset: number, low: number, sag: number) {
    const span = half(s) + 2.25;
    const points: Vector3[] = [];
    for (let i = -10; i <= 10; i++) {
      const t = i / 10;
      const p = this.ground(s, offset + t * (span - Math.sign(t) * offset));
      const y = low + t * t * sag;
      if (Math.abs(i) === 10) this.pole(p, y - p.y + 0.14, 0.095, Paint.Steel);
      points.push(p.setY(y));
    }
    return points;
  }

  private cabin(s: number, at: Vector3, low: number) {
    const { site } = this;
    const yaw = -site.course.heading(s) - Math.PI / 2;
    site.lamps(site.put('street_cabin', at.x, low, at.z, yaw, { phase: s, sway: 0.013 }), 0.36);
    site.box(at.x, at.z, yaw, 1.29, 1.87 * STREET_SCALE, low - 4.75, low - 2.05);
    site.post(at.x, at.z, low - 2.05, 2.05, 0.13);
  }

  private bunting(points: Vector3[]) {
    const { random } = this;
    for (let j = 1; j < points.length - 2; j++) {
      const size = random();
      if (size > 0.88) continue;
      const a = points[j].clone().lerp(points[j + 1], random() * 0.22);
      this.panel(a, points[j].clone().lerp(points[j + 1], 0.68 + size * 0.24), 0.58 + size * 0.5, Kind.Pendant, [Paint.Red, Paint.Cream, Paint.Blue, Paint.Red][Math.floor(random() * 4)]);
    }
  }

  finishPoles() {
    const left = this.ground(4520, -8);
    const right = this.ground(4520, 8);
    const y = Math.max(left.y, right.y) + 9.6;
    for (const p of [left, right]) this.pole(p, y - p.y + 0.49, 0.112, Paint.Steel);
    return { left, right, y };
  }

  fallenNet() {
    let tail: Vector3 | undefined;
    for (const [s, d, h] of [[2343, -8.7, 1.47], [2347, -8.62, 1.43], [2351, -8.58, 1.36], [2354, -8.76, 1.09], [2356, -9.4, 0.43]]) {
      const p = this.ground(s, d);
      this.pole(p, h + 0.08, 0.039, Paint.Red);
      p.y += h;
      if (tail) this.panel(tail, p, Math.min(1.11, h + 0.16), Kind.Net, Paint.Red);
      tail = p;
    }
  }

  forkSigns() {
    const fork = LOG.s - 46;
    for (const side of [-1, 1]) {
      const edge = side * (half(fork) - 0.69);
      const a = this.ground(fork, edge);
      const b = this.ground(fork, edge - side * 2.16);
      const id = this.pole(a, 4.54, 0.035, Paint.Cream);
      a.y += 4.41;
      b.y = a.y - 0.06;
      this.panel(a, b, 1.92, side < 0 ? Kind.Over : Kind.Under, Paint.Blue, id);
    }
  }

  rimNet() {
    let rim: Vector3 | undefined;
    for (let s = 3760; s <= 3799; s += 3) {
      const p = this.ground(s, -half(s) - 1.26);
      this.pole(p, 1.94, 0.041, Paint.Red);
      p.y += 1.86;
      if (rim) this.panel(rim, p, 1.4, Kind.Net, Paint.Red);
      rim = p;
    }
  }

  warningLanterns() {
    for (const [s, d] of [[TRUNKS[0].s - 10, -3.85], [TRUNKS[1].s - 6, 4.34], [LOG.s - 10, LOG.lanes[0] + 1.29]]) this.hang(-1, s, d, this.ground(s, d));
  }

  bendGates() {
    for (const [s, side] of [[3117, -1], [3160, 1], [3186, 1], [3355, -1], [3911, 1]]) {
      this.gate(s, side * (half(s) - 1.08), side < 0 ? Paint.Blue : Paint.Red, Kind.Gate);
    }
  }

  private ground(s: number, d: number) {
    const { x, z } = this.site.beside(s, d);
    return new Vector3(x, this.site.field.height(x, z), z);
  }

  private hang(id: number, s: number, d: number, foot?: Vector3) {
    this.lanterns.push({ id, foot, side: Math.sign(d), yaw: this.site.course.heading(s) + (d > 0 ? Math.PI : 0) });
  }

  private pole(p: Vector3, height: number, r: number, paint: Paint, flex = false) {
    const { poles, site } = this;
    const id = poles.length / 6;
    poles.push(p.x, p.y, p.z, height, flex ? r : -r, paint);
    if (flex) site.obstacles.addPost({ x: p.x, z: p.z, height, y0: p.y, trunk: r, crown: 0, kind: 'flex', id });
    else if (paint === Paint.Steel) site.post(p.x, p.z, p.y, height, r);
    return id;
  }

  private panel(a: Vector3, b: Vector3, height: number, type: Kind, color: Paint, id = -1) {
    if (id >= 0) this.flags[id] = this.cloth.length / 11;
    const mount = id < 0 ? 0 : a.y - this.poles[id * 6 + 1];
    const rows = type === Kind.Net ? this.nets : this.cloth;
    rows.push(a.x, a.y, a.z, height, b.x - a.x, b.y - a.y, b.z - a.z, type, color, this.random() * 6.28, mount);
  }

  private gate(s: number, d: number, color: Paint, type?: Kind) {
    const { random } = this;
    const tall = type === Kind.Sail;
    const loose = tall || LIT.has(s) ? 0 : 1;
    const wear = noise1(s * 1.7 + d, 311);
    const p = this.ground(s + loose * wear * 2.1, d + loose * Math.sign(d) * Math.abs(noise1(s, 312)) * 0.34);
    const h = tall ? 4.5 : 1.85 + random() * 0.23;
    if (HURDLES.some((hurdle) => s >= hurdle.s - (hurdle === LOG ? 31 : 8) && s <= hurdle.s + hurdle.length + 8)) {
      if (type !== undefined) { random(); random(); }
      return;
    }
    const id = this.pole(p, h, tall ? 0.044 : 0.034, color, true);
    if (LIT.get(s) === Math.sign(d)) this.hang(id, s, d);
    if (type === undefined) return;
    const angle = random() - 0.5;
    const bank = !tall && wall(s, Math.sign(d)) > 1.1;
    const dir = this.site.course.heading(s) + angle * (bank ? 1.56 : 0.47);
    const length = Math.sign(d) * (tall ? 0.71 : 0.75);
    const a = p.clone().setY(p.y + h - 0.07 - (bank ? 0.32 * Math.abs(angle) : 0));
    this.panel(a, a.clone().add(new Vector3(Math.cos(dir) * length, -0.09, Math.sin(dir) * length)), tall ? 3.5 : 0.5, type, color, id);
  }
}

export function layout(site: Site) {
  const street = new Street(site);
  street.sails();
  street.gates();
  street.safetyNets();
  street.wires();
  const finish = street.finishPoles();
  street.fallenNet();
  street.forkSigns();
  street.rimNet();
  street.warningLanterns();
  street.bendGates();
  const { poles, cloth, nets, flags, lanterns, cables } = street;
  return { poles, cloth, nets, flags, lanterns, cables, ...finish };
}

export type Layout = ReturnType<typeof layout>;
