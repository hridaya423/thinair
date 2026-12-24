import * as THREE from 'three/webgpu';
import * as BufferGeometryUtils from 'three/addons/utils/BufferGeometryUtils.js';
import { noise1 } from '../core/math';
import { dressed, type Rgb } from './villageparts';

const BARE = -2;
const ZINC: Rgb = [0.23, 0.235, 0.235], GREY: Rgb = [0.3, 0.3, 0.285], IVORY: Rgb = [0.46, 0.43, 0.36], IRON: Rgb = [0.075, 0.072, 0.068];
const GLASS: Rgb = [0.42, 0.41, 0.37], RUST: Rgb = [0.14, 0.07, 0.036], SNOW: Rgb = [0.82, 0.86, 0.92], DARK: Rgb = [0.02, 0.02, 0.021];
const { PI, cos, sin, hypot } = Math;

const worn = (tone: Rgb, seed: number) => (x: number, y: number, z: number) => {
  const spot = noise1(x * 31 + y * 17 + z * 23, seed), low = noise1(x * 9 - y * 5, seed + 1);
  const rust = Math.min(1, Math.max(0, spot * 1.6 - 0.62)), tint = 0.88 + low * 0.16;
  return tone.map((v, i) => (v + (RUST[i] - v) * rust) * tint) as Rgb;
};
const solid = (g: THREE.BufferGeometry, tone: Rgb, kind = -1, open = 0.9) => dressed(g, worn(tone, 41), kind, open);
const box = (x: number, y: number, z: number, w: number, h: number, d: number, tone: Rgb, kind = -1) => solid(new THREE.BoxGeometry(w, h, d).translate(x, y, z), tone, kind);
const round = (x: number, y: number, z: number, r: number, d: number, tone: Rgb, kind = -1, end = r, sides = 20) => solid(new THREE.CylinderGeometry(end, r, d, sides).rotateX(PI / 2).translate(x, y, z), tone, kind);
const turned = (profile: number[][], tone: Rgb, kind = -1, sides = 18) => solid(new THREE.LatheGeometry(profile.map(([r, y]) => new THREE.Vector2(r, y)), sides), tone, kind);
const tube = (points: number[][], r: number, tone: Rgb, kind = -1, n = 10, sides = 7) => solid(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(points.map((p) => new THREE.Vector3(...p))), n, r, sides), tone, kind);
const heap = (x: number, y: number, z: number, w: number, h: number, d: number) => {
  const g = new THREE.SphereGeometry(1, 12, 5, 0, PI * 2, 0, PI / 2);
  const p = g.attributes.position;
  for (let i = 0; i < p.count; i++) p.setY(i, p.getY(i) * (0.8 + 0.35 * noise1(p.getX(i) * 2.3 + p.getZ(i), 7)));
  g.scale(w, h, d).translate(x, y, z).computeVertexNormals();
  return dressed(g, SNOW, -1, 0.95);
};
const fuse = (...parts: THREE.BufferGeometry[]) => BufferGeometryUtils.mergeGeometries(parts);
const slats = (x: number, y: number, w: number, h: number, n: number, tone: Rgb) => Array.from({ length: n }, (_, k) =>
  solid(new THREE.BoxGeometry(w, h / n * 0.95, 0.004).rotateX(-0.75).translate(x, y - h / 2 + (k + 0.5) * h / n, 0.022), tone, BARE));

const vents = () => [
  fuse(round(0, 2.35, 0.008, 0.088, 0.016, IVORY), round(0, 2.35, 0.018, 0.07, 0.004, DARK), ...[-0.045, -0.015, 0.015, 0.045].map((y) => solid(new THREE.BoxGeometry(2 * Math.sqrt(0.07 ** 2 - y * y), 0.022, 0.003).rotateX(-0.7).translate(0, 2.35 + y, 0.024), IVORY))),
  fuse(box(0, 2.3, 0.009, 0.23, 0.17, 0.018, ZINC, BARE), box(0, 2.3, 0.019, 0.19, 0.13, 0.003, DARK), ...slats(0, 2.3, 0.19, 0.13, 5, ZINC)),
  fuse(round(0, 2.22, 0.01, 0.1, 0.02, GREY, BARE), round(0, 2.22, 0.12, 0.052, 0.24, GREY, BARE), round(0, 2.22, 0.27, 0.052, 0.05, GREY, BARE, 0.074), round(0, 2.22, 0.29, 0.06, 0.012, DARK), heap(0, 2.265, 0.15, 0.045, 0.03, 0.11)),
  fuse(box(0, 2.18, 0.004, 0.34, 0.2, 0.008, GREY, BARE), ...slats(0, 2.18, 0.3, 0.16, 4, GREY), ...[-0.155, 0.155].flatMap((x) => [-0.085, 0.085].map((y) => round(x, 2.18 + y, 0.01, 0.007, 0.006, RUST, BARE, 0.006, 6)))),
];

const sconces = () => [
  fuse(round(0, 2.05, 0.02, 0.085, 0.04, IRON), solid(new THREE.SphereGeometry(0.075, 16, 8, 0, PI * 2, 0, PI / 2).scale(1, 0.95, 1).rotateX(PI / 2).translate(0, 2.05, 0.038), GLASS),
    ...[0, PI / 2].map((a) => solid(new THREE.TorusGeometry(0.08, 0.0035, 5, 12, PI).rotateX(PI / 2).rotateZ(a).translate(0, 2.05, 0.036), IRON)), heap(0, 2.128, 0.035, 0.05, 0.024, 0.036)),
  fuse(box(0, 2.1, 0.012, 0.07, 0.13, 0.024, IRON), tube([[0, 2.1, 0.02], [0, 2.17, 0.07], [0, 2.22, 0.15], [0, 2.19, 0.22], [0, 2.13, 0.23]], 0.01, IRON),
    turned([[0.012, 0.09], [0.03, 0.075], [0.04, 0.05], [0.12, 0], [0.122, -0.006], [0.038, 0.04]], [0.09, 0.13, 0.11]).translate(0, 2.05, 0.23), turned([[0, -0.03], [0.022, -0.02], [0.03, 0.005], [0.018, 0.04]], GLASS, -1, 10).translate(0, 2.05, 0.23), heap(0, 2.08, 0.23, 0.095, 0.045, 0.095)),
  fuse(box(0, 2.08, 0.01, 0.06, 0.17, 0.02, IRON), tube([[0, 2.05, 0.02], [0, 2.0, 0.07], [0, 2.02, 0.12], [0, 2.06, 0.13]], 0.008, IRON),
    solid(new THREE.CylinderGeometry(0.066, 0.045, 0.16, 6, 1, true).translate(0, 2.14, 0.13), GLASS), solid(new THREE.ConeGeometry(0.09, 0.07, 6).translate(0, 2.255, 0.13), IRON),
    ...Array.from({ length: 6 }, (_, k) => { const a = k / 6 * PI * 2; return tube([[0.046 * sin(a), 2.06, 0.13 + 0.046 * cos(a)], [0.068 * sin(a), 2.22, 0.13 + 0.068 * cos(a)]], 0.005, IRON, -1, 1, 4); }), heap(0, 2.245, 0.13, 0.078, 0.066, 0.078)),
];

function dishes() {
  const make = (r: number, tone: Rgb, aim: number, side: number, snowy: number, sides = 30) => {
    const bowl = (v: number) => (v / r) ** 2 * r * 0.2;
    const face = turned([[0, 0], [r * 0.3, bowl(r * 0.3)], [r * 0.6, bowl(r * 0.6)], [r * 0.85, bowl(r * 0.85)], [r, bowl(r)], [r * 1.015, bowl(r) - 0.004], [r * 1.01, bowl(r) - 0.012], [r * 0.6, bowl(r * 0.6) - 0.004], [0, -0.004]], tone, -1, sides).scale(0.92, 1, 1).rotateX(PI / 2 - 0.42);
    const arm = [[0, -r * 0.93, r * 0.12], [0, -r * 0.9, r * 0.5], [0, -r * 0.5, r * 1.02]];
    const parts = [face, tube(arm, 0.009, GREY, BARE, 5, 5), round(0, -r * 0.46, r * 1.0, 0.026, 0.09, IVORY, -1, 0.03, 10), box(0, 0, -0.05, 0.1, 0.13, 0.07, GREY, BARE), tube([[0, -r * 0.5, r * 1.02], [0.02, -r * 0.8, r * 0.5], [0.015, -r * 1.05, 0], [0.01, -r * 1.3, -0.1]], 0.004, DARK, -1, 8, 4)];
    if (snowy) {
      const pile = new THREE.SphereGeometry(1, 14, 5, 0, PI * 2, 0, PI / 2).scale(r * 0.55 * snowy, r * 0.2, r * 0.17).rotateX(0.3).translate(0, -r * 0.72, r * 0.2);
      parts.push(dressed(pile, SNOW, -1, 0.95));
    }
    const head = fuse(...parts).rotateY(aim).translate(side, 1.93, 0.36);
    return fuse(head, tube([[side, 1.45, 0.01], [side, 1.46, 0.2], [side, 1.56, 0.27], [side, 2.02, 0.28]], 0.021, GREY, BARE, 10, 7), box(side, 1.45, 0.008, 0.12, 0.17, 0.016, GREY, BARE));
  };
  const looks: [number, Rgb, number, number, number][] = [[0.3, [0.38, 0.37, 0.34], 0.5, -0.9, 0.8], [0.41, [0.12, 0.125, 0.13], 0.32, 0.86, 0], [0.34, [0.25, 0.105, 0.07], 0.66, -0.8, 1]];
  return looks.map((look) => [make(...look), make(...look, 14)]);
}

const meters = () => [
  fuse(box(0, 1.24, 0.09, 0.38, 0.56, 0.18, [0.42, 0.41, 0.375]), box(0, 1.24, 0.183, 0.345, 0.52, 0.008, [0.44, 0.43, 0.39]), round(0.13, 1.24, 0.19, 0.014, 0.012, IRON, BARE, 0.012, 10), box(-0.06, 1.38, 0.188, 0.13, 0.09, 0.004, DARK),
    tube([[-0.1, 1.52, 0.05], [-0.1, 2.1, 0.03], [-0.1, 2.78, 0.03]], 0.016, GREY, -1, 4), ...[1.75, 2.2, 2.6].map((y) => box(-0.1, y, 0.02, 0.055, 0.016, 0.042, ZINC, BARE)), heap(0, 1.52, 0.09, 0.19, 0.09, 0.09)),
  fuse(box(0, 0.98, 0.11, 0.52, 0.62, 0.22, [0.33, 0.3, 0.22]), box(-0.128, 0.98, 0.222, 0.245, 0.58, 0.007, [0.35, 0.32, 0.235]), box(0.128, 0.98, 0.222, 0.245, 0.58, 0.007, [0.33, 0.305, 0.225]),
    ...[-0.128, 0.128].flatMap((x) => [0.76, 0.785, 0.81].map((y) => box(x, y, 0.2265, 0.13, 0.009, 0.003, DARK))), tube([[0.33, 0.4, 0.05], [0.33, 0.9, 0.05], [0.29, 0.94, 0.05]], 0.021, [0.36, 0.26, 0.045], -1, 6), heap(0, 1.285, 0.11, 0.26, 0.1, 0.11)),
  fuse(box(0, 1.35, 0.05, 0.17, 0.22, 0.1, IVORY), box(0, 1.35, 0.102, 0.12, 0.13, 0.004, GREY), box(0.02, 2.02, 0.045, 0.21, 0.29, 0.09, GREY), tube([[0, 1.46, 0.02], [0.01, 1.7, 0.022], [0.02, 1.88, 0.02]], 0.011, IVORY, -1, 5, 5),
    tube([[0.12, 1.99, 0.02], [0.27, 1.87, 0.018], [0.36, 2.1, 0.018], [0.35, 2.8, 0.018]], 0.007, DARK, -1, 10, 5), tube([[0.02, 2.16, 0.02], [0.02, 2.5, 0.018], [0.03, 2.8, 0.018]], 0.009, IVORY, -1, 4, 5), heap(0.02, 2.165, 0.045, 0.1, 0.045, 0.045)),
];

export function fixtures(names: string[], shapes: THREE.BufferGeometry[][], kind: Uint8Array, place: Float32Array) {
  const kits: [string, THREE.BufferGeometry[][], number][] = [
    ['vent', vents().map((g) => [g]), 0.5], ['sconce', sconces().map((g) => [g]), 0.12], ['meter', meters().map((g) => [g]), 0.35], ['prop_dish', dishes(), 0],
  ];
  for (const [name, looks, wander] of kits) {
    const own = names.indexOf(name);
    if (own < 0) continue;
    const from = looks.map(([near, far]) => shapes.push([near, far ?? shapes[own][1]]) - 1);
    for (let i = 0; i < kind.length; i++) {
      if (kind[i] !== own) continue;
      const j = i * 4, [x, y, z, yaw] = place.subarray(j, j + 4);
      const seed = Math.abs(sin(x * 61.7 + y * 17.3 + z * 29.9) * 917.3) % 1, next = hypot(seed * 97.3, 1) % 1;
      kind[i] = from[Math.floor(seed * from.length)];
      place[j] += cos(yaw) * (next - 0.5) * wander;
      place[j + 1] += name === 'prop_dish' ? 0 : (((next * 7.3) % 1) - 0.5) * 0.24;
      place[j + 2] -= sin(yaw) * (next - 0.5) * wander;
    }
  }
}
