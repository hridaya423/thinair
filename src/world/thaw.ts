import * as THREE from 'three/webgpu';
import { drift, mulberry, smoothstep } from '../core/math';
import { SNOW, tsl, type N } from '../core/tsl';
import type { Course } from '../game/course';
import { byway } from './course/line';
import type { Tree } from './ground';
import { GRID, HALF } from './heightfield';
import { Scatter } from './scatter';
import type { Site } from './site';
import type { Terrain, TerrainTextures } from './terrain';
import { half } from './track';

const slopes: [station: number, side: number, length: number, reach: number, scale: number, shaded?: boolean][] = [
  [1927, -1, 22, 17, 7], [1976, 1, 34, 25, 11], [2016, 1, 18, 17, 9],
  [2220, 1, 17, 18, 9], [2253, -1, 24, 18, 6], [2328, 1, 26, 19, 7],
  [2549, 1, 34, 26, 14], [2617, 1, 36, 27, 15], [2684, 1, 27, 19, 10],
  [2734, -1, 27, 28, 12, true], [2891, -1, 41, 29, 16, true], [2987, -1, 24, 17, 10],
  [3222, 1, 21, 15, 6], [3439, -1, 24, 19, 9],
  [3898, 1, 38, 25, 13], [4018, 1, 25, 14, 8], [4090, -1, 29, 16, 12], [4196, 1, 26, 20, 11],
  [1904, -1, 20, 13, 0], [1948, 1, 21, 16, 0], [2521, 1, 18, 16, 0],
  [3948, -1, 18, 12, 0], [3985, 1, 14, 15, 0], [4233, 1, 24, 18, 0],
  [4266, -1, 16, 15, 0], [4308, 1, 20, 17, 0],
];

const MEADOW = 6;
const LACE = 0.008;
const SHELF = { share: 0.1, least: 0.28, most: 1.7, thick: 0.19, shapes: 4 };
const mountain = { kind: 2, sink: 0.23 };
const face = { kind: 1, sink: 0.22 };
const cliff = { kind: 3, sink: 0.19 };
const block = { kind: 5, sink: 0.17 };
const TALL = [0.36, 0.42, 0.51, 0.18];

interface Slab {
  x: number;
  y: number;
  z: number;
  size: number;
  yaw: number;
  kind: number;
}

export const spring = new WeakMap<Terrain, { course: Course; pines: Tree[]; slabs: Slab[]; crags: Slab[]; growth: ReturnType<typeof growth>; remains: ReturnType<typeof remains> }>();
const patches = new WeakMap<Terrain, Map<number, number>>();

export function thawMask({ terrain, course, field }: Site) {
  const { data, width } = terrain.ground.image as { data: Uint8Array; width: number };
  const cell = GRID / width;
  const cells = new Map<number, number>();
  const normal = new THREE.Vector3();
  for (const [s, side, length, reach, , shaded] of slopes) {
    if (shaded) continue;
    const centre = course.at(s);
    const extent = Math.ceil((length + reach + 26) / cell);
    const spot = course.beside(s, (half(s) + reach * 0.5) * side);
    field.normal(spot.x, spot.z, normal, 9).setY(0).normalize();
    const i = Math.floor((centre.x + HALF) / cell);
    const j = Math.floor((centre.z + HALF) / cell);
    for (let row = j - extent; row <= j + extent; row++) {
      for (let col = i - extent; col <= i + extent; col++) {
        const x = (col + 0.5) * cell - HALF;
        const z = (row + 0.5) * cell - HALF;
        const p = course.project(x, z, s, length + 42);
        if (side * p.across < 3 || Math.abs(p.s - s) > length * 1.9) continue;
        const out = (side * p.across - half(p.s)) / reach;
        const along = (p.s - s) / length;
        const shape = (along + (out - 0.4) * 0.39) ** 2 + ((out - 0.36) * 1.42) ** 2;
        const down = (x - spot.x) * normal.x + (z - spot.z) * normal.z;
        const over = (z - spot.z) * normal.x - (x - spot.x) * normal.z;
        const tongue = drift(over, down * 0.2, 5) * 0.66 + drift(over, down * 0.3, 2.3) * 0.36;
        const dash = smoothstep(0.78, 0.9, drift(over, down * 0.17, 3.2)) * smoothstep(4.6, 2, shape);
        const cover = Math.max(dash, smoothstep(1.19, 0.22, shape + 0.51 - tongue));
        const k = (row * width + col) * 4 + 3;
        data[k] = Math.min(data[k], Math.round(255 * (1 - cover)));
        if (cover > 0.23) cells.set(row * width + col, s);
      }
    }
  }
  patches.set(terrain, cells);
}

export function thaw(site: Site) {
  const { terrain, course, field } = site;
  const random = mulberry(954);
  const rock = mulberry(716);
  const slabs: Slab[] = [];
  const pines: Tree[] = [];
  for (const [s, side, length, reach, scale] of slopes) {
    if (!scale) continue;
    const yaw = -course.heading(s) - side * Math.PI / 2;
    for (let k = 0; k < 9; k++) {
      const size = scale * (k < 3 ? 1 - k * 0.12 : 0.12 + 0.3 * rock() ** 2);
      const { kind, sink } = k === 0 ? mountain : k < 4 ? face : rock() < 0.4 ? cliff : block;
      const at = s + (rock() - 0.5) * length * 1.28;
      const offset = half(at) + 3.8 + size * 0.2 + rock() * reach * 0.28;
      const { x, z } = site.beside(at, offset * side);
      const radius = size * 0.31;
      if (byway(x, z, radius + 4) || !site.free(x, z, half(at) + radius + 1.5, radius)) continue;
      const y = field.height(x, z) - size * sink;
      slabs.push({ x, y, z, size, kind, yaw: yaw + (rock() - 0.5) * 0.78 });
    }
    for (const sign of [-1, 1]) {
      for (let attempt = 0; attempt < 18; attempt++) {
        const at = s + sign * length * (0.15 + random() * 0.62);
        const offset = half(at) + 3.7 + random() * reach * 0.48;
        const { x, z } = site.beside(at, offset * side);
        if (byway(x, z, 5) || site.slope(x, z) > 43 || !site.free(x, z, half(at) + 3.4, 1.6)) continue;
        if (slabs.some((a) => Math.hypot(a.x - x, a.z - z) < a.size * 0.21)) continue;
        pines.push({ x, z, y: field.height(x, z), height: 2.2 + random() * 3.8, r: random() });
        break;
      }
    }
  }
  const cells = patches.get(terrain)!;
  spring.set(terrain, { course, pines, slabs, crags: crags(site), growth: growth(site, cells), remains: remains(site, cells) });
  patches.delete(terrain);
}

function crags({ terrain, course, field }: Site) {
  const { data, width } = terrain.ground.image as { data: Uint8Array; width: number };
  const random = mulberry(3584);
  const normal = new THREE.Vector3();
  const out: Slab[] = [];
  for (let s = 3470; s < 3730; s += 0.06) {
    const side = random() < 0.4 ? -1 : 1;
    const size = 5 + random() ** 2 * 19;
    const kind = Math.floor(random() * TALL.length);
    const { x, z } = course.beside(s, (half(s) + 5 + size * 0.28 + random() ** 1.6 * 65) * side);
    const cell = Math.floor(((z + HALF) / GRID) * width) * width + Math.floor(((x + HALF) / GRID) * width);
    field.normal(x, z, normal, 3);
    if (data[cell * 4] < 105 || normal.y > 0.96 || normal.y < 0.56) continue;
    if (Math.abs(course.project(x, z, s, 90).across) < half(s) + 4 + size * 0.28) continue;
    if (out.some((a) => Math.hypot(a.x - x, a.z - z) < (a.size + size) * 0.14)) continue;
    const yaw = Math.atan2(normal.x, normal.z) + (random() - 0.5) * 0.8;
    out.push({ x, y: field.height(x, z) - Math.max(size * TALL[kind] * (0.2 + random() * 0.3), size * TALL[kind] - 2.4), z, size, kind, yaw });
  }
  return out;
}

function growth({ course, field, terrain }: Site, cells: Map<number, number>) {
  const { data, width } = terrain.ground.image as { data: Uint8Array; width: number };
  const r = mulberry(7041);
  const cell = GRID / width;
  const place: number[] = [], extra: number[] = [], kind: number[] = [];
  const normal = new THREE.Vector3();
  for (const [k, s] of cells) {
    const cover = 1 - data[k * 4 + 3] / 255;
    const x0 = (k % width) * cell - HALF;
    const z0 = Math.floor(k / width) * cell - HALF;
    const centre = course.project(x0 + cell / 2, z0 + cell / 2, s, 62);
    const widthAt = half(centre.s);
    const heading = course.heading(centre.s);
    const dx = Math.cos(heading), dz = Math.sin(heading);
    const edge = centre.distance - widthAt;
    const side = Math.sign(centre.across);
    if (edge < -0.6 || edge > 27) continue;
    for (let i = 0; i < 21; i++) {
      const x = x0 + cell * r(), z = z0 + cell * r();
      const out = edge + side * ((x - x0 - cell / 2) * dx + (z - z0 - cell / 2) * dz);
      if (out < 1.1 || byway(x, z, 4)) continue;
      const patch = drift(x, z, 1.15);
      const density = (0.25 + 0.85 * cover + 2 * cover * (1 - cover)) * (0.02 + patch * 0.72) * smoothstep(25, 3, out);
      if (r() > density) continue;
      const y = field.height(x, z);
      if (field.roof(x, z) > y + 0.25 || field.normal(x, z, normal, 0.45).y < 0.56) continue;
      const t = r();
      const rock = t < 0.08;
      const brush = t > 0.967;
      const fall = Math.atan2(normal.x, normal.z);
      const angle = rock ? r() * 6.28 : fall + (r() + r() - 1) * 2.6;
      const size = rock ? (0.3 + r() ** 4 * 2.1) * normal.y : 0.62 + patch * 0.33 + r() * 0.41;
      place.push(x, y - 0.012, z, angle);
      extra.push(normal.x, normal.z, size, 0.85 + r() * 0.8 + drift(x, z, 9) * 0.6);
      kind.push(rock ? 1 : brush ? 2 : 0);
    }
  }
  return { place: new Float32Array(place), extra: new Float32Array(extra), kind: new Uint8Array(kind) };
}

function remains({ course, terrain }: Site, cells: Map<number, number>) {
  const { data, width } = terrain.ground.image as { data: Uint8Array; width: number };
  const r = mulberry(2207);
  const cell = GRID / width;
  const place: number[] = [], extra: number[] = [], kind: number[] = [];
  for (const [k, s] of cells) {
    const cover = 1 - data[k * 4 + 3] / 255;
    if (r() > SHELF.share * cell * cell * smoothstep(0.2, 0.42, cover) * smoothstep(0.95, 0.55, cover)) continue;
    const x = ((k % width) + r()) * cell - HALF;
    const z = (Math.floor(k / width) + r()) * cell - HALF;
    const size = SHELF.least + (SHELF.most - SHELF.least) * r() ** 2.2;
    const spot = course.project(x, z, s, 62);
    const out = spot.distance - half(spot.s);
    if (out < 1.2 + size || out > 40 || byway(x, z, 4)) continue;
    place.push(x, r(), z, r() * Math.PI * 2);
    extra.push(size, r(), 0, 0);
    kind.push(Math.floor(r() * SHELF.shapes));
  }
  return { place: new Float32Array(place), extra: new Float32Array(extra), kind: new Uint8Array(kind) };
}

export const shelves = () => Array.from({ length: SHELF.shapes }, (_, seed) => [shelf(seed, 40), shelf(seed, 14)]);

function shelf(seed: number, sectors: number) {
  const rings = [[0, 1, 1], [0.4, 0.98, 1], [0.7, 0.84, 1], [0.88, 0.62, 1], [0.97, 0.4, 1], [1, 0.27, 0.9], [0.96, 0.16, 0.6], [0.85, 0.09, 0.38], [0.8, -0.6, 0.3]];
  const points: number[] = [], colours: number[] = [], indices: number[] = [];
  for (const [reach, rise, light] of rings) {
    for (let i = 0; i <= sectors; i++) {
      const a = (i / sectors) * Math.PI * 2;
      const [x, z] = [Math.cos(a), Math.sin(a)];
      const lobes = 0.74 + 0.44 * drift(x * 1.1 + seed * 9, z * 1.1, 1) + 0.2 * drift(x * 3.4, z * 3.4 + seed * 7, 1) + 0.08 * drift(x * 9 + seed, z * 9, 1);
      const dent = 0.75 + 0.5 * drift(x * reach * 1.7 + seed * 5, z * reach * 1.7, 1);
      points.push(x * reach * lobes, SHELF.thick * rise * dent, z * reach * lobes * 0.72);
      colours.push(light, light, light);
    }
  }
  for (let ring = 0; ring < rings.length - 1; ring++) {
    for (let i = 0; i < sectors; i++) {
      const at = ring * (sectors + 1) + i;
      const next = at + sectors + 1;
      indices.push(at, at + 1, next, at + 1, next + 1, next);
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(points, 3));
  g.setAttribute('color', new THREE.Float32BufferAttribute(colours, 3));
  g.setIndex(indices);
  g.computeVertexNormals();
  return g;
}

const { cameraPosition, clamp, dFdx, dFdy, float, Fn, If, length, mat3, max, mix, normalize, positionWorld, texture, transformNormalToView, vec2, vec3 } = tsl;
const fade = tsl.smoothstep;

function tuft(bush: boolean, near: boolean) {
  const r = mulberry(bush ? 615 : 412);
  const points: number[] = [], colours: number[] = [], indices: number[] = [];
  const blade = (x: number, z: number, dx: number, dz: number, height: number, width: number, lift: number) => {
    const at = points.length / 3;
    const tint = 0.58 + r() * 0.84;
    const vertex = (t: number, across: number, fold: number, brightness: number) => {
      const stretch = Math.hypot(dx, dz) + 0.001;
      const side = width * across / stretch;
      const y = height * t + lift * t * (1 - t) * 4 + width * fold;
      points.push(x + dx * t + dz * side, y - 0.02, z + dz * t - dx * side);
      const light = tint * brightness;
      if (bush) colours.push(0.12 * light, 0.075 * light, 0.032 * light, 0.25);
      else colours.push(0.29 * light, 0.203 * light, 0.109 * light, t);
    };
    for (const t of [0, 0.47]) {
      const light = t ? 0.65 : 0.08;
      vertex(t, -1, 0, light);
      if (near) vertex(t, 0, 0.86, light * 1.42);
      vertex(t, 1, 0, light * 0.75);
    }
    vertex(1, 0, 0, 1.29);
    const stride = near ? 3 : 2;
    for (let i = at; i < at + stride - 1; i++) {
      const j = i + stride;
      indices.push(i, j, i + 1, i + 1, j, j + 1, j, at + stride * 2, j + 1);
    }
  };
  for (let i = 0; i < (near ? 20 : 8); i++) {
    const x = (r() - 0.5) * (bush ? 0.09 : 0.56);
    const z = (r() - 0.5) * (bush ? 0.13 : 0.4);
    const w = (near ? 0.006 : 0.012) + r() * 0.007;
    if (bush) {
      const theta = i * 2.4;
      blade(x, z, Math.sin(theta) * 0.18, Math.cos(theta) * 0.16, 0.11 + r() * 0.11, w * 0.38, 0.01);
    } else {
      blade(x, z, x * 0.5 + (r() - 0.5) * 0.24, 0.24 + r() * 0.34, 0.02 + r() ** 2 * 0.2, w * 0.85, 0.034 + r() * 0.046);
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(points, 3));
  g.setAttribute('straw', new THREE.Float32BufferAttribute(colours, 4));
  g.setIndex(indices);
  g.computeVertexNormals();
  return g;
}

function pebble(detail: number) {
  const g = new THREE.IcosahedronGeometry(0.17, detail);
  const { position } = g.attributes;
  const v = new THREE.Vector3();
  for (let i = 0; i < position.count; i++) {
    v.fromBufferAttribute(position, i);
    const dent = Math.sin(v.x * 31 + v.y * 17) * 0.13 + Math.sin(v.z * 37 - v.x * 13) * 0.11;
    position.setXYZ(i, v.x * 1.39 * (1 + dent), Math.min(v.y * 0.86 * (1 - dent), 0.105 + v.x * 0.12), v.z * 0.87 * (1 + dent));
  }
  g.computeVertexNormals();
  const colours: number[] = [];
  for (let i = 0; i < position.count; i++) {
    const light = smoothstep(-0.045, 0.09, position.getY(i)) * 0.13 + 0.022;
    colours.push(light, light * 0.96, light * 0.89, -1);
  }
  g.setAttribute('straw', new THREE.Float32BufferAttribute(colours, 4));
  return g;
}

export function meadow(terrain: Terrain) {
  const items = spring.get(terrain)?.growth;
  if (!items) return;
  const { attribute, cos, cross, dot, normalGeometry, positionGeometry, sin, varying, vec4 } = tsl;
  const m = new THREE.MeshStandardNodeMaterial({ metalness: 0, roughness: 0.87, side: THREE.DoubleSide });
  const place = attribute('place', 'vec4');
  const extra = attribute('extra', 'vec4');
  const up = vec3(extra.x, dot(extra.xy, extra.xy).oneMinus().max(0).sqrt(), extra.y);
  const across = vec3(cos(place.w), 0, sin(place.w).negate());
  const right = normalize(across.sub(up.mul(dot(up, across))));
  const basis = mat3(right, up, cross(right, up));
  const distance = length(place.xz.sub(cameraPosition.xz));
  const size = extra.z.mul(fade(39, 26, distance));
  m.positionNode = basis.mul(positionGeometry).mul(size).add(place.xyz).add(vec3(0, terrain.snowLift(place.xz), 0));
  const straw = attribute('straw', 'vec4');
  const tint = varying(vec4(straw.rgb.mul(extra.w), straw.w));
  const n = varying(basis.mul(normalGeometry));
  const facing = n.mul(tsl.faceDirection);
  m.normalNode = transformNormalToView(normalize(facing.add(varying(up).mul(1.25))));
  m.colorNode = tint.rgb;
  const against = max(0, dot(normalize(positionWorld.sub(cameraPosition)), terrain.env.sunDir)).pow(3);
  m.emissiveNode = terrain.env.sunColor.mul(tint.rgb).mul(tint.w.max(0)).mul(against.mul(0.25).add(0.025)).mul(terrain.sunlit(positionWorld));
  terrain.shade(m);
  return new Scatter(items, [[tuft(false, true), tuft(false, false)], [pebble(1), pebble(0)], [tuft(true, true), tuft(true, false)]], m, [16, 43], [1350, 2850], 1);
}

export function exposure(maps: TerrainTextures, base: N, sun: N, margin?: N) {
  return Fn(() => {
    const p = positionWorld;
    const mask = (at: N) => texture(maps.ground, at.xz.add(HALF).div(GRID)).depth(0).level(0).a.oneMinus();
    const distance = length(cameraPosition.sub(p));
    const field = mask(p).mul(fade(200, 116, distance)).mul(fade(0.7, 0.8, base.y));
    const plane = (v: N) => vec2(v.x.add(v.z.mul(0.37)), v.z.sub(v.x.mul(0.37)));
    const flat = plane(p);
    const dx = dFdx(flat).toVar();
    const dy = dFdy(flat).toVar();
    const colour = vec3(0).toVar();
    const tilt = vec3(0).toVar();
    const cover = float(0).toVar();
    const under = float(0).toVar();
    If(field.greaterThan(0.02), () => {
      const turf = (map: THREE.Texture, at: N) => (texture(map, at.div(MEADOW)).depth(3) as N).grad(dx.div(MEADOW), dy.div(MEADOW)) as N;
      const form = (at: N) => (texture(maps.noise, vec2(at.x, at.y.add(at.x.mul(0.37))).div(vec2(46, 24))).level(4) as N).rgb.sub(0.5);
      const swell = form(flat);
      const rag = (texture(maps.noise, flat.div(8.1)).level(4) as N).rg.sub(0.5);
      const chips = (texture(maps.noise, flat.div(1.75)).grad(dx.div(1.75), dy.div(1.75)) as N).rg.sub(0.5);
      const blot = (texture(maps.noise, flat.div(vec2(5.3, 3.1)).add(0.37)).level(5) as N).rg.sub(0.5);
      const straw = turf(maps.rock, flat).rgb;
      const grass = mix(vec3(0.092, 0.07, 0.042), mix(straw, vec3(straw.dot(vec3(0.3, 0.6, 0.1))), 0.3), 0.4);
      const lay = turf(maps.rockNormal, flat).toVar();
      const level = (m: N, shape: N, height: N) => m.add(shape.x.mul(0.91)).add(shape.b.mul(0.49)).add(height.mul(LACE));
      const drift = fade(0.052, 0.244, rag.y.sub(swell.y.mul(0.83)).add(chips.g.mul(0.08))).mul(0.75);
      const local = rag.x.mul(0.62).add(blot.x.mul(0.3)).add(chips.x.mul(0.03)).sub(drift).sub(LACE * 0.45 + 0.43).toVar();
      const ridge = level(field, swell, lay.b).add(local);
      const toe = rag.y.mul(3.6).add(swell.y.mul(5.2)).add(chips.g.mul(1.1)).add(1.9).max(0.24);
      const edge = (margin ? ridge.min(margin.sub(toe).mul(0.49)) : ridge).toVar();
      const depth = clamp(swell.x.mul(0.45).add(0.17), 0.07, 0.27);
      const incidence = sun.dot(base);
      const offset = sun.sub(base.mul(incidence)).mul(depth.div(max(incidence, 0.25)));
      const shifted = flat.add(plane(offset));
      const there = level(mask(p.add(offset)).mul(fade(200, 116, distance)).mul(fade(0.7, 0.8, base.y)), form(shifted), turf(maps.rockNormal, shifted).b).add(local);
      const soft = length(dx).add(length(dy)).mul(0.16).add(0.03);
      const visible = fade(soft.negate(), soft, edge);
      const eave = fade(0.1, 0.01, edge);
      const drop = there.sub(edge).clamp(-0.3, 0.3).mul(1.6);
      const rim = fade(-0.17, -0.01, edge);
      const wet = fade(-0.42, -0.08, edge.add(chips.g.mul(0.3)));
      const soaked = mix(1, 0.78, fade(0.3, 0.03, edge.add(chips.y.mul(0.2))));
      const tone = mix(vec3(1.25, 1.02, 0.86), vec3(2.6, 2.08, 1.5), fade(-0.16, 0.2, rag.y.add(blot.y.mul(0.8)).add(chips.x.mul(0.5)))).mul(lay.b.mul(1.15).add(0.42)).mul(mix(0.68, 1, fade(-0.2, 0.02, rag.x.add(chips.y.mul(0.4)))));
      const slush = SNOW.old.mul(mix(vec3(1), vec3(0.62, 0.65, 0.68), wet.mul(0.7)));
      colour.assign(mix(slush, grass.mul(tone).mul(soaked), visible));
      const bump = lay.rg.sub(0.5).mul(3.4);
      tilt.assign(mix(vec3(sun.x, 0, sun.z).mul(drop), vec3(bump.x, 0, bump.y), visible).mul(max(rim, visible)));
      under.assign(visible.mul(max(eave.mul(0.35), fade(0.02, -0.02, there).mul(fade(0, 0.18, incidence)))));
      cover.assign(fade(-0.42, -0.24, edge).mul(fade(0.05, 0.21, field)));
    });
    return mat3(colour, tilt, vec3(cover, under, 0));
  })();
}
