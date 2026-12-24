import * as THREE from 'three/webgpu';
import { clamp as limit, mulberry, noise1, smoothstep } from '../../core/math';
import { rebound, SNOW, tsl, type N } from '../../core/tsl';
import type { Course } from '../../game/course';
import type { Environment } from '../env';
import { SnowLight } from '../snowlight';
import { CHOP, CRUST, type Terrain } from '../terrain';
import { gape, JAG, snowed, torn } from './crevice';
import type { Flow } from './flow';

const { attribute, clamp, cos, cross, dFdx, dFdy, dot, float, Fn, max, min, mix, normalGeometry, normalize, positionGeometry, positionWorld, sign, sin, texture, transformNormalToView, varying, vec2, vec3, vec4 } = tsl;
const ease = tsl.smoothstep;
const ROUND = 2.6;
const CLODS = 3250;

export class Face {
  readonly origin: N;
  readonly down: N;
  private readonly wind: THREE.Vector4;

  constructor(course: Course) {
    const a = course.at(3507);
    const b = course.at(3750);
    const h = Math.atan2(b.x - a.x, a.z - b.z);
    this.origin = vec2(a.x, a.z);
    this.down = vec2(Math.sin(h), -Math.cos(h));
    this.wind = new THREE.Vector4(a.x, a.z, Math.sin(h), -Math.cos(h));
  }

  point(left: N, s: N) {
    return this.origin.add(this.down.mul(s.sub(3507))).add(this.left.mul(left));
  }

  get left(): N {
    return vec2(this.down.y, this.down.x.negate());
  }

  buffet(age: number, gust: THREE.Vector4) {
    const { x, y, z, w } = this.wind;
    const distance = 3640 - 3507 + limit(age - 0.45, 0, 3.1) * 37;
    const weight = smoothstep(1, 1.72, age) * smoothstep(5.6, 4.4, age);
    gust.x += (x + z * distance + w * 112 - gust.x) * weight;
    gust.y += (y + w * distance - z * 112 - gust.y) * weight;
    gust.z += (z - gust.z) * weight;
    gust.w += (w - gust.w) * weight;
    return weight;
  }
}

export function head(age: N, left: N) {
  const time = clamp(age.sub(0.45), 0, 3.1);
  const arch = ease(28, 110, left);
  const fold = ease(3.1, 5.6, age).mul(arch.oneMinus());
  return time.mul(37).add(3614).add(arch.mul(26)).sub(fold.mul(68)).add(sin(left.mul(0.12)).mul(6));
}

export function crown(x: number) {
  return 3603 + 0.43 * (x - 23) - 8 * Math.sin((x - 28) * 0.074) + noise1(x / 6, 26) * 3.4 + noise1(x / 1.4, 12) * 0.88;
}

function arrival(x: number) {
  return 0.51 + (x - 20) * 0.0032;
}

type Point = [number, number];

const BALLS = [new THREE.OctahedronGeometry(1, 1), new THREE.IcosahedronGeometry(1, 1), new THREE.IcosahedronGeometry(1, 2), new THREE.IcosahedronGeometry(1, 3)].map((shape) => {
  const from = shape.attributes.position;
  const points: THREE.Vector3[] = [];
  const known = new Map<string, number>();
  const index = Array.from({ length: from.count }, (_, i) => {
    const p = new THREE.Vector3().fromBufferAttribute(from, i);
    const key = p.toArray().map((v) => Math.round(v * 1e4)).join();
    if (!known.has(key)) known.set(key, points.push(p) - 1);
    return known.get(key)!;
  });
  return { points, index };
});

function relief(vertices: number[], side: number[], index: number[]) {
  const solid = new THREE.BufferGeometry();
  solid.setAttribute('position', new THREE.Float32BufferAttribute(vertices.map((v, i) => (i % 3 === 2 ? v * side[i - 2] : v)), 3));
  solid.setIndex(index);
  solid.computeVertexNormals();
  const { normal } = solid.attributes;
  for (let i = 0; i < normal.count; i++) if (side[i * 3 + 2]) side[i * 3 + 1] = smoothstep(0.85, 0.45, Math.abs(normal.getZ(i)));
  return normal;
}

function fractureCells(random: () => number) {
  const sites: Point[] = [];
  for (let i = 0; i < 74; i++) sites.push([random() * 120, random() * 92]);
  return sites.map(([x, y]) => {
    let cell: Point[] = [[0, 0], [120, 0], [120, 92], [0, 92]];
    for (const [a, b] of sites) {
      if (a === x && b === y) continue;
      const distance = ([u, v]: Point) => (u - (a + x) * 0.5) * (a - x) + (v - (b + y) * 0.5) * (b - y);
      const next: Point[] = [];
      for (let i = 0; i < cell.length; i++) {
        const p = cell[i];
        const q = cell[(i + 1) % cell.length];
        const d = distance(p);
        const e = distance(q);
        if (d <= 0) next.push(p);
        if ((d > 0) !== (e > 0)) {
          const t = d / (d - e);
          next.push([p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])]);
        }
      }
      cell = next;
    }
    return { x, y, cell };
  });
}

const warp = (x: number, y: number): Point => {
  const u = 27 + x + 2.7 * Math.sin(y * 0.13) + noise1(y * 0.32 + x * 0.11, 96) * 0.85;
  const v = crown(u) * (1 - y / 92) + (3703 + x * 0.21 + noise1(x * 0.08, 55) * 6) * (y / 92);
  return [u + noise1(y * 1.9 + x * 0.8, 14) * 0.27, v + noise1(y * 0.33 + x * 0.22, 56) * 0.68 + noise1(x * 1.7 + y * 0.9, 31) * 0.29];
};

class Rubble {
  private readonly random = mulberry(7293);
  private readonly vertices: number[] = [];
  private readonly block: number[] = [];
  private readonly side: number[] = [];
  private readonly index: number[] = [];

  private piece(cx: number, cy: number, outline: Point[], height: number) {
    const { random, vertices, block, side, index } = this;
    const seed = random();
    const start = arrival(cx) + 0.29 + random() * 0.25 + Math.max(0, cy - crown(cx)) * 0.003;
    const vertex = (x: number, y: number, h: number, edge: number) => {
      vertices.push(x, y, h);
      block.push(cx, cy, seed, start);
      side.push(height, edge, 0);
      return vertices.length / 3 - 1;
    };
    const top = (x: number, y: number) => 1 + noise1(x * 1.3 + y * 1.9, 71) * 0.07;
    const centre = vertex(cx, cy, top(cx, cy), 0);
    const rings = 6;
    for (const [x, y] of outline) {
      const at = (k: number): Point => [x * k + cx * (1 - k), y * k + cy * (1 - k)];
      const heart = at(0.24 + random() * 0.14);
      const inner = at(0.58 + random() * 0.1);
      const lip = at(0.9 + random() * 0.06);
      const crest = top(x, y) - 0.05 - random() * 0.12;
      vertex(...heart, top(...heart), 0);
      vertex(...inner, top(...inner), 0);
      vertex(...lip, top(...lip), 0.1);
      vertex(...at(1), crest, 0.8);
      vertex(...at(0.93 + random() * 0.13), crest * 0.45 + random() * 0.2, 1);
      vertex(...at(1.04), -0.4, 1);
    }
    for (let i = 0; i < outline.length; i++) {
      const a = centre + 1 + i * rings;
      const b = centre + 1 + ((i + 1) % outline.length) * rings;
      index.push(centre, a, b);
      for (let k = 0; k < rings - 1; k++) index.push(a + k, a + k + 1, b + k, b + k, a + k + 1, b + k + 1);
    }
  }

  private clod(cx: number, cy: number, r: number, seed: number, lift: number, angle: number) {
    const { random, vertices, block, side, index } = this;
    const start = arrival(cx) + 0.69 + random() * 0.25 + Math.max(0, cy - crown(cx)) * 0.003;
    const wide = r * (0.6 + random() * 0.38);
    const tall = r * (0.42 + random() * 0.4);
    const boxy = 3 + random() * 4;
    const sunk = random() * 0.4 - 0.12;
    const id = Math.floor(random() * 900);
    const aim = () => new THREE.Vector3(random() - 0.5, random() - 0.5, random() - 0.5).normalize();
    const axes = [aim(), aim(), aim(), aim()];
    const cuts = [aim(), aim(), aim()].map((n) => ({ n, at: 0.3 + random() * 0.42 }));
    const ball = BALLS[Number(r > 0.26) + Number(r > 0.52) + Number(r > 0.85)];
    const base = vertices.length / 3;
    const q = new THREE.Vector3();
    for (const d of ball.points) {
      q.copy(d).multiplyScalar((Math.abs(d.x) ** boxy + Math.abs(d.y) ** boxy + Math.abs(d.z) ** boxy) ** (-1 / boxy));
      for (const { n, at } of cuts) q.addScaledVector(n, -Math.max(0, q.dot(n) - at) * 0.92);
      const lumps = noise1(d.dot(axes[0]) * 1.9, id) * 0.09 + noise1(d.dot(axes[1]) * 3.3, id + 1) * 0.08 + noise1(d.dot(axes[2]) * 6.1, id + 2) * noise1(d.dot(axes[3]) * 5.3, id + 3) * 0.17;
      const ledge = noise1(q.z * tall / 0.11, id + 4) * 0.09 * smoothstep(0.85, 0.4, Math.abs(d.z));
      const x = q.x * r * (1 + lumps + ledge), y = q.y * wide * (1 + lumps + ledge);
      vertices.push(cx + x * Math.cos(angle) - y * Math.sin(angle), cy + x * Math.sin(angle) + y * Math.cos(angle), q.z * (1 + lumps) + 0.15 - sunk + lift / tall);
      block.push(cx, cy, seed, start);
      side.push(tall, 0, 1);
    }
    for (let i = 0; i < ball.index.length; i += 3) {
      const corners = ball.index.slice(i, i + 3);
      if (corners.some((k) => ball.points[k].z > -0.5)) index.push(...corners.map((k) => base + k));
    }
  }

  private slab() {
    const { random } = this;
    for (const { x, y, cell } of fractureCells(random)) {
      const outline: Point[] = [];
      for (let i = 0; i < cell.length; i++) {
        const [a, b] = cell[i];
        const [c, d] = cell[(i + 1) % cell.length];
        const count = Math.ceil(Math.hypot(c - a, d - b) / 1.1);
        for (let j = 0; j < count; j++) outline.push(warp(a + (c - a) * j / count, b + (d - b) * j / count));
      }
      this.piece(...warp(x, y), outline, 1.65 + random() * 1.5);
    }
  }

  private heaps() {
    const { random } = this;
    const ridges = Array.from({ length: 21 }, () => ({
      x: 3 + random() ** 2.1 * 108, y: 4 + random() * 79, angle: random() * 1.1 - 0.55, length: 6 + random() * 21, seed: random() * 0.95,
    }));
    for (let i = 0; i < CLODS; i++) {
      const ridge = ridges[i % ridges.length];
      const run = (random() - 0.5) * ridge.length;
      const loose = i % 5 === 0;
      const off = (random() + random() - 1) * 4.2;
      const heap = Math.max(0, 1 - Math.abs(off) / 3.4) * smoothstep(0.5, 0.25, Math.abs(run) / ridge.length);
      const u = loose ? random() ** 1.8 * 120 : ridge.x + run;
      const v = loose ? random() * 92 : ridge.y + run * ridge.angle + run * run * 0.026 + off;
      const [x, y] = warp(limit(u, 0, 120), limit(v, 0, 92));
      const r = 0.13 + random() ** (loose ? 4 : 2.5 - heap * 0.9) * (0.62 + heap * 0.4);
      this.clod(x, y, r, loose ? random() : ridge.seed + random() * 0.05, loose ? 0 : heap * random() * 1.25, ridge.angle + random() * 1.42 - 0.71);
    }
  }

  geometry() {
    this.slab();
    this.heaps();
    const { vertices, block, side, index } = this;
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(vertices, 3));
    geo.setAttribute('block', new THREE.Float32BufferAttribute(block, 4));
    geo.setAttribute('normal', relief(vertices, side, index));
    geo.setAttribute('side', new THREE.Float32BufferAttribute(side, 3));
    geo.setIndex(index);
    return geo;
  }
}

const shape = attribute('side', 'vec3');
const pieceData = attribute('block', 'vec4');

type Skin = Record<'lighting' | 'round', N>;

function tumble(face: Face, flow: Flow, terrain: Terrain, { lighting, round }: Skin) {
  const p = positionGeometry;
  return Fn(() => {
    const seed = pieceData.z;
    const chip = shape.z;
    const t = max(0, flow.age.sub(pieceData.w));
    const time = min(t, seed.mul(1.3).add(1.95));
    const slide = max(0, time.sub(0.18)).pow2().mul(seed.mul(5).add(6.5)).mul(mix(1, seed.mul(0.22).add(0.35), chip));
    const grind = ease(seed.mul(0.9).add(0.6), seed.mul(0.9).add(1.6), t);
    const scale = mix(grind.mul(-0.89).add(1).mul(ease(0.18, 0.52, t).mul(-0.122).add(1)), ease(0, 0.4, t), chip);
    const d = p.xy.sub(pieceData.xy).mul(scale);
    const angle = sin(seed.mul(52)).mul(time).mul(chip.mul(0.46).add(0.16));
    const point = pieceData.xy.add(vec2(d.x.mul(cos(angle)).sub(d.y.mul(sin(angle))), d.x.mul(sin(angle)).add(d.y.mul(cos(angle)))));
    const xz = face.point(max(24, point.x.add(slide.mul(seed.sub(0.5)).mul(0.27))), point.y.add(slide));
    const tilt = dot(d, vec2(sin(seed.mul(32)), cos(seed.mul(11)))).mul(ease(0, 0.32, t)).mul(chip.mul(0.12).add(0.26));
    const open = ease(0, 0.22, t);
    const bounce = sin(time.mul(7).add(seed.mul(13))).abs().mul(seed.pow2()).mul(1.7).mul(chip).mul(grind.oneMinus());
    const settle = chip.mul(seed.mul(0.41).add(0.05)).mul(ease(0, 0.46, t));
    const rise = p.z.sub(settle).mul(shape.x).mul(scale).add(tilt).add(bounce).mul(open).sub(open.oneMinus().mul(3));
    const world = vec3(xz.x, terrain.quickHeight(xz).add(rise), xz.y);
    const shade = ease(0.8, 1.56, flow.age).mul(ease(5.34, 3.7, flow.age)).mul(ease(-68, -24, point.y.add(slide).sub(head(flow.age, point.x))));
    const n = normalGeometry;
    const level = face.left.mul(n.x.mul(cos(angle)).sub(n.y.mul(sin(angle)))).add(face.down.mul(n.x.mul(sin(angle)).add(n.y.mul(cos(angle)))));
    round.assign(vec3(level.x, n.z, level.y));
    lighting.assign(vec3(terrain.sunlit(world).mul(shade.oneMinus()), shape.y, p.z.mul(shape.x)));
    return world;
  })();
}

function crumbly(mat: THREE.MeshStandardNodeMaterial, env: Environment, terrain: Terrain, { lighting, round }: Skin) {
  const p = positionGeometry;
  const flat = varying(p.xy).add(lighting.z.mul(vec2(0.62, 0.45)));
  const crumbs = texture(terrain.snow, flat.div(2.1)).depth(CHOP) as N;
  const crust = texture(terrain.snow, flat.div(1.3)).depth(CRUST) as N;
  const wall = lighting.y;
  const strata = sin(lighting.z.mul(21).add(crumbs.b.mul(6)).add(varying(pieceData.z).mul(9)));
  const grainy = crumbs.b.mul(mix(0.17, 0.25, wall)).add(crust.b.mul(0.05)).add(strata.mul(wall).mul(0.02));
  const across = dFdx(positionWorld);
  const along = dFdy(positionWorld);
  const facet = normalize(cross(across, along));
  const bent = round.mul(sign(dot(round, facet)));
  const plain = normalize(facet.mul(mix(0.6, 0.34, varying(shape.z))).add(normalize(bent).mul(ROUND)));
  const first = cross(along, facet);
  const second = cross(facet, across);
  const area = dot(across, first);
  const slope = first.mul(dFdx(grainy)).add(second.mul(dFdy(grainy))).mul(sign(area));
  const rough = normalize(plain.mul(area.abs()).sub(slope));
  const foot = ease(-0.15, 0.7, varying(p.z)).mul(0.45).add(0.55);
  mat.colorNode = mix(SNOW.fresh, SNOW.old.sub(ease(0.2, 0.95, strata).mul(0.05)), wall);
  mat.normalNode = transformNormalToView(rough);
  mat.aoNode = rebound(terrain.openness(positionWorld.xz).sky.mul(foot).mul(crumbs.b.mul(0.4).add(0.8).min(1)), float(0.9));
  (mat as N).setupLightingModel = () => new SnowLight(env.sunColor, float(1), vec3(0), float(0), transformNormalToView(plain));
  (mat as N).sunlightNode = Fn(([shadow]: N[]) => shadow.mul(lighting.x));
}

export function plates(face: Face, flow: Flow, env: Environment, terrain: Terrain) {
  const mat = new THREE.MeshStandardNodeMaterial({ roughness: 0.86, side: THREE.DoubleSide });
  const skin = { lighting: varying(vec3(0)), round: varying(vec3(0)) };
  mat.positionNode = tumble(face, flow, terrain, skin);
  crumbly(mat, env, terrain, skin);
  const mesh = new THREE.Mesh(new Rubble().geometry(), mat);
  mesh.castShadow = mesh.receiveShadow = true;
  mesh.frustumCulled = false;
  return mesh;
}

function cracked() {
  const vertices: number[] = [];
  const band: number[] = [];
  const sideways: number[] = [];
  const index: number[] = [];
  const rows = [-55, -36, -23, -15, -10, -5, -2, -0.3, 0, 0.55, 1.8, 3.4, ...Array.from({ length: 65 }, (_, i) => i * 3 + 5)];
  const depth = rows.length;
  for (let i = 0; i <= 150; i++) {
    const x = 19 + i;
    const split = crown(x);
    const lip = 1.73 + 0.81 * noise1(x * 0.12, 827) + 0.46 * noise1(x * 0.63, 41);
    const pile = smoothstep(-0.61, 0.72, noise1(x * 0.21, 33) + noise1(x * 0.87, 101) * 0.3);
    for (let j = 0; j < rows.length; j++) {
      const d = rows[j];
      const s = split + d;
      const height = d <= 0 ? lip * smoothstep(-10, -0.4, d) : pile * lip * smoothstep(3.4, 0, d) * 0.59;
      const k = vertices.length / 3;
      vertices.push(x, s, height);
      band.push(d, arrival(x), smoothstep(19, 29, x) * smoothstep(166, 144, x), noise1(x * 0.05, 73));
      sideways.push(1, 0);
      if (i && j) index.push(k - depth - 1, k - depth, k, k - depth - 1, k, k - 1);
    }
  }
  function fissure(x: number, s: number, dx: number, ds: number, start: number, seed: number, duration: number, scale: number) {
    const length = Math.hypot(dx, ds);
    const steps = Math.ceil(length * 4);
    const path = Array.from({ length: steps + 1 }, (_, i): Point => {
      const t = i / steps;
      const d = t * length;
      const split = noise1(d / 8.7, seed) * 3.1 + noise1(d / 2.7, seed + 1) * 0.72 + noise1(d / 0.9, seed + 2) * 0.17 + noise1(d / 0.4, seed + 3) * 0.05;
      const shift = split * smoothstep(3507, 3523, s + t * ds) / length;
      return [x + dx * t + shift * ds, s + ds * t - shift * dx];
    });
    for (let i = 0; i <= steps; i++) {
      const t = i / steps;
      const d = t * length;
      const [px, ps] = path[i];
      const from = path[Math.max(0, i - 3)];
      const to = path[Math.min(steps, i + 3)];
      const run = Math.hypot(to[0] - from[0], to[1] - from[1]);
      const across = [(to[1] - from[1]) / run, (from[0] - to[0]) / run];
      const taper = smoothstep(1, 0.7, t) * (0.04 + 0.96 * smoothstep(3507, 3620, s + t * ds)) * gape(d, seed);
      const width = scale * (0.25 + 0.17 * noise1(d / 6, seed + 4) + 0.08 * noise1(d / 1.3, seed + 5)) * taper + 0.012;
      const k = vertices.length / 3;
      for (const edge of [-1, 1]) {
        const out = edge * (width + JAG);
        vertices.push(px + across[0] * out, ps + across[1] * out, 0);
        band.push(edge * (1 + JAG / width), start + t * duration, 1, 2 + width);
        sideways.push(...across);
      }
      if (i) index.push(k - 2, k, k + 1, k - 2, k + 1, k - 1);
    }
  }
  fissure(0, 3507, 32, 223, 0, 4, 0.78, 2.5);
  fissure(0, 3507, -37, 211, 0, 8, 0.71, 2);
  fissure(18, 3624, 73, 102, 0.42, 24, 0.49, 1.9);
  fissure(53, 3672, 94, 27, 0.64, 51, 0.39, 1.9);
  fissure(28, 3698, 38, 46, 0.69, 34, 0.24, 1.6);
  fissure(-23, 3637, -78, 19, 0.46, 81, 0.38, 1.9);
  fissure(-31, 3683, -72, 23, 0.61, 19, 0.35, 1.8);
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(vertices, 3));
  geo.setAttribute('band', new THREE.Float32BufferAttribute(band, 4));
  geo.setAttribute('sideways', new THREE.Float32BufferAttribute(sideways, 2));
  geo.setIndex(index);
  return geo;
}

export function bed(face: Face, flow: Flow, env: Environment, terrain: Terrain) {
  const mat = new THREE.MeshBasicNodeMaterial({ side: THREE.DoubleSide, depthWrite: false, transparent: true });
  mat.forceSinglePass = true;
  mat.alphaTest = 0.02;
  const p = positionGeometry;
  const bandNode = attribute('band', 'vec4');
  const sidewise = attribute('sideways', 'vec2');
  const shade = varying(vec4(0));
  const tint = varying(vec3(0));
  mat.positionNode = Fn(() => {
    const xz = face.point(p.x.sub(flow.across.mul(ease(3570, 3507, p.y))), p.y);
    const since = flow.age.sub(bandNode.y);
    const seam = bandNode.w.greaterThan(1);
    const covered = seam.select(snowed(terrain, xz), 1);
    const crack = ease(0, 0.07, since).mul(bandNode.z).mul(covered);
    const world = vec3(xz.x, terrain.quickHeight(xz).add(0.27).add(p.z.mul(crack)), xz.y);
    const nose = head(flow.age, p.x);
    const reach = p.y.sub(nose);
    const shadeAge = ease(1.08, 1.68, flow.age).mul(ease(6.2, 4.8, flow.age));
    const shadow = ease(-108, -55, reach).mul(ease(14, -5, reach)).mul(shadeAge).mul(bandNode.z).mul(ease(-55, -19, bandNode.x));
    const scar = ease(113, 62, bandNode.x.sub(bandNode.w.mul(10))).mul(ease(0.21, 0.8, since)).mul(bandNode.z);
    const slope = terrain.sampleNormal(xz, float(1)).toVar();
    const light = max(0, dot(slope, env.sunDir)).mul(terrain.sunlit(world));
    tint.assign(env.lit(slope, world).mul(rebound(terrain.openness(xz).sky, float(0.9))).add(env.sunColor.mul(light)).mul(SNOW.old.div(Math.PI)));
    shade.assign(seam.select(vec4(crack.negate().mul(ease(2.9, 1.55, flow.age)), 0, 0, bandNode.x), vec4(crack, scar, shadow, bandNode.x)));
    return world;
  })();
  mat.colorNode = Fn(() => {
    const line = shade.w;
    const grain = texture(env.noise, varying(p.xy).mul(0.047)).level(3).rg.sub(0.5);
    const shear = line.add(grain.x.mul(0.65));
    const core = ease(-0.08, 0.34, shear).mul(ease(1.36, 0.47, shear)).mul(ease(-0.34, 0.19, grain.y));
    const ridge = ease(-7, 0, line.add(grain.y.mul(5))).mul(ease(3.6, 0.55, shear));
    const wall = mix(env.ambientUp.mul(0.27), tint, 0.31).mul(grain.x.mul(0.3).add(0.97));
    const at = varying(p.xy);
    const tile = (uv: N) => texture(terrain.snow, uv).depth(CHOP) as N;
    const turned = tile(vec2(at.x.mul(0.8).sub(at.y.mul(0.6)), at.x.mul(0.6).add(at.y.mul(0.8))).div(6.7));
    const clods = mix(tile(at.div(4.3)), turned, ease(-0.09, 0.09, grain.x));
    const toSun = vec2(dot(face.left, env.sunDir.xz), dot(face.down, env.sunDir.xz));
    const rubble = dot(clods.rg.sub(0.5), toSun).mul(4.2).add(clods.b.sub(0.5).mul(0.8)).mul(ease(5, 24, line)).mul(ease(-0.42, 0.1, grain.y)).add(1).max(0.3);
    const glaze = tint.mul(0.96).mul(grain.x.mul(0.2).add(0.97)).mul(rubble);
    const crust = mix(tint.mul(1.04), wall, core);
    const mark = ridge.mul(shade.x);
    const scrape = shade.y.mul(ease(0, 4, line)).mul(0.74);
    const dark = shade.z.mul(grain.y.mul(0.16).add(0.71));
    const col = mix(mix(glaze, crust, mark), env.ambientUp.mul(0.27), dark);
    const cut = torn(env, line, varying(bandNode.w).sub(2), varying(p.xy), normalize(varying(face.left.mul(sidewise.x).add(face.down.mul(sidewise.y)))), shade.x.negate());
    return shade.x.lessThan(0).select(cut, vec4(col, max(max(mark, scrape), dark)));
  })();
  const mesh = new THREE.Mesh(cracked(), mat);
  mesh.frustumCulled = false;
  return mesh;
}
