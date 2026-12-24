import * as THREE from 'three/webgpu';
import { clamp, drift as patch, lerp, mulberry, noise1, smoothstep } from '../../core/math';
import type { Course } from '../../game/course';
import { GRID, HALF, type Heightfield } from '../heightfield';
import { pack, unpack, type Parcel } from '../parcel';
import { dither, rebound, SNOW, tsl, type N } from '../../core/tsl';
import type { Site } from '../site';
import { PILLAR, PORTALS } from '../hurdles';
import { bite, brink, chips, footing, half, opening, setback, slump, verge, wall } from '../track';
import { markers } from './markers';
import { line } from './line';
import { CHOP } from '../terrain';
import { PATCH, STEEP, TALL, WALL } from '../patches';
import { SnowLight } from '../snowlight';
import { thawMask } from '../thaw';

const { attribute, cross, mix, normalize, normalWorldGeometry, texture, transformNormalToView, vec3 } = tsl;

const CELL = 0.95;
const CHUNKS = [11, 29, 47, 83, 131, 173, 211];
const BIG = 4;
const TOE = -0.36;
const CAST = [[0.07, 0.045], [0.16, 0.07], [0.34, 0.1]];

const SEAMS = [-6];
const HARD: number[] = [];
for (const random = mulberry(811); SEAMS[SEAMS.length - 1] < 46;) {
  const under = SEAMS[SEAMS.length - 1];
  SEAMS.push(under + (0.09 + 0.46 * random() ** 1.7) * (1 + 1.8 * smoothstep(9, 18, under)));
  HARD.push(HARD.length % 2 ? random() * 0.4 : 0.6 + random() * 0.4);
}
const lie = (s: number, side: number) => 1.1 * noise1(s / 41, side + 461) + 0.4 * noise1(s / 13, side + 467);
const layerAt = (level: number) => {
  let k = 0;
  while (k < HARD.length - 1 && SEAMS[k + 1] <= level) k++;
  return k;
};
interface Panel { from: number; out: number; turn: number; lean: number; low: number; high: number; bench: number; deep: number }
const PANELS = [-1, 1].map((side) => {
  const list: Panel[] = [];
  for (let i = 0, from = 1980; from < 4510; i++) {
    const roll = (n: number) => 0.5 + 0.5 * noise1(i, side + 851 + n * 6);
    list.push({
      from, out: (roll(1) - 0.5) * 0.56, turn: (roll(2) - 0.5) * 0.09, lean: (roll(3) - 0.5) * 0.3, low: 0.4 + roll(4) * 1.6, high: 1.8 + 7 * roll(8) ** 1.4,
      bench: roll(5) < 0.45 ? 0 : 0.8 + roll(6) * 1.5, deep: 0.1 + roll(7) * 0.22,
    });
    from += 4.5 * 5 ** roll(0);
  }
  return list;
});
const layered = (s: number, h: number) => 0.5 * noise1(s / 9 + h * 0.31, 641) + 0.17 * noise1(s / 3.7 - h * 0.73, 643);
const craft = (s: number, side: number) => {
  const kind = noise1(s / 17, side + 911);
  return { machine: smoothstep(0, -0.2, kind), wind: smoothstep(-0.05, 0.1, kind) * smoothstep(0.42, 0.28, kind), thaw: smoothstep(0.28, 0.42, kind) };
};
const apronAt = (s: number, side: number) => TOE - 0.25 - 0.4 * smoothstep(-0.5, 0.6, noise1(s * 0.6, side + 29));
const heap = (v: number, s: number, side: number, fell: number) => {
  const lumps = (patch(s, v * 0.9 + side * 9, 0.9) - 0.4) * 0.16 + (patch(s, v * 0.9 - side * 9, 0.34) - 0.45) * 0.07;
  return 0.05 * v ** 1.7 + lumps * Math.min(1, v * 1.6) * (0.3 + 0.9 * smoothstep(-0.2, 0.7, noise1(s / 5, side + 19)) + fell);
};

function furrows(site: Site, group: THREE.Group, map: THREE.Texture, lead: number[][], rest: THREE.Vector3[] = []) {
  const guide = lead.map(([s, d]) => {
    const { x, z } = site.beside(s, d);
    return new THREE.Vector3(x, 0, z);
  });
  const curve = new THREE.CatmullRomCurve3(guide.concat(rest));
  const count = Math.ceil(curve.getLength() * 2.4);
  const points = curve.getSpacedPoints(count);
  const pos: number[] = [], tex: number[] = [], faces: number[] = [];
  for (const foot of [-1, 1]) {
    points.forEach((p, i) => {
      const before = points[Math.max(0, i - 1)], after = points[Math.min(points.length - 1, i + 1)];
      const dir = Math.atan2(after.x - before.x, before.z - after.z);
      const k = pos.length / 3;
      const wear = 0.51 + 0.24 * noise1(i / 17, 51) + 0.21 * noise1(i / 4, 37 + foot);
      const depth = smoothstep(0, 33, i) * smoothstep(count, count - 48, i) * (wear + 0.19 * smoothstep(170, 105, i));
      for (const edge of [-1, 1]) {
        const d = (0.26 + noise1(i / 24, 53) * 0.057) * foot + edge * (0.17 + noise1(i / 5, foot + 9) * 0.033);
        const x = p.x + Math.cos(dir) * d, z = p.z + Math.sin(dir) * d;
        pos.push(x, site.field.height(x, z), z);
        tex.push(edge, i / 23, depth);
      }
      if (i) faces.push(k - 2, k - 1, k, k, k - 1, k + 1);
    });
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('rut', new THREE.Float32BufferAttribute(tex, 3));
  g.setIndex(faces);
  const mark = attribute('rut', 'vec3');
  const grain = texture(map, tsl.vec2(mark.y.mul(1.47), mark.x.mul(0.085))).g.sub(0.5);
  const width = mark.x.add(grain.mul(0.65)).abs();
  const m = new THREE.MeshBasicNodeMaterial({ transparent: true, depthWrite: false });
  const xz = tsl.positionGeometry.xz;
  m.positionNode = vec3(xz.x, site.terrain.surface(xz).add(0.027), xz.y);
  m.blending = THREE.MultiplyBlending;
  m.premultipliedAlpha = true;
  m.fog = false;
  m.colorNode = vec3(0.53, 0.55, 0.57);
  m.opacityNode = tsl.smoothstep(0.76, 0.06, width).mul(mark.z).mul(grain.mul(1.45).add(0.82)).min(1);
  group.add(new THREE.Mesh(g, m));
}

function chunk(seed: number, i: number) {
  const random = mulberry(seed);
  const geo = new THREE.IcosahedronGeometry(1, i < BIG ? 2 : 1);
  geo.deleteAttribute('uv');
  const pos = geo.getAttribute('position');
  const faces = Array.from({ length: 11 }, () => {
    const up = random() * 2 - 1, turn = random() * 6.28, flat = Math.sqrt(1 - up * up);
    return new THREE.Plane(new THREE.Vector3(Math.cos(turn) * flat, up, Math.sin(turn) * flat), 0.34 + random() * 0.42);
  });
  const p = new THREE.Vector3();
  for (let i = 0; i < pos.count; i++) {
    p.fromBufferAttribute(pos, i);
    for (let k = 0; k < 3; k++) for (const { normal, constant } of faces) p.addScaledVector(normal, -Math.max(0, p.dot(normal) - constant));
    p.multiplyScalar(1 + noise1(p.z * 5.3 + p.y * 6.1 + p.x * 4.7, seed + 9) * 0.035);
    pos.setXYZ(i, p.x, p.y, p.z);
  }
  geo.computeVertexNormals();
  return geo;
}

interface Spill {
  bounds: THREE.Sphere;
  matrices: Float32Array;
  wallward: Float32Array;
  active: boolean;
}

// Keep the same visibility radius for each stretch of bank, but feed
// all nearby stretches to one draw per shape. Most frames only examine
// the spheres. Matrix and lighting data change together at the boundaries.
function looseSnow(shape: THREE.BufferGeometry, material: THREE.Material, capacity: number, parts: Spill[], group: THREE.Group) {
  const outward = new THREE.InstancedBufferAttribute(new Float32Array(capacity * 3), 3);
  shape.setAttribute('wallward', outward);
  const batch = new THREE.InstancedMesh(shape, material, capacity);
  batch.name = 'Loose snow';
  batch.castShadow = batch.receiveShadow = true;
  batch.count = 0;
  group.add(batch);
  return (x: number, z: number) => {
    let dirty = false;
    for (const part of parts) {
      const b = part.bounds;
      const active = (x - b.center.x) ** 2 + (z - b.center.z) ** 2 < (b.radius + 72) ** 2;
      if (part.active === active) continue;
      part.active = active;
      dirty = true;
    }
    if (dirty) {
      batch.count = 0;
      for (const part of parts) {
        if (!part.active) continue;
        batch.instanceMatrix.array.set(part.matrices, batch.count * 16);
        outward.array.set(part.wallward, batch.count * 3);
        batch.count += part.matrices.length / 16;
      }
      if (batch.count) {
        batch.instanceMatrix.clearUpdateRanges();
        batch.instanceMatrix.addUpdateRange(0, batch.count * 16);
        batch.instanceMatrix.needsUpdate = true;
        outward.clearUpdateRanges();
        outward.addUpdateRange(0, batch.count * 3);
        outward.needsUpdate = true;
        batch.computeBoundingSphere();
        batch.boundingSphere!.radius += 0.13; // terrain.snowLift
      }
    }
    batch.visible = batch.count > 0;
  };
}

function spill(site: Site, group: THREE.Group, cuts: Bay[]) {
  const { width, data } = site.terrain.ground.image as { width: number; data: Uint8Array };
  const cell = (v: number) => Math.floor((v + HALF) * width / GRID);
  const at = (x: number, z: number) => 4 * (cell(x) + cell(z) * width);
  for (const [start, span] of [[2292, 117], [2897, 114], [3376, 103]]) {
    for (let i = 0; i <= span; i++) {
      const value = Math.round(255 * smoothstep(9, 0, Math.min(i, span - i)));
      for (let d = -15; d <= 15; d++) {
        const p = site.beside(start + i, d);
        const k = at(p.x, p.z) + 8 * width * width + 3;
        data[k] = Math.min(data[k], value);
      }
    }
  }
  const random = mulberry(1517);
  const material = new THREE.MeshStandardNodeMaterial({ roughness: 0.93 });
  const foot = tsl.smoothstep(-0.7, 0.9, normalWorldGeometry.y).mul(0.68).add(0.32);
  material.positionNode = tsl.positionLocal.add(vec3(0, site.terrain.snowLift(tsl.positionLocal.xz).mul(attribute('wallward', 'vec3').z), 0));
  material.colorNode = SNOW.old.mul(tsl.smoothstep(-0.5, 0.5, normalWorldGeometry.y).mul(0.08).add(0.92));
  const spot = tsl.positionWorld;
  const grain = texture(site.terrain.snow, spot.xz.add(spot.y.mul(tsl.vec2(0.62, 0.45))).mul(1.9)).depth(CHOP).rg.sub(0.5);
  material.normalNode = transformNormalToView(normalize(normalWorldGeometry.add(vec3(grain.x, grain.x.add(grain.y).mul(0.4), grain.y).mul(1.1))));
  material.aoNode = rebound(site.terrain.openness(spot.xz).sky, tsl.float(0.9)).mul(foot).mul(0.84);
  const sun = site.terrain.env.sunDir;
  const behind = tsl.dot(attribute('wallward', 'vec3').xy, sun.xz).div(tsl.length(sun.xz).max(0.01));
  const lit = tsl.smoothstep(0.02, -0.15, tsl.varying(behind));
  (material as N).setupLightingModel = () => new SnowLight(site.terrain.env.sunColor, lit);
  site.terrain.shade(material);
  const shapes = CHUNKS.map(chunk);
  const strips: Spill[][] = shapes.map(() => []);
  const sphere = new THREE.Sphere();
  const matrix = new THREE.Matrix4();
  for (const shape of shapes) shape.computeBoundingSphere();
  const lump = new THREE.Object3D();
  for (let start = 1860; start < 4490; start += 54) {
    const matrices = shapes.map((): number[] => []);
    const wallward = shapes.map((): number[] => []);
    const lay = (s: number, side: number, d: number, r: number, fell: number, place: 0 | 1 | 2) => {
      const { x, z } = site.beside(s, side * (verge(s, side) + d));
      const k = at(x, z);
      if (data[k] > 90 || data[k + 3] < 128) return;
      const n = site.field.normal(x, z, site.normal);
      if (n.y < 0.59 && place) return;
      const rolling = place === 2 && n.y < 0.94 && r > 0.13;
      if (rolling) site.terrain.rolls.push(x, z, -n.x, -n.z, r);
      const near = (d + 0.7) / (TOE + 0.7);
      const bed = place || near < 0 ? 0 : heap(Math.min(1, near), s, side, fell);
      lump.position.set(x, site.field.height(x, z) + bed + r * (random() * 0.4 - 0.2), z);
      lump.rotation.set((random() - 0.5) * 1.5, random() * 6.28, (random() - 0.5) * 1.5);
      lump.scale.set(r, r * (0.45 + random() * 0.5), r * (0.6 + random() * 0.5));
      lump.updateMatrix();
      const kind = r > 0.075 ? Math.floor(random() * BIG) : BIG + Math.floor(random() * (shapes.length - BIG));
      lump.matrix.toArray(matrices[kind], matrices[kind].length);
      const away = place === 2 || wall(s, side) < 0.4 ? 0 : side;
      const heading = site.course.heading(s);
      wallward[kind].push(away * Math.cos(heading), away * Math.sin(heading), 1);
    };
    for (const side of [-1, 1]) {
      for (let s = start; s < start + 54; s += 0.24 + random() * 0.54) {
        if (s > 2440 && s < 2515) continue;
        const lip = Math.min(1, wall(s, side) * (1 - opening(s, side)));
        const fell = slump(s, side);
        const loose = lip * smoothstep(-0.2, 0.7, noise1(s / 6, 95 + side) + 0.5 * noise1(s / 1.9, 97 + side)) * 0.42;
        const outer = random() < 0.09;
        if (!outer && random() > fell + loose * 0.7 + 0.02) continue;
        const count = 1 + Math.floor((outer ? 0.3 : fell * 2 + loose * 1.6) * random() * 9);
        const from = outer ? 2.2 + random() * 10.7 : 0;
        const apron = -footing(s, side).reach - 0.25;
        for (let j = 0; j < count; j++) {
          const r = Math.min((outer ? 0.035 : 0.05) * (1 - random() * 0.985) ** -0.55, outer ? 0.2 : 0.07 + 0.11 * random() * lip + fell * 0.27);
          const v = 0.85 - random() ** 0.8 * (1.1 + r * 2);
          const d = outer ? from + (random() - 0.5) * 2 : lip < 1 ? 0.3 + random() * 1.2 : lerp(apron, TOE, v);
          lay(s + random() - 0.5, side, d, r, fell, outer ? 2 : lip < 1 ? 1 : 0);
        }
      }
      chips(side).forEach(({ at, wide, drop }) => {
        if (at < start || at >= start + 54 || drop < 0.3) return;
        const fell = slump(at, side);
        const apron = -footing(at, side).reach - 0.3;
        const pile = at + wide * (noise1(at, 83) * 0.6);
        const load = Math.min(1, wide * drop * 0.9);
        for (const [count, least, most, reach] of [[1 + load * 6, 0.16, 0.46, 0.6], [3 + load * 14, 0.055, 0.13, 0.9], [6 + load * 30, 0.018, 0.045, 1.3]]) {
          for (let left = Math.round(count); left > 0; left--) {
            const r = lerp(least, most, random() ** 1.6) * (0.75 + load * 0.25);
            const v = 0.95 - random() ** 1.3 * (0.6 + reach * 0.4 + r);
            lay(pile + (random() + random() - 1) * (0.5 + wide * 0.7) * reach, side, lerp(apron, TOE, v), r, fell, 0);
          }
        }
      });
    }
    for (const [mouth, side] of [[2432.5, -1], [2433, 1], [2511.2, -1], [2511.4, 1], [3555.6, -1], [3555.3, 1]]) {
      if (mouth < start || mouth >= start + 54) continue;
      for (let left = 34; left > 0; left--) {
        const r = left < 5 ? 0.13 + random() * 0.14 : left < 14 ? 0.05 + random() * 0.05 : 0.018 + random() * 0.025;
        lay(mouth + (random() + random() - 1) * 1.7, side, 0.1 - random() ** 1.6 * 0.95, r * 1.35, 0, 1);
      }
    }
    for (const { crumbs } of cuts) for (let i = 0; i < crumbs.length; i += 5) {
      const [s, x, y, z, r] = crumbs.slice(i, i + 5);
      if (s < start || s >= start + 54) continue;
      lump.position.set(x, y, z);
      lump.rotation.set(random() * 6.28, random() * 6.28, random() * 6.28);
      lump.scale.set(r, r * (0.5 + random() * 0.4), r * (0.6 + random() * 0.4));
      lump.updateMatrix();
      const kind = BIG + Math.floor(random() * (shapes.length - BIG));
      lump.matrix.toArray(matrices[kind], matrices[kind].length);
      wallward[kind].push(0, 0, 0);
    }
    matrices.forEach((list, i) => {
      if (!list.length) return;
      const bounds = new THREE.Sphere();
      const poses = new Float32Array(list);
      for (let k = 0; k < poses.length; k += 16) {
        matrix.fromArray(poses, k);
        bounds.union(sphere.copy(shapes[i].boundingSphere!).applyMatrix4(matrix));
      }
      strips[i].push({ bounds, matrices: poses, wallward: new Float32Array(wallward[i]), active: false });
    });
  }
  // Equal capacity also lets all seven share a single pipeline layout.
  const capacity = Math.max(...strips.map((rows) => rows.reduce((n, row) => n + row.matrices.length / 16, 0)));
  return strips.map((parts, i) => looseSnow(shapes[i], material, capacity, parts, group));
}

export interface Bay {
  from: number;
  geometry: Parcel | null;
  drifts: number[];
  crumbs: number[];
  stakes: [s: number, side: number, out: number, top: number, outside: boolean][];
}

const STEP = 0.25;
const REACH = 35;
const SPAN = 210;

interface Column { s: number; joint: boolean; flank: boolean; ran: number }

function joints(from: number, sign: number): Column[] {
  const near = (s: number, a: number) => Math.abs(a - s) < 0.07;
  const seam = (s: number) => (s - from) % REACH === 0;
  const rifts = chips(sign).flatMap(({ at, wide, step }) => [at - wide - 0.03, at - wide + 0.01, at + step * wide - 0.02, at + step * wide + 0.02, at + wide - 0.01, at + wide + 0.03]);
  const inserted = rifts.filter((s) => (s - from) % REACH > 0.1 && s > from && s < from + SPAN);
  const stops = Array.from({ length: SPAN / STEP + 1 }, (_, i) => from + i * STEP).filter((s) => seam(s) || !inserted.some((a) => near(s, a)));
  const split = new Set(inserted);
  let last = -1;
  return [...stops, ...inserted].sort((a, b) => a - b)
    .flatMap((s) => (split.has(s) || (s > from && s < from + SPAN && seam(s)) ? [s, s] : [s]))
    .map((s) => {
      const joint = s === last, ran = s - last;
      last = s;
      return { s, joint, ran, flank: joint ? inserted.some((a) => a > s && a - s < 0.07) : ran < 0.07 };
    });
}

function section(course: Course, field: Heightfield, s: number, sign: number) {
  const { x, z, heading } = course.beside(s, sign * verge(s, sign));
  const dx = sign * Math.cos(heading);
  const dz = sign * Math.sin(heading);
  const reach = (out: number, along = 0) => ({ x: x + dx * out - sign * dz * along, z: z + dz * out + sign * dx * along });
  const sample = (out: number, along = 0) => field.height(x + dx * out - sign * dz * along, z + dz * out + sign * dx * along);
  // Span one terrain cell with a straight edge so the cap never dips
  // through the slope between samples.
  const chord = (d: number) => {
    let high = sample(d);
    for (let f = 0.25; f < 1; f += 0.25) high = Math.max(high, lerp(sample(d - f * CELL), sample(d + (1 - f) * CELL), f));
    return high;
  };
  const floor = sample(half(s) - 1 - verge(s, sign));
  const edge = brink(s, sign, floor, sample(2.2));
  const gash = bite(s, sign);
  const [near, seed] = chips(sign).reduce(([least, seed], chip, i) => {
    const gone = Math.abs(s - chip.at) - chip.wide;
    return Math.abs(gone) < Math.abs(least) ? [gone, 700 + i * 3] : [least, seed];
  }, [9, 0]);
  const made = craft(s, sign);
  return {
    s, sign, reach, sample, chord, floor, edge, gash, made, seed,
    bedding: lie(s, sign), wet: wetness(s, sign),
    split: smoothstep(0.8, 0, Math.abs(near)),
    foot: Math.min(floor, edge.top - 1.04),
    cut: noise1(s * 0.28, sign + 5) * 0.075,
    cap: noise1(s * 0.44, sign + 4) * 0.08 + edge.nick * 0.5 + edge.broken * 0.28,
    fresh: smoothstep(0.12, 0.42, noise1(s / 11, sign + 433)) * (0.1 + 0.9 * made.wind) * smoothstep(0, 1.8, near) * edge.mask,
  };
}
type Section = ReturnType<typeof section>;
type Tier = [layer: number, share: number];

const wetness = (s: number, sign: number) => noise1(s / 9, sign + 421) * 0.6 + noise1(s / 3.1, sign + 427) * 0.25 + 0.7 * craft(s, sign).thaw - 0.25;
const veining = (s: number, sign: number) => noise1(s * 0.37, 121 + sign);
const shearing = (s: number, sign: number) => noise1(s * 0.075, sign + 27);
const thawing = (s: number, sign: number) => noise1(s * 0.23, sign + 68);

function weathering(s: number, sign: number) {
  const thaw = thawing(s, sign), shear = shearing(s, sign), veins = veining(s, sign);
  const roll = noise1(s * 0.053, sign + 183);
  const settle = noise1(s * 0.038, sign + 109);
  const fold = noise1(s * 0.14, 53 + sign);
  return (h: number) => {
    const warp = Math.sin(h * 1.22 + shear * 2) * fold + Math.sin(h * 2.21 + veins) * veins * 0.41;
    const layer = roll * Math.sin(h * (0.79 + thaw * 0.24) + shear) + settle * Math.sin(h * 1.35 - fold) + noise1(s * 0.13 + h * 0.25, sign + 207) * 0.72;
    return 0.58 - 0.51 * smoothstep(-0.49, 0.62, warp + veins * 0.52 - layer * 0.47);
  };
}

function repeatLast(values: number[], width: number) {
  for (let i = 0; i < width; i++) values.push(values[values.length - width]);
}

class Shell {
  readonly pos: number[] = [];
  readonly beds: number[] = [];
  readonly cuts: number[] = [];
  readonly shade: number[] = [];
  readonly faces: number[] = [];
  readonly crumbs: number[] = [];
  private readonly welds: number[] = [];
  private readonly splits: [number, number][] = [];
  private at!: Section;
  private flank = false;
  private fade!: ReturnType<typeof weathering>;
  private first = 0;
  private previous = -1;
  private run = 0;
  private wasOut = 0;
  private readonly plain: number[] = [];
  private wasHigh = 0;

  cutOff() {
    if (this.previous >= 0) this.splits.push([this.previous, this.pos.length / 3]);
    this.previous = -1;
  }

  begin(at: Section, flank: boolean) {
    this.at = at;
    this.flank = flank;
    this.fade = weathering(at.s, at.sign);
    this.first = this.pos.length / 3;
    this.run = this.wasOut = this.wasHigh = 0;
  }

  put(out: number, y: number, light: number, marks = 1, over = 0, tint = 0, laid = false) {
    const { s, sign, reach, chord, floor, foot, cut, cap, split, seed, edge: { mask, top } } = this.at;
    const k = this.pos.length / 3;
    const h = y - foot;
    const chipped = noise1(s * 1.2 + h * 0.36, sign + 134) * 0.044 + noise1(s * 1.27 - h * 1.53, sign + 91) * 0.038;
    const d = out + cut + chipped * Math.min(over ? 0.48 : 0.82, marks * 1.1);
    const sunk = 0.4 * smoothstep(0.3, 0, mask);
    const crest = over ? Math.max(y, chord(out + cut) + over * lerp(0.1, 1, mask)) - sunk : y - sunk;
    const slide = mask * smoothstep(0.4, 1.3, h) * (noise1(s * 0.2 + h * 0.8, sign + 601) * 0.13 + noise1(s * 0.3 + h * 2.7, sign + 607) * 0.09)
      + (split ? split * mask * smoothstep(0.3, 0.9, h) * (noise1(h * 1.7 + d * 1.3, seed) * 0.22 + noise1(h * 5.1 + d * 3.7, seed + 1) * 0.07) : 0);
    const p = reach(d, slide);
    this.pos.push(p.x, crest, p.z);
    const crown = Math.max(0, out - cap - 0.24) * smoothstep(top - 0.25, top, y);
    if (!this.flank) this.plain[k - this.first] = d;
    this.cuts.push(sign * (s - slide) + d - (this.plain[k - this.first] ?? d) + h * 0.17 + chipped, this.at.wet, Math.min(2, (k - this.first - 1) * 0.75 + 0.12));
    const climb = crest - this.wasHigh;
    this.run = k === this.first ? 0 : this.run + (laid ? climb : Math.hypot(d - this.wasOut, climb));
    this.wasOut = d;
    this.wasHigh = crest;
    this.beds.push(crest + crown - floor + this.at.bedding, this.run);
    this.shade.push(light, marks * this.fade(h), tint);
    this.weave(k);
  }

  crumble(r: number) {
    const { pos, crumbs, at: { s } } = this, k = pos.length;
    crumbs.push(s, pos[k - 3], pos[k - 2] + r * 0.2, pos[k - 1], r);
  }

  again(weld = false) {
    if (weld) this.welds.push(this.pos.length / 3);
    repeatLast(this.pos, 3);
    repeatLast(this.cuts, 3);
    repeatLast(this.beds, 2);
    repeatLast(this.shade, 3);
    this.weave(this.pos.length / 3 - 1);
  }

  end() {
    const { first, beds } = this;
    const sill = (first + 8) * 2, shift = beds[sill] - beds[sill + 1];
    for (let k = first; k < this.pos.length / 3; k++) beds[k * 2 + 1] += shift;
    this.previous = first;
  }

  pack() {
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(this.pos, 3));
    geo.setAttribute('bed', new THREE.Float32BufferAttribute(this.beds, 2));
    geo.setAttribute('cutFace', new THREE.Float32BufferAttribute(this.cuts, 3));
    geo.setAttribute('profile', new THREE.Float32BufferAttribute(this.shade, 3));
    geo.setIndex(this.faces);
    geo.computeVertexNormals();
    this.weld(geo.attributes.normal);
    this.blend(geo.attributes.normal);
    return pack(geo);
  }

  private weld(normal: THREE.BufferAttribute | THREE.InterleavedBufferAttribute) {
    const { welds } = this;
    const sum = new THREE.Vector3(), one = new THREE.Vector3();
    for (let i = 0; i < welds.length;) {
      const from = welds[i] - 1;
      let to = welds[i];
      while (welds[++i] === to + 1) to++;
      sum.set(0, 0, 0);
      for (let k = from; k <= to; k++) sum.add(one.fromBufferAttribute(normal, k));
      sum.normalize();
      for (let k = from; k <= to; k++) normal.setXYZ(k, sum.x, sum.y, sum.z);
    }
  }

  private blend(normal: THREE.BufferAttribute | THREE.InterleavedBufferAttribute) {
    const { pos, splits } = this;
    const mine = new THREE.Vector3(), other = new THREE.Vector3();
    // A vertical seam can have several vertices at the same height.
    // Index the row by elevation and compare both horizontal coordinates exactly.
    const twins = new Map<number, number[]>();
    for (const [from, to] of splits) {
      twins.clear();
      for (let k = from; k < to; k++) {
        if (mine.fromBufferAttribute(normal, k).lengthSq() <= 0.5) continue;
        const y = pos[k * 3 + 1];
        const row = twins.get(y);
        if (row) row.push(k);
        else twins.set(y, [k]);
      }
      for (let k = to; k < Math.min(to + 2 * (to - from), pos.length / 3); k++) {
        const row = twins.get(pos[k * 3 + 1]);
        const twin = row?.findLast(i => pos[i * 3] === pos[k * 3] && pos[i * 3 + 2] === pos[k * 3 + 2]);
        if (twin === undefined || mine.fromBufferAttribute(normal, k).dot(other.fromBufferAttribute(normal, twin)) < 0.8) continue;
        mine.add(other).normalize();
        normal.setXYZ(k, mine.x, mine.y, mine.z);
        normal.setXYZ(twin, mine.x, mine.y, mine.z);
      }
    }
  }

  private weave(k: number) {
    const { pos, first, previous } = this;
    if (k === first || previous < 0) return;
    const j = previous + k - first;
    const still = (i: number) => pos[i * 3 + 1] === pos[i * 3 - 2] && pos[i * 3] === pos[i * 3 - 3];
    if (still(k) && still(j)) return;
    if (this.at.sign === 1) this.faces.push(j - 1, j, k, j - 1, k, k - 1);
    else this.faces.push(j - 1, k, j, j - 1, k - 1, k);
  }
}

function foot(shell: Shell, { s, sign, sample, cut }: Section) {
  const fell = slump(s, sign);
  const apron = apronAt(s, sign);
  const spread = 0.42 + 0.26 * noise1(s * 0.9, sign + 59) + 0.05 * noise1(s * 3.1, sign + 61);
  shell.put(apron - spread, sample(apron - spread + cut) - 0.03, 0.85, 0);
  for (let j = 0; j <= 6; j++) {
    const v = j / 6;
    const d = lerp(apron, TOE, v);
    shell.put(d, sample(d + cut) + heap(v, s, sign, fell) + 0.015 * (1 - v), 0.85 - 0.03 * v, 0.95, 0.008 + 0.05 * v);
  }
}

function layers(course: Course, field: Heightfield, start: number, sign: number) {
  let lowest = Infinity, highest = 0;
  for (let s = start; s <= start + REACH; s += 0.5) {
    const level = (out: number) => {
      const { x, z } = course.beside(s, sign * out);
      return field.height(x, z);
    };
    const floor = level(half(s) - 1);
    const { top } = brink(s, sign, floor, level(verge(s, sign) + 2.2));
    lowest = Math.min(lowest, lie(s, sign));
    highest = Math.max(highest, lie(s, sign) + 0.4 + Math.max(1.04, top - floor));
  }
  const tiers: Tier[] = [];
  for (let k = layerAt(lowest); k <= layerAt(highest); k++) {
    const thick = SEAMS[k + 1] - SEAMS[k];
    for (const share of thick > 0.5 ? [0, 0.3, 0.72, 1] : thick > 0.26 ? [0, 0.55, 1] : [0, 1]) tiers.push([k, share]);
  }
  return tiers;
}

function rows({ s, sign, bedding }: Section, tiers: Tier[], start: number, rise: number) {
  const lowest = Math.max(0, layerAt(start + bedding - 0.4));
  const highest = layerAt(start + rise + bedding + 0.4);
  const seam = (edge: number) => {
    const thin = Math.min(SEAMS[edge] - (SEAMS[edge - 1] ?? -9), (SEAMS[edge + 1] ?? 99) - SEAMS[edge]);
    return SEAMS[edge] - bedding + (noise1(s * 1.7, edge + 71) * 0.14 + noise1(s / 3.7, edge + 83) * 0.3) * Math.min(0.4, thin);
  };
  return tiers.map(([k, share]) => {
    const layer = clamp(k, lowest, highest);
    const t = k < layer ? 0 : k > layer ? 1 : share;
    const plain = lerp(seam(layer) + 0.015, seam(layer + 1) - 0.015, t);
    return { layer, t, h: clamp(plain + layered(s + sign * 90, plain), start, start + rise) };
  });
}

function headroom({ sample, cut, foot }: Section, start: number) {
  const bounds: number[] = [];
  for (let i = 0, over = -Infinity; i <= 30; i++) {
    for (const along of [-0.6, 0, 0.6]) over = Math.max(over, sample(i * 0.1 - 1.1 + cut, along));
    bounds.push(over);
  }
  return (h: number) => {
    const free = foot + h - 0.18 * smoothstep(0, 0.6, h - start);
    const limit = bounds.findIndex((y) => y > free);
    if (limit < 0) return 2;
    return limit === 0 ? -1.2 : limit * 0.1 - 1.26 + 0.1 * (free - bounds[limit - 1]) / (bounds[limit] - bounds[limit - 1]);
  };
}

function figure({ s, sign, foot, edge: { top } }: Section) {
  const panels = PANELS[sign < 0 ? 0 : 1];
  const place = panels.findIndex((panel) => panel.from > s) - 1;
  const panel = panels[Math.max(0, place)];
  const past = s - panel.from;
  const inside = Math.min(past, (panels[place + 1]?.from ?? Infinity) - s);
  const grip = smoothstep(0, 2.2, inside);
  const wander = 0.5 * noise1(s / 2.3, sign + 881) + 0.2 * noise1(s / 0.8, sign + 883);
  const ledge = panel.deep * grip * smoothstep(-0.1, 0.35, noise1(s / 2.9, sign + 887));
  const blunt = 0.12 + 0.3 * Math.abs(noise1(s / 1.7, sign + 907));
  const size = Math.min(1.7, (top - foot - 0.98) / 2.4);
  const lean = noise1(s / 14, sign + 801) * 0.3 * size;
  const belly = noise1(s / 8, sign + 807) * 0.36 * size;
  return (h: number, u: number, active: number) => {
    const scoop = patch(s * 0.72 + h * 0.55 + sign * 40, h * 2 - s * 0.31, 0.83) + patch(s * 1.1 - h * 0.8, h * 2.6 + s * 0.42, 0.57) - 1;
    const taper = clamp(panel.turn > 0 ? 1.15 - h / panel.high : h / panel.high, 0, 1);
    return lean * u + belly * Math.sin(Math.PI * u ** 0.8) + noise1(s / 5.5 - h * 0.12, sign + 211) * 0.1 * size * u + Math.abs(scoop) * active * 0.16
      + grip * size * smoothstep(panel.low - 0.3, panel.low + 0.5, h + wander) * smoothstep(panel.high + 0.9, panel.high - 0.1, h + wander) * (panel.out * taper + panel.turn * past + panel.lean * u)
      + (panel.bench ? ledge * smoothstep(0, blunt, h + wander * 0.5 - panel.bench - past * panel.turn * 0.7) * smoothstep(panel.bench + 3.2, panel.bench + 0.4, h) : 0);
  };
}

function strata({ s, sign, made }: Section) {
  const bedded = 0.12 + 0.88 * smoothstep(-0.25, 0.35, noise1(s / 23, sign + 653));
  return (layer: number, t: number, u: number, active: number) => {
    const hard = HARD[layer];
    const lasting = Math.min(1, bedded * 0.35 + active) * bedded * (1 - 0.6 * made.machine) * smoothstep(0.05, 0.4, noise1(s / 3.1, sign + 480 + layer * 3) + noise1(s * 1.1, sign + 540 + layer * 3) * 0.3) * smoothstep(0, 0.1, u);
    return {
      ledge: lasting * ((0.5 - hard) * 0.15 + (hard < 0.5 ? 0.07 * t * (1 - t) + 0.045 * t : 0.05 * t ** 4 + 0.09 * (1 - t) * Math.max(0, noise1(s * 1.7, sign + 640 + layer) + noise1(s * 0.43, sign + 660 + layer) * 0.6))),
      roof: hard < 0.5 ? lasting * (0.08 + 0.3 * t ** 5) : 0,
    };
  };
}

function glaze({ s, sign, wet: moisture, edge: { nick } }: Section) {
  const veins = veining(s, sign), shear = shearing(s, sign);
  const wet = smoothstep(0, 0.3, moisture);
  const thaw = thawing(s, sign), fell = slump(s, sign);
  const freeze = smoothstep(55, 16, Math.abs(s - PILLAR.s)) * (sign > 0 ? 1 : 0.47);
  return (h: number, u: number, active: number) => {
    const bumpy = noise1(s * 0.54 + h * 0.4, sign + 12) * (0.02 + active * 0.06);
    const water = smoothstep(0.62, 1, thaw + bumpy + nick) * wet * (0.3 - u * 0.26);
    const lens = 0.76 + veins * 0.57 + 0.38 * Math.sin(u * 11 + shear * 3 + veins * 1.38) + bumpy;
    return lerp(-water * (1 - fell), -lens, freeze);
  };
}

function face(shell: Shell, at: Section, tiers: Tier[], steep: number) {
  const { s, sign, sample, cut, gash, fresh, edge: { top, broken } } = at;
  const fell = slump(s, sign);
  const start = Math.min(top - at.foot - 0.44, Math.max(0.5, sample(TOE + cut) + heap(1, s, sign, fell) - at.foot + 0.1));
  const rise = Math.max(0.1, top - at.foot - 0.34 - start);
  const shelf = top - at.foot - 0.02 - (gash ? gash.tall : 0);
  const room = headroom(at, start), form = figure(at), bed = strata(at), wet = glaze(at);
  let rim = 0, level = NaN;
  for (const { h, layer, t } of rows(at, tiers, start, rise)) {
    if (h === level) {
      shell.again(h === start);
      continue;
    }
    level = h;
    const u = (h - start) / rise;
    const active = smoothstep(0.52, 0.7, patch(s + sign * 90, h * 1.6, 7)) * steep;
    const { ledge, roof } = bed(layer, t, u, active);
    const scar = fell * (0.62 * smoothstep(0.16, 0.42, u) + noise1(s * 1.1 + h * 1.4, sign + 77) * 0.12);
    const missing = gash && h > shelf ? gash : null;
    const torn = missing ? missing.back + noise1(s * 2.3 + h * 1.9, sign + 91) * 0.05 * Math.sign(missing.back) - missing.tip * (h - shelf) / missing.tall : 0;
    const shape = -0.18 + u * (0.4 + broken * 0.3) + form(h, u, active) + ledge * smoothstep(1, 0.88, u) * (missing ? 0.3 : 1) + scar + torn + fresh * 0.3 * smoothstep(0.5, 0.95, u);
    rim = Math.max(TOE + 0.02 - 0.6 * smoothstep(0.3, 2, h - start), Math.min(room(h), Math.max(shape, TOE - 0.4 * setback(s, sign) * u)));
    const light = (0.62 + u * 0.34 - Math.max(0, scar) * 0.16 - broken * 0.1) * (1 - roof) * (0.91 + 0.09 * HARD[layer]);
    shell.put(rim, at.foot + h, light, missing ? 0.1 : (0.12 + 0.75 * active * (1 - 0.5 * at.made.wind) + 0.3 * at.made.machine) * lerp(0.2, 1, steep), 0.05, wet(h, u, active), true);
  }
  return rim;
}

function crest(shell: Shell, { s, sign, sample, cap, gash, fresh, edge: { top, drift, mask, worn } }: Section, rim: number) {
  const laid = mask < 1 ? 0.1 : 0;
  const flake = noise1(s * 1.2, sign + 56);
  const crumb = noise1(s * 2.3, sign + 733) * 0.07 + noise1(s * 3.7, sign + 739) * 0.03;
  const lip = fresh * (0.24 + drift * 0.26 + flake * 0.04 + crumb);
  const crown = top - noise1(s * 1.1, sign + 23) * 0.04 + fresh * (0.09 - 0.7 * Math.abs(crumb)) + (gash ? noise1(s * 3.7, sign + 29) * 0.05 : 0);
  const soft = lerp(0.1, 1, fresh);
  const whole = top + (gash ? gash.drop : 0) + worn * 0.9 + noise1(s / 1.7, sign + 967) * 0.16 * mask;
  const width = noise1(s * 0.21, sign + 701) * 0.4 + noise1(s * 0.83, sign + 709) * 0.16;
  const room = sign < 0 && s > 2433.5 && s < 2437.5 ? 7.3 - (s - 2433.56) * 0.36 - verge(s, sign) - 0.16 - 0.3 * smoothstep(-0.5, 0.7, noise1(s * 1.3, 887)) : Infinity;
  const back = Math.min(room, Math.max(rim + 0.42, 1.1 + cap * 0.5 + width));
  const mound = (patch(s, sign * 60, 2.3) - 0.5) * 0.3 + (patch(s, sign * 80, 0.8) - 0.5) * 0.12;
  const lump = (out: number) => ((patch(s, out + sign * 40, 1.4) - 0.5) * 0.5 + (patch(s, out - sign * 40, 0.6) - 0.5) * 0.2) * mask;
  const end = room < Infinity ? back + 0.04 : Math.max(back + 0.9, 3 + width * 1.7);
  shell.put(rim + 0.03 * fresh, top - 0.31, 0.86 - fresh * 0.42, 0.6, laid);
  shell.put(rim - lip * 0.62 + crumb * 0.5 * fresh, top - 0.2 + flake * 0.03 + crumb * 0.6, 0.88 - fresh * 0.2, 0.6, laid);
  shell.put(rim - lip, crown - 0.13 * soft, 0.98, 0.42, laid);
  shell.again(mask < 1);
  shell.put(rim - lip + 0.07 * soft, crown - 0.035 * soft, 1, 0.36, laid);
  shell.put(rim - lip + 0.24, crown + 0.012, 1, 0.3, laid);
  const loose = noise1(s * 7.3, sign + 953);
  if (mask > 0.8 && loose > 0.35 - 0.6 * smoothstep(-0.2, 0.4, noise1(s / 3.3, sign + 947))) shell.crumble(0.025 + 0.13 * Math.abs(noise1(s * 5.9, sign + 959)) ** 1.8);
  shell.put(lerp(rim - lip + 0.24, back, 0.5), lerp(crown, whole, 0.6) + lump(back * 0.5), 1, 0.3, 0.16);
  shell.put(back, whole + 0.02 + mound + lump(back), 1, 0.3, 0.2);
  shell.put(lerp(back, end, 0.35), whole - 0.05 + mound * 0.6 + lump(end * 0.5), 1, 0.3, 0.32);
  shell.put(lerp(back, end, 0.7), whole - 0.2, 0.99, 0.2, 0.3);
  shell.put(end, sample(end) - 0.25, 1, 0);
}

const STONE = [[4.75, 0.55], [7.6, 0.55], [7.97, 1.195], [10.4, 5.16]];
const LIP = [[0.05, -0.5, 0.3], [0, 0.7, 0.8], [0.05, 1, 1], [0.17, 0.9, 1], [0.45, 0.55, 0.98], [0.8, 0.2, 0.96], [1.15, -0.12, 0.95]];

function collar(shell: Shell, field: Heightfield, hand: number, end: number) {
  const { mouth, end: far, length } = PORTALS;
  const run = Math.hypot(far.x - mouth.x, far.z - mouth.z);
  const ux = (far.x - mouth.x) / run, uz = (far.z - mouth.z) / run;
  const { pos, beds, cuts, shade, faces } = shell;
  const seed = 881 + hand * 3 + end * 7;
  const whole = hand < 0 && !end ? 4.4 : 8.24;
  let gone = 0;
  for (let i = 1; i < STONE.length; i++) {
    const [ax, az] = STONE[i - 1], [bx, bz] = STONE[i];
    const side = Math.hypot(bx - ax, bz - az);
    const across = (j: number) => {
      const [px, pz] = STONE[j - 1], [qx, qz] = STONE[j], span = Math.hypot(qx - px, qz - pz);
      return [-(qz - pz) / span, (qx - px) / span];
    };
    const before = across(Math.max(1, i - 1)), own = across(i), after = across(Math.min(STONE.length - 1, i + 1));
    const steps = Math.ceil(side / 0.16);
    for (let k = i === 1 ? 0 : 1; k <= steps; k++) {
      const at = gone + side * k / steps;
      if (at > whole) return;
      const u = k / steps, bent = 0.5 * Math.abs(2 * u - 1) ** 2, next = u < 0.5 ? before : after;
      const tx = lerp(own[0], next[0], bent), tz = lerp(own[1], next[1], bent), unit = Math.hypot(tx, tz);
      const nx = tx / unit, nz = tz / unit;
      const gap = 0.44 + 0.34 * smoothstep(-0.5, 0.8, noise1(at * 0.9, seed) + 0.3 * noise1(at * 4.1, seed + 1));
      const shown = smoothstep(0, 2.2, at) * smoothstep(whole, whole - 1.6, at);
      const tall = (0.08 + 0.15 * smoothstep(-0.6, 0.7, noise1(at * 0.55, seed + 2)) + 0.05 * noise1(at * 3.3, seed + 3) + 0.035 * noise1(at * 8.3, seed + 6)) * shown;
      const first = pos.length / 3;
      const wide = 1.25 + 0.5 * noise1(at * 0.7, seed + 4);
      for (const [out, high, light] of LIP) {
        const reach = gap + out * wide + 0.03 * noise1(at * 2.7 + out * 5, seed + 5);
        const x = lerp(ax, bx, k / steps) + nx * reach, z = lerp(az, bz, k / steps) + nz * reach;
        const along = end ? length + z : -z;
        const px = mouth.x + ux * along - uz * hand * x, pz = mouth.z + uz * along + ux * hand * x;
        pos.push(px, field.height(px, pz) + tall * high - (0.12 + 0.5 * out) * (1 - shown), pz);
        beds.push(at, out * 1.4);
        cuts.push(at, 1, 2);
        shade.push(light, 0.14, light < 0.5 ? -0.75 : end ? 0.45 * smoothstep(-664, -656, pz) : 0);
      }
      if (first > 0 && (k || i > 1)) {
        for (let j = 1; j < LIP.length; j++) {
          const c = first + j, d = c - LIP.length;
          if ((hand > 0) === !end) faces.push(d - 1, d, c, d - 1, c, c - 1);
          else faces.push(d - 1, c, d, d - 1, c - 1, c);
        }
      }
    }
    gone += side;
  }
}

function outer(course: Course, s: number, sign: number) {
  const paintAt = s + noise1(s / 39, sign + 90) * 4.6 + noise1(s / 66, sign + 17) * 2.4
    + 8.7 * smoothstep(3205, 3240, s) * smoothstep(3300, 3260, s);
  const stake = Math.round(paintAt / 12) * 12;
  const turn = (course.heading(stake - 13) - course.heading(stake + 13)) * sign;
  return turn > (stake >= 3060 && stake < 3400 ? 0.075 : 0.27) && noise1(stake / 12, sign + 4) > -0.71;
}

function bay(course: Course, field: Heightfield, from: number): Bay {
  const drifts: Bay['drifts'] = [];
  const stakes: Bay['stakes'] = [];
  const shell = new Shell();
  for (const sign of [-1, 1]) {
    let crested = NaN, steep = 1;
    let tiers: Tier[] = [];
    for (const { s, joint, flank, ran } of joints(from, sign)) {
      if ((s - from) % REACH === 0 && (joint || s === from)) tiers = layers(course, field, s, sign);
      const open = wall(s, sign) * (1 - opening(s, sign)) < 0.38;
      if (joint || s === from || open) shell.cutOff();
      if (open) continue;
      const at = section(course, field, s, sign);
      if (at.edge.mask < 0.9 && at.sample(2.2) - at.floor > 6) {
        shell.cutOff();
        continue;
      }
      const { top, mask } = at.edge;
      if (!joint && s !== from) {
        if (s % 4 === 0 && mask > 0.7 && (s < 2350 || s > 2516)) {
          const { x, z } = at.reach(0.42 + at.cap);
          drifts.push(x, top, z, s > 3250 && s < 3500 ? 1.5 : 1);
        }
        if (mask === 1) stakes.push([s, sign, verge(s, sign), top, outer(course, s, sign)]);
      }
      const slope = Math.abs(top - crested) / Math.max(0.05, ran);
      if (!joint) steep = slope > 1.2 && !at.gash ? smoothstep(2.6, 1.2, slope) : 1;
      crested = top;
      shell.begin(at, flank);
      foot(shell, at);
      crest(shell, at, face(shell, at, tiers, steep));
      shell.end();
    }
    if (from === 2400) for (const end of [0, 1]) collar(shell, field, sign, end);
  }
  return { from, geometry: shell.faces.length ? shell.pack() : null, drifts, crumbs: shell.crumbs, stakes };
}

export const bays = (course: Course, field: Heightfield) => Array.from({ length: 12 }, (_, i) => bay(course, field, 1980 + i * SPAN));

export function banks(site: Site, group: THREE.Group, map: THREE.Texture, cuts: Bay[]) {
  thawMask(site);
  const debris = spill(site, group, cuts);
  furrows(site, group, map, [[2316, -1.2], [2331, -2.4], [2346, -3.1], [2355, -4.2]], line.points.slice(2));
  furrows(site, group, map, [[3174, -0.3], [3188, 1.4], [3207, 2.3], [3227, 1.85], [3238, 2], [3252, 1.6], [3264, -0.5]]);
  const material = new THREE.MeshStandardNodeMaterial({ roughness: 0.82 });
  const profile = attribute('profile', 'vec3');
  const section = attribute('cutFace', 'vec3');
  const face = section;
  const level = attribute('bed', 'vec2').x;
  const skin = tsl.vec2(face.x, attribute('bed', 'vec2').y);
  const warp = texture(site.terrain.maps.noise, skin.mul(tsl.vec2(0.041, 0.076)).add(0.27));
  const crumbs = texture(site.terrain.snow, skin.mul(0.67)).depth(CHOP);
  material.maskNode = tsl.smoothstep(-0.4, 1.7, section.z.add(crumbs.b.sub(0.48).mul(1.6))).greaterThan(dither(site.terrain.env.frame));
  const melted = section.y.add(warp.r.sub(0.5).mul(0.9)).add(crumbs.b.sub(0.48).mul(0.5)).greaterThan(0);
  const spot = skin.div(PATCH);
  const formAt = (p: N) => texture(site.terrain.tracks.relief, p).depth(melted.select(WALL + 1, WALL)) as N;
  const form = formAt(spot).toVar();
  const scour = tsl.smoothstep(0.75, 0.3, warp.b.add(form.b.sub(0.5).mul(0.9)));
  const broken = profile.y.mul(0.61).add(0.42);
  const stains = texture(site.terrain.tracks.relief, spot).depth(WALL + 2);
  const tone = melted.select(stains.g, stains.r).sub(0.5).mul(2).mul(profile.y.mul(0.35).add(0.65));
  const dirt = tone.max(0);
  const lip = tone.min(0).negate();
  const n = normalWorldGeometry;
  const side = normalize(cross(n, vec3(0.001, 1, 0)));
  const up = cross(side, n);
  const sun = site.terrain.env.sunDir;
  const incidence = tsl.dot(n, sun);
  const along = tsl.vec2(tsl.dot(side, sun), tsl.dot(up, sun));
  const px = tsl.length(tsl.positionWorld.sub(tsl.cameraPosition)).mul(site.terrain.pixel);
  const reach = tsl.smoothstep(0.19, 0.035, px);
  const relief = form.rg.sub(0.5).mul(-2 * STEEP).mul(profile.y.mul(0.92).add(0.25).min(1));
  const eased = relief.div(tsl.length(relief).mul(0.3).add(1));
  const bump = side.mul(eased.x).add(up.mul(eased.y));
  const bent = normalize(n.add(bump));
  material.normalNode = transformNormalToView(bent);
  const brighter = normalize(vec3(sun.x, tsl.length(sun.xz).mul(0.7), sun.z));
  const lean = tsl.dot(bent.sub(n), brighter).clamp(-0.45, 0.45).mul(1.5).add(1);
  const shadow = CAST.map(([d, blur]) => tsl.smoothstep(0, px.mul(0.3).add(blur), formAt(spot.add(along.mul(d / PATCH))).b.sub(form.b).mul(TALL).sub(incidence.max(0.04).mul(d)))).reduce((a, b) => tsl.max(a, b));
  const pit = tsl.smoothstep(0.5, 0.24, form.b);
  const notch = shadow.mul(0.86);
  const open = notch.mul(reach.mul(0.6).add(0.4)).mul(broken.add(0.6).min(1)).clamp(0, 0.8).oneMinus().mul(profile.z.clamp(0, 1).oneMinus());
  const faced = incidence.max(0);
  const winter = level.add(warp.r.mul(0.5)).mul(4.3);
  const dust = tsl.smoothstep(0.1, 1, tsl.sin(winter).mul(tsl.sin(winter.mul(0.37).add(1.3)))).mul(warp.b.add(0.35)).mul(faced.mul(0.44).add(0.15)).mul(tsl.smoothstep(0.38, 0.62, warp.g).mul(1.4));
  const grime = tsl.smoothstep(1, 1.7, section.z).mul(tsl.smoothstep(2, 1.75, section.z)).mul(tsl.smoothstep(0.35, 0.6, warp.b)).mul(0.3);
  const crease = tsl.max(dirt.mul(faced.mul(1.1).add(0.8)).min(0.42).add(dust).add(grime), tsl.smoothstep(0.2, 1.1, tsl.length(relief)).mul(0.3));
  const snow = mix(SNOW.old, SNOW.fresh, tsl.smoothstep(0.1, 2, section.z)).mul(mix(vec3(1), vec3(0.93, 0.98, 1), pit)).mul(mix(vec3(0.78, 0.84, 0.88), vec3(1), profile.x)).mul(vec3(1, 0.93, 0.86).mul(crease).oneMinus().mul(0.96)).mul(lip.mul(0.3).add(1));
  const ice = profile.z.negate().clamp(0, 1);
  const glazed = ice.mul(tsl.smoothstep(0.2, 0.75, warp.g.mul(0.55).add(form.b.mul(0.45))));
  const surface = mix(snow, vec3(0.64, 0.73, 0.78).mul(warp.r.mul(0.24).add(0.86)), glazed.mul(0.8));
  material.colorNode = surface;
  const rim = tsl.smoothstep(0.84, 0.99, profile.x).mul(tsl.smoothstep(0.16, 0.42, profile.y)).mul(scour.mul(0.52).add(0.48)).mul(warp.b.mul(0.8).add(0.5));
  material.emissiveNode = site.terrain.throughSnow(rim);
  const roughness = ice.mul(-0.55).add(0.82);
  material.roughnessNode = roughness;
  const at = tsl.positionWorld.xz.add(HALF).div(GRID);
  const sky = texture(site.terrain.ground, at).depth(1).level(0).r;
  const beside = texture(site.terrain.ground, at).depth(1).level(3).r;
  const floor = rebound(sky.div(beside.max(0.1)).min(1), tsl.float(0.9));
  material.aoNode = mix(floor, rebound(profile.x.mul(0.43).add(0.57).mul(pit.mul(0.3).oneMinus()), tsl.float(0.9)), tsl.smoothstep(0.3, 2, section.z)).mul(lean);
  const scatter = () => new SnowLight(site.terrain.env.sunColor, open, undefined, ice, transformNormalToView(normalize(n.add(bump.mul(0.8)))), transformNormalToView(n));
  (material as N).setupLightingModel = scatter;
  site.terrain.shade(material);
  const glacier = material.clone();
  const strata = texture(map, tsl.vec2(face.x.mul(0.064), level.mul(0.119)));
  const fault = texture(map, tsl.vec2(level.mul(0.064), face.x.mul(0.049).add(level.mul(0.071))));
  const bubbles = tsl.smoothstep(0.64, 0.83, strata.r.add(fault.r.sub(0.5)).add(strata.b.mul(0.21)));
  const cracks = tsl.smoothstep(0.13, 0.49, fault.b).mul(0.67);
  const milk = cracks.add(bubbles).min(1).mul(tsl.smoothstep(0.21, 0.96, profile.z.negate()));
  glacier.colorNode = mix(surface, vec3(0.78, 0.93, 0.99), milk);
  glacier.roughnessNode = roughness.add(milk.mul(0.39));
  (glacier as N).setupLightingModel = scatter;
  site.terrain.shade(glacier);
  const sections: THREE.Mesh[] = [];
  for (let s = 3290; s < 3504; s += 3) {
    const side = noise1(s / 9, 47) > 0 ? 1 : -1;
    const p = site.beside(s, side * (half(s) - 1.35 + noise1(s, 46)));
    site.terrain.driftSources.push(p.x, site.field.height(p.x, p.z), p.z, 2);
  }
  const posts = markers(site, group, map);
  for (const { from, geometry, drifts, stakes } of cuts) {
    site.terrain.driftSources.push(...drifts);
    for (const stake of stakes) posts(...stake);
    if (!geometry) continue;
    const part = new THREE.Mesh(unpack(geometry), PILLAR.s >= from && PILLAR.s < from + 210 ? glacier : material);
    part.receiveShadow = true;
    group.add(part);
    sections.push(part);
  }
  return (x: number, z: number) => {
    for (const show of debris) show(x, z);
    for (const part of sections) {
      const b = part.geometry.boundingSphere!;
      part.visible = (x - b.center.x) ** 2 + (z - b.center.z) ** 2 < (b.radius + 230) ** 2;
    }
  };
}
