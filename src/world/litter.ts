import * as THREE from 'three/webgpu';
import { dither, rebound, SNOW, tsl, type N } from '../core/tsl';
import type { Tier } from '../engine/quality';
import type { Environment } from './env';
import { GRID, HALF, type Heightfield } from './heightfield';
import { loadModels } from './models';
import { reachOf, Scatter, type ScatterView } from './scatter';
import { SnowLight } from './snowlight';
import { meadow, shelves, spring } from './thaw';
import { CRUST, type Terrain } from './terrain';
import type { Assets } from './world';

const {
  attribute, cameraPosition, cos, cross, dot, float, Fn, length, max, min, mix, normalize, positionGeometry, positionWorld, pow, select, sin,
  smoothstep, sqrt, step, texture, transformNormalToView, uniform, uv, varying, vec2, vec3, vec4, normalGeometry, vertexColor,
} = tsl;

const PLANTS = ['shrub_alder', 'shrub_willow', 'shrub_sparse', 'tuft_tall', 'tuft_flat', 'tuft_thin', 'branch'];
const HEAPS = ['berm_a', 'berm_b', 'berm_c', 'strewn_a', 'strewn_b', 'strewn_c'];
export const CLODS = ['clod_a', 'clod_b', 'clod_c', 'rolled'];
export const KINDS = [...PLANTS, ...HEAPS, ...CLODS, 'melt', 'stone'];
const BRANCH = PLANTS.indexOf('branch');
const GRASS = PLANTS.indexOf('tuft_tall');
const BARK = [vec3(0.07, 0.05, 0.037), vec3(0.14, 0.07, 0.036), vec3(0.085, 0.066, 0.052)];
const STRAW = vec3(0.4, 0.29, 0.14);
const THATCH = vec3(0.56, 0.42, 0.22);
const SOIL = vec3(0.25, 0.178, 0.118);
export const CHOP = 3;
const FADE = 0.2;
const DISH = 0.55;
const EDGE = 0.12;
const ROCK = 89;

interface Maps {
  snow: THREE.DataArrayTexture;
  noise: THREE.Texture;
}

interface Layer {
  kinds: string[];
  ranges: [number, number, number];
  caps: [number, number, number];
  shift: (size: number) => number;
  wanted: (size: number) => boolean;
  dress: THREE.Material;
}

export async function loadLitter(assets: Assets) {
  const [models, data] = await Promise.all([loadModels(assets, 'models/litter.glb'), assets.buffer('data/litter.bin')]);
  return { models, data: new DataView(data) };
}

// The terrain under a clump is a B-spline. Its height is a convex
// combination of a 4 by 4 patch of height samples. Bound all the patches
// its vertices can touch, including those on the far side of a cut bank.
function groundReach(field: Heightfield, place: Float32Array, extra: Float32Array, kinds: string[], shapes: THREE.BufferGeometry[][]) {
  const radius = shapes.map(reachOf);
  const altitude = new Float32Array(place.length / 4);
  const reach = new Float32Array(altitude.length);
  const { heights, size, half } = field;
  for (let i = 0; i < reach.length; i++) {
    const k = i * 4;
    const scale = extra[k];
    const plants = kinds === PLANTS;
    const limit = scale * (plants ? 1.55 : kinds[0] === 'melt' ? 1.5 : 1);
    const radius3D = radius[extra[k + 2]] * limit;
    const foot = plants && extra[k + 2] !== BRANCH ? 0 : radius3D;
    const x = place[k] + half - 0.5, z = place[k + 2] + half - 0.5;
    const x0 = Math.max(Math.floor(x - foot) - 1, 0), x1 = Math.min(Math.floor(x + foot) + 2, size - 1);
    const z0 = Math.max(Math.floor(z - foot) - 1, 0), z1 = Math.min(Math.floor(z + foot) + 2, size - 1);
    let low = Infinity, high = -Infinity;
    for (let row = z0; row <= z1; row++) {
      for (let j = row * size + x0, end = row * size + x1; j <= end; j++) {
        low = Math.min(low, heights[j]);
        high = Math.max(high, heights[j]);
      }
    }
    altitude[i] = (low + high) * 0.5;
    // Include swell, the sinking and sway of stems, and billboard width.
    // The melt cap's last offset is radial and preserves its view direction.
    reach[i] = radius3D + (high - low) * 0.5 + (plants ? 1 + 0.42 * scale : 0.4);
  }
  return { altitude, reach };
}

export class Litter {
  readonly group = new THREE.Group();
  readonly chunk: THREE.BufferGeometry;
  readonly snow: THREE.Texture;
  private readonly fields: Scatter[];

  constructor({ models, data }: Awaited<ReturnType<typeof loadLitter>>, private readonly maps: Maps, private readonly env: Environment, private readonly terrain: Terrain, tier: Tier) {
    this.chunk = models.get('clod_c_lod1')!.geometry;
    this.snow = maps.snow;
    const share = tier.name === 'medium' ? 0.5 : 1;
    const reach = tier.tree[2] / 240;
    const all = () => true;
    const band = uniform(new THREE.Vector2()).onObjectUpdate(({ object }: N) => object.userData.band);
    const heaped = this.heaped(band);
    const melt = this.melt(band);
    const plants: Layer = { kinds: PLANTS, ranges: [13, 42, 170], caps: [120, 700, 4000], shift: (s) => limit((s - 0.7) * 34, -6, 20), wanted: all, dress: this.stems(band) };
    const rest: Layer[] = [
      { kinds: HEAPS, ranges: [9, 30, 300], caps: [40, 300, 2500], shift: (s) => limit((s - 0.7) * 30, -6, 20), wanted: all, dress: heaped },
      { kinds: CLODS, ranges: [7, 19, 70], caps: [60, 300, 2000], shift: (s) => limit((s - 0.1) * 110, -5, 40), wanted: all, dress: heaped },
      { kinds: ['stone'], ranges: [7, 22, 90], caps: [80, 300, 1200], shift: (s) => limit((s - 0.1) * 110, -5, 30), wanted: all, dress: this.heaped(band, true) },
      { kinds: ['melt'], ranges: [22, 70, 210], caps: [100, 400, 3000], shift: (s) => limit((s - 0.9) * 20, -8, 30), wanted: (s) => s > DISH, dress: melt },
      { kinds: ['melt'], ranges: [11, 24, 40], caps: [100, 400, 3000], shift: () => 0, wanted: (s) => s <= DISH, dress: melt },
    ];
    this.fields = (tier.name === 'low' ? [plants] : [plants, ...rest]).map((layer) => this.scatter(layer, models, data, share, reach));
    const margin = meadow(terrain);
    if (margin) this.fields.push(margin, this.remains(spring.get(terrain)!.remains));
    for (const field of this.fields) this.group.add(field.group);
  }

  private scatter({ kinds, ranges, caps, shift, wanted, dress }: Layer, models: Map<string, THREE.Mesh>, data: DataView, share: number, reach: number) {
    const melts = kinds[0] === 'melt';
    const covered = snowed(this.terrain);
    const snowy = (o: number) => {
      if (kinds === PLANTS || kinds[0] === 'stone') return true;
      return covered(data.getUint16(o, true) / 16 - HALF, data.getUint16(o + 2, true) / 16 - HALF, melts ? sizeOf(data, o) + 1 : 0);
    };
    const rows: number[] = [];
    const wells = melts && !wanted(DISH * 2);
    for (let o = 0; o < data.byteLength; o += 8) {
      if (kinds.includes(KINDS[data.getUint8(o + 4)]) && wanted(sizeOf(data, o)) && chance(o) < share && snowy(o)) rows.push(o);
      else if (wells && data.getUint8(o + 4) < GRASS && chance(o) < share && chance(o + 9) < 0.7 && snowy(o)) rows.push(o);
    }
    const place = new Float32Array(rows.length * 4);
    const extra = new Float32Array(rows.length * 4);
    const kind = new Uint8Array(rows.length);
    const moved = new Float32Array(rows.length);
    rows.forEach((o, i) => {
      const size = sizeOf(data, o) * (kinds === PLANTS ? 0.5 + 1.15 * chance(o + 5) ** 2 : wells && data.getUint8(o + 4) < GRASS ? 0.36 : 1);
      moved[i] = shift(size) * reach;
      kind[i] = Math.max(kinds.indexOf(KINDS[data.getUint8(o + 4)]), 0);
      place.set([data.getUint16(o, true) / 16 - HALF, chance(o + 3), data.getUint16(o + 2, true) / 16 - HALF, (data.getUint8(o + 6) / 256) * Math.PI * 2], i * 4);
      extra.set([size, data.getUint8(o + 7) / 255, kind[i], moved[i]], i * 4);
    });
    const [near, middle, far] = ranges.map((r) => r * reach);
    const slack = (r: number) => r * FADE * 0.5 + 3;
    const shapes = kinds.map((name) => [0, 1, 2].map((lod) => models.get(`${name === 'stone' ? 'clod_b' : name}_lod${lod}`)!.geometry));
    const bounds = groundReach(this.terrain.field, place, extra, kinds, shapes);
    const field = new Scatter({ place, extra, kind, shift: moved, ...bounds }, shapes, dress, [near + slack(near), middle + slack(middle), far], caps, 0, [-Infinity, near - slack(near), middle - slack(middle)]);
    const bands = [[-1e4, near], [near, middle], [middle, far]].map(([from, to]) => new THREE.Vector2(from, to));
    for (const lods of field.meshes) lods.forEach((mesh, lod) => (mesh.userData.band = bands[lod]));
    return field;
  }

  private remains(items: ConstructorParameters<typeof Scatter>[0]) {
    return new Scatter(items, shelves(), this.heaped(uniform(new THREE.Vector2(-1e4, 1e4))), [26, 160], [300, 1500], 1);
  }

  private shown(band: N) {
    const place = attribute('place', 'vec4');
    const away = length(place.xz.sub(cameraPosition.xz)).sub(attribute('extra', 'vec4').w);
    const border = (r: N) => away.sub(r).div(r.abs().mul(FADE)).add(0.5);
    const at = varying(vec2(border(band.x), border(band.y)));
    const noise = dither(this.env.frame);
    return step(noise, at.x).mul(step(noise, at.y).oneMinus());
  }

  private spin(place: N) {
    const c = cos(place.w);
    const s = sin(place.w);
    return (v: N) => vec3(v.x.mul(c).sub(v.z.mul(s)), v.y, v.z.mul(c).add(v.x.mul(s)));
  }

  private crust(world: N) {
    const { noise, snow } = this.maps;
    const flat = world.xz.add(world.y.mul(vec2(0.62, 0.45)));
    const grain = texture(snow, flat.div(1.3)).depth(CRUST) as N;
    const tint = (texture(noise, world.xz.div(61)) as N).r.mul(0.6).add((texture(noise, world.xz.div(17).add(0.31)) as N).r.mul(0.4));
    const { sky } = this.terrain.openness(world.xz);
    const chunk = texture(snow, flat.div(3.3).add(0.4)).depth(CHOP) as N;
    return { tilt: grain.rg.sub(0.5).mul(2).add(chunk.rg.sub(0.5).mul(1.6)), albedo: mix(SNOW.old, SNOW.fresh, tint), sky };
  }

  private stems(band: N) {
    const m = new THREE.MeshStandardNodeMaterial({ metalness: 0, side: THREE.DoubleSide, alphaTest: 0.5 });
    const place = attribute('place', 'vec4');
    const extra = attribute('extra', 'vec4');
    const tone = vertexColor();
    const turn = this.spin(place);
    const grassy = step(GRASS - 0.5, extra.z).mul(step(extra.z, BRANCH - 0.5));
    const lying = step(BRANCH - 0.5, extra.z);
    const form = place.y;
    const local = turn(positionGeometry.mul(vec3(form.mul(0.9).add(0.65), form.mul(-0.55).add(1.2), form.mul(0.9).add(0.65)))).mul(extra.x).sub(vec3(0, extra.x.mul(tsl.fract(form.mul(7.3))).mul(lying.oneMinus()).mul(0.34), 0));
    const xz = place.xz.add(local.xz);
    const time = this.env.time;
    const wave = sin(time.mul(2.3).add(place.x)).add(sin(time.mul(5.9).add(place.z.mul(3)).add(tone.r.mul(9))).mul(0.5)).mul(tone.g).mul(extra.x).mul(mix(0.012, 0.03, grassy));
    const centre = vec3(xz.x.add(wave), this.terrain.surface(mix(place.xz, xz, lying)).add(local.y), xz.y.add(wave.mul(0.6))).toVar();
    const eye = cameraPosition.sub(centre);
    const away = length(eye);
    const side = normalize(cross(turn(normalGeometry), eye.div(away)));
    const radius = uv().x.mul(sqrt(extra.x));
    const half = max(radius, away.mul(this.terrain.pixel).mul(mix(0.39, 0.6, grassy)));
    const across = uv().y.mul(2).sub(1);
    m.positionNode = Fn(() => centre.add(side.mul(across).mul(half)))();
    const flank = varying(side);
    const body = varying(vec4(across, radius.div(half), tone.r, tone.b));
    const type = varying(vec2(extra.z, grassy));
    const view = normalize(cameraPosition.sub(positionWorld));
    const bark = select(type.x.lessThan(0.5), BARK[0], select(type.x.lessThan(1.5), BARK[1], BARK[2]));
    const wood = bark.mul(body.z.mul(0.65).add(0.8));
    const dry = STRAW.mul(body.z.mul(0.5).add(0.45));
    const surface = mix(wood, dry, type.y);
    const coverage = pow(body.y, mix(0.6, 0.45, type.y));
    m.colorNode = vec4(surface, step(dither(this.env.frame.add(17)), coverage).mul(this.shown(band)));
    const round = body.x.mul(0.85);
    m.normalNode = transformNormalToView(normalize(view.mul(sqrt(round.mul(round).oneMinus())).add(normalize(flank).mul(round)).add(vec3(0, 0.35, 0))));
    m.roughnessNode = float(0.8);
    m.aoNode = this.terrain.openness(positionWorld.xz).sky.mul(body.w.mul(0.4).add(0.6));
    const against = pow(max(dot(view.negate(), this.env.sunDir), 0), 3).mul(0.2);
    this.terrain.shade(m);
    const shaded = (m as N).sunlightNode;
    const open = tsl.property('float');
    (m as N).sunlightNode = Fn(([shadow]: N[]) => {
      open.assign(shaded(shadow));
      return open;
    });
    m.emissiveNode = this.env.sunColor.mul(surface).mul(against).mul(type.y).mul(open);
    return m;
  }

  private heaped(band: N, stone = false) {
    const m = new THREE.MeshStandardNodeMaterial({ metalness: 0, side: THREE.DoubleSide, alphaTest: 0.5 });
    const place = attribute('place', 'vec4');
    const extra = attribute('extra', 'vec4');
    const turn = this.spin(place);
    const local = turn(positionGeometry).mul(extra.x);
    const xz = place.xz.add(local.xz);
    m.positionNode = Fn(() => vec3(xz.x, this.terrain.surface(xz).add(local.y), xz.y))();
    const facing = varying(Fn(() => {
      const ground = this.terrain.sampleNormal(xz, float(0));
      const n = turn(normalGeometry);
      return normalize(vec3(n.x.add(ground.x.div(ground.y).mul(n.y)), n.y, n.z.add(ground.z.div(ground.y).mul(n.y))));
    })());
    const { tilt, albedo, sky } = this.crust(positionWorld);
    const dusted = smoothstep(0.7, 0.95, normalize(facing).y.add(tilt.x.mul(1.4))).mul(0.8);
    const rubble = mix(vec3(0.085, 0.077, 0.068), vec3(0.19, 0.17, 0.145), varying(extra.y)).mul(tilt.y.mul(1.5).add(1));
    m.colorNode = vec4(stone ? mix(rubble, albedo, dusted) : albedo, this.shown(band));
    m.normalNode = transformNormalToView(normalize(normalize(facing).add(vec3(tilt.x, tilt.x.add(tilt.y).mul(0.3), tilt.y).mul(0.62))));
    m.roughnessNode = float(0.8);
    m.aoNode = stone ? sky.mul(varying(vertexColor().r)) : rebound(sky.mul(varying(vertexColor().r)), float(0.9));
    if (!stone) (m as N).setupLightingModel = () => new SnowLight(this.env.sunColor);
    return this.terrain.shade(m);
  }

  private melt(band: N) {
    const m = new THREE.MeshStandardNodeMaterial({ metalness: 0, side: THREE.DoubleSide, alphaTest: 0.5, polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -2 });
    const { noise } = this.maps;
    const place = attribute('place', 'vec4');
    const extra = attribute('extra', 'vec4');
    const turn = this.spin(place);
    const reach = vec2(extra.x, extra.x.mul(extra.y.mul(0.85).add(0.15)));
    const rim = min(extra.x.mul(0.5), 0.35);
    const spot = varying(vec4(place.xz, reach));
    const spun = varying(vec2(cos(place.w), sin(place.w)));
    const wall = varying(smoothstep(0.1, 0.9, extra.x).mul(0.1).add(0.02));
    const bareness = (world: N, centre: N, sizes: N, axis: N, still = false) => {
      const d = world.sub(centre);
      const q = vec2(d.x.mul(axis.x).add(d.y.mul(axis.y)), d.y.mul(axis.x).sub(d.x.mul(axis.y))).div(sizes);
      const sample = (metres: number, shift: number) => {
        const t = texture(noise, world.div(metres).add(shift)) as N;
        return (still ? t.level(0) : t) as N;
      };
      return length(q).oneMinus().add(sample(2.7, 0.2).r.sub(0.5).mul(1.5)).add(sample(1.5, 0.6).g.sub(0.5).mul(0.7)).sub(smoothstep(1, 1.4, length(q)).mul(0.7));
    };
    const local = turn(vec3(positionGeometry.x, 0, positionGeometry.z).mul(vec3(reach.x.add(rim), 0, reach.y.add(rim))));
    const xz = place.xz.add(local.xz);
    const spread = Fn(() => {
      const bare = bareness(xz, place.xz, reach, vec2(cos(place.w), sin(place.w)), true);
      const lip = smoothstep(-0.55, 0.02, bare).mul(smoothstep(EDGE + 0.12, EDGE - 0.06, bare));
      return vec3(xz.x, this.terrain.surface(xz).add(lip.mul(smoothstep(0.1, 0.9, extra.x).mul(0.14).add(0.03))).add(0.012), xz.y);
    })().toVar();
    const world = varying(spread);
    const eye = cameraPosition.sub(spread);
    const away = length(eye);
    m.positionNode = spread.add(eye.div(away).mul(min(away.mul(0.006).add(0.1), away.mul(0.3))));
    const at = (p: N) => bareness(p, spot.xy, spot.zw, spun);
    const bare = at(world.xz).toVar();
    const e = 0.02;
    const slope = vec2(at(world.xz.add(vec2(e, 0))).sub(bare), at(world.xz.add(vec2(0, e))).sub(bare)).div(e);
    const sun = this.env.sunDir;
    const throwing = sun.xz.div(max(sun.y, 0.12)).mul(wall);
    const lee = smoothstep(EDGE - 0.02, EDGE + 0.1, at(world.xz.add(throwing))).mul(smoothstep(EDGE - 0.02, EDGE + 0.1, at(world.xz.add(throwing.mul(0.4)))));
    const { tilt, albedo, sky } = this.crust(world);
    const patch = texture(noise, world.xz.div(0.55)) as N;
    const fibre = (a: number, along: number, across: number) => {
      const p = vec2(world.x.mul(Math.cos(a)).add(world.z.mul(Math.sin(a))), world.z.mul(Math.cos(a)).sub(world.x.mul(Math.sin(a)))).add(patch.rg.mul(0.08));
      return (texture(noise, p.div(vec2(along, across))) as N).g;
    };
    const straw = max(fibre(0.5, 1.3, 0.16), fibre(1.5, 1.1, 0.13));
    const turf = smoothstep(0.42, 0.62, (texture(noise, world.xz.div(1.9).add(0.4)) as N).r.add(patch.g.sub(0.5).mul(0.3)));
    const earth = mix(SOIL.mul(patch.r.add(0.5)), THATCH.mul(smoothstep(0.3, 0.75, straw).mul(0.65).add(0.35)), turf.mul(0.75).add(0.2));
    const crumbs = smoothstep(0.7, 0.74, (texture(noise, world.xz.div(1.4).add(0.8)) as N).g.add(smoothstep(0.4, EDGE, bare).mul(0.1)));
    const soil = smoothstep(EDGE - 0.035, EDGE + 0.035, bare.add(patch.g.sub(0.5).mul(0.08))).mul(crumbs.oneMinus()).toVar();
    const wet = smoothstep(EDGE - 0.13, EDGE - 0.01, bare);
    const damp = smoothstep(EDGE + 0.3, EDGE, bare).mul(0.25).oneMinus();
    m.colorNode = vec4(mix(mix(albedo, vec3(0.75), wet), earth.mul(damp), soil), step(dither(this.env.frame.add(31)), smoothstep(-0.6, -0.2, bare)).mul(this.shown(band)));
    const ground = this.terrain.sampleNormal(world.xz);
    const crest = smoothstep(EDGE - 0.2, EDGE, bare).mul(soil.oneMinus());
    const bend = mix(tilt.mul(0.7), patch.rg.sub(0.5).mul(1.6), soil).add(slope.mul(crest).mul(0.5));
    m.normalNode = transformNormalToView(normalize(ground.add(vec3(bend.x, 0, bend.y))));
    m.roughnessNode = mix(mix(0.8, 0.45, wet), 0.95, soil);
    m.aoNode = mix(rebound(sky, float(0.9)), sky.mul(smoothstep(EDGE, EDGE + 0.35, bare).mul(0.2).add(0.8)), soil);
    (m as N).setupLightingModel = () => new SnowLight(this.env.sunColor);
    this.terrain.shade(m);
    const shaded = (m as N).sunlightNode;
    (m as N).sunlightNode = Fn(([shadow]: N[]) => shaded(shadow).mul(mix(1, lee.mul(0.5).add(0.5), soil)));
    return m;
  }

  expose() {
    for (const field of this.fields) field.expose();
  }

  update(x: number, z: number, view: ScatterView) {
    for (const field of this.fields) field.update(x, z, 3, view);
  }
}

export function snowed({ ground }: Terrain) {
  const { data, width } = ground.image as { data: Uint8Array; width: number };
  const at = (metres: number) => limit(Math.floor(((metres + HALF) / GRID) * width), 0, width - 1);
  const covered = (x: number, z: number) => {
    const k = (at(z) * width + at(x)) * 4;
    return data[k] < ROCK && data[k + 3] > 200;
  };
  return (x: number, z: number, rim: number) => covered(x, z) && [-rim, rim].every((d) => covered(x + d, z) && covered(x, z + d));
}

const limit = (x: number, lo: number, hi: number) => Math.min(Math.max(x, lo), hi);
const sizeOf = (data: DataView, o: number) => (data.getUint8(o + 5) / 255) ** 2 * 3.2;
const chance = (n: number) => {
  const h = Math.sin(n * 12.9898 + 4.1) * 43758.5453;
  return h - Math.floor(h);
};
