import * as THREE from 'three/webgpu';
import { hash3, rebound, shared, SNOW, tsl, type N } from '../core/tsl';
import { drift, mulberry, smoothstep as ramp } from '../core/math';
import { avalancheWind } from './avalanche/wind';
import { particles } from './avalanche/flow';
import type { Flight } from '../rider/flight';
import { blastWind } from './blast';
import { WIND_DIR } from './wind';
import { GRID, HALF, Heightfield } from './heightfield';
import type { Tree } from './ground';
import type { Environment } from './env';
import { Scatter } from './scatter';
import { CASTERS } from './village';
import { contacts } from './course/contacts';
import { byway } from './course/line';
import { seedOf, TRUNK } from './course/spruce';
import { lanternSpill } from './course/storm';
import { snowed } from './litter';
import { SnowLight } from './snowlight';
import type { Terrain } from './terrain';
import { CANOPY } from './umbra';
import { cleared } from './lift';
import { spring } from './thaw';
import { half, within } from './track';

const {
  atan, attribute, cameraPosition, clamp, cos, cross, dot, float, floor, Fn, fract, length, max, min, mix, normalize, positionGeometry,
  positionWorld, pow, select, sin, step, texture, transformNormalToView, uv, varying, vec2, vec3, vec4,
  vertexColor, normalMap, normalGeometry, smoothstep,
} = tsl;

export interface ImpostorLayout {
  atlas: [number, number];
  azimuths: number;
  variants: Record<string, { centre: number; size: [number, number]; tile: [number, number]; views: [number, number][] }>;
}

const VARIANTS = ['spruce_a', 'spruce_b', 'spruce_c', 'spruce_d', 'snag', 'broadleaf_bare', 'spruce_old', 'spruce_broken', 'spruce_twin', 'spruce_young', 'snag_tall'] as const;
const NATIVE = [18.2, 14.1, 6.1, 9.1, 9.2, 11.3, 18.9, 11.8, 15.7, 4.7, 13.2];
const GIRTH = [5.1, 3.2, 2.3, 3.9, 0, 0, 3.7, 4.4, 4.8, 2.6, 0];
const SLIMMED = 0.8;
const ROOM = 0.7;
const FORK = VARIANTS.indexOf('spruce_twin');
const BROKEN = VARIANTS.indexOf('spruce_broken');
const SNAP = [9.9, 11.3];
const REACH = [-0.6, 0.15];
const THROUGH = vec3(1.04, 0.95, 0.56);
const SOUTH = vec2(-0.42, 0.91);
const FADE = 6;
const CAST = { from: 68, to: 970, tallest: 26, steps: 7 };
const CLUMPS = 2.6;
const FOOT = { range: 46, lone: 190, spread: 3, grow: 0.03, least: 0.3, crumbs: vec3(0.075, 0.058, 0.032) };
const BAKED_LOAD = 0.72;
const TWIGS = { kinds: [4, 5, 10], range: 125, cap: 48, shoots: 7, bark: vec3(0.085, 0.066, 0.054) };
const NEEDLES = vec3(0.99, 0.96, 0.66);
const WARM = vec3(1.5, 1.13, 0.72);
const SCATTERED = 2.3;
const heath = (t: Tree) => t.x > 1027 && t.z < -520 && t.z > -605;
const widthOf = (seed: N) => fract(seed.mul(TRUNK.widthSeed)).mul(TRUNK.spread).add(TRUNK.width);
const leanOf = (seed: N) => vec2(cos(seed.mul(TRUNK.angle)), sin(seed.mul(TRUNK.angle))).mul(pow(fract(seed.mul(TRUNK.leanSeed)), TRUNK.exponent)).mul(TRUNK.lean);
// Keep the sampled storm load and tint in the same per-tree attribute.
// Its integer part holds the load, the fractional part is a paint seed.
const loadOf = (extra: N) => floor(extra.w).div(192);
const tintOf = (extra: N) => mix(vec3(0.6, 0.84, 1.3), vec3(1.16, 1.02, 0.84), fract(extra.y.mul(53.1))).mul(fract(extra.y.mul(91.7)).mul(0.5).add(0.72)).mul(fract(extra.w).mul(0.44).add(0.78));
const warmth = (extra: N) => fract(extra.y.mul(37.9)).mul(0.75).add(0.1);
const topOf = (seed: N, variant: N) => select(fract(seed.mul(67.3)).lessThan(0.1).and(variant.lessThan(3)), fract(seed.mul(151.7)).mul(0.2).add(0.72), 2);
const lopOf = (seed: N) => vec2(cos(seed.mul(211)), sin(seed.mul(211)));
const girth = (rise: N, side: N, seed: N, top: N) => {
  const ragged = sin(rise.mul(seed.mul(9).add(15)).add(side.mul(1.9)).add(seed.mul(61))).add(sin(rise.mul(43).add(side.mul(3.1)).add(seed.mul(131))).mul(0.7));
  const lost = smoothstep(0.13, 0.05, rise.sub(fract(seed.mul(17.9)).mul(0.6).add(0.12)).abs()).mul(smoothstep(0.1, 0.6, side)).mul(fract(seed.mul(83.3)));
  const bare = smoothstep(0, 0.7, side).mul(smoothstep(0.92, 0.7, rise)).mul(step(fract(seed.mul(191.3)), 0.18)).mul(0.55);
  const slim = fract(seed.mul(23.7)).mul(mix(0.05, 0.26, clamp(rise, 0, 1)));
  const snapped = smoothstep(0.03, 0.2, top.add(side.mul(0.035)).add(ragged.mul(0.012)).sub(rise));
  const skirt = smoothstep(0.62, 0.95, fract(seed.mul(47.9))).mul(0.15);
  const lifted = smoothstep(-0.01, 0.05, rise.sub(skirt).add(side.mul(0.02)).add(ragged.mul(0.008)));
  return clamp(float(0.98).sub(slim).add(ragged.mul(0.1)).sub(side.mul(0.06)).sub(lost.mul(0.6)).sub(bare), 0.3, 1).mul(snapped.mul(lifted).mul(0.85).add(0.15));
};
const thinned = (seed: N) => fract(seed.mul(29.3)).pow(1.5).mul(0.34).add(0.05);
const reachOf = (extra: N) => fract(extra.z).mul(2 * (REACH[1] - REACH[0])).add(REACH[0]);
const covered = (alpha: N, footprint: N) => clamp(alpha.sub(0.5).mul(mix(4, 1, smoothstep(0.0002, 0.0016, footprint))).add(0.5), 0, 1);

export class Forest {
  readonly group = new THREE.Group();
  private readonly place: Float32Array;
  private readonly extra: Float32Array;
  private readonly near: Scatter;
  private readonly feet: Scatter | null = null;
  private readonly wells: Scatter | null = null;
  private readonly casts: Scatter;
  private readonly twigs: Scatter | null = null;
  private readonly eye = shared(new THREE.Vector2(1e6, 1e6));
  private readonly release = shared(new THREE.Vector4(0, 0, 0, -10));
  private readonly direction = shared(new THREE.Vector4());
  private powder?: THREE.Mesh;

  constructor(
    trees: Tree[],
    models: Map<string, THREE.Mesh>,
    layout: ImpostorLayout,
    atlas: { albedo: THREE.Texture; normal: THREE.Texture },
    private readonly env: Environment,
    private readonly terrain: Terrain,
    private readonly ranges: [number, number, number],
    density: number,
  ) {
    const random = mulberry(97);
    const growth = spring.get(terrain);
    const track = growth && within(growth.course.points.map((p) => [p.x, p.z, 0, p.s]));
    const kept = trees.concat(saplings(trees, terrain, random, (x, z) => !track?.(x, z, 2.4) && !byway(x, z, 5))).filter((t) => density === 1 || t.r < density || t.height > 13);
    timberline(kept, terrain, density);
    const natural = kept.length;
    const lane = new Map<number, number>();
    const corridor = new Set<number>();
    const key = (x: number, z: number) => Math.floor(x / 16) + Math.floor(z / 16) * 256;
    if (growth) {
      let last = NaN;
      for (const { x, z, s } of growth.course.points) {
        if (s < 1868 || s > 4520) continue;
        if (key(x, z) === last) continue;
        last = key(x, z);
        for (let dx = -144; dx <= 144; dx += 16) for (let dz = -144; dz <= 144; dz += 16) {
          corridor.add(key(x + dx, z + dz));
          if (Math.abs(dx) <= 32 && Math.abs(dz) <= 32) lane.set(key(x + dx, z + dz), s);
        }
      }
      const tops = terrain.umbra.canopy.image.data as Float32Array;
      const cell = GRID / CANOPY;
      for (const t of growth.pines) {
        const k = Math.floor((t.z + HALF) / cell) * CANOPY + Math.floor((t.x + HALF) / cell);
        tops[k] = Math.max(tops[k], t.y + t.height * 0.85);
        kept.push(t);
      }
    }
    const planted = kept.length;
    if (growth) {
      const field = new Heightfield(terrain.heightMap.image.data as Float32Array);
      const scatter = mulberry(398);
      for (const i of alone(trees, CAST.tallest, 9, 8)) {
        const tree = trees[i];
        const scrub = heath(tree);
        if (scrub ? tree.height < 3.5 || scatter() > 0.53 : tree.height < 8 || corridor.has(key(tree.x, tree.z)) || scatter() > 0.32) continue;
        const count = 1 + Math.floor(scatter() * 3);
        for (let j = 0; j < count; j++) {
          const a = scatter() * Math.PI * 2, d = (2.2 + scatter() * 4.1) * (scrub ? 0.64 : 1);
          const x = tree.x + Math.cos(a) * d, z = tree.z + Math.sin(a) * d;
          if (Math.max(Math.abs(x), Math.abs(z)) >= HALF || cleared(x, z)) continue;
          const y = field.height(x, z);
          if (Math.abs(y - tree.y) > d * 0.82) continue;
          const height = tree.height * (0.19 + scatter() * 0.52);
          const r = scatter();
          if (scrub || r < density) kept.push({ x, z, y, height, r });
        }
      }
    }
    kept.push(...dwarfs(terrain).filter((t) => !lane.has(key(t.x, t.z))));
    const grown = kept.map((t, i) => {
      const age = drift(t.x, t.z, 42);
      const shelter = heath(t) ? 0.33 + drift(t.x, t.z, 13) * 1.27 : 1;
      const height = t.height * (0.46 + age * 0.36 + random() ** 1.6 * 0.72) * shelter * (corridor.has(key(t.x, t.z)) ? 1 : 1 - 0.6 * ramp(0.44, 0.34, drift(t.x, t.z, 21) * 0.65 + drift(t.x, t.z, 8) * 0.35));
      const r = random();
      const near = lane.get(key(t.x, t.z));
      const at = near === undefined ? null : growth!.course.project(t.x, t.z, near, 60);
      const picked = (i >= natural && i < planted) || (lane.has(key(t.x, t.z)) && (r * 31) % 1 < 0.19) ? FORK : pick(t, height, age, r);
      const v = GIRTH[picked] || !at || Math.abs(at.across) - half(at.s) > height * 0.4 ? picked : 3;
      const scale = height / NATIVE[v];
      const free = at ? Math.max((Math.abs(at.across) - half(at.s) - 0.4) / (GIRTH[v] * scale * 0.5), t.lane ? 1.15 : 0.84) : Infinity;
      const wide = GIRTH[v] ? Math.min(NATIVE[v] / GIRTH[v] / SLIMMED / slender(height, age, random()), free) : 0.84 + random() * 0.72;
      return { t, v, height, scale, wide, radius: GIRTH[v] * scale * Math.min(wide, TRUNK.width + TRUNK.spread) * 0.5 * SLIMMED };
    });
    const stand = apartFrom(grown);
    const n = stand.length;
    this.place = new Float32Array(n * 4);
    this.extra = new Float32Array(n * 4);
    const kind = new Uint8Array(n);
    const shift = new Float32Array(n);
    stand.forEach(({ t, v, height, scale, wide }, i) => {
      const reach = t.lane ? 0.55 : Math.min(Math.max((height - 4) / 14, 0), 1);
      kind[i] = v;
      shift[i] = ranges[0] * (REACH[0] + (REACH[1] - REACH[0]) * reach);
      this.place.set([t.x, t.y - 0.05, t.z, random() * Math.PI * 2], i * 4);
      const seed = seedOf(wide, random());
      const lee = ramp(0.32, 1.65, terrain.snowpack.crown(t.x, t.z));
      const cold = ramp(1250, 1910, t.y);
      const load = 0.26 + (seed * 7.31 % 1) * 0.4 + lee * 0.42 + cold * 0.14;
      this.extra.set([scale, seed, v + reach * 0.5 * 0.998, Math.round(load * 192) + Math.min(0.9999, random())], i * 4);
    });
    contacts?.trees.plant(this.place, this.extra, kind);
    const source = models.get('spruce_a_lod0')!.material as THREE.MeshStandardMaterial;
    source.map!.anisotropy = atlas.albedo.anisotropy;
    source.normalMap!.anisotropy = source.aoMap!.anisotropy = Math.min(4, atlas.albedo.anisotropy);
    const caster = this.caster(source);
    const materials = [this.needles(source, 0), this.needles(source, 1), caster, caster];
    const shapes = VARIANTS.map((name, i) => {
      const stem = name.startsWith('spruce') ? stems(models.get(`${name}_lod0`)!.geometry) : null;
      const lods = [0, 1, 2].map((lod) => {
        const g = models.get(`${name}_lod${lod}`)!.geometry;
        return crown(g, i, lod, stem);
      });
      return [lods[0], lods[1], lods[1], lods[2]];
    });
    const [near, far, shade] = ranges;
    const slack = FADE / 2 + 3;
    this.near = new Scatter({ place: this.place, extra: this.extra, kind, shift }, shapes, materials, [near && near + slack, far + slack, near && near + slack, shade], [160, 900, 160, 6000], 4, [-Infinity, near && near - slack, -Infinity, near && near + slack]);
    for (const [close, middle, nearShadow, farShadow] of this.near.meshes) {
      close.castShadow = middle.castShadow = false;
      nearShadow.layers.set(CASTERS);
      farShadow.layers.set(CASTERS);
    }
    this.group.add(this.near.group);
    const lone = alone(stand.map(({ t }) => t), CAST.tallest);
    const only = (rows: number[]) => {
      const some = (from: Float32Array) => Float32Array.from({ length: rows.length * 4 }, (_, i) => from[rows[i >> 2] * 4 + (i & 3)]);
      return { place: some(this.place), extra: some(this.extra), kind: new Uint8Array(rows.length) };
    };
    this.casts = new Scatter(only(lone), [[strip(CAST.steps)]], this.cast(), [CAST.to], [6000], 0, [CAST.from * 0.7]);
    for (const [mesh] of this.casts.meshes) mesh.receiveShadow = false;
    this.group.add(this.casts.group);
    if (near) {
      const covered = snowed(terrain);
      const buried = (i: number) => covered(stand[i].t.x, stand[i].t.z, (stand[i].height * FOOT.grow + FOOT.least) * FOOT.spread * 0.8);
      this.feet = new Scatter(only([...kind.keys()].filter(buried)), [[dish(24, 11)]], this.foot(source, 0, FOOT.range), [FOOT.range], [420], 0);
      this.wells = new Scatter(only(lone.filter(buried)), [[dish(12, 5)]], this.foot(source, FOOT.range, FOOT.lone), [FOOT.lone], [900], 0, [FOOT.range * 0.6]);
      this.group.add(this.feet.group, this.wells.group);
    }
    this.group.add(this.impostors(layout, atlas));
    if (near) {
      const bare = [...kind.keys()].filter((i) => TWIGS.kinds.includes(kind[i]));
      const items = { ...only(bare), kind: Uint8Array.from(bare, (i) => TWIGS.kinds.indexOf(kind[i])) };
      const lines = TWIGS.kinds.map((v) => [shoots(models.get(`${VARIANTS[v]}_lod1`)!.geometry)]);
      this.twigs = new Scatter(items, lines, this.twig(), [TWIGS.range], [TWIGS.cap], 0);
      this.group.add(this.twigs.group);
    }
  }

  // Reconcile the wind survey with the actual surviving, scaled trees.
  // The two source files use matching 1/16 m coordinates. Do this once,
  // after placement, so bare or broken tops cannot shed snow in midair.
  anchorCrowns(sites: Float32Array) {
    const crowns = new Map<number, number>();
    const key = (x: number, z: number) => Math.round(x * 16) * 65536 + Math.round(z * 16);
    for (let i = 0; i < sites.length; i += 4) {
      if (sites[i + 3] !== 2) continue;
      crowns.set(key(sites[i], sites[i + 2]), i);
      sites[i + 1] = NaN;
    }
    const { place, extra } = this;
    for (let i = 0; i < place.length; i += 4) {
      const variant = Math.floor(extra[i + 2]);
      if (!GIRTH[variant] || extra[i + 3] < 0.5 * 192) continue;
      const j = crowns.get(key(place[i], place[i + 2]));
      if (j === undefined) continue;
      const seed = extra[i + 1];
      const top = variant < 3 && seed * 67.3 % 1 < 0.1 ? 0.72 + 0.2 * (seed * 151.7 % 1) : 1;
      const rise = NATIVE[variant] * extra[i] * top * 0.86;
      const lean = (seed * TRUNK.leanSeed % 1) ** TRUNK.exponent * TRUNK.lean * rise;
      sites[j] = place[i] + Math.cos(seed * TRUNK.angle) * lean;
      sites[j + 1] = place[i + 1] + rise;
      sites[j + 2] = place[i + 2] + Math.sin(seed * TRUNK.angle) * lean;
    }
  }

  private coverage(seed: N) {
    const p = fract(vec3(tsl.screenCoordinate.xy, seed.mul(97)).mul(vec3(0.1031, 0.103, 0.0973)));
    const q = p.add(dot(p, p.yzx.add(33.33)));
    return fract(q.x.add(q.y).mul(q.z).add(this.env.frame.mul(0.618034)));
  }

  private beyond(place: N, extra: N, border: number) {
    return length(place.xz.sub(this.eye)).sub(reachOf(extra).mul(this.ranges[0])).sub(this.ranges[border]).div(FADE).add(0.5);
  }

  private readonly clumps = (world: N) => (texture(this.env.noise, world.xz.add(world.y.mul(vec2(0.31, 0.47))).div(CLUMPS)) as N).r;

  private plant(place: N, extra: N) {
    const c = cos(place.w);
    const s = sin(place.w);
    const turn = (v: N) => vec3(v.x.mul(c).add(v.z.mul(s)), v.y, v.z.mul(c).sub(v.x.mul(s)));
    const wide = widthOf(extra.y);
    const at = () => {
      const limb = attribute('limb', 'vec4');
      const seed = extra.y;
      const leafy = step(0.001, limb.z);
      const trunk = step(limb.z, -1.5);
      const bud = fract(limb.w.mul(seed.mul(9.1).add(13.4)).add(seed.mul(41.9)));
      const stretch = bud.mul(0.29).sub(0.15).sub(smoothstep(0.18, 0.04, bud).mul(0.4));
      const droop = fract(bud.mul(5.1)).mul(0.44).sub(0.34).add(limb.z.mul(0.16));
      const leader = smoothstep(0.34, 0.87, fract(seed.mul(54.36)));
      const bend = select(limb.z.lessThan(0), vec3(limb.x, 0, limb.y).mul(leader.mul(trunk.oneMinus()).mul(-0.84)), vec3(limb.x.mul(stretch), droop, limb.y.mul(stretch)).mul(length(limb.xy).min(1)).mul(smoothstep(0.31, 0.78, length(limb.xy))).mul(leafy));
      const native = tsl.uniformArray(NATIVE, 'float').element(extra.z.toInt());
      const snap = topOf(seed, extra.z);
      const top = snap.mul(native);
      const side = dot(normalize(limb.xy.add(1e-4)), lopOf(seed));
      const cut = mix(smoothstep(top.add(0.01), top.sub(0.4), positionGeometry.y), smoothstep(top.add(0.5), top.sub(0.7), positionGeometry.y), trunk);
      const end = top.add(trunk.mul(sin(limb.x.mul(43).add(limb.y.mul(61))).mul(0.3).mul(cut).add(0.35)));
      const kept = step(thinned(seed), fract(limb.w.mul(57.3).add(seed.mul(13.7))));
      const slim = mix(1, girth(limb.z, side, seed, snap).mul(kept), leafy).mul(select(limb.z.equal(0), 1, cut)).mul(mix(1, min(1, wide.reciprocal()), trunk.mul(step(0.5, extra.z.floor().sub(FORK).abs()))));
      const pulled = limb.xy.mul(slim.oneMinus());
      const grown = positionGeometry.add(bend.mul(slim));
      const local = vec3(grown.x.sub(pulled.x), select(limb.z.equal(0), grown.y, min(grown.y, end)), grown.z.sub(pulled.y)).mul(extra.x).mul(vec3(wide, 1, wide));
      const lean = leanOf(extra.y).mul(max(local.y, 0));
      return turn(local).add(vec3(lean.x, 0, lean.y)).add(place.xyz);
    };
    return { turn, at };
  }

  private light(m: THREE.MeshStandardNodeMaterial, surface: N, foliage: N, sky: N, own: N = float(1)) {
    const open = tsl.property('float');
    const specular = m.setupSpecular.bind(m);
    m.setupSpecular = () => {
      specular();
      tsl.specularColor.mulAssign(0.045);
      tsl.specularF90.assign(0.009);
    };
    this.terrain.shade(m);
    const shaded = (m as N).sunlightNode;
    (m as N).sunlightNode = Fn(([shadow]: N[]) => {
      open.assign(shaded(shadow).mul(own));
      return open;
    });
    const { sunDir, sunColor } = this.env;
    const forward = pow(max(dot(normalize(positionWorld.sub(cameraPosition)), sunDir), 0), 4);
    const behind = max(dot(tsl.normalWorld, sunDir).negate(), 0);
    const through = this.env.around(tsl.normalWorld.negate()).mul(sky).mul(0.35);
    m.aoNode = sky.mul(smoothstep(0, 0.25, foliage).mul(SCATTERED).add(1));
    m.mrtNode = tsl.mrt({ albedo: vec4(0, 0, 0, 1) });
    m.emissiveNode = sunColor.mul(behind.mul(0.16).add(forward.mul(0.2))).mul(open).add(through).mul(surface).mul(THROUGH).mul(foliage);
  }

  private caster(source: THREE.MeshStandardMaterial) {
    const m = new THREE.MeshBasicNodeMaterial({ side: THREE.DoubleSide, alphaTest: 0.5 });
    m.positionNode = Fn(() => this.plant(attribute('place', 'vec4'), attribute('extra', 'vec4')).at())();
    m.colorNode = vec4(0, 0, 0, texture(source.map!, uv()).a);
    return m;
  }

  private needles(source: THREE.MeshStandardMaterial, lod: 0 | 1) {
    const m = new THREE.MeshStandardNodeMaterial({ metalness: 0, side: THREE.DoubleSide, alphaTest: 0.5 });
    const place = attribute('place', 'vec4');
    const extra = attribute('extra', 'vec4');
    const colour = vertexColor();
    // trees.glb stores solid mounds in the last bark column, and raised
    // pads in the next row on the coarser mesh. Both follow the same limb.
    const mound = step(0.9375, uv().x).mul(step(uv().y, 0.5));
    const pad = step(0.5, uv().x).mul(step(uv().x, 0.875)).mul(step(0.5, uv().y)).mul(step(uv().y, 0.75));
    const cap = lod ? pad : mound;
    const load = loadOf(extra);
    const { turn, at } = this.plant(place, extra);
    const end = this.beyond(place, extra, lod);
    const start = lod && this.ranges[0] ? this.beyond(place, extra, 0) : float(1);
    m.positionNode = Fn(() => {
      // In the solid caps G encodes one minus the height above the twig
      // in metres. Compress the pile into the branch as the load drops.
      const sink = lod ? float(0) : colour.g.oneMinus().mul(smoothstep(0.96, 0.29, load).mul(0.74).add(0.26)).mul(extra.x).mul(cap);
      const world = at().sub(vec3(0, sink, 0));
      const height = max(world.y.sub(place.y), 0).div(16);
      const front = place.x.mul(WIND_DIR[0]).add(place.z.mul(WIND_DIR[1])).mul(0.16).sub(this.env.time.mul(1.1));
      const gust = sin(front.add(extra.y.mul(0.7))).mul(0.48).add(sin(this.env.time.mul(2.7).add(colour.b.mul(9)).add(extra.y.mul(20))).mul(0.33));
      const sway = gust.add(0.26).mul(height.mul(height)).mul(0.185);
      const flutter = sin(this.env.time.mul(6.3).add(colour.b.mul(43))).mul(colour.a).mul(0.018);
      const moved = world.add(vec3(sway.mul(WIND_DIR[0]), flutter, sway.mul(WIND_DIR[1]))).add(avalancheWind(world, place)).add(blastWind(world, place));
      return select(end.greaterThanEqual(1).or(start.lessThanEqual(0)), vec3(0, -500, 0), moved);
    })();
    const view = normalize(positionWorld.sub(cameraPosition));
    const albedo = texture(source.map!, uv());
    const mask = texture(source.aoMap!, uv()).bias(-0.3);
    const thin = step(0.5, uv().x).mul(step(0.75, uv().y));
    const trunk = step(0.75, uv().x).mul(step(uv().y, 0.5)).mul(mound.oneMinus());
    const branch = varying(vec4(turn(normalGeometry), positionGeometry.y));
    const out = branch.xyz;
    const above = step(0, tsl.faceDirection).mul(smoothstep(0.12, 0.57, out.y));
    const clump = this.clumps(positionWorld);
    const fade = varying(vec4(start, end, load, extra.y));
    const pillow = texture(source.aoMap!, uv()).bias(2.4).b;
    const crumbs = (texture(this.env.noise, uv().div(0.17).add(fade.w)) as N).rg.sub(0.5).dot(vec2(0.9, 0.6)).add((texture(this.env.noise, uv().div(0.047)) as N).g.sub(0.5).mul(0.9));
    const sprigs = smoothstep(0.03, 0.11, albedo.g).mul(pillow.mul(0.6).oneMinus());
    const depth = pillow.add(mask.b.mul(0.2)).add(this.load(colour.g, fade.z, out)).add(clump.sub(0.5).mul(0.69)).sub(colour.a.mul(0.34)).add(crumbs.mul(0.45)).sub(sprigs.mul(0.35));
    const settled = smoothstep(0.32, 1.36, depth).mul(above).mul(smoothstep(0.03, 0.4, pillow)).mul(thin.oneMinus());
    const rise = positionWorld.y.sub(varying(place.y));
    const plastered = smoothstep(0.62, 0.08, rise.add(clump.mul(0.7)).sub(mask.b.mul(0.35))).mul(trunk);
    const snow = this.load(lod ? colour.g : float(1), fade.z, out)
      .add(clump.sub(0.5).mul(0.36)).add(crumbs.mul(0.21));
    // A is distance from the broken edge on the sculpted mounds. On
    // cards the equivalent value is baked into the thickness texture.
    const crest = lod ? mask.b : colour.a;
    const flake = lod ? float(0) : texture(this.env.noise, uv().mul(vec2(18.2, 14.6)).add(fade.w)).g.sub(0.5);
    const ice = lod ? snow.add(crest.mul(0.72)).sub(0.73)
      : snow.min(0.86).mul(0.53).add(crest.mul(0.64)).add(crumbs.mul(0.65)).add(flake.mul(0.71)).sub(0.61);
    const solid = step(0, ice).mul(step(0, tsl.faceDirection));
    const frost = smoothstep(0.42, 0.93, snow.add(crumbs.mul(0.31))).mul(smoothstep(-0.05, 0.85, out.y))
      .mul(thin.oneMinus()).mul(trunk.oneMinus()).mul(mix(0.19, 0.49, above));
    const white = mix(max(max(settled, plastered), frost), smoothstep(-0.16, 0.08, ice), cap);
    const relief = texture(source.normalMap!, uv());
    const bough = mix(vec3(0.9, 0.95, 1.03), vec3(1.12, 1.05, 0.95), fract(colour.b.mul(17.3).add(fade.w)))
      .mul(mix(vec3(1), WARM, smoothstep(0.35, 0.05, colour.a).mul(smoothstep(0.5, 0.68, clump)).mul(varying(warmth(extra)))));
    const powder = SNOW.old.mul(mix(1, mask.r.mul(0.37).add(0.59).add(crumbs.mul(0.23)).add(flake.mul(0.32)), cap));
    const surface = mix(albedo.rgb.mul(varying(tintOf(extra))).mul(mix(bough.mul(NEEDLES), vec3(1), max(trunk, thin))), powder, white);
    const noise = this.coverage(fade.w);
    const past = step(noise, fade.y).oneMinus();
    const facing = dot(view, normalize(cross(tsl.dFdx(positionWorld), tsl.dFdy(positionWorld)))).abs();
    const edge = max(trunk, step(noise.mul(lod ? 0.12 : 0.2).add(0.04), facing));
    const nearCut = clump.mul(0.18).add(colour.b.mul(0.14)).add(noise.mul(0.028)).add(0.35);
    const clearance = lod ? float(1) : max(trunk, step(nearCut, length(positionWorld.sub(cameraPosition))));
    const arrived = step(noise, fade.x);
    const footprint = max(length(tsl.dFdx(uv())), length(tsl.dFdy(uv())));
    const chance = fract(noise.add(colour.b));
    const needle = step(chance.mul(0.9).add(0.05), covered(albedo.a, footprint));
    const around = texture(source.map!, uv()).bias(2).a;
    const ridge = smoothstep(1, 1.35, albedo.a.div(around.max(0.02)));
    const twig = step(chance.mul(0.94).add(0.03), albedo.a.mul(2.2).min(1).mul(ridge).mul(smoothstep(0.34, 0.2, mask.b)));
    const visible = mix(needle, twig, thin).mul(mix(edge, solid, cap));
    m.colorNode = vec4(surface, visible.mul(past).mul(arrived).mul(clearance));
    const round = white.mul(mix(1, 0.24, cap));
    m.normalNode = normalize(mix(transformNormalToView(normalize(out.add(vec3(0, round, 0)))), normalMap(relief), mix(0.5, 0.36, white)));
    m.roughnessNode = mix(0.65, 1, white);
    const inner = mix(1.5, 0.42, smoothstep(0.3, 0.92, around)).mul(mix(0.7, 1.25, mask.g));
    const layers = mix(1.35, 0.8, smoothstep(0.3, 0.95, around)).mul(mix(0.65, 1.3, smoothstep(-0.35, 0.75, out.y))).mul(mix(0.7, 1.15, smoothstep(0.1, 0.6, colour.a))).mul(mix(0.75, 1.25, clump));
    this.light(m, surface, mask.g.mul(max(white, thin).oneMinus()), mix(0.5, 1, colour.r).mul(mix(layers, 1, max(white, max(trunk, thin)))), mix(inner, 1, max(white, max(trunk, thin))));
    if (!lod) m.emissiveNode = tsl.add(m.emissiveNode, lanternSpill(surface));
    return m;
  }

  private twig() {
    const m = new THREE.MeshStandardNodeMaterial({ metalness: 0, roughness: 0.8, side: THREE.DoubleSide, alphaTest: 0.5 });
    const place = attribute('place', 'vec4');
    const extra = attribute('extra', 'vec4');
    const { turn, at } = this.plant(place, extra);
    const centre = at().toVar();
    const eye = cameraPosition.sub(centre);
    const away = length(eye);
    const side = normalize(cross(turn(normalGeometry), eye));
    const radius = uv().x.mul(extra.x);
    const half = max(radius, away.mul(this.terrain.pixel).mul(0.39));
    const start = float(1);
    m.positionNode = Fn(() => select(start.lessThanEqual(0), vec3(0, -500, 0), centre.add(side.mul(uv().y).mul(half))))();
    const seen = varying(vec3(pow(radius.div(half), 0.6).mul(smoothstep(TWIGS.range, TWIGS.range * 0.6, away)), start, extra.y));
    const noise = this.coverage(seen.z);
    m.colorNode = vec4(TWIGS.bark, step(noise.mul(0.94).add(0.03), seen.x).mul(step(noise, seen.y)));
    m.normalNode = transformNormalToView(normalize(varying(side.mul(uv().y).mul(0.8)).add(normalize(cameraPosition.sub(positionWorld)))));
    this.light(m, TWIGS.bark, float(0), float(1));
    return m;
  }

  private foot(source: THREE.MeshStandardMaterial, from: number, to: number) {
    const m = new THREE.MeshStandardNodeMaterial({ metalness: 0, alphaTest: 0.5, polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -2 });
    const place = attribute('place', 'vec4');
    const extra = attribute('extra', 'vec4');
    const natives = tsl.uniformArray(NATIVE, 'float');
    const height = extra.x.mul(natives.element(extra.z.toInt()));
    const well = height.mul(FOOT.grow).add(FOOT.least);
    const lift = (p: N) => {
      const q = length(p).div(well);
      const turn = atan(p.y, p.x);
      const uneven = sin(turn.mul(2).add(extra.y.mul(40))).mul(0.3).add(sin(turn.mul(3).add(extra.y.mul(90))).mul(0.22)).add(0.9);
      const rim = smoothstep(0.25, 1.15, q).mul(smoothstep(1.2, FOOT.spread * 0.97, q).oneMinus());
      return rim.mul(uneven).mul(height.mul(0.009).add(0.07)).add(0.012);
    };
    const flat = positionGeometry.xz.mul(well).mul(FOOT.spread);
    m.positionNode = Fn(() => {
      const xz = place.xz.add(flat);
      return vec3(xz.x, this.terrain.surface(xz).add(lift(flat)), xz.y);
    })();
    const base = varying(Fn(() => {
      const e = 0.05;
      const slope = vec2(lift(flat.add(vec2(e, 0))).sub(lift(flat.sub(vec2(e, 0)))), lift(flat.add(vec2(0, e))).sub(lift(flat.sub(vec2(0, e))))).div(2 * e);
      return normalize(this.terrain.sampleNormal(place.xz.add(flat), float(0)).sub(vec3(slope.x, 0, slope.y)));
    })());
    const q = varying(length(positionGeometry.xz).mul(FOOT.spread));
    const xz = positionWorld.xz;
    const away = length(positionWorld.sub(cameraPosition));
    const pixel = away.mul(this.terrain.pixel);
    const mirrored = (v: N) => fract(v).mul(2).sub(1).abs();
    const grain = texture(source.normalMap!, vec2(mirrored(xz.x.div(0.8)).mul(0.056).add(0.9395), mirrored(xz.y.div(6.4)).mul(0.49).add(0.004))).rg.sub(0.5);
    const crumbs = (size: number, angle: number, long: number, wide: number, share: N) => {
      const p = vec2(xz.x.mul(Math.cos(angle)).add(xz.y.mul(Math.sin(angle))), xz.y.mul(Math.cos(angle)).sub(xz.x.mul(Math.sin(angle)))).div(size);
      const h = hash3(floor(p));
      const o = fract(p).sub(0.5).sub(h.xy.sub(0.5).mul(0.4));
      const a = h.z.mul(6.283);
      const soft = pixel.div(size).mul(0.7);
      const spot = smoothstep(soft.add(wide), float(wide).sub(soft), o.x.mul(cos(a)).add(o.y.mul(sin(a))).abs())
        .mul(smoothstep(soft.add(long), float(long).sub(soft), o.y.mul(cos(a)).sub(o.x.mul(sin(a))).abs()));
      return spot.mul(step(fract(h.x.mul(17.3).add(h.y.mul(5.1))), share)).mul(float(wide).div(soft.add(wide)));
    };
    const debris = texture(this.env.noise, xz.div(3.7));
    const strewn = smoothstep(FOOT.spread, 0.5, q).mul(fract(extra.y.mul(61)).mul(0.6).add(0.35)).mul(debris.r.mul(2));
    const litter = clamp(crumbs(0.035, 0.3, 0.36, 0.06, strewn).add(crumbs(0.052, 1.1, 0.3, 0.07, strewn.mul(0.7))).add(crumbs(0.13, 2, 0.12, 0.08, strewn.mul(0.3))), 0, 1);
    const { sky } = this.terrain.openness(xz);
    const snow = SNOW.fresh.mul(grain.x.mul(0.5).add(0.97));
    const ragged = debris.r.sub(0.5).add(debris.g.sub(0.5).mul(0.7));
    const ring = smoothstep(0.95, 0.6, q.add(ragged.mul(0.9))).mul(grain.x.mul(0.5).add(0.9));
    const mat = max(ring, smoothstep(-0.12, 0.2, ragged).mul(strewn).mul(1.4).mul(smoothstep(2.9, 0.5, q)));
    m.colorNode = vec4(mix(snow, FOOT.crumbs, max(litter, mat.min(0.91))), step(this.coverage(extra.y), smoothstep(FOOT.spread * 0.94, FOOT.spread * 0.62, q.add(ragged.mul(1.1))).mul(smoothstep(to - 1, to * 0.7, away).sub(from ? smoothstep(from - 1, from * 0.7, away) : 0))));
    m.normalNode = transformNormalToView(normalize(base.add(vec3(grain.x, 0, grain.y).mul(0.6))));
    m.roughnessNode = float(0.8);
    m.aoNode = rebound(mix(0.18, 1, smoothstep(0.2, 1.3, q)).mul(sky), SNOW.fresh.g);
    (m as N).setupLightingModel = () => new SnowLight(this.env.sunColor);
    return this.terrain.shade(m);
  }

  private cast() {
    const m = new THREE.MeshBasicNodeMaterial({ transparent: true, depthWrite: false, side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -8 });
    const place = attribute('place', 'vec4');
    const extra = attribute('extra', 'vec4');
    const natives = tsl.uniformArray(NATIVE, 'float');
    const seen = length(place.xz.sub(this.eye));
    const height = extra.x.mul(natives.element(extra.z.toInt()));
    const sun = this.env.sunDir;
    const along = positionGeometry.x;
    const across = positionGeometry.z;
    m.positionNode = Fn(() => {
      const away = normalize(sun.xz.add(1e-5)).negate();
      const pitch = max(sun.y, 0.02).div(length(sun.xz).max(0.05));
      const rise = this.terrain.quickHeight(place.xz.add(away.mul(height))).sub(place.y).div(height);
      const reach = height.div(max(pitch.add(rise), 0.2)).mul(1.15);
      const half = height.mul(widthOf(extra.y)).mul(0.14).mul(pow(clamp(along.oneMinus(), 0, 1), 0.7)).mul(sin(along.mul(19).add(extra.y.mul(50))).mul(0.22).add(1));
      const xz = place.xz.add(away.mul(along.mul(reach))).add(vec2(away.y.negate(), away.x).mul(across.mul(half.add(seen.mul(0.0006)))));
      return vec3(xz.x, this.terrain.quickHeight(xz).add(seen.mul(0.0012)).add(0.05), xz.y);
    })();
    const fade = varying(smoothstep(CAST.from * 0.75, CAST.from * 1.2, seen).mul(smoothstep(CAST.to, CAST.to * 0.7, seen)).mul(smoothstep(0.03, 0.12, sun.y)));
    const reached = varying(vec2(along, across));
    const root = smoothstep(0.28, 0, reached.x.abs());
    const lit = this.terrain.sunlit(positionWorld).mul(max(this.terrain.sunlitFar(positionWorld), root.mul(0.7)));
    m.colorNode = this.env.ambientHere.mul(mix(0.29, 0.18, root));
    m.opacityNode = fade.mul(lit).mul(smoothstep(1, 0.35, reached.y.abs())).mul(smoothstep(1, 0.6, reached.x)).mul(smoothstep(-0.22, -0.04, reached.x)).mul(0.91);
    return m;
  }

  private load(share: N, scale: N, out: N) {
    const sunward = max(dot(normalize(out.xz.add(1e-4)), SOUTH), 0);
    return clamp(share.mul(scale).sub(sunward.mul(0.36)), 0, 1);
  }

  private impostors(layout: ImpostorLayout, atlas: { albedo: THREE.Texture; normal: THREE.Texture }) {
    const g = new THREE.InstancedBufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array([-0.5, -0.5, 0, 0.5, -0.5, 0, 0.5, 0.5, 0, -0.5, 0.5, 0]), 3));
    g.setAttribute('normal', new THREE.BufferAttribute(new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1]), 3));
    g.setIndex([0, 1, 2, 0, 2, 3]);
    g.setAttribute('place', new THREE.InstancedBufferAttribute(this.place, 4));
    g.setAttribute('extra', new THREE.InstancedBufferAttribute(this.extra, 4));
    g.instanceCount = this.place.length / 4;
    const shapes = VARIANTS.map((v) => {
      const l = layout.variants[v];
      return new THREE.Vector4(l.size[0] * (v === VARIANTS[FORK] ? 1.2 : 1), l.size[1], l.centre, l.views[0][1] / layout.atlas[1]);
    });
    const tiles = VARIANTS.map((v) => new THREE.Vector4(layout.variants[v].tile[0] / layout.atlas[0], layout.variants[v].tile[1] / layout.atlas[1], 0, 0));
    const shapeArray = tsl.uniformArray(shapes, 'vec4');
    const tileArray = tsl.uniformArray(tiles, 'vec4');
    const place = attribute('place', 'vec4');
    const extra = attribute('extra', 'vec4');
    const m = new THREE.MeshStandardNodeMaterial({ metalness: 0, side: THREE.DoubleSide, alphaTest: 0.01 });
    const size = extra.x;
    const wide = widthOf(extra.y).mul(size);
    const v = extra.z.toInt();
    const shape = shapeArray.element(v);
    const tile = tileArray.element(v);
    const eye = cameraPosition.sub(place.xyz.add(vec3(0, shape.z.mul(extra.x), 0)));
    const az = atan(eye.x, eye.z).sub(place.w).div(Math.PI * 2).mul(layout.azimuths);
    const high = eye.y.div(length(eye.xz).max(1));
    const first = varying(vec4(az, smoothstep(0.18, 0.5, high), this.beyond(place, extra, 1), loadOf(extra)));
    const [azimuth, slant] = [first.x, first.y];
    const leafy = tsl.uniformArray(VARIANTS.map((name) => Number(name.startsWith('spruce'))), 'float').element(v);
    const flat = positionGeometry.xy;
    m.positionNode = Fn(() => {
      const toEye = normalize(eye);
      const right = normalize(cross(vec3(0, 1, 0), toEye));
      const up = normalize(mix(vec3(0, 1, 0), cross(toEye, right), smoothstep(0.18, 0.5, high)));
      const centre = place.xyz.add(vec3(0, shape.z.mul(size), 0));
      const world = centre.add(right.mul(flat.x.mul(shape.x).mul(wide))).add(up.mul(flat.y.mul(shape.y).mul(size)));
      const lean = leanOf(extra.y).mul(max(world.y.sub(place.y), 0));
      return select(this.beyond(place, extra, 1).lessThan(0), vec3(0, -500, 0), world.add(vec3(lean.x, 0, lean.y)));
    })();
    const second = varying(vec4(tile.xy, shape.w, shape.x.mul(wide).mul(0.5)));
    const origin = vec2(0, second.z);
    const span = second.xy;
    const card = varying(vec2(flat.x, float(0.5).sub(flat.y)));
    const across = normalize(vec2(eye.z, eye.x.negate()));
    const lop = dot(vec2(across.x.mul(cos(place.w)).sub(across.y.mul(sin(place.w))), across.x.mul(sin(place.w)).add(across.y.mul(cos(place.w)))), lopOf(extra.y));
    const figure = varying(vec4(shape.z.add(flat.y.mul(shape.y)).div(tsl.uniformArray(NATIVE, 'float').element(v)), lop, topOf(extra.y, extra.z), extra.y));
    const slim = girth(figure.x, clamp(card.x.mul(7), -1, 1).mul(figure.y), figure.w, figure.z);
    const flank = card.x.sign();
    const tier = figure.x.mul(fract(figure.w.mul(71.9)).mul(7).add(10)).add(card.x.abs().mul(2.2)).add(flank.mul(0.21)).add(figure.w.mul(19));
    const missing = step(fract(sin(floor(tier).mul(12.9).add(flank.mul(4.7)).add(figure.w.mul(311))).mul(4375.5)), thinned(figure.w).mul(0.5).add(0.06));
    const layered = mix(1, 0.85, fract(tier)).mul(mix(1, 0.62, missing));
    const at = vec2(card.x.div(mix(1, slim.mul(layered), varying(leafy))).add(0.5), card.y);
    const distance = length(positionWorld.sub(cameraPosition));
    const far = smoothstep(164, 440, distance);
    const dither = this.coverage(extra.y).toVar();
    const viewChoice = mix(dither, 0.5, far);
    const uvAt = Fn(() => {
      const k = floor(azimuth.add(viewChoice.sub(0.5).mul(0.2).add(0.5)));
      const turn = k.sub(floor(k.div(layout.azimuths)).mul(layout.azimuths));
      const column = turn.add(step(viewChoice.mul(0.2).add(0.4), slant).mul(layout.azimuths));
      return origin.add(vec2(column, 0).add(clamp(at, 0.003, 0.997)).mul(span));
    })().toVar();
    const spin = varying(vec2(cos(place.w), sin(place.w)));
    const crisp = mix(0.47, 0.68, smoothstep(90, 390, distance));
    const gradX = tsl.dFdx(card).mul(span).mul(crisp);
    const gradY = tsl.dFdy(card).mul(span).mul(crisp);
    const albedo = texture(atlas.albedo, uvAt).grad(gradX, gradY);
    const packed = texture(atlas.normal, uvAt).grad(gradX.mul(2.4), gradY.mul(2.4));
    const raw = packed.rgb.mul(2).sub(1);
    const out = normalize(vec3(raw.x.mul(spin.x).add(raw.z.mul(spin.y)), raw.y, raw.z.mul(spin.x).sub(raw.x.mul(spin.y))));
    const needled = varying(leafy);
    const white = smoothstep(0.1, 0.95, packed.a.mul(smoothstep(0.45, 1.25, this.load(float(1), first.w, out).div(BAKED_LOAD)))).mul(needled);
    const surface = mix(albedo.rgb.mul(varying(tintOf(extra).mul(mix(vec3(1), NEEDLES, leafy)))).mul(mix(vec3(1.08), vec3(0.58), card.y)).mul(mix(vec3(1), WARM, smoothstep(0.045, 0.1, albedo.g).mul(varying(warmth(extra).mul(leafy).mul(0.7))))), SNOW.old, white);
    const open = this.terrain.sunlitFar(positionWorld.add(this.env.sunDir.mul(second.w.mul(0.49))));
    m.colorNode = vec4(surface, step(dither, first.z).mul(step(fract(dither.add(0.47)), mix(albedo.a, clamp(albedo.a.sub(0.5).mul(2.2).add(0.5), 0, 1), needled).mul(step(figure.x, figure.z)).mul(max(needled, smoothstep(TWIGS.range * 0.6, TWIGS.range, distance).mul(0.55).add(0.45))))));
    m.normalNode = transformNormalToView(out);
    m.roughnessNode = mix(0.65, 1, white);
    this.light(m, surface, white.oneMinus().mul(needled), mix(1, mix(1.2, 0.75, fract(tier)), needled.mul(white.oneMinus())), open);
    m.receivedShadowPositionNode = positionWorld.add(this.env.sunDir.mul(second.w.mul(at.y).add(0.4)));
    const mesh = new THREE.Mesh(g, m);
    mesh.frustumCulled = false;
    mesh.receiveShadow = true;
    return mesh;
  }

  brush(f: Flight, side: number, now: number) {
    this.release.value.set(f.pos.x, f.pos.y + 1.65, f.pos.z, now);
    this.direction.value.set(Math.sin(f.heading), Math.cos(f.heading), side, f.speed);
  }

  shedding(depth: N) {
    const m = new THREE.MeshBasicNodeMaterial({ transparent: true, depthWrite: false, depthTest: false });
    m.fog = false;
    const shape = varying(vec4(0));
    const shade = varying(vec4(0));
    const { instanceIndex, hash, cameraProjectionMatrix, cameraViewMatrix } = tsl;
    m.vertexNode = Fn(() => {
      const age = max(this.env.time.sub(this.release.w), 0);
      const i = instanceIndex.add(this.release.w.mul(913).toUint());
      const group = i.div(9).toUint();
      const r = vec4(hash(i), hash(i.add(213)), hash(i.add(768)), hash(i.add(4117)));
      const clump = vec3(hash(group), hash(group.add(72)), hash(group.add(457)));
      const d = this.direction;
      const split = max(age.sub(clump.z.mul(0.038)), 0);
      const spread = r.xyz.sub(0.5).mul(split.mul(6.2).add(0.11));
      const ahead = clump.x.mul(2).add(1.19).add(age.mul(d.w).mul(0.29)).add(spread.z);
      const side = clump.z.mul(0.92).add(0.64).sub(age.mul(3.1)).mul(d.z).add(spread.x);
      const shift = vec2(d.x, d.y.negate()).mul(ahead).add(d.yx.mul(side));
      const drop = clump.y.mul(0.92).sub(0.23).add(spread.y).sub(age.mul(age.mul(4.9).add(1.7)));
      const p = this.release.xyz.add(vec3(shift.x, drop, shift.y));
      const view = cameraViewMatrix.mul(vec4(p, 1));
      const c = positionGeometry.xy;
      const radius = r.w.pow(3).mul(0.038).add(0.006).mul(smoothstep(0.24, 0.03, split));
      const streak = normalize(view.xy.add(vec2(0.01, 0.07)));
      const blur = length(view.xy).min(1.2).mul(d.w.min(45)).mul(0.0014);
      const offset = streak.mul(c.x.mul(radius.add(blur))).add(vec2(streak.y.negate(), streak.x).mul(c.y.mul(radius)));
      const flying = cameraProjectionMatrix.mul(vec4(view.xy.add(offset.mul(step(view.z, -0.23))), view.z, 1));
      const lens = step(162, float(instanceIndex));
      const spot = vec2(r.x.mul(0.63).add(0.36).mul(d.z), r.z.mul(1.16).sub(0.35).sub(age.mul(age).mul(1.4)));
      const aspect = cameraProjectionMatrix.element(0).x.div(cameraProjectionMatrix.element(1).y);
      const smear = c.mul(vec2(aspect, 1)).mul(r.w.pow(4).mul(0.22).add(0.019));
      const glass = vec4(spot.add(smear), 0.5, 1);
      const fade = smoothstep(0.038, 0.081, age.sub(r.z.mul(0.026))).mul(smoothstep(0.37, 0.1, age.add(r.y.mul(0.11))));
      const density = radius.div(blur.mul(0.53).add(radius).max(0.001));
      const opacity = mix(smoothstep(-0.23, -0.66, view.z).mul(density), fade.mul(0.56), lens);
      const lit = this.env.ambientHere.mul(0.68).add(this.env.sunColor.mul(r.y.mul(0.096)));
      shade.assign(vec4(lit, opacity));
      shape.assign(vec4(c, r.x, mix(view.z, 0, lens)));
      return select(lens.greaterThan(0), glass, flying);
    })();
    m.colorNode = Fn(() => {
      const noise = texture(this.env.noise, shape.xy.mul(0.09).add(shape.z));
      const edge = length(shape.xy).add(noise.r.sub(0.5).mul(0.75));
      const soft = step(0, shape.w);
      const mask = smoothstep(0.89, mix(0.27, 0.03, soft), edge);
      const clear = step(depth.sample(tsl.screenUV).r, shape.w);
      return vec4(shade.rgb.mul(noise.g.mul(0.32).add(0.88)), shade.a.mul(mask).mul(clear));
    })();
    return this.powder = particles(216, m, 9);
  }

  expose() {
    if (this.powder) this.powder.visible = true;
    this.near.expose();
    this.feet?.expose();
    this.wells?.expose();
    this.twigs?.expose();
    this.casts.expose();
  }

  update(x: number, z: number) {
    const origin = this.release.value;
    if (this.powder) this.powder.visible = this.env.time.value - origin.w < 0.37 && (origin.x - x) ** 2 + (origin.z - z) ** 2 < 32 ** 2;
    this.eye.value.set(x, z);
    this.near.update(x, z);
    this.feet?.update(x, z);
    this.wells?.update(x, z);
    this.twigs?.update(x, z);
    this.casts.update(x, z);
  }
}

function shoots(source: THREE.BufferGeometry) {
  const { position, uv } = source.attributes;
  const index = source.index!.array;
  const owner = Array.from({ length: position.count }, (_, i) => i);
  const root = (i: number): number => (owner[i] === i ? i : (owner[i] = root(owner[i])));
  const thin = (i: number) => uv.getX(i) > 0.5 && uv.getY(i) > 0.75;
  const bark = (i: number) => uv.getX(i) > 0.75 && uv.getX(i) < 0.9375 && uv.getY(i) < 0.5;
  for (let i = 0; i < index.length; i += 3) {
    owner[root(index[i])] = root(index[i + 1]);
    owner[root(index[i + 1])] = root(index[i + 2]);
  }
  const cards = new Map<number, number[]>();
  const limbs = new Map<number, number[]>();
  for (let i = 0; i < position.count; i++) {
    const set = thin(i) ? cards : bark(i) ? limbs : null;
    if (!set) continue;
    if (!set.has(root(i))) set.set(root(i), []);
    set.get(root(i))!.push(i);
  }
  const random = mulberry(613);
  const points: number[] = [], along: number[] = [], sides: number[] = [], faces: number[] = [];
  const line = (a: THREE.Vector3, b: THREE.Vector3, thick: number) => {
    const d = b.clone().sub(a).normalize();
    const n = points.length / 3;
    for (const [p, r] of [[a, thick], [b, thick * 0.45]] as const) for (const s of [-1, 1]) {
      points.push(p.x, p.y, p.z);
      along.push(d.x, d.y, d.z);
      sides.push(r, s);
    }
    faces.push(n, n + 1, n + 2, n + 1, n + 3, n + 2);
  };
  for (const ring of limbs.values()) {
    const all = ring.map((i) => new THREE.Vector3().fromBufferAttribute(position, i));
    const mean = (some: THREE.Vector3[]) => some.reduce((sum, p) => sum.add(p), new THREE.Vector3()).divideScalar(some.length);
    const farthest = (from: THREE.Vector3) => all.reduce((best, p) => (p.distanceToSquared(from) > best.distanceToSquared(from) ? p : best));
    const one = farthest(all[0]), other = farthest(one);
    const long = one.distanceTo(other);
    if (long < 0.3 || long > 3.6) continue;
    const end = (at: THREE.Vector3) => mean(all.filter((p) => p.distanceTo(at) < long * 0.09));
    line(end(one), end(other), 0.018);
  }
  for (const corners of cards.values()) {
    const rows = corners.map((i) => uv.getY(i));
    const middle = (v: number) => {
      const some = corners.filter((_, k) => Math.abs(rows[k] - v) < 0.01);
      return some.reduce((sum, i) => sum.add(new THREE.Vector3().fromBufferAttribute(position, i)), new THREE.Vector3()).divideScalar(some.length);
    };
    const base = middle(Math.max(...rows)), tip = middle(Math.min(...rows));
    const axis = tip.clone().sub(base);
    const size = axis.length();
    if (size < 0.05) continue;
    line(base, tip, 0.01);
    for (let k = 0; k < TWIGS.shoots; k++) {
      const t = (k + 0.6) / TWIGS.shoots;
      const from = base.clone().addScaledVector(axis, t);
      const out = new THREE.Vector3(random() - 0.5, random() - 0.3, random() - 0.5).cross(axis).normalize();
      line(from, from.clone().addScaledVector(axis.clone().normalize().addScaledVector(out, 0.9), size * 0.5 * (1.1 - t * 0.6)), 0.006);
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(points, 3));
  g.setAttribute('normal', new THREE.Float32BufferAttribute(along, 3));
  g.setAttribute('uv', new THREE.Float32BufferAttribute(sides, 2));
  g.setAttribute('limb', new THREE.Float32BufferAttribute(new Float32Array((points.length / 3) * 4), 4));
  g.setIndex(faces);
  return g;
}

function dish(around: number, rings: number) {
  const points: number[] = [];
  const faces: number[] = [];
  for (let i = 0; i <= rings; i++) {
    for (let k = 0; k <= around; k++) {
      const a = (k / around) * Math.PI * 2;
      const radius = 0.02 + 0.98 * (i / rings) ** 1.3;
      points.push(Math.cos(a) * radius, 0, Math.sin(a) * radius);
      if (i === rings || k === around) continue;
      const at = i * (around + 1) + k;
      faces.push(at, at + 1, at + around + 1, at + 1, at + around + 2, at + around + 1);
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(points, 3));
  g.setAttribute('normal', new THREE.Float32BufferAttribute(points.map((_, i) => (i % 3 === 1 ? 1 : 0)), 3));
  g.setIndex(faces);
  return g;
}

function strip(steps: number) {
  const points: number[] = [];
  const faces: number[] = [];
  for (let i = 0; i <= steps; i++) {
    for (const side of [-1, 0, 1]) points.push(i ? i / steps : -0.22, 0, side);
    if (i === steps) continue;
    for (const k of [i * 3, i * 3 + 1]) faces.push(k, k + 1, k + 3, k + 1, k + 4, k + 3);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(points, 3));
  g.setIndex(faces);
  return g;
}

function alone(trees: Tree[], tallest: number, room = 9, company = 19) {
  const key = (x: number, z: number) => Math.floor((x + HALF) / room) * 1000 + Math.floor((z + HALF) / room);
  const crowd = new Map<number, number>();
  for (const t of trees) crowd.set(key(t.x, t.z), (crowd.get(key(t.x, t.z)) ?? 0) + 1);
  const out: number[] = [];
  trees.forEach((t, i) => {
    if (t.height > tallest) return;
    let near = -1;
    for (const dx of [-room, 0, room]) for (const dz of [-room, 0, room]) near += crowd.get(key(t.x + dx, t.z + dz)) ?? 0;
    if (near <= company) out.push(i);
  });
  return out;
}

const BARK = (u: number, v: number) => u > 0.75 && u < 0.9375 && v < 0.5;
const LEVEL = 0.5;
const apart = (a: number[], b: number[]) => (a[0] - b[0]) ** 2 + (a[2] - b[2]) ** 2;

export function stems({ attributes: { position, uv } }: THREE.BufferGeometry) {
  const wood: number[][] = [];
  for (let i = 0; i < position.count; i++) if (BARK(uv.getX(i), uv.getY(i))) wood.push([position.getX(i), position.getY(i), position.getZ(i)]);
  const top = Math.max(...wood.map((p) => p[1]));
  const levels = Array.from({ length: Math.ceil(top / LEVEL) + 1 }, (_, k) => {
    const y = k * LEVEL;
    let reach = 0.9;
    let slice = wood.filter((p) => Math.abs(p[1] - y) < reach);
    while (slice.length < 12) slice = wood.filter((p) => Math.abs(p[1] - y) < (reach += 0.4));
    const groups: number[][][] = [];
    for (const p of slice) {
      const close = groups.filter((g) => g.some((q) => apart(p, q) < 0.09));
      for (const g of close) groups.splice(groups.indexOf(g), 1);
      groups.push([p, ...close.flat()]);
    }
    const main = Math.max(...groups.map((g) => g.length));
    return groups.filter((g) => g.length > main * 0.3).map((g) => {
      const mean = (f: (p: number[]) => number) => g.reduce((sum, p) => sum + f(p), 0) / g.length;
      const [x, h, z] = [0, 1, 2].map((a) => mean((p) => p[a]));
      const spread = mean((p) => (p[1] - h) ** 2);
      const slope = (a: number, m: number) => (spread > 0.02 ? mean((p) => (p[a] - m) * (p[1] - h)) / spread : 0);
      return { x, z, h, dx: slope(0, x), dz: slope(2, z) };
    });
  });
  return (x: number, y: number, z: number) => {
    let least = Infinity, cx = 0, cz = 0;
    for (const stem of levels[Math.min(Math.max(Math.round(y / LEVEL), 0), levels.length - 1)]) {
      const sx = stem.x + stem.dx * (y - stem.h), sz = stem.z + stem.dz * (y - stem.h);
      const far = (sx - x) ** 2 + (sz - z) ** 2;
      if (far < least) [least, cx, cz] = [far, sx, sz];
    }
    return [cx, cz];
  };
}

function sprigs(index: ArrayLike<number>, count: number) {
  const parent = Uint32Array.from({ length: count }, (_, n) => n);
  const root = (n: number) => {
    while (parent[n] !== n) n = parent[n] = parent[parent[n]];
    return n;
  };
  for (let i = 0; i < index.length; i += 3) {
    parent[root(index[i])] = root(index[i + 1]);
    parent[root(index[i + 1])] = root(index[i + 2]);
  }
  return parent.map((_, n) => root(n));
}

interface Twig { points: number[][]; box: THREE.Box3; stem: number[] }
const spot = new THREE.Vector3();
const grown = new THREE.Box3();

function crown(source: THREE.BufferGeometry, variant: number, lod: number, stem: ReturnType<typeof stems> | null) {
  const g = variant === FORK ? source.clone().scale(1.2, 1, 1.2) : new THREE.BufferGeometry();
  if (variant !== FORK) g.attributes = { ...source.attributes };
  if (variant === BROKEN) g.setAttribute('position', source.getAttribute('position').clone());
  const { uv, color, position } = g.attributes;
  const index = source.index!.array;
  const limbs = new Float32Array(position.count * 4);
  const height = NATIVE[variant];
  const spruce = VARIANTS[variant].startsWith('spruce');
  const leader = new Map<number, number>();
  const omit = new Uint8Array(position.count);
  for (let n = 0; n < position.count; n++) {
    const u = uv.getX(n), v = uv.getY(n);
    if (v > 0.75 && Math.abs(u - 0.125) < 0.01) leader.set(position.getY(n), n);
  }
  const scale = variant === FORK ? 1.2 : 1;
  const forked = variant === FORK || variant === BROKEN;
  const sprig = forked ? sprigs(index, position.count) : null;
  const twigs = new Map<number, Twig & { phase: number; gap: number }>();
  for (let n = 0; stem && forked && n < position.count; n++) {
    const x = position.getX(n) / scale, y = position.getY(n), z = position.getZ(n) / scale;
    const at = stem(x, y, z);
    const gap = Math.hypot(x - at[0], z - at[1]);
    const twig = twigs.get(sprig![n]) ?? { points: [], box: new THREE.Box3(), phase: color.getZ(n), stem: at, gap: Infinity };
    twigs.set(sprig![n], twig);
    twig.points.push([x, y, z]);
    twig.box.expandByPoint(spot.set(x, y, z));
    if (gap < twig.gap) Object.assign(twig, { stem: at, gap });
  }
  const placed = new Map<number, Twig[]>();
  for (const twig of [...twigs.values()].sort((a, b) => a.gap - b.gap)) {
    const kin = placed.get(twig.phase) ?? [];
    const near = kin.find((k) => Math.abs(k.points[0][1] - twig.points[0][1]) < 2 && grown.copy(k.box).expandByScalar(0.6).intersectsBox(twig.box) && k.points.some((p) => twig.points.some((q) => apart(p, q) + (p[1] - q[1]) ** 2 < 0.36)));
    if (near) twig.stem = near.stem;
    kin.push(twig);
    placed.set(twig.phase, kin);
  }
  for (let n = 0; n < position.count; n++) {
    const u = uv.getX(n), v = uv.getY(n);
    if (!spruce && (v < 0.5 ? u >= 0.9375 : v < 0.75 && u >= 0.5 && u < 0.875)) {
      omit[n] = 1;
      continue;
    }
    if (!spruce) {
      if (u > 0.5 && v > 0.75) omit[n] = 1;
      continue;
    }
    const y = position.getY(n);
    const [ax, az] = sprig && !BARK(u, v) ? twigs.get(sprig[n])!.stem : [position.getX(n) / scale, position.getZ(n) / scale];
    const [cx, cz] = stem!(ax, y, az);
    const x = position.getX(n) - cx * scale, z = position.getZ(n) - cz * scale;
    if (BARK(u, v)) {
      const thin = variant === BROKEN && Math.hypot(cx, cz) < 0.5 ? 1 - ramp(SNAP[0], SNAP[1], y) * 0.92 : 1;
      if (thin < 1) position.setXYZ(n, cx + x * thin, y - (1 - thin) * (Math.max(y - SNAP[0], 0) * 0.62 - 0.4 * Math.sin(x * 43 + z * 61)), cz + z * thin);
      limbs[n * 4] = x * thin;
      limbs[n * 4 + 1] = z * thin;
      limbs[n * 4 + 2] = -2;
      continue;
    }
    if (v > 0.75 && u < 0.25) {
      const middle = leader.get(y) ?? n;
      if (variant === FORK && Math.hypot(position.getX(middle), position.getZ(middle)) > 1.15) {
        omit[n] = 1;
        continue;
      }
      limbs[n * 4] = position.getX(n) - position.getX(middle);
      limbs[n * 4 + 1] = position.getZ(n) - position.getZ(middle);
      limbs[n * 4 + 2] = -1;
      continue;
    }
    const phase = color.getZ(n);
    const fill = v >= 0.75 && lod < 2;
    if (variant === FORK && (phase > (fill ? 0.61 : 0.91) || y < 1.4)) {
      omit[n] = 1;
      continue;
    }
    limbs[n * 4] = x;
    limbs[n * 4 + 1] = z;
    limbs[n * 4 + 2] = y / height;
    limbs[n * 4 + 3] = phase;
  }
  const faces: number[] = [];
  for (let i = 0; i < index.length; i += 3) {
    if (!omit[index[i]]) faces.push(index[i], index[i + 1], index[i + 2]);
  }
  g.setIndex(faces);
  g.setAttribute('limb', new THREE.BufferAttribute(limbs, 4));
  return g;
}

function timberline(trees: Tree[], terrain: Terrain, density: number) {
  const field = new Heightfield(terrain.heightMap.image.data as Float32Array);
  const tops = terrain.umbra.canopy.image.data as Float32Array;
  const cell = GRID / CANOPY;
  const random = mulberry(187);
  const belt = (cx: number, cz: number, rx: number, rz: number, tilt: number) => {
    for (let i = 0; i < rx * rz * density / (cx > 0 ? 6 : 15); i++) {
      const u = random() * 2 - 1;
      const v = random() * 2 - 1;
      const x = cx + rx * u;
      const z = cz + rz * v + tilt * u;
      const edge = drift(x, z, 83) * 0.58 + drift(x, z, 24) * 0.26;
      if (u * u + v * v > edge + 0.4 || edge < 0.23 || cleared(x, z)) continue;
      const k = Math.floor((z + HALF) / cell) * CANOPY + Math.floor((x + HALF) / cell);
      if (tops[k]) continue;
      const y = field.height(x, z);
      const rise = Math.hypot(field.height(x + 5, z) - y, field.height(x, z + 5) - y);
      if (rise > 4 || y > 1990 + edge * 72) continue;
      const height = (9 + random() * 9 + edge * 6) * (1 - ramp(1910, 2050, y) * 0.52);
      trees.push({ x, y, z, height, r: random() });
      tops[k] = y + height * 0.9;
    }
  };
  belt(-959, -1360, 1010, 152, -24);
  belt(-490, -1630, 582, 151, 41);
  belt(1260, -535, 113, 115, 98);
  belt(1173, -654, 52, 92, 39);
}

function dwarfs(terrain: Terrain) {
  const heights = terrain.heightMap.image.data as Float32Array;
  const field = new Heightfield(heights);
  const random = mulberry(1187);
  const out: Tree[] = [];
  const steep = (k: number, d: number) => Math.hypot(heights[k + d] - heights[k - d], heights[k + d * GRID] - heights[k - d * GRID]) / (2 * d);
  for (let j = 16; j < GRID - 16; j += 5) {
    for (let i = 16; i < GRID - 16; i += 5) {
      const k = j * GRID + i;
      if (steep(k, 8) < 1.2 || steep(k, 1) > 0.96) continue;
      const x = i + 0.5 - HALF + (random() - 0.5) * 9, z = j + 0.5 - HALF + (random() - 0.5) * 9;
      if (random() > Math.max(drift(x, z, 27) * 0.55 + drift(x, z, 9) * 0.45 - 0.45, 0) * 1.1 || cleared(x, z)) continue;
      out.push({ x, z, y: field.height(x, z), height: 1.1 + random() ** 2.4 * 8, r: random() });
    }
  }
  return out;
}

function saplings(trees: Tree[], terrain: Terrain, random: () => number, open: (x: number, z: number) => boolean) {
  const out: Tree[] = [];
  const field = new Heightfield(terrain.heightMap.image.data as Float32Array);
  const tops = terrain.umbra.canopy.image.data as Float32Array;
  const cell = GRID / CANOPY;
  const edge = new Set(alone(trees, Infinity, 9, 12).map((i) => trees[i]));
  for (const t of trees) {
    if (t.height < 8 || random() > (edge.has(t) ? 0.3 : 0.07)) continue;
    const turn = random() * Math.PI * 2;
    const spread = 1 + random() * 2.4;
    const [cx, cz] = [t.x + Math.cos(turn) * t.height * 0.32, t.z + Math.sin(turn) * t.height * 0.32];
    for (let k = 3 + random() * 4; k > 0; k--) {
      const a = random() * Math.PI * 2, d = spread * Math.sqrt(random()) * 1.4;
      const x = cx + Math.cos(a) * d, z = cz + Math.sin(a) * d;
      if (Math.max(Math.abs(x), Math.abs(z)) >= HALF || cleared(x, z) || !open(x, z) || tops[Math.floor((z + HALF) / cell) * CANOPY + Math.floor((x + HALF) / cell)]) continue;
      const y = field.height(x, z);
      if (Math.abs(y - t.y) < t.height * 0.4) out.push({ x, z, y, height: 1.6 + random() ** 1.5 * 4.6, r: random() * 0.9 });
    }
  }
  return out;
}

function apartFrom<T extends { t: Tree; height: number; radius: number }>(trees: T[]) {
  const cell = 8;
  const grid = new Map<number, T[]>();
  return trees.toSorted((a, b) => Number(b.t.lane ?? false) - Number(a.t.lane ?? false) || b.height - a.height).filter((a) => {
    const [i, j] = [Math.floor(a.t.x / cell), Math.floor(a.t.z / cell)];
    for (let di = -1; di <= 1 && !a.t.lane; di++) {
      for (let dj = -1; dj <= 1; dj++) {
        for (const b of grid.get((i + di) * 4096 + j + dj) ?? []) if (Math.hypot(a.t.x - b.t.x, a.t.z - b.t.z) < (a.radius + b.radius) * ROOM) return false;
      }
    }
    const k = i * 4096 + j;
    if (!grid.has(k)) grid.set(k, []);
    grid.get(k)!.push(a);
    return true;
  });
}

function slender(height: number, age: number, r: number) {
  const [from, to] = height < 6.5 ? (r < 0.65 ? [1.1, 1.8] : [1.8, 2.7]) : r < 0.18 ? [3.6, 4.4] : r < 0.6 - age * 0.15 ? [2.6, 3.3] : [1.9, 2.5];
  return from + ((r * 37) % 1) * (to - from);
}

function pick(t: Tree, height: number, age: number, r: number) {
  if (t.y < 1330 && r < 0.05 && t.height > 5) return 5;
  if (height > 6 && t.r > 0.975 - 0.25 * Math.max(drift(t.x + 900, t.z, 70) - 0.55, 0)) return height > 10 ? 10 : 4;
  if (height > 13.5) return pickOf(r, age > 0.6 ? [[6, 0.16], [0, 0.5], [8, 0.7], [7, 0.86], [3, 1]] : [[0, 0.42], [1, 0.52], [8, 0.72], [3, 0.88], [7, 1]]);
  if (height > 9.5) return pickOf(r, [[1, 0.16], [3, 0.5], [7, 0.7], [8, 0.86], [0, 1]]);
  if (height > 6.8) return pickOf(r, [[3, 0.58], [2, 0.78], [9, 1]]);
  return pickOf(r, [[2, 0.42], [9, 0.76], [3, 1]]);
}

const pickOf = (r: number, shares: [number, number][]) => shares.find(([, upTo]) => r < upTo)![0];
