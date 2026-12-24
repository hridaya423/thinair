import * as THREE from 'three/webgpu';
import { eased, hash3, rebound, shared, SNOW, tsl, type N } from '../core/tsl';
import type { Environment } from './env';
import { GRID, HALF, type Heightfield } from './heightfield';
import { frozen, mirror } from './ice';
import { cliff } from './rock';
import { penumbra, SnowLight } from './snowlight';
import { LOAD_METRES, PISTE_BOX, Snowpack } from './snowpack';
import type { Tracks } from './tracks';
import { floatTexture, Umbra } from './umbra';
import { wear } from './wear';
import { WIND_DIR, WIND_SPEED } from './wind';

const {
  abs, Break, cameraPosition, clamp, context, cos, dFdx, dFdy, dot, exp, exp2, float, Fn, floor, fract, If, instanceIndex, int, ivec2, length, log2,
  Loop, max, mix, normalize, positionLocal, positionWorld, pow, select, sin, smoothstep, sqrt, step, texture, textureLoad, transformNormalToView,
  uniformArray, vec2, vec3, vec4,
} = tsl;

const DEEP = 0.5;
const GRAIN = 0.3;
const TOOTH = 0.052; // metres across a ridge in freshly groomed snow
const SWATH = 88 * TOOTH;
const CREST = [[0.045, 0.01], [0.1, 0.018], [0.2, 0.03], [0.36, 0.05]];
const SKEW = 1.1;
const SKYLIT = 0.6;
const SHADED = 0.8;
const PATH = vec3(0.86, 0.84, 0.8);
const SILT = vec3(0.77, 0.72, 0.63);
const TOP = 0.06;
const LOW = -0.075;
const STEPS = 24;
const ECHO = 64;
const FINE = 4;
const QUARTERS = [[-1, -1], [1, -1], [-1, 1], [1, 1]] as const;
const ASIDE = Math.PI / 4 + 0.06;
const STILL = new THREE.Matrix4();
const upright = new THREE.Vector3();
const middle = new THREE.Vector3();
const inverse = new THREE.Quaternion();
const corners = QUARTERS.map(() => new THREE.Vector3());

const turn = (v: N) => vec2(v.x.mul(0.62).sub(v.y.mul(0.785)), v.x.mul(0.785).add(v.y.mul(0.62)));
const back = (v: N) => vec2(v.x.mul(0.62).add(v.y.mul(0.785)), v.y.mul(0.62).sub(v.x.mul(0.785)));
const still = (v: N, from: number, to: number) => v.mul(smoothstep(from, to, length(v)));

export interface TerrainTextures {
  ground: THREE.DataArrayTexture;
  snow: THREE.DataArrayTexture;
  noise: THREE.Texture;
  rock: THREE.DataArrayTexture;
  rockNormal: THREE.DataArrayTexture;
  piste: THREE.Texture;
}

const PISTE = vec4(...PISTE_BOX);

interface TerrainQuality {
  cells: number;
  levels: number;
  base: number;
  normals: number;
  relief: [reach: number, share: number];
}

export const CRUST = 0;
export const WIND = 1;
const DRIFT = 2;
export const CHOP = 3;
const TROD = 4.6;
const HEAVE = 9.7;

const where = (gate: N, make: () => N, rest: N = vec4(0.5)): N => Fn(() => {
  const out = rest.toVar();
  If(gate, () => {
    out.assign(make());
  });
  return out;
})();

export class Terrain {
  readonly rings: THREE.InstancedMesh[];
  readonly core: THREE.Mesh;
  readonly heightMap: THREE.DataTexture;
  readonly normalMap: THREE.RenderTarget;
  readonly umbra: Umbra;
  readonly snowpack: Snowpack;
  readonly pixel = shared(0.0012);
  readonly near = shared(300);
  readonly driftSources: number[] = [];
  readonly rolls: number[] = [];

  private readonly origins: THREE.Vector4[] = [];
  private readonly originNode: N;

  constructor(readonly field: Heightfield, canopy: Float32Array, readonly env: Environment, readonly maps: TerrainTextures, readonly quality: TerrainQuality, readonly tracks: Tracks, private readonly rich: boolean, distances: Float32Array) {
    this.heightMap = floatTexture(field.heights, GRID);
    this.normalMap = new THREE.RenderTarget(quality.normals, quality.normals, {
      type: THREE.HalfFloatType, format: THREE.RGBAFormat, depthBuffer: false, generateMipmaps: true,
      minFilter: THREE.LinearMipmapLinearFilter, magFilter: THREE.LinearFilter, anisotropy: 8,
    });
    this.umbra = new Umbra(this.heightMap, canopy, env);
    const { cells, levels, base } = quality;
    for (let i = 0; i < levels; i++) this.origins.push(new THREE.Vector4(0, 0, base * 2 ** i, i));
    this.originNode = uniformArray(this.origins, 'vec4');
    const material = this.material();
    this.core = new THREE.Mesh(grid(cells, false), material);
    this.core.frustumCulled = false;
    this.core.receiveShadow = true;
    this.rings = ringed(cells, this.ringMaterial(material), levels - 1);
    const ground = maps.ground.image as { data: Uint8Array; width: number };
    this.snowpack = new Snowpack(ground, maps.piste.image as { data: Uint16Array; width: number; height: number });
    const old = wear(field, ground.data, ground.width, distances);
    tracks.lay(old.ends, old.form);
  }

  echo() {
    const rings = ringed(ECHO, this.plain(this.originNode.element(instanceIndex.add(1))), this.quality.levels - 1);
    const group = new THREE.Group().add(new THREE.Mesh(grid(ECHO, false), this.plain(this.originNode.element(int(0)))), ...rings);
    for (const o of group.children) o.frustumCulled = false;
    return group;
  }

  private swell(xz: N, open: N, level: boolean) {
    const a = dot(xz, vec2(...WIND_DIR));
    const c = dot(xz, vec2(-WIND_DIR[1], WIND_DIR[0]));
    const at = (u: number, v: number) => {
      const t = texture(this.maps.noise, vec2(a.div(u), c.div(v)));
      return (level ? t.level(0) : t) as N;
    };
    const lift = at(130, 46).r.sub(0.5).mul(0.3).add(at(41, 15).g.sub(0.5).mul(0.12));
    const fade = smoothstep(120, 55, length(xz.sub(cameraPosition.xz)));
    return clamp(lift, -0.13, 0.13).mul(open).mul(fade);
  }

  readonly sampleHeight = Fn(([xz]: N[]) => {
    const p = clamp(xz.add(HALF - 0.5), 1, GRID - 3);
    const i = floor(p);
    const f = p.sub(i);
    const g = f.oneMinus();
    const w0 = g.mul(g).mul(g).div(6);
    const w1 = f.mul(f).mul(f).mul(3).sub(f.mul(f).mul(6)).add(4).div(6);
    const w2 = g.mul(g).mul(g).mul(3).sub(g.mul(g).mul(6)).add(4).div(6);
    const w3 = f.mul(f).mul(f).div(6);
    const wx = [w0.x, w1.x, w2.x, w3.x];
    const wy = [w0.y, w1.y, w2.y, w3.y];
    const c = ivec2(i);
    let sum: N = float(0);
    for (let r = 0; r < 4; r++) {
      let row: N = float(0);
      for (let k = 0; k < 4; k++) row = row.add(textureLoad(this.heightMap, c.add(ivec2(k - 1, r - 1)), int(0)).r.mul(wx[k]));
      sum = sum.add(row.mul(wy[r]));
    }
    return sum;
  });

  readonly quickHeight = Fn(([xz]: N[]) => {
    const p = clamp(xz.add(HALF - 0.5), 1, GRID - 3);
    const i = floor(p);
    const f = p.sub(i);
    const c = ivec2(i);
    const at = (x: number, y: number) => textureLoad(this.heightMap, c.add(ivec2(x, y)), int(0)).r;
    return mix(mix(at(0, 0), at(1, 0), f.x), mix(at(0, 1), at(1, 1), f.x), f.y);
  });

  readonly sampleNormal = (xz: N, level?: N) => {
    const g = (texture(this.normalMap.texture, xz.add(HALF).div(GRID), level) as N).rg;
    return normalize(vec3(g.x, 1, g.y));
  };

  openness(xz: N) {
    const at = xz.add(HALF).div(GRID);
    const trees = texture(this.ground, at).depth(0).b;
    const sky = texture(this.ground, at).depth(1).r.mul(0.65).add(0.35).mul(trees.mul(0.45).oneMinus());
    return { trees, sky: mix(sky, 1, this.env.probes.known(xz)) };
  }

  get sunlit() {
    return this.umbra.sunlit;
  }

  throughSnow(rim: N) {
    const forward = dot(normalize(positionWorld.sub(cameraPosition)), this.env.sunDir).max(0);
    return this.env.sunColor.mul(this.sunlit(positionWorld)).mul(rim).mul(forward.pow(4)).mul(vec3(0.17, 0.13, 0.09));
  }

  shade<M extends THREE.Material>(m: M) {
    (m as N).sunlightNode = Fn(([shadow]: N[]) => shadow.mul(this.sunlit(positionWorld)));
    return m;
  }

  readonly sunlitFar = Fn(([world]: N[]) => {
    const blocker = texture(this.umbra.map.texture, world.xz.add(HALF).div(GRID), 0).g;
    const open = smoothstep(blocker.sub(2), blocker.add(2), world.y.add(1.2));
    return mix(1, open, smoothstep(this.near.mul(0.7), this.near.mul(0.95), length(world.sub(cameraPosition))));
  });

  private placed(origin: N, cells = this.quality.cells) {
    const spacing = origin.z.mul(this.quality.cells / cells);
    const extent = float(cells / 2);
    const local = positionLocal.xz;
    const reach = max(abs(local.x), abs(local.y)).div(extent);
    const morph = smoothstep(0.72, 0.94, reach);
    const snapped = floor(local.div(2)).mul(2);
    const p = mix(local, snapped, morph);
    return { xz: clamp(p.mul(spacing).add(origin.xy), 2 - HALF, HALF - 2), cell: spacing.mul(morph.add(1)) };
  }

  private readonly meanHeight = Fn(([xz, cell]: N[]) => {
    const sum = float(0).toVar();
    for (let x = -1; x <= 1; x++) for (let y = -1; y <= 1; y++) sum.addAssign(this.quickHeight(xz.add(vec2(x, y).mul(cell.sub(FINE).div(3)))));
    return sum.div(9);
  });

  private shape(material: THREE.MeshStandardNodeMaterial, origin: N) {
    const { xz, cell } = this.placed(origin);
    material.positionNode = Fn(() => {
      const y = float(0).toVar();
      If(cell.greaterThan(FINE), () => {
        y.assign(this.meanHeight(xz, cell));
      }).Else(() => {
        y.assign(this.surface(xz));
      });
      return vec3(xz.x, y, xz.y);
    })();
  }

  get ground() {
    return this.maps.ground;
  }

  get snow() {
    return this.maps.snow;
  }

  snowLoad(xz: N, level: number): N {
    return (texture(this.ground, xz.add(HALF).div(GRID)).depth(1).level(level) as N).b.mul(LOAD_METRES);
  }

  surface(xz: N): N {
    const y = this.sampleHeight(xz);
    return this.rich ? y.add(this.snowLift(xz)) : y;
  }

  snowLift(xz: N): N {
    if (!this.rich) return float(0);
    const uv = xz.add(HALF).div(GRID);
    const mask = texture(this.maps.ground, uv).depth(0).level(0) as N;
    const ice = (texture(this.maps.ground, uv).depth(1).level(0) as N).g;
    const open = mask.g.oneMinus().mul(ice.oneMinus()).mul(smoothstep(0.02, 0.25, mask.r).oneMinus());
    return this.swell(xz, open, true);
  }

  private ringMaterial(core: THREE.MeshStandardNodeMaterial) {
    const m = core.clone() as THREE.MeshStandardNodeMaterial;
    this.dress(m);
    this.shape(m, this.originNode.element(instanceIndex.add(1)));
    return m;
  }

  private material() {
    const m = new THREE.MeshStandardNodeMaterial({ metalness: 0 });
    this.dress(m);
    this.shape(m, this.originNode.element(int(0)));
    return m;
  }

  private plain(origin: N) {
    const m = new THREE.MeshStandardNodeMaterial({ metalness: 0, roughness: 0.8 });
    const uv = positionWorld.xz.add(HALF).div(GRID);
    const rock = smoothstep(0.35, 0.62, (texture(this.maps.ground, uv).depth(0) as N).r);
    m.colorNode = mix(SNOW.fresh, vec3(0.34, 0.32, 0.29), rock).mul(mix(0.35, 1, this.sunlit(positionWorld)));
    m.normalNode = transformNormalToView(this.sampleNormal(positionWorld.xz));
    const { xz } = this.placed(origin, ECHO);
    m.positionNode = vec3(xz.x, this.sampleHeight(xz), xz.y);
    return m;
  }

  private dress(m: THREE.MeshStandardNodeMaterial) {
    if (this.rich) (m as N).contextNode = context({ shadowFilter: penumbra(this.env.frame) });
    const { maps, env, rich } = this;
    const world = positionWorld;
    const xz = world.xz;
    const uv = xz.add(HALF).div(GRID);
    const mask = texture(maps.ground, uv).depth(0);
    const sky = texture(maps.ground, uv).depth(1);
    const base = this.sampleNormal(xz);
    const distance = length(world.sub(cameraPosition));
    const view = normalize(cameraPosition.sub(world));
    const near = smoothstep(120, 12, distance);
    const mid = smoothstep(700, 60, distance);
    const far = smoothstep(40, 260, distance).mul(smoothstep(5200, 1800, distance));
    const sun = env.sunDir;
    const day = smoothstep(4.1, 6.2, env.sunEl);
    const highSun = smoothstep(8.7, 15.3, env.sunEl);
    const mouth = tsl.varying(smoothstep(999, 994, world.x).mul(smoothstep(978, 984, world.x))
      .mul(smoothstep(-615, -653, world.z)).mul(smoothstep(-668, -663, world.z)));

    const facing = max(dot(view, base), 0.06);
    const pixel = distance.mul(this.pixel).max(0.0003);
    const footprint = pixel.div(facing);
    const ex = dFdx(xz);
    const ey = dFdy(xz);
    const frame = { world, xz, uv, mask, sky, base, distance, view, near, mid, far, sun, day, facing, pixel, footprint, ex, ey };
    const cover = this.cover(frame);
    const { ragged, line, across, inside, road, groomed, ice, slow, patch, fine, scraped, streets, crusted, wild, lee } = cover;
    const grained = this.grained({ ...frame, ...cover });
    const { hit, selfShadow, track, icy, tex, lightDir, frontal, chopTilt, heaveTilt, beaten } = grained;
    const waves = this.waves({ ...frame, ...cover, ...grained });
    const { slab, broad, lumpy, micro, gentle } = waves;
    const { leaning, face, stone, cut, rock } = this.crag({ ...frame, ...cover });
    const { sculpted, debris, rill, field, trench, hollow, steep, reliefLight, skyRelief, shade, cavity } = this.weather({ ...frame, ...cover, ...grained, ...waves, load: sky.b.mul(LOAD_METRES) });

    const traced = env.probes.known(xz);
    const { litter, pack } = this.paint({ hit, distance, footprint, slow, patch, fine, tex, ragged, mask, streets, track, trench, hollow, rill, debris, wild, groomed, scraped, beaten, road, inside, marked: line.a, near, mid, traced });

    const comb = this.corduroy(line, across, inside, road, track, slow, patch, fine, scraped, distance);
    const sheet = { world, view, icy };
    const mirrored = mirror(this, env, maps, sheet, back(slab.rg.sub(0.5)));

    const litterIce = mix(litter, frozen(maps.noise, sheet, base, footprint, patch), icy);
    const bare = rock.oneMinus().mul(icy.oneMinus());
    const albedo = mix(litterIce.mul(field.pack), stone, rock);

    const bared = rock.oneMinus().mul(icy.mul(0.96).oneMinus());
    const wide = broad.mul(wild.mul(0.45).add(0.4)).add(heaveTilt).add(lumpy).add(rich ? gentle() : vec2(0)).add(chopTilt.mul(DEEP)).sub(still(track.xy, 0.03, 0.17).mul(frontal)).mul(bared);
    const relief = wide.add(still(chopTilt.mul(1 - DEEP).add(micro).add(sculpted), 0.05, 0.24).add(comb.xy).mul(bared)).toVar();
    const cliffTilt = face.element(1).mul(cut.oneMinus());
    const lifted = steep.mul(-0.7).add(1);
    const bent = normalize(base.add(vec3(relief.x, 0, relief.y).mul(lifted)).add(cliffTilt));
    const quiet = wide.add(comb.xy.mul(bared).mul(0.39));
    const calm = normalize(base.add(vec3(quiet.x, 0, quiet.y)).add(cliffTilt));

    m.normalNode = transformNormalToView(bent);
    const polish = max(max(scraped, pack.mul(-4)), crusted.mul(wild).mul(0.76)).mul(beaten.mul(0.9).oneMinus()).max(field.lustre);
    m.roughnessNode = mix(mix(mix(mix(0.8, 0.72, groomed), 0.44, polish).add(tex.b.sub(0.4).mul(0.3)), mix(0.6, 0.04, smoothstep(0.3, 0.9, icy)), ice), 0.9, rock);
    const valley = (texture(maps.ground, uv).depth(1).level(3) as N).r;
    const open = mix(sky.r, sky.r.div(valley.max(0.1)).min(1), traced);
    const bounce = eased(dot(mix(calm.xz, bent.xz, groomed.mul(0.5).add(0.5)), lightDir), 0.46, 0.2).mul(mix(1.45, mix(SKEW, 2.1, groomed), day)).mul(lifted).mul(bare).mul(traced.mul(0.15).oneMinus()).add(1);
    const craggy = clamp(bent.y.sub(base.y), -0.4, 0.5).mul(2.6).add(1.5).mul(face.element(2).z.mul(0.6).oneMinus());
    m.aoNode = mix(open, rebound(open, float(0.9)), bare).mul(mask.b.mul(mix(0.45, 0.08, traced)).oneMinus()).mul(mix(1, cavity, bare)).mul(bounce).mul(skyRelief.mul(mix(SKYLIT, SHADED, day)).mul(bare).add(1)).mul(mix(1, craggy, rock));

    const glint = this.crystals({ distance, view, bent, sun, highSun, hit }).mul(bare).mul(scraped.mul(0.6).oneMinus()).mul(2.6);
    m.receivedShadowPositionNode = world.add(vec3(0, field.lift.mul(bare), 0));
    const direct = reliefLight.mul(1.54).sub(hollow.mul(0.39)).mul(day).sub(trench.mul(0.16).mul(groomed)).add(field.light).sub(shade.mul(0.89)).mul(bare).add(1).max(0.04).mul(face.element(2).z.oneMinus());
    (m as N).setupLightingModel = () => new SnowLight(env.sunColor, selfShadow.mul(direct), glint.mul(drift.oneMinus()).add(drift.mul(forward).mul(0.16)), icy, transformNormalToView(calm), transformNormalToView(base));

    const drift = this.blowing({ xz, lee, view, base, distance }).mul(rock.mul(0.5).oneMinus()).mul(face.element(2).y.oneMinus()).mul(0.4);
    const air = world.add(vec3(leaning.x, 0, leaning.z).mul(smoothstep(0.97, 0.7, leaning.y)).mul(26));
    const lit = this.sunlit(air);
    const forward = pow(clamp(dot(view.negate(), sun), 0, 1), 6).mul(1.6).add(0.62);
    const gleam = clamp(dot(bent, vec3(0, 0.33, -0.944)), 0, 1).mul(patch.r.mul(0.5).add(0.75));
    const spill = mouth.mul(smoothstep(-662, -650, world.z)).mul(gleam.mul(1.1).add(0.05));
    m.emissiveNode = mirrored.mul(drift.oneMinus()).add(env.ambientUp.mul(vec3(1.12, 1, 0.86)).mul(spill).mul(albedo));
    m.colorNode = vec4(mix(albedo.mul(comb.z.mul(bared).add(1)), SNOW.fresh, drift), 1);
    (m as N).sunlightNode = Fn(([shadow]: N[]) => {
      const penumbra = smoothstep(-656, -664, world.z.add(ragged.mul(3)).add(line.r.mul(0.11)));
      return shadow.mul(mouth.oneMinus()).add(mouth.mul(penumbra)).mul(lit).mul(this.sunlitFar(air));
    });
  }

  private cover({ world, xz, uv, mask, sky, near }: Record<string, N>): Record<string, N> {
    const { maps } = this;
    const ragged = (texture(maps.noise, xz.div(6.5)) as N).r.sub(0.5).mul(1.1).add((texture(maps.noise, xz.div(1.9).add(0.4)) as N).g.sub(0.5).mul(0.5));
    const { line, across, beside, inside } = this.course(xz);
    const road = smoothstep(-0.15, 0.9, inside).mul(line.a.min(1));
    const groomed = max(road, smoothstep(0.3, 0.7, mask.g.add(ragged.mul(mask.g.mul(mask.g.oneMinus()).mul(4).min(1)))));
    const ice = smoothstep(0.3, 0.7, sky.g.add(ragged.mul(0.45).mul(sky.g.mul(sky.g.oneMinus()).mul(4).min(1))));
    const slow = texture(maps.noise, xz.div(61)) as N;
    const patch = texture(maps.noise, xz.div(17).add(0.31)) as N;
    const fine = texture(maps.noise, xz.div(4.3).add(0.73)) as N;

    const scraped = smoothstep(0.6, 0.82, texture(maps.noise, turn(xz).div(vec2(23, 9)).add(0.57)).r.add(fine.g.sub(0.5).mul(0.3))).mul(groomed);
    const streets = texture(maps.ground, uv).depth(2);
    const settled = smoothstep(0.35, 0.7, patch.g.add(fine.g.sub(0.5).mul(0.3))).mul(0.224).add(0.65);
    const crusted = smoothstep(0.52, 0.58, slow.r.add(patch.r.sub(0.5).mul(0.4)));
    const packed = step(0.5, groomed);
    const trodden = smoothstep(0.3, 0.55, slow.g.mul(0.5).add(patch.b.mul(0.35)).add(fine.r.mul(0.15))).mul(0.88).add(0.14);
    const shore = smoothstep(1208, 1179, world.y).mul(near);
    const wild = groomed.oneMinus();
    const loose = wild.greaterThan(0.002);
    const churn = trodden.mul(smoothstep(110, 6, beside).mul(0.55).add(0.35)).mul(ice.mul(0.48).oneMinus()).mul(wild);
    const lee = vec2(dot(xz, vec2(...WIND_DIR)), dot(xz, vec2(-WIND_DIR[1], WIND_DIR[0])));
    const scour = texture(maps.noise, lee.div(vec2(13, 2.6))) as N;
    const drifted = (texture(maps.noise, xz.div(97)) as N).bias(1.5).r
      .add((texture(maps.noise, lee.div(vec2(43, 17))) as N).bias(1.2).g.sub(0.5).mul(0.52))
      .add(scour.g.sub(0.5).mul(0.26))
      .add(smoothstep(0.98, 0.5, (texture(maps.ground, uv).depth(1).level(5) as N).g).mul(0.33));
    const exposed = ice.mul(smoothstep(0.6, 0.43, drifted));
    return { ragged, line, across, beside, inside, road, groomed, ice, slow, patch, fine, scraped, streets, settled, crusted, packed, shore, wild, loose, churn, lee, scour, exposed };
  }

  private grained({ xz, mask, base, distance, view, sun, facing, pixel, ex, ey, ragged, line, inside, groomed, settled, crusted, packed, wild, loose, churn, exposed }: Record<string, N>): Record<string, N> {
    const { maps } = this;
    const reliefMip = log2(pixel.mul(1024 * 0.56).div(sqrt(facing))).toVar();
    const chop = (p: N) => texture(maps.snow, p.div(TROD)).depth(CHOP).level(reliefMip.sub(Math.log2(TROD))) as N;

    const scale = select(packed.greaterThan(0.5), float(1 / 1.6), select(crusted.greaterThan(0.5), float(1 / 2.1), float(1 / 2.7)));
    const layer = select(packed.greaterThan(0.5), int(DRIFT), select(crusted.greaterThan(0.5), int(CRUST), int(WIND)));
    const grain = (p: N) => texture(maps.snow, turn(p).mul(scale)).depth(layer).grad(turn(ex).mul(scale), turn(ey).mul(scale)) as N;
    const edgeWear = smoothstep(1.72, 0.83, abs(inside).add(ragged.mul(0.3))).mul(line.a.min(1));
    const mip = (size: N) => log2(pixel.mul(size).mul(1024)).max(0).toVar();
    const fineMip = mip(scale);
    const chopMip = mip(float(1 / TROD));
    const height = (p: N, trackHeight: N) => {
      const g = (texture(maps.snow, turn(p).mul(scale)).depth(layer).level(fineMip) as N).b;
      const c = where(loose, () => texture(maps.snow, p.div(TROD)).depth(CHOP).level(chopMip) as N).b;
      const drifted = g.sub(0.55).mul(select(crusted.greaterThan(0.5), float(0.022), float(0.036)));
      return mix(drifted, g.sub(0.5).mul(0.01), groomed).add(c.sub(0.5).mul(churn).mul(0.06)).add(trackHeight);
    };
    const [reliefReach, share] = this.quality.relief;
    const depth = reliefReach ? smoothstep(reliefReach, reliefReach * 0.55, distance).mul(exposed.oneMinus()).mul(smoothstep(0.02, 0.3, mask.r).oneMinus()).mul(smoothstep(0.045, 0.012, pixel)) : float(0);
    const solid = smoothstep(9, 6.5, distance);
    const relieved = this.relieved({ xz, depth, pixel, solid, view, base, facing, sun }, height, share).toVar();
    const hit = relieved.xy;
    const selfShadow = relieved.z;

    const track = this.tracks.surface(mix(xz, hit, solid), ex, ey);
    const icy = exposed.mul(smoothstep(0.032, 0.002, track.b));
    const tex = grain(hit);
    const trod = where(loose, () => chop(hit));
    const heap = (p: N) => texture(maps.snow, turn(p).div(HEAVE).add(0.37)).depth(CHOP).level(reliefMip.sub(Math.log2(HEAVE))) as N;
    const heaved = where(loose, () => heap(xz));
    const lightDir = normalize(sun.xz.add(1e-5));
    const rise = dot(base, sun).max(0.025).div(base.y.max(0.4).mul(length(sun.xz).max(0.1)));
    const bite = smoothstep(0.4, 0.9, rise).mul(0.95).add(1);
    const frontal = smoothstep(0.4, 0.9, rise).mul(1.5).add(1);
    const stirred = churn.mul(0.57).add(0.41).mul(settled).add(edgeWear.mul(0.42)).mul(heaved.b.mul(0.46).add(0.79)).min(1.25)
      .mul(bite.mul(0.85)).mul(wild);
    const chopTilt = trod.rg.sub(0.5).mul(3.4).mul(stirred);
    const heaveTilt = back(heaved.rg.sub(0.5)).mul(1.42).mul(stirred);
    const wildGain = crusted.mul(-0.42).add(1.08);
    const grainTilt = back(tex.rg.sub(0.5).mul(2)).mul(mix(wildGain.mul(settled), GRAIN, groomed));
    const beaten = smoothstep(0.06, 0.67, track.a);
    return { chop, depth, relieved, hit, selfShadow, track, icy, tex, trod, heap, heaved, lightDir, rise, bite, frontal, stirred, chopTilt, heaveTilt, grainTilt, beaten };
  }

  private waves({ xz, mask, distance, near, mid, far, fine, wild, hit, icy, bite, grainTilt }: Record<string, N>): Record<string, N> {
    const { maps, rich } = this;
    const slab = texture(maps.snow, turn(xz).div(11.3).add(0.19)).depth(WIND);
    const swell = texture(maps.snow, turn(xz).div(83).add(0.61)).depth(WIND);
    const fluted = rich ? texture(maps.snow, xz.div(236).add(0.23)).depth(WIND) : vec4(0.5);
    const broad = back(slab.rg.sub(0.5)).mul(mid.mul(0.12)).add(back(swell.rg.sub(0.5)).mul(far.mul(0.95))).add(fluted.rg.sub(0.5).mul(far.mul(0.75)));
    const lumpy = !rich ? vec2(0) : back((texture(maps.snow, turn(hit).div(3.7).add(0.43)).depth(WIND) as N).rg.sub(0.5)).mul(wild.mul(near).mul(0.4)).add(back((texture(maps.snow, turn(hit).div(1.9).add(0.71)).depth(DRIFT) as N).rg.sub(0.5)).mul(wild.mul(near).mul(smoothstep(0.35, 0.65, fine.r)).mul(0.7)));
    const micro = grainTilt.mul(near).mul(bite);
    const gentle = Fn(() => {
      const out = vec2(0).toVar();
      If(distance.lessThan(120), () => {
        const open = wild.mul(icy.oneMinus()).mul(smoothstep(0.02, 0.25, mask.r).oneMinus());
        const here = this.swell(xz, open, false);
        out.assign(vec2(this.swell(xz.add(vec2(0.6, 0)), open, false).sub(here), this.swell(xz.add(vec2(0, 0.6)), open, false).sub(here)).div(-0.6));
      });
      return out;
    });
    return { slab, swell, broad, lumpy, micro, gentle };
  }

  private crag({ xz, mask, base, distance, line, inside }: Record<string, N>): Record<string, N> {
    const { maps } = this;
    const breakup = texture(maps.noise, xz.div(38)).g.sub(0.5).mul(0.55).add(texture(maps.noise, xz.div(9)).g.sub(0.5).mul(0.3));
    const leaning = this.sampleNormal(xz, log2(distance.div(160).max(1)).add(0.5).max(3.45));
    const above = () => this.sampleNormal(xz.sub(normalize(leaning.xz.add(1e-5)).mul(11)), float(3.45)).y;
    const face = cliff(maps, base, leaning, above, smoothstep(0.35, 0.62, mask.r.add(breakup.mul(smoothstep(0.02, 0.3, mask.r)))), mask.a.oneMinus(), inside, line.a).toVar();
    const stone = face.element(0);
    const cut = smoothstep(-2.5, -0.2, inside).mul(line.a.min(1)).mul(face.element(2).y.oneMinus());
    const rock = face.element(2).x.mul(cut.oneMinus()).toVar();
    return { leaning, face, stone, cut, rock };
  }

  private weather({ xz, uv, mask, distance, view, near, mid, day, pixel, footprint, ex, ey, beside, groomed, slow, patch, fine, shore, wild, loose, churn, lee, scour, chop, depth, relieved, hit, track, tex, trod, heap, heaved, lightDir, rise, stirred, chopTilt, heaveTilt, slab, swell, micro, load, icy }: Record<string, N>): Record<string, N> {
    const { maps, env } = this;
    const rippled = texture(maps.snow, vec2(dot(hit, vec2(...WIND_DIR)).div(3.1), dot(hit, vec2(-WIND_DIR[1], WIND_DIR[0])).div(1.15))).depth(WIND) as N;
    const ripple = rippled.rg.sub(0.5);
    const blown = shore.mul(smoothstep(0.32, 0.7, scour.r).mul(0.91).add(0.36)).mul(groomed.mul(0.62).oneMinus());
    const sculpted = vec2(ripple.x.mul(WIND_DIR[0] * 0.37).sub(ripple.y.mul(WIND_DIR[1])), ripple.x.mul(WIND_DIR[1] * 0.37).add(ripple.y.mul(WIND_DIR[0]))).mul(wild.mul(near).mul(smoothstep(0.3, 0.7, patch.r).mul(0.5).add(0.35)).add(blown));
    const history = texture(this.normalMap.texture, uv) as N;
    const debris = history.b.max(0);
    const rill = history.b.negate().max(0);
    const field = this.hillside({ beside, distance, day, slow, patch, footprint, lee, lightDir, rise, heaved, swell, mask, debris, rill, load, wild, icy, imprint: history.a.sub(1).max(0) });
    const trench = clamp(track.b.negate().div(0.035), 0, 1)
      .mul(day.mul(smoothstep(13.6, 11.7, env.sunEl)).mul(-0.42).add(1));
    const hollow = smoothstep(0.59, 0.1, trod.b.mul(0.7).add(heaved.b.mul(0.3))).mul(churn);
    const shelf = scour.g.add(rippled.b.sub(0.5).mul(0.21)).add(fine.b.sub(0.5).mul(0.16));
    const ledge = smoothstep(0.49, 0.55, shelf).sub(smoothstep(0.55, 0.585, shelf));
    const plate = smoothstep(0.54, 0.59, shelf).sub(0.5).mul(0.16).sub(ledge.mul(0.18)).mul(blown);
    const resolved = smoothstep(0.16, 0.027, pixel);
    const chips = trod.b.sub(0.47).mul(stirred.mul(0.42)).add(tex.b.sub(0.43).mul(0.16).mul(wild));
    const rake = dot(chopTilt.add(micro).add(sculpted).sub(track.xy).mul(wild), lightDir);
    const clumps = dot(heaveTilt, lightDir).mul(1.47).mul(smoothstep(0.26, 0.056, pixel));
    const steep = smoothstep(0.8, 0.3, length(dFdy(hit)).div(length(ey).max(1e-6))).mul(depth);
    const broken = texture(maps.snow, vec2(dot(hit, normalize(vec2(view.z.negate(), view.x))), relieved.w.mul(2)).mul(3.7)).depth(CHOP) as N;
    const ragface = broken.b.sub(0.5).mul(2.4).add(relieved.w.mul(5)).add(0.42).mul(steep);
    const raked = eased(rake.mul(1.32).add(chips).mul(resolved).add(plate).add(clumps), 0.72, 0.47).toConst();
    const strength = smoothstep(16, 22, env.sunEl).mul(0.59).add(0.67);
    const reliefLight = still(raked, 0.04, 0.2).add(ragface).mul(strength);
    const skyRelief = raked.add(ragface).mul(strength);
    const shade = max(field.shade, this.shades({ xz, hit, ex, ey, distance, pixel, rise, lightDir, loose, wild, groomed, stirred, resolved, trod, heaved, track }, chop, heap));
    const cavity = trench.mul(0.55).oneMinus()
      .mul(mix(1, slab.b.mul(0.15).add(0.9).min(1), mid))
      .mul(mix(1, tex.b.mul(0.35).add(0.8).min(1), wild.mul(near)))
      .mul(mix(1, trod.b.mul(0.44).add(heaved.b.mul(0.2)).add(0.69).min(1.08), churn));
    return { sculpted, debris, rill, field, trench, hollow, steep, reliefLight, skyRelief, shade, cavity };
  }

  private paint({ hit, distance, footprint, slow, patch, fine, tex, ragged, mask, streets, track, trench, hollow, rill, debris, wild, groomed, scraped, beaten, road, inside, marked, near, mid, traced }: Record<string, N>) {
    const tint = slow.r.mul(0.6).add(patch.r.mul(0.4));
    const silt = smoothstep(0, 0.8, rill).add(debris.mul(0.3)).mul(wild).mul(slow.r.mul(0.9).add(0.35)).min(1);
    const grit = smoothstep(0.55, 0.9, rill).mul(0.45).mul(smoothstep(0.52, 0.66, patch.g.add(fine.r.sub(0.5).mul(0.3)))).mul(wild);
    const fresh = mix(SNOW.old, SNOW.fresh, tint.mul(0.6).add(0.4));
    const worked = mix(SNOW.old, SNOW.fresh, tint.add(tex.b.sub(0.3).mul(0.7)).mul(0.6));
    const glazed = vec3(0.735, 0.772, 0.802);
    const walked = streets.r.mul(fine.r.mul(0.5).add(0.75)).min(1);
    const windrow = smoothstep(0.33, 0.68, slow.b.add(patch.r.sub(0.5).mul(0.18))).sub(0.5);
    const pack = windrow.mul(0.24).mul(groomed).mul(mid).mul(beaten.oneMinus());
    const glaze = smoothstep(0.18, 0.77, slow.g).mul(0.32).add(0.17).add(track.a.mul(0.24)).mul(groomed).mul(near);
    const packing = trench.mul(0.6).add(hollow.mul(0.3)).min(1);
    const snow = mix(fresh, mix(worked, glazed, scraped.mul(0.55)), groomed)
      .mul(pack.mul(0.35).add(1))
      .mul(mix(vec3(1), vec3(0.955, 0.974, 0.988), packing.max(glaze.mul(0.6))))
      .mul(debris.mul(0.06).oneMinus())
      .mul(mix(vec3(1), SILT, silt))
      .mul(mix(vec3(1), PATH, walked.mul(road.oneMinus()).mul(0.7)));
    const plough = smoothstep(1.7, 0.05, abs(inside).add(ragged.mul(0.66))).mul(marked.min(1));
    const soil = max(walked.mul(smoothstep(0.5, 0.72, patch.b.add(fine.b.sub(0.5).mul(0.5)))), plough.mul(smoothstep(0.45, 0.8, patch.g)).mul(0.35)).mul(fine.g.mul(0.8).add(0.4)).mul(road.mul(0.9).oneMinus()).max(grit);
    const pine = mask.b.mul(smoothstep(0.32, 0.79, fine.b.add(patch.g.sub(0.5).mul(0.46))));
    const needles = this.needles({ pine, distance, hit, footprint });
    const kerb = streets.g.mul(0.1).add(streets.b.mul(0.64).mul(traced.oneMinus())).mul(road.oneMinus());
    const litter = mix(snow, vec3(0.19, 0.155, 0.11), soil.mul(hollow.mul(0.65).add(0.31)).add(pine.mul(needles.mul(1.6).add(0.12))).min(1))
      .mul(mix(vec3(1), vec3(0.09, 0.17, 0.28), kerb));
    return { litter, pack };
  }

  private course(xz: N) {
    const { piste } = this.maps;
    const { width: cols, height: rows } = piste.image as { width: number; height: number };
    const pisteAt = (p: N) => {
      const at = p.sub(PISTE.xy).div(PISTE.zw).mul(vec2(cols, rows)).sub(0.5).toVar();
      const t = fract(at).toVar();
      const read = (x: number, y: number) => textureLoad(piste, clamp(ivec2(floor(at)).add(ivec2(x, y)), ivec2(0), ivec2(cols - 1, rows - 1)), int(0)) as N;
      const a = read(0, 0), b = read(1, 0), c = read(0, 1), d = read(1, 1);
      const alongX = mix(b.r.sub(a.r), d.r.sub(c.r), t.y);
      const alongZ = mix(c.r.sub(a.r), d.r.sub(b.r), t.x);
      const across = normalize(vec2(alongX, alongZ).add(vec2(1e-5, 0)));
      return { line: mix(mix(a, b, t.x), mix(c, d, t.x), t.y).toVar(), across };
    };
    const { line, across } = pisteAt(xz);
    const beside = abs(line.r);
    return { line, across, beside, inside: line.g.sub(beside) };
  }

  private corduroy(line: N, across: N, inside: N, road: N, track: N, slow: N, patch: N, fine: N, scraped: N, distance: N) {
    const offset = line.r.add(line.b);
    // Filter in the direction of the grooves' cross-section. Looking along
    // a furrow keeps it sharp much longer than looking across the same one.
    const footprint = tsl.fwidth(offset);
    const intact = smoothstep(0.32, 0.64, slow.g.mul(0.64).add(patch.r.mul(0.29)).add(fine.b.mul(0.15)));
    const used = max(track.a, smoothstep(0.045, 0.28, length(track.xy))).clamp(0, 1);
    const left = road.mul(smoothstep(0.14, 1.05, inside)).mul(used.oneMinus()).mul(scraped.mul(0.72).oneMinus());
    const fresh = left.mul(intact.mul(0.95).add(0.05)).mul(smoothstep(38, 12, distance));
    const retained = fresh.mul(smoothstep(TOOTH * 0.52, TOOTH * 0.14, footprint));
    const phase = offset.mul((2 * Math.PI) / TOOTH);
    const ridge = cos(phase);
    const rut = sin(phase).mul(0.226).mul(retained);
    // Slightly raised join between adjacent passes of the plough.
    const edge = fract(offset.div(SWATH).add(0.5)).sub(0.5).mul(SWATH);
    const join = left.mul(smoothstep(0.26, 0.04, footprint)).mul(exp(edge.mul(edge).mul(-68)));
    const tilt = rut.add(join.mul(edge).mul(1.2));
    const cavity = ridge.sub(1).mul(retained).mul(0.048).sub(join.mul(0.042));
    return vec3(across.mul(tilt), cavity).toVar();
  }

  private hillside({ beside, distance, day, slow, patch, footprint, lee, lightDir, rise, heaved, swell, mask, debris, rill, load, wild, icy, imprint }: Record<string, N>) {
    const amount = smoothstep(10, 21, beside).mul(smoothstep(2300, 1050, distance)).mul(day);
    const scoured = smoothstep(1, 0.12, load).mul(wild).mul(icy.oneMinus());
    const drifted = smoothstep(1, 2.3, load).mul(wild);
    const pack = mix(vec3(1), vec3(0.84, 0.89, 0.94), scoured.mul(amount));
    const along = vec2(dot(lightDir, vec2(...WIND_DIR)), dot(lightDir, vec2(-WIND_DIR[1], WIND_DIR[0])));
    const at = lee.add(slow.rb.mul(3.4));
    const reach = footprint.mul(0.92).add(0.32).min(3.6);
    const drift = (p: N) => texture(this.maps.snow, p.div(vec2(117, 37))).depth(WIND).level(log2(footprint.mul(22).max(6))).b;
    const level = drift(at);
    const slope = drift(at.add(along.mul(reach))).sub(level).mul(0.72).div(reach).mul(smoothstep(2.8, 0.16, footprint)).mul(slow.r.mul(0.92).add(0.39));
    const overhang = smoothstep(0, footprint.mul(0.34).add(0.19), slope.sub(rise));
    const tracks = imprint.div(imprint.add(0.066)).mul(0.93).mul(smoothstep(4.7, 0.22, footprint));
    const sluff = debris.mul(heaved.b.oneMinus()).mul(0.52).add(mask.b.mul(0.27));
    const bowl = smoothstep(0.46, 0.24, level.add(slow.g.sub(0.5).mul(0.29)));
    return {
      pack,
      shade: tracks.add(overhang.mul(0.36)).add(sluff).add(rill.mul(0.22)).add(bowl.mul(0.14)).add(scoured.mul(0.19)).mul(amount).min(0.68),
      light: slope.mul(-1.26).add(swell.b.sub(0.5).mul(0.27)).add(drifted.mul(0.15)).clamp(-0.51, 0.34).mul(amount),
      lustre: max(rill, max(bowl.mul(0.76), scoured.mul(0.82))).mul(amount),
      lift: level.sub(0.5).mul(0.72).add(slow.r.sub(0.5).mul(0.66)).add(patch.r.sub(0.5).mul(0.52)).sub(tracks.mul(0.062)).mul(amount),
    };
  }

  private shades({ xz, hit, ex, ey, distance, pixel, rise, lightDir, loose, wild, groomed, stirred, resolved, trod, heaved, track }: Record<string, N>, chop: (p: N) => N, heap: (p: N) => N): N {
    const blocker = (d: number) => chop(hit.add(lightDir.mul(d))).b.sub(trod.b).mul(stirred).mul(0.14).sub(rise.mul(d * 0.66));
    const smallShade = where(loose, () => vec4(smoothstep(0.001, 0.02, max(blocker(0.03), blocker(0.071)))), vec4(0)).x.mul(resolved).mul(smoothstep(0.08, 0.5, rise).mul(0.7).add(0.35));
    const reliefScale = smoothstep(3, 16, distance).mul(smoothstep(0.08, 0.45, rise));
    const obstacle = where(loose, () => heap(xz.add(lightDir.mul(0.127)))).b.sub(heaved.b).sub(rise.mul(0.109));
    const bankShade = smoothstep(0.012, 0.124, obstacle).mul(reliefScale).mul(smoothstep(0.23, 0.043, pixel)).mul(stirred.add(wild.mul(0.35))).min(1);
    const crestShade = Fn(() => {
      const shadow = float(0).toVar();
      If(distance.lessThan(31).and(groomed.greaterThan(0)), () => {
        const top = track.b.toVar();
        for (const [reach, blur] of CREST) shadow.assign(max(shadow, smoothstep(0, blur, this.tracks.bank(xz.add(lightDir.mul(reach)), ex, ey).sub(top).sub(rise.mul(reach)))));
        shadow.mulAssign(smoothstep(31, 19, distance).mul(groomed));
      });
      return shadow;
    })();
    return max(bankShade, max(smallShade, crestShade));
  }

  private relieved({ xz, depth, pixel, solid, view, base, facing, sun }: Record<string, N>, height: (p: N, trackHeight: N) => N, share: number): N {
    return Fn(() => {
      const at = xz.toVar();
      const shade = float(1).toVar();
      const level = float(0).toVar();
      If(depth.greaterThan(0.01), () => {
        const tracked = (p: N) => this.tracks.near(p, pixel).b.mul(solid);
        const flat = view.sub(base.mul(dot(view, base)));
        const shift = flat.xz.div(max(dot(view, base), 0.16)).negate().mul(depth);
        const steps = facing.oneMinus().mul(16 * share).add(8 * share);
        const dz = float(TOP - LOW).div(steps);
        const z = float(TOP).toVar();
        const over = float(1).toVar();
        const found = float(0).toVar();
        Loop(STEPS, () => {
          const below = z.sub(dz);
          const p = xz.sub(shift.mul(below));
          const gap = height(p, tracked(p)).sub(below);
          If(gap.greaterThanEqual(0), () => {
            const lo = below.toVar();
            const hi = below.add(dz).toVar();
            const lg = gap.toVar();
            const hg = over.negate().toVar();
            for (let r = 0; r < 2; r++) {
              const mid = lo.add(hi.sub(lo).mul(lg.div(lg.sub(hg).max(1e-5))));
              const q = xz.sub(shift.mul(mid));
              const g = height(q, tracked(q)).sub(mid);
              If(g.greaterThanEqual(0), () => {
                lo.assign(mid);
                lg.assign(g);
              }).Else(() => {
                hi.assign(mid);
                hg.assign(g);
              });
            }
            found.assign(lo.add(hi.sub(lo).mul(lg.div(lg.sub(hg).max(1e-5)))));
            Break();
          });
          over.assign(gap.negate());
          z.assign(below);
          found.assign(below);
          If(below.lessThanEqual(LOW), () => {
            Break();
          });
        });
        at.assign(xz.sub(shift.mul(found)));
        level.assign(found);
        const ln = dot(sun, base);
        If(ln.greaterThan(0.02), () => {
          const lift = sun.sub(base.mul(ln)).xz.div(ln);
          const reach = lift.div(max(length(lift).div(7), 1));
          const occlusion = float(0).toVar();
          const rise = float(TOP).sub(found);
          const taps = Math.round(5 * share);
          for (let i = 1; i <= taps; i++) {
            const d = rise.mul((i / taps) ** 1.5);
            const p = at.add(reach.mul(d));
            occlusion.assign(max(occlusion, height(p, tracked(p)).sub(found.add(d)).div(0.005 + (i * 0.0075) / taps)));
          }
          shade.assign(clamp(occlusion, 0, 1).mul(depth).mul(mix(0.62, 1, clamp(occlusion.div(9), 0, 1))).oneMinus());
        });
      });
      return vec4(at, shade, level);
    })();
  }

  private needles({ pine, distance, hit, footprint }: Record<string, N>): N {
    return Fn(() => {
      const flecks = float(0).toVar();
      If(pine.greaterThan(0.04).and(distance.lessThan(18)), () => {
        const grid = hit.mul(9);
        const seed = hash3(floor(grid));
        const centre = fract(grid).sub(seed.xy.mul(0.48).add(0.26));
        const axis = normalize(seed.yz.sub(0.5).add(1e-5));
        const twig = length(vec2(dot(centre, axis).mul(0.13), dot(centre, vec2(axis.y.negate(), axis.x))));
        flecks.assign(smoothstep(0.048, 0.007, twig).mul(smoothstep(0.24, 0.7, seed.x)).mul(smoothstep(0.024, 0.004, footprint)));
      });
      return flecks;
    })();
  }

  private blowing({ xz, lee, view, base, distance }: Record<string, N>): N {
    return Fn(() => {
      const a = lee.x;
      const c = lee.y;
      const t = this.env.time;
      const bend = sin(a.div(31).sub(t.mul(0.21)).add(sin(c.div(23)).mul(1.3))).mul(1.5).add(sin(a.div(11.7).add(c.div(8.3)).sub(t.mul(0.5))).mul(0.42));
      const ribbons = texture(this.maps.noise, vec2(a.div(46).sub(t.mul(0.34)), c.add(bend).div(5.2))).r;
      const threads = texture(this.maps.noise, vec2(a.div(21).sub(t.mul(0.86)), c.add(bend).div(1.7))).g;
      const gust = smoothstep(0.42, 0.7, texture(this.maps.noise, xz.div(330).sub(vec2(...WIND_DIR).mul(t.mul(WIND_SPEED / 330)))).r);
      const body = smoothstep(0.62, 0.95, ribbons.mul(0.66).add(threads.mul(0.5)));
      const graze = pow(clamp(dot(view, base), 0, 1).oneMinus(), 2.2);
      return body.mul(gust.mul(0.8).add(0.2)).mul(graze).mul(smoothstep(3, 22, distance)).mul(smoothstep(900, 200, distance));
    })();
  }

  private crystals({ distance, view, bent, sun, highSun, hit }: Record<string, N>): N {
    return Fn(() => {
      const total = vec3(0).toVar();
      If(distance.lessThan(90), () => {
        const px = distance.mul(this.pixel).max(0.0004);
        const flat = normalize(view.xz.add(1e-5));
        const squash = max(dot(view, bent), 0.12);
        const half = normalize(view.add(sun));
        const level = log2(px.mul(mix(15, 10.5, highSun))).max(-6.2).toVar();
        for (let k = 0; k < 2; k++) {
          const l = floor(level).add(k);
          const side = exp2(l);
          const weight = k ? fract(level) : fract(level).oneMinus();
          const cell = floor(hit.div(side));
          const h = hash3(cell.add(l.mul(17.3)));
          const o = hit.sub(cell.add(h.yz.mul(0.7).add(0.15)).mul(side));
          const spot = length(vec2(dot(o, flat).mul(squash), dot(o, vec2(flat.y.negate(), flat.x)))).div(px);
          const facet = normalize(vec3(fract(h.x.mul(37.7)).sub(0.5), 0.6, fract(h.y.mul(53.1)).sub(0.5)));
          const rank = fract(h.z.mul(17.9).add(h.x.mul(3.1)));
          const flash = smoothstep(0.986, 0.9994, dot(facet, half)).mul(pow(rank, 5).mul(3.4).add(0.12)).mul(step(0.45, fract(h.y.mul(29.3)).add((texture(this.maps.noise, cell.mul(side).div(1.3)).level(0) as N).r.sub(0.5))));
          const hue = mix(vec3(1.0, 0.72, 0.5), vec3(0.6, 0.8, 1.0), fract(h.z.mul(91.3))).add(0.25);
          total.addAssign(hue.mul(exp(spot.mul(spot).mul(mix(-12, -4, fract(h.x.mul(71.3)))).mul(highSun.mul(-0.71).add(1))).mul(flash).mul(weight)));
        }
      });
      return total.mul(smoothstep(90, 12, distance));
    })();
  }

  bakeNormals(renderer: THREE.WebGPURenderer) {
    const { maps } = this;
    const m = new THREE.NodeMaterial();
    const uv = tsl.uv();
    const wind = vec2(...WIND_DIR);
    const sideways = vec2(-WIND_DIR[1], WIND_DIR[0]);
    const noise = (p: N) => texture(maps.noise, p).level(0) as N;
    const coverAt = (p: N) => texture(maps.ground, p.add(HALF).div(GRID)).depth(0).level(0) as N;
    const ridged = (n: N) => pow(abs(n.mul(2).sub(1)).oneMinus().clamp(0, 1), 3);
    m.fragmentNode = Fn(() => {
      const xz = uv.mul(GRID).sub(HALF);
      const e = 1.0;
      const h = (p: N) => this.sampleHeight(p);
      const dx = h(xz.add(vec2(e, 0))).sub(h(xz.sub(vec2(e, 0)))).div(2 * e);
      const dz = h(xz.add(vec2(0, e))).sub(h(xz.sub(vec2(0, e)))).div(2 * e);
      const grade = vec2(dx, dz);
      const steep = length(grade);
      const fall = grade.div(steep.max(1e-3)).negate();
      const convex = h(xz).mul(4).sub(h(xz.add(vec2(14, 0)))).sub(h(xz.sub(vec2(14, 0)))).sub(h(xz.add(vec2(0, 14)))).sub(h(xz.sub(vec2(0, 14))));
      const cover = coverAt(xz);
      const open = cover.g.oneMinus().mul(smoothstep(0.05, 0.3, cover.r).oneMinus());

      const exposed = smoothstep(0.2, 2.2, convex).add(smoothstep(0.62, 0.8, noise(xz.div(410)).r).mul(0.6)).min(1).mul(smoothstep(1.0, 0.5, steep)).mul(open);
      const gully = smoothstep(0.62, 0.85, steep).mul(smoothstep(1.7, 1.1, steep)).mul(smoothstep(0.38, 0.62, noise(xz.div(290).add(0.4)).r)).mul(open);
      const above = max(coverAt(xz.sub(fall.mul(22))).r, coverAt(xz.sub(fall.mul(48))).r);
      const slide = smoothstep(0.3, 0.6, above).mul(smoothstep(0.95, 0.6, steep)).mul(smoothstep(0.18, 0.35, steep)).mul(open)
        .mul(smoothstep(0.45, 0.62, noise(xz.div(230).add(0.17)).r));

      const sector = tsl.atan(fall.y, fall.x.add(1e-6)).div(Math.PI / 6);
      const furrow = (p: N, i: N) => {
        const a = i.mul(Math.PI / 6);
        const along = vec2(cos(a), sin(a));
        const u = dot(p, vec2(along.y.negate(), along.x));
        const v = dot(p, along);
        const bend = noise(p.div(73)).g.mul(9);
        return ridged(noise(vec2(u.add(bend).div(120).add(i.mul(0.137)), v.div(900))).g);
      };
      const streak = (i: N) => {
        const a = i.mul(Math.PI / 6);
        const along = vec2(cos(a), sin(a));
        const u = dot(xz, vec2(along.y.negate(), along.x)).add(noise(xz.div(91)).r.mul(7));
        return ridged(noise(vec2(u.div(58).add(i.mul(0.29)), dot(xz, along).div(760))).b);
      };
      const lumps = (p: N) => {
        const q = p.div(2.4);
        const i = floor(q);
        const f = fract(q);
        let top: N = float(0);
        for (let j = -1; j <= 1; j++) {
          for (let k = -1; k <= 1; k++) {
            const r = hash3(i.add(vec2(k, j)));
            const d = length(vec2(k, j).add(r.xy).sub(f));
            const radius = r.z.mul(0.55).add(0.2);
            top = max(top, sqrt(max(radius.mul(radius).sub(d.mul(d)), 0)).mul(step(0.4, fract(r.x.mul(31.7)))));
          }
        }
        return top;
      };
      const relief = (p: N) => {
        const sastrugi = ridged(noise(vec2(dot(p, wind).div(150), dot(p, sideways).div(37)).add(noise(p.div(61)).rg.mul(0.06))).g).mul(0.55).mul(exposed);
        const i = floor(sector);
        const t = smoothstep(0.3, 0.7, fract(sector));
        const runnel = mix(furrow(p, i), furrow(p, i.add(1)), t).mul(-0.7).mul(gully);
        return sastrugi.add(runnel).add(lumps(p).mul(0.9).mul(slide));
      };
      const d = 0.6;
      const tilt = vec2(relief(xz.add(vec2(d, 0))).sub(relief(xz.sub(vec2(d, 0)))), relief(xz.add(vec2(0, d))).sub(relief(xz.sub(vec2(0, d))))).div(2 * d);
      const basin = smoothstep(0.6, -1.4, convex).mul(smoothstep(0.09, 0.32, steep)).mul(open);
      const washed = mix(streak(floor(sector)), streak(floor(sector).add(1)), smoothstep(0.3, 0.7, fract(sector)))
        .mul(smoothstep(0.2, 0.42, steep)).mul(smoothstep(1.3, 0.8, steep)).mul(open).mul(smoothstep(0.4, 0.58, noise(xz.div(310).add(0.63)).g));
      const channel = max(furrow(xz, floor(sector.add(0.5))).mul(basin).mul(0.4), washed).mul(slide.oneMinus());
      // Differentiate the deposited layer once here instead of sampling
      // neighbouring cells in every terrain fragment throughout the run.
      const snow = (x: number, z: number) => this.snowLoad(xz.add(vec2(x, z)), 0);
      const banks = vec2(snow(2, 0).sub(snow(-2, 0)), snow(0, 2).sub(snow(0, -2))).mul(0.25);
      return vec4(clamp(grade.add(tilt).add(banks.mul(open)).negate(), -12, 12), slide.sub(channel), 1);
    })();
    const quad = new THREE.QuadMesh(m);
    renderer.setRenderTarget(this.normalMap);
    quad.render(renderer);
    renderer.setRenderTarget(null);
    m.dispose();
    this.tracks.imprint(renderer, this.normalMap, GRID);
  }

  follow(camera: THREE.PerspectiveCamera) {
    const { x, z } = camera.position;
    for (const o of this.origins) {
      const snap = o.z * 2;
      o.x = Math.round(x / snap) * snap;
      o.y = Math.round(z / snap) * snap;
    }
    const tall = Math.tan((camera.fov * Math.PI) / 360);
    const wide = tall * camera.aspect;
    upright.set(0, 1, 0).applyQuaternion(inverse.copy(camera.quaternion).invert());
    const plumb = Math.abs(upright.y) < tall * Math.abs(upright.z) && Math.abs(upright.x) < wide * Math.abs(upright.z);
    middle.set(0, 0, 0);
    for (let i = 0; i < 4; i++) middle.add(corners[i].set(QUARTERS[i][0] * wide, QUARTERS[i][1] * tall, -1).applyQuaternion(camera.quaternion).setY(0).normalize());
    let half = 0;
    for (const c of corners) half = Math.max(half, c.angleTo(middle));
    for (let i = 0; i < 4; i++) this.rings[i].visible = plumb || upright.set(QUARTERS[i][0], 0, QUARTERS[i][1]).angleTo(middle) < half + ASIDE;
  }
}

function ringed(cells: number, material: THREE.Material, count: number) {
  const whole = grid(cells, true);
  const at = whole.attributes.position;
  const index = whole.index!.array;
  return QUARTERS.map(([sx, sz]) => {
    const own: number[] = [];
    for (let i = 0; i < index.length; i += 6) {
      const [a, b, c] = [index[i], index[i + 1], index[i + 2]];
      if ((at.getX(a) + at.getX(b) + at.getX(c)) * sx > 0 && (at.getZ(a) + at.getZ(b) + at.getZ(c)) * sz > 0) own.push(...index.subarray(i, i + 6));
    }
    const g = new THREE.BufferGeometry().setAttribute('position', at);
    g.setIndex(own);
    const ring = new THREE.InstancedMesh(g, material, count);
    for (let i = 0; i < count; i++) ring.setMatrixAt(i, STILL);
    ring.frustumCulled = false;
    ring.receiveShadow = true;
    return ring;
  });
}

function grid(cells: number, hollow: boolean) {
  const half = cells / 2;
  const w = cells + 1;
  const pos = new Float32Array(w * w * 3);
  for (let j = 0; j < w; j++) {
    for (let i = 0; i < w; i++) {
      const k = (j * w + i) * 3;
      pos[k] = i - half;
      pos[k + 2] = j - half;
    }
  }
  const index: number[] = [];
  const hole = half / 2 - 1;
  for (let j = 0; j < cells; j++) {
    for (let i = 0; i < cells; i++) {
      const x = i - half;
      const z = j - half;
      if (hollow && x >= -hole && x < hole && z >= -hole && z < hole) continue;
      const a = j * w + i;
      const b = a + 1;
      const c = a + w;
      const d = c + 1;
      if ((i + j) & 1) index.push(a, c, b, b, c, d);
      else index.push(a, c, d, a, d, b);
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  g.setIndex(index);
  return g;
}

