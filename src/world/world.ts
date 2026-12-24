import * as THREE from 'three/webgpu';
import { smoothstep } from '../core/math';
import { clearRoad, crumble } from './course/clearance';
import { carve, half, wall } from './track';
import { blockBoulders, Boulders, loadBoulders } from './boulders';
import { Cascades } from './cascades';
import type { Tier } from '../engine/quality';
import { fix } from '../engine/still';
import { canopyMap, thicket } from './canopy';
import { CloudSea } from './clouds';
import { skyDome } from './dome';
import { Environment } from './env';
import { Forest, type ImpostorLayout } from './forest';
import { loadModels, loadNodes, loadScene } from './models';
import { Course } from '../game/course';
import { bays, type Bay } from './course/banks';
import { layGround, type Ground, type VillageData } from './ground';
import { RELIEFS } from './patches';
import { cargo } from './parcel';
import { buildShell, shellCargo, type Shell } from './shell';
import { readable, readPixels, spend, stackTextures } from './stack';
import { CASTERS, Village, windowSeeds } from './village';
import { farMountains } from './far';
import { Litter, loadLitter } from './litter';
import { layRays } from './rays';
import { lightRock } from './rock';
import { Heightfield, inflate, loadHeightfield, type WorldMeta } from './heightfield';
import { Obstacles } from './obstacles';
import { Lamps, type LampSeed } from './lamps';
import { JUMP, MIRRORED, Surround } from './surround';
import { packSnow, PISTE_BOX } from './snowpack';
import { Terrain } from './terrain';
import { ScatterView } from './scatter';
import { Tracks } from './tracks';
import type { Landmark } from '../game/ride';
import { buildProps, loadProps, type Props } from './props';

const breathe = () => new Promise((resolve) => setTimeout(resolve));
const ARM = 10;
const GROUND = 2048;

export interface Assets {
  base: string;
  fit<T extends THREE.Texture>(texture: T): Promise<T>;
  buffer(path: string): Promise<ArrayBuffer>;
  json<T>(path: string): Promise<T>;
  texture(path: string, options?: { srgb?: boolean; clamp?: boolean; flip?: boolean }): Promise<THREE.Texture>;
}

export function assetLoader(base: string, { anisotropy, detail }: Tier, renderer?: THREE.WebGPURenderer): Assets {
  const loader = new THREE.TextureLoader();
  const get = async (path: string) => {
    const res = await fetch(base + path);
    if (!res.ok) throw new Error(`${path}: ${res.status}`);
    return res;
  };
  return {
    base,
    buffer: async (path) => (await get(path)).arrayBuffer(),
    json: async (path) => (await get(path)).json(),
    async fit(texture) {
      const { image } = texture as { image: ImageBitmap };
      const share = detail / Math.max(image.width, image.height);
      if (share < 1) texture.image = await createImageBitmap(image, { resizeWidth: Math.round(image.width * share), resizeHeight: Math.round(image.height * share), resizeQuality: 'high', colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
      if (texture.image instanceof ImageBitmap) spend(texture);
      renderer?.initTexture(texture);
      return texture;
    },
    async texture(path, { srgb = false, clamp = false, flip = true } = {}) {
      const t = await loader.loadAsync(base + path);
      t.wrapS = t.wrapT = clamp ? THREE.ClampToEdgeWrapping : THREE.RepeatWrapping;
      t.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
      t.flipY = flip;
      t.anisotropy = anisotropy;
      return this.fit(t);
    },
  };
}

async function land(base: string, tier: Tier) {
  const assets = assetLoader(base, tier);
  const [{ meta, field }, treeData, roofs, kit, village, pixels, deposits] = await Promise.all([
    loadHeightfield(assets), assets.buffer('data/trees.bin'), assets.buffer('data/village_roofs.bin'), assets.buffer('data/village_kit.bin'),
    assets.json<VillageData>('data/village.json'), readPixels(['mask', 'sky', 'village_paths'].map((n) => `${base}data/${n}.webp`), GROUND),
    inflate(base + 'data/snow_load.bin').catch(() => null),
  ]);
  packSnow(pixels, GROUND, deposits);
  const kitItems = new Float32Array(kit);
  const ground = layGround(field, meta.line, treeData, village, roofs, kitItems);
  thicket(pixels, GROUND, ground.trees);
  return { meta, ground, kitItems, village, pixels, canopy: canopyMap(field, ground.trees, village.buildings), piste: pisteData(meta) };
}

const shell = async (base: string, tier: Tier) => buildShell((await loadScene(assetLoader(base, tier), 'models/village_shell.glb')).scene, tier.rays);

interface Parts {
  land: Awaited<ReturnType<typeof land>>;
  bays: Bay[];
  shell: Shell;
}

async function cuts(base: string, tier: Tier) {
  const { meta, field } = await loadHeightfield(assetLoader(base, tier));
  carve(field, meta.line);
  return bays(new Course(meta.line), field);
}

const jobs = { land, bays: cuts, shell };
const cargoes: { [K in keyof Parts]: (part: Parts[K]) => ArrayBufferLike[] } = {
  land: ({ ground: { field }, kitItems, pixels, canopy, piste }) => [field.heights, field.roofs!.data, kitItems, pixels, canopy, piste.out, piste.wear, piste.along].map((a) => a.buffer),
  bays: (all) => cargo(all.flatMap(({ geometry }) => geometry ?? [])),
  shell: shellCargo,
};
export const PARTS = Object.keys(jobs) as (keyof Parts)[];

if (typeof window === 'undefined' && typeof self !== 'undefined') {
  self.onmessage = async <K extends keyof Parts>({ data: { base, tier, name } }: MessageEvent<{ base: string; tier: Tier; name: K }>) => {
    try {
      new PerformanceObserver((list) => {
        const bytes = list.getEntries().reduce((sum, e) => sum + (e as PerformanceResourceTiming).encodedBodySize, 0);
        if (bytes) self.postMessage(bytes);
      }).observe({ type: 'resource' });
      const part = await jobs[name](base, tier) as Parts[K];
      self.postMessage({ part }, { transfer: cargoes[name](part) as ArrayBuffer[] });
    } catch (error) {
      self.postMessage({ error: String(error) });
    }
  };
}

function prepare<K extends keyof Parts>(worker: Worker | undefined, name: K, base: string, tier: Tier) {
  if (!worker) return jobs[name](base, tier) as Promise<Parts[K]>;
  return new Promise<Parts[K]>((resolve, reject) => {
    worker.onerror = (e) => reject(new Error(e.message));
    worker.onmessage = ({ data }: MessageEvent<{ part: Parts[K] } | { error: string } | number>) => {
      if (typeof data === 'number') return;
      if ('error' in data) return reject(new Error(data.error));
      resolve(data.part);
    };
    worker.postMessage({ base: new URL(base, location.href).href, tier, name });
  }).finally(() => worker.terminate());
}

export class World {
  private boulders!: Boulders;
  litter!: Litter;
  readonly scene = new THREE.Scene();
  private shadowFov = 0;
  private shadowAspect = 0;
  private readonly facing = new THREE.Vector3();
  private readonly view = new ScatterView();

  private constructor(
    readonly meta: WorldMeta,
    readonly ground: Ground,
    readonly env: Environment,
    readonly terrain: Terrain,
    readonly tracks: Tracks,
    readonly clouds: CloudSea,
    readonly forest: Forest,
    readonly village: Village,
    readonly props: Props,
    readonly landmarks: Landmark[],
    readonly lamps: Lamps,
    private readonly csm: Cascades,
    readonly surround: Surround | null,
    readonly driftSites: Float32Array,
  ) {}

  private static async resources(assets: Assets, renderer: THREE.WebGPURenderer, tier: Tier, workers?: Worker[]) {
    const layout = assets.json<ImpostorLayout>('textures/tree_impostors.json');
    const atlas = async (name: string, srgb = false) => {
      const [bytes, { atlas: [width, height] }] = await Promise.all([assets.buffer(`textures/tree_impostor_${name}.webp`), layout]);
      const scale = Math.min(1, tier.detail / Math.max(width, height));
      const image = await createImageBitmap(new Blob([bytes]), {
        resizeWidth: Math.round(width * scale), resizeHeight: Math.round(height * scale),
        resizeQuality: 'high', colorSpaceConversion: 'none', premultiplyAlpha: 'none',
      });
      const map = new THREE.Texture(image);
      map.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
      map.flipY = false;
      map.anisotropy = tier.anisotropy;
      map.needsUpdate = true;
      renderer.initTexture(spend(map));
      return map;
    };
    const [surveyed, walled] = [
      prepare(workers?.[0], 'land', assets.base, tier).then((part) => {
        Object.setPrototypeOf(part.ground.field, Heightfield.prototype);
        Object.setPrototypeOf(part.ground.obstacles, Obstacles.prototype);
        return part;
      }), prepare(workers?.[2], 'shell', assets.base, tier),
    ];
    const noiseMap = assets.texture('textures/noise.webp');
    const sky = noiseMap.then((noise) => Environment.load(assets, noise));
    const forestModels = loadModels(assets, 'models/trees.glb');
    const furnitureModels = loadProps(assets);
    const { anisotropy } = tier;
    const picture = (names: string[], size: number, srgb = false) => {
      const t = new THREE.DataArrayTexture();
      return { t, ready: stackTextures(renderer, names.map((n) => `${assets.base}textures/${n}`), size, { srgb, anisotropy }, t) };
    };
    const strata = (kind: string) => ['rock_strata', 'rock_face', 'rock_cliff', 'thaw'].map((n) => `${n}_${kind}`);
    const { t: rock, ready: rockReady } = picture(strata('albedo.webp'), GROUND, true);
    const { t: rockNormal, ready: rockNormalReady } = picture(strata('normal.avif'), GROUND);
    const { ready: snowReady } = picture(['snow_crust.jpg', 'snow_wind.jpg', 'snow_detail.avif', 'snow_chop.jpg'], 1024);
    const { ready: reliefReady } = picture(RELIEFS.map((n) => `${n}.avif`), tier.tracks < 1536 ? 1024 : 2048);
    const cladding = assets.json<VillageData>('data/village.json').then((village) => {
      const maps = ['albedo.webp', 'normal.avif'].map((kind, i) => picture(village.cladding.map((c) => `clad_${c}_${kind}`), tier.cladding, !i));
      return Promise.all(maps.map(({ ready }) => ready));
    });
    const peaks = Promise.all([sky, noiseMap]).then(([env, noise]) => farMountains(assets.base, env, noise, rock, rockNormal, tier.far));
    return Promise.all([
      surveyed, walled, noiseMap,
      assets.buffer('textures/cloud.bin'),
      forestModels, layout, atlas('albedo', true), atlas('normal'),
      loadNodes(assets, 'models/village_kit.glb'), assets.buffer('data/village_panes.bin'),
      furnitureModels, loadBoulders(assets, tier, renderer), loadLitter(assets), sky, peaks,
      new THREE.TextureLoader().loadAsync(assets.base + 'data/sky_cirrus.webp'),
      tier.snow >= 14000 ? assets.buffer('data/sky_drift.bin').catch(() => null) : null,
      cladding, rockReady, rockNormalReady, snowReady, reliefReady,
    ]);
  }

  static async build(assets: Assets, renderer: THREE.WebGPURenderer, tier: Tier, workers?: Worker[], report?: (share: number) => void, title: Promise<unknown> = Promise.resolve()) {
    // The snowbanks take longer to shape than any other piece. Let that
    // worker carve them while the portrait has priority for texture loads.
    const [cut, resources] = await Promise.all([
      prepare(workers?.[1], 'bays', assets.base, tier),
      title.then(() => this.resources(assets, renderer, tier, workers)),
    ]);
    const [
      land, walls, noise, cloudData, treeModels, treeLayout, treeAlbedo, treeNormal,
      kit, paneBin, furniture, blocks, scraps, env, mountains, cirrus, drift,
      [cladAlbedo, cladNormal], rock, rockNormal, snow, relief,
    ] = resources;
    const { meta, ground, kitItems, canopy, piste: data, pixels, village } = land;
    const { anisotropy } = tier;
    performance.mark('files');
    report?.(0);
    const { field, trees } = ground;
    await breathe();
    const surround = tier.mirror ? new Surround(tier.mirror, () => csm.lights.map(({ shadow }) => shadow as THREE.LightShadow)) : null;
    env.mirror = surround?.node ?? env.surround;
    const tracks = new Tracks(tier.tracks, relief);
    lightRock(env.sunDir);
    const piste = pisteMap(data);
    clearRoad(blocks, scraps, piste.near);
    crumble(scraps, meta.line);
    const terrain = new Terrain(field, canopy, env, { ground: readable(pixels, GROUND, anisotropy), snow, noise, rock, rockNormal, piste: piste.texture }, tier.terrain, tracks, tier.rich, piste.wear);
    report?.(0.3);
    await breathe();
    const clouds = new CloudSea(env, terrain, cloudData, tier.cloudSteps, tier.rich);

    const { sun } = env;
    sun.castShadow = true;
    sun.shadow.mapSize.set(tier.shadow.size, tier.shadow.size);
    sun.shadow.camera.near = 1;
    sun.shadow.camera.far = 1400;
    sun.shadow.camera.layers.enable(CASTERS);
    const csm = new Cascades(env, sun, { cascades: tier.shadow.cascades, maxFar: tier.shadow.far, mode: 'custom', lightMargin: 500 });
    csm.customSplitsCallback = (count, _near, far, breaks) => {
      for (let i = 0; i < count; i++) breaks.push((ARM * (far / ARM) ** (i / (count - 1))) / far);
    };
    csm.fade = true;
    (sun.shadow as THREE.LightShadow & { shadowNode: unknown }).shadowNode = csm;
    terrain.near.value = tier.shadow.far;

    await breathe();
    const houses = new Village(village, walls, kit, kitItems, { albedo: cladAlbedo, normal: cladNormal, snow, noise }, env, terrain, tier.kit);
    await breathe();
    const props = buildProps(furniture, snow, meta, terrain, env, ground, village, kitItems, cut);
    await breathe();
    const seeds: LampSeed[] = [...windowSeeds(new Float32Array(paneBin)), ...props.seeds];
    const lamps = new Lamps(env, seeds);
    props.bind(lamps);
    const hillside = [
      [962, -808, 4.8], [965, -806, 7.7], [968, -812, 6.3], [969, -803, 3.7],
      [972, -791, 6.2], [975, -792, 4.1], [978, -787, 7.9], [982, -783, 4.6],
      [990, -820, 5.3], [992, -824, 7.4], [996, -822, 6.2], [999, -815, 3.1],
    ].map(([x, z, height]) => ({ x, z, height, y: field.height(x, z), r: 0.32 }));
    const forest = new Forest(trees.concat(hillside), treeModels, treeLayout, { albedo: treeAlbedo, normal: treeNormal }, env, terrain, tier.tree, tier.treeDensity);
    report?.(0.7);
    await breathe();

    if (tier.rays) await layRays(renderer, env, terrain, ground, village, walls.faces, kitItems, new Float32Array(paneBin), mountains);
    await breathe();

    const sites = drift && drift.byteLength % 16 === 0 ? new Float32Array(drift) : new Float32Array();
    const world = new World(meta, ground, env, terrain, tracks, clouds, forest, houses, props, props.landmarks, lamps, csm, surround, sites);
    world.scene.add(sun, sun.target, terrain.core, ...terrain.rings, forest.group, houses.group, props.group, lamps.group, skyDome(env, cirrus));
    blockBoulders(blocks, ground.obstacles);
    world.boulders = new Boulders(blocks, { rock, rockNormal, noise }, terrain, tier);
    world.scene.add(world.boulders.group);
    await breathe();
    world.litter = new Litter(scraps, { snow, noise }, env, terrain, tier);
    world.scene.add(world.litter.group);
    world.scene.add(mountains);
    fix(mountains);
    for (const land of [terrain.core, ...terrain.rings]) land.renderOrder = 1;
    mountains.renderOrder = 2;
    if (surround) {
      const heavens = skyDome(env);
      const echo = terrain.echo();
      world.scene.add(heavens, echo);
      for (const only of [heavens, ...echo.children]) only.layers.set(MIRRORED);
      const shells = houses.group.children.filter((o) => (o as THREE.Mesh).isMesh && !o.castShadow);
      for (const seen of [sun, forest.group, mountains, ...shells]) seen.traverse((o) => {
        if (o.layers.isEnabled(0)) o.layers.enable(MIRRORED);
      });
    }
    Object.assign(world.scene, { fogNode: env.fogNode(), environmentNode: env.surround });
    for (const shell of houses.group.children) if ((shell as THREE.Mesh).isMesh) fix(shell);
    await breathe();
    terrain.bakeNormals(renderer);
    return world;
  }

  expose() {
    this.forest.expose();
    this.boulders.expose();
    this.litter.expose();
    this.village.expose();
    this.props.expose();
  }

  tunnelAt(p: THREE.Vector3) {
    const tube = this.ground.obstacles.tubes[0];
    if (tube) {
      const x = p.x - tube.x, z = p.z - tube.z;
      const along = x * tube.dx + z * tube.dz;
      const side = x * tube.dz - z * tube.dx;
      const h = p.y - tube.y0 - along * tube.slope - tube.lift;
      return smoothstep(0, 16, along) * smoothstep(tube.length + 6, tube.length - 14, along)
        * smoothstep(tube.radius + 1, tube.radius - 0.4, Math.hypot(side, h));
    }
    return 0;
  }

  update(renderer: THREE.WebGPURenderer, camera: THREE.PerspectiveCamera, height: number) {
    const { env, terrain } = this;
    const p = camera.position;
    terrain.pixel.value = (2 * Math.tan((camera.fov * Math.PI) / 360)) / height;
    env.stand(p.x, p.z);
    terrain.follow(camera);
    terrain.umbra.update(renderer, p.x, p.z);
    this.forest.update(p.x, p.z);
    this.boulders.update(p.x, p.z);
    camera.getWorldDirection(this.facing);
    this.view.update(camera);
    this.litter.update(p.x, p.z, this.view);
    this.village.update(p.x, p.z, this.view);
    this.props.update(p.x, p.z, env.time.value, this.view);
    env.frame.value = (env.frame.value + 1) % 64;
    const jump = env.sun.target.position.distanceToSquared(p) > JUMP * JUMP;
    env.sun.target.position.copy(p);
    env.sun.position.copy(p).addScaledVector(env.sunDir.value, 600);
    const resized = this.shadowAspect !== camera.aspect || Math.abs(camera.fov - this.shadowFov) > 2.5;
    if (resized) {
      this.shadowAspect = camera.aspect;
      this.shadowFov = camera.fov;
      this.csm.updateFrustums();
    }
    this.csm.lights.forEach((light, i) => {
      const { shadow } = light;
      light.layers.enable(MIRRORED);
      if (!shadow) return;
      const { left, right, near, far } = shadow.camera as THREE.OrthographicCamera;
      const texel = (right - left) / shadow.mapSize.x;
      shadow.bias = -(0.01 + texel * 0.8) / (far - near);
      shadow.normalBias = 0.01 + texel;
      if (i < 2) return;
      shadow.autoUpdate = false;
      shadow.needsUpdate = resized || jump || (env.frame.value + i) % 3 === 0;
    });
    this.tracks.update(renderer, p.x, p.z, this.facing.x, this.facing.z);
    this.lamps.update(renderer, env.time.value);
    this.clouds.cover.value = env.mood.cover;
    this.clouds.update(camera);
  }

}

function pisteData(meta: WorldMeta) {
  const [x0, z0, w, h] = PISTE_BOX;
  const cell = 2;
  const cols = w / cell;
  const rows = h / cell;
  const out = new Uint16Array(cols * rows * 4);
  const wear = new Float32Array(cols * rows * 2).fill(1e4);
  const along = new Float32Array(cols * rows);
  const reach = 70;
  const line = meta.line.filter(([x, z]) => x > x0 - reach && x < x0 + w + reach && z > z0 - reach && z < z0 + h + reach);
  for (let k = 0; k < line.length - 1; k++) {
    const [ax, az, , start] = line[k];
    const [bx, bz, , end] = line[k + 1];
    const l = Math.hypot(bx - ax, bz - az);
    const ux = (bx - ax) / l;
    const uz = (bz - az) / l;
    for (let j = Math.floor((az - reach - z0) / cell); j < (az + reach - z0) / cell; j++) {
      for (let i = Math.floor((ax - reach - x0) / cell); i < (ax + reach - x0) / cell; i++) {
        if (i < 0 || j < 0 || i >= cols || j >= rows) continue;
        const px = x0 + (i + 0.5) * cell - ax;
        const pz = z0 + (j + 0.5) * cell - az;
        const t = Math.min(Math.max(px * ux + pz * uz, 0), l);
        const d2 = (px - ux * t) ** 2 + (pz - uz * t) ** 2;
        const index = j * cols + i;
        if (d2 >= wear[index * 2 + 1] ** 2) continue;
        const d = Math.sqrt(d2);
        wear[index * 2] = d * (Math.sign(px * -uz + pz * ux) || 1);
        wear[index * 2 + 1] = d;
        along[index] = start + (end - start) * (t / l);
      }
    }
  }
  const pack = THREE.DataUtils.toHalfFloat;
  for (let i = 0; i < along.length; i++) {
    out[i * 4] = pack(wear[i * 2]);
    const s = along[i];
    if (wear[i * 2 + 1] > 17) continue;
    out[i * 4 + 1] = pack(half(s));
    // Offset the tiller from the racing line. Store only the small lateral
    // correction so a half float still resolves individual comb teeth.
    out[i * 4 + 2] = pack(Math.sin(s * 0.085) * 0.24 + Math.sin(s * 0.177) * 0.075);
    if (s < 1876 || s > 4521) continue;
    const gap = s > 2355 && s < 2382 && wear[i * 2] < -2.5;
    out[i * 4 + 3] = pack(gap ? 0 : 1);
  }
  return { x0, z0, cell, cols, rows, out, wear, along };
}

function pisteMap({ x0, z0, cell, cols, rows, out, wear, along }: ReturnType<typeof pisteData>) {
  const t = new THREE.DataTexture(out, cols, rows, THREE.RGBAFormat, THREE.HalfFloatType);
  t.needsUpdate = true;
  const near = (x: number, z: number, rock: boolean) => {
    const i = Math.floor((x - x0) / cell);
    const j = Math.floor((z - z0) / cell);
    if (i < 0 || j < 0 || i >= cols || j >= rows) return false;
    const k = j * cols + i;
    const s = along[k];
    if (s < 1854 || s > 4526) return false;
    const margin = rock ? 8 + wall(s, Math.sign(wear[k * 2])) * 1.9 : 3;
    return wear[k * 2 + 1] < half(s) + margin;
  };
  return { texture: t, wear, near };
}
