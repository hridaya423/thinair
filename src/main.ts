import './ui/style.css';
import * as THREE from 'three/webgpu';
import { Sound } from './audio/sound';
import { lerp } from './core/math';
import { Desk } from './desk';
import { type Backend, returning, warmPipelines, writeOnce } from './engine/pipelines';
import { Post } from './engine/post';
import { Cadence, FrameQueue, guessTier, type Tier, TIERS, type TierName } from './engine/quality';
import { Overture } from './front/overture';
import { Game } from './game/game';
import { Input } from './game/input';
import type { RivalFile } from './game/race';
import { pack, Save, sharedTape } from './game/save';
import { Reel } from './reel';
import { DEFAULTS } from './ui/settings';
import { type Settings, Ui } from './ui/ui';
import { Avalanche } from './world/avalanche';
import { Flurry } from './world/flurry';
import { loadModels, loadScene } from './world/models';
import { Blast } from './world/blast';
import { Smoke } from './world/smoke';
import { Spray } from './world/spray';
import { assetLoader, PARTS, World } from './world/world';

const BYTES = 248208232;
const FRONT_PIXELS = { low: 0.9e6, medium: 4e6, high: 5e6, ultra: 8.4e6 };
const PHASES = { files: 0.32, built: 0.39, world: 0.43, shaders: 0.76, mirror: 0.83 };
const LIMITS = [['maxTextureDimension2D', 8192], ['maxSampledTexturesPerShaderStage', 24], ['maxSamplersPerShaderStage', 16]] as const;

const canvas = document.querySelector<HTMLCanvasElement>('#view')!;
const settings: Settings = { ...DEFAULTS };
const ui = new Ui(document.querySelector<HTMLElement>('#ui')!, settings);
const query = new URLSearchParams(location.search);
const cover = document.querySelector<HTMLElement>('#overture')!;
const boot = new AbortController();
let context: AudioContext | null = null;
let overture: Overture | undefined;

async function main() {
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) return refuse('webgpu', 'no adapter');
  const { vendor = '', architecture = '' } = (adapter as GPUAdapter & { info?: GPUAdapterInfo }).info ?? {};
  const wanted = query.get('q') ?? settings.quality;
  const tier = TIERS[Object.hasOwn(TIERS, wanted) ? wanted as TierName : guessTier(vendor, architecture)];
  const fixed = import.meta.env.DEV && query.has('fixed');
  if (!fixed && typeof canvas.transferControlToOffscreen === 'function') {
    try {
      overture = new Overture(canvas, FRONT_PIXELS[tier.name], tier.rich);
    } catch (error) {
      console.warn('Using the static title', error);
    }
  }
  const stage = overture;
  const requiredLimits = Object.fromEntries(LIMITS.map(([name, most]) => [name, Math.min(most, adapter.limits[name])]));
  const renderer = new THREE.WebGPURenderer({ canvas, antialias: false, reversedDepthBuffer: true, requiredLimits });
  // An offscreen title has its own animation loop. End both before a
  // reload discards their canvas contexts, but keep a cached page intact.
  addEventListener('pagehide', (event) => {
    if (event.persisted) return;
    boot.abort();
    overture?.close();
    void context?.close().catch(() => {});
    void renderer.dispose();
  });
  await renderer.init();
  if (boot.signal.aborted) return;
  const backend = renderer.backend as unknown as Backend;
  writeOnce(backend);
  renderer.onDeviceLost = (info: { message: string }) => {
    renderer.setAnimationLoop(null);
    refuse('lost', info.message, new Save().time);
  };
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFShadowMap;
  renderer.setClearColor(0x000000, 0);

  const save = new Save();
  const quiet = query.has('fixed') || query.has('silent');
  if (!quiet) context = new AudioContext({ latencyHint: 'interactive' });
  const release = warmPipelines(backend.device, tier.name, import.meta.env.BASE_URL, stage?.seen);
  let ready = false;
  let reported = 0;
  const percent = cover.querySelector('output')!;
  const loading = (share: number) => {
    if (share <= reported) return;
    const value = Math.floor(share * 100);
    if (value > Math.floor(reported * 100)) {
      cover.setAttribute('aria-valuenow', String(value));
      percent.textContent = value + '%';
      cover.style.setProperty('--loaded', String(share));
    }
    reported = share;
    stage?.progress(share);
  };
  // Activating the tab while it loads may unlock audio, never a race.
  const call = () => {
    void context?.resume().catch(() => {});
  };
  const { signal } = boot;
  addEventListener('keydown', call, { signal });
  addEventListener('click', call, { signal });
  ui.host = {
    start(mode, level, practice) {
      if (ready) game.start(mode, level, practice);
    },
    control: (device) => { if (ready) input.use(device); },
    skip: () => { input.skipped = true; },
    restart: () => game.restart(),
    retake: () => game.retake(),
    resume: () => game.pause(false),
    title: () => game.title(),
    hang: (on) => game.hang(on),
    photo: () => desk.shoot(),
    kit: (bib) => game.kit(bib),
    share: async () => `${location.origin}${location.pathname}#r=${pack(game.link().encode())}`,
    change(s) {
      if (ready) desk.change(s);
    },
  };
  if (vendor.toLowerCase() === 'intel') ui.notice();
  const [rider, birds, world, rivals, sound, density] = await receive(renderer, tier, loading, stage?.fetched);
  if (signal.aborted) return;
  loading(PHASES.built);
  performance.mark('world');
  await new Promise(requestAnimationFrame);

  const camera = new THREE.PerspectiveCamera(92, innerWidth / innerHeight, 0.1, 90000);
  const air = new THREE.Scene();
  const post = new Post(renderer, world.scene, air, camera, world.env, world.clouds, tier);
  const input = new Input(canvas);
  const spray = new Spray(tier.spray, tier.rich, world.env, world.terrain, post.distance);
  const flurry = new Flurry(tier, world, post.distance);
  const smoke = new Smoke(world.env, world.terrain, post.distance);
  const blast = new Blast(world.env, world.terrain, post.distance);
  air.add(spray.mesh, blast.group, smoke.mesh, flurry.mesh);
  await new Promise(requestAnimationFrame);
  const game = new Game({
    world, camera, post, spray, blast, smoke, flurry, input, ui, sound, save, rider: rider.scene, birds, rivals, shared: sharedTape(location.hash), detail: tier.name === 'low' ? 1 : 0,
    slab: (course) => {
      const avalanche = new Avalanche(world.env, world.terrain, course, tier, world.litter, density, {
        air, depth: post.distance, exposure: post.exposure, balance: post.balance, runout: world.clouds.runout,
      });
      world.scene.add(avalanche.group);
      return avalanche;
    },
  });

  await new Promise(requestAnimationFrame);
  const desk = new Desk(game, sound, input, ui, settings);
  const reel = new Reel(renderer, game, desk, tier, query.has('fixed'), overture);
  await warm(renderer, game, loading);
  release();
  if (signal.aborted) return;
  desk.obey(settings);
  loading(1);
  if (stage) {
    const shot = await stage.arrived;
    if (signal.aborted) return;
    if (shot) stage.open(shot);
    else {
      stage.close();
      overture = reel.lens = undefined;
    }
  } else cover.remove();
  boot.abort();
  ready = true;
  game.title();
  game.update(0);
  performance.mark('ready');
  if (import.meta.env.DEV) (window as unknown as { game: Game }).game = game;
  if (import.meta.env.DEV && query.size) {
    const { rehearse } = await import('./rehearse');
    if (document.body.dataset.error) return;
    return rehearse(query, game, renderer, reel.frame);
  }
  const cadence = new Cadence();
  const frames = new FrameQueue(backend.device.queue);
  let clock = 0;
  const frame = (t: number) => {
    if (frames.full || !cadence.due(t, game.phase === 'ride' && !game.paused)) return;
    const dt = clock ? Math.min((t - clock) / 1000, 0.05) : 0;
    clock = t;
    reel.frame(dt);
    if (renderer.info.render.frameCalls || renderer.info.compute.frameCalls) frames.submitted();
  };
  const visible = () => {
    if (document.body.dataset.error) return;
    clock = 0;
    void renderer.setAnimationLoop(document.hidden ? null : frame);
  };
  document.addEventListener('visibilitychange', visible);
  visible();
}

type Loading = (share: number) => void;

async function receive(renderer: THREE.WebGPURenderer, tier: Tier, loading: Loading, curtain?: Promise<unknown>) {
  let bytes = 0;
  const downloaded = (size: number) => {
    bytes += size;
    loading(Math.min(1, bytes / BYTES) * PHASES.files);
  };
  const traffic = new PerformanceObserver((list) => {
    for (const e of list.getEntries()) downloaded((e as PerformanceResourceTiming).encodedBodySize);
  });
  traffic.observe({ type: 'resource' });
  boot.signal.addEventListener('abort', () => traffic.disconnect(), { once: true });
  const title = returning(tier.name).then((cached) => cached ? undefined : curtain)
    .then(() => boot.signal.throwIfAborted());
  const assets = assetLoader(import.meta.env.BASE_URL, tier, renderer);
  const workers = PARTS.map(() => {
    const worker = new Worker(new URL('./world/world.ts', import.meta.url), { type: 'module' });
    worker.addEventListener('message', ({ data }) => {
      if (typeof data === 'number') downloaded(data);
    });
    return worker;
  });
  const loaded = await Promise.all([
    title.then(() => loadScene(assets, 'models/rider.glb')),
    title.then(() => loadModels(assets, 'models/chough.glb')),
    World.build(assets, renderer, tier, workers, (share) => loading(lerp(PHASES.files, PHASES.built, share)), title),
    title.then(() => assets.json<RivalFile>('data/rivals.json')),
    title.then(() => context ? Sound.load(import.meta.env.BASE_URL, context) : silence()),
    title.then(() => new THREE.TextureLoader().loadAsync(assets.base + 'textures/avalanche_density.png')),
  ]);
  traffic.disconnect();
  return loaded;
}

async function warm(renderer: THREE.WebGPURenderer, game: Game, loading: Loading) {
  const { world, post, camera, spray } = game.stage;
  game.stand();
  game.update(0);
  game.parade();
  await new Promise(requestAnimationFrame);
  world.update(renderer, camera, innerHeight);
  world.expose();
  loading(PHASES.world);
  await new Promise(requestAnimationFrame);
  performance.mark('scene');
  await Promise.all([
    renderer.compileComputeAsync([world.clouds.relight, spray.step]),
    post.compile((share) => loading(lerp(PHASES.world, PHASES.shaders, share))),
  ]);
  performance.mark('surround');
  await world.surround?.compile(renderer, world.scene, camera.position, (share) => loading(lerp(PHASES.shaders, PHASES.mirror, share)));
  performance.mark('pictures');
  loading(PHASES.mirror);
  await new Promise(requestAnimationFrame);
  post.render();
  loading(0.90);
  await new Promise(requestAnimationFrame);
  world.surround?.update(renderer, world.scene, camera.position);
  await new Promise(requestAnimationFrame);
  post.render();
  loading(0.94);
  await (renderer.backend as unknown as Backend).device.queue.onSubmittedWorkDone();
}

function refuse(kind: 'webgpu' | 'load' | 'lost', detail: string, saved?: number) {
  if (document.body.dataset.error) return;
  boot.abort();
  void context?.close().catch(() => {});
  overture?.close();
  cover.remove();
  document.body.dataset.error = detail || kind;
  ui.fail(kind, detail, saved);
}

const silence = () => new Proxy({}, { get: (_, key) => (key === 'then' ? undefined : () => 0), set: () => true }) as Sound;

main().catch((e) => {
  console.error(e);
  refuse('load', String(e?.stack ?? e).slice(0, 400));
});
