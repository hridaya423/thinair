import * as THREE from 'three/webgpu';
import { lerp } from '../core/math';
import { warmPipelines } from '../engine/pipelines';
import { FrameQueue } from '../engine/quality';
import { Approach, FIRST_LIGHT, FIRST_THAW, type Wish } from './approach';
import type { Place } from './dawn';
import { loadParts, Portrait } from './portrait';

type Size = [width: number, height: number, ratio: number];
interface Opening { canvas: OffscreenCanvas; base: string; epoch: number; rich: boolean; calm: boolean }
export type Order =
  | { open: Opening }
  | { size: Size }
  | { wish: Partial<Wish> }
  | { rest: boolean }
  | { place: Place | null }
  | { title: boolean }
  | { snow: number }
  | { words: ImageBitmap; fresh: boolean }
  | { written: boolean; chosen: number }
  | { dive: number }
  | { valley: ImageBitmap; tilt: number; sign: boolean };

const REMAINS = 0.9;
const DISSOLVE = 1.4;
const PACE = { frames: 50, slow: 0.021, step: 0.86, least: 0.6 };

const wish: Partial<Wish> = {};
let stage: { renderer: THREE.WebGPURenderer; approach: Approach; portrait: Portrait; draw: (now: number) => void } | undefined;
let size: Size = [1, 1, 1];
let scale = 1;
let owed = false;
let resting = false;

function fit(renderer: THREE.WebGPURenderer) {
  const [width, height, ratio] = size;
  renderer.setPixelRatio(ratio * scale);
  renderer.setSize(width, height, false);
}

async function open({ canvas, base, epoch, rich, calm }: Opening) {
  const renderer = new THREE.WebGPURenderer({ canvas: canvas as unknown as HTMLCanvasElement, antialias: false, reversedDepthBuffer: true, powerPreference: 'high-performance' });
  const [parts, release] = await Promise.all([loadParts(`${base}front/`).finally(() => postMessage('fetched')), renderer.init().then(() => {
    const { device } = renderer.backend as unknown as { device?: GPUDevice };
    if (!device) throw new Error('no WebGPU in a worker');
    return warmPipelines(device, 'front', base);
  })]);
  const { device } = renderer.backend as unknown as { device: GPUDevice };
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFShadowMap;
  renderer.setClearColor(0, 0);
  fit(renderer);
  const portrait = new Portrait(renderer, parts, rich);
  const approach = new Approach(epoch, calm);
  let last = 0;
  let here = false;
  let slow = 0;
  let count = 0;
  const { script } = portrait.glass;
  const frames = new FrameQueue(device.queue);
  const draw = (now: number) => {
    if (frames.full) return;
    const dt = last ? Math.min((now - last) / 1000, 0.05) : 0;
    last = now;
    Object.assign(approach.wish, wish);
    approach.step(dt);
    const { shot, share } = approach;
    if (wish.pointer) portrait.touch(wish.pointer.x, wish.pointer.y);
    portrait.dissolve(shot.dive ? 1 : dt / DISSOLVE);
    script.step(dt);
    script.fade(shot.dive);
    portrait.render(shot, lerp(FIRST_LIGHT, 1, share), lerp(FIRST_THAW, REMAINS, share));
    frames.submitted();
    if (!here || shot.dive) slow = count = 0;
    else if (slow += dt, ++count === PACE.frames) {
      if (slow / count > PACE.slow && scale > PACE.least) renderer.setPixelRatio(size[2] * (scale *= PACE.step));
      slow = count = 0;
    }
    if (owed) postMessage('drawn');
    owed = false;
    if (here || wish.target !== 1) return;
    here = true;
    postMessage({ here: shot });
  };
  await portrait.compile();
  fit(renderer);
  stage = { renderer, approach, portrait, draw };
  draw(0);
  release();
  await device.queue.onSubmittedWorkDone();
  postMessage('seen');
  if (!resting) renderer.setAnimationLoop(draw);
}

addEventListener('message', ({ data }: MessageEvent<Order>) => {
  if ('open' in data) return void open(data.open).catch((e) => postMessage({ failed: String(e) }));
  if ('wish' in data) return void Object.assign(wish, data.wish);
  if ('size' in data) size = data.size;
  if ('rest' in data) resting = data.rest;
  if (!stage) return;
  const { renderer, approach, portrait, draw } = stage;
  if ('size' in data) fit(renderer);
  else if ('rest' in data) void renderer.setAnimationLoop(data.rest ? null : draw);
  else if ('dive' in data) approach.shot.dive = data.dive;
  else if ('title' in data) portrait.name(data.title);
  else if ('snow' in data) portrait.snowed(data.snow);
  else if ('place' in data) portrait.stand(data.place);
  else if ('words' in data) portrait.glass.script.write(data.words, data.fresh);
  else if ('written' in data) portrait.glass.script.wish(data.written, data.chosen);
  else {
    portrait.receive(data.valley, data.tilt);
    owed = data.sign;
  }
});
