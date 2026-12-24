import * as THREE from 'three/webgpu';
import { FIRST_LIGHT, FIRST_THAW } from '../src/front/approach';
import { loadParts, Portrait } from '../src/front/portrait';
import { OPENING } from '../src/front/shot';

const q = new URLSearchParams(location.search);
if (q.has('cover')) {
  if (q.get('cover') !== 'tall') OPENING.fov = Math.atan(Math.tan(OPENING.fov * Math.PI / 360) * 1.375) * 360 / Math.PI;
  q.set('day', String(FIRST_LIGHT));
  q.set('thaw', String(FIRST_THAW));
  q.set('arrive', '0');
}
const n = (key: string, or: number) => Number(q.get(key) ?? or);
if (q.has('macro')) {
  const [yaw, pitch, distance, fov, roll, ...at] = q.get('macro')!.split(',').map(Number);
  Object.assign(OPENING, { yaw, pitch, distance, fov, roll });
  OPENING.aim.fromArray(at);
}
const canvas = document.querySelector<HTMLCanvasElement>('#view')!;
const renderer = new THREE.WebGPURenderer({ canvas, antialias: false, reversedDepthBuffer: true });
const began = performance.now();
await renderer.init();
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFShadowMap;
renderer.setClearColor(0, 0);
renderer.setPixelRatio(n('dpr', 1));
renderer.setSize(innerWidth, innerHeight, false);
const parts = await loadParts(q.get('from') ?? '/front/');
const loaded = performance.now();
const portrait = new Portrait(renderer, parts, !q.has('plain'));
if (q.has('live')) {
  portrait.receive(await createImageBitmap(await (await fetch('/tools/valley.jpg')).blob()), n('tilt', -0.12));
  portrait.dissolve(1);
}
portrait.snowed(n('snowed', 1));
const shot = { arrive: n('arrive', 1), panel: n('panel', 0), dive: n('dive', 0), x: n('x', 0), y: n('y', 0), time: n('time', 1.2) };
const draw = () => portrait.render(shot, n('day', 1), n('thaw', n('day', 1)));
await portrait.compile();
console.log('front compiled', Math.round(performance.now() - loaded));
draw();
await (renderer.backend as unknown as { device: GPUDevice }).device.queue.onSubmittedWorkDone();
console.log('front', Math.round(loaded - began), 'ms files', Math.round(performance.now() - loaded), 'ms first frame', renderer.info.render.triangles, 'triangles');
if (q.has('run')) {
  renderer.setAnimationLoop((t) => {
    shot.time = t / 1000;
    draw();
  });
} else {
  for (let i = 0; i < 3; i++) {
    await new Promise(requestAnimationFrame);
    draw();
  }
  if (q.has('was')) {
    const { dive, time } = shot;
    Object.assign(shot, { dive: n('was', 0), time: time - 1 / 60 });
    draw();
    Object.assign(shot, { dive, time });
    draw();
  }
}
Object.assign(window, { portrait, shot, draw, renderer });
document.body.dataset.ready = '1';
