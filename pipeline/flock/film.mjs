import { chromium } from 'playwright-core';
import { mkdirSync, writeFileSync } from 'node:fs';
import { gpuArgs, slot } from '../../tools/gpu.mjs';

const [speed = '140', folder = 'flight', height = '540'] = process.argv.slice(2);
const out = '.cache/shots/flock/' + folder;
mkdirSync(out, { recursive: true });
const free = await slot();
const browser = await chromium.launch({ channel: 'chrome', args: [...gpuArgs(), '--disable-dawn-features=timestamp_quantization'] });
try {
  const page = await browser.newPage({ viewport: { width: Math.round(height * 16 / 9), height: +height } });
  await page.routeWebSocket(/.*/, () => {});
  let errors = 0;
  page.on('console', m => {
    if (m.type() === 'error' && errors++ < 4) console.error(m.text().slice(0, 1300));
  });
  page.on('pageerror', e => console.error(e.message.slice(0, 1100)));
  await page.goto('http://localhost:5231/?bare&q=medium&bot=0.5&fixed=0.03333333&until=0&s=' + (folder === 'profile' ? 3460 : 3330) + '&v=' + speed / 3.6);
  await page.waitForFunction(() => document.body.dataset.ready || document.body.dataset.error, null, { timeout: 52000 });
  console.log('ready', await page.evaluate(() => document.body.dataset.error ?? 'ok'));
  await page.evaluate(() => { window.game.paused = false; window.game.update(0); });
  const rows = [];
  if (folder === 'profile') {
    const profile = await page.evaluate(async () => {
      const { stage: { world, post }, camera, flight, ride, flock } = game;
      const { renderer } = post;
      const { backend } = renderer;
      const proto = GPURenderPassEncoder.prototype;
      const draw = proto.drawIndexed;
      let repeats = 0, calls = 0;
      proto.drawIndexed = function (...args) {
        if (args[0] === flock.group.children[0].geometry.index.count && args[1] === 30) {
          calls++;
          for (let j = 0; j < repeats; j++) draw.apply(this, args);
        }
        draw.apply(this, args);
      };
      const gpu = [], cpu = [];
      const median = a => a.sort((x, y) => x - y)[Math.floor(a.length / 2)];
      const measure = async count => {
        await new Promise(requestAnimationFrame);
        world.update(renderer, camera, innerHeight);
        repeats = count;
        calls = 0;
        const timer = backend.beginTimer();
        post.render();
        const result = await backend.endTimer(timer);
        return result?.delta;
      };
      for (let i = 0; i < 6; i++) {
        game.update(1 / 60);
        await measure(0);
      }
      for (let i = 0; i < 21; i++) {
        const a = await measure(0);
        const b = await measure(256);
        const c = await measure(0);
        if (a === undefined || b === undefined || c === undefined || !calls) throw Error('Missing GPU timing or draw');
        gpu.push((b - (a + c) / 2) / 256);
      }
      for (let i = 0; i < 21; i++) {
        const start = performance.now();
        for (let j = 0; j < 500; j++) flock.update(1 / 60, ride.s, flight, camera);
        cpu.push((performance.now() - start) / 500);
      }
      return { calls, gpu: median(gpu), cpu: median(cpu), gpuSamples: gpu, cpuSamples: cpu };
    });
    rows.push(profile);
    console.log(profile);
  }
  for (let i = 0; i <= 175 && folder !== 'profile'; i++) {
    const data = await page.evaluate(async i => {
      const { game: g } = window;
      const { camera, stage: { world, spray, post }, flock, flight, ride } = g;
      const { renderer } = post;
      const canvas = renderer.domElement;
      for (let j = 0; j < 3; j++) {
        await new Promise(requestAnimationFrame);
        if (i) g.update(1 / 30);
        world.update(renderer, camera, innerHeight);
        spray.update(renderer, g.flow, 2.4, 1.6);
        post.render();
      }
      const point = camera.position.clone();
      let visible = 0, near = 1e4, angle = 90;
      for (let j = 0; j < 30; j++) {
        point.fromBufferAttribute(flock.place, j).applyMatrix4(camera.matrixWorldInverse);
        const d = point.length();
        if (d < 20) angle = Math.min(angle, Math.acos(-point.z / d) * 180 / Math.PI);
        if (point.z >= 0) continue;
        point.applyMatrix4(camera.projectionMatrix);
        if (Math.abs(point.x) < 1 && Math.abs(point.y) < 1) {
          near = Math.min(near, d);
          visible++;
        }
      }
      return { i, s: ride.s, speed: flight.speed * 3.6, gap: flight.gap, visible, near, angle, jpg: canvas.toDataURL('image/jpeg', 0.94).split(',')[1] };
    }, i);
    const { jpg, ...row } = data;
    rows.push(row);
    writeFileSync(out + '/' + speed + '_' + String(i).padStart(3, '0') + '.jpg', Buffer.from(jpg, 'base64'));
    if (i % 10 === 0) console.log(i, ~~row.s, ~~row.speed, row.visible, row.near.toFixed(1));
    if (row.s >= 3620) break;
  }
  writeFileSync(out + '/' + speed + '.json', JSON.stringify(rows));
} finally {
  await browser.close();
  free();
}
