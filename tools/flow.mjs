import assert from 'node:assert/strict';
import { chromium } from 'playwright-core';
import { gpuArgs, slot } from './gpu.mjs';

const out = process.argv[2] ?? '.cache/shots/flow';
const free = await slot();
const browser = await chromium.launch({ channel: 'chrome', headless: true, args: [...gpuArgs(), '--autoplay-policy=no-user-gesture-required'] });
const page = await browser.newPage({ viewport: { width: 1280, height: 720 } });
await page.routeWebSocket(/.*/, () => {});
await page.addInitScript(() => {
  window.late = [];
  const build = GPUDevice.prototype.createRenderPipeline;
  GPUDevice.prototype.createRenderPipeline = function (d) {
    if (window.game?.phase === 'ride') window.late.push(`${d.label} at ${Math.round(window.game.ride.s)}`);
    return build.call(this, d);
  };
});
const errors = [];
page.on('console', (m) => m.type() === 'error' && errors.push(m.text().slice(0, 300)));
page.on('pageerror', (e) => errors.push(String(e).slice(0, 300)));
const look = () => page.evaluate(() => {
  const { game } = window;
  const { memory } = game.stage.post.renderer.info;
  const p = game.flight.pos;
  return {
    phase: game.phase, paused: game.paused, time: game.ride.time, s: game.ride.s, speed: game.flight.speed, mode: game.flight.mode, x: p.x, y: p.y, z: p.z,
    light: game.ride.light, geometries: memory.geometries, textures: memory.textures, targets: memory.renderTargets, programs: memory.programs,
    view: document.querySelector('.screen').dataset.view ?? '', canvas: [document.querySelector('#view').width, document.querySelector('#view').height],
  };
});
const shot = (name) => page.screenshot({ path: `${out}_${name}.jpg`, type: 'jpeg', quality: 88 });
const step = async (name, run) => {
  try {
    await run();
    console.log('ok   ', name);
  } catch (e) {
    process.exitCode = 1;
    console.log('FAIL ', name, String(e.message).split('\n').slice(0, 6).join(' '));
  }
};
const until = (test, arg, timeout = 30000) => page.waitForFunction(test, arg, { timeout });

const began = Date.now();
await page.goto(`http://localhost:${process.env.PORT ?? 5231}/`);
await step('cold load reaches the title', async () => {
  if (await page.locator('#overture[role="progressbar"]').count()) {
    await page.mouse.click(515, 278);
    await page.keyboard.press('Space');
  }
  await until(() => performance.getEntriesByName('ready').length && document.querySelector('.screen').dataset.view === 'title', null, 90000);
  console.log('      load', ((Date.now() - began) / 1000).toFixed(1), 's');
  await page.waitForTimeout(1100);
  await shot('title');
});
const drill = (name) => until((step) => document.querySelector('.launch:not([hidden])')?.dataset.step === step, name, 4000);
const choose = async (action) => {
  const box = await page.locator(`[data-act="${action}"]`).boundingBox();
  assert.ok(box, action);
  await page.mouse.click(box.x + box.width / 2, box.y + box.height / 2);
};
await step('clicking Easy keeps keyboard controls and teaches the first run in the hut', async () => {
  await choose('level:1');
  await until(() => window.game.phase === 'gate');
  await drill('steer');
  await page.waitForTimeout(1500);
  await page.mouse.click(636, 344);
  assert.equal(await page.locator('#ui').getAttribute('data-device'), 'keys');
  assert.ok(await page.evaluate(() => window.game.gate.waiting));
  assert.deepEqual(await page.locator('.moves kbd').allTextContents(), ['A', 'D']);
  await shot('gate');
  await page.keyboard.press('KeyA');
  await page.keyboard.press('ArrowRight');
  await drill('pitch');
  assert.deepEqual(await page.locator('.moves kbd').allTextContents(), ['W', 'S']);
  await shot('pitch');
  await page.keyboard.press('KeyW');
  await page.keyboard.press('KeyS');
  await drill('ready');
  assert.equal(await page.locator('.launch b kbd').innerText(), 'Space');
  assert.ok(await page.evaluate(() => window.game.gate.waiting && !window.game.gate.doors));
});
await step('practice can be replayed, skipped and exited without starting the clock', async () => {
  await page.keyboard.press('Escape');
  await page.waitForTimeout(1100);
  await choose('title');
  await page.waitForTimeout(1200);
  await choose('practice');
  await drill('steer');
  await page.waitForTimeout(1400);
  await page.keyboard.press('Enter');
  await drill('ready');
  await page.locator('.launch .return').click();
  await until(() => window.game.phase === 'title');
  await page.waitForTimeout(1200);
  assert.equal(await page.evaluate(() => window.game.stage.save.runs), 0);
  await page.keyboard.press('Enter');
  await drill('ready');
  await page.waitForTimeout(1300);
});
await step('Space starts the beeps, a clean release launches', async () => {
  await page.keyboard.down('Space');
  await drill('countdown');
  await until(() => window.game.phase === 'ride');
  await page.keyboard.up('Space');
  await until(() => window.game.ride.burning > 0, null, 1000);
  await page.keyboard.down('KeyW');
  await until(() => window.game.ride.time > 3);
  assert.ok((await look()).speed > 10);
  await shot('ride');
});
await step('D turns right, S lifts off', async () => {
  const before = await page.evaluate(() => window.game.flight.heading);
  await page.keyboard.down('KeyD');
  await until((from) => window.game.flight.heading > from + 0.05, before, 4000);
  await page.keyboard.up('KeyD');
  await page.keyboard.up('KeyW');
  await page.keyboard.down('KeyS');
  await until(() => window.game.flight.mode === 'air' && window.game.flight.altitude > 2, null, 8000);
  await shot('air');
  await page.keyboard.up('KeyS');
});
await step('Escape stops the clock, Enter resumes', async () => {
  await page.keyboard.press('Escape');
  await until(() => window.game.paused);
  const a = await look();
  await page.waitForTimeout(600);
  const b = await look();
  assert.equal(a.time, b.time);
  assert.equal(a.x, b.x);
  await shot('pause');
  await page.keyboard.press('Enter');
  await until(() => !window.game.paused);
});
await step('Controls move only the hands, then the run goes on from the same place', async () => {
  await page.keyboard.press('Escape');
  await until(() => window.game.paused);
  const a = await look();
  await page.evaluate(() => document.querySelector('#ui [data-act="controls"]').click());
  await until(() => window.game.hanging);
  await page.keyboard.down('KeyA');
  await until(() => window.game.show.avatar.steer < -0.9);
  await page.waitForTimeout(500);
  await shot('controls');
  await page.keyboard.up('KeyA');
  await page.keyboard.press('Escape');
  await until(() => !window.game.hanging && document.querySelector('.screen').dataset.view === 'pause');
  const b = await look();
  for (const key of ['time', 'x', 'y', 'z', 'speed']) assert.equal(a[key], b[key], key);
  await page.evaluate(() => document.querySelector('#ui [data-act="settings"]').click());
  await until(() => document.querySelector('.screen').dataset.view === 'settings');
  await page.waitForTimeout(800);
  await shot('settings');
  await page.keyboard.press('Escape');
  await page.waitForTimeout(300);
  await page.keyboard.press('Escape');
  await until((time) => window.game.ride.time > time + 0.1, a.time);
  const c = await look();
  assert.ok(Math.hypot(c.x - a.x, c.z - a.z) < 20);
});
let first;
await step('two restarts return to the same state', async () => {
  await page.keyboard.press('KeyR');
  await until(() => window.game.ride.time > 0.3 && window.game.ride.time < 4);
  first = await look();
  await page.waitForTimeout(1500);
  await page.keyboard.press('KeyR');
  await until(() => window.game.ride.time > 0.3 && window.game.ride.time < 4);
  const second = await look();
  for (const key of ['geometries', 'textures', 'targets']) assert.ok(second[key] <= first[key], `${key} ${first[key]} -> ${second[key]}`);
  assert.ok(Math.abs(second.x - first.x) < 12 && Math.abs(second.z - first.z) < 12);
});
await step('resize keeps the picture sharp', async () => {
  await page.setViewportSize({ width: 1600, height: 800 });
  await page.waitForTimeout(400);
  const { canvas } = await look();
  assert.deepEqual(canvas, [1600, 800]);
  await page.setViewportSize({ width: 1280, height: 720 });
});
await step('a finished run shows the results, Again starts a new run', async () => {
  await page.evaluate(() => {
    window.game.begin(4440, 36);
  });
  await until(() => window.game.phase === 'end', null, 20000);
  await until(() => window.game.phase === 'over', null, 20000);
  await page.waitForTimeout(1500);
  await shot('over');
  assert.equal((await look()).view, 'over');
  await page.keyboard.press('Enter');
  await until(() => window.game.phase === 'ride' && window.game.ride.time < 3);
  const now = await look();
  assert.ok(now.s < 1900);
  await page.waitForTimeout(2500);
  await shot('again');
});
await step('repeated runs keep GPU memory level', async () => {
  const seen = [];
  for (let i = 0; i < 4; i++) {
    await page.evaluate(() => window.game.begin(4440, 36));
    await until(() => window.game.phase === 'over', null, 30000);
    await page.keyboard.press('Enter');
    await until(() => window.game.phase === 'ride' && window.game.ride.time > 1);
    seen.push(await look());
  }
  for (const key of ['geometries', 'textures', 'targets']) {
    const row = seen.map((s) => s[key]);
    assert.ok(row[3] <= row[2], `${key} ${row}`);
  }
});
await step('no shader is built during a ride', async () => {
  for (const s of [2000, 2130, 2270, 2480, 2730, 2970, 3340, 3490, 3700, 3960, 4150]) {
    await page.evaluate((at) => window.game.begin(at, 36), s);
    await page.waitForTimeout(1000);
  }
  assert.deepEqual(await page.evaluate(() => window.late), []);
});
await step('no console errors', () => assert.deepEqual(errors, []));
await browser.close();

const plain = await chromium.launch({ channel: 'chrome', headless: true });
await step('the default graphics chip draws sky and snow', async () => {
  const view = await plain.newPage({ viewport: { width: 640, height: 400 } });
  await view.routeWebSocket(/.*/, () => {});
  await view.goto(`http://localhost:${process.env.PORT ?? 5231}/?bare&silent&until=2`);
  await view.waitForFunction(() => document.body.dataset.ready, null, { timeout: 90000 });
  for (const s of [1900, 2700, 3450]) {
    await view.evaluate((at) => window.game.begin(at, 20), s);
    await view.waitForTimeout(1500);
    const picture = (await view.screenshot({ type: 'jpeg', path: `${out}_plain_${s}.jpg` })).toString('base64');
    const dark = await view.evaluate(async (data) => {
      const image = await createImageBitmap(await (await fetch(`data:image/jpeg;base64,${data}`)).blob());
      const pen = new OffscreenCanvas(image.width, image.height).getContext('2d');
      pen.drawImage(image, 0, 0);
      const { data: rgba } = pen.getImageData(0, 0, image.width, image.height);
      let n = 0;
      for (let i = 0; i < rgba.length; i += 4) if (Math.max(rgba[i], rgba[i + 1], rgba[i + 2]) < 32) n++;
      return (n * 4) / rgba.length;
    }, picture);
    assert.ok(dark < 0.15, `s ${s}: ${Math.round(dark * 100)} percent of the picture is black`);
  }
});
await plain.close();
free();
