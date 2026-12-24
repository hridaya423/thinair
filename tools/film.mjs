import { spawnSync } from 'node:child_process';
import { rmSync, writeFileSync } from 'node:fs';
import { chromium } from 'playwright-core';
import { gpuArgs, settled, slot } from './gpu.mjs';

const [out, query, seconds = '80'] = process.argv.slice(2);
const [width, height] = (process.env.SIZE ?? '1920x1080').split('x').map(Number);
const FPS = 60;
const total = Math.round(Number(seconds) * FPS);

await settled();
const free = await slot();
const browser = await chromium.launch({ channel: 'chrome', headless: true, args: gpuArgs() });
const page = await browser.newPage({ viewport: { width, height } });
await page.routeWebSocket(/.*/, () => {});
const raw = `${out}.h264`;
const parts = [];
await page.exposeBinding('keep', (_, i, data) => { parts[i] = Buffer.from(data, 'base64'); });
await page.addInitScript(({ width, height, total, FPS }) => {
  const native = window.requestAnimationFrame.bind(window);
  const pending = [];
  const film = { count: 0, done: false };
  window.film = film;
  const text = (chunk) => {
    const bytes = new Uint8Array(chunk.byteLength);
    chunk.copyTo(bytes);
    let s = '';
    for (let i = 0; i < bytes.length; i += 32768) s += String.fromCharCode(...bytes.subarray(i, i + 32768));
    return btoa(s);
  };
  const encoder = new VideoEncoder({ output: (chunk) => pending.push(window.keep(pending.length, text(chunk))), error: (e) => { film.error = String(e); } });
  encoder.configure({ codec: 'avc1.640034', width, height, bitrate: 9e7, framerate: FPS, hardwareAcceleration: 'prefer-software', avc: { format: 'annexb' } });
  window.requestAnimationFrame = (call) => native(function step(t) {
    if (encoder.encodeQueueSize > 6) return native(step);
    call(t);
    if (call.name !== 'update' || !window.game || film.done) return;
    const frame = new VideoFrame(document.querySelector('canvas'), { timestamp: (film.count * 1e6) / FPS });
    encoder.encode(frame, { keyFrame: film.count % FPS === 0 });
    frame.close();
    if (++film.count === total) {
      film.done = true;
      encoder.flush().then(() => Promise.all(pending)).then(() => { film.saved = true; });
    }
  });
}, { width, height, total, FPS });
const errors = [];
page.on('pageerror', (e) => errors.push(String(e).slice(0, 200)));
await page.goto(`http://localhost:${process.env.PORT ?? 5231}/?${query}&fixed=${1 / FPS}&until=1e9`);
const t = Date.now();
await page.waitForFunction(() => window.film.saved || window.film.error, null, { timeout: 560000 });
console.log(await page.evaluate(() => window.film), `${((Date.now() - t) / 1000).toFixed(0)}s`, errors.join(' | '));
writeFileSync(raw, Buffer.concat(parts));
await browser.close();
free();
spawnSync('ffmpeg', ['-v', 'error', '-y', '-r', String(FPS), '-i', raw, '-c', 'copy', '-bsf:v', 'setts=ts=N/TB_OUT/60', `${out}.mp4`], { stdio: 'inherit' });
rmSync(raw);
