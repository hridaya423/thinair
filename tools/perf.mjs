import { chromium } from 'playwright-core';
import { gpuArgs, slot } from './gpu.mjs';

const [size = '2560x1440', seconds = '20', extra = ''] = process.argv.slice(2);
const [width, height] = size.split('x').map(Number);
const free = await slot();
const browser = await chromium.launch({ channel: 'chrome', headless: true, args: [...(process.env.IGPU ? [] : gpuArgs()), '--disable-frame-rate-limit', '--disable-gpu-vsync'] });
const page = await browser.newPage({ viewport: { width, height } });
await page.routeWebSocket(/.*/, () => {});
const log = new Set();
page.on('console', (m) => m.type() === 'error' && log.add(m.text().slice(0, 300)));
page.on('pageerror', (e) => log.add(String(e).slice(0, 300)));
const began = Date.now();
await page.goto(`http://localhost:${process.env.PORT ?? 5231}/?bot=0.5&silent&until=5${extra}`);
await page.waitForFunction(() => document.body.dataset.ready || document.body.dataset.error, null, { timeout: 45000 }).catch(() => log.add('timeout'));
const load = (Date.now() - began) / 1000;
const out = await page.evaluate((ms) => new Promise((done) => {
  const gaps = [];
  const marks = [];
  const { renderer } = window.game.stage.post;
  let calls = renderer.info.render.calls;
  let last = performance.now();
  const end = last + ms;
  const tick = () => {
    const now = performance.now();
    // The renderer can skip a tick with two frames still on the GPU.
    // Counting those callbacks would report a faster run than was drawn.
    if (renderer.info.render.calls !== calls) {
      calls = renderer.info.render.calls;
      gaps.push(now - last);
      if (now - last > 34) marks.push([Math.round(window.game.ride.s), Math.round(now - last)]);
      last = now;
    }
    if (now < end) requestAnimationFrame(tick);
    else {
      const g = (gaps.length > 5 ? gaps.slice(5) : gaps).sort((a, b) => a - b);
      if (!g.length) return done({ frames: 0, error: 'No rendered frames' });
      const at = (q) => +g[Math.floor(g.length * q)].toFixed(2);
      const m = renderer.info;
      done({ frames: g.length, mean: +(g.reduce((a, b) => a + b, 0) / g.length).toFixed(2), p50: at(0.5), p95: at(0.95), p99: at(0.99), worst: at(0.9999), s: Math.round(window.game.ride.s), hitches: marks.slice(0, 20), render: m.render, memory: m.memory });
    }
  };
  requestAnimationFrame(tick);
}), Number(seconds) * 1000);
console.log(JSON.stringify({ size, load, ...out, log: [...log] }));
await browser.close();
free();
