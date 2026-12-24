import { chromium } from 'playwright-core';
import { gpuArgs, slot } from './gpu.mjs';

const [size = '2560x1440', s = '1880', extra = ''] = process.argv.slice(2);
const [width, height] = size.split('x').map(Number);
const held = [];
held.push(await slot(process.env.ALONE ? 3 : 1));
const browser = await chromium.launch({ channel: 'chrome', headless: true, args: [...(process.env.IGPU ? [] : gpuArgs()), '--disable-frame-rate-limit', '--disable-gpu-vsync'] });
const page = await browser.newPage({ viewport: { width, height } });
await page.routeWebSocket(/.*/, () => {});
page.on('pageerror', (e) => console.log(String(e).slice(0, 300)));
await page.addInitScript(() => {
  const MOST = 256;
  const seen = (window.passes = new Map());
  let device; let set; let store; let names = []; let busy = false; let armed = false;
  const request = GPUAdapter.prototype.requestDevice;
  GPUAdapter.prototype.requestDevice = async function (d = {}) {
    device = await request.call(this, { ...d, requiredFeatures: [...(d.requiredFeatures ?? []), 'timestamp-query'] });
    set = device.createQuerySet({ type: 'timestamp', count: MOST });
    store = device.createBuffer({ size: MOST * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    return device;
  };
  const sizes = new WeakMap();
  const view = GPUTexture.prototype.createView;
  GPUTexture.prototype.createView = function (d) { const v = view.call(this, d); sizes.set(v, `${this.width >> (d?.baseMipLevel ?? 0)}x${this.height >> (d?.baseMipLevel ?? 0)}`); return v; };
  const stamp = (d, name) => {
    if (!armed || !set || d.timestampWrites || names.length * 2 + 2 > MOST) return d;
    const i = names.push(name) - 1;
    return { ...d, timestampWrites: { querySet: set, beginningOfPassWriteIndex: i * 2, endOfPassWriteIndex: i * 2 + 1 } };
  };
  const render = GPUCommandEncoder.prototype.beginRenderPass;
  GPUCommandEncoder.prototype.beginRenderPass = function (d) {
    const at = [...d.colorAttachments].find(Boolean) ?? d.depthStencilAttachment;
    return render.call(this, stamp(d, `${d.label ?? ''} ${sizes.get(at.view) ?? ''} c${[...d.colorAttachments].length}${d.depthStencilAttachment ? 'd' : ''}`));
  };
  const compute = GPUCommandEncoder.prototype.beginComputePass;
  GPUCommandEncoder.prototype.beginComputePass = function (d = {}) { return compute.call(this, stamp(d, `compute ${d.label ?? ''}`)); };
  const frame = () => {
    requestAnimationFrame(frame);
    if (!device || busy) return;
    if (!armed) { names = []; armed = true; return; }
    armed = false;
    if (!names.length) return;
    busy = true;
    const read = device.createBuffer({ size: MOST * 8, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const e = device.createCommandEncoder();
    e.resolveQuerySet(set, 0, names.length * 2, store, 0);
    e.copyBufferToBuffer(store, 0, read, 0, MOST * 8);
    device.queue.submit([e.finish()]);
    const list = names;
    read.mapAsync(GPUMapMode.READ).then(() => {
      const t = new BigInt64Array(read.getMappedRange());
      const count = new Map();
      let total = 0;
      list.forEach((n, i) => {
        const ms = Number(t[i * 2 + 1] - t[i * 2]) / 1e6;
        const k = count.get(n) ?? 0;
        count.set(n, k + 1);
        const key = k ? `${n} #${k}` : n;
        if (!seen.has(key)) seen.set(key, []);
        seen.get(key).push(ms);
        total += ms;
      });
      if (!seen.has('TOTAL')) seen.set('TOTAL', []);
      seen.get('TOTAL').push(total);
      read.unmap(); read.destroy(); busy = false;
    });
  };
  requestAnimationFrame(frame);
});
await page.goto(`http://localhost:${process.env.PORT ?? 5231}/?bot=0.5&s=${s}&v=30&silent&until=5&runs=9${extra}`);
await page.waitForFunction(() => window.game?.ride.time > 0.5, null, { timeout: 90000 });
await page.evaluate(() => window.passes.clear());
await page.waitForTimeout(Number(process.env.MS ?? 9000));
const rows = await page.evaluate(() => [...window.passes].map(([k, v]) => { const a = v.toSorted((x, y) => x - y); const at = (q) => a[Math.floor((a.length - 1) * q)]; return [k, a.length, at(0.1), at(0.5), at(0.95)]; }));
const frames = rows.find((r) => r[0] === 'TOTAL')[1];
rows.sort((a, b) => b[3] * b[1] - a[3] * a[1]);
console.log(`${size} s=${s}${extra} frames ${frames}`);
for (const [k, n, lo, mid, hi] of rows.slice(0, Number(process.env.ROWS ?? 26))) console.log(`${lo.toFixed(2).padStart(7)} ${mid.toFixed(2).padStart(7)} ${hi.toFixed(2).padStart(7)}  x${(n / frames).toFixed(2)}  ${k}`);
await browser.close();
for (const free of held) free();
