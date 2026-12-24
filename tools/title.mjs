import { chromium } from 'playwright-core';
import { gpuArgs, slot } from './gpu.mjs';
const free = await slot();
const browser = await chromium.launch({ channel: 'chrome', headless: true, args: [...gpuArgs(), '--disable-frame-rate-limit'] });
for (const [size, q] of [[[2272, 1420], 'plain'], [[2272, 1420], ''], [[1920, 1080], 'plain']]) {
  const page = await browser.newPage({ viewport: { width: size[0], height: size[1] } });
  await page.routeWebSocket(/.*/, () => {});
  await page.goto(`${process.env.BASE ?? 'http://localhost:5231'}/tools/front.html?day=1&thaw=0.9&${q}`);
  await page.waitForFunction(() => document.body.dataset.ready, null, { timeout: 40000 });
  const r = await page.evaluate(async () => {
    const { draw, renderer, shot } = window;
    const queue = renderer.backend.device.queue;
    const run = async (n) => { const t = performance.now(); let cpu = 0; for (let i = 0; i < n; i++) { const a = performance.now(); shot.time += 0.016; draw(); cpu += performance.now() - a; if (i % 4 === 3) await queue.onSubmittedWorkDone(); } await queue.onSubmittedWorkDone(); return [(performance.now() - t) / n, cpu / n]; };
    await run(30);
    const all = await run(120);
    return { all, tris: renderer.info.render.triangles, calls: renderer.info.render.drawCalls };
  });
  console.log(size.join('x'), q || 'rich', JSON.stringify(r));
  await page.close();
}
await browser.close(); free(); process.exit(0);
