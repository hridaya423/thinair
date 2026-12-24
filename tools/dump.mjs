import { writeFileSync } from 'node:fs';
import { chromium } from 'playwright-core';
import { gpuArgs, slot } from './gpu.mjs';

const free = await slot();
const browser = await chromium.launch({ channel: 'chrome', headless: true, args: gpuArgs() });
const page = await browser.newPage({ viewport: { width: 320, height: 180 } });
page.on('pageerror', (e) => console.error(String(e).slice(0, 400)));
await page.goto('http://localhost:5231/?q=low&fixed=0.0167&until=1');
await page.waitForFunction(() => window.game || document.body.dataset.error, null, { timeout: 60000 });
const error = await page.evaluate(() => document.body.dataset.error);
if (error) throw new Error(error);
const extras = await page.evaluate(async () => {
  const { obstacles, field } = window.game.stage.world.ground;
  const every = (map) => [...new Set([...map.values()].flat())];
  const before = new Uint16Array(await (await fetch('/data/village_roofs.bin')).arrayBuffer());
  const roofs = [];
  field.roofs.data.forEach((v, i) => v !== before[i] && roofs.push(i, v));
  return {
    walls: every(obstacles.walls).filter((w) => w.owner < 0 && w.owner !== -3),
    posts: every(obstacles.posts).filter((p) => !['tree', 'pylon', 'stone', 'ice', 'bale'].includes(p.kind)),
    cables: obstacles.cables.map((c) => ({ id: c.id, points: c.points.map((p) => [p.x, p.y, p.z]) })),
    tubes: obstacles.tubes,
    roofs,
  };
});
writeFileSync('tools/extras.json', JSON.stringify(extras, (_, v) => (typeof v === 'number' ? Math.round(v * 1000) / 1000 : v)));
console.log(Object.entries(extras).map(([k, v]) => `${k} ${v.length}`).join(', '));
await browser.close();
free();
