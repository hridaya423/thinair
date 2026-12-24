import { mkdirSync, writeFileSync } from 'node:fs';
import { deflateSync } from 'node:zlib';
import { chromium } from 'playwright-core';
import { gpuArgs, slot } from './gpu.mjs';

const [url = 'http://localhost:5231/play/', out = 'public/pipelines/'] = process.argv.slice(2);
mkdirSync(out, { recursive: true });
const free = await slot();
const browser = await chromium.launch({ channel: 'chrome', headless: true, args: gpuArgs() });
const record = async (tier) => {
  const page = await (await browser.newContext({ viewport: { width: 1280, height: 720 } })).newPage();
  await page.routeWebSocket(/.*/, () => {});
  await page.route('**/pipelines/**', (r) => r.abort());
  await page.goto(`${url}?silent&q=${tier}`);
  await page.waitForFunction(() => performance.getEntriesByName('ready').length, null, { timeout: 100000 });
  const lists = await page.waitForFunction(async () => {
    const cache = await caches.open('whiteout-pipelines');
    const keys = await cache.keys();
    if (keys.length < 2) return null;
    return Promise.all(keys.map(async (k) => [new URL(k.url).pathname.split('/pipelines-')[1], await (await cache.match(k)).text()]));
  }).then((h) => h.jsonValue());
  for (const [name, text] of lists) {
    const packed = deflateSync(text, { level: 9 });
    writeFileSync(`${out}${name}.bin`, packed);
    console.log(tier, name, text.split('\n').length, 'pipelines', (packed.length / 1e6).toFixed(2), 'MB');
  }
  await page.close();
};
for (const pair of [['medium', 'high'], ['low', 'ultra']]) await Promise.all(pair.map(record));
await browser.close();
free();
process.exit(0);
