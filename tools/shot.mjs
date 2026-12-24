import { chromium } from 'playwright-core';
import { gpuArgs, settled, slot } from './gpu.mjs';

const [out, ...queries] = process.argv.slice(2);
const [width, height] = (process.env.SIZE ?? '1280x720').split('x').map(Number);
const lanes = Number(process.env.LANES ?? 2);
await settled();
const browser = await chromium.launch({ channel: 'chrome', headless: true, args: process.env.IGPU ? [] : gpuArgs() });
const jobs = queries.map((query, i) => ({ query, i }));

async function lane() {
  for (let job = jobs.shift(); job; job = jobs.shift()) {
    const { query, i } = job;
    const free = await slot();
    const page = await browser.newPage({ viewport: { width, height } });
    await page.routeWebSocket(/.*/, () => {});
    const log = new Set();
    let state = 'ok';
    const fail = (why) => {
      log.add(why);
      state = why;
    };
    page.on('console', (m) => ['error', 'warning'].includes(m.type()) && !m.text().includes('powerPreference') && log.add(m.text().slice(0, 260)));
    page.on('pageerror', (e) => log.add(String(e).slice(0, 700)));
    const t = Date.now();
    for (let attempt = 0; attempt < 3; attempt++) {
      log.clear();
      state = 'ok';
      await page.goto(`http://localhost:${process.env.PORT ?? 5231}/?${query}`);
      await page.waitForFunction(() => document.body.dataset.ready || document.body.dataset.error, null, { timeout: 40000 }).catch(() => fail('timeout'));
      if (!(await page.evaluate(() => /Event|404|SyntaxError|RangeError/.test(document.body.dataset.error ?? '')))) break;
      await settled();
    }
    if (process.env.WAIT) await page.waitForTimeout(Number(process.env.WAIT));
    const stops = new URLSearchParams(query).get('until')?.split(',').length ?? 1;
    for (let k = 1; k <= stops; k++) {
      await page.waitForFunction((n) => document.body.dataset.ready === n || document.body.dataset.error, String(k), { timeout: 40000 }).catch(() => fail(`timeout ${k}`));
      const path = stops > 1 ? `${out}_${i}_${String(k).padStart(2, '0')}.jpg` : `${out}_${i}.jpg`;
      await page.screenshot({ path, quality: 88, type: 'jpeg', timeout: 15000 }).catch((e) => fail(e.message.slice(0, 80)));
      await page.evaluate((n) => (document.body.dataset.go = n), String(k));
    }
    state = await page.evaluate((s) => document.body.dataset.error ?? s, state);
    if (state !== 'ok') process.exitCode = 1;
    console.log(i, query, `${((Date.now() - t) / 1000).toFixed(1)}s`, state, [...log].slice(0, 3).join('\n'));
    await page.close();
    free();
  }
}
await Promise.all(Array.from({ length: lanes }, lane));
await browser.close();
