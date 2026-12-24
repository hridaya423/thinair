import { chromium } from 'playwright-core';
import { gpuArgs, settled, slot } from './gpu.mjs';

const [query, code] = process.argv.slice(2);
await settled();
const free = await slot();
const browser = await chromium.launch({ channel: 'chrome', headless: true, args: gpuArgs() });
const page = await browser.newPage({ viewport: { width: 640, height: 360 } });
page.on('console', (m) => ['error', 'log'].includes(m.type()) && console.log(m.type(), m.text().slice(0, 1200)));
page.on('pageerror', (e) => console.log(String(e)));
await page.goto(`http://localhost:5231/?${query}`);
await page.waitForFunction(() => document.body.dataset.ready || document.body.dataset.error, null, { timeout: 45000 }).catch(() => console.log('timeout'));
console.log(JSON.stringify(await page.evaluate(code), null, 1));
await browser.close();
free();
