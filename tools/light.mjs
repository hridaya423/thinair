import { readFileSync, writeFileSync } from 'node:fs';
import { deflateSync } from 'node:zlib';
import { chromium } from 'playwright-core';
import { gpuArgs, slot } from './gpu.mjs';

const [passes = '2', shares = '3', port = '5231', OUT = 'public/data/light.bin'] = process.argv.slice(2);
let light = passes === '1' ? readFileSync(OUT) : deflateSync(Buffer.alloc(0));

async function part(share) {
  const browser = await chromium.launch({ channel: 'chrome', headless: true, args: [...gpuArgs(), '--disable-gpu-vsync', '--disable-frame-rate-limit'] });
  try {
    const page = await browser.newPage({ viewport: { width: 640, height: 360 } });
    page.setDefaultTimeout(0);
    await page.routeWebSocket(/.*/, () => {});
    await page.route('**/data/light.bin*', (route) => route.fulfill({ body: light }));
    page.on('pageerror', (e) => console.error(e.message));
    page.on('console', (m) => (m.text().startsWith('light ') || m.type() === 'error') && console.log(m.text().slice(0, 900)));
    await page.goto(`http://localhost:${port}/?q=high&silent&bare&mode=alone&s=2150&fixed=0.0167&until=5`);
    await page.waitForFunction(() => document.body.dataset.ready, null, { timeout: 180000 });
    const packed = await page.evaluate(async ([share, shares]) => {
      const { bake } = await import('/tools/light.ts');
      const { game } = window;
      const bytes = await bake(game, game.stage.post.renderer, share, shares);
      return new Promise((resolve) => {
        const reader = new FileReader();
        reader.onload = () => resolve(reader.result.split(',')[1]);
        reader.readAsDataURL(new Blob([bytes]));
      });
    }, [share, Number(shares)]);
    return Buffer.from(packed, 'base64');
  } finally {
    await browser.close();
  }
}

for (let pass = 0; pass < Number(passes); pass++) {
  const free = await slot();
  try {
    const parts = await Promise.all(Array.from({ length: Number(shares) }, (_, i) => part(i)));
    light = deflateSync(Buffer.concat(parts), { level: 9 });
    writeFileSync(OUT, light);
    console.log('pass', pass, (light.length / 1e6).toFixed(2), 'MB');
  } finally {
    free();
  }
}
process.exit(0);
