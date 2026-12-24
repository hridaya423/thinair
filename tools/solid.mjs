import { chromium } from 'playwright-core';
import { writeFileSync } from 'node:fs';

const browser = await chromium.launch({ channel: 'chrome', headless: true, args: ['--disable-gpu'] });
try {
  const page = await browser.newPage({ viewport: { width: 384, height: 216 } });
  if (process.argv.includes('--bake')) {
    const { gzipSync } = await import('node:zlib');
    await page.route('**/data/contacts.bin*', route => route.fulfill({body:gzipSync(Buffer.alloc(12))}));
  }
  await page.routeWebSocket(/.*/, () => {});
  await page.route('**/src/world/props.ts*', async route => {
    const response = await route.fetch();
    await route.fulfill({ response, body: (await response.text()).replace('const scatters =', 'const scatters = window.scatters =') });
  });
  await page.route('**/src/world/course/index.ts*', async route => {
    const response = await route.fetch();
    await route.fulfill({ response, body: (await response.text()).replace('const plan =', 'const plan = window.plan =') });
  });
  page.on('pageerror', e => console.error(e.message));
  page.on('console', m => m.text().startsWith('solid ') && console.log(m.text()));
  await page.route('**/src/main.ts*', route => route.fulfill({ contentType:'text/javascript', body:'' }));
  await page.goto('http://localhost:5231/');
  await page.evaluate(async () => {
    const { World, assetLoader } = await import('/src/world/world.ts');
    const { Course } = await import('/src/game/course.ts');
    const { TIERS } = await import('/src/engine/quality.ts');
    const tier = { ...TIERS.low, rich:true, treeDensity:1 };
    const world = await World.build(assetLoader('/', tier), new Proxy({ coordinateSystem: 2001, xr: {}, backend: { device: { queue: { copyExternalImageToTexture() {} } }, get: () => ({}), generateMipmaps() {} } }, { get: (own, key) => own[key] ?? (() => null) }), tier);
    window.game = { stage:{world}, course: new Course(world.meta.line) };
  });
  const result = await page.evaluate(async flags => (await import('/tools/solid.scene.ts')).survey(window.game, flags), process.argv.slice(2));
  if (result.bake) writeFileSync('public/data/contacts.bin', Buffer.from(result.bake, 'base64'));
  for (const issue of result.issues) console.log(issue);
  if (result.issues.length) process.exitCode = 1;
} finally {
  await browser.close();
}
