// Serves the review page and drives it in a headless Chrome.
import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { extname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';

export const ROOT = resolve(fileURLToPath(new URL('../..', import.meta.url)));
const MOUNTS = {
  '/view/': 'pipeline/trees/view', '/three/': 'node_modules/three',
  '/models/': 'public/models', '/textures/': 'public/textures',
};
const TYPES = { '.js': 'text/javascript', '.html': 'text/html', '.json': 'application/json', '.webp': 'image/webp' };

export async function openViewer(models = MOUNTS['/models/']) {
  const mounts = { ...MOUNTS, '/models/': models };
  const server = createServer(async (request, response) => {
    const path = new URL(request.url, 'http://x').pathname;
    const prefix = Object.keys(mounts).find((p) => path.startsWith(p));
    try {
      if (!prefix) throw new Error('not mounted');
      const body = await readFile(resolve(ROOT, mounts[prefix], `./${path.slice(prefix.length)}`));
      response.writeHead(200, { 'content-type': TYPES[extname(path)] ?? 'application/octet-stream' });
      response.end(body);
    } catch {
      response.writeHead(404).end();
    }
  });
  await new Promise((done) => server.listen(0, '127.0.0.1', done));
  const browser = await chromium.launch({ channel: 'chrome', args: ['--ignore-gpu-blocklist', '--use-angle=d3d11'] });
  const page = await browser.newPage();
  page.on('console', (m) => m.type() !== 'debug' && console.log('page:', m.text()));
  page.on('pageerror', (e) => console.log('page error:', e.message));
  await page.goto(`http://127.0.0.1:${server.address().port}/view/index.html`);
  await page.waitForFunction('window.ready === true', null, { timeout: 60000 });
  return { page, close: async () => { await browser.close(); server.close(); } };
}
