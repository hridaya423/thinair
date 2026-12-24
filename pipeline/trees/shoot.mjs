// node shoot.mjs <jobs.json> <out_dir>: render review stills from trees.glb.
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { openViewer } from './browser.mjs';

const [jobsFile, out] = process.argv.slice(2);
const jobs = JSON.parse(await readFile(jobsFile, 'utf8'));
await mkdir(out, { recursive: true });
const { page, close } = await openViewer();
for (const job of jobs) {
  const url = await page.evaluate((j) => window.render(j), job);
  await writeFile(join(out, `${job.name}.png`), Buffer.from(url.split(',')[1], 'base64'));
}
await close();
console.log(`${jobs.length} stills`);
