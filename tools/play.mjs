import { spawn } from 'node:child_process';
import { existsSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { preview } from 'vite';
import { gpuArgs } from './gpu.mjs';

const CHROME = [
  process.env.CHROME,
  join(process.env.PROGRAMFILES ?? '', 'Google/Chrome/Application/chrome.exe'),
  join(process.env['PROGRAMFILES(X86)'] ?? '', 'Microsoft/Edge/Application/msedge.exe'),
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  '/usr/bin/google-chrome',
].find((p) => p && existsSync(p));

if (!existsSync('dist/index.html')) {
  console.error('Run "npm run build" first.');
  process.exit(1);
}
const server = await preview({ preview: { port: 5232, strictPort: false } });
const url = server.resolvedUrls.local[0];
if (!CHROME) console.log(`Open ${url} in Chrome or Edge.`);
else {
  const child = spawn(CHROME, [`--app=${url}`, `--user-data-dir=${join(tmpdir(), 'whiteout-play')}`, '--start-maximized', '--no-first-run', '--autoplay-policy=no-user-gesture-required', ...gpuArgs()], { stdio: 'ignore' });
  child.on('exit', () => process.exit(0));
  console.log(`THIN AIR runs at ${url}. Close the window to stop.`);
}
