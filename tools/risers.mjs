import { chromium } from 'playwright-core';
import { gpuArgs, settled, slot } from './gpu.mjs';

const extra = process.argv[2] ?? '';
await settled();
const free = await slot();
const browser = await chromium.launch({ channel: 'chrome', headless: true, args: gpuArgs() });
const page = await browser.newPage({ viewport: { width: 1280, height: 720 } });
await page.routeWebSocket(/.*/, () => {});
page.on('pageerror', (e) => console.log(String(e).slice(0, 300)));
await page.goto(`http://localhost:${process.env.PORT ?? 5231}/?bot=0.5&s=1868&v=8&silent&fixed=0.0167&until=100000&q=low${extra}`);
await page.waitForFunction(() => window.game?.ride.time > 0.1, null, { timeout: 60000 });
await page.evaluate(() => {
  const out = (window.intrusion = { frames: 0, seen: 0, worst: 1e9, at: null, s: 0, fov: 0, bad: 0 });
  const tick = () => {
    requestAnimationFrame(tick);
    const { show: { avatar }, stage: { camera }, flight, ride } = window.game;
    const { risers } = avatar;
    out.frames++;
    out.s = ride.s;
    out.fov = Math.max(out.fov, camera.fov);
    let seen = false;
    let inner = false;
    risers.group.updateMatrixWorld(true);
    const load = avatar.wing.load.value;
    for (let i = 0; i < 2; i++) {
      const low = risers.low[i].value;
      const front = risers.front[i].value;
      for (let rear = 0; rear < 2; rear++) {
        for (let k = 0; k <= 1.001; k += 0.05) {
          const top = front.clone();
          top.y -= rear * 0.006 + 0.013;
          top.z += rear * 0.055;
          const p = low.clone().lerp(top, k);
          const sag = rear * 0.022 + 0.006 + Math.max(0, Math.min(1, 1.15 - load)) * 0.05;
          p.y -= sag * Math.sin(k * Math.PI) * 0.5;
          p.z += sag * Math.sin(k * Math.PI);
          p.applyMatrix4(risers.group.matrixWorld).applyMatrix4(camera.matrixWorldInverse);
          if (p.z > -0.05) continue;
          const half = Math.tan((camera.fov * Math.PI) / 360) * -p.z;
          const x = (Math.abs(p.x) - 0.011) / (half * camera.aspect);
          if (Math.abs(p.y) > half || x > 1) continue;
          seen = true;
          if (x < 0.7) inner = true;
          if (x < out.worst) {
            out.worst = x;
            out.at = { p: p.toArray().map((v) => +v.toFixed(2)), front: front.toArray().map((v) => +v.toFixed(2)), eye: risers.eye.toArray().map((v) => +v.toFixed(2)), off: risers.eye.clone().applyMatrix4(avatar.risers.group.parent.matrixWorld).sub(camera.position).toArray().map((v) => +v.toFixed(2)), across: new camera.position.constructor(1, 0, 0).applyQuaternion(risers.group.getWorldQuaternion(camera.quaternion.clone())).applyQuaternion(camera.quaternion.clone().invert()).toArray().map((v) => +v.toFixed(2)), shown: avatar.group.visible, s: Math.round(ride.s), mode: flight.mode, side: i ? 'R' : 'L', k: +k.toFixed(2), ndcY: +(p.y / half).toFixed(2) };
          }
        }
      }
    }
    if (seen) out.seen++;
    if (inner) out.bad++;
  };
  requestAnimationFrame(tick);
});
const limit = Date.now() + Number(process.env.MS ?? 170000);
while (Date.now() < limit) {
  await page.waitForTimeout(3000);
  if ((await page.evaluate(() => window.intrusion.s)) > Number(process.env.END ?? 4515)) break;
}
const r = await page.evaluate(() => window.intrusion);
console.log(JSON.stringify(r));
console.log(r.worst >= 0.7 ? 'PASS: risers stay outside the central 70% of the width' : `FAIL: worst |x| ${r.worst.toFixed(2)} < 0.70`);
await browser.close();
free();
