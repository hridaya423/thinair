import { chromium } from 'playwright-core';
import { mkdirSync, writeFileSync } from 'node:fs';
import { gpuArgs, slot } from './gpu.mjs';

const dir = process.argv[2] || '.cache/audio/v4';
mkdirSync(dir, { recursive: true });
const free = await slot();
const browser = await chromium.launch({ channel: 'chrome', headless: true, args: [...gpuArgs(), '--mute-audio', '--autoplay-policy=no-user-gesture-required'] });
try {
  const page = await browser.newPage({ viewport: { width: 960, height: 600 } });
  await page.routeWebSocket(/.*/, () => {});
  page.on('pageerror', e => console.error(e.message.slice(0, 150)));
  await page.goto('http://localhost:5231/?q=low&title');
  await page.waitForFunction(() => window.game && performance.getEntriesByName('ready').length, null, { timeout: 55000 });
  await page.evaluate(() => {
    const sound = game.stage.sound;
    const ctx = sound.playback.ctx;
    const out = ctx.createMediaStreamDestination();
    sound.playback.mixer.muter.connect(out);
    const recorder = new MediaRecorder(out.stream, { mimeType: 'audio/webm;codecs=opus', audioBitsPerSecond: 192000 });
    const events = [], chunks = [], frames = [];
    const start = ctx.currentTime;
    const frame = sound.frame.bind(sound), cue = sound.cue.bind(sound);
    sound.cue = c => {
      events.push(c);
      cue(c);
    };
    sound.frame = (f, dt) => {
      frames.push({ ...f, field: undefined, t: ctx.currentTime - start, events: events.splice(0) });
      frame(f, dt);
    };
    recorder.ondataavailable = e => chunks.push(e.data);
    window.finishAudio = async () => {
      const done = new Promise(r => recorder.onstop = r);
      recorder.stop();
      await done;
      const bytes = new Uint8Array(await new Blob(chunks).arrayBuffer());
      let str = '';
      for (let i = 0; i < bytes.length; i += 32768) str += String.fromCharCode(...bytes.subarray(i, i + 32768));
      return { frames, audio: btoa(str) };
    };
    recorder.start();
  });
  await page.waitForTimeout(3500);
  await page.keyboard.press('Enter');
  await page.waitForTimeout(1800);
  await page.keyboard.down('Space');
  await page.waitForFunction(() => game.phase === 'ride', null, { timeout: 8000 });
  await page.keyboard.up('Space');
  const held = new Set();
  let spent = -2;
  const end = Date.now() + 18000;
  while (Date.now() < end) {
    const [t, ready] = await page.evaluate(() => [game.ride.time, !document.querySelector('.boost').hidden]);
    if (t > 11) break;
    const keys = [t % 4 < 2.4 && 'KeyW', t % 9 < 0.35 && 'KeyA', t % 9 > 4.3 && t % 9 < 4.7 && 'KeyD'].filter(Boolean);
    if (ready && t > spent + 1) {
      await page.keyboard.press('ShiftLeft');
      spent = t;
    }
    for (const k of held) if (!keys.includes(k)) { await page.keyboard.up(k); held.delete(k); }
    for (const k of keys) if (!held.has(k)) { await page.keyboard.down(k); held.add(k); }
    await page.waitForTimeout(13);
  }
  console.log(await page.evaluate(() => [game.phase, game.paused, game.ride.time, document.body.innerText.slice(0, 140)]));
  const { frames, audio } = await page.evaluate(() => window.finishAudio());
  writeFileSync(dir + '/opening.webm', Buffer.from(audio, 'base64'));
  writeFileSync(dir + '/opening.json', JSON.stringify(frames));
  console.log(frames.length, 'frames', frames.at(-1).t, 's');
} finally {
  await browser.close();
  free();
}

