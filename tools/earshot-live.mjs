import { migrateTrace } from './earshot-events.mjs';
import { chromium } from 'playwright-core';
import { readFileSync, writeFileSync } from 'node:fs';
const dir = process.argv[2] || '.cache/audio/v2';
const trace = migrateTrace(JSON.parse(readFileSync(dir + '/race.json')));
const browser = await chromium.launch({ channel: 'chrome', headless: true, args: ['--mute-audio', '--autoplay-policy=no-user-gesture-required'] });
try {
  const page = await browser.newPage();
  const cdp = await page.context().newCDPSession(page);
  let contextId;
  const load = [];
  cdp.on('WebAudio.contextCreated', ({ context }) => { contextId = context.contextId; });
  await cdp.send('WebAudio.enable');
  await page.goto('http://localhost:5231/audio/music/music.json');
  const timer = setInterval(async () => {
    if (!contextId) return;
    const info = await cdp.send('WebAudio.getRealtimeData', { contextId }).catch(() => null);
    if (info?.realtimeData.currentTime > 1) load.push(info.realtimeData.renderCapacity);
  }, 100);
  timer.unref();
  const result = await page.evaluate(async frames => {
    const { Sound } = await import('/src/audio/sound.ts');
    const { mulberry } = await import('/src/core/math.ts');
    Math.random = mulberry(31);
    const ctx = new AudioContext({ latencyHint: 'interactive' });
    const sound = await Sound.load('/', ctx);
    const out = ctx.createMediaStreamDestination();
    sound.playback.mixer.muter.disconnect();
    sound.playback.mixer.muter.connect(out);
    const rec = new MediaRecorder(out.stream, { mimeType: 'audio/webm;codecs=opus', audioBitsPerSecond: 192000 });
    const chunks = [];
    rec.ondataavailable = e => chunks.push(e.data);
    const done = new Promise(r => rec.onstop = r);
    await ctx.resume();
    rec.start();
    sound.reset();
    for (const [bus, gain] of Object.entries({ master: 0.8, effects: 0.9, music: 0.8 })) sound.volume(bus, gain);
    const times = [];
    const start = performance.now();
    for (let i = 0; i < frames.length; i++) {
      const a = frames[i];
      const now = performance.now();
      for (const cue of a.events) {
        sound.cue(cue);
        if (cue.type === 'count' && !cue.n) sound.phase('ride');
      }
      sound.frame(a, 1 / 60);
      if (a.ghost) sound.ghost(a.ghost[0], a.ghost[1], a.ghost[2], a.ghost[3], a.ghost.at(-1));
      times.push(performance.now() - now);
      await new Promise(r => setTimeout(r, Math.max(1, start + (i + 1) * 1000 / 60 - performance.now())));
    }
    sound.reset();
    await new Promise(r => setTimeout(r, 500));
    rec.stop();
    await done;
    await ctx.close();
    const bytes = new Uint8Array(await new Blob(chunks).arrayBuffer());
    let str = '';
    for (let i = 0; i < bytes.length; i += 32768) str += String.fromCharCode(...bytes.subarray(i, i + 32768));
    times.sort((a, b) => a - b);
    return { audio: btoa(str), mean: times.reduce((a, b) => a + b, 0) / times.length, p95: times[Math.floor(times.length * 0.95)], max: times.at(-1) };
  }, trace.slice(0, 1620));
  clearInterval(timer);
  writeFileSync(dir + '/load.json', JSON.stringify(load));
  load.sort((a, b) => a - b);
  console.log('capacity median, p95', load[Math.floor(load.length * 0.5)], load[Math.floor(load.length * 0.95)]);
  writeFileSync(dir + '/live.webm', Buffer.from(result.audio, 'base64'));
  console.log('frame + rival + events, ms', result.mean, 'p95', result.p95, 'max', result.max);
} finally {
  await browser.close();
}
