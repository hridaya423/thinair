import { migrateTrace } from './earshot-events.mjs';
import { contact } from './earshot-contact.mjs';
import { reel } from './earshot-reel.mjs';
import { createHash } from 'node:crypto';
import { execFileSync } from 'node:child_process';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { chromium } from 'playwright-core';

const flags = process.argv.slice(2);
const trace = flags.find(f => f.startsWith('--trace='));
const ride = JSON.parse(trace ? readFileSync(trace.slice(8)) : execFileSync('bun', ['tools/earshot-run.ts', ...flags], { maxBuffer: 16 << 20 }));
if (trace) migrateTrace(ride);
const frames = flags.includes('--contact') ? contact(ride[0]) : ride;
const folder = flags.find(x => !x.startsWith('--')) || '.cache/audio';
mkdirSync(folder, { recursive: true });
const path = folder + '/' + (flags.includes('--contact') ? 'contact' : flags.includes('--reel') ? 'reel' : flags.includes('--test') ? 'cues' : flags.includes('--long') ? 'long' : 'race');
const browser = await chromium.launch({ channel: 'chrome', headless: true, args: ['--disable-gpu'] });
try {
  const page = await browser.newPage();
  page.on('pageerror', e => console.error(e));
  page.on('response', r => { if (r.status() >= 400) console.error(r.status(), r.url()); });
  const song = flags.find(f => f.startsWith('--song='));
  if (song) await page.route('**/audio/music/alpenglow.ogg', route => route.fulfill({ path: song.slice(7), contentType: 'audio/ogg' }));
  await page.goto('http://localhost:5231/audio/music/music.json');
  const data = [];
  await page.route('**/__earshot', route => {
    data.push(route.request().postDataBuffer());
    return route.fulfill({ status: 204 });
  });
  const result = await page.evaluate(async ({ frames, flags, reel }) => {
    const { Sound } = await import('/src/audio/sound.ts');
    const { mulberry } = await import('/src/core/math.ts');
    Math.random = mulberry(31);
    const solo = flags.includes('--reel');
    const test = solo || flags.includes('--test');
    const tests = solo ? reel : [
      { type: 'count', n: 3 }, { type: 'count', n: 0 }, { type: 'launch', grade: 'perfect' },
      { type: 'near', label: 'flex', gap: 1.5, side: -1 }, { type: 'near', label: 'flex', gap: 0.1, side: 1 },
      { type: 'clip', vx: 36, vz: 0 }, { type: 'call', light: 1 }, { type: 'full' },
      { type: 'pass', bib: 1, x: 2, y: 0, z: 1 }, { type: 'lost', bib: 1, x: -2, y: 0, z: 1 }, { type: 'caught' },
    ];
    const stride = solo ? 144 : 90;
    const n = test ? tests.length * stride : frames.length;
    const ctx = new OfflineAudioContext(2, n * 800, 48000);
    const sound = await Sound.load('/', ctx);
    if (flags.includes('--hold-room')) {
      const space = sound.playback.mixer.space;
      const enter = space.enter.bind(space);
      space.enter = (s, tube) => enter(Math.min(s, 4329), tube);
    }
    const log = [];
    const changes = [];
    if (flags.includes('--score')) {
      const music = sound.playback.music;
      const play = music.play.bind(music);
      music.play = (part, at, fade) => {
        play(part, at, fade);
        changes.push({ part, request: ctx.currentTime, at, fade: fade ?? 0.018, alternate: music.alternate });
      };
    }
    const timings = [];
    const missed = [];
    for (const [name, loop] of Object.entries(sound.playback.loops)) {
      if (loop.duration < 15) missed.push(name);
    }
    if (missed.length) throw Error('Missing beds ' + missed.join(', '));
    const volumes = flags.includes('--max') ? {} : { master: 0.8, music: 0.8, effects: 0.9 };
    for (const [name, v] of Object.entries(volumes)) sound.volume(name, v);
    if (flags.includes('--fx')) sound.volume('music', 0);
    if (flags.includes('--music')) sound.volume('effects', 0);
    if (flags.includes('--bases')) {
      sound.playback.mixer.fx.disconnect();
      sound.playback.mixer.ambience.disconnect();
      sound.playback.mixer.snowTone.disconnect();
      sound.playback.mixer.snowTone.connect(sound.playback.mixer.buses.effects);
    }
    const tick = i => {
      if (test) {
        const k = i % stride;
        const c = tests[Math.floor(i / stride)];
        if (!k) {
          sound.reset();
          sound.volume('music', c.frame || flags.includes('--fx') ? 0 : volumes.music ?? 1);
        }
        if (solo && k === stride - 20) sound.reset();
        if (solo && k >= 12 && k < stride - 20 && c.frame) {
          if (k === 12) sound.phase('ride');
          const state = c.transition && k >= 61 ? c.transition : c.frame;
          sound.frame({ ...frames[0], x: 0, y: 0, z: 0, yaw: 0, ...state }, 1 / 60);
          if (c.rival) sound.ghost(c.rival === 'snow' ? -2.5 : 2.5, 0, 0, 43, c.rival);
        }
        if (k === 12) {
          log.push({ t: ctx.currentTime, ...c });
          if (c.tap) sound.tap(c.tap);
          else if (c.type) sound.cue(c);
          else if (c.name === 'finish') sound.phase('over');
        }
        return;
      }
      const f = frames[i];
      if (f.silence) {
        if (f.reset) sound.reset();
        return;
      }
      const before = performance.now();
      if (!i || f.reset) sound.reset();
      if (f.finish) sound.phase('over');
      for (const c of f.events) {
        sound.cue(c);
        if (c.type === 'count' && c.n === 0) sound.phase('ride');
      }
      sound.frame(f, 1 / 60);
      if (f.ghost) sound.ghost(f.ghost[0], f.ghost[1], f.ghost[2], f.ghost[3], f.ghost.at(-1));
      timings.push(performance.now() - before);
      log.push({ ...f, t: ctx.currentTime });
    };
    tick(0);
    for (let i = 1; i < n; i++) {
      if (!solo && test && i % 90 !== 0 && i % 90 !== 12) continue;
      ctx.suspend(i / 60).then(() => { tick(i); ctx.resume(); });
    }
    const audio = await ctx.startRendering();
    const x = new Float32Array(audio.length * 2);
    for (let c = 0; c < 2; c++) audio.getChannelData(c).forEach((v, i) => x[2 * i + c] = v);
    for (let i = 0; i < x.byteLength; i += 4194304) {
      await fetch('/__earshot', { method: 'POST', body: x.buffer.slice(i, i + 4194304) });
    }
    timings.sort((a, b) => a - b);
    const avg = timings.reduce((n, v) => n + v, 0) / timings.length;
    return { log, changes, bytes: x.byteLength, avg, p95: timings[Math.floor(timings.length * 0.95)] };
  }, { frames, flags, reel });
  const header = Buffer.alloc(44);
  header.write('RIFF');
  header.writeUInt32LE(36 + result.bytes, 4);
  header.write('WAVEfmt ', 8);
  header.writeUInt32LE(16, 16);
  header.writeUInt16LE(3, 20);
  header.writeUInt16LE(2, 22);
  header.writeUInt32LE(48000, 24);
  header.writeUInt32LE(384000, 28);
  header.writeUInt16LE(8, 32);
  header.writeUInt16LE(32, 34);
  header.write('data', 36);
  header.writeUInt32LE(result.bytes, 40);
  const chunks = [header, ...data];
  if (data.reduce((n, b) => n + b.length, 0) !== result.bytes) throw Error('Incomplete audio');
  if (result.avg) console.log('mean', result.avg, 'p95', result.p95, 'ms');
  if (flags.includes('--score')) writeFileSync(path + '-cuts.json', JSON.stringify(result.changes, null, 2));
  const wav = Buffer.concat(chunks);
  if (flags.includes('--compact')) {
    const digest = createHash('sha256').update(wav).digest('hex');
    console.log('Float WAV', digest);
    execFileSync('ffmpeg', ['-v', 'error', '-y', '-i', '-', '-sample_fmt', 's32', path + '.flac'], { input: wav });
  } else {
    writeFileSync(path + '.wav', wav);
    writeFileSync(path + '.json', JSON.stringify(result.log));
  }
  console.log(path, result.bytes / 384000, 'seconds');
} finally {
  await browser.close();
}
