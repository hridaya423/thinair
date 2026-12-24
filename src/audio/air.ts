import { clamp, lerp, noise1, saturate, smoothstep } from '../core/math';
import { ramp } from './graph';
import { openHole, shot, type Playback } from './playback';
import type { AudioFrame } from './sound';

export function avalanche(p: Playback, now: number, fear: number, s: number) {
  const l = p.loops;
  const riding = p.mode === 'ride';
  const swell = riding && p.released ? noise1(now * 0.64, 291) : 0;
  const pursuit = riding ? smoothstep(3520, 3650, s) * smoothstep(4030, 3800, s) : 0;
  const rush = smoothstep(0.12, 0.94, fear);
  const buried = riding && p.released && now - p.impactAt < 2;
  const mass = buried ? Math.max(fear, 0.7) : fear;
  const cutoff = 320 + 7400 * rush ** 2;
  const reply = riding && p.released ? smoothstep(1.04, 1.24, now - p.fractureAt) * smoothstep(1.78, 1.46, now - p.fractureAt) : 0;
  const rumble = riding ? (1.74 + 0.56 * swell + 0.49 * pursuit) * (1 - 0.23 * smoothstep(3800, 3950, s)) : 2.4;
  const slide = (0.89 * rush * (1 - 0.43 * p.lee) + pursuit * (0.46 + 0.32 * swell)) * (1 - 0.53 * reply);
  l.quake.set(now, rumble * Math.sqrt(mass) * (1 - 0.35 * reply), 72 + 88 * mass + 35 * pursuit, 0.62 + 0.14 * fear);
  l.slideL.set(now, slide, cutoff, 0.75 + 0.49 * fear);
  l.slideR.set(now, slide, cutoff, 0.78 + 0.51 * fear);
  if (!fear || p.mode !== 'ride') return;
  if (!p.released) {
    p.released = true;
    p.fractureAt = now;
    p.held = false;
    ramp(p.mixer.birds.gain, 0, now, 0.012);
    openHole(p, 0.004);
    shot(p, 'punch', 1.66, 0, 0.51, p.mixer.body);
    shot(p, 'break', 1.38, 0, 0.89, p.mixer.loud);
    shot(p, 'splinter', 1.02, -0.88, 0.9, p.mixer.loud, 0.04);
    shot(p, 'splinter', 0.96, 0.94, 1.07, p.mixer.loud, 0.12);
    shot(p, 'fracture', 0.71, 0.06, 1, p.mixer.fx);
    shot(p, 'approach', 0.63, -0.31, 1, p.mixer.fx, 0.29);
    shot(p, 'torrent', 1.23, 0.24, 1, p.mixer.fx, 1.78);
    p.debrisAt = now + 2.29;
  }
  if (fear < 0.33 || now < p.debrisAt || now < p.caughtUntil) return;
  p.debrisAt = now + (2.34 - 1.31 * rush) * (0.78 + Math.random());
  const pan = (Math.random() < 0.5 ? -1 : 1) * (0.45 + 0.49 * Math.random());
  shot(p, 'pow', (0.65 + 0.48 * pursuit) * fear, pan, 0.52 + Math.random() * 0.2, p.mixer.fx, 0, 0.64);
  if (s > 3810 || Math.random() < 0.4) shot(p, 'break', 0.71 * fear, pan, 0.74 + Math.random() * 0.4, p.mixer.fx, 0.065);
}

export function shelter(p: Playback, f: AudioFrame, now: number, fear: number, burn: number) {
  const ride = p.mode === 'ride';
  const air = f.mode === 'air';
  if (ride && now > p.lullAt + p.lullLength) {
    p.lullAt = now + 1.67 + 0.98 * noise1(f.s * 0.053 + now, 61);
    p.lullLength = 0.71 + 0.29 * noise1(now * 1.7, 71);
  }
  const t = now - p.lullAt;
  const lull = smoothstep(0, 0.17, t) * smoothstep(p.lullLength, p.lullLength - 0.23, t);
  const bridge = smoothstep(3232, 3250, f.s) * smoothstep(3312, 3278, f.s);
  const street = smoothstep(2630, 2670, f.s) * smoothstep(2770, 2730, f.s);
  const forest = smoothstep(3790, 3910, f.s) * smoothstep(4290, 4190, f.s);
  const unload = smoothstep(0.17, 0.47, fear) * smoothstep(0.6, -0.62, f.load);
  p.lee = ride && air && !f.tube ? Math.max(bridge, street, 0.78 * forest, 0.8 * lull, 0.91 * unload) * (1 - 0.75 * burn) : 0;
  return forest;
}

export function wind(p: Playback, f: AudioFrame, step: number, yawRate: number, forest: number, leaving: number, burn: number, fill: number) {
  const now = p.ctx.currentTime;
  const ride = p.mode === 'ride';
  const air = f.mode === 'air';
  const snow = f.mode === 'snow';
  const l = p.loops;
  const draft = ride ? saturate(f.draft) : 0;
  const rate = 0.4 + 0.6 * p.slow;
  const v = saturate(f.speed / 56);
  const move = saturate(f.speed / 9);
  const steer = clamp(f.steer, -1, 1);
  const skid = smoothstep(0.14, 0.78, Math.abs(f.slip));
  const edge = smoothstep(0.1, 1.05, Math.abs(steer)) * (1 - skid);
  const near = saturate(1 - f.gap / 9);
  if (f.mode !== 'crash') p.windSpeed = v;
  const wind = f.mode === 'crash' ? Math.max(0.36, p.windSpeed * 0.86) : v;
  const fast = smoothstep(0.42, 1, wind);
  const opened = air && p.airFrom ? smoothstep(0, 0.46, now - p.airFrom) : 1;
  const pan = clamp(p.across * 0.56 + steer * 0.2 + yawRate * 0.15, -0.6, 0.6);
  const surface = air ? 0.71 + 0.29 * opened : snow ? 0.53 - 0.11 * edge - 0.09 * skid : 0.75;
  p.speedMean = lerp(p.speedMean, wind, step * 1.8);
  const easing = smoothstep(0.014, 0.094, p.speedMean - wind);
  const crest = air ? smoothstep(18, 2, p.descent) : 0;
  const shadow = ride ? saturate(0.52 * easing + 0.28 * crest + 0.22 * forest + near * 0.4 + 0.54 * p.lee) : 0;
  const pressure = ride ? (0.2 + 0.65 * wind + 1.05 * wind * wind + 0.78 * burn) * (0.67 + 0.33 * fill)
    * surface * (1 - 0.4 * draft) * (0.54 + 0.46 * leaving) : p.mode === 'gate' ? 0.19 : 0.055;
  const buffet = 0.5 + 0.5 * noise1(f.s * 0.155 + now * 0.37, 17);
  const gust = pressure * (1 - 0.34 * p.ghostLevel) * (1 + 0.23 * noise1(now * 1.46, 11) + 0.15 * noise1(f.s * 0.063, 57));
  const exposed = air && ride && !f.tube;
  const flow = gust * (1 - 0.67 * shadow) * (1 - 0.56 * forest);
  const shore = exposed ? smoothstep(4200, 4360, f.s) * smoothstep(4505, 4470, f.s) : 0;
  const steady = exposed ? 0.71 - 0.17 * p.lee + 0.13 * burn : 1;
  const exposure = (air ? 1 : 0.65) * (1 - 0.52 * shadow);
  l.stream.set(now, flow * (0.86 * steady + 0.15 * fast) + 0.56 * shore, (1750 + 7100 * wind * wind + 1300 * burn + 3100 * shore) * exposure, wind * 56);
  const mic = exposed ? 0.11 + wind * (0.16 + 1.48 * buffet ** 2) : 0.18 + wind * (0.34 + 0.75 * buffet);
  l.helmet.set(now, gust * (1 - 0.59 * shadow) * (mic + 0.17 * near + 0.21 * Math.abs(yawRate)) * (1 - 0.47 * forest), 430 + 1020 * wind * buffet, 0.95);
  l.stream.pan.pan.setTargetAtTime(pan * (1 - shore), now, 0.04);
  l.cloth.set(now, air && ride ? 0.016 + 0.083 * v + 0.14 * Math.abs(steer) + 0.19 * p.lee + 0.073 * burn : 0, 4400, rate * (0.74 + 0.51 * v));
  l.lines.set(now, ride ? (air ? 0.09 + 0.22 * fast + 0.13 * saturate(f.load) : 0) + 0.26 * burn : 0, 4100, 1);
  if (air && ride && f.load < -0.42 && !p.slack && now > p.wingAt && !p.held) {
    p.slack = true;
    p.wingAt = now + 1.38;
    shot(p, 'luff', 0.46, pan, 1, p.mixer.fx, 0, 0.67);
  } else if (!air || f.load > 0.12) p.slack = false;
  if (ride && !p.held && (air || snow) && leaving === 1 && now > p.wingAt && now >= p.gearAt && now > p.passUntil && move > 0.7) {
    const bank = Math.sign(steer);
    if (Math.abs(steer) > 0.51 && p.bankSide !== bank) {
      p.bankSide = bank;
      p.gearAt = now + 1.7 + 2.3 * Math.random();
      const level = (0.3 + 0.33 * shadow) * smoothstep(0, 0.85, now - p.passUntil);
      shot(p, air ? 'harness' : 'sleeve', level, -0.37 * bank, 1, p.mixer.far, 0, 0.47);
    } else if (now - p.lastBreath > 8 && shadow > 0.48 && now > p.nextBreath) {
      p.lastBreath = now;
      p.gearAt = now + 0.84;
      shot(p, 'exhale', 0.33, 0.05, 0.91, p.mixer.fx, 0, 0.59);
    }
  }
}
