import { clamp, lerp, noise1, saturate, smoothstep } from '../core/math';
import { ramp } from './graph';
import { shot, type Playback } from './playback';
import type { AudioFrame } from './sound';

export function powder(p: Playback, now: number, side: number, amount: number) {
  if (now < p.powderAt) return;
  p.powderAt = now + 0.58;
  const force = saturate(amount);
  const puff = p.voices.play(p.samples.take('pow'), p.mixer.loose, 0, -side * 0.41, 0.62 * (0.4 + 0.6 * p.slow), now, 0, 0.8);
  if (puff) {
    puff.gain.gain.setValueAtTime(0, now);
    puff.gain.gain.linearRampToValueAtTime(0.46 + 0.29 * force, now + 0.073);
    puff.gain.gain.linearRampToValueAtTime(0, now + 0.48);
    puff.source.stop(now + 0.48);
  }
  shot(p, 'crash_snow', 0.18 + 0.095 * force, side * 0.36, 0.88, p.mixer.loose, 0.11, 0.55, 0.81);
}

export function surfaces(p: Playback, f: AudioFrame, step: number, leaving: number) {
  const now = p.ctx.currentTime;
  const ride = p.mode === 'ride';
  const snow = f.mode === 'snow';
  const rate = 0.4 + 0.6 * p.slow;
  const v = saturate(f.speed / 56);
  const move = saturate(f.speed / 9);
  const steer = clamp(f.steer, -1, 1);
  const skid = smoothstep(0.14, 0.78, Math.abs(f.slip));
  const edge = smoothstep(0.1, 1.05, Math.abs(steer)) * (1 - skid);
  const hard = smoothstep(0.14, 0.64, f.hard);
  const ice = smoothstep(0.8, 1, f.hard);
  const weight = 0.79 + 0.19 * clamp(f.load, -1, 2.25);
  const contact = ride && snow ? weight * move * (0.76 + 0.89 * v) * (1 - p.ghostLevel * 0.22) * (0.21 + 0.79 * leaving) : 0;
  const l = p.loops;
  const tear = ride && snow ? f.tear || 0 : 0;
  if (tear !== p.tearing) {
    p.tearing = tear;
    ramp(p.mixer.crust.gain, tear ? 1 : 0, now, 0.004);
    if (tear) {
      l.split.pan.pan.setValueAtTime(tear * 0.82, now);
      l.split.pan.pan.linearRampToValueAtTime(tear * 0.43, now + 0.23);
      l.split.set(now, 0.64 + v, 2900 + 1350 * v, 1.08 + 0.32 * v);
      shot(p, 'splinter', 1.13, tear * 0.76, 1.56, p.mixer.crust, 0, 0.35, 0.74);
    }
  }
  const bite = smoothstep(0.014, 0.245, now - p.groundedSince);
  const start = 0.71 + 0.29 * smoothstep(0.54, 0.76, now - p.rideAt);
  const scored = contact * start * (1 - ice) * (0.16 + 0.84 * bite);
  const piste = smoothstep(0.15, 0.43, f.hard);
  const glide = scored * (1 - 0.53 * edge - 0.58 * skid);
  const grain = noise1(f.s * 0.34, 73);
  const ripple = noise1(f.s * 0.72 + now, 123);
  const chatter = Math.max(0.15, 0.82 + (0.13 + 0.47 * hard) * grain + (0.22 + 0.2 * edge) * ripple);
  const cut = 1010 + v * (850 + 820 * hard) + 1260 * edge + 540 * ripple;
  if (scored * hard > 0.56 && bite > 0.96 && now >= p.skipAt) {
    const strength = saturate(edge + 0.42 * skid + 0.38 * p.suspension);
    const side = steer || (grain > 0 ? 0.57 : -0.57);
    shot(p, 'grains', 0.095 + 0.2 * strength, side * 0.58, 0.65 + 0.35 * v, p.mixer.gate, 0, 0.084 + 0.081 * strength, 0.82);
    p.skipAt = now + 0.135 + (0.48 - 0.28 * strength) * Math.random();
  }
  const rubbing = ride && f.mode === 'wall';
  const friction = rubbing ? (0.64 + 0.43 * v) * (1 + 0.25 * grain) : 0;
  if (hard < 0.42 && scored > 0.47 && p.suspension > 0.83 && edge + skid > 0.3) {
    powder(p, now, steer, p.suspension);
  }
  l.track.set(now, piste * glide * (0.33 + 0.29 * hard) * chatter * (1 + 0.41 * smoothstep(0.43, 0.18, now - p.groundedSince)) + 0.11 * friction, cut, f.speed);
  const loose = scored * (1 - hard) * (1 + 0.12 * ripple);
  const turn = saturate(edge + skid + 0.22 * p.suspension);
  l.powder.set(now, loose * (1 - turn * 0.68) * lerp(0.73, 0.94, piste), 900 + 1590 * v, f.speed);
  l.plume.set(now, loose * turn * 1.04, 1260 + 2140 * v, f.speed);
  l.ice.set(now, contact * ice * (0.46 + 0.07 * skid), 2300 + 2380 * v, f.speed);
  const grip = contact * ice * (0.27 + edge + skid);
  const load = saturate(grip);
  const drift = clamp(steer - f.slip, -1, 1);
  if (grip > 0.15 && now >= p.gripAt) {
    const dig = Math.random();
    const duration = 0.084 + 0.093 * dig + 0.05 * edge;
    p.gripUntil = now + duration;
    p.gripAt = p.gripUntil + 0.042 + Math.random() ** 2 * (0.62 - 0.38 * load);
    shot(p, 'grip', (0.105 + 0.24 * load) * (0.55 + 0.72 * dig), drift * 0.51, 0.78 + 0.25 * v + Math.random() * 0.2, p.mixer.gate, 0, duration, 0.89);
  }
  const engaged = smoothstep(-0.042, 0.055, p.gripUntil - now);
  l.steel.set(now, contact * ice * (0.12 + 0.41 * load) * (0.39 + 0.61 * engaged), 2200 + 3700 * v, f.speed);
  l.steel.pan.pan.setTargetAtTime(drift * 0.43, now, 0.025);
  if (!p.edgeSet && grip > 0.76 && bite > 0.9) {
    shot(p, 'blade', 0.32, -Math.sign(f.slip || steer) * 0.45, 0.96 + v * 0.24, p.mixer.gate, 0, 0.15);
    p.edgeSet = true;
  } else if (grip < 0.5) p.edgeSet = false;
  l.edge.set(now, piste * scored * (edge * 0.75 + skid * 0.58) * bite * chatter + friction * 0.17, rubbing ? 2040 : cut + 1100 * hard, f.speed);
  const carve = contact * ice * (0.04 + 0.09 * load) * (0.32 + 0.68 * engaged);
  l.skid.set(now, carve + piste * scored * skid * (0.85 + 0.26 * grain) + glide * hard * 0.055 + friction * 0.38, rubbing ? 1900 : cut + 1050 * skid + ice * 1250, rate * (0.63 + 0.28 * v + ice * (0.1 + 0.13 * edge)));
  l.edge.pan.pan.setTargetAtTime(rubbing ? p.turn : steer * 0.48, now, 0.035);
  l.skid.pan.pan.setTargetAtTime(rubbing ? p.turn : clamp(-f.slip, -1, 1) * 0.55, now, 0.04);
  l.cable.set(now, f.mode === 'cable' ? 0.79 + v : 0, 3900 + 3000 * v, rate * (0.73 + 0.62 * v));
  if (rubbing) {
    if (!p.wallStep) p.wallStep = 4 + Math.random() * 12;
    p.wallStep -= f.speed * p.slow * step;
    if (p.wallStep <= 0) {
      shot(p, 'notch', 0.26 + 0.35 * v, p.turn, 0.79 + 0.25 * v, p.mixer.gate, 0, 0.28);
      p.wallStep = 4 + 18 * Math.random();
    }
  } else p.wallStep = 0;
  const rough = rubbing ? noise1(now * 2.57, 31) : 0;
  l.wood.set(now, friction * (0.26 - 0.085 * rough), 395, rate * (0.77 + 0.28 * v));
  l.plank.set(now, friction * (0.73 + 0.22 * rough), 1150 + 940 * v, rate * (0.83 + 0.35 * v + 0.04 * rough));
  l.plank.pan.pan.setTargetAtTime(p.turn, now, 0.04);
  l.wood.pan.pan.setTargetAtTime(p.turn, now, 0.05);
}
