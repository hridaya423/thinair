import { saturate, smoothstep } from '../core/math';
import type { RideEvent } from '../rider/flight';
import { ramp } from './graph';
import { OPEN_EARS } from './mixer';
import { setGround, shot, type Playback } from './playback';
import { powder } from './surfaces';

function impact(p: Playback, now: number) {
  const power = now - p.impactAt < 5 ? 0.5 : 1;
  p.impactAt = now;
  p.music.close();
  return power;
}

function strike(p: Playback, label: string, power: number, pan: number) {
  switch (label) {
    case 'pole':
      return shot(p, 'pole', power, pan, 0.85);
    case 'rail':
    case 'cable':
    case 'pylon':
      shot(p, 'seat', 0.58 * power, pan, 0.73, p.mixer.fx, 0, 0.3);
      return shot(p, 'cable_catch', 0.87 * power, pan, 0.75, p.mixer.fx, 0.019);
    case 'ice':
      shot(p, 'grip', 0.74 * power, pan, 0.86);
      return shot(p, 'splinter', 0.68 * power, pan, 1.17, p.mixer.fx, 0.024);
    case 'stone':
    case 'rock':
      shot(p, 'break', 0.97 * power, pan, 1.63, p.mixer.fx, 0, 0.22);
      return shot(p, 'tip', 0.78 * power, pan, 0.71);
    case 'net':
      return shot(p, 'load', 1.12 * power, pan, 0.81, p.mixer.fx, 0, 0.41, 0.66);
    case 'tree':
      shot(p, 'branch_brush', power, pan, 0.83, p.mixer.fx, 0.04);
      return shot(p, 'wall_touch', power, pan, 0.72, p.mixer.fx, 0, 0.22);
    case 'wall':
    case 'cabin':
      shot(p, 'notch', 0.68 * power, pan, 0.91, p.mixer.fx, 0.02, 0.27);
      return shot(p, 'timber', 1.14 * power, pan, 0.78);
    default:
      return shot(p, 'crash_snow', 0.94 * power, pan, 0.85, p.mixer.fx, 0, 0.39);
  }
}

function fallBody(p: Playback, power: number, pan: number) {
  const take = p.fall;
  p.fall = (take + 1) % 4;
  const delay = take === 0 ? 0 : take === 1 ? 0.045 : take === 2 ? 0.086 : 0.012;
  const rate = take === 0 ? 0.78 : take === 1 ? 1.08 : take === 2 ? 0.92 : 0.66;
  shot(p, 'slam', power * (take === 2 ? 0.83 : 1.13), pan, rate, p.mixer.fx, delay);
  shot(p, 'punch', power, 0, 0.79 + 0.11 * take, p.mixer.body, delay, 0.4);
  if (take === 0) shot(p, 'grains', 0.63 * power, -pan, 0.68, p.mixer.fx, 0.09, 0.38, 0.7);
  if (take === 1) shot(p, 'stamp', 0.52 * power, -pan, 0.88, p.mixer.fx, 0.18);
  if (take === 2) shot(p, 'sleeve', 0.57 * power, -pan, 0.73, p.mixer.fx, 0, 0.33);
  if (take === 3) shot(p, 'tip', 0.38 * power, -pan, 0.82, p.mixer.fx, 0.15);
}

export function catchSnow(p: Playback) {
  const now = p.ctx.currentTime;
  const take = p.catchTake;
  p.catchTake = (take + 1) % 4;
  const joined = now - p.crashAt < 1.8;
  const power = impact(p, now);
  const depth = take === 0 ? 970 : take === 1 ? 1870 : take === 2 ? 1260 : 750;
  const rate = 0.7 + 0.09 * take;
  const side = take % 2 ? -0.46 : 0.46;
  p.caughtUntil = now + 0.39 + 0.092 * take;
  if (joined) {
    shot(p, 'pow', 0.39, side, 0.57, p.mixer.fx, 0, 0.54);
    return;
  }
  shot(p, 'pow', 0.64 + 0.16 * power, side, rate, p.mixer.fx, 0, 0.52);
  if (take === 1 || take === 3) shot(p, 'grains', 0.46, -side, rate, p.mixer.fx, 0.071, 0.32);
  else shot(p, 'crash_snow', 0.72, -side, rate, p.mixer.fx, 0.051, 0.66, 0.74);
  shot(p, 'heartbeat', 0.8 * power, 0, 1.12, p.mixer.buses.effects, 0.15, 0.57);
  const f = p.mixer.muffled.frequency;
  f.cancelScheduledValues(now);
  f.setValueAtTime(OPEN_EARS, now + 0.025);
  f.exponentialRampToValueAtTime(depth, now + 0.061 + 0.015 * take);
  f.setValueAtTime(depth, now + 0.14 + 0.025 * take);
  f.exponentialRampToValueAtTime(OPEN_EARS, p.caughtUntil);
}

export function ride(p: Playback, e: RideEvent) {
  switch (e.type) {
    case 'takeoff':
      return setGround(p, false);
    case 'pop':
      setGround(p, false);
      return shot(p, 'stamp', 0.42, -p.turn, 1.06, p.mixer.creak, 0, 0.2);
    case 'carve': {
      if (!p.grounded) return;
      const hard = smoothstep(0.14, 0.59, p.hardness);
      if (hard < 0.48) return powder(p, p.ctx.currentTime, e.side, e.value);
      const icy = p.hardness > 0.88;
      return shot(p, icy ? 'blade' : 'bite', hard * (0.19 + 0.23 * e.value), -e.side * 0.6, 1.07, p.mixer.gate, 0, icy ? 0.13 : 0);
    }
    case 'wallOff':
    case 'cableOff':
      return setGround(p, false);
    case 'touch':
    case 'land':
    case 'heavy': {
      setGround(p, true);
      const force = saturate(e.value / 14);
      const side = p.turn || (Math.random() < 0.5 ? -0.42 : 0.42);
      const soft = 1 - smoothstep(0.12, 0.62, p.hardness);
      const spread = 0.03 + 0.025 * (1 - p.suspension) + 0.015 * Math.random();
      const time = 0.18 + force * 0.065 + 0.155 * p.suspension;
      const icy = p.hardness > 0.88;
      const foliage = e.type === 'heavy' && p.ctx.currentTime - p.brushAt < 0.14;
      const skim = !p.tube && p.surfaceS >= 2600 && p.surfaceS < 3380 && e.type !== 'heavy' && soft < 0.45;
      if (!icy && !skim && e.label !== 'roof' && force > 0.34 && p.ctx.currentTime >= p.landingAt) {
        p.landingAt = p.ctx.currentTime + 2.1;
        shot(p, soft > 0.55 ? 'sink' : 'settle', 0.22 + 0.35 * force, side * 0.5, 1, p.mixer.snowTone, 0, 0.5);
      }
      if (skim) p.music.space(0.57, 0.1);
      if (soft > 0.55 && e.label !== 'roof') {
        powder(p, p.ctx.currentTime, side, force);
        if (e.type === 'heavy') shot(p, 'slam', 0.68, 0, 0.76, p.mixer.body, 0, 0.38);
        return;
      }
      shot(p, icy ? 'blade' : 'bite', (0.055 + 0.24 * force) * (0.81 + 0.38 * Math.random()), side, 1.02 - soft * 0.25, p.mixer.gate, 0, time);
      shot(p, soft > 0.55 ? 'pow' : 'stamp', (skim ? 0.085 : foliage ? 0.38 : 0.16 + force * 0.54) * (0.68 + 0.51 * p.suspension), -side, 1.18 - 0.34 * p.suspension, p.mixer.gate, spread, time);
      if (!icy && soft < 0.75 && e.label !== 'roof') {
        shot(p, 'grains', (0.14 + 0.34 * force) * (1 - soft) * (skim ? 1.22 : foliage ? 0.57 : 1), -side * 0.7, 1.01 - 0.35 * p.suspension, p.mixer.snowTone, spread + 0.036, skim ? 0.36 : time, 0.82);
      }
      if (e.type === 'heavy') {
        shot(p, 'slam', 0.82, side * 0.25, 0.88, p.mixer.body, 0.012, 0.28);
        shot(p, 'stamp', 0.3, 0, 0.8, p.mixer.loud);
      }
      if (e.label === 'roof') {
        shot(p, 'pow', 0.52);
        shot(p, 'timber', 0.66, p.turn);
      }
      if (p.hardness > 0.52 && Math.random() < force) shot(p, 'tip', 0.08 + 0.25 * force, -side, 1.08, p.mixer.gate, spread);
      return;
    }
    case 'wallOn':
    case 'cableOn':
      setGround(p, true);
      return shot(p, e.type === 'wallOn' ? 'wall_touch' : 'cable_catch', 0.7, p.turn);
    case 'trick':
      return shot(p, 'roll_air', 0.6);
    case 'trickDone':
      return shot(p, 'wing_snap', 0.5);
    case 'brush': {
      const now = p.ctx.currentTime;
      const tree = e.label === 'tree' && p.surfaceS > 3850;
      const delay = tree && now - p.brushAt < 0.36 ? 0.22 : 0;
      if (tree) p.brushAt = now;
      return shot(p, e.label === 'net' ? 'sleeve' : 'branch_brush', (0.3 + 0.5 * e.value) * (delay ? 1.45 : 1), tree ? e.side * 0.62 : p.turn,
        delay ? 0.83 : 1, p.mixer.fx, delay);
    }
    case 'rub':
      return shot(p, 'rub', 1.22 + 0.43 * e.value, e.side * 0.87, 1.06 - 0.12 * e.value);
    case 'glance': {
      const now = p.ctx.currentTime;
      const same = p.glanced === e.label && now - p.glanceAt < 0.105;
      p.glanceAt = now;
      p.glanced = e.label;
      if (same) return;
      if (e.label === 'edge' && p.wallStep) {
        shot(p, 'notch', 0.31, p.turn, 0.68, p.mixer.gate, 0, 0.2);
        return;
      }
      if (p.chairPan !== null && e.label === 'edge') return shot(p, 'seat', 0.94, p.chairPan, 1.19, p.mixer.fx, 0, 0.35);
      const strength = saturate(e.value / 11);
      const pan = e.side * 0.61 || p.turn;
      shot(p, 'punch', 0.58 * strength, pan, 1.19, p.mixer.body, 0, 0.23);
      return strike(p, e.label, 0.33 + 0.63 * strength, pan);
    }
    case 'crash': {
      const power = impact(p, p.ctx.currentTime);
      setGround(p, false, false);
      if (p.chairPan !== null && e.label === 'wall') {
        shot(p, 'seat', 1.75 * power, p.chairPan, 0.93, p.mixer.buses.effects, 0, 0.48);
      } else {
        fallBody(p, power, p.turn * 0.6);
        strike(p, e.label, 1.17 * power, p.turn || p.side * 0.42);
      }
      p.crashAt = p.ctx.currentTime;
      ramp(p.mixer.world.gain, 0.53, p.crashAt, 0.13);
      p.mixer.world.gain.linearRampToValueAtTime(1, p.crashAt + 0.44);
      return;
    }
  }
}
