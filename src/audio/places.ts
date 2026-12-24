import { clamp, saturate, smoothstep } from '../core/math';
import { CALL_SPEED, type Cue } from '../game/ride';
import { ramp } from './graph';
import { shot, type Playback } from './playback';
import type { AudioFrame } from './sound';

const LIFT = 2200;
const STREET_CHAIRS = [
  { x: 480.3, y: 1813.759, z: -967.459 },
  { x: 431.792, y: 1800.604, z: -960.529 },
  { x: 409.024, y: 1797.526, z: -957.276 },
];
export const RIM = 3480;
const CLOUD = 1500;
const DREAD = { from: 3380, to: 3500, beat: 0.86 };
const LAKE = 4420;

export function chairs(p: Playback, f: AudioFrame) {
  p.chairPan = null;
  if (f.s < 3100 || f.s > 3215 || f.mode === 'crash') return;
  const sin = Math.sin(f.yaw), cos = Math.cos(f.yaw);
  for (let i = 0; i < STREET_CHAIRS.length; i++) {
    const point = STREET_CHAIRS[i];
    const dx = point.x - f.x, dz = point.z - f.z;
    const dy = point.y - f.y;
    const d = Math.hypot(dx, dz, dy - clamp(dy, 0, 4.4));
    if (d > 6.5) continue;
    const side = dx * cos + dz * sin;
    if (d < 4.1 && dy > -0.6 && dy < 5.5) p.chairPan = clamp(side * 0.55, -0.84, 0.84);
    if (i === p.lastChair || f.speed < 9 || dx * sin - dz * cos > f.speed * 0.062) continue;
    p.lastChair = i;
    const level = smoothstep(6.5, 1.5, d);
    shot(p, 'swing', 0.62 + 1.14 * level, point, 1.05 + f.speed / 200, p.mixer.scene, 0, 0.71, 0.7);
  }
}

export function near(p: Playback, gap: number, side: number, object: string) {
  if (side) p.side = side;
  const now = p.ctx.currentTime;
  if (gap >= 1.2 || now - p.lastNear < 0.11) return;
  p.lastNear = now;
  const close = smoothstep(1.2, 0.04, gap);
  const tree = object === 'tree';
  const wall = object === 'wall';
  const house = wall && p.surfaceS > 2590 && p.surfaceS < 3410;
  const across = (side || p.side) * (gap + 0.45);
  const place = p.ear.beside(across, 0, 0.6, wall ? 1 : 0);
  const right = across > 0 ? 1 : 0;
  const tail = house ? 0.32 : wall ? 0.24 : tree ? 0.17 : 0.113;
  const delay = p.mixer.reflection.delayTime;
  delay.cancelScheduledValues(now);
  delay.setValueAtTime(0.004 + gap / 171, now);
  delay.linearRampToValueAtTime(0.005 + tail * (wall ? 0.08 : 0.14), now + tail);
  p.mixer.bounceTone.frequency.setTargetAtTime(house ? 5800 : wall ? 1800 : tree ? 3100 : 1050, now, 0.004);
  p.mixer.passers[right].place(p.ear, place);
  p.mixer.passing[right].gain.setTargetAtTime(1, now, 0.002);
  p.mixer.passing[1 - right].gain.setTargetAtTime(0, now, 0.002);
  ramp(p.mixer.bounce.gain, Math.sqrt(close) * (wall ? 2.55 : 3.24), now, 0.012);
  p.mixer.bounce.gain.linearRampToValueAtTime(0, now + tail);
  if (tree) shot(p, 'twig', 0.67 * close, place, 1.04, p.mixer.fx, 0, 0.27);
  else if (gap < 0.24) shot(p, 'sleeve', 0.24 * close, place, 1.23, p.mixer.fx, 0, 0.105);
}

export function wave(p: Playback, c: Extract<Cue, { type: 'call' }>) {
  const power = 0.55 + 0.45 * c.light;
  const now = p.ctx.currentTime;
  if (now > p.loadedUntil) {
    p.pullAt = now;
    shot(p, 'load', 1.62 * power, -p.turn * 0.38, 1.16, p.mixer.fx, 0, 0.31);
    shot(p, 'canopy', 1.91 * power, p.turn * 0.48, 1, p.mixer.fx, 0.098);
    p.gearAt = now + 1.13;
  }
  p.loadedUntil = now + 0.64;
  if (!p.ear.field || !Number.isFinite(c.x + c.y + c.z)) return;
  p.ear.field.scatter(c, p.ear.yaw, (at, name, gain, rate, length) => {
    if (name === 'bell_toll' && p.bell && p.ctx.currentTime - p.bellAt < 0.01) p.voices.stop(p.bell, 0.003);
    const delay = Math.hypot(at.x - c.x, at.y - c.y, at.z - c.z) / CALL_SPEED;
    p.responses.push({ at, name, gain: gain * power, rate, length, delay });
  });
}

export function listen(p: Playback, dt: number) {
  const ear = p.ear;
  for (let i = p.responses.length - 1; i >= 0; i--) {
    const r = p.responses[i];
    if (r.delay <= dt) {
      const point = r.at;
      const d = Math.hypot(point.x - ear.x, point.y - ear.y, point.z - ear.z);
      const wait = r.delay + d / 340;
      if (wait <= dt) {
        shot(p, r.name, r.gain / (1 + d / 230), point, r.rate, p.mixer.scene, Math.max(0, wait) / p.slow, r.length);
        p.responses[i] = p.responses[p.responses.length - 1];
        p.responses.pop();
        continue;
      }
    }
    r.delay -= dt;
  }
}

export function bird(p: Playback, gain: number, from: number, to: number, rate: number, delay: number, length: number) {
  const at = p.ctx.currentTime + delay;
  const place = p.ear.beside(from * 5, 2.4, 6, 1);
  const drift = (to - from) * 5 / length;
  place.vx! += drift * Math.cos(p.ear.yaw);
  place.vz! += drift * Math.sin(p.ear.yaw);
  p.voices.play(p.samples.take('chough'), p.mixer.birds, gain, place, rate * 0.91, at, length);
}

export function flock(p: Playback, s: number, now: number) {
  if (p.released || s >= RIM) {
    p.accompanying = false;
    ramp(p.mixer.birds.gain, 0, now, 0.09);
  } else if (now >= p.flockAt) {
    const side = Math.random() > 0.5 ? 1 : -1;
    bird(p, 1.25, side * 0.34, side * 0.88, 0.94 + 0.15 * Math.random(), 0, 0.83);
    bird(p, 0.86, -side * 0.79, -side * 0.2, 1.08, 0.27, 0.72);
    p.flockAt = now + 0.81 + Math.random() * 0.42;
  }
}

export function place(p: Playback, step: number) {
  const { ear, mixer: { rival, lift, passers }, voices } = p;
  const now = p.ctx.currentTime;
  const look = now >= p.lookAt;
  if (look) p.lookAt = now + 0.1;
  voices.follow(step, look);
  for (const spot of passers) {
    spot.follow(ear, step);
    if (now - p.lastNear > 0.5) spot.wake(false);
  }
  const close = p.mode === 'ride' && Math.abs(p.surfaceS - LIFT) < 200;
  lift.wake(close);
  if (close) lift.follow(ear, 0);
  rival.follow(ear, 0);
  if (now - p.ghostAt > 1 && now > p.passUntil + 0.5) rival.wake(false);
  if (!look) return;
  rival.shade(ear);
  if (close) lift.shade(ear);
}

export function surroundings(p: Playback, f: AudioFrame, forest: number) {
  const now = p.ctx.currentTime;
  const ride = p.mode === 'ride';
  const snow = f.mode === 'snow';
  const rate = 0.4 + 0.6 * p.slow;
  const rubbing = ride && f.mode === 'wall';
  const l = p.loops;
  const wall = f.tube ? 0 : saturate(1 - f.gap / 12);
  p.mixer.space.enter(f.s, f.tube);
  p.mixer.echoGain.gain.setTargetAtTime((rubbing ? 0.13 : 0.37) * wall, now, 0.06);
  p.mixer.echo.delayTime.setTargetAtTime(clamp((2 * f.gap) / 343, 0.004, 0.09), now, 0.08);
  p.mixer.echoPan.pan.setTargetAtTime(f.side * 0.85, now, 0.06);
  const street = ride ? smoothstep(2600, 2670, f.s) * smoothstep(3340, 3260, f.s) : 0;
  const shore = ride ? smoothstep(4210, 4370, f.s) : 0;
  const hut = p.mode === 'gate' && p.doorUntil < 0;
  l.hut.set(now, hut ? 0.47 : 0, 6100, 1);
  l.street.set(now, 0.41 * street, 5200, 1);
  l.shore.set(now, 0.61 * shore, 9000, 1);
  l.tube.set(now, f.tube ? 1.11 : 0, 4600, rate);
  l.lift.set(now, ride ? 0.58 * Math.exp(-(((f.s - LIFT) / 44) ** 2)) : 0, 3300, rate);
  if (ride && !p.tower && f.s > LIFT - 9 && f.s < LIFT + 5) {
    p.tower = true;
    shot(p, 'tower', 0.86, p.mixer.lift.at, 1.05, p.mixer.scene);
  }
  l.cloud.set(now, ride && f.s > RIM ? 0.37 * saturate(1 - Math.abs(f.y - CLOUD) / 90) : 0, 6000, rate);
  l.forest.set(now, 0.37 * f.night + (ride ? 0.42 * forest : 0), 7000, 1);
  l.village.set(now, ride && f.s > 2580 && f.s < 3410 ? 0.19 : 0.29 * f.night * f.light, 4600, 1);
  if (ride && now - p.rideAt > 9 && f.s < 3280 && now > p.birdAt) {
    if (p.birdAt) shot(p, 'chough', 0.25 + 0.2 * Math.random(), p.ear.beside(Math.random() * 60 - 30, 18, 25), 1, p.mixer.scene);
    p.birdAt = now + 9 + Math.random() * 16;
  }
  if (ride && f.s > DREAD.from && f.s < DREAD.to && now > p.beatAt) {
    p.beatAt = now + DREAD.beat;
    shot(p, 'heartbeat', 0.9 * saturate((f.s - DREAD.from) / 50), 0, 1, p.mixer.world);
  }
  if (ride && snow && f.s > LAKE && !p.cracked) {
    p.cracked = true;
    p.music.space(0.38, 0.35);
    shot(p, 'ice_crack', 0.77, -0.18, 1.19, p.mixer.fx, 0, 0.115);
    shot(p, 'splinter', 1.12, 0.46, 0.91, p.mixer.fx, 0.018, 0.29);
  }
  if (p.tube !== f.tube) {
    p.tube = f.tube;
    ramp(p.mixer.breeze.gain, f.tube ? 0.21 : 1, now, 0.05);
  }
}
