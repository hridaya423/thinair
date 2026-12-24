import { clamp } from '../core/math';
import type { Ear, Moving } from './ear';
import type { Point } from './field';
import { ramp } from './graph';
import { createLoops, type Mixer } from './mixer';
import type { Music } from './music';
import type { Samples } from './samples';
import type { Voices, Voice } from './voices';

interface WaveReply {
  at: Point;
  name: string;
  gain: number;
  rate: number;
  length: number;
  delay: number;
}

export type Phase = 'title' | 'gate' | 'ride' | 'over';

export function createPlayback(ctx: BaseAudioContext, mixer: Mixer, samples: Samples, music: Music, voices: Voices, ear: Ear) {
  return {
    ctx, mixer, samples, music, voices, ear,
    loops: createLoops(ctx, mixer, samples.buffers),
    responses: [] as WaveReply[],
    endAt: 0,
    whiteAt: -1,
    clear: false,
    brushAt: -1,
    powderAt: -1,
    tearing: 0,
    lastNear: -1,
    nextBreath: 0,
    wingAt: 0,
    slack: false,
    lastWipe: -1,
    landingAt: -1,
    doorUntil: -1,
    tower: false,
    lastChair: -1,
    chairPan: null as number | null,
    tube: false,
    rimAt: -1,
    held: false,
    approach: 0,
    looking: false,
    rideAt: -10,
    loadedUntil: -1,
    pull: 0,
    crashAt: -10,
    impactAt: -10,
    glanceAt: -10,
    glanced: '',
    fall: 0,
    catchTake: 0,
    windSpeed: 0,
    wallStep: 0,
    surfaceS: 0,
    hardness: 0.65,
    suspension: 0,
    edgeSet: false,
    skipAt: 0,
    gripAt: 0,
    gripUntil: 0,
    pullAt: -1,
    bankSide: 0,
    gearAt: 0,
    lastBreath: 0,
    lee: 0,
    lullAt: 0,
    lullLength: 0,
    speedMean: 0,
    descent: 0,
    bell: null as Voice | null,
    bellAt: -1,
    caughtUntil: 0,
    mode: 'title' as Phase,
    grounded: null as boolean | null,
    groundedSince: 0,
    quietUntil: 0,
    lastYaw: 0,
    travel: 0,
    across: 0,
    airFrom: 0,
    side: 1,
    turn: 0,
    ghostAt: 0,
    ghostRate: 1,
    passUntil: 0,
    ghostFrom: 0,
    ghostLevel: 0,
    nextSail: 0,
    slow: 1,
    lookAt: 0,
    birdAt: 0,
    flockAt: 0,
    accompanying: false,
    beatAt: 0,
    cracked: false,
    released: false,
    fractureAt: -1,
    debrisAt: 0,
  };
}

export type Playback = ReturnType<typeof createPlayback>;

export function openHole(p: Playback, seconds: number) {
  const now = p.ctx.currentTime;
  ramp(p.mixer.world.gain, 1, now, seconds);
}

export function setGround(p: Playback, on: boolean, drop = true) {
  if (on === p.grounded) return;
  const now = p.ctx.currentTime;
  const first = p.grounded === null;
  p.grounded = on;
  ramp(p.mixer.gate.gain, on ? 1 : 0, now, on ? 0.012 : 0.034);
  if (on) {
    p.groundedSince = now;
    const shelf = p.mixer.snowTone.gain;
    ramp(shelf, 0, now, 0.01);
    shelf.setTargetAtTime(-4.5, now + 0.1, 0.032);
    p.airFrom = 0;
    if (!p.held) openHole(p, 0.015);
    return;
  }
  p.airFrom = now;
  if (p.held || p.rimAt >= 0 && !p.released || !drop || first || now - p.groundedSince < 0.25 || p.mode !== 'ride') return;
  if (now >= p.wingAt) {
    shot(p, 'sail', 0.39, -p.turn, 1.04);
    if (p.ctx.currentTime - p.groundedSince > 0.68) shot(p, 'taut', 0.62, p.turn * 0.5);
    p.wingAt = now + 0.65;
  }
}

export function focus(p: Playback, amount: number, duration: number) {
  const now = p.ctx.currentTime;
  const gain = p.mixer.ambience.gain;
  ramp(gain, amount, now, 0.009);
  gain.setValueAtTime(amount, now + duration);
  gain.setTargetAtTime(1, now + duration, 0.08);
}

export function shot(p: Playback, name: string, gain: number, pan: number | Moving = 0, rate = 1, to: AudioNode = p.mixer.fx, delay = 0, length = 0, glide = 1) {
  const speed = rate * (0.93 + Math.random() * 0.14) * (0.4 + 0.6 * p.slow);
  p.voices.play(p.samples.take(name), to, gain, typeof pan === 'number' ? clamp(pan, -1, 1) : pan, speed, p.ctx.currentTime + delay, length, glide);
}
