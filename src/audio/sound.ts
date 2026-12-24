import { clamp, lerp, saturate, smoothstep } from '../core/math';
import { BELL, CHAIR, type Cue } from '../game/ride';
import type { Mode } from '../rider/flight';
import { avalanche, shelter, wind } from './air';
import { Ear } from './ear';
import type { SoundField } from './field';
import { ramp } from './graph';
import { catchSnow, ride } from './impacts';
import { createMixer, OPEN_EARS } from './mixer';
import { Music } from './music';
import { bird, chairs, flock, listen, near, place, RIM, surroundings, wave } from './places';
import { createPlayback, focus, openHole, setGround, shot, type Phase, type Playback } from './playback';
import { Samples } from './samples';
import { surfaces } from './surfaces';
import { Voices } from './voices';

export interface AudioFrame {
  field?: SoundField;
  tear?: number;
  mode: Mode;
  speed: number;
  steer: number;
  slip: number;
  hard: number;
  load: number;
  gap: number;
  side: number;
  tube: boolean;
  light: number;
  s: number;
  night: number;
  slow: number;
  buried: number;
  burn: number;
  fear: number;
  draft: number;
  yaw: number;
  x: number;
  y: number;
  z: number;
}

const CRACK = 3507;

function finish(p: Playback, now: number, f: AudioFrame, step: number) {
  p.approach += step * p.slow;
  if (!p.looking && p.approach >= 2.17) {
    p.looking = true;
    ramp(p.mixer.world.gain, 0.37, now, 0.085);
    shot(p, 'sleeve', 0.62, -0.43, 0.79, p.mixer.creak);
    p.mixer.world.gain.setValueAtTime(0.37, now + 0.16);
    p.mixer.world.gain.linearRampToValueAtTime(1, now + 0.47);
  }
  const elapsed = now - p.endAt;
  if (p.whiteAt < 0 && elapsed > 1 && f.buried >= 0.76) {
    p.whiteAt = now;
    ramp(p.mixer.world.gain, 0, now, 0.085);
    shot(p, 'breath', 0.69, 0, 1, p.mixer.buses.effects, 0.39);
    for (let i = 0; i < 4; i++) shot(p, 'frost', 0.45 - i * 0.07, i % 2 ? 0.6 : -0.6, 1, p.mixer.buses.effects, 0.97 + i * 0.14);
  }
  if (p.whiteAt >= 0 && !p.clear && f.buried < 0.001) {
    p.clear = true;
    ramp(p.mixer.world.gain, 1, now, 1.35);
    p.music.finale();
  }
  return p.whiteAt >= 0 ? smoothstep(0.12, 0, now - p.whiteAt) : Math.max(f.fear, smoothstep(0, 3.1, p.approach), f.buried);
}

export class Sound {
  private constructor(private readonly playback: Playback) {}

  static async load(base: string, ctx: BaseAudioContext) {
    const mixer = createMixer(ctx);
    const ear = new Ear();
    const voices = new Voices(ctx, ear);
    const music = new Music(ctx, voices, mixer.score);
    const [samples] = await Promise.all([Samples.load(base, ctx), music.load(base), mixer.space.load(base)]);
    return new Sound(createPlayback(ctx, mixer, samples, music, voices, ear));
  }

  pause(on: boolean) {
    const p = this.playback;
    if (p.ctx instanceof AudioContext) void (on ? p.ctx.suspend() : p.ctx.resume()).catch(() => {});
  }

  mute(on: boolean) {
    const p = this.playback;
    p.mixer.muter.gain.setTargetAtTime(on ? 0 : 1, p.ctx.currentTime, 0.02);
  }

  volume(kind: 'master' | 'music' | 'effects', v: number) {
    const p = this.playback;
    p.mixer.buses[kind].gain.setTargetAtTime(saturate(v), p.ctx.currentTime, 0.03);
  }

  phase(phase: Phase) {
    const p = this.playback;
    if (phase === p.mode) return;
    p.mode = phase;
    if (phase === 'over') {
      setGround(p, false);
      openHole(p, 0.16);
      p.responses.length = 0;
      p.endAt = p.ctx.currentTime;
      shot(p, 'strike', 1.18, -0.18, 0.7);
      shot(p, 'strike', 1.48, 0.28, 1.02, p.mixer.fx, 0.19);
      shot(p, 'stamp', 0.77, 0, 0.85);
      shot(p, 'bell_toll', 0.45, 0.22, 1.54, p.mixer.far, 0.19, 2.15);
      p.music.finish();
    } else if (phase === 'ride') {
      p.rideAt = p.ctx.currentTime;
      p.nextSail = p.rideAt + 1.38;
      p.nextBreath = p.rideAt + 1.14;
      const now = p.ctx.currentTime;
      ramp(p.mixer.breeze.gain, 1, now, 0.08);
    }
    else p.music.reset();
  }

  reset() {
    const p = this.playback;
    const now = p.ctx.currentTime;
    p.mode = 'gate';
    p.whiteAt = -1;
    p.clear = p.looking = false;
    p.approach = 0;
    p.tube = p.held = p.slack = false;
    p.landingAt = p.lastWipe = -1;
    p.tearing = 0;
    ramp(p.mixer.crust.gain, 0, now, 0.005);
    p.rimAt = -1;
    ramp(p.mixer.breeze.gain, 0, now, 0.016);
    p.quietUntil = now + 0.008;
    p.voices.clear(0.01);
    p.bell = null;
    p.responses.length = 0;
    p.music.reset();
    p.lastNear = p.nextBreath = p.wingAt = p.doorUntil = -1;
    p.rideAt = p.crashAt = p.impactAt = p.glanceAt = -10;
    p.loadedUntil = -1;
    p.windSpeed = p.wallStep = p.pull = 0;
    p.tower = false;
    p.lastChair = -1;
    p.chairPan = null;
    for (const loop of Object.values(p.loops)) loop.reset(now);
    for (const bus of [p.mixer.gate, p.mixer.echoGain, p.mixer.reflections]) ramp(bus.gain, 0, now, 0.01);
    p.mixer.reflections.gain.setValueAtTime(0, now + 0.27);
    p.mixer.reflections.gain.linearRampToValueAtTime(1, now + 0.38);
    ramp(p.mixer.ambience.gain, 1, now, 0.016);
    openHole(p, 0.016);
    p.ghostAt = -1;
    p.ghostLevel = p.passUntil = p.nextSail = 0;
    p.side = 1;
    p.ear.reset();
    p.mixer.space.reset();
    p.birdAt = 0;
    p.accompanying = false;
    ramp(p.mixer.birds.gain, 0.5, now, 0.012);
    p.across = p.lastYaw = p.travel = p.turn = 0;
    ramp(p.mixer.ears.frequency, OPEN_EARS, now, 0.008);
    p.grounded = null;
    p.caughtUntil = 0;
    p.slow = 1;
    p.hardness = 0.65;
    p.suspension = 0;
    p.edgeSet = false;
    p.brushAt = p.powderAt = -1;
    p.skipAt = p.gripAt = p.gripUntil = 0;
    p.pullAt = -1;
    p.bankSide = p.surfaceS = p.speedMean = p.descent = 0;
    p.lastBreath = now;
    p.lee = p.lullLength = 0;
    p.lullAt = now + 2;
    p.gearAt = now + 2.5;
    ramp(p.mixer.bounce.gain, 0, now, 0.006);
    ramp(p.mixer.muffled.frequency, OPEN_EARS, now, 0.01);
    p.beatAt = 0;
    p.cracked = p.released = false;
    p.debrisAt = 0;
  }

  tap(name: 'ui_move' | 'ui_select') {
    const p = this.playback;
    if (p.ctx.state !== 'running' && !(p.ctx instanceof OfflineAudioContext)) return;
    const now = p.ctx.currentTime;
    shot(p, name === 'ui_select' ? 'detent' : name, 0.48, 0, 1, p.mixer.buses.effects);
    if (name === 'ui_select' && p.mode === 'title' && now > p.lastWipe) {
      p.lastWipe = now + 1.2;
      shot(p, 'splinter', 0.14, -0.11, 1.39, p.mixer.buses.effects, 0, 0.076);
      shot(p, 'wipe', 0.23, 0.23, 1, p.mixer.buses.effects, 0.038);
    }
  }

  cue(c: Cue) {
    const p = this.playback;
    switch (c.type) {
      case 'ride':
        return ride(p, c.event);
      case 'wake': {
        const near = 1 / (1 + Math.hypot(c.x - p.ear.x, c.y - p.ear.y, c.z - p.ear.z) / 45);
        if (p.ctx.currentTime - p.rideAt > 5 && c.order % 3 === 0) shot(p, 'window_wake', 0.38 * near, c, 0.86, p.mixer.scene);
        return;
      }
      case 'flock': {
        p.accompanying = true;
        p.flockAt = p.ctx.currentTime + 0.89;
        bird(p, 1.4, -0.72, -0.33, 1.08, 0.085, 0.82);
        bird(p, 1.18, -0.38, 0.71, 0.97, 0.23, 1.08);
        for (let i = 0; i < 8; i++) {
          const wing = p.ear.beside((i % 2 ? -1 : 1) * (1.1 + i * 0.6), 1 + i * 0.3, 4 + i, 1);
          const t = i * 0.092;
          shot(p, 'sail', 0.4 - i * 0.026, wing, 1.54 + Math.random() * 0.65, p.mixer.birds, t, 0.17);
          shot(p, 'twig', 0.19, wing, 1.33 + Math.random() * 0.54, p.mixer.birds, t + 0.037, 0.13);
        }
        return;
      }
      case 'doors':
        p.music.doors();
        p.doorUntil = 0;
        shot(p, 'door', 0.37, -0.34, 0.85);
        shot(p, 'sleeve', 0.24, 0.32, 0.85, p.mixer.fx, 0.08);
        ramp(p.mixer.breeze.gain, 1, p.ctx.currentTime, 0.46);
        return;
      case 'count':
        if (c.n) {
          if (c.n === 1) shot(p, 'breath', 0.39, 0, 1.08, p.mixer.countdown, 0.036, 0.55);
          return shot(p, 'catch', 0.76, 0, 0.79, p.mixer.countdown);
        }
        p.doorUntil = p.ctx.currentTime + 0.123;
        return shot(p, 'door', 0.35, -0.32, 1.18, p.mixer.countdown, 0, 0.16);
      case 'launch': {
        if (c.grade === 'perfect') {
          p.wingAt = p.ctx.currentTime + 0.74;
          focus(p, 0.49, 0.32);
          const delay = Math.max(0, p.doorUntil - p.ctx.currentTime);
          shot(p, 'inflate', 0.85, 0.12, 1, p.mixer.fx, delay);
          shot(p, 'load', 1.14, -0.19, 1.05, p.mixer.loud, delay);
          shot(p, 'bite', 0.22, 0.31, 0.93, p.mixer.gate, delay + 0.32, 0.28);
          return shot(p, 'exhale', 0.5, 0, 1, p.mixer.fx, delay + 0.327, 0.35);
        }
        const level = 0.76;
        shot(p, 'stamp', level * 0.46, 0.26, 0.99);
        shot(p, 'spray', level * 0.39, -0.27, 0.83, p.mixer.countdown, 0.115, 0.48);
        return shot(p, 'exhale', level * 0.54, 0, 0.98, p.mixer.fx, 0.21, 0.48);
      }
      case 'leap':
        return shot(p, 'sail', 0.76, p.turn, 0.91);
      case 'near':
        return near(p, c.gap, c.side, c.label);
      case 'clip': {
        const pole = p.ear.beside(p.side * 0.5, -0.3, 0.7);
        const speed = saturate(Math.hypot(c.vx, c.vz) / 42);
        shot(p, 'pole', 1.1 + speed * 0.56, pole, 0.92 + speed * 0.12);
        return shot(p, 'sail', 0.56, pole, 1.36, p.mixer.fx, 0.014, 0.25);
      }
      case 'burst':
        shot(p, 'fold', 0.73, -p.side * 0.38);
        shot(p, 'sail', 0.67, p.side * 0.54, 0.76);
        return shot(p, 'wing_collapse', 0.78, p.side * 0.67, 1.4, p.mixer.fx, 0.016, 0.35);
      case 'call':
        if (p.mode !== 'over') wave(p, c);
        return;
      case 'full':
        shot(p, 'catch', 0.73, 0, 1.08);
        return shot(p, 'sleeve', 0.48, 0.35, 1.12);
      case 'lost':
      case 'pass': {
        const won = c.type === 'pass';
        const now = p.ctx.currentTime;
        const { rival } = p.mixer;
        const rate = now - p.ghostAt < 0.13 ? p.ghostRate : 1;
        if (now - p.ghostAt >= 0.13) rival.place(p.ear, c);
        p.passUntil = now + 0.74;
        p.nextSail = p.passUntil + 0.34;
        focus(p, 0.74, 0.13);
        const wake = p.loops.wake;
        wake.set(now, 0.001, 5400, rate);
        shot(p, p.grounded ? 'overtake' : 'wingpass', 1.14, 0, rate, rival.input);
        const envelope = wake.gain.gain;
        ramp(envelope, (won ? 1.29 : 1.65) * (p.grounded ? 1.52 : 1), now, 0.053);
        envelope.linearRampToValueAtTime(0, p.passUntil);
        wake.tone.frequency.setValueAtTime(5400, now);
        wake.tone.frequency.exponentialRampToValueAtTime(1100, p.passUntil);
        if (p.grounded) {
          const bases = p.mixer.gate.gain;
          ramp(bases, 0.34, now, 0.024);
          bases.setTargetAtTime(1, now + 0.38, 0.083);
          const spray = p.mixer.snowTone.gain;
          ramp(spray, -12, now, 0.035);
          spray.setTargetAtTime(-4.5, now + 0.38, 0.086);
          p.voices.play(p.samples.shots.load?.[won ? 1 : 2], rival.input, 1.86, 0, won ? 1.05 : 0.89, now, 0.49, 0.75);
          p.voices.play(p.samples.shots.harness?.[won ? 1 : 3], rival.input, 0.96, 0, 1.09, now + 0.045, 0.34, 0.83);
          shot(p, 'grains', won ? 0.48 : 0.59, 0, 0.85, rival.input, 0.115, 0.35, 0.72);
        }
        shot(p, 'sail', won ? 0.81 : 1.12, 0, 1.09, rival.input, 0.035, 0.45, 0.82);
        return;
      }
      case 'caught':
        return catchSnow(p);
      case 'empty':
        return shot(p, 'ui_back', 0.3);
      case 'bell':
        focus(p, 0.5, 0.4);
        shot(p, 'pole', 1.2, c, 0.9);
        return shot(p, 'bell_street', 1.5, c, 1, p.mixer.scene);
      case 'landmark':
        if (c.mark.id === BELL) {
          p.bellAt = p.ctx.currentTime;
          p.bell = p.voices.play(p.samples.take('bell_toll'), p.mixer.scene, 1.1, c.mark);
          return;
        }
        return shot(p, c.mark.id === CHAIR ? 'chair_wake' : 'lamp_wake', 1.1, c.mark, 1, p.mixer.scene);
      case 'respawn':
        p.grounded = null;
        openHole(p, 0.11);
        if (p.ctx.currentTime >= p.caughtUntil) shot(p, 'sail', 0.42, 0.22, 0.76);
        return;
    }
  }

  frame(f: AudioFrame, dt: number) {
    const p = this.playback;
    if (!Number.isFinite(f.x + f.y + f.z + f.yaw + f.speed + f.steer + f.slip + f.hard + f.load + f.gap + f.side + f.light + f.s + f.night + f.slow + f.buried + f.burn + f.fear + f.draft)) return console.warn('sound: odd frame', JSON.stringify(f));
    const now = p.ctx.currentTime;
    if (p.mode === 'title' && p.lastWipe < 0) {
      p.lastWipe = 0;
      shot(p, 'rime', 0.44, -0.13, 1, p.mixer.buses.effects);
    }
    const step = clamp(dt, 0.001, 0.05);
    p.slow = clamp(f.slow, 0.2, 1);
    const covered = p.mode === 'over' || (p.caughtUntil > 0 && now < p.caughtUntil + 0.49);
    const buried = covered ? 0 : f.mode === 'crash' || now - p.crashAt < 1.6
      ? Math.min(f.buried, 0.64 * smoothstep(0.56, 0.12, now - p.crashAt)) : f.buried;
    p.mixer.ears.frequency.setTargetAtTime(OPEN_EARS * 0.018 ** buried, now, 0.07);
    const dx = f.x - p.ear.x;
    const dz = f.z - p.ear.z;
    if (dx * dx + dz * dz > 0.0004) p.travel = Math.atan2(dx, -dz);
    p.across = lerp(p.across, f.speed > 4 ? Math.sin(p.travel - f.yaw) : 0, Math.min(1, step * 6));
    if (f.side) p.side = Math.sign(f.side);
    p.ear.field = f.field;
    p.surfaceS = f.s;
    p.hardness = f.hard;
    p.suspension = smoothstep(-0.9, 1.85, f.load);
    const down = clamp((p.ear.y - f.y) / step, -35, 45);
    p.descent = lerp(p.descent, down, step * 4);
    p.ear.move(f.x, f.y, f.z, f.yaw, step);
    place(p, step);
    if (p.responses.length) listen(p, step * p.slow);
    const yawRate = clamp(Math.atan2(Math.sin(f.yaw - p.lastYaw), Math.cos(f.yaw - p.lastYaw)) / step, -2, 2);
    p.lastYaw = f.yaw;
    p.turn = clamp(f.side || f.steer, -1, 1) * 0.6;
    if (now < p.quietUntil) return;
    const ride = p.mode === 'ride';
    const air = f.mode === 'air';
    const snow = f.mode === 'snow';
    if (ride && !p.released && f.s >= RIM) {
      if (p.rimAt < 0) {
        p.rimAt = now;
        openHole(p, 0.025);
      }
      if (!p.held && now - p.rimAt >= 0.3 && f.s < CRACK && CRACK - f.s <= f.speed * p.slow * 0.21) {
        p.held = true;
        ramp(p.mixer.birds.gain, 0, now, 0.009);
        ramp(p.mixer.world.gain, 0.46, now, 0.073);
        shot(p, 'breath', 0.55, 0, 1.26, p.mixer.buses.effects, 0, 0.27);
        shot(p, 'sail', 0.46, -0.31, 0.86, p.mixer.buses.effects, 0, 0.22);
      }
    }
    if (ride) chairs(p, f);
    if (ride && p.accompanying) flock(p, f.s, now);
    if (ride) setGround(p, snow || f.mode === 'wall' || f.mode === 'cable', air);
    const leaving = smoothstep(0, 1.12, now - p.rideAt);
    const boost = ride && f.mode !== 'crash' ? Math.max(saturate(f.burn) * leaving, smoothstep(0, 0.42, p.loadedUntil - now)) : 0;
    p.pull = lerp(p.pull, boost, 1 - Math.exp(-step * (boost > p.pull ? 10 : 7)));
    const fill = smoothstep(0.064, 0.48, now - p.pullAt);
    const burn = p.pull * fill;
    p.music.update(p.mode, f.s, f.speed, f.y, p.slow, air, p.passUntil > 0 && now < p.passUntil + 0.06,
      f.mode === 'crash' || now < p.caughtUntil || (p.released && f.fear > 0.64 && f.s < 4270));
    const fear = p.mode === 'over' ? finish(p, now, f, step) : ride ? f.fear : 0;
    const forest = shelter(p, f, now, fear, burn);
    avalanche(p, now, saturate(fear), f.s);
    surfaces(p, f, step, leaving);
    wind(p, f, step, yawRate, forest, leaving, burn, fill);
    surroundings(p, f, forest);

    if (now > p.passUntil) p.loops.wake.set(now, 0, 1100, 1);
    if (now - p.ghostAt > 0.09) {
      p.ghostLevel = 0;
      p.loops.ghost.set(now, 0, 3000, 1);
      p.loops.tow.set(now, 0, 3000, 1);
    }
  }

  ghost(x: number, y: number, z: number, speed: number, mode: Mode) {
    const p = this.playback;
    if (p.mode !== 'ride' || !Number.isFinite(x + y + z + speed)) return;
    const now = p.ctx.currentTime;
    const dx = x - p.ear.x, dz = z - p.ear.z;
    const d = Math.hypot(dx, y - p.ear.y, dz);
    const dt = now - p.ghostAt;
    const closing = dt < 0.12 ? clamp((p.ghostFrom - d) / Math.max(dt, 0.008), -40, 40) : 0;
    p.ghostFrom = d;
    p.ghostAt = now;
    if (now < p.quietUntil) return;
    const doppler = 343 / (343 - closing);
    const behind = saturate((dz * Math.cos(p.ear.yaw) - dx * Math.sin(p.ear.yaw)) / Math.max(1, d));
    const { rival } = p.mixer;
    Object.assign(rival.at, { x, y: y + 1, z });
    rival.follow(p.ear, 0);
    rival.wake(true);
    const level = smoothstep(0.25, 1.2, now - p.rideAt) * saturate(speed / 18) / (1 + (d / 10.5) ** 2);
    p.ghostLevel = level;
    p.ghostRate = doppler;
    const airborne = mode === 'air';
    const cutoff = 1300 + 9900 / (1 + d / 12);
    const rate = (0.81 + 0.39 * saturate(speed / 56)) * doppler;
    p.loops.ghost.set(now, level * (airborne ? 0 : 1.08), cutoff, rate);
    p.loops.tow.set(now, level * (airborne ? 1.85 : 0.88), cutoff, rate * 1.08);
    if (level > 0.21 && now >= p.nextSail) {
      p.nextSail = now + 0.85 + 0.79 * Math.random();
      const approach = 1 - behind;
      shot(p, 'sleeve', 0.21 * level * approach, 0, rate, rival.input, 0, 0.19);
      shot(p, 'load', (airborne ? 1.68 : 0.82) * Math.sqrt(level) * approach, 0, rate, rival.input, 0.067, 0.47);
    }
    if (d < 4.6 && level > 0.39 && now > p.nextBreath) {
      p.nextBreath = now + 1.35 + Math.random() * 1.2;
      shot(p, 'exhale', level * 0.96, 0, doppler, rival.input, 0, 0.47);
    }
  }
}
