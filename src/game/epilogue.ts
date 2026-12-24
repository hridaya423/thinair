import { damp, lerp, smoothstep, wrapAngle } from '../core/math';
import type { Eyes } from '../rider/eyes';
import type { Flight } from '../rider/flight';
import type { Environment } from '../world/env';
import type { Lamps } from '../world/lamps';
import type { Slab } from './hunt';
import type { Ride } from './ride';

const VILLAGE = { x: 560, y: 1800, z: -900 };
const ABOVE = 545;
const EVERYWHERE = 4500;
const NEARBY = 240;
const FAR = 2600;
const NEARLY_ALL = 0.9;
const STOP = { pace: 2.4, rate: 0.85, turn: 0.56, back: 1.7 };
const CLOUD = { cover: 3.31, clear: 4.85, gone: 0.94 };
const STARS = 0.8;
const CURTAIN = 1.25;
const REST = 1.5;

export class Epilogue {
  dusk = 0;
  private cloud = 0;
  private clock = 0;
  private lifted = false;
  private answered = false;
  private complete = false;
  private readonly mouth = { x: 0, y: 0, z: 0, s: 0 };

  constructor(
    private readonly flight: Flight,
    private readonly ride: Ride,
    private readonly eyes: Eyes,
    private readonly lamps: Lamps,
    private readonly slab: Slab | null,
    private readonly kindle: () => void,
    private readonly results: () => void,
  ) {}

  reset() {
    this.dusk = this.cloud = this.clock = 0;
    this.lifted = this.answered = this.complete = false;
    this.eyes.gaze.weight = 0;
  }

  begin() {
    this.reset();
    this.ride.course.at(4370, this.mouth);
  }

  get white() {
    return smoothstep(0.31, 0.416, this.cloud) * smoothstep(CLOUD.gone, 0.65, this.cloud);
  }

  light(env: Environment) {
    if (!this.lifted) return;
    const night = this.clock - CLOUD.clear;
    const sky = smoothstep(STARS, STARS + CURTAIN, night);
    const open = lerp(0.19, 0.39, sky);
    const glow = sky * (0.91 + 0.09 * Math.sin(env.time.value * 0.8));
    env.aurora.value = glow * 3.6;
    env.exposure *= open;
    env.lamp.value *= 0.59 / open;
    env.ambientUp.value.g += glow * 0.006;
    env.sun.color.g *= 1 + 0.08 * glow;
    env.sunColor.value.g = env.sun.color.g * env.sun.intensity;
  }

  update(dt: number, now: number, steer: number, over: boolean) {
    const { flight: f } = this;
    const { gaze } = this.eyes;
    this.clock += dt;
    const t = this.clock;
    if (this.cloud < 1) {
      const chase = (t - STOP.back) / (CLOUD.cover - STOP.back);
      if (t < STOP.back) this.cloud = 0.12 * t / STOP.back;
      else if (t < CLOUD.cover) this.cloud = lerp(0.12, 0.42, chase * (0.35 + 0.65 * chase));
      else this.cloud = Math.min(1, lerp(0.42, CLOUD.gone, (t - CLOUD.cover) / (CLOUD.clear - CLOUD.cover)));
      // The cloud's opacity is deliberately slow while we turn. Its leading
      // edge keeps moving across the ice throughout that turn.
      const u = Math.min(1, t / CLOUD.cover);
      this.slab?.engulf(this.cloud, u * (0.19 + 0.81 * u ** 1.7));
    }
    if (!this.lifted) {
      f.coast(dt, f.heading + steer * 0.4, STOP.pace, STOP.rate);
      const back = Math.atan2(this.mouth.x - f.pos.x, f.pos.z - this.mouth.z);
      gaze.yaw = f.heading - Math.PI + wrapAngle(back - f.heading + Math.PI);
      gaze.pitch = lerp(0.39, 0.14, smoothstep(STOP.back, CLOUD.cover, t));
      gaze.weight = smoothstep(STOP.turn, STOP.back, t);
      if (this.cloud >= 0.5) this.rise();
      return;
    }
    const { x, y, z } = f.pos;
    const home = Math.atan2(VILLAGE.x - x, -(VILLAGE.z - z));
    f.coast(dt, home, 5, 0.8, 1.6 * smoothstep(0, 3, ABOVE + 40 - f.altitude));
    const night = t - CLOUD.clear;
    gaze.yaw = home + 0.012 * Math.sin(night * 0.91);
    const lift = smoothstep(0.24, STARS + CURTAIN, night);
    const pitch = Math.atan2(VILLAGE.y - y, Math.hypot(VILLAGE.x - x, VILLAGE.z - z));
    gaze.pitch = damp(gaze.pitch, pitch + lerp(-0.055, 0.17, lift) + 0.008 * Math.sin(night * 1.63), 2.5, dt);
    if (over || night < STARS + CURTAIN) return;
    if (!this.answered) {
      this.answered = true;
      this.answer(now);
    } else if (night > STARS + CURTAIN + REST) this.results();
  }

  private rise() {
    const { flight: f } = this;
    this.lifted = true;
    this.dusk = 1;
    this.kindle();
    f.pos.y += ABOVE;
    f.heading = Math.atan2(VILLAGE.x - f.pos.x, -(VILLAGE.z - f.pos.z));
    f.vel.set(0, 0, 0);
  }

  call(now: number) {
    if (this.lifted) this.answer(now);
  }

  private answer(now: number) {
    const { ride, lamps } = this;
    const all = !this.complete && lamps.litCount > lamps.count * NEARLY_ALL;
    ride.call(now, all ? EVERYWHERE : NEARBY);
    const cue = ride.cues[ride.cues.length - 1];
    if (cue?.type === 'call') cue.radius = FAR;
    if (all) this.complete = true;
  }
}
