import { Color, type PerspectiveCamera, Vector3 } from 'three';
import { clamp, lerp, smoothstep } from '../core/math';
import type { Environment } from '../world/env';
import type { Heightfield } from '../world/heightfield';
import { luminance } from '../world/probes';

const AHEAD = [5, 18, 42, 90];
const ASIDE = [0, 0.5, -0.45, 0.2];
const EVERY = 2;
const PUPIL = { light: 13, dark: 6 };
const GATE = { closed: 2.12, open: 1.06 };
const HIGHLIGHT = 1.45;
const SHUTTER = { gain: 0.0023, least: 0.002, most: 0.0095 };

export class Iris {
  private readonly facing = new Vector3();
  private readonly normal = new Vector3();
  private readonly point = new Vector3();
  private readonly sky = new Color();
  private readonly seen = AHEAD.map(() => 1);
  private loft = 0;
  private tick = 0;
  private open = 0;
  private rate = 0;
  held = SHUTTER.most;

  constructor(private readonly env: Environment, private readonly field: Heightfield) {}

  reset() {
    this.tick = this.open = this.rate = 0;
    this.held = SHUTTER.most;
  }

  adapt(camera: PerspectiveCamera, dt: number, cabin = 0) {
    const sun = this.env.sunDir.value as Vector3;
    camera.getWorldDirection(this.facing);
    this.loft = smoothstep(6, 14, camera.position.y - this.field.height(camera.position.x, camera.position.z));
    if (this.open === 0) for (let i = 0; i < AHEAD.length; i++) this.meter(i, camera.position, sun);
    else if (this.tick++ % EVERY === 0) this.meter((this.tick >> 1) % AHEAD.length, camera.position, sun);

    let seen = 0;
    for (const light of this.seen) seen += light / AHEAD.length;
    const day = 1 - this.env.mood.night;
    const toward = Math.max(0, this.facing.dot(sun));
    const daylight = smoothstep(5.5, 11, this.env.mood.elevation) * (1 - this.env.tunnel);
    const backlight = toward * toward * (0.22 - 0.12 * daylight);
    const most = HIGHLIGHT / Math.max(...this.seen) ** day;
    const gain = Math.min(most, clamp(seen ** ((seen > 1 ? -0.66 : -0.56 - 0.2 * daylight) * day), 0.38, 1.6 + 0.8 * daylight)) * (1 - (0.06 + backlight) * day);
    // The terrain samples are behind the doors. Meter the wood until the
    // opening exposes the snow, then ease into the outdoor probe readings.
    const inside = lerp(GATE.closed, GATE.open, smoothstep(0.05, 1, this.env.shelter));
    const wanted = lerp(gain * (1 + 1.7 * this.env.tunnel), inside, this.env.outside ? 0 : cabin);
    const t = clamp(dt, 0, 0.05);
    // Critically damp in stops. Constrict faster than we dilate, without
    // ringing from an abrupt change of direction or a low frame rate.
    const error = this.open ? Math.log(this.open / wanted) : 0;
    const k = error > 0 ? PUPIL.light : PUPIL.dark;
    const decay = Math.exp(-k * t);
    const offset = (this.rate + k * error) * t;
    this.open = wanted * Math.exp((error + offset) * decay);
    this.rate = (this.rate - k * offset) * decay;
    const exposure = this.env.exposure * this.open;
    this.held = clamp(exposure * SHUTTER.gain, SHUTTER.least, SHUTTER.most);
    return exposure;
  }

  private meter(i: number, eye: Vector3, sun: Vector3) {
    const { env, field, facing, point, normal } = this;
    const reach = AHEAD[i] / Math.max(0.2, Math.hypot(facing.x, facing.z));
    const aside = reach * ASIDE[i] * this.loft;
    point.set(eye.x + facing.x * reach - facing.z * aside, 0, eye.z + facing.z * reach + facing.x * aside);
    point.y = field.height(point.x, point.z) + 0.3;
    const beam = luminance(env.sunColor.value);
    const sky = luminance(env.ambientUp.value);
    const above = luminance(env.probes.above(point.x, point.z, env.ambientUp.value, this.sky));
    const slope = Math.max(0, field.normal(point.x, point.z, normal, 2).dot(sun));
    const here = (this.hidden(point, sun) ? 0 : beam * slope) + above;
    this.seen[i] = here / (beam * Math.max(0.05, sun.y) + sky);
  }

  hidden(from: Vector3, sun = this.env.sunDir.value as Vector3) {
    const { field } = this;
    for (let d = 5; d < 1100; d *= 1.32) {
      const x = from.x + sun.x * d;
      const z = from.z + sun.z * d;
      if (Math.max(field.height(x, z), field.roof(x, z)) > from.y + sun.y * d) return true;
    }
    return false;
  }
}
