import * as THREE from 'three/webgpu';
import { shared, tsl, type N } from '../core/tsl';
import { clamp as clampN, DEG, lerp, saturate, smoothstep as stepN } from '../core/math';
import { luminance, Probes } from './probes';
import { paling } from './snowlight';
import { surroundings } from './surround';
import { HighCloud } from './highcloud';
import type { Assets } from './world';

const {
  acos, asin, atan, cameraPosition, clamp, dot, exp, float, Fn, fract, If, length, Loop, max, min, mix, normalize, pow,
  smoothstep, sqrt, texture, texture3D, vec2, vec3, vec4, output, positionWorld, diffuseColor, floor, sin, abs,
} = tsl;

interface Row {
  el: number;
  sun: number[];
  up: number[];
  toSun: number[];
  fromSun: number[];
}

interface SkyMeta {
  az: number;
  el: number;
  sun: number;
  lo: number;
  hi: number;
  scale: number;
  rows: Row[];
}

const SOLAR = 20;
const BALANCE = 0.64;
const SLOPES = 0.07;
const DUSK = { sky: 0.5, blue: 0.53, green: -0.02 };
const CLEAN = new THREE.Vector3(-0.034, 0.071, 0.187);
const SKY = 1.05;
const GROUND = { albedo: 0.86, lit: 0.6 };
const MOON = { azimuth: 196 * DEG, elevation: 41 * DEG, r: 0.1, g: 0.128, b: 0.185 };

interface Mood {
  s: number;
  azimuth: number;
  elevation: number;
  haze: number;
  exposure: number;
  night: number;
  aurora: number;
  cover: number;
}

const MOODS: Mood[] = [
  { s: 1860, azimuth: 247, elevation: 17.5, haze: 0.3, exposure: 0.26, night: 0, aurora: 0, cover: 0.86 },
  { s: 2250, azimuth: 246, elevation: 15.5, haze: 0.38, exposure: 0.28, night: 0, aurora: 0, cover: 0.84 },
  { s: 2700, azimuth: 245, elevation: 13.8, haze: 0.58, exposure: 0.28, night: 0, aurora: 0, cover: 0.8 },
  { s: 3150, azimuth: 244, elevation: 10.5, haze: 0.8, exposure: 0.31, night: 0, aurora: 0, cover: 0.74 },
  { s: 3480, azimuth: 243, elevation: 6.4, haze: 1, exposure: 0.45, night: 0, aurora: 0, cover: 0.62 },
  { s: 3900, azimuth: 246, elevation: 3.9, haze: 1.1, exposure: 0.75, night: 0.02, aurora: 0, cover: 0.5 },
  { s: 4520, azimuth: 254, elevation: 1.8, haze: 1, exposure: 2.1, night: 0.08, aurora: 0, cover: 0.42 },
  { s: 4560, azimuth: 254, elevation: 0.4, haze: 0.95, exposure: 4.6, night: 0.18, aurora: 0, cover: 0.36 },
  { s: 4600, azimuth: 254, elevation: -1, haze: 0.9, exposure: 7, night: 0.35, aurora: 0, cover: 0.3 },
  { s: 4640, azimuth: 246, elevation: -2.5, haze: 0.8, exposure: 9.6, night: 0.5, aurora: 0, cover: 0.25 },
  { s: 4690, azimuth: 246, elevation: -4.3, haze: 0.7, exposure: 9, night: 0.72, aurora: 0.04, cover: 0.18 },
  { s: 4750, azimuth: 246, elevation: -6.5, haze: 0.6, exposure: 7.4, night: 0.95, aurora: 0.12, cover: 0.12 },
  { s: 5000, azimuth: 247, elevation: -11, haze: 0.42, exposure: 10, night: 1, aurora: 1, cover: 0.05 },
];

const FIELDS = Object.keys(MOODS[0]) as (keyof Mood)[];
const direct = new THREE.Color();
const up = new THREE.Color();
const ground = new THREE.Color();
const wall = new THREE.Color();
const white = new THREE.Color();
const cleaned = new THREE.Vector3();
const plain = new THREE.Color();

const aim = (out: THREE.Vector3, azimuth: number, elevation: number) => out.set(
  Math.sin(azimuth) * Math.cos(elevation), Math.sin(elevation), -Math.cos(azimuth) * Math.cos(elevation),
);

const correct = (level: number, c: number, share: number, power: number) => lerp(1, clampN((level / Math.max(c, 1e-3)) ** power, 0.55, 2.6), share);

const pale = (sun: THREE.Color, balance: THREE.Vector3, out: THREE.Vector3) => {
  const grey = plain.setRGB(1 / balance.x, 1 / balance.y, 1 / balance.z);
  grey.multiplyScalar(luminance(sun) / luminance(grey));
  out.set(grey.r / Math.max(sun.r, 1e-6), grey.g / Math.max(sun.g, 1e-6), grey.b / Math.max(sun.b, 1e-6));
};

export class Environment {
  readonly highCloud = new HighCloud(this);
  readonly time = shared(0);
  readonly frame = shared(0);
  readonly sunDir = shared(new THREE.Vector3(0, 1, 0));
  readonly skyDir = shared(new THREE.Vector3(0, 1, 0));
  readonly sunEl = shared(10);
  readonly sunColor = shared(new THREE.Color());
  readonly haze = shared(0.5);
  readonly night = shared(0);
  readonly aurora = shared(0);
  readonly ambientUp = shared(new THREE.Color());
  readonly ambientHere = shared(new THREE.Color());
  readonly lamp = shared(1);
  private readonly ambient = [0, 1, 2, 3].map(() => shared(new THREE.Color()));
  private readonly fills = this.ambient.map((u: N) => u.value as THREE.Color);
  readonly waves = [0, 1, 2].map(() => shared(new THREE.Vector4(0, -1e4, 0, 0)));
  readonly waveGain = [0, 1, 2].map(() => shared(0));
  readonly sun = new THREE.DirectionalLight(0xffffff, 1);
  readonly mood: Mood = { ...MOODS[0] };
  glow: N = null;
  mirror: N = null;
  exposure = 1;
  tunnel = 0;
  shelter = 1;
  outside = false;
  readonly balance = new THREE.Vector3(1, 1, 1);
  private readonly table: THREE.Data3DTexture;

  constructor(private readonly meta: SkyMeta, data: ArrayBuffer, readonly noise: THREE.Texture, readonly probes: Probes) {
    const t = new THREE.Data3DTexture(new Uint16Array(data), meta.az, meta.el, meta.sun);
    t.format = THREE.RGBAFormat;
    t.type = THREE.HalfFloatType;
    t.minFilter = t.magFilter = THREE.LinearFilter;
    t.needsUpdate = true;
    this.table = t;
    this.setProgress(0);
  }

  static async load({ json, buffer, base }: Assets, noise: THREE.Texture) {
    const [meta, data, probes] = await Promise.all([
      json<SkyMeta>('data/skylight.json'),
      buffer('data/sky.bin'),
      Probes.load(base),
    ]);
    return new Environment(meta, data, noise, probes);
  }

  setProgress(s: number) {
    let i = 0;
    while (i < MOODS.length - 2 && MOODS[i + 1].s < s) i++;
    const a = MOODS[i];
    const b = MOODS[i + 1];
    const t = saturate((s - a.s) / (b.s - a.s));
    const m = this.mood;
    for (const k of FIELDS) m[k] = lerp(a[k], b[k], t);
    this.apply();
  }

  private row(key: 'sun' | 'up' | 'toSun' | 'fromSun', el: number, out: THREE.Color) {
    const { lo, hi, rows } = this.meta;
    const u = clampN(((el - lo) / (hi - lo)) * (rows.length - 1), 0, rows.length - 1.001);
    const i = Math.floor(u);
    const f = u - i;
    const p = rows[i][key];
    const q = rows[i + 1][key];
    return out.setRGB(lerp(p[0], q[0], f), lerp(p[1], q[1], f), lerp(p[2], q[2], f));
  }

  private skylight(key: 'up' | 'toSun' | 'fromSun', out: THREE.Color) {
    return this.row(key, this.mood.elevation, out).multiplyScalar(SOLAR);
  }

  apply() {
    const m = this.mood;
    const el = m.elevation * DEG;
    const az = m.azimuth * DEG;
    aim(this.skyDir.value, az, el);
    const moonlit = m.elevation < -0.8;
    if (moonlit) aim(this.sunDir.value, MOON.azimuth, MOON.elevation);
    else this.sunDir.value.copy(this.skyDir.value);
    this.sunEl.value = m.elevation;
    this.haze.value = m.haze;
    this.night.value = m.night;
    this.aurora.value = m.aurora;
    this.exposure = m.exposure * (1 - 0.62 * this.tunnel);
    this.lamp.value = m.exposure ** -0.62 * lerp(1, 0.26, stepN(1.5, 8, m.elevation));

    this.row('sun', m.elevation, direct);
    const fade = stepN(-0.6, 0.6, m.elevation);
    if (moonlit) {
      this.sun.color.setRGB(MOON.r, MOON.g, MOON.b);
      this.sun.intensity = stepN(-0.8, -7, m.elevation);
    } else {
      this.sun.color.copy(direct);
      this.sun.intensity = SOLAR * fade;
    }
    this.sunColor.value.copy(this.sun.color).multiplyScalar(this.sun.intensity);

    this.skylight('up', up);
    white.copy(direct).multiplyScalar(SOLAR * 0.12).add(up).lerp(direct, stepN(1, 3.2, m.elevation));
    const level = luminance(white);
    const share = stepN(-1.5, 1.5, m.elevation) * lerp(0.86, 1, stepN(3, 11, m.elevation));
    const last = stepN(0.15, 1.5, m.elevation);
    const dusk = stepN(3.9, 2.5, m.elevation) * last;
    const adaptation = BALANCE - 0.11 * stepN(7, 14, m.elevation);
    this.balance.set(correct(level, white.r, share, adaptation), correct(level, white.g, share, adaptation) * (1 - DUSK.green * dusk), correct(level, white.b, share, adaptation) * (1 + DUSK.blue * dusk));
    this.balance.multiply(cleaned.copy(CLEAN).multiplyScalar(stepN(10, 4.4, m.elevation) * stepN(1.6, 3, m.elevation)).addScalar(1));
    pale(this.sunColor.value, this.balance, paling.value as THREE.Vector3);
    const valley = stepN(3.7, 2.3, m.elevation) * last;
    const fill = 1 + DUSK.sky * stepN(7.5, 2.6, m.elevation) * last;
    up.multiplyScalar((1 + 0.25 * valley) * fill);
    const slopes = SOLAR * SLOPES * stepN(-0.5, 3, m.elevation) * (1 - 0.74 * valley);
    up.r += direct.r * slopes;
    up.g += direct.g * slopes;
    up.b += direct.b * slopes;
    up.r += 0.008 * m.night;
    up.g += 0.015 * m.night;
    up.b += 0.034 * m.night;
    this.ambientUp.value.copy(up);
    ground.copy(this.sunColor.value).multiplyScalar(Math.max(0, this.sunDir.value.y) * GROUND.lit).add(up).multiplyScalar(GROUND.albedo);
    const [above, below, toward, away] = this.fills;
    above.copy(up).multiplyScalar(SKY);
    below.copy(ground);
    ground.multiplyScalar(0.5);
    wall.copy(up).multiplyScalar(0.4 * m.night).add(ground);
    this.skylight('toSun', toward).multiplyScalar(fill).add(wall);
    this.skylight('fromSun', away).multiplyScalar(fill).add(wall);
    if (this.shelter < 1 && !this.outside) this.shade(lerp(0.5, 1, this.shelter));
  }

  stand(x: number, z: number) {
    this.probes.above(x, z, this.ambientUp.value, this.ambientHere.value);
  }

  private shade(share: number) {
    this.sun.intensity *= share;
    this.sunColor.value.multiplyScalar(share);
    this.ambientUp.value.multiplyScalar(share);
    for (const fill of this.fills) fill.multiplyScalar(share);
  }

  readonly surround = surroundings((dir) => this.lit(dir, positionWorld).div(Math.PI));

  readonly lit = (dir: N, place: N): N => this.probes.reach(dir, place, this.around(dir), dot(this.ambientUp, vec3(0.2126, 0.7152, 0.0722)));

  readonly around = Fn(([dir]: N[]) => {
    const [above, below, toward, away] = this.ambient;
    const flat = normalize(dir.xz.add(vec2(1e-5, 0)));
    const facing = dot(flat, normalize(this.skyDir.xz)).mul(0.5).add(0.5);
    const y2 = dir.y.mul(dir.y);
    return mix(away, toward, facing).mul(y2.oneMinus()).add(dir.y.greaterThan(0).select(above, below).mul(y2));
  });

  readonly skyRadiance = Fn(([dir]: N[]) => {
    const { az, el, sun, lo, hi, scale } = this.meta;
    const flat = normalize(dir.xz.add(vec2(1e-5, 0)));
    const toward = normalize(this.skyDir.xz);
    const a = acos(clamp(dot(flat, toward), -1, 1)).div(Math.PI);
    const e = asin(clamp(dir.y, -1, 1)).div(Math.PI / 2);
    const v = e.greaterThanEqual(0).select(sqrt(abs(e)), sqrt(min(abs(e).div(0.35), 1)).negate());
    const uvw = vec3(
      a.mul(az - 1).add(0.5).div(az),
      v.mul(0.5).add(0.5).mul(el - 1).add(0.5).div(el),
      clamp(this.sunEl.sub(lo).div(hi - lo), 0, 1).mul(sun - 1).add(0.5).div(sun),
    );
    return (texture3D(this.table, uvw, float(0)) as N).rgb.mul(SOLAR / scale);
  });

  private readonly stars = Fn(([dir]: N[]) => {
    const total = vec3(0).toVar();
    for (const [scale, density, gain] of [[129, 0.084, 1.22], [201, 0.12, 0.71], [309, 0.17, 0.32]] as const) {
      const p = dir.mul(scale);
      const cell = floor(p);
      const h = fract(sin(vec3(
        dot(cell, vec3(127.1, 311.7, 74.7)),
        dot(cell, vec3(269.5, 183.3, 246.1)),
        dot(cell, vec3(113.5, 271.9, 124.6)),
      )).mul(43758.5453));
      const offset = fract(p).sub(h.mul(0.66).add(0.17));
      const d = dot(offset, offset);
      const on = fract(h.x.mul(91.7).add(h.y.mul(47.3))).lessThan(density);
      const twinkle = sin(this.time.mul(h.z.mul(5).add(2)).add(h.x.mul(40))).mul(0.07).add(0.93);
      const tint = mix(vec3(0.48, 0.68, 1.0), vec3(1.0, 0.75, 0.48), h.y);
      const core = exp(d.mul(-163));
      const light = scale === 129 ? core.add(exp(d.mul(-43)).mul(0.053)) : core;
      total.addAssign(on.select(tint.mul(light).mul(twinkle).mul(gain).mul(h.z.pow2().pow2().pow2().mul(3.6).add(0.22)), vec3(0)));
    }
    const band = dot(dir, normalize(vec3(0.16, 0.68, 0.74)));
    const cloud = texture(this.noise, dir.xz.div(abs(dir.y).add(0.7)).mul(0.9)).rg as N;
    const milky = exp(band.mul(band).mul(-44)).mul(cloud.x.mul(1.4).sub(0.25).max(0)).mul(cloud.y.mul(0.7).add(0.5));
    return total.mul(1.5).add(vec3(0.55, 0.62, 0.9).mul(milky).mul(0.059));
  });

  // Integrate through an optically thin folded sheet. One unit is 100 km.
  // The turn of the sheet sets both the visible arc and its extra
  // brightness where the line of sight grazes a fold.
  private readonly curtains = Fn(([dir, jitter]: N[]) => {
    const sum = vec3(0).toVar();
    If(dir.y.greaterThan(0.04), () => {
      const t = this.time;
      const plane = dir.xz.add(vec2(0.13, 0.065).mul(dir.y));
      const az = atan(plane.y, plane.x).add(0.23);
      const bow = sin(az.mul(5.1).add(t.mul(0.123))).mul(0.095).add(sin(az.mul(8.6).sub(t.mul(0.17))).mul(0.044));
      const slope = dir.y.div(max(length(plane), 0.001)).mul(bow.add(0.926));
      const orbit = az.sub(0.125).add(sin(t.mul(0.22)).mul(0.07));
      const skew = sin(t.mul(0.203)).mul(0.044).add(0.535);
      const thread = texture(this.noise, vec2(az.mul(0.62).sub(t.mul(0.013)), t.mul(0.006))).level(1.2) as N;
      const stream = texture(this.noise, vec2(az.mul(0.094).add(t.mul(0.009)), t.mul(0.004))).level(1.55) as N;
      const rays = thread.g.sub(0.5).mul(0.79).add(stream.r.sub(0.5).mul(0.47)).add(1);
      const depth = stream.b.sub(0.5).mul(0.145).add(2.73);
      const start = jitter.sub(0.5).mul(0.025).add(1.14);
      const steps = 23;
      const step = 3.37 / steps;
      const last = float(-0.85).toVar();
      Loop(steps, ({ i }: N) => {
        const r = start.add(float(i).mul(step));
        const u = orbit.sub(r.sub(2.8).mul(skew));
        const twist = sin(u.mul(3.64).add(sin(t.mul(0.1)).mul(0.02))).mul(1.04)
          .add(sin(u.mul(7.14).add(t.mul(0.16)).add(0.44)).mul(0.23))
          .add(sin(u.mul(11.8).sub(t.mul(0.12)).add(0.91)).mul(0.13));
        const away = r.sub(depth).add(twist);
        // Integrate a smooth density profile over the whole segment.
        // A single point sample misses thin folds as they turn edge-on.
        const lo = min(last, away);
        const hi = max(max(last, away), lo.add(0.0005));
        const band = smoothstep(-0.22, 0.22, hi).sub(smoothstep(-0.22, 0.22, lo)).mul(0.298).div(hi.sub(lo));
        const span = away.sub(last);
        const mid = r.sub(clamp(away.mul(span).add(0.00125).div(span.pow2().add(0.0025)), 0, 1).mul(step));
        const wave = sin(u.mul(5.1).sub(t.mul(0.34))).mul(0.29).add(0.83)
          .mul(sin(az.mul(7.8).sub(t.mul(0.37)).add(0.26)).mul(0.24).add(0.93));
        // Green oxygen emission near the base, faint red higher up.
        // Include the drop of the horizon when looking across the valley.
        const h = slope.mul(mid).add(mid.pow2().mul(0.00785));
        const edge = h.sub(1.095);
        const fringe = exp(edge.mul(11.7).pow2().negate());
        const rise = smoothstep(0.91, 1.15, h).mul(exp(edge.max(0).mul(-3.45)));
        const halo = exp(h.sub(1.29).mul(2.1).pow2().negate());
        const green = fringe.mul(0.87).add(rise.mul(0.64)).mul(rays).add(halo.mul(0.145));
        const red = exp(h.sub(1.96).mul(1.74).pow2().negate()).mul(rays);
        const light = vec3(0.117, 1, 0.26).mul(green).add(vec3(0.068, 0.016, 0.053).mul(red));
        sum.addAssign(light.mul(wave).mul(band).mul(step));
        last.assign(away);
      });
      sum.assign(sum.mul(5.3).div(sum.mul(3.45).add(1)).mul(smoothstep(0.04, 0.22, dir.y))
        .mul(smoothstep(2.7, 1.25, abs(az))).mul(0.176));
    });
    return sum;
  });

  readonly solarDisc = Fn(([dir]: N[]) => {
    const disc = smoothstep(0.99994, 0.999972, dot(dir, this.sunDir));
    return this.sunColor.mul(disc.mul(mix(260, 9, this.night)));
  });

  readonly heavens = Fn(([dir, jitter]: N[]) => {
    const base = this.skyRadiance(dir).toVar();
    const blue = base.b.sub(base.r).max(0).mul(smoothstep(2, 11.7, this.sunEl));
    // Keep a blue zenith as the green channel rolls into the film shoulder.
    base.addAssign(vec3(0.035, -0.108, 0.045).mul(blue));
    const c = dot(dir, this.sunDir);
    base.addAssign(this.sunColor.mul(pow(max(c, 0), 900).mul(1.2).add(pow(max(c, 0), 90).mul(0.06)).mul(this.haze)));
    If(this.night.greaterThan(0.02), () => {
      const clear = smoothstep(-0.02, 0.25, dir.y).mul(this.night);
      base.addAssign(vec3(0.0010, 0.0021, 0.0052).mul(this.night).mul(dir.y.max(0).oneMinus().mul(0.8).add(0.5)));
      const horizon = exp(dir.y.max(0).mul(-4.6));
      base.addAssign(vec3(0.005, 0.009, 0.019).mul(horizon).mul(this.night.pow2()));
      base.addAssign(this.stars(dir).mul(clear).mul(0.071));
      If(this.aurora.greaterThan(0.01), () => {
        base.addAssign(this.curtains(dir, jitter).mul(this.aurora).mul(0.075));
      });
    });
    return base;
  });

  readonly aureole = Fn(([dir]: N[]) => {
    const angle = acos(clamp(dot(dir, this.sunDir), -1, 1)).div(DEG);
    const lobe = exp(angle.div(-1.3)).mul(1.4).add(exp(angle.div(-7)).mul(0.3)).add(exp(angle.div(-24)).mul(0.015));
    return this.sunColor.mul(lobe).mul(this.haze.mul(0.6).add(0.45)).mul(this.night.oneMinus());
  });

  readonly aerial = (color: N, world: N) => this.aerialFrom(cameraPosition, color, world);

  readonly aerialFrom = Fn(([eye, color, world]: N[]) => {
    const ray = world.sub(eye);
    const d = length(ray).max(0.01);
    const dir = ray.div(d);
    // Integrate an exponential layer over the actual sight line. The high
    // faces stay clear above the valley even when they share a screen depth.
    const h0 = max(eye.y.sub(1150), 0).div(1080);
    const h1 = max(world.y.sub(1150), 0).div(1080);
    const dh = h1.sub(h0);
    const flat = abs(dh).lessThan(0.002);
    const mean = flat.select(exp(h0.negate()), exp(h0.negate()).sub(exp(h1.negate())).div(flat.select(1, dh)));
    const winter = smoothstep(5.5, 15, this.sunEl);
    const mist = d.mul(mean).mul(this.haze.mul(0.000105).add(winter.mul(0.000115)));
    const air = d.mul(vec3(0.000006, 0.000014, 0.000026));
    const T = exp(air.add(mist).negate());
    // A short path scatters skylight from above the bright horizon. At
    // great distance converge to the radiance of the sky behind the peak.
    const clear = winter.mul(exp(d.div(-10500)));
    const up = normalize(vec3(dir.x, max(dir.y, clear.mul(0.068).add(0.012)), dir.z));
    const glow = this.skyRadiance(up).add(this.aureole(dir));
    const night = vec3(0.0010, 0.0020, 0.0046).mul(this.night);
    return color.mul(T).add(glow.add(night).mul(T.oneMinus()));
  });

  readonly wave = Fn(([world]: N[]) => {
    const sum = vec3(0).toVar();
    this.waves.forEach((w: N, i) => {
      const d = length(world.sub(w.xyz));
      const edge = d.sub(w.w);
      const ring = exp(edge.mul(edge).mul(-0.018)).add(smoothstep(0, -46, edge).mul(smoothstep(-90, -20, edge)).mul(0.25).mul(this.night));
      sum.addAssign(vec3(1.0, 0.62, 0.26).mul(ring).mul(this.waveGain[i]));
    });
    return sum;
  });

  fogNode() {
    return Fn(() => {
      const c = (output as N).rgb.toVar();
      const albedo = (diffuseColor as N).rgb;
      if (this.glow) c.addAssign(albedo.mul(this.glow(positionWorld)));
      c.addAssign(albedo.mul(this.wave(positionWorld)));
      return vec4(this.aerial(c, positionWorld), (output as N).a);
    })();
  }
}
