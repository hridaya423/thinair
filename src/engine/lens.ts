import { Vector2 } from 'three/webgpu';
import { clamp, saturate, smoothstep as rise } from '../core/math';
import { tsl, type N } from '../core/tsl';

const { cos, dot, exp, floor, Fn, fract, If, length, max, mix, sin, smoothstep, step, uniform, vec2, vec3, vec4 } = tsl;

const GHOSTS = [
  [-0.32, 0.013, 0.6, [1, 0.72, 0.2]],
  [0.38, 0.0085, 1.7, [0.12, 1, 0.5]],
  [0.62, 0.021, 0.32, [0.2, 0.7, 0.95]],
  [1.18, 0.06, 0.09, [1, 0.6, 0.4]],
  [1.52, 0.011, 0.9, [0.35, 0.95, 0.85]],
  [2.05, 0.15, 0.06, [0.55, 1, 0.8]],
] as const;

const SPLIT = 0.012;
const DRY = 0.45;
const TUMBLE = 6.5;
const TINT = vec3(-0.46, -0.34, -0.26);
const DROPS = { from: 4, range: 12 };

export class Lens {
  readonly wet = uniform(0);
  readonly splash = uniform(0);
  readonly cake = uniform(0);
  readonly roll = uniform(0);
  readonly hit = uniform(new Vector2(0.86, 0.5));
  private age = 0;

  clear() {
    this.age = this.roll.value = 0;
    this.cake.value = this.wet.value = 0;
  }

  bury(seed: number, side = 0) {
    if (!side) {
      this.cake.value = 0;
      return;
    }
    this.age = this.roll.value = 0;
    this.hit.value.x = 0.86 * side;
    this.cake.value = this.wet.value = 1;
    this.scatter(seed);
  }

  strike(force: number, seed: number) {
    if (force <= DROPS.from) return;
    this.wet.value = Math.max(this.wet.value as number, saturate((force - DROPS.from) / DROPS.range));
    this.scatter(seed);
  }

  shed(dt: number, flow: number, tumbling: boolean) {
    const step = clamp(flow, 0, 0.05);
    if (tumbling) {
      this.age += step;
      this.roll.value += clamp(dt, 0, 0.05) * TUMBLE;
      this.cake.value = 1 - rise(0.12, 0.64, this.age);
    } else this.cake.value = 0;
    this.wet.value = Math.max(0, (this.wet.value as number) - step * DRY);
  }

  private scatter(seed: number) {
    this.splash.value = (seed * 7.31) % 97;
  }

  readonly drops = Fn(([at, aspect, noise]: N[]) => {
    const out = vec3(0).toVar();
    If(this.wet.greaterThan(0.004), () => {
      const film = noise.sample(at.mul(vec2(aspect, 1)).mul(0.28).add(this.splash)).level(0).rg.sub(0.5);
      for (const [grid, most, seed] of [[3.4, 0.3, 3.1], [8, 0.34, 8.7]] as const) {
        const p = at.mul(vec2(aspect, 1)).mul(grid);
        const cell = floor(p);
        const h = fract(sin(vec3(dot(cell, vec2(127.1, 311.7)), dot(cell, vec2(269.5, 183.3)), dot(cell, vec2(419.2, 371.9))).add(this.splash.add(seed))).mul(43758.5453));
        const centre = h.yz.mul(0.27).add(0.315).add(vec2(0, this.wet.oneMinus().mul(h.z).mul(0.1)));
        const rim = smoothstep(0.18, 0.42, length(centre.add(cell).div(grid).sub(vec2(aspect, 1).mul(0.5))));
        const dry = h.x.add(rim.oneMinus().mul(grid < 5 ? 0.48 : 0.23));
        const size = smoothstep(dry, dry.add(0.28), this.wet).mul(h.z.mul(0.47).add(0.23)).mul(most).mul(step(h.x, 0.42));
        const from = fract(p).sub(centre).add(film.mul(size).mul(0.38));
        const d = length(from.mul(vec2(1.14, 0.97))).div(max(size, 1e-3));
        const slope = from.y.div(max(size, 1e-3)).add(film.x);
        const wet = smoothstep(1.19, 0.28, d).mul(rim.mul(0.84).add(0.16));
        const edge = smoothstep(-0.1, 0.55, slope);
        out.addAssign(vec3(from.div(vec2(aspect, 1).mul(grid)).mul(wet).mul(-0.24), wet.mul(edge.mul(0.48).add(0.49))));
      }
    });
    return out;
  });

  readonly caked = Fn(([at, aspect, level, noise]: N[]) => {
    const out = vec4(0).toVar();
    If(this.cake.greaterThan(0.004), () => {
      const q = at.sub(0.5).mul(vec2(aspect.mul(this.hit.x), 1));
      const wind = this.cake.oneMinus();
      const lift = smoothstep(0.72, 0, this.roll);
      const p = q.sub(vec2(wind.mul(0.28), wind.mul(0.13))).add(this.splash);
      const sample = (scale: number) => noise.sample(p.mul(scale)).level(0).rgb;
      const pile = sample(0.055);
      const chips = sample(0.38);
      const ice = sample(2.3);
      const x = q.x.add(pile.r.sub(0.5).mul(0.42));
      const y = q.y.add(pile.g.sub(0.5).mul(0.3));
      const split = y.add(x.mul(0.29)).sub(x.add(0.22).abs().mul(0.46)).add(0.01);
      const lower = split.sub(wind.mul(0.59)).min(x.add(y.mul(0.29)).add(0.46).sub(wind.mul(1.1)));
      const upper = split.negate().sub(wind.mul(1.05)).min(x.sub(y.mul(0.42)).add(0.33).sub(wind.mul(0.87)));
      const lip = x.sub(y.mul(0.15)).sub(0.43).sub(wind.mul(0.38));
      const front = max(max(lower, upper), lip).min(x.add(0.62).sub(lift.mul(1.25)));
      const streak = noise.sample(vec2(p.x.sub(p.y.mul(0.56)).add(pile.g.mul(0.023)).mul(0.76), p.y.mul(0.09))).level(0).r;
      const clumps = pile.r.sub(0.46).mul(0.84).add(streak.sub(0.5).mul(0.25)).sub(wind.mul(0.18));
      const edge = chips.r.sub(0.5).mul(0.46).add(ice.r.sub(0.5).mul(0.09));
      const depth = front.sub(0.08).min(clumps).add(edge).toVar();
      const down = dot(at.sub(0.5), vec2(sin(this.roll), cos(this.roll)));
      const thick = depth.mul(3.6).add(down.mul(0.48)).add(pile.b.mul(0.42)).max(0);
      const grit = ice.g.sub(0.5).mul(0.1).add(1);
      const smear = smoothstep(0.44, 0.77, streak).mul(0.36).add(smoothstep(0.72, 0.86, ice.r).mul(0.56));
      const film = smoothstep(-0.27, 0.13, front).mul(smear);
      const alpha = mix(film, 0.99, smoothstep(-0.041, 0.088, depth)).mul(smoothstep(0, 0.24, this.cake));
      out.assign(vec4(exp(thick.mul(TINT)).mul(grit).mul(level).mul(1.23), alpha));
    });
    return out;
  });

  readonly flare = Fn(([at, sun, aspect, low]: N[]) => {
    const wide = vec2(aspect, 1);
    const p = at.sub(0.5).mul(wide);
    const s = sun.sub(0.5).mul(wide);
    const sum = vec3(0).toVar();
    for (const [along, size, gain, tint] of GHOSTS) {
      const pane = (k: number) => {
        const d = length(p.sub(s.mul((1 - along) * k)));
        return smoothstep(size, size * 0.72, d).mul(smoothstep(0, size, d).mul(0.7).add(0.3));
      };
      sum.addAssign(vec3(pane(1 - SPLIT), pane(1), pane(1 + SPLIT)).mul(vec3(...tint)).mul(gain));
    }
    sum.mulAssign(smoothstep(0.04, 0.3, length(s)).mul(0.011));
    const away = p.sub(s);
    const r = length(away);
    const smear = (x: number, y: number, width: number, fall: number) => {
      const cross = dot(away, vec2(x, y)).div(r.mul(0.054).add(width));
      return exp(cross.mul(cross).add(r.mul(fall)).negate());
    };
    const streaks = smear(0.035, 1, 0.005, 9).mul(0.12).add(smear(0.87, -0.49, 0.017, 16).mul(0.23))
      .add(smear(0.43, 0.9, 0.003, 11).mul(0.066));
    const veil = exp(length(away.add(s.mul(0.09)).mul(vec2(3.9, 5.2))).negate());
    const spill = exp(r.mul(-4)).mul(low).mul(0.075);
    sum.addAssign(vec3(1, 0.98, 0.92).mul(streaks.add(veil.mul(0.066)))).addAssign(vec3(1, 0.5, 0.16).mul(spill));
    return sum;
  });
}
