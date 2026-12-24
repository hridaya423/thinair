import * as THREE from 'three/webgpu';
import { smoothstep as ease } from '../core/math';
import { tsl, type N } from '../core/tsl';
import { Runout } from './avalanche/runout';
import type { Environment } from './env';
import type { Terrain } from './terrain';

const {
  abs, Break, clamp, dot, exp, float, Fn, fract, If, instanceIndex, length, Loop, max, min, mix, normalize,
  OnBeforeFrameUpdate, pow, screenCoordinate, select, sin, smoothstep, sqrt, texture, texture3D, textureStore, uniform, uv, uvec3, vec2, vec3, vec4,
} = tsl;

const CLOUD_LO = 1345;
const CLOUD_HI = 1625;

const NOISE = 96;
const MAP = 512;
const SPAN = 4096;
const DEEP = 32;
const SIGMA = 0.062;
const DIVE = [-250, 1386, -702] as const;
const TOWARD_SUN = Array.from({ length: 9 }, (_, i) => 12 * 1.75 ** i);
const UPWARD = [14, 36, 72, 124];
const WIND = [0.92, 0.39] as const;
const VALLEY = [80, 210, 420, 710, 1090, 1580, 2200, 3030];

export class CloudSea {
  readonly cover = uniform(1);
  readonly runout: Runout;
  private readonly shape: THREE.Data3DTexture;
  private readonly ground: THREE.DataTexture;
  private readonly inverse = uniform(new THREE.Matrix4());
  private readonly world = uniform(new THREE.Matrix4());
  private readonly eye = uniform(new THREE.Vector3());
  private readonly frame = uniform(0);
  private readonly slice = uniform(0, 'uint');
  private readonly wide: number;
  private readonly volume: THREE.Storage3DTexture;
  readonly relight: THREE.ComputeNode;
  private readonly lastSun = new THREE.Vector3();
  private depth: N;

  constructor(private readonly env: Environment, private readonly terrain: Terrain, data: ArrayBuffer, private readonly steps: number, private readonly rich: boolean) {
    const bytes = NOISE ** 3 * 4;
    const t = new THREE.Data3DTexture(new Uint8Array(data, 0, bytes), NOISE, NOISE, NOISE);
    t.minFilter = t.magFilter = THREE.LinearFilter;
    t.wrapS = t.wrapT = t.wrapR = THREE.RepeatWrapping;
    t.needsUpdate = true;
    this.shape = t;
    this.runout = new Runout(env, terrain, t, steps);
    const floor = new Uint16Array(data, bytes, MAP * MAP * 2).slice();
    const pitch = SPAN / MAP;
    for (let i = 0; i < MAP; i++) {
      const x = SPAN / 2 - (i + 0.5) * pitch;
      const gap = ease(148, 191, x) * ease(304, 269, x);
      if (!gap) continue;
      const z = -712 + 0.155 * (x - 234) - 0.19 * Math.max(0, 212 - x) + 0.31 * Math.max(0, x - 260);
      for (let j = 0; j < MAP; j++) {
        const across = (j + 0.5) * pitch - SPAN / 2 - z;
        const lift = gap * ease(24, 6, Math.abs(across));
        if (!lift) continue;
        const k = (j * MAP + i) * 2;
        floor[k] = THREE.DataUtils.toHalfFloat(THREE.DataUtils.fromHalfFloat(floor[k]) + 16 * lift);
      }
    }
    const g = new THREE.DataTexture(floor, MAP, MAP, THREE.RGFormat, THREE.HalfFloatType);
    g.minFilter = g.magFilter = THREE.LinearFilter;
    g.needsUpdate = true;
    this.ground = g;
    this.wide = rich ? 192 : 128;
    const v = new THREE.Storage3DTexture(this.wide, DEEP, this.wide);
    v.type = THREE.HalfFloatType;
    v.minFilter = v.magFilter = THREE.LinearFilter;
    v.generateMipmaps = false;
    this.volume = v;
    this.relight = this.lighting();
  }

  readonly at = (p: N) => this.density(p, this.coarse(p), float(0.4));

  private readonly cell = (p: N) => vec3(p.x.div(SPAN).add(0.5), p.y.sub(CLOUD_LO).div(CLOUD_HI - CLOUD_LO), p.z.div(SPAN).add(0.5));

  private readonly within = (p: N) => smoothstep(SPAN * 0.49, SPAN * 0.46, max(abs(p.x), abs(p.z)));

  private lighting() {
    const { env, wide, slice } = this;
    return Fn(() => {
      const cell = uvec3(instanceIndex.mod(wide), slice, instanceIndex.div(wide));
      const p = vec3(cell).add(0.5).div(vec3(wide, DEEP, wide)).sub(vec3(0.5, 0, 0.5)).mul(vec3(SPAN, CLOUD_HI - CLOUD_LO, SPAN)).add(vec3(0, CLOUD_LO, 0));
      const depthAlong = (dir: N, stops: number[]) => {
        const sum = float(0).toVar();
        stops.forEach((t, i) => {
          const q = p.add(dir.mul(t));
          sum.addAssign(this.density(q, this.coarse(q), float(0)).mul(t - (stops[i - 1] ?? 0)));
        });
        return sum.mul(SIGMA);
      };
      textureStore(this.volume, cell, vec4(
        depthAlong(env.sunDir, TOWARD_SUN), depthAlong(vec3(0, 1, 0), UPWARD), this.coarse(p), this.terrain.sunlit(p),
      )).toWriteOnly();
    })().compute(wide * wide);
  }

  private refresh(renderer: THREE.WebGPURenderer) {
    const sun = this.env.sunDir.value;
    for (let left = this.lastSun.distanceToSquared(sun) > 0.001 ? DEEP : 1; left; left--) {
      this.slice.value = (this.slice.value + 1) % DEEP;
      renderer.compute(this.relight);
    }
    this.lastSun.copy(sun);
  }

  private readonly flow = () => vec2(...WIND).mul(this.env.time.mul(2.2));

  private readonly advect = (p: N) => {
    const wind = this.flow();
    return p.sub(vec3(wind.x, this.env.time.mul(0.15), wind.y));
  };

  private readonly coarse = Fn(([p]: N[]) => {
    const { env } = this;
    const flow = this.flow();
    const slow = texture(env.noise, p.xz.sub(flow).div(5200).add(vec2(0.31, 0.07)), 0).r;
    const mid = texture(env.noise, p.xz.sub(flow.mul(1.5)).div(1500).add(vec2(0.17, 0.53)), 0).r;
    const bank = texture(env.noise, p.xz.sub(flow).div(vec2(3100, 2300)).add(vec2(0, 0.63)), 0).r;
    const billow = smoothstep(0.46, 0.59, slow);
    const top = slow.mul(60).add(mid.sub(0.5).mul(mix(12, 160, billow))).add(billow.mul(43)).add(1452);
    const h = clamp(p.y.sub(CLOUD_LO).div(top.sub(CLOUD_LO)), 0, 1);

    const uvMap = p.xz.div(SPAN).add(0.5);
    const inside = smoothstep(0.5, 0.44, max(abs(uvMap.x.sub(0.5)), abs(uvMap.y.sub(0.5))));
    const land = texture(this.ground, uvMap, 0).rg;
    const wall = mix(float(1150), land.g, inside);
    const hug = smoothstep(-30, 70, wall.sub(p.y)).mul(inside);
    const dive = length(p.sub(vec3(...DIVE)).div(vec3(210, 40, 130)));

    const drift = vec3(flow.x, env.time.mul(0.15), flow.y);
    const warp = texture3D(this.shape, p.sub(drift).div(vec3(430, 300, 430)), 0).a.sub(0.5);
    const q = p.sub(drift).add(vec3(warp.mul(140), warp.mul(60), warp.mul(-110)));
    const mass = texture3D(this.shape, q.div(vec3(925, 330, 635)), 0).r;
    const layers = sin(p.y.div(11).add(slow.mul(38)).add(mid.mul(7)).add(warp.mul(5))).mul(0.62).mul(billow.mul(0.8).oneMinus());
    const holes = smoothstep(0.55, 0.68, bank).mul(smoothstep(0.42, 0.56, mid)).mul(2.1).mul(smoothstep(0.42, 1, this.cover));
    const profile = smoothstep(0, 0.14, h).mul(smoothstep(1, mix(0.87, 0.53, billow), h));
    return profile.mul(1.39).add(mass.sub(0.5).mul(mix(0.38, 3.8, billow))).add(bank.sub(0.5).mul(mix(0.94, 3.25, billow))).add(hug.mul(0.42)).add(layers).sub(holes)
      .sub(mix(2.3, 0.72, this.cover)).sub(smoothstep(0.42, 0.14, this.cover).mul(1.8)).add(smoothstep(1, 0.3, dive).mul(1.3));
  });

  private readonly density = Fn(([p, base, lod]: N[]) => {
    const flow = this.flow();
    const q = this.advect(p);
    const d = float(0).toVar();
    If(base.greaterThan(-0.45), () => {
      const above = p.y.sub(texture(this.ground, p.xz.div(SPAN).add(0.5), 0).r);
      const shore = smoothstep(120, 14, above).mul(this.within(p)).mul(smoothstep(CLOUD_LO, CLOUD_HI, this.eye.y));
      const puff = texture3D(this.shape, q.div(vec3(1010, 214, 410)), 0);
      const crisp = smoothstep(0.4, 0.72, puff.a).mul(shore.mul(0.85).oneMinus());
      d.assign(base.add(puff.g.sub(0.5).mul(mix(0.08, 1.67, crisp))).add(puff.b.sub(0.56).mul(shore).mul(1.5)));
      const rim = clamp(abs(d).mul(2), 0, 1).oneMinus().toVar();
      const patch = float(1).toVar();
      If(lod.greaterThan(0.02).and(rim.greaterThan(0).or(lod.greaterThan(0.75))), () => {
        const close = smoothstep(0.72, 1, lod);
        const sweep = q.sub(vec3(flow.x, 0, flow.y).mul(0.64));
        const knob = texture3D(this.shape, vec3(sweep.x, sweep.y.add(sweep.z.mul(0.19)), sweep.z).div(vec3(236, 82, 118)), 0);
        d.addAssign(knob.g.sub(0.61).mul(crisp).add(knob.b.sub(0.5).mul(0.95)).mul(rim).mul(lod.mul(0.6).add(0.4)));
        const shred = clamp(knob.b.mul(1.4).add(knob.a).sub(1.02).mul(3.4), 0, 1.68);
        patch.assign(mix(1, shred, close));
        if (this.rich) {
          const along = q.x.mul(WIND[0]).add(q.z.mul(WIND[1]));
          const across = q.z.mul(WIND[0]).sub(q.x.mul(WIND[1]));
          const torn = texture3D(this.shape, vec3(along.div(300), q.y.add(along.mul(0.12)).div(105), across.div(120)), 0).b;
          d.addAssign(torn.sub(0.52).mul(1.7).mul(rim).mul(crisp.oneMinus().mul(0.8).add(0.2)));
          If(lod.greaterThan(0.75), () => {
            const micro = texture3D(this.shape, q.sub(vec3(flow.x, 0, flow.y)).add(vec3(knob.a.mul(14), 0, 0)).div(vec3(27, 19, 27)), 0);
            d.addAssign(micro.b.sub(0.55).mul(0.55).add(micro.g.sub(0.5).mul(0.3)).mul(rim).mul(smoothstep(0.75, 1, lod)));
            const streak = clamp(torn.mul(1.5).add(micro.b.mul(1.2)).sub(0.75).mul(2.2), 0.12, 2.4);
            patch.mulAssign(mix(1, streak, close));
          });
        }
      });
      const clear = mix(1, smoothstep(-4, 16, above), this.within(p));
      d.assign(clamp(d.mul(mix(1.3, 3.2, crisp)), 0, 1).mul(patch).mul(clear).mul(shore.mul(-0.72).add(1)));
    });
    return d;
  });

  private readonly phase = (mu: N, g: number) => float((1 - g * g) / (4 * Math.PI)).div(pow(float(1 + g * g).sub(mu.mul(2 * g)).max(1e-3), 1.5));

  private readonly haze = Fn(([dir, reach, jitter]: N[]) => {
    const { env, eye } = this;
    const scatter = vec3(0).toVar();
    const through = float(1).toVar();
    const low = eye.y.add(min(dir.y, 0).mul(min(reach, VALLEY[VALLEY.length - 1])));
    If(low.lessThan(1280).and(reach.greaterThan(VALLEY[0])), () => {
      const flow = this.flow();
      const shade = env.ambientUp.mul(vec3(0.38, 0.43, 0.5));
      const sun = env.sunColor.mul(this.phase(dot(dir, env.sunDir), 0.64)).mul(0.19);
      const column = vec2(0).toVar();
      for (let i = 1; i < VALLEY.length; i++) {
        const start = VALLEY[i - 1];
        const span = clamp(reach.sub(start), 0, VALLEY[i] - start);
        const p = eye.add(dir.mul(span.mul(0.5).add(start)));
        const q = p.sub(vec3(flow.x, 0, flow.y));
        const noise = texture3D(this.shape, q.div(vec3(940, 330, 720)), 0);
        const top = noise.r.sub(0.5).mul(115).add(1200);
        const layer = smoothstep(21, -32, p.y.sub(top)).mul(noise.g.add(0.48));
        column.addAssign(vec2(1, this.terrain.sunlit(p)).mul(layer).mul(span));
      }
      through.assign(exp(column.x.mul(env.haze).mul(-0.00083)));
      const beam = column.y.div(column.x.max(0.01));
      scatter.assign(shade.add(sun.mul(beam)).mul(through.oneMinus()));
    });
    if (this.rich) {
      const steps = this.steps >= 56 ? 11 : 9;
      const far = min(reach, 1100);
      const mu = dot(dir, env.sunDir);
      const lobe = this.phase(mu, 0.72).add(this.phase(mu, 0.35).mul(0.6));
      const shafts = float(0).toVar();
      Loop(steps, ({ i }: N) => {
        const u = float(i).add(jitter).div(steps);
        const t = u.mul(u).mul(far);
        const p = eye.add(dir.mul(t));
        const sigma = exp(max(p.y.sub(1150), 0).div(-650));
        shafts.addAssign(this.terrain.sunlit(p).mul(sigma).mul(u.mul(2 / steps).mul(far)).mul(exp(t.mul(-0.0011))));
      });
      scatter.addAssign(env.sunColor.mul(lobe).mul(shafts).mul(env.haze).mul(0.000055));
    }
    return vec4(scatter, through);
  });

  fragment(depth: N) {
    this.depth = depth;
    const rayFor = Fn(([q]: N[]) => {
      const clip = vec4(q.x.mul(2).sub(1), q.y.oneMinus().mul(2).sub(1), 0.5, 1);
      const v = this.inverse.mul(clip);
      return this.world.mul(vec4(normalize(v.xyz.div(v.w)), 0)).xyz;
    });
    return Fn(() => {
      OnBeforeFrameUpdate(({ renderer }: { renderer: THREE.WebGPURenderer }) => this.refresh(renderer));
      const { env, eye } = this;
      const q = uv();
      const z = depth.sample(q).r;
      const clip = this.inverse.mul(vec4(q.x.mul(2).sub(1), q.y.oneMinus().mul(2).sub(1), z, 1));
      const sky = z.lessThanEqual(0);
      const reach = select(sky, float(60000), length(clip.xyz.div(clip.w)));
      const dir = normalize(rayFor(q));
      const inv = float(1).div(select(abs(dir.y).lessThan(1e-4), float(1e-4), dir.y));
      const ta = float(CLOUD_LO).sub(eye.y).mul(inv);
      const tb = float(CLOUD_HI).sub(eye.y).mul(inv);
      const t0 = max(min(ta, tb), 0);
      const t1 = min(max(ta, tb), reach);
      const jitter = fract(dot(screenCoordinate.xy.floor(), vec2(0.5, 0.75)).add(this.frame.mod(8).mul(0.61803)));
      const veil = this.haze(dir, select(sky, float(60000), reach), jitter).toVar();
      const result = vec4(veil).toVar();
      If(t1.greaterThan(t0).and(this.cover.greaterThan(0.01)).and(t0.lessThan(46000)), () => {
        const span = min(t1.sub(t0), t0.mul(0.55).add(1100));
        const { steps } = this;
        const light = vec3(0).toVar();
        const through = float(1).toVar();
        const seen = float(0).toVar();
        const weight = float(0).toVar();
        const mu = dot(dir, env.sunDir);
        const above = smoothstep(CLOUD_LO, CLOUD_HI, eye.y);
        const lobes = [0, 1, 2].map((k) => this.phase(mu, 0.74 * 0.55 ** k).mul(0.65).add(this.phase(mu, -0.3 * 0.55 ** k).mul(0.35)));
        const silver = lobes[0].add(this.phase(mu, 0.9).mul(0.2));
        const vault = env.skyRadiance(vec3(0, 1, 0)).mul(1.1).add(env.skyRadiance(normalize(vec3(dir.x, 0.08, dir.z))).mul(0.45));
        const zenith = mix(vault, vec3(dot(vault, vec3(0.3, 0.55, 0.15))), mix(0.72, 0.24, above)).add(env.ambientUp.mul(0.1)).mul(mix(0.62, 0.42, above));
        const under = vec3(dot(env.ambientUp, vec3(0.3, 0.55, 0.15))).mul(vec3(0.1, 0.112, 0.128));
        const stride = (t: N) => sqrt(t.sub(t0).div(span).mul(2.88).add(0.0784)).mul(span.div(steps)).max(0.5);
        const t = t0.add(stride(t0).mul(jitter)).toVar();
        Loop(steps, () => {
          If(t.greaterThan(t0.add(span)), () => { Break(); });
          const p = eye.add(dir.mul(t));
          const cell = vec4(0).toVar();
          If(max(abs(p.x), abs(p.z)).lessThan(SPAN * 0.49), () => {
            cell.assign(texture3D(this.volume, this.cell(p), 0));
          }).Else(() => {
            const q = p.add(env.sunDir.mul(70));
            cell.assign(vec4(this.density(q, this.coarse(q), float(0)).mul(5), smoothstep(CLOUD_HI, CLOUD_LO, p.y).mul(4), this.coarse(p), 1));
          });
          const base = cell.b;
          const dt = stride(t).mul(select(base.greaterThan(-0.45), 0.8, 1.8)).toVar();
          const lod = max(smoothstep(5200, 500, t).mul(0.72), smoothstep(150, 45, t)).mul(min(float(26).div(dt), 1));
          const d = this.density(p, base, lod).toVar();
          If(d.greaterThan(0.004), () => {
            const distant = smoothstep(60, 133, t);
            const sigma = min(d, 1).mul(mix(0.008, SIGMA, distant));
            const toward = p.add(env.sunDir.mul(12));
            const near = this.rich ? this.density(toward, base, float(0)) : clamp(base.add(texture3D(this.shape, this.advect(toward).div(vec3(1010, 214, 410)), 0).g.sub(0.5)).mul(2), 0, 1);
            const od = cell.r.add(near.mul(12 * SIGMA)).mul(mix(1, 1.65, above));
            const sun = silver.mul(exp(od.negate())).mul(min(d, 1).oneMinus().mul(0.3).add(1))
              .add(lobes[1].mul(exp(od.mul(-0.32))).mul(mix(0.55, 0.39, above)))
              .add(lobes[2].mul(exp(od.mul(-0.09))).mul(mix(0.42, 0.14, above)));
            const sky = mix(under, zenith, exp(cell.g.mul(mix(-0.45, -0.85, above))));
            const powder = exp(d.mul(-7)).oneMinus().mul(0.45).add(0.55);
            const lamp = env.wave(p).mul(0.35).add(env.glow ? env.glow(p).mul(0.8) : vec3(0));
            const lit = env.sunColor.mul(sun).mul(cell.a).mul(mix(powder, float(1), smoothstep(0.2, 0.9, mu))).mul(0.78).add(sky).add(env.sunColor.mul(exp(cell.g.mul(-0.16))).mul(smoothstep(500, 60, t).mul(0.04).add(0.005)).mul(mix(1, 0.38, above)));
            const T = exp(sigma.mul(min(dt, t1.sub(t))).negate());
            const w = through.mul(T.oneMinus());
            light.addAssign(lit.add(lamp).mul(w));
            seen.addAssign(t.mul(w));
            weight.addAssign(w);
            through.mulAssign(T);
          });
          If(through.lessThan(0.012), () => { Break(); });
          t.addAssign(dt);
        });
        If(weight.greaterThan(1e-4), () => {
          const mean = eye.add(dir.mul(seen.div(weight)));
          const low = smoothstep(10, 4, env.sunEl).mul(above.oneMinus()).mul(env.night.oneMinus());
          const off = mu.oneMinus().mul(2).toConst();
          const disc = exp(off.div(-9e-5)).mul(0.9).add(exp(off.sqrt().div(-0.024)).mul(0.1));
          const thin = (texture(env.noise, dir.zy.mul(vec2(1.7, 4.3))) as N).level(1).r.mul(1.5).add(0.25);
          const halo = env.sunColor.mul(this.phase(mu, 0.87).mul(0.024).mul(thin).add(disc)).mul(low);
          const veiled = env.aerialFrom(eye, light.div(weight).add(halo), mean);
          const fade = smoothstep(46000, 30000, t0).mul(mix(0.06, 1, smoothstep(12, 8.7, env.sunEl)));
          const a = mix(1, through.mul(smoothstep(0.012, 0.055, through)), fade);
          const near = smoothstep(900, 60, seen.div(weight));
          result.assign(vec4(veiled.mul(a.oneMinus()).add(veil.rgb.mul(mix(a, float(1), near.oneMinus().mul(0.5)))), veil.a.mul(a)));
        });
      });
      env.highCloud.layer(eye, dir, sky, jitter, result, this.shape, Math.round(this.steps * 0.3));
      this.runout.layer(eye, dir, reach, jitter, result);
      return result;
    })();
  }

  blend(color: N, veil: N, q: N) {
    return Fn(() => {
      const size = vec2(veil.size());
      const p = q.mul(size).sub(0.5);
      const here = this.depth.sample(q).r;
      const sum = vec4(0).toVar();
      const total = float(0).toVar();
      for (const [x, y] of [[-1, -1], [1, -1], [-1, 1], [1, 1]]) {
        const c = p.add(vec2(x, y).mul(0.5)).add(0.5).div(size);
        const there = this.depth.sample(c).r;
        const gap = abs(there.sub(here)).div(max(max(there, here), 1e-9));
        const w = float(1).div(gap.mul(gap).mul(600).add(0.01));
        sum.addAssign(veil.sample(c).mul(w));
        total.addAssign(w);
      }
      const v = sum.div(total);
      return select(v.greaterThanEqual(0).all(), color.mul(v.a).add(v.rgb), color).max(0);
    })();
  }

  update(camera: THREE.PerspectiveCamera) {
    camera.updateMatrixWorld();
    this.inverse.value.copy(camera.projectionMatrixInverse);
    this.world.value.copy(camera.matrixWorld);
    this.eye.value.setFromMatrixPosition(camera.matrixWorld);
    this.frame.value = (this.frame.value + 1) % 64;
  }
}
