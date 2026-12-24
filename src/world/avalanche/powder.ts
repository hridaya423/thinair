import * as THREE from 'three/webgpu';
import { mulberry, TAU } from '../../core/math';
import { tsl, type N } from '../../core/tsl';
import type { Tier } from '../../engine/quality';
import { Caster, Shade } from '../caster';
import type { Environment } from '../env';
import { GRID, HALF } from '../heightfield';
import type { Terrain } from '../terrain';
import { CANOPY } from '../umbra';
import { type Flow, plume, scatter } from './flow';

const {
  attribute, cameraPosition, cameraProjectionMatrix, cameraViewMatrix, cameraWorldMatrix, clamp, cos, dot, float, floor, Fn,
  max, min, mix, normalize, positionGeometry, pow, screenUV, sin, smoothstep, step, texture, varying, vec2, vec3, vec4,
} = tsl;

const CROWDED = 1.32;
const BILLOW = { cell: 16, low: 0.12, high: 0.78, light: 1 };
const BOW = { nose: 0.44, length: 26, flat: 0.38 };

type Cloud = { flow: Flow; env: Environment; terrain: Terrain; shade: Shade };
type Spot = ReturnType<typeof placed>;

const seed = attribute('seed', 'vec4') as N;
const body = attribute('body', 'vec4') as N;

const strands = () => ({
  tile: varying(vec4(0)), info: varying(vec4(0)), lit: varying(vec3(0)), sky: varying(vec3(0)),
  axes: varying(vec3(0)), corner: varying(vec2(0)), clear: varying(float(0)), stream: varying(vec3(0)),
});

function layout(tier: Tier) {
  const random = mulberry(8490);
  const seeds: number[] = [];
  const form: number[] = [];
  const row = (count: number, behind: number, span: number, radius: number, height: number) => {
    for (let i = 0; i < count; i++) {
      const offset = ((i + 0.5 * random()) / count * 2 - 1) * span;
      const r = radius * (0.55 + random() ** 2 * 0.95);
      seeds.push(random(), random(), random() * TAU, random());
      form.push(behind + random() * radius * 0.5, offset, r, height);
    }
  };
  row(9, 39, 80, 22, 19);
  row(13, 22, 78, 17, 11);
  row(17, 10, 72, 12, 6);
  row(21, 3, 68, 8.6, 2.5);
  if (tier.name !== 'low') row(28, -1, 64, 5, 1.5);
  const trail = (count: number, kind: number, radius: number) => {
    for (let i = 0; i < count; i++) {
      for (const side of [-1, 1]) {
        seeds.push(random(), random(), random() * TAU, random());
        form.push(((i + random() * 0.65) / count) ** (kind < 3 ? CROWDED : 1), side, (random() * 0.65 + 0.64) * radius, -kind);
      }
    }
  };
  trail(13, 1, 6.4);
  trail(20, 2, 3.7);
  trail(tier.name === 'low' ? 13 : 21, 3, 2.4);
  if (tier.rich) trail(16, 4, 1.65);
  trail(12, 5, 0.76);
  return { seeds, form };
}

function course({ flow }: Cloud) {
  const { age, front, lake } = flow;
  const flank = step(body.w, 0);
  const high = step(-1.5, body.w);
  const ground = step(body.w, -2.5);
  const branch = step(body.w, -4.5);
  const side = body.y.sign();
  const roll = age.mul(seed.x.mul(0.75).add(0.67)).mul(ground.add(1)).add(seed.z);
  const arc = sin(roll);
  const scale = smoothstep(4280, 4500, front).mul(0.8).add(1);
  const sink = smoothstep(0.34, 0.48, lake).mul(0.4);
  const growth = smoothstep(0.14, 2.95, age);
  const active = growth.mul(sink.oneMinus());
  const width = growth.mul(scale.sub(1).mul(0.55).add(1)).add(0.04);
  const wave = sin(body.y.mul(0.11).add(age.mul(0.84))).mul(0.24).add(cos(body.y.mul(0.26).sub(age.mul(0.72))).mul(0.13));
  const surge = flow.flank(seed.y, side);
  const cycle = tsl.fract(body.x.add(age.mul(seed.w.mul(0.35).add(0.17))));
  const offset = cycle.mul(mix(42, 32, ground)).add(arc.mul(1.3)).sub(ground.mul(2));
  const swell = smoothstep(0, BOW.length, offset);
  const bow = mix(mix(BOW.nose, 1, swell), 1, ground);
  const size = body.z.mul(arc.mul(0.13).add(1)).mul(mix(scale.mul(wave.add(1)).mul(growth), smoothstep(0.3, 1.6, age).mul(bow), flank));
  const fall = flow.tip.add(8).add(body.x.mul(48)).mod(48);
  const trailS = mix(surge.sub(offset), flow.tip.add(8).sub(fall), branch);
  const s = mix(front.sub(body.x.mul(scale)).add(cos(roll).mul(size).mul(0.29)).sub(body.y.abs().mul(0.12)), trailS, flank);
  return { flank, high, ground, branch, side, arc, scale, sink, active, width, wave, cycle, swell, size, fall, s };
}

function placed(cloud: Cloud) {
  const { flow, terrain } = cloud;
  const run = course(cloud);
  const { flank, high, ground, branch, side, arc, scale, active, width, wave, swell, size, fall, s } = run;
  const line = flow.read(s);
  const road = flow.read(s, 1);
  const rim = mix(road.y, road.z, step(0, side));
  const cut = smoothstep(1, 5, rim);
  const edge = seed.x.mul(0.9).sub(0.46).sub(cut.mul(1.45));
  const dust = seed.y.mul(-1.2).sub(0.72);
  const crest = mix(1.45, -1.2, cut);
  const drift = mix(mix(edge, crest, high), dust, ground).add(arc.mul(0.42));
  const out = road.x.add(mix(drift, seed.x.mul(4.6).add(2.4), branch));
  const xz = line.xy.add(line.zw.mul(mix(body.y.mul(width), side.mul(out), flank)));
  const base = terrain.quickHeight(xz);
  const centre = terrain.quickHeight(line.xy);
  const lift = max(0, body.w).mul(scale).mul(wave.add(1)).mul(active).mul(seed.y.mul(0.74).add(0.63));
  const wall = mix(base, centre.add(rim.mul(swell).mul(mix(0.1, 0.39, high))), cut);
  const cliff = smoothstep(3700, 3620, flow.front);
  const bed = min(base, centre.add(11));
  const foot = mix(mix(max(centre.sub(4), bed), bed, cliff), mix(wall, base, ground), flank);
  const height = foot.add(mix(lift, size.mul(mix(arc.mul(0.062).add(swell.mul(0.19)).add(0.12), 0.09, ground)), flank)).toVar();
  const shed = float(1).toVar();
  tsl.If(branch.greaterThan(0), () => {
    const cell = tsl.ivec2(xz.add(HALF).mul(CANOPY / GRID));
    const top = tsl.textureLoad(terrain.umbra.canopy, cell, tsl.int(0)).r;
    const drop = top.sub(base).mul(seed.y.mul(0.35).add(0.31)).sub(fall.mul(fall).mul(0.0046));
    height.assign(base.add(drop));
    shed.assign(smoothstep(0, 6, fall).mul(smoothstep(48, 38, fall)).mul(smoothstep(0, 1.1, drop)).mul(smoothstep(3820, 3870, s)).mul(0.42));
  });
  return { ...run, line, road, xz, base, centre, cliff, height, shed };
}

function daylight({ flank, centre, height }: Spot, { flow, env, terrain, shade }: Cloud, { lit, sky }: ReturnType<typeof strands>, { p, d, mu }: Record<'p' | 'd' | 'mu', N>) {
  const crestLight = smoothstep(-3, 19, height.sub(centre));
  const walled = smoothstep(3790, 3710, flow.front);
  const rimLight = pow(max(mu.negate(), 0), 6).mul(0.092).add(mix(0.049, 0.42, walled)).mul(mix(crestLight.mul(0.78).add(0.19), crestLight.mul(0.2).add(0.8), walled));
  const open = mix(terrain.sunlit(p).mul(0.87).add(0.13), shade.open(p), flank);
  const haze = smoothstep(30, 240, d).mul(env.haze).mul(0.17);
  lit.assign(env.sunColor.mul(open).mul(rimLight).mul(haze.oneMinus()));
  sky.assign(mix(env.ambientUp, env.lit(vec3(0, 1, 0), p).mul(1.6), flank).mul(mix(vec3(1.09, 0.98, 0.87), vec3(1.02, 1, 0.98), walled)).mul(mix(crestLight.mul(0.17).add(0.18), crestLight.mul(0.042).add(0.378), walled).add(haze.mul(0.22))));
}

function presence({ flank, ground, branch, cycle, base, centre, shed, size, cliff }: Spot, { age, lake, lead }: Flow, d: N) {
  const onset = smoothstep(0.18, 1.42, age);
  const close = smoothstep(size.mul(flank.mul(0.12).add(0.74)), size.mul(1.18).add(0.5), d);
  const jet = mix(smoothstep(0, 0.105, cycle).mul(smoothstep(1, 0.78, cycle)), 1, branch).mul(smoothstep(4400, 4340, lead));
  const spill = smoothstep(95, 23, base.sub(centre).abs());
  const mass = mix(mix(0.975, spill, cliff), mix(0.5, 0.34, ground).mul(jet).mul(shed), flank);
  const buried = smoothstep(0.32, 0.404, lake).mul(step(17, body.w));
  return close.mul(mass).mul(onset).mul(buried.oneMinus());
}

function vertex(cloud: Cloud, out: ReturnType<typeof strands>) {
  const { flow, env } = cloud;
  const { age, lake } = flow;
  const { tile, info, axes, corner, clear, stream } = out;
  return Fn(() => {
    const at = placed(cloud);
    const { flank, ground, branch, side, arc, swell, sink, height, fall, size, xz, road, line } = at;
    const p = vec3(xz.x, height, xz.y);
    const view = cameraViewMatrix.mul(vec4(p, 1)).xyz;
    const d = view.z.negate();
    const bank = mix(BOW.flat, 0.76, swell);
    const elongation = mix(mix(mix(mix(0.43, 1, smoothstep(1, 6, body.w)), bank, flank), 0.16, ground), fall.mul(0.008).add(0.67), branch).mul(sink.mul(-0.68).add(1));
    const angle = seed.z.add(arc.mul(0.38));
    const ax = vec2(cos(angle), sin(angle));
    const ay = vec2(ax.y.negate(), ax.x);
    const q = positionGeometry.xy;
    const offsetXY = vec2(dot(ax, q), dot(ay, q));
    corner.assign(q);
    const uv = floor(seed.w.mul(16));
    tile.assign(vec4(uv.mod(4), floor(uv.div(4)), seed.xy.add(vec2(age.mul(0.024), age.mul(-0.061)))));
    const normal = normalize(cameraPosition.sub(p));
    const mu = dot(normal, env.sunDir);
    const sun = cameraViewMatrix.mul(vec4(env.sunDir, 0)).xyz;
    axes.assign(vec3(ax.x.mul(sun.x).sub(ax.y.mul(sun.y)), dot(ax, sun.yx), mu));
    daylight(at, cloud, out, { p, d, mu });
    const opacity = presence(at, flow, d).mul(flow.volume.oneMinus());
    info.assign(vec4(view.z, opacity, size, offsetXY.y));
    const back = dot(cameraWorldMatrix.element(2).xz, flow.forward);
    const protect = smoothstep(0.48, 0.02, back).mul(smoothstep(0.1, 0, lake));
    clear.assign(protect);
    const reach = view.x.abs().add(size.mul(1.1)).mul(cameraProjectionMatrix.element(0).x);
    const visible = step(d.mul(0.37).mul(step(1, protect)), reach);
    const running = flank.mul(branch.oneMinus()).mul(protect);
    const widthScale = running.mul(seed.w.mul(0.3).sub(0.04)).add(1);
    const spread = vec2(widthScale, elongation.mul(running.mul(-0.15).add(1))).mul(size).mul(step(0.003, opacity)).mul(visible);
    const velocity = cameraViewMatrix.mul(vec4(line.w, road.w, line.z.negate(), 0)).xyz;
    const motion = velocity.xy.add(view.xy.mul(velocity.z.div(max(d, 1))));
    const pitch = motion.x.mul(motion.y).div(motion.x.pow2().add(0.034)).clamp(-0.48, 0.48);
    const sheet = offsetXY.mul(spread);
    stream.assign(vec3(sheet.x.mul(side), sheet.y, running.add(branch)));
    return cameraProjectionMatrix.mul(vec4(view.xy.add(vec2(sheet.x, sheet.y.add(sheet.x.mul(pitch).mul(running)))), view.z, 1));
  })();
}

function fragment(atlas: THREE.Texture, env: Environment, depth: N, { tile, info, lit, sky, axes, corner, clear, stream }: ReturnType<typeof strands>) {
  return Fn(() => {
    const curl = stream.y.add(stream.x.pow2().div(info.z.max(0.1)).mul(0.37)).add(stream.x.mul(0.12));
    const place = vec2(stream.x, curl).mul(mix(float(0.17).div(info.z.max(0.1)), 1 / BILLOW.cell, stream.z));
    const cells = texture(env.noise, place.add(tile.zw)) as N;
    const small = texture(env.noise, place.mul(2.7).add(tile.wz)) as N;
    const billow = cells.b.mul(0.62).add(small.b.mul(0.38)).oneMinus();
    const eddies = cells.rg.sub(0.5);
    const coord = clamp(corner.add(eddies.mul(stream.z.mul(0.2).add(0.19))), -0.98, 0.98);
    const a = texture(atlas, coord.mul(0.5).add(0.5).add(tile.xy).mul(0.25));
    const wisps = smoothstep(BILLOW.low, BILLOW.high, billow.add(eddies.r.mul(0.9)).add(small.g.sub(0.5).mul(0.35)).add(a.a.mul(0.24)).sub(0.2));
    const gap = depth ? info.x.sub(depth.sample(screenUV).r).div(info.z.max(0.15)) : float(1);
    const flank = smoothstep(0.157, 0.365, screenUV.x.sub(0.5).abs().add(eddies.r.mul(0.09)));
    const far = tsl.length(corner);
    const torn = smoothstep(0.02, 0.92, a.a.add(0.12).add(billow.sub(0.5).mul(1.5)).add(eddies.r.mul(1.1)).add(small.r.sub(0.5).mul(0.3)).sub(far.mul(far).mul(0.42)));
    const opacity = info.y.mul(mix(1, flank, clear)).mul(mix(torn, wisps, stream.z)).mul(smoothstep(0.96, mix(0.3, 0.12, stream.z), far));
    return scatter(a, corner, axes, info.w, sky, lit, mix(eddies.g, billow.sub(0.55).mul(BILLOW.light), stream.z), gap, opacity);
  })();
}

export function powder(flow: Flow, env: Environment, terrain: Terrain, tier: Tier, depth: N, atlas: THREE.Texture) {
  const { seeds, form } = layout(tier);
  const shade = new Shade(env, terrain, new Caster(1, 0.35));
  const m = new THREE.MeshBasicNodeMaterial({ transparent: true, depthWrite: false, depthTest: !depth });
  m.fog = false;
  const out = strands();
  m.vertexNode = vertex({ flow, env, terrain, shade }, out);
  m.colorNode = fragment(atlas, env, depth, out);
  const mesh = plume(form.length / 4, m, 0);
  mesh.onBeforeRender = () => shade.follow();
  mesh.geometry.setAttribute('body', new THREE.InstancedBufferAttribute(new Float32Array(form), 4));
  mesh.geometry.setAttribute('seed', new THREE.InstancedBufferAttribute(new Float32Array(seeds), 4));
  return mesh;
}

