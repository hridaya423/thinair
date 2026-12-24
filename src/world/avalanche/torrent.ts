import * as THREE from 'three/webgpu';
import { mulberry, TAU } from '../../core/math';
import { tsl, type N } from '../../core/tsl';
import type { Environment } from '../env';
import type { Terrain } from '../terrain';
import { type Flow, plume, scatter } from './flow';
import { crown, type Face, head } from './release';

const {
  attribute, cameraPosition, cameraProjectionMatrix, cameraViewMatrix, cameraWorldMatrix, clamp, cos, dot, float, floor,
  Fn, max, mix, normalize, positionGeometry, screenUV, sin, smoothstep, texture, varying, vec2, vec3, vec4,
} = tsl;

type Puff = Record<'age' | 'x' | 's' | 'size' | 'height' | 'aspect' | 'fade' | 'spin' | 'billow' | 'merge' | 'lobe', N>;
type Cloud = { face: Face; flow: Flow; env: Environment; terrain: Terrain };

const seed = attribute('seed', 'vec4') as N;
const body = attribute('body', 'vec4') as N;

const strands = () => ({
  sheet: varying(vec4(0)), light: varying(vec3(0)), fill: varying(vec3(0)), bounds: varying(vec4(0)),
  contour: varying(vec3(0)), axes: varying(vec3(0)), ragged: varying(float(0)), crest: varying(float(0)), comb: varying(float(0)),
});

function layout() {
  const random = mulberry(1338);
  const seeds: number[] = [];
  const shape: number[] = [];
  function row(n: number, behind: number, spread: number, size: number, rise: number) {
    for (let i = 0; i < n; i++) {
      const x = 22 + (i + 0.64 * random()) * 134 / n;
      shape.push(x, behind + spread * random(), size * (0.42 + 1.15 * random() ** 2), rise);
      seeds.push(random(), random(), random() * TAU, random());
    }
  }
  row(24, 40, 56, 15, 0.42);
  row(20, 32, 14, 12, 0.66);
  row(21, 16, 12, 16, 1.23);
  row(30, 7, 12, 11, 0.79);
  row(45, -9, 16, 6.1, 0.27);
  row(52, -12, 14, 4.6, 0.14);
  for (const [x, s, delay, ledge, reach] of falls) {
    for (let i = 0; i < 102; i++) {
      const t = 0.05 + random() * 0.73;
      const [u, v] = fallPath(t, x, s, delay, ledge, reach);
      const radius = i % 3 ? 2.4 + random() ** 2 * 6.4 : 1.1 + random() * 1.23;
      shape.push(u, v, radius, -delay - t * 2.16 - random() * 0.32);
      seeds.push(random(), random(), random() * TAU, random());
    }
    for (let i = 0; i < 46; i++) {
      const foot = i >= 16;
      shape.push(foot ? -32 : ledge - x, s + reach * (foot ? 1 : 0.55), (foot ? 8 : 4.8) * (0.63 + random() * 0.76), delay + (foot ? 2.52 : 1.72) + random() * 0.48);
      seeds.push(random(), random(), random() * TAU, random());
    }
  }

  for (let i = 0; i < 31; i++) {
    const x = 25 + (i + random()) * 4.4;
    shape.push(x, crown(x), 5 + random() * 6, 0);
    seeds.push(random(), random(), random() * TAU, random());
  }
  for (let i = 0; i < 440; i++) {
    const jet = i % 11 === 0;
    shape.push(21 + random() ** 2 * 74, random(), jet ? 2.4 + random() * 5.7 : 0.084 + random() ** 4 * 0.31, -1);
    seeds.push(random(), random(), random() * TAU, random());
  }
  return { seeds, shape };
}

function pour({ age, x, s, size, height, aspect, fade, spin }: Puff) {
  const spray = tsl.step(body.w, 0);
  const t = max(0, age.sub(body.w.abs()));
  const impact = smoothstep(0, 1.1, t);
  const plunge = t.mul(t.add(0.38)).mul(spray).mul(9.6);
  x.assign(body.x.add(seed.x.sub(0.5).mul(13)).add(impact.mul(3.5)).add(spin.mul(1.4)).add(plunge));
  s.assign(body.y.add(seed.y.sub(0.5).mul(20)).add(t.mul(3)).add(plunge.mul(0.47)));
  size.assign(body.z.mul(impact.mul(1.08).add(0.22)));
  height.assign(size.mul(seed.w.mul(0.75).add(0.1)));
  aspect.assign(spray.mul(0.55).add(0.73));
  fade.assign(smoothstep(0, 0.44, t).mul(smoothstep(3.28, 1.75, t.mul(spray.add(1)))).mul(mix(0.34, 0.24, spray)));
}

function leap({ age, x, s, size, height, aspect, fade, billow }: Puff) {
  const t = tsl.fract(age.mul(seed.y.mul(0.4).add(0.69)).add(seed.x));
  x.assign(body.x.add(t.mul(seed.w.sub(0.68)).mul(18)));
  const lip = body.x.mul(0.43).add(3598);
  s.assign(mix(lip, head(age, x).add(billow), body.y.pow2()).add(t.mul(23)));
  height.assign(t.mul(t.oneMinus()).mul(seed.w.mul(43).add(4)).add(0.6));
  size.assign(body.z.mul(t.mul(0.63).add(0.7)));
  aspect.assign(tsl.step(1, body.z).mul(seed.y.mul(0.3).sub(0.24)).add(0.64));
  fade.assign(smoothstep(0, 0.16, t).mul(smoothstep(1, 0.61, t)).mul(smoothstep(0.97, 1.69, age)).mul(smoothstep(5, 3.2, age)).mul(tsl.step(1, body.z).mul(-0.76).add(0.96)));
}

function lip({ age, s, size, height, fade }: Puff) {
  const delay = age.sub(body.x.mul(0.0032)).sub(seed.x.mul(0.4));
  s.assign(body.y.add(seed.y.mul(6)).add(delay.mul(1.8)).sub(3));
  height.assign(size.mul(0.19));
  fade.assign(smoothstep(0.54, 1.18, delay).mul(smoothstep(3.81, 1.74, delay)).mul(seed.w.mul(0.41).add(0.22)));
}

function roll({ age, x, s, size, height, aspect, fade, spin, merge, lobe }: Puff, flow: Flow) {
  const fold = merge.mul(smoothstep(94, 26, x));
  const rear = smoothstep(22, 60, body.y);
  s.addAssign(lobe.sub(0.6).mul(13).mul(rear.oneMinus()));
  size.mulAssign(lobe.mul(0.36).add(0.74));
  height.mulAssign(lobe.mul(0.6).add(0.45));
  height.subAssign(spin.mul(size).mul(0.17));
  height.assign(max(height, 0.4));
  const churn = smoothstep(3597, 3646, s.sub(x.mul(0.28))).mul(0.45).add(0.4);
  const fringe = smoothstep(163, 129, x).mul(smoothstep(17, 42, x));
  fade.mulAssign(fringe.mul(0.74).add(0.17));
  fade.mulAssign(smoothstep(40, 100, body.y).mul(-0.4).add(1));
  fade.mulAssign(mix(1, churn, rear).mul(mix(1, 0.19, smoothstep(3.5, 5.2, age).mul(smoothstep(0.4, 0.15, body.w)))));
  aspect.mulAssign(rear.mul(-0.35).add(1));
  s.assign(mix(s, flow.front.sub(body.y.mul(0.41)).add(7), fold));
  x.assign(mix(x, x.mul(0.32).add(3), fold));
}

function motion(flow: Flow): Puff {
  const { age } = flow;
  const turn = seed.z.add(age.mul(seed.y.mul(1.24).add(0.8)));
  const spin = sin(turn);
  const surge = smoothstep(0.57, 2.29, age);
  const merge = smoothstep(3.55, 6.4, age);
  const x = body.x.add(spin.mul(2.1)).toVar();
  const billow = sin(x.mul(0.177).add(age.mul(0.87))).mul(4.5).add(sin(x.mul(0.047)).mul(8.7));
  const lobe = sin(x.mul(0.21).add(sin(x.mul(0.083)).mul(1.9)).add(age.mul(0.35))).abs().toVar();
  const s = head(age, x).sub(body.y).add(cos(turn).mul(3.7)).add(billow).toVar();
  const size = body.z.mul(spin.mul(0.11).add(1)).mul(surge.mul(0.83).add(0.42)).toVar();
  const height = size.mul(body.w).mul(seed.x.mul(0.66).add(0.68)).toVar();
  const aspect = mix(0.46, 1.08, smoothstep(0.12, 0.6, body.w)).toVar();
  const release = age.sub(seed.w.mul(0.36)).sub(body.x.mul(0.0027)).add(smoothstep(0.8, 0.19, body.w).mul(0.33));
  const fade = smoothstep(0.81, 1.64, release).mul(smoothstep(6.98, 5.24, age)).toVar();
  const puff = { age, x, s, size, height, aspect, fade, spin, billow, merge, lobe };
  tsl.If(body.x.lessThan(0), () => pour(puff)).ElseIf(body.w.lessThan(0), () => leap(puff)).ElseIf(body.w.equal(0), () => lip(puff)).Else(() => roll(puff, flow));
  return puff;
}

function shine({ height, spin, lobe }: Puff, { crest, light, fill }: ReturnType<typeof strands>, { env, terrain }: Cloud, world: N, mu: N, rise: N) {
  const rim = max(0, mu.negate()).pow(5);
  crest.assign(smoothstep(0, 19, height).mul(1.5).sub(0.75).add(spin.mul(0.12)).add(lobe.sub(0.6).mul(0.9)).max(-0.15));
  const open = terrain.sunlit(world).mul(0.9).add(0.1);
  light.assign(env.sunColor.mul(open).mul(rim.mul(0.093).add(0.38)).mul(rise.mul(0.68).add(0.32)));
  fill.assign(env.ambientUp.mul(vec3(0.98, 0.98, 0.97)).mul(rise.mul(-0.1).add(0.52)).add(env.sunColor.mul(open).mul(0.028)));
}

function vertex(cloud: Cloud, out: ReturnType<typeof strands>) {
  const { face, flow, env, terrain } = cloud;
  const { sheet, fill, bounds, contour, axes, ragged, comb } = out;
  return Fn(() => {
    const puff = motion(flow);
    const { x, s, size, height, aspect, fade, spin } = puff;
    const xz = face.point(x, s);
    const world = vec3(xz.x, terrain.quickHeight(xz).add(height), xz.y);
    const view = cameraViewMatrix.mul(vec4(world, 1)).xyz;
    const d = view.z.negate();
    const close = smoothstep(size.mul(0.78).add(2), size.mul(1.42).add(4), d);
    const alpha = fade.mul(close);
    const q = positionGeometry.xy;
    ragged.assign(max(tsl.step(body.x, 0), tsl.step(body.w, 0)));
    const angle = seed.z.add(spin.mul(0.54));
    const ax = vec2(cos(angle), sin(angle));
    const ay = vec2(ax.y.negate(), ax.x);
    const u = dot(q, ax);
    const v = dot(q, ay);
    const rise = smoothstep(0.12, 0.85, height.div(size.max(0.1)));
    contour.assign(vec3(u, v, rise));
    const sun = cameraViewMatrix.mul(vec4(env.sunDir, 0)).xyz;
    const mu = dot(normalize(cameraPosition.sub(world)), env.sunDir);
    axes.assign(vec3(dot(ax, vec2(sun.x, sun.y.negate())), dot(ax, sun.yx), mu));
    const tile = floor(seed.w.mul(16));
    sheet.assign(vec4(q, tile.mod(4), floor(tile.div(4))));
    shine(puff, out, cloud, world, mu, rise);
    const back = dot(cameraWorldMatrix.element(2).xz, flow.forward);
    const above = cameraPosition.y.sub(terrain.quickHeight(flow.read(flow.lead).xy));
    const aboard = smoothstep(10, 3, tsl.length(cameraPosition.sub(flow.eye)));
    const protect = smoothstep(0.41, 0, back).mul(mix(1, seed.x.mul(0.16).add(0.22), smoothstep(10, 46, above))).mul(aboard);
    bounds.assign(vec4(view.z, size, alpha, protect));
    const strand = tsl.step(body.x, 0).mul(tsl.step(body.z, 2.36));
    const fall = normalize(cameraViewMatrix.element(1).xy.add(vec2(spin.mul(0.21), 0.001)));
    const trail = fall.mul(v.mul(seed.y.mul(0.94).add(1.74))).add(vec2(fall.y, fall.x.negate()).mul(u.mul(0.61)));
    const wind = cameraViewMatrix.mul(vec4(0.92, seed.y.mul(0.24).sub(0.02), 0.39, 0));
    const run = wind.xy.add(view.xy.mul(wind.z.div(max(d, 1)))).add(0.001);
    const swept = normalize(run);
    const long = tsl.length(run).mul(0.95).add(0.55);
    comb.assign(tsl.step(0, body.x).mul(tsl.step(1e-3, body.w)).mul(smoothstep(38, 58, body.y.add(seed.x.mul(9)))));
    contour.assign(vec3(mix(contour.xy, q, comb), rise));
    const ribbon = swept.mul(q.x.mul(seed.y.mul(0.5).add(0.9)).mul(long)).add(vec2(swept.y.negate(), swept.x).mul(q.y.mul(seed.w.mul(0.26).add(0.48))));
    const offset = mix(mix(vec2(u, v.mul(aspect)), trail, strand), ribbon, comb).toVar();
    tsl.If(body.x.greaterThan(0).and(body.w.lessThan(0)), () => {
      const down = cameraViewMatrix.mul(vec4(face.down.x, seed.y.mul(0.66).sub(0.64), face.down.y, 0));
      const along = normalize(down.xy.add(view.xy.mul(down.z.div(max(d, 1)))).add(0.001));
      offset.assign(along.mul(u.mul(1.1)).add(vec2(along.y.negate(), along.x).mul(v.mul(aspect))));
      fill.assign(env.ambientUp.mul(seed.x.mul(0.08).add(0.38)));
    });
    offset.mulAssign(size.mul(tsl.step(0.002, alpha)));
    return cameraProjectionMatrix.mul(vec4(view.xy.add(offset), view.z, 1));
  })();
}

function fragment(age: N, atlas: THREE.Texture, env: Environment, depth: N, { sheet, light, fill, bounds, contour, axes, ragged, crest, comb }: ReturnType<typeof strands>) {
  return Fn(() => {
    const curl = contour.y.add(contour.x.pow2().mul(0.37));
    const at = mix(vec2(contour.x.mul(0.155), curl.mul(contour.z.mul(-0.33).add(0.54))), vec2(contour.x.mul(0.1), curl.mul(0.27)), comb);
    const drift = at.add(sheet.zw.mul(0.37)).sub(mix(vec2(age.mul(0.063), age.mul(0.21)), vec2(age.mul(0.19), age.mul(0.03)), comb));
    const broad = texture(env.noise, drift) as N;
    const ripple = broad.rg.sub(0.5);
    const small = (texture(env.noise, drift.mul(3.1).add(ripple.mul(0.06))) as N).b;
    const heads = broad.b.mul(0.6).add(small.mul(0.4)).sub(0.36).negate();
    const uv = clamp(sheet.xy.add(ripple.mul(0.23)), -0.985, 0.985);
    const a = texture(atlas, uv.mul(0.5).add(0.5).add(sheet.zw).mul(0.25));
    const gap = depth ? bounds.x.sub(depth.sample(screenUV).r) : float(9);
    const dz = gap.div(bounds.y.max(0.1));
    const clear = smoothstep(0.093, 0.232, screenUV.x.sub(0.5).abs().div(max(0.01, bounds.w)));
    const radius = dot(sheet.xy, sheet.xy);
    const torn = smoothstep(-0.12, 0.42, ripple.r.add(ripple.g.mul(0.55)).add(radius.mul(-0.36)).add(0.12));
    const bitten = smoothstep(0.16, 0.82, a.a.add(heads.mul(1.9)).add(ripple.r.mul(1.1)).add(ripple.g.mul(0.7)).add(0.16).sub(radius.mul(0.38))).mul(smoothstep(1, 0.4, radius));
    const threads = smoothstep(0, 1.1, ripple.r.mul(1.9).add(ripple.g.mul(1.1)).add(small.sub(0.36).mul(0.35)).add(0.62).sub(radius.mul(0.4))).mul(smoothstep(1, 0.1, radius));
    const eroded = mix(bitten, threads.mul(1.35).min(1), comb).mul(smoothstep(-0.15, 1, gap.div(mix(11, 3.5, comb))));
    const wisp = mix(eroded, torn.mul(smoothstep(0, 7, gap)), ragged);
    return scatter(a, sheet.xy, axes.mul(vec3(vec2(mix(0.36, 1, ragged)), 1)), mix(crest.add(ripple.r.mul(1.1)).add(heads.mul(1.5).mul(comb.oneMinus())), contour.y, ragged), fill, light, ripple.g, dz, bounds.z.mul(clear).mul(wisp));
  })();
}

export function torrent(face: Face, flow: Flow, env: Environment, terrain: Terrain, atlas: THREE.Texture, depth: N) {
  const { seeds, shape } = layout();
  const mat = new THREE.MeshBasicNodeMaterial({ transparent: true, depthWrite: false, depthTest: !depth });
  mat.fog = false;
  const out = strands();
  mat.vertexNode = vertex({ face, flow, env, terrain }, out);
  mat.colorNode = fragment(flow.age, atlas, env, depth, out);
  const mesh = plume(seeds.length / 4, mat, -1);
  mesh.geometry.setAttribute('seed', new THREE.InstancedBufferAttribute(new Float32Array(seeds), 4));
  mesh.geometry.setAttribute('body', new THREE.InstancedBufferAttribute(new Float32Array(shape), 4));
  return mesh;
}

const falls = [[106, 3584, 0.54, 20, 40], [119, 3625, 0.66, 32, 35], [143, 3653, 0.82, 24, 51]];

function fallPath(t: number, x: number, s: number, delay: number, ledge: number, reach: number) {
  const bend = Math.min(0.4, Math.max(0, t - 0.32));
  const lower = (bend * bend / 0.8 + Math.max(0, t - 0.72)) / 0.48;
  return [
    -x + ledge * (t - lower * 0.48) / 0.52 + (x - ledge - 32) * lower + Math.sin(t * 14 + delay * 9) * 1.4,
    s + reach * t + Math.sin(t * 12 + delay * 4) * 2.6,
  ];
}
