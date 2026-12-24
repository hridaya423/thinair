import * as THREE from 'three/webgpu';
import { mulberry } from '../../core/math';
import { rebound, SNOW, tsl, type N } from '../../core/tsl';
import type { Tier } from '../../engine/quality';
import { travelled } from '../../engine/motion';
import { Shade } from '../caster';
import type { Environment } from '../env';
import { CHOP } from '../litter';
import { SnowLight } from '../snowlight';
import { CRUST, type Terrain } from '../terrain';
import { snowed } from './crevice';
import { direction, particles, type Flow } from './flow';

const {
  attribute, cos, float, Fn, fract, If, length, max, mix, normalGeometry, normalize, positionGeometry, positionWorld,
  sin, smoothstep, step, texture, transformNormalToView, varying, vec2, vec3, vertexColor,
} = tsl;

function lump(source: THREE.BufferGeometry) {
  source.computeBoundingBox();
  const centre = source.boundingBox!.getCenter(new THREE.Vector3());
  const reach = source.boundingBox!.getSize(new THREE.Vector3()).multiplyScalar(0.5);
  const g = new THREE.InstancedBufferGeometry();
  g.setIndex(source.index);
  for (const [name, size] of [['position', 3], ['normal', 3], ['color', 4]] as const) {
    const from = source.getAttribute(name);
    g.setAttribute(name, new THREE.Float32BufferAttribute(Array.from({ length: from.count * size }, (_, i) => from.getComponent(Math.floor(i / size), i % size)), size));
  }
  g.translate(-centre.x, -centre.y, -centre.z);
  g.scale(1 / reach.x, 1 / reach.y, 1 / reach.z);
  return g;
}

export function debris(flow: Flow, env: Environment, terrain: Terrain, tier: Tier, { chunk: shell, snow }: { chunk: THREE.BufferGeometry; snow: THREE.Texture }, depth?: N) {
  const random = mulberry(752);
  const form: number[] = [];
  const seeds: number[] = [];
  const plates: number[] = [];
  const sizes: number[] = [];
  for (const side of [-1, 1]) {
    for (let row = 0; row < 4; row++) {
      for (let d = 3; d < 82;) {
        const length = 1.25 + random() * 4.8;
        const width = 1.3 + random() * 2.75;
        plates.push(side, d, row * 6.7 + width + 0.8, 1);
        sizes.push(width, length, random(), random());
        d += length * 2.03;
      }
    }
    for (let i = 0; i < (tier.rich ? 145 : 91); i++) {
      const size = 0.04 + random() ** 4.5 * 0.21;
      form.push(side, random(), random(), 0);
      seeds.push(size, size * (0.78 + random() * 0.49), random(), random());
    }
  }
  const chips = form.length / 4;
  for (let i = 0; i < chips * 4; i += 4) {
    if (seeds[i] > 0.13 || seeds[i] < 0.063) continue;
    for (const shard of [-1, -2]) {
      form.push(form[i], form[i + 1], form[i + 2], shard);
      seeds.push(seeds[i], seeds[i + 1], seeds[i + 2], seeds[i + 3]);
    }
  }
  const loose = form.length / 4;
  form.push(...plates);
  seeds.push(...sizes);
  const g = lump(shell);
  g.setAttribute('chunk', new THREE.InstancedBufferAttribute(new Float32Array(form), 4));
  g.setAttribute('seed', new THREE.InstancedBufferAttribute(new Float32Array(seeds), 4));
  g.instanceCount = form.length / 4;
  const mat = new THREE.MeshStandardNodeMaterial({ roughness: 0.8 });
  const { age, start, lead } = flow;
  const seed = attribute('seed', 'vec4');
  const chunk = attribute('chunk', 'vec4');
  const plate = step(0.5, chunk.w);
  const side = chunk.x;
  const local = positionGeometry;
  const dust = varying(vec3(0));
  const facing = varying(vec3(0, 1, 0));
  const sun = varying(float(0));
  const clear = varying(float(0));
  const shade = new Shade(env, terrain);
  const former = varying(vec3(0));
  const motion = () => {
    const release = chunk.y.div(128).add(seed.z.mul(0.24));
    const t = max(age.sub(release), 0);
    const expose = smoothstep(0, 0.33, t);
    const crush = smoothstep(seed.w.mul(2).add(3), seed.w.mul(2).add(4.1), age);
    const slide = max(lead.sub(start).sub(release.mul(19)), 0).mul(seed.z.mul(0.37).add(0.6)).mul(expose);
    const cycle = fract(chunk.y.add(age.mul(seed.z.mul(0.25).add(0.21))));
    const emerge = smoothstep(0, 0.15, cycle).mul(smoothstep(1, 0.84, cycle)).mul(smoothstep(0.44, 1.3, age));
    const travel = flow.flank(seed.z, side).add(cycle.mul(31).sub(31));
    // Across the flat lake reuse the first group of chunks. Each skips
    // twice under gravity and loses speed and height after impact.
    const lake = step(0.001, flow.lake);
    const hang = seed.w.pow2().mul(0.92).add(0.39);
    const period = hang.mul(1.46);
    const phase = fract(age.div(period).add(chunk.z));
    const elapsed = phase.mul(period);
    const second = step(hang, elapsed);
    const arcTime = elapsed.sub(second.mul(hang));
    const span = hang.mul(second.mul(-0.54).add(1));
    const leap = arcTime.mul(span.sub(arcTime)).mul(4.905);
    const advance = seed.z.mul(9.6).add(6.1);
    const skim = flow.front.add(3).add(elapsed.mul(advance)).sub(elapsed.pow2().mul(1.9));
    const s = mix(mix(travel, start.add(chunk.y).add(slide), plate), skim, lake);
    const line = flow.read(s);
    const road = flow.read(s, 1);
    const duration = seed.w.mul(0.55).add(0.44);
    const bounce = fract(age.div(duration).add(chunk.z));
    const height = mix(road.y, road.z, step(0, side));
    const banked = smoothstep(0.6, 2.2, height);
    const arch = bounce.mul(bounce.oneMinus()).mul(4);
    const shift = mix(mix(chunk.z.mul(3.1).sub(arch.mul(1.94)), chunk.z.mul(-1.9).sub(bounce.mul(0.7)).sub(0.42), banked), chunk.z.add(seed.w.mul(expose)), plate);
    const lateral = side.mul(mix(road.x.add(shift), chunk.y.mul(36).add(elapsed.mul(2.2)), lake));
    const centre = line.xy.add(line.zw.mul(lateral));
    const clearance = length(centre.sub(flow.eye.xz)).sub(length(seed.xy).mul(1.28));
    const near = smoothstep(2.2, 5.8, clearance);
    const landed = mix(1, smoothstep(0, 0.07, bounce).mul(smoothstep(1, 0.93, bounce)), banked);
    const loose = smoothstep(6, 11, clearance);
    const fist = mix(float(0.05).div(seed.x).min(1), 1, loose).mul(mix(0.3, 1.2, loose).sub(seed.z).mul(6).clamp(0, 1));
    const radius = mix(emerge.mul(landed).mul(fist), expose.mul(crush.oneMinus()).mul(banked.oneMinus()).mul(snowed(terrain, centre)), plate).mul(near).mul(smoothstep(4400, 4350, lead));
    const fall = bounce.mul(bounce).oneMinus().mul(height.mul(0.37).add(seed.z).min(2.65));
    const launch = mix(arch.mul(duration.pow2().mul(1.69)), fall, banked).add(seed.x.mul(0.74));
    const fractureAt = smoothstep(0.57, 0.82, cycle).mul(step(0.063, seed.x)).mul(step(seed.x, 0.13));
    const climb = mix(bounce.mul(-2).add(1).mul(duration).mul(6.76), bounce.mul(-3).div(duration), banked);
    const drift = mix(bounce.mul(-2).add(1).mul(-7.76), float(-0.7), banked).div(duration);
    const onIce = smoothstep(0.04, 0.105, flow.lake).mul(smoothstep(0.395, 0.31, flow.lake))
      .mul(smoothstep(0, 0.16, phase)).mul(smoothstep(1, 0.77, phase)).mul(near);
    const stride = mix(flow.pace.add(flow.step.mul(seed.z.mul(0.25).add(0.21)).mul(31)),
      flow.travel.add(flow.step.mul(advance.sub(elapsed.mul(3.8)))), lake);
    return { climb: mix(climb, span.sub(arcTime.mul(2)).mul(4.905), lake), drift: mix(drift, 2.2, lake),
      t, expose, crush, line, shift, centre, radius: mix(radius, onIce, lake),
      launch: mix(launch, leap.add(seed.x.mul(0.78)), lake), fractureAt: fractureAt.mul(lake.oneMinus()),
      bounce, duration, road, stride };
  };
  mat.positionNode = Fn(() => {
    const { t, expose, crush, line, shift, centre, radius, launch, fractureAt, climb, drift, road, stride } = motion();
    const shard = max(0, chunk.w.negate());
    const splitOff = shard.min(1);
    const thick = mix(seed.x.mul(seed.w.mul(0.34).add(0.78)), seed.z.mul(0.78).add(0.58), plate);
    const angle = mix(seed.w.mul(19).add(age.mul(seed.z.mul(5).add(3.3))).add(shard), seed.z.sub(0.5).mul(0.62).mul(expose), plate);
    const pitch = mix(seed.z.mul(27).add(age.mul(seed.w.mul(8).add(5.2))), sin(t.mul(2.7).add(seed.w.mul(8))).mul(expose).mul(0.32), plate);
    const fracture = sin(local.x.mul(6.1).add(local.z.mul(4.4)).add(seed.w.mul(47)).add(local.y.mul(2.3)));
    const split = local.z.mul(local.x).mul(seed.z.sub(0.5)).mul(0.58);
    const rough = vec3(local.x.add(split), local.y.add(fracture.mul(0.17)), local.z);
    const out = normalize(local.add(1e-5));
    const swell = float(0.74).toVar();
    const slope = vec3(0).toVar();
    for (const [k, deep] of [[2.3, 0.17], [4.1, 0.12], [7.3, 0.075]]) {
      const axis = normalize(vec3(sin(seed.z.mul(k * 19)), cos(seed.w.mul(k * 17)), sin(seed.w.mul(k * 23).add(k))).add(0.01));
      const phase = tsl.dot(out, axis).mul(k).add(seed.z.mul(k * 31)).add(shard.mul(2.1));
      swell.addAssign(sin(phase).mul(deep));
      slope.addAssign(axis.mul(cos(phase).mul(k * deep)));
    }
    const bumpy = normalize(out.sub(slope.sub(out.mul(tsl.dot(slope, out))).div(swell)));
    const block = mix(out.mul(swell), rough, plate);
    const intact = mix(fractureAt.mul(-0.57).add(1), smoothstep(0, 0.19, fractureAt).mul(0.46), splitOff);
    const shape = block.mul(vec3(seed.x, thick, seed.y)).mul(radius.mul(intact)).mul(fracture.mul(plate).mul(0.19).add(1));
    const turn = (v: N) => {
      const along = v.z.mul(cos(pitch)).sub(v.y.mul(sin(pitch)));
      return vec3(v.x.mul(cos(angle)).add(along.mul(sin(angle))), v.y.mul(cos(pitch)).add(v.z.mul(sin(pitch))), v.x.mul(sin(angle)).sub(along.mul(cos(angle))));
    };
    const { x: across, y: rise, z: dz } = turn(shape);
    const dx = mix(across, max(across.mul(side), shift.negate().add(0.25)).mul(side), plate);
    const scatter = fractureAt.mul(splitOff);
    const xz = centre.add(line.zw.mul(dx.add(shard.sub(1.5).mul(scatter)))).add(direction(line).mul(dz.sub(scatter.mul(shard).mul(0.41))));
    const bed = terrain.quickHeight(centre).toVar();
    If(plate.greaterThan(0), () => {
      const slope = terrain.quickHeight(centre.add(direction(line))).sub(terrain.quickHeight(centre.sub(direction(line)))).mul(0.5).clamp(-1.5, 1.5);
      bed.assign(max(terrain.quickHeight(xz).sub(0.34), bed.add(slope.mul(dz))));
    });
    const y = bed.add(rise).add(mix(launch.sub(scatter.pow2().mul(0.54)), thick.mul(0.24).sub(crush.mul(1.5)), plate));
    const p = vec3(xz.x, y, xz.y);
    dust.assign(shape);
    const rounded = mix(bumpy, normalGeometry, plate);
    former.assign(p.sub(vec3(line.w, road.w, line.z.negate()).mul(stride).add(vec3(line.z.mul(side).mul(drift), climb, line.w.mul(side).mul(drift)).mul(flow.step)).mul(plate.oneMinus())));
    const n = turn(rounded.div(vec3(seed.x, thick, seed.y)));
    const level = line.zw.mul(n.x).add(direction(line).mul(n.z));
    facing.assign(vec3(level.x, n.y, level.y));
    sun.assign(terrain.sunlit(p));
    clear.assign(shade.open(p));
    return p;
  })();
  const flat = dust.xz.add(dust.y.mul(vec2(0.62, 0.45))).add(seed.zw.mul(7));
  const grain = texture(snow, flat.div(1.3)).depth(CRUST) as N;
  const broken = texture(snow, flat.div(3.3)).depth(CHOP) as N;
  const tilt = grain.rg.sub(0.5).mul(2).add(broken.rg.sub(0.5).mul(1.6));
  const strata = dust.y.mul(23).add(broken.b.mul(5)).add(seed.w.mul(9)).sin();
  const layer = smoothstep(-0.4, -0.95, strata).mul(smoothstep(0.75, 0.3, normalize(facing).y.abs()));
  mat.colorNode = mix(SNOW.fresh, SNOW.old, layer.max(plate.oneMinus()));
  const normal = normalize(facing);
  const smooth = transformNormalToView(normal);
  mat.normalNode = transformNormalToView(normalize(normal.add(vec3(tilt.x, tilt.x.add(tilt.y).mul(0.3), tilt.y).mul(layer.mul(0.35).add(0.7)))));
  mat.aoNode = rebound(terrain.openness(positionWorld.xz).sky.mul(varying(vertexColor().r)).mul(mix(smoothstep(-0.9, 0.7, normal.y).mul(0.62).add(0.38), 1, plate)), float(0.9));
  const through = tsl.dot(normalize(positionWorld.sub(tsl.cameraPosition)), env.sunDir).max(0).pow(4);
  mat.emissiveNode = env.sunColor.mul(clear).mul(through).mul(plate.oneMinus()).mul(tsl.dot(normal, normalize(tsl.cameraPosition.sub(positionWorld))).abs().oneMinus().pow(3)).mul(0.05);
  mat.mrtNode = tsl.mrt({ motion: travelled(former) });
  (mat as N).setupLightingModel = () => new SnowLight(env.sunColor, float(1), vec3(0), float(0), smooth);
  (mat as N).sunlightNode = Fn(([shadow]: N[]) => shadow.mul(sun));
  const mesh = new THREE.Mesh(g, mat);
  mesh.receiveShadow = true;
  mesh.frustumCulled = false;
  mesh.onBeforeRender = () => shade.follow();
  const mist = new THREE.MeshBasicNodeMaterial({ transparent: true, depthWrite: false });
  mist.fog = false;
  const wake = varying(tsl.vec4(0));
  const light = varying(vec3(0));
  mist.vertexNode = Fn(() => {
    const { centre, line, launch, radius, bounce, duration, fractureAt, road } = motion();
    const spread = seed.x.mul(2.1).add(0.07).mul(radius);
    const lag = seed.x.mul(3.4).add(0.2).mul(radius);
    const slope = bounce.mul(-2).add(1).mul(duration).mul(0.16).add(road.w).clamp(-0.7, 0.7);
    const y = terrain.quickHeight(centre).add(launch);
    const p = vec3(centre.x, y, centre.y);
    const back = tsl.cameraViewMatrix.mul(tsl.vec4(direction(line).x.negate(), slope.negate(), direction(line).y.negate(), 0)).xy.mul(lag);
    const reach = length(back);
    const axis = back.div(reach.max(1e-4));
    const view = tsl.cameraViewMatrix.mul(tsl.vec4(p, 1));
    const alpha = radius.mul(smoothstep(0.8, 3.8, view.z.negate())).mul(fractureAt.mul(0.1).add(seed.w.mul(seed.w).mul(0.15).add(0.07)));
    wake.assign(tsl.vec4(local.x.mul(0.5).add(0.5), local.y, alpha, view.z));
    const floor = vec3(centre.x, terrain.quickHeight(centre).add(0.1), centre.y);
    light.assign(env.lit(vec3(0, 1, 0), p).mul(rebound(terrain.openness(centre).sky, float(0.9))).mul(0.95 / Math.PI).add(env.sunColor.mul(shade.open(floor)).mul(0.15)));
    return tsl.cameraProjectionMatrix.mul(tsl.vec4(view.xy.add(axis.mul(local.x.mul(spread.add(reach.mul(0.5))).add(reach.mul(0.3)))).add(vec2(axis.y.negate(), axis.x).mul(local.y.mul(spread))), view.z, 1));
  })();
  mist.colorNode = Fn(() => {
    const curl = wake.x.mul(wake.x.oneMinus()).mul(seed.w.sub(0.5).mul(0.8));
    const ribbon = vec2(wake.x, wake.y.sub(curl));
    const eddy = texture(env.noise, ribbon.mul(vec2(0.16, 0.13)).add(seed.zw).add(vec2(age.mul(-0.21), 0))).rg.sub(0.5);
    const profile = smoothstep(0.9, 0, ribbon.y.add(eddy.r.mul(0.8)).abs().add(eddy.g.mul(0.9))).mul(smoothstep(1, 0.1, length(vec2(wake.x.mul(2).sub(1), wake.y).add(eddy.mul(0.7)))));
    const density = profile.mul(smoothstep(1, 0.3, wake.x));
    const contact = depth ? smoothstep(-0.03, 0.5, wake.w.sub(depth.sample(tsl.screenUV).r)) : float(1);
    return tsl.vec4(light, density.mul(wake.z).mul(contact));
  })();
  const trails = particles(chips, mist, 1);
  trails.geometry.setAttribute('chunk', g.getAttribute('chunk'));
  trails.geometry.setAttribute('seed', g.getAttribute('seed'));
  return { mesh, trails, whole: chips, chips: loose, total: g.instanceCount };
}

