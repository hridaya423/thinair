import * as THREE from 'three/webgpu';
import { mulberry, noise1 } from '../../core/math';
import { rebound, SNOW, tsl, type N } from '../../core/tsl';
import { former, present, travelled, type Moment } from '../../engine/motion';
import type { Environment } from '../env';
import type { Site } from '../site';
import { pisteCover, pisteWear } from '../wear';
import { Kind, type Layout } from './layout';
import { SHEER } from '../snowlight';
import { netPoint, netPull } from './impact';
import { lanternSpill, stormLights } from './storm';

const { abs, attribute, cameraPosition, clamp, cos, exp, Fn, fract, fwidth, length, max, min, mix, normalLocal, normalize, positionGeometry, positionWorld, sin, smoothstep, step, texture, uv, varying, vec2, vec3, vec4 } = tsl;
const is = (a: N, k: number) => step(abs(a.sub(k)), 0.1);
const weave = () => fract(tsl.dot(tsl.screenCoordinate.xy, vec2(0.7548777, 0.5698403)));
const palette = (k: N) => mix(mix(vec3(0.009, 0.084, 0.56), vec3(0.92, 0.044, 0.009), is(k, 1)), mix(vec3(0.075, 0.072, 0.062), vec3(0.9, 0.83, 0.66), is(k, 3)), step(1.5, k));

class Drape extends (THREE as unknown as { PhysicalLightingModel: new () => any }).PhysicalLightingModel {
  constructor(private readonly thin: N, private readonly sun: N) {
    super();
  }

  direct(light: { lightDirection: N; lightColor: N; reflectedLight: N }, builder: unknown) {
    super.direct(light, builder);
    const turned = tsl.dot(tsl.normalView, light.lightDirection);
    const behind = tsl.sqrt(turned.mul(turned).add(0.2)).sub(turned).mul(0.5);
    const dye = tsl.diffuseColor.rgb;
    const past = light.lightColor.mul(2.4).min(this.sun);
    light.reflectedLight.directDiffuse.addAssign(past.mul(dye.mul(dye.add(0.55))).mul(behind).mul(this.thin).div(Math.PI));
  }
}

function instances(base: THREE.BufferGeometry, rows: number[], fields: Record<string, number>) {
  const g = new THREE.InstancedBufferGeometry();
  g.index = base.index;
  g.attributes = base.attributes;
  const stride = Object.values(fields).reduce((a, b) => a + b);
  g.instanceCount = rows.length / stride;
  const data = new THREE.InstancedInterleavedBuffer(new Float32Array(rows.length), stride);
  let offset = 0;
  for (const [field, n] of Object.entries(fields)) {
    g.setAttribute(field, new THREE.InterleavedBufferAttribute(data, n, offset));
    offset += n;
  }
  const hits = new THREE.InstancedBufferAttribute(new Float32Array(g.instanceCount * 3), 3);
  const impacts = new Float32Array(g.instanceCount * 3);
  for (let i = 0; i < impacts.length; i += 3) impacts[i] = -100;
  g.setAttribute('impact', hits);
  let lastX = Infinity, lastZ = Infinity;
  const update = (x: number, z: number) => {
    if ((x - lastX) ** 2 + (z - lastZ) ** 2 < 144) return;
    lastX = x;
    lastZ = z;
    let count = 0;
    for (let i = 0, k = 0; i < rows.length; i += stride, k += 3) {
      if ((x - rows[i]) ** 2 + (z - rows[i + 2]) ** 2 > 252 ** 2) continue;
      for (let j = 0; j < stride; j++) data.array[count * stride + j] = rows[i + j];
      hits.setXYZ(count++, impacts[k], impacts[k + 1], impacts[k + 2]);
    }
    g.instanceCount = count;
    data.needsUpdate = hits.needsUpdate = true;
  };
  const strike = (i: number, time: number, dx: number, dz: number) => {
    impacts[3 * i] = time;
    impacts[3 * i + 1] = dx;
    impacts[3 * i + 2] = dz;
    lastX = Infinity;
  };
  return { g, update, strike };
}

const HEAP = { around: 15, rings: [[0.03, -0.03], [0.045, 0.012], [0.07, 0.042], [0.095, 0.036], [0.125, 0.041], [0.165, 0.016], [0.23, -0.045]] };

function stakes() {
  const base = new THREE.CylinderGeometry(0.78, 1, 1.12, 6, 3).translate(0, 0.44, 0).toNonIndexed();
  const points = Array.from(base.attributes.position.array);
  const normal = Array.from(base.attributes.normal.array);
  const snow = new Array(points.length).fill(0);
  const random = mulberry(417);
  for (let i = 0; i < 18; i++) {
    const x = random() * 2 - 1, z = random() * 2 - 1, y = random();
    for (const [u, v] of [[-1, -1], [1, 0], [0, 1]]) {
      points.push(u * 0.75, v * 0.019, u * x);
      normal.push(0, 1, 0);
      snow.push(x, y + 0.1, z);
    }
  }
  const heap = new THREE.PlaneGeometry(1, 1, HEAP.around, HEAP.rings.length - 1);
  const { position, uv: grid } = heap.attributes;
  for (let i = 0; i < position.count; i++) {
    const [r, y] = HEAP.rings[Math.round((1 - grid.getY(i)) * (HEAP.rings.length - 1))];
    const turn = Math.round(grid.getX(i) * HEAP.around) % HEAP.around;
    const a = turn / HEAP.around * Math.PI * 2;
    const x = Math.cos(a), z = Math.sin(a);
    const wide = 1 + 0.27 * Math.sin(a * 2 + 1.3) + 0.15 * Math.sin(a * 5 + r * 19);
    const lump = 1 + 0.55 * noise1(turn * 0.71 + r * 23, 61) + 0.35 * Math.sin(a * 3 + 0.4);
    position.setXYZ(i, x * r * wide, y * (y > 0 ? lump : 1), z * r * wide);
  }
  heap.computeVertexNormals();
  const loose = heap.toNonIndexed().attributes;
  points.push(...loose.position.array);
  normal.push(...loose.normal.array);
  for (let i = 0; i < loose.position.count; i++) snow.push(0, -1, 0);
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(points, 3));
  geo.setAttribute('normal', new THREE.Float32BufferAttribute(normal, 3));
  geo.setAttribute('snow', new THREE.Float32BufferAttribute(snow, 3));
  return geo;
}

const hit = attribute('impact', 'vec3');
const since = (moment: Moment) => clamp(moment.time.sub(hit.x), 0, 3);
const rake = (point: N) => vec3(sin(point.x.mul(7.3)), 0, cos(point.z.mul(5.13))).mul(sin(point.x.mul(3.1).add(point.z)).mul(0.5).add(0.62)).mul(0.095);
const chance = (point: N, k: number) => fract(sin(point.x.mul(12.9).add(point.z.mul(78.2)).add(k)).mul(437.5));
const bend = (moment: Moment, h: N, base: N, top: N, flexible: N, cloth?: N) => {
  const age = since(moment);
  const swing = sin(age.mul(17)).mul(exp(age.mul(-3.7))).mul(2.02).mul(smoothstep(2, 1.6, age));
  const right = normalize(moment.right.xz);
  const offset = base.xz.sub(moment.eye.xz);
  const distance = length(vec3(offset, max(0, moment.eye.y.sub(top))));
  const brush = smoothstep(1.42, 0.71, distance).mul(flexible);
  const sign = step(0, tsl.dot(right, offset)).mul(2).sub(1);
  const outward = right.mul(sign.mul(0.9)).add(vec2(right.y, right.x.negate()).mul(0.43));
  const angle = mix(swing, max(swing, 1.07), brush);
  const direction = mix(hit.yz, outward, smoothstep(0, 0.48, brush));
  const lean = vec3(direction.x.mul(sin(angle)), cos(angle).sub(1), direction.y.mul(sin(angle))).add(rake(base)).mul(max(0, h));
  if (!cloth) return lean;
  const trail = vec3(right.y, 0, right.x.negate()).mul(length(cloth));
  return lean.add(mix(cloth, trail, brush));
};
const start = attribute('start', 'vec4');
const span = attribute('span', 'vec4');
const style = attribute('style', 'vec3');
const st = uv();

function painted(site: Site, env: Environment) {
  const root = attribute('root', 'vec4');
  const paint = attribute('paint', 'vec2');
  const snow = attribute('snow', 'vec3');
  const p = positionGeometry;
  const flake = step(0.01, snow.y);
  const mat = new THREE.MeshStandardNodeMaterial({ roughness: 0.51, side: THREE.DoubleSide });
  const steel = is(paint.y, 2);
  const collar = step(snow.y, -0.5);
  const stake = (width: N, moment = present) => {
    const age = since(moment);
    const local = p.mul(vec3(width, root.w, width));
    const flight = vec3(snow.x.add(hit.y), snow.y.mul(2).sub(age.mul(5)), snow.z.add(hit.z)).mul(age.mul(2.1));
    const fleck = local.mul(smoothstep(0.46, 0.16, age)).add(flight).add(vec3(0, snow.y.mul(root.w), 0));
    const lean = bend(moment, local.y, root, root.y.add(root.w), step(0, paint.x)).sub(rake(root).mul(local.y.mul(0.6).add(root.w.mul(0.4))).mul(steel));
    const pole = root.xyz.add(mix(local.add(lean), fleck, flake));
    const give = smoothstep(2.8, 0.35, length(pole.sub(tsl.uniform(netPoint)))).mul(smoothstep(0, 1, local.y));
    const spread = p.xz.mul(chance(root, 1).mul(0.6).add(0.65));
    const at = root.xz.add(spread);
    const heap = vec3(at.x, site.terrain.surface(at).add(p.y.mul(chance(root, 2).mul(1.4).add(0.5))), at.y);
    return mix(pole.add(tsl.uniform(netPull).mul(give)), heap, collar);
  };
  const drawn = max(abs(paint.x), length(root.xyz.sub(cameraPosition)).mul(site.terrain.pixel).mul(0.61).min(0.12));
  mat.positionNode = Fn(() => stake(drawn))();
  mat.mrtNode = tsl.mrt({ motion: travelled(Fn(() => stake(drawn, former))()) });
  mat.castShadowPositionNode = Fn(() => stake(max(abs(paint.x), 0.041)))();
  const a = varying(p.y);
  const age01 = varying(chance(root, 3));
  const slip = age01.sub(0.5).mul(0.11);
  const band = is(a.add(slip).mul(4), 3.52).max(is(a.sub(slip).mul(8), 6.55).mul(step(0.34, age01)));
  const paintId = varying(paint.y);
  const wear = texture(env.noise, positionWorld.xy.add(positionWorld.z).mul(vec2(4, 1.32))).g;
  const scraped = texture(env.noise, vec2(positionWorld.x.add(positionWorld.z).mul(7.1), positionWorld.y.mul(0.9))).r;
  const chipped = smoothstep(0.7, 0.86, wear.add(age01.mul(0.14))).max(smoothstep(0.66, 0.74, scraped).mul(0.7));
  const faint = mix(palette(paintId), vec3(0.62, 0.42, 0.36), age01.mul(0.3).mul(step(paintId, 1.5)));
  const tape = mix(vec3(0.8, 0.77, 0.7), vec3(0.34, 0.31, 0.27), smoothstep(0.45, 0.8, wear));
  const base = mix(mix(faint, vec3(0.62, 0.57, 0.5), chipped.mul(0.62)), tape, band.mul(is(paintId, 2).oneMinus()));
  const windward = smoothstep(0.25, 0.75, tsl.dot(tsl.normalWorldGeometry, vec3(-0.83, 0, 0.55)).add(scraped.sub(0.5)));
  const rime = windward.mul(smoothstep(0.63, 0.74, wear.add(age01.mul(0.22)).sub(a.mul(0.3)))).mul(is(paintId, 2).oneMinus());
  const white = varying(max(flake, collar)).max(rime);
  mat.colorNode = mix(mix(vec3(0.055, 0.043, 0.038), base, step(age01.mul(0.05).add(0.04), a)), SNOW.fresh, white);
  mat.roughnessNode = mix(wear.mul(0.35).add(0.36), 0.85, white);
  mat.aoNode = mix(1, rebound(site.terrain.openness(positionWorld.xz).sky, tsl.float(0.9)), white);
  mat.emissiveNode = lanternSpill(mat.colorNode).mul(varying(collar).oneMinus());
  return mat;
}

function sailcloth(site: Site, env: Environment) {
  const { time } = env;
  const hanging = is(span.w, Kind.Pendant);
  const cloth = new THREE.MeshStandardNodeMaterial({ side: THREE.DoubleSide, roughness: 0.88 });
  const v = uv().y.oneMinus();
  const u = mix(uv().x, mix(uv().x, 0.5, v.mul(0.99)), hanging);
  const blowing = (now: N) => sin(now.mul(3.8).add(style.y)).mul(0.29).add(0.76);
  const free = mix(u, v, hanging);
  const taut = is(span.w, Kind.Gate).mul(0.6).oneMinus();
  const folding = (now: N) => {
    const phase = free.mul(8.9).add(v.mul(3.1)).add(style.y).sub(now.mul(10.6).add(blowing(now)));
    return { phase, crease: phase.mul(2.21).sub(v.mul(11)).add(now.mul(4.5)) };
  };
  const billow = (moment: Moment) => Fn(() => {
    const gust = blowing(moment.time);
    const { phase, crease } = folding(moment.time);
    const wave = sin(phase).add(sin(crease).mul(0.27));
    const depth = free.mul(gust).mul(0.139).mul(taut);
    const wind = step(span.w, Kind.Sail).mul(gust).mul(0.24);
    const side = normalize(vec3(span.z.negate(), 0, span.x));
    const slope = cos(phase).add(cos(crease).mul(0.59)).mul(depth);
    const curl = cos(phase).mul(3.1).sub(cos(crease).mul(1.12)).mul(depth).div(start.w);
    if (moment === present) normalLocal.assign(normalize(side.sub(normalize(span.xyz).mul(slope.mul(9).add(wind))).add(vec3(0, curl, 0))));
    const flutter = side.mul(wave.mul(depth).add(wind.mul(u)).add(hanging.mul(v).mul(sin(phase.mul(0.41)).mul(0.21).add(0.18))));
    const curlTip = free.mul(free).mul(sin(phase.mul(1.3).add(v.mul(3.2)))).mul(0.058).mul(taut);
    const drop = curlTip.add(v.mul(start.w)).add(free.mul(gust.oneMinus()).mul(0.16).mul(taut)).sub(wave.mul(depth).mul(v.mul(0.41).add(0.14)));
    const h = style.z.add(span.y.mul(u)).sub(drop);
    const slack = free.mul(free).mul(gust).mul(0.15).mul(step(span.w, Kind.Sail));
    const lean = bend(moment, h, start, start.y, step(span.w, Kind.Sail), span.xyz.mul(u).mul(slack.oneMinus()));
    return start.xyz.sub(vec3(0, drop, 0)).add(flutter).add(lean);
  })();
  cloth.positionNode = billow(present);
  cloth.castShadowPositionNode = billow(present).sub(env.sunDir.mul(0.85));
  cloth.mrtNode = tsl.mrt({ motion: travelled(billow(former)) });
  const hem = smoothstep(0.025, 0.01, min(min(st.x, st.x.oneMinus()), min(st.y, st.y.oneMinus())));
  const traits = varying(vec4(style.x, style.y, span.w, fract(style.y.mul(7.31))));
  const own = traits.w;
  const hung = is(traits.z, Kind.Pendant);
  const ink = palette(traits.x).mul(0.6);
  const { phase, crease } = folding(time);
  const folds = varying(cos(phase).mul(0.72).add(cos(crease).mul(0.28)));
  const stripe = is(st.y.mul(3.1), 2.6).mul(is(traits.z, Kind.Sail));
  const blotch = texture(env.noise, st.mul(vec2(0.86, 1.65)).add(traits.y)).r;
  const faded = blotch.mul(0.37).add(0.71);
  const free01 = mix(st.x, st.y.oneMinus(), hung);
  const frays = texture(env.noise, vec2(mix(st.y, st.x, hung).mul(0.71), own)).r.sub(0.36).max(0).mul(0.03);
  const whole = free01.lessThan(frays.oneMinus());
  cloth.maskNode = whole;
  cloth.maskShadowNode = Fn(() => {
    tsl.depth.assign(tsl.viewZToReversedOrthographicDepth(tsl.positionView.z, tsl.cameraNear, tsl.cameraFar).mul(SHEER.steps).round().div(SHEER.steps));
    return whole;
  })();
  const rise = is(traits.z, Kind.Over), dive = is(traits.z, Kind.Under);
  const width = st.x.sub(0.5).abs();
  const height = mix(st.y, st.y.oneMinus(), dive);
  const tip = height.add(width.mul(0.86)).sub(0.78).abs();
  const arrow = smoothstep(0.13, 0.085, tip).mul(smoothstep(0.4, 0.34, width));
  const bar = smoothstep(0.1, 0.056, height.sub(0.19).abs()).mul(smoothstep(0.43, 0.39, width));
  const symbol = max(arrow, bar).mul(rise.add(dive));
  const sail = is(traits.z, Kind.Sail);
  const metre = vec2(length(varying(span.xyz)), mix(0.5, 3.5, sail));
  const pixel = length(positionWorld.sub(cameraPosition)).mul(site.terrain.pixel);
  const scuff = texture(env.noise, st.mul(metre).mul(vec2(3.1, 1.9)).add(own)).g;
  const px = st.x.sub(0.45).mul(1.7), py = st.y.sub(mix(0.47, 0.24, sail)).mul(mix(1.7, 7.8, sail));
  const print = smoothstep(0.052, 0.034, tsl.fract(px.add(abs(py).mul(0.62)).mul(4.1)).sub(0.5).abs().div(4.1)).mul(smoothstep(0.25, 0.23, abs(py))).mul(smoothstep(0.25, 0.24, px.add(abs(py).mul(0.62)).sub(0.01).abs())).mul(max(sail, is(traits.z, Kind.Gate))).mul(smoothstep(0.24, 0.5, blotch).mul(0.5).add(0.18)).mul(smoothstep(0.66, 0.58, scuff).mul(0.85).add(0.15));
  const sunned = mix(ink, vec3(tsl.dot(ink, vec3(0.3, 0.6, 0.1))).add(vec3(0.2, 0.13, 0.12)), own.mul(own).mul(0.34).mul(step(rise.add(dive), 0.5)));
  const color = mix(sunned, vec3(0.72, 0.69, 0.61), max(max(stripe, symbol), print)).mul(faded).mul(folds.mul(0.14).add(0.88)).mul(hem.mul(0.32).oneMinus());
  const sleeve = smoothstep(0.083, 0.065, st.x).mul(hung.oneMinus());
  const stitches = smoothstep(0.35, 0.5, fract(st.y.mul(metre.y).mul(210)).sub(0.5).abs().oneMinus().sub(0.25)).mul(smoothstep(0.004, 0.0012, pixel)).mul(smoothstep(0.004, 0.001, st.x.sub(0.072).abs())).mul(smoothstep(0.02, 0.09, st.y));
  const tie = smoothstep(0.045, 0.029, abs(st.y.sub(0.5).abs().sub(0.405))).mul(sleeve);
  const bleached = mix(color, color.mul(0.7).add(vec3(0.13, 0.105, 0.085)), smoothstep(0.45, 1, free01.add(blotch.mul(0.3)).sub(0.15)).mul(0.42));
  const soiled = mix(bleached, vec3(0.11, 0.09, 0.07), smoothstep(0.42, 0, st.y.add(blotch.mul(0.34)).sub(0.1)).mul(0.34));
  const trim = mix(soiled.mul(sleeve.mul(-0.29).add(1)), vec3(0.042, 0.029, 0.023), tie);
  cloth.colorNode = vec4(mix(trim, vec3(0.66, 0.58, 0.47), stitches.mul(0.37)), 1);
  cloth.emissiveNode = lanternSpill(cloth.colorNode);
  const at = st.mul(metre);
  const wander = own.mul(40).add(time.mul(2.3));
  const pull = vec2(sin(at.x.mul(19).add(at.y.mul(mix(7, 1.3, sail))).sub(wander)).add(sin(at.x.mul(31).sub(at.y.mul(mix(13, 2.1, sail))).sub(wander.mul(1.4))).mul(0.5)), sin(at.y.mul(9).add(at.x.mul(6)).add(own.mul(20)))).mul(mix(0.32, 0.12, sail)).mul(free01.mul(0.8).add(0.2)).add(vec2(scuff.sub(0.5).mul(0.1), 0));
  const drawnIn = smoothstep(0.55, 0.07, free01).mul(sin(st.y.sub(0.5).mul(mix(19, 60, sail)).mul(free01.mul(1.6).add(0.7)).add(own.mul(9)))).mul(mix(0.34, 0.12, sail));
  const across = varying(normalize(vec3(span.x, 0, span.z)));
  cloth.normalNode = normalize(tsl.normalView.add(tsl.transformNormalToView(across.mul(pull.x.mul(0.5)).add(vec3(0, pull.y.mul(0.15).add(pull.x.mul(0.35)).add(drawnIn), 0)))));
  const thin = mix(0.85, 0.3, max(max(sleeve, hem.mul(0.8)), max(stripe, print).mul(0.6)));
  (cloth as N).setupLightingModel = () => new Drape(thin, env.sunColor);
  return cloth;
}

function netting(env: Environment) {
  const mesh = new THREE.MeshStandardNodeMaterial({ side: THREE.DoubleSide, roughness: 0.88, transparent: true, depthWrite: false });
  mesh.forceSinglePass = true;
  mesh.positionNode = Fn(() => {
    const u = st.x, v = st.y;
    const sag = u.mul(u.oneMinus());
    const side = normalize(vec3(span.z.negate(), 0, span.x));
    const crease = sin(u.mul(12).add(style.y).add(v.mul(29)));
    const fold = smoothstep(0.26, 0.06, v).mul(sag);
    const own = chance(start, 4), next = chance(start, 5);
    const bow = sag.mul(own.mul(0.7).add(0.1)).add(fold.mul(crease).mul(0.23));
    const tilt = mix(rake(start), rake(start.xyz.add(span.xyz)), u).mul(v.oneMinus().mul(start.w).negate().add(1.65));
    const slack = v.mul(0.26).add(own.mul(0.95)).add(0.12);
    const untied = smoothstep(0.55, 1, u).mul(step(0.86, next)).mul(v).mul(0.62);
    const hem = sin(u.mul(9).add(style.y)).mul(v.oneMinus()).mul(own).mul(0.13);
    const drop = v.oneMinus().mul(start.w.mul(next.mul(0.24).add(0.8))).add(sag.mul(slack)).add(untied).add(hem);
    normalLocal.assign(normalize(side.add(vec3(0, fold.mul(crease), 0))));
    const sheet = start.xyz.add(span.xyz.mul(u)).add(tilt).add(side.mul(bow)).sub(vec3(0, drop, 0));
    const give = smoothstep(2.8, 0.35, length(sheet.sub(tsl.uniform(netPoint))));
    return sheet.add(tsl.uniform(netPull).mul(give));
  })();
  const size = varying(vec2(length(span.xyz), start.w));
  const metres = st.mul(size);
  const threads = metres.mul(13);
  const freq = fwidth(threads).max(0.001);
  const facing = abs(tsl.dot(tsl.normalView, tsl.positionViewDirection));
  const cord = smoothstep(0.92, 0.08, facing).mul(0.032).add(0.05);
  const centre = abs(fract(threads).sub(0.5));
  const area = freq.add(cord).mul(0.5).sub(centre).max(0).min(freq.min(cord)).div(freq);
  const wire = mix(area, vec2(cord), smoothstep(0.39, 0.95, freq));
  const web = wire.x.oneMinus().mul(wire.y.oneMinus()).oneMinus();
  const head = size.y.sub(metres.y);
  const rim = fwidth(head).max(0.001);
  const rope = rim.mul(0.5).add(0.02).sub(head).clamp(0, 0.02).div(rim).min(1);
  const braid = rim.mul(0.5).add(0.003).sub(abs(head.sub(0.052))).clamp(0, 0.006).div(rim);
  const hemCord = smoothstep(0.014, 0, metres.y);
  const edgeCord = max(hemCord, rope.add(braid).min(1));
  const veil = smoothstep(36, 4, length(positionWorld.sub(cameraPosition))).mul(0.68).add(0.32);
  const old = varying(chance(start, 6));
  const packed = texture(env.noise, metres.mul(vec2(0.43, 0.7)).add(varying(style.y))).rg;
  const filled = smoothstep(0.5, 0.8, packed.r.add(smoothstep(0.34, 0, metres.y).mul(0.3)).sub(0.14)).mul(smoothstep(0.42, 0.12, metres.y)).mul(1.35);
  const slump = fract(threads.x).sub(0.5).pow2().sub(0.08).mul(0.8).add(packed.g.sub(0.5).mul(0.7));
  const caught = mix(smoothstep(-0.07, 0.07, filled.sub(fract(threads.y)).add(slump.mul(step(0.05, filled)))), filled.min(1), smoothstep(0.35, 0.8, freq.y));
  const holed = smoothstep(0.03, 0, packed.g.sub(0.27).max(0)).mul(step(0.6, old)).oneMinus();
  const twine = mix(mix(vec3(0.61, 0.022, 0.009), vec3(0.89, 0.082, 0.012), edgeCord), vec3(0.62, 0.2, 0.11), old.mul(0.55));
  mesh.colorNode = vec4(mix(twine, SNOW.old.mul(0.72), caught), 1);
  mesh.opacityNode = max(web.mul(veil).mul(holed), edgeCord).max(caught.mul(0.85));
  mesh.maskShadowNode = max(web, edgeCord).greaterThan(weave());
  mesh.mrtNode = tsl.mrt({ motion: travelled(positionWorld) });
  return mesh;
}

export function gates(site: Site, group: THREE.Group, env: Environment, layout: Layout) {
  site.terrain.tracks.prepare = () => {
    site.terrain.tracks.cover(pisteCover(site));
    pisteWear(site, layout.poles);
  };
  const poles = instances(stakes(), layout.poles, { root: 4, paint: 2 });
  const panels = (rows: number[], x: number, y: number) => instances(new THREE.PlaneGeometry(1, 1, x, y), rows, { start: 4, span: 4, style: 3 });
  const fabric = panels(layout.cloth, 13, 7);
  const nets = panels(layout.nets, 10, 8);
  const mapping = nets.g.attributes.uv;
  for (let i = 0; i < mapping.count; i++) mapping.setY(i, mapping.getY(i) ** 1.65);
  const add = (geo: THREE.BufferGeometry, mat: THREE.MeshStandardNodeMaterial) => {
    const mesh = new THREE.Mesh(geo, site.terrain.shade(mat));
    mesh.frustumCulled = false;
    mesh.castShadow = mesh.receiveShadow = true;
    group.add(mesh);
  };
  add(poles.g, painted(site, env));
  add(fabric.g, sailcloth(site, env));
  add(nets.g, netting(env));
  const lanterns = stormLights(site, group, env, layout, (h, base, top, flexible) => bend(present, h, base, top, flexible));
  const clip = (id: number, vx: number, vz: number) => {
    if (!Number.isInteger(id) || id < 0 || id >= layout.poles.length / 6) return;
    const inv = 1 / Math.max(Math.hypot(vx, vz), 0.001);
    lanterns.strike(id, vx * inv, vz * inv);
    poles.strike(id, env.time.value, vx * inv, vz * inv);
    const i = layout.flags[id];
    if (i !== undefined) fabric.strike(i, env.time.value, vx * inv, vz * inv);
  };
  return {
    clip,
    update(x: number, z: number) {
      lanterns.update(x, z);
      poles.update(x, z);
      fabric.update(x, z);
      nets.update(x, z);
    },
  };
}
