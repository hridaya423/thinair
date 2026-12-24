import * as THREE from 'three/webgpu';
import { mulberry, noise1 } from '../../../core/math';
import { rebound, SNOW, tsl, type N } from '../../../core/tsl';
import type { Environment } from '../../env';
import { BALES } from '../../hurdles';
import type { Site } from '../../site';

const { sin, cos, PI } = Math;
const { attribute, cameraPosition, clamp, cross, dot, float, floor, fract, length, max, mix, normalize, positionGeometry, positionWorld, step, texture, varying, vec2, vec3 } = tsl;
const fade = tsl.smoothstep as (a: N | number, b: N | number, x: N) => N;
const tau = 2 * PI;
const enum Part { Core, Band, Snow, Loose }
const STRAP = { low: 0.7, high: 0.95 };
const TWINE = [0.21, 0.43, 0.585, 1.06, 1.23];
const crown = BALES.height - 0.15;

const lumps = (a: number, y: number) => sin(a * 3 + y * 2.1) * 0.014 + sin(a * 5 - y * 5) * 0.011 + sin(a * 8 + y * 7 + 2) * 0.007 + noise1(a * 3.1 + y * 5.3, 7) * 0.009;

function girth(a: number, y: number) {
  const sag = 0.03 * Math.exp(-((y - 0.24) ** 2) * 9);
  const pinch = 0.022 * Math.exp(-((y - 0.83) ** 2) * 60);
  const over = Math.max(y - (crown - 0.13), 0) / 0.13;
  return BALES.radius - 0.02 + lumps(a, y) + sag - pinch - 0.13 * (1 - Math.sqrt(Math.max(1 - over * over, 0)));
}

export function baleBody() {
  const random = mulberry(3365);
  const position: number[] = [], at: number[] = [], edge: number[] = [], index: number[] = [];
  const grid = (columns: number, rings: number, part: Part, sample: (a: number, t: number, j: number) => number[], down = false) => {
    const start = position.length / 3;
    for (let j = 0; j <= rings; j++) for (let i = 0; i <= columns; i++) {
      const a = i / columns * tau;
      const [x, y, z, own = 0] = sample(i === columns ? 0 : a, j / rings, j);
      position.push(x, y, z);
      at.push(a, y, part, own);
      edge.push(0, 0, 0, 0);
      if (!i || !j) continue;
      const c = start + j * (columns + 1) + i, d = c - columns - 1;
      index.push(...(down ? [d - 1, c - 1, d, d, c - 1, c] : [d - 1, d, c - 1, d, c, c - 1]));
    }
  };
  grid(56, 21, Part.Core, (a, t) => {
    const y = -0.3 + (crown + 0.3) * (t < 0.72 ? t * 1.17 : 0.8424 + (t - 0.72) * 0.5629);
    const r = girth(a, y);
    return [r * sin(a), y, r * cos(a)];
  });
  grid(56, 6, Part.Band, (a, t, j) => {
    const slack = Math.max(sin(a * 2 + 0.8), 0) ** 3;
    const y = STRAP.low + (STRAP.high - STRAP.low) * t + 0.017 * sin(a * 2 + 1) + 0.008 * sin(a * 5) - slack * 0.02 * (1 - t);
    const fold = sin(a * 13 + t * 5) * 0.004 + sin(a * 23 - t * 8) * 0.003 + slack * 0.016 * sin(t * PI * 2.5 + a * 3);
    const r = girth(a, y) + 0.016 + fold - (j === 0 || j === 6 ? 0.011 : 0);
    return [r * sin(a), y, r * cos(a), t];
  });
  grid(40, 8, Part.Snow, (a, t) => {
    const ragged = 0.94 + 0.05 * sin(a * 2 + 1.1) + 0.035 * sin(a * 5 + 2.3) + 0.045 * noise1(a * 4.7, 18) * Math.min(1, a, tau - a);
    const q = Math.min(t * 8 / 7, 1);
    const s = ragged * sin(q * PI / 2) ** 0.85 * (t === 1 ? 0.93 : 1);
    const r = s * (BALES.radius - 0.035);
    const x = r * sin(a), z = r * cos(a);
    const droop = 0.13 * (1 - Math.sqrt(Math.max(1 - Math.max((s - 0.8) / 0.22, 0) ** 2, 0)));
    const heap = 0.105 + 0.035 * sin(x * 5 + 1) * cos(z * 4) + 0.012 * sin(x * 13 + z * 9);
    return [x - 0.02, crown + 0.012 - droop + (t === 1 ? -0.03 : heap * Math.sqrt(Math.max(1 - (q * 0.98) ** 6, 0))), z, s];
  }, true);
  grid(40, 4, Part.Snow, (a, t) => {
    const lee = 0.5 + 0.5 * sin(a + 0.6);
    const high = 0.05 + 0.15 * lee * lee + 0.03 * sin(a * 4) + 0.02 * sin(a * 9 + 1);
    const y = (high + 0.08) * t ** 1.7 - 0.08;
    const r = girth(a, y) - 0.012 + (0.16 + 0.2 * lee) * (1 - t) ** 1.3;
    return [r * sin(a), y, r * cos(a)];
  });
  const p = new THREE.Vector3(), way = new THREE.Vector3(), radial = new THREE.Vector3(), side = new THREE.Vector3();
  for (let i = 0; i < 820; i++) {
    const a = random() * tau, rim = i % 4 === 0;
    const y = rim ? crown - random() * 0.12 : 0.03 + random() * (crown - 0.05);
    if (y > STRAP.low - 0.02 && y < STRAP.high + 0.02) continue;
    const torn = noise1(a * 1.9, 5) + noise1(y * 5 + a, 8) > 0.35;
    const r = girth(a, y) - 0.008;
    radial.set(sin(a), rim ? 0.45 : 0, cos(a)).normalize();
    way.set(cos(a), 0, -sin(a)).multiplyScalar(random() < 0.5 ? 1 : -1).addScaledVector(radial, 0.08 + random() ** 2 * (torn || rim ? 1.3 : 0.6));
    way.y += (random() - 0.5) * 0.7;
    way.normalize();
    side.crossVectors(way, radial).normalize().applyAxisAngle(way, (random() - 0.5) * 1.6);
    p.set(r * sin(a), y, r * cos(a));
    const long = (0.05 + random() ** 2 * 0.2) / 2, wide = 0.0011 + random() * 0.0011, tone = random();
    const start = position.length / 3;
    for (let j = 0; j < 3; j++) {
      for (const hand of [-1, 1]) {
        position.push(p.x, p.y, p.z);
        at.push(a, y, Part.Loose, tone);
        edge.push(side.x * hand, side.y * hand, side.z * hand, wide);
      }
      p.addScaledVector(way, long);
      way.y -= 0.02 + random() ** 3 * 0.3;
      way.normalize();
      if (j) index.push(start + j * 2 - 2, start + j * 2 - 1, start + j * 2, start + j * 2 - 1, start + j * 2 + 1, start + j * 2);
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(position, 3));
  g.setAttribute('at', new THREE.Float32BufferAttribute(at, 4));
  g.setAttribute('edge', new THREE.Float32BufferAttribute(edge, 4));
  g.setIndex(index).computeVertexNormals();
  const n = g.attributes.normal;
  for (let i = 0; i < n.count; i++) {
    const a = at[i * 4], part = at[i * 4 + 2];
    if (part === Part.Loose) n.setXYZ(i, sin(a), 0.25, cos(a));
    else if (a === 0) for (let k = i; k < n.count && at[k * 4 + 2] === part; k++) if (at[k * 4] === tau) {
      p.fromBufferAttribute(n, i).add(way.fromBufferAttribute(n, k)).normalize();
      n.setXYZ(i, p.x, p.y, p.z);
      n.setXYZ(k, p.x, p.y, p.z);
      break;
    }
  }
  return g;
}

export function baleMaterial(site: Site, env: Environment, heading: number) {
  const m = new THREE.MeshStandardNodeMaterial({ side: THREE.DoubleSide });
  const { terrain } = site;
  const root = attribute('root', 'vec4'), hit = attribute('strike', 'vec3'), edge = attribute('edge', 'vec4');
  const c = tsl.cos(root.w), s = tsl.sin(root.w);
  const turn = (v: N) => vec3(v.x.mul(c).sub(v.z.mul(s)), v.y, v.x.mul(s).add(v.z.mul(c)));
  const across = (v: N) => v.x.mul(cos(heading)).add(v.z.mul(sin(heading)));
  const nip = varying(float(0));
  m.positionNode = tsl.Fn(() => {
    const p = positionGeometry;
    const tie = fade(0.18, 0.71, p.y).mul(fade(1.4, 0.97, p.y));
    const up = p.y.add(tie.mul(hit.y).mul(0.6)).add(p.x.mul(0.05).sub(p.z.mul(0.035)).mul(p.y.min(1))).add(p.y.mul(tsl.sin(root.w.mul(7))).mul(0.045));
    const pad = turn(vec3(p.x.add(p.y.mul(0.042)), up, p.z)).toVar();
    const off = across(pad);
    const over = off.abs().sub(0.46).max(0).mul(step(off.mul(hit.z), 0));
    const push = over.mul(0.82).mul(tsl.sign(off));
    nip.assign(fade(0, 0.13, over).max(fade(0.12, -0.06, up).mul(0.4)));
    pad.x.subAssign(push.mul(cos(heading)));
    pad.z.subAssign(push.mul(sin(heading)));
    const world = root.xyz.add(pad);
    const wide = max(edge.w, length(world.sub(cameraPosition)).mul(terrain.pixel).mul(0.45).min(0.006)).mul(step(0.0001, edge.w));
    return root.xyz.add(pad.add(turn(edge.xyz).mul(wide)).mul(step(hit.x, -0.5)));
  })();

  const at = varying(attribute('at', 'vec4')), seed = varying(fract(root.w.mul(1.713)));
  const n = normalize(varying(turn(tsl.normalGeometry)));
  const is = (k: Part) => step(at.z.sub(k).abs(), 0.3);
  const strap = is(Part.Band), white = is(Part.Snow), loose = is(Part.Loose);
  const x = at.x.mul(BALES.radius), y = at.y;
  const px = length(positionWorld.sub(cameraPosition)).mul(terrain.pixel).max(0.0004);
  const noise = (u: N, v: N) => texture(env.noise, vec2(u, v).add(seed.mul(5.7))).rg as N;
  const broad = noise(x.div(1.95), y.div(1.3));
  const wisps = noise(x.div(1.95).add(y.mul(0.21)), y.div(0.17));
  const strands = noise(x.div(0.65).sub(y.mul(0.5)), y.div(0.047));
  const flat = positionWorld.xz.add(positionWorld.y.mul(0.6)).div(0.45);
  const grit = noise(mix(x.div(0.3), flat.x, white), mix(y.div(0.27), flat.y, white));
  const chance = (v: N) => fract(tsl.sin(v).mul(43758.55));

  const near = fade(0.0052, 0.0016, px);
  const lay = [[0.0062, 0.05, 0.17], [0.0051, -0.17, 0.11], [0.0071, 0.31, 0.14], [0.0055, -0.62, 0.09]].map(([pitch, slope, long], k) => {
    const v = y.add(x.mul(slope)).add(wisps.r.sub(0.5).mul(0.03)).div(pitch);
    const row = floor(v), f = fract(v).mul(2).sub(1);
    const u = x.div(long).add(chance(row.mul(12.9898).add(k * 3.7)).mul(9));
    const own = chance(floor(u).mul(78.233).add(row.mul(37.719)).add(k));
    return { f, own, on: step(own, [1, 0.62, 0.45, 0.24][k]).mul(step(f.abs(), 0.86)) };
  });
  const top = lay.reduce((under: { f: N; own: N; on: N }, over) => ({
    f: mix(under.f, over.f, over.on), own: mix(under.own, over.own.div(0.62).min(1), over.on), on: max(under.on, over.on),
  }));
  const relief = mix(strands.r.mul(0.6).add(wisps.g.mul(0.4)), top.on.mul(float(1).sub(top.f.mul(top.f).mul(0.6))).mul(top.own.mul(0.45).add(0.55)), near.mul(0.7));

  const torn = fade(0.56, 0.68, broad.g.mul(0.72).add(wisps.r.mul(0.28)));
  const damp = fade(0.52, 0.05, y.add(broad.r.sub(0.5).mul(0.55)).add(wisps.g.sub(0.5).mul(0.12)));
  const stain = fade(0.52, 0.7, noise(x.div(0.71), y.div(3.1)).r).mul(0.5);
  const tone = mix(strands.g.mul(0.5).add(wisps.r.mul(0.5)), mix(top.own, at.w, loose), near.mul(0.65).max(loose));
  const grey = mix(vec3(0.25, 0.212, 0.155), vec3(0.44, 0.385, 0.29), tone);
  const gold = mix(vec3(0.3, 0.2, 0.085), vec3(0.56, 0.43, 0.215), tone);
  const wet = mix(vec3(0.07, 0.053, 0.033), vec3(0.17, 0.13, 0.08), tone);
  const dry = mix(mix(grey, gold, torn.mul(0.85).max(loose.mul(at.w).mul(0.7)).add(0.1)), wet, damp.max(stain).mul(0.88));

  const cord = TWINE.map((h, i) => y.sub(h).sub(tsl.sin(at.x.mul(2 + i % 2).add(i * 2.1)).mul(0.011)).sub(broad.r.sub(0.5).mul(0.03)).abs()).reduce((a, b) => a.min(b));
  const thread = clamp(px.mul(0.5).add(0.0016).sub(cord).div(px), 0, 1).mul(float(0.0032).div(px).min(1));
  const dent = fade(0.02, 0.002, cord);
  const mesh = (d: number) => {
    const q = fract(x.add(y.mul(d)).div(0.034)).sub(0.5).abs().mul(0.034);
    return clamp(px.mul(0.5).add(0.0006).sub(q).div(px), 0, 1).mul(float(0.0012).div(px).min(1));
  };
  const net = mesh(0.42).max(mesh(-0.42)).mul(torn.oneMinus()).mul(0.75);
  const shade = relief.mul(0.75).add(0.36).mul(dent.mul(0.4).oneMinus());
  const hay = mix(mix(dry, vec3(0.42, 0.42, 0.38), net), vec3(0.3, 0.235, 0.15), thread.mul(torn.mul(0.5).oneMinus()));

  const t = at.w;
  const worn = fade(0.35, 0.75, broad.r.mul(0.6).add(grit.g.mul(0.4)));
  const dye = mix(vec3(0.36, 0.026, 0.02), vec3(0.45, 0.1, 0.07), worn);
  const crease = noise(x.div(0.9).add(y.mul(0.55)), y.div(1.1).sub(x.mul(0.23)));
  const rubbed = fade(0.62, 0.7, crease.r.mul(0.6).add(grit.r.mul(0.4)));
  const stripe = fade(0.035, 0.028, t.sub(0.21).abs().min(t.sub(0.79).abs()));
  const mud = fade(0.65, 0.05, t.add(broad.g.sub(0.5).mul(1.3))).mul(0.55).add(fade(0.5, 0.72, crease.g).mul(0.3));
  const hem = fade(0.012, 0.004, t.sub(0.07).abs().min(t.sub(0.93).abs()));
  const lap = x.sub(1.31).sub(y.sub(0.82).mul(0.08));
  const seam = fade(0.007, 0.002, lap.abs());
  const weave = tsl.sin(x.mul(2600)).mul(tsl.sin(y.mul(2600))).mul(fade(0.0011, 0.0004, px));
  const cloth = mix(mix(mix(dye, vec3(0.56, 0.54, 0.49), stripe.mul(rubbed.mul(0.8).oneMinus()).mul(0.85)), vec3(0.5, 0.33, 0.28), rubbed.mul(0.3)), vec3(0.12, 0.095, 0.07), mud)
    .mul(weave.mul(0.12).add(1)).mul(hem.mul(0.3).oneMinus()).mul(seam.mul(0.7).oneMinus());

  const windward = fade(0.1, 0.8, dot(n, vec3(-0.83, 0.2, 0.55)).add(broad.r.sub(0.5)));
  const lodged = fade(0.6, 0.86, wisps.g.mul(0.24).add(strands.g.mul(0.16)).add(grit.g.mul(0.24)).add(broad.g.mul(0.36)).add(windward.mul(0.14)).add(fade(0.3, 0.02, y).mul(0.16)).add(fade(1.1, crown, y).mul(0.12)))
    .max(strap.mul(fade(0.93, 0.985, t.add(broad.r.sub(0.5).mul(0.13))))).mul(loose.oneMinus());
  const powder = max(white, lodged.mul(0.92));
  m.colorNode = mix(mix(hay.mul(mix(shade, 1, loose)), cloth, strap), mix(SNOW.old, SNOW.fresh, grit.g), powder);
  m.roughnessNode = mix(mix(0.78, worn.mul(0.2).add(0.45).add(mud.mul(0.3)), strap), 0.84, powder);
  const open = nip.mul(0.85).oneMinus();
  const lit = open.mul(mix(relief.mul(0.5).add(0.5), 1, max(strap, loose)));
  m.aoNode = mix(lit, rebound(open, float(0.9)), white);

  const east = normalize(cross(vec3(0, 1, 0.001), n)), north = cross(n, east);
  const lean = top.f.mul(-0.75).mul(top.on).mul(near).add(strands.r.sub(0.5).mul(1.1)).add(wisps.g.sub(0.5).mul(0.8));
  const ruck = vec2(crease.r.sub(0.5), crease.g.sub(0.5)).mul(0.75).add(vec2(seam.mul(-0.6), weave.mul(0.06)));
  const flake = vec2(grit.r.sub(0.5), grit.g.sub(0.5)).mul(0.3);
  const tilt = mix(mix(vec2(broad.r.sub(0.5).mul(0.4), lean).mul(loose.oneMinus()), ruck, strap), flake, powder);
  m.normalNode = tsl.transformNormalToView(normalize(n.add(east.mul(tilt.x)).add(north.mul(tilt.y))));
  const view = normalize(positionWorld.sub(cameraPosition));
  const rim = fade(0.35, 0.05, dot(view, n).abs()).mul(loose);
  m.emissiveNode = env.sunColor.mul(terrain.sunlit(positionWorld)).mul(gold).mul(dot(view, env.sunDir).max(0).pow(2)).mul(rim).mul(0.35 / PI);
  return terrain.shade(m);
}
