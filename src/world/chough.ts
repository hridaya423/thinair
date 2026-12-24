import * as THREE from 'three/webgpu';
import { dither, tsl, type N } from '../core/tsl';
import { Rigid } from '../engine/motion';
import type { Environment } from './env';
import type { Terrain } from './terrain';

const { abs, attribute, cameraPosition, cos, cross, dot, float, Fn, fract, mix, mrt, normalGeometry, normalize, positionGeometry, positionWorld, pow, reflect, sign, sin, smoothstep, step, uv, varying, vec2, vec3, vec4 } = tsl;

export const REACH = { full: 24, none: 31 };
const LOST = [50, 62];
const SWEEP = 2.4;

const rotate = (p: N, q: N) => p.add(cross(q.xyz, cross(q.xyz, p).add(p.mul(q.w))).mul(2));

export function plumage(env: Environment, terrain: Terrain, group: THREE.Group, eye: N, close: boolean) {
  const m = new THREE.MeshBasicNodeMaterial({ side: THREE.DoubleSide });
  const part = uv().x;
  const flex = uv().y;
  const paint = attribute('color', 'vec4');
  const wing = step(0.8, part);
  const legs = step(0.4, part).sub(wing);
  const tail = step(0.1, part).sub(legs).sub(wing);
  const p = positionGeometry;
  const span = abs(p.x);
  const side = sign(p.x);
  const arm = span.sub(0.028).max(0).min(0.15);
  const hand = span.sub(0.178).max(0);
  const around = arm.div(0.15).mul(1.2).add(0.35).sub(smoothstep(0, 0.03, hand).mul(p.z).mul(4));

  const joints = (suffix: string) => {
    const place = attribute('place' + suffix, 'vec4');
    const q = attribute('attitude' + suffix, 'vec4');
    const kept = attribute('stroke' + suffix, 'vec4');
    const beat = suffix ? vec4(mix(attribute('stroke', 'vec4').x, kept.x, SWEEP), kept.yzw) : kept;
    const own = fract(place.w.mul(vec2(97, 211))).sub(0.5).mul(beat.z);
    const bank = q.z.mul(q.w).sub(q.x.mul(q.y)).mul(side).mul(beat.z);
    const elbow = sin(beat.x).mul(beat.y).add(0.15).add(own.x.mul(0.4)).add(bank.mul(0.28));
    const wrist = sin(beat.x.sub(0.88)).mul(beat.y).mul(1.1).sub(0.1).add(own.y.mul(0.28)).sub(bank.mul(0.4));
    const drag = cos(beat.x.sub(1.15)).mul(beat.y).negate().add(0.42).mul(beat.z);
    const bend = drag.clamp(-0.3, 0.9).mul(paint.r.mul(0.5).add(0.75));
    return { place, q, beat, elbow, wrist, bend };
  };

  const pose = (suffix: string) => {
    const { place, q, beat, elbow, wrist, bend } = joints(suffix);
    const fold = beat.w;
    const gather = cos(beat.x).mul(beat.y).max(0);
    const tip = hand.mul(gather.mul(-0.26).add(1));
    const twist = p.z.mul(cos(beat.x.sub(0.5))).mul(beat.y).mul(hand.mul(1.4).add(0.06));
    const lift = p.y.add(twist).add(flex.mul(flex).mul(bend).mul(0.044));
    const x = arm.mul(cos(elbow)).add(tip.mul(cos(wrist))).sub(lift.mul(sin(wrist)).mul(hand.mul(20).min(1))).add(0.028).add(span.min(0.028).sub(0.028));
    const y = lift.add(arm.mul(sin(elbow))).add(tip.mul(sin(wrist)));
    const z = p.z.add(hand.mul(gather).mul(float(0.46).sub(p.z.mul(3)))).add(flex.mul(paint.r.sub(0.5)).mul(0.012));
    const rear = p.z.mul(smoothstep(0, 0.03, hand).mul(-0.75).add(1)).add(hand.mul(0.92)).add(0.012);
    const girth = smoothstep(0.02, 0.19, rear).mul(-0.032).add(smoothstep(-0.02, -0.07, rear).mul(-0.01)).add(0.044).add(p.y.mul(0.35));
    const folded = vec3(sin(around).mul(girth).mul(side), cos(around).mul(girth).mul(0.87).add(0.003), rear);
    const stand = vec3(p.x, p.z.sub(0.045).max(0).mul(-1.15).sub(0.03), p.y.add(0.03).mul(0.6).add(0.035));
    const fan = p.z.sub(0.078).max(0).mul(beat.z);
    const rudder = vec3(p.x.mul(fan.mul(3.6).add(1)).mul(fold.mul(-0.5).add(1)), p.y.sub(fan.mul(0.16)).add(fan.mul(span).mul(1.1)), p.z);
    const trunk = mix(mix(p, stand, legs.mul(float(1).sub(beat.z))), rudder, tail);
    const bird = mix(trunk, mix(vec3(x.mul(side), y, z), folded, fold), wing);
    return place.xyz.add(rotate(bird.mul(place.w), q));
  };

  m.positionNode = Fn(() => pose(''))();
  m.mrtNode = mrt({ motion: new Rigid(group).motion(positionWorld, Fn(() => pose('Last'))()) });
  const range = varying(attribute('place', 'vec4').xyz.distance(eye));
  const faded = smoothstep(REACH.full, REACH.none, range);
  const grain = dither(env.frame);
  m.maskNode = close ? grain.greaterThanEqual(faded) : grain.lessThan(faded).and(grain.greaterThanEqual(smoothstep(LOST[0], LOST[1], range)));
  m.maskShadowNode = float(1).greaterThan(0);

  const raised = Fn(() => {
    const { q, beat, elbow, wrist, bend } = joints('');
    const open = mix(elbow, wrist, smoothstep(0.15, 0.21, span)).add(flex.mul(bend).mul(0.6));
    const tilt = mix(open, around.negate(), beat.w).mul(wing).mul(side);
    const n = normalGeometry;
    return rotate(vec3(n.x.mul(cos(tilt)).sub(n.y.mul(sin(tilt))), n.x.mul(sin(tilt)).add(n.y.mul(cos(tilt))), n.z), q);
  });
  const facing = varying(raised());
  const vane = varying(uv(1));
  const tone = varying(paint);
  const plume = varying(wing.max(tail));
  const naked = varying(legs);
  m.colorNode = Fn(() => {
    const view = normalize(cameraPosition.sub(positionWorld)).toVar();
    const sun = env.sunDir;
    const bill = tone.b.sub(0.33).abs().lessThan(0.1);
    const pupil = tone.b.greaterThan(0.9);
    const bare = bill.or(pupil).or(naked.greaterThan(0.5));
    const flat = normalize(facing).toVar();
    const row = vane.y.div(9).toVar();
    const scale = vec2(fract(vane.x.mul(26).add(row.floor().mul(0.5))).sub(0.5), fract(row).sub(0.5));
    const across = normalize(cross(flat, vec3(0.3, 0.1, 0.9)));
    const ruffle = across.mul(scale.x).add(cross(flat, across).mul(scale.y)).mul(plume.oneMinus().mul(0.13));
    const bent = normalize(bare.select(flat, flat.add(ruffle)));
    const n = bent.mul(sign(dot(view, flat))).toVar();
    const direct = env.sunColor.mul(terrain.sunlit(positionWorld)).toVar();
    const ndl = dot(n, sun).toVar();
    const ndv = dot(n, view).clamp(0.02, 1).toVar();
    const edge = pow(ndv.oneMinus(), 5);
    const h = normalize(view.add(sun));
    const ndh = dot(n, h).max(0);

    const under = smoothstep(0.35, 1, vane.x).mul(0.45).mul(plume);
    const lap = plume.mul(smoothstep(0.3, 0, vane.y)).mul(0.4);
    const deep = float(1).sub(under).sub(lap).toVar();
    const rachis = smoothstep(0.1, 0.03, vane.x.abs()).mul(plume).mul(tone.g);
    const feather = mix(vec3(0.037, 0.038, 0.043), vec3(0.044, 0.043, 0.045), plume.mul(tone.g)).mul(tone.r.mul(0.5).add(0.75)).mul(rachis.mul(0.6).add(1)).mul(deep);
    const skin = pupil.select(vec3(0.004), bill.select(vec3(0.72, 0.42, 0.03), vec3(0.5, 0.075, 0.02)));
    const albedo = bare.select(skin, feather);

    const alpha = bare.select(pupil.select(0.1, 0.35), mix(0.46, 0.4, plume.mul(tone.g)));
    const a2 = alpha.mul(alpha);
    const spread = a2.div(ndh.mul(ndh).mul(a2.sub(1)).add(1).pow2().mul(Math.PI));
    const hue = fract(ndv.mul(1.7).add(tone.r.mul(0.35)));
    const sheen = mix(vec3(0.74, 1.1, 1.06), vec3(0.88, 0.86, 1.26), smoothstep(0.25, 0.75, hue));
    const base = bare.select(vec3(0.04), sheen.mul(0.045));
    const glint = base.add(pow(dot(view, h).clamp(0, 1).oneMinus(), 5).mul(0.5)).mul(spread).mul(0.25).div(mix(ndl.max(0).mul(ndv), 1, alpha.mul(0.5)).max(0.3)).mul(ndl.max(0)).mul(deep);
    const mirror = env.lit(reflect(view.negate(), n), positionWorld).div(Math.PI).mul(base.add(edge.mul(alpha.oneMinus()).mul(0.2))).mul(deep);

    const thin = plume.mul(tone.g).mul(tone.g).mul(smoothstep(0.35, 0.95, vane.y).mul(0.75).add(0.25)).mul(rachis.oneMinus()).mul(deep);
    const forward = pow(dot(view.negate(), sun).max(0), 6);
    const glow = vec3(0.03, 0.023, 0.018).mul(thin).mul(direct.mul(ndl.negate().max(0)).add(env.lit(n.negate(), positionWorld).mul(0.18)));
    const fringe = vec3(0.075, 0.053, 0.036).mul(plume).mul(tone.g.pow(3)).mul(smoothstep(0.72, 1, vane.x.abs()).max(smoothstep(0.92, 1, vane.y))).mul(forward).mul(direct);
    const halo = vec3(0.12, 0.09, 0.065).mul(plume.oneMinus()).mul(edge).mul(forward).mul(direct);
    const near = dot(view.negate(), sun).max(0).toVar();
    const glare = vec3(1.1, 1, 0.88).mul(env.sunColor.g).mul(near.pow(45).mul(0.28).add(near.pow(9).mul(0.025)));
    return glare.add(albedo.mul(env.lit(n, positionWorld).add(direct.mul(ndl.max(0)))).div(Math.PI).add(direct.mul(glint)).add(mirror).add(glow.add(fringe).add(halo).div(Math.PI)));
  })();
  return m;
}
