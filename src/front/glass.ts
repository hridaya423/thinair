import * as THREE from 'three/webgpu';
import { tsl, type N } from '../core/tsl';
import { undevelop } from '../engine/film';
import { COAT, coating } from './coat';
import { type Dawn, speck } from './dawn';
import { condensate, DROPS } from './drops';
import { clouded, fine } from './noise';
import { Script } from './script';
import { glitter, HOAR } from './surface';
import { relief, SKIRT, THICK } from './title';

const {
  asin, attribute, Break, cameraPosition, cameraProjectionMatrix, cos, cross, dFdx, dFdy, dot, exp, float, floor, Fn, fract, fwidth, If, length, log2, Loop, max, mix, modelWorldMatrix, normalize, normalWorld, positionGeometry, positionWorld, pow, reflect, refract, screenSize, screenUV, sin, smoothstep, texture, uniform, uv, varying, vec2, vec3, vec4,
} = tsl;

const FLATTEN = vec3(0.4, 1.3, 1);
const TINT = { depth: 0.76, grey: 0.93 };
const FIELD = Math.tan((92 * Math.PI) / 360);
const SPAN = { x: 203.6, y: 89 };
const ICE = 1.31;
const BEND = 115;
const CROWN = 300;
const VALLEY = vec2(1920, 1080);
const MARCH = { steps: 44, step: 0.24 };
const RIM = 12;
const GASKET = 3.5;
const CORES = [[-32, 23, 6.5, 0.9, 0.05], [5.2, 27, 5, 0.8, -0.16], [-23.8, 14.5, 3.4, 0.7, 0], [27, 20, 5.5, 0.85, 0]];
const NEEDLES = [[-31.2, 33.4, -1.9, 2.6], [-16.4, 32, 1.2, 2.4], [-10.6, 15, 1.75, 3.2], [-5, 33, -1.4, 2.2], [13.6, 30.5, -1.5, 3], [21.2, 31.5, 1.5, 2.8], [33.5, 14.6, 1.3, 2.6]];

const wall = (at: N) => {
  const x = at.x.div(BEND);
  const z = x.pow2().oneMinus().max(0.02).sqrt();
  return normalize(vec3(x, at.y.div(CROWN).mul(z), z));
};

const exact = () => {
  const bare = normalize(normalWorld);
  const ideal = normalize(modelWorldMatrix.mul(vec4(wall(positionGeometry.mul(1000)), 0)).xyz);
  return dot(bare, ideal).greaterThan(0.99).select(ideal, bare);
};

export class Glass {
  readonly thaw = uniform(0);
  readonly live = uniform(0);
  readonly dive = uniform(0);
  readonly tilt = uniform(0);
  readonly dim = uniform(0);
  readonly aspect = uniform(16 / 9);
  readonly breath = uniform(0);
  readonly script: Script;
  readonly material = new THREE.MeshBasicNodeMaterial();
  readonly letters: THREE.MeshBasicNodeMaterial;
  readonly water: THREE.MeshBasicNodeMaterial;
  readonly icicle: THREE.MeshBasicNodeMaterial;
  private readonly drops = condensate();
  private readonly coat: THREE.DataTexture;
  private readonly relief = relief();

  constructor(private readonly dawn: Dawn, private readonly flowers: THREE.Texture, private readonly wear: THREE.Texture, private readonly wiped: THREE.Texture, private readonly valley: THREE.Texture) {
    this.script = new Script(dawn);
    this.coat = new THREE.DataTexture(half(coating()), COAT.angles, COAT.depths, THREE.RGBAFormat, THREE.HalfFloatType);
    this.coat.minFilter = this.coat.magFilter = THREE.LinearFilter;
    this.coat.needsUpdate = true;
    this.material.colorNode = vec4(this.frozen(uv(), exact()), 1);
    this.letters = this.cast();
    this.water = this.liquid();
    this.icicle = this.hanging();
  }

  private readonly world = Fn(([dir]: N[]) => {
    const spread = max(length(dFdx(dir)), length(dFdy(dir))).toVar();
    const sky = this.dawn.sky(dir.mul(vec3(-1, 1, 1)), log2(spread.mul(512).max(1)));
    const { x: lean, y: rise } = { x: cos(this.tilt), y: sin(this.tilt) };
    const upright = vec3(dir.x, dir.y.mul(lean).sub(dir.z.mul(rise)), dir.z.mul(lean).add(dir.y.mul(rise)));
    const flat = upright.xy.div(upright.z.max(0.12)).div(FIELD).mul(vec2(this.aspect.reciprocal(), 1));
    const held = flat.div(flat.pow2().pow2().add(1).pow(0.25));
    const at = mix(held.mul(vec2(0.5, -0.5)).add(0.5), screenUV, smoothstep(0.3, 0.75, this.dive));
    const run = at.mul(VALLEY);
    const level = log2(max(length(dFdx(run)), length(dFdy(run))).max(1)).sub(0.4).max(0);
    const seen = undevelop(texture(this.valley, at.clamp(0.002, 0.998), level).rgb).div(mix(this.dawn.printed, this.dawn.exposure, smoothstep(0.35, 0.8, this.dive)));
    return mix(sky, seen, this.live);
  });

  private readonly tinted = Fn(([at, facing]: N[]) => {
    const deposit = at.x.sub(0.56).mul(2).pow2().mul(at.x.lessThan(0.56).select(0.2, 0.13)).oneMinus().sub(at.y.sub(0.4).pow2().mul(0.18)).add(0.03);
    const r = texture(this.coat, vec2(facing.mul(1 - 1 / COAT.angles).add(0.5 / COAT.angles), deposit.sub(COAT.thin).div(COAT.thick - COAT.thin)), 0).rgb;
    // A silver base under the interference film. Keep the colours in bright
    // snow close to neutral, with a cooler centre and copper at grazing angles.
    const silver = mix(vec3(1.36, 1.05, 0.73), vec3(0.39, 0.85, 1.36), smoothstep(0.36, 0.95, facing));
    return mix(r, silver.mul(dot(r, vec3(0.3, 0.5, 0.2))), TINT.grey).mul(TINT.depth);
  });

  private readonly mirrored = Fn(([at, normal, bend]: N[]) => {
    const eye = normalize(cameraPosition.sub(positionWorld)).toVar();
    const shape = normalize(normal).toVar();
    const r = this.tinted(at, dot(eye, shape).clamp(0.02, 1)).toVar();
    const world = this.world(reflect(eye.negate(), normalize(shape.mul(FLATTEN).add(bend))));
    const half = dot(shape, normalize(eye.add(this.dawn.toward))).max(0);
    const glint = pow(half, 4200).mul(30).mul(this.dawn.disc).add(pow(half, 90).mul(0.03)).mul(smoothstep(0.35, 0, this.dive));
    return world.mul(r).add(vec3(0.0022, 0.003, 0.005)).add(this.dawn.sunlight.mul(glint).mul(r.add(0.04)));
  });

  private readonly beads = Fn(([at, level]: N[]) => {
    const size = vec2(DROPS.w, DROPS.h);
    const seat = texture(this.drops.seat, at).toVar();
    const form = texture(this.drops.form, at).toVar();
    const offset = seat.rg.mul(255).sub(128).div(1.6);
    const age = texture(this.flowers, at.sub(offset.div(size)), 1.5).r.sub(level).toVar();
    const lasting = seat.a.greaterThan(DROPS.stays).select(float(1), smoothstep(0.32, 0.035, age));
    const left = lasting.mul(smoothstep(-0.01, 0.055, age));
    const radius = seat.b.mul(255 / 16);
    const start = fract(seat.a.mul(5.3)).mul(0.6);
    const lost = smoothstep(start, start.add(0.32), left).oneMinus().mul(radius.add(1));
    const side = form.b.mul(255).sub(128).div(20).add(lost).toVar();
    const pixel = fwidth(at.mul(size)).length().mul(0.6).max(0.05);
    const visible = smoothstep(0.35, 0.9, radius.div(pixel));
    const mask = smoothstep(pixel, pixel.negate(), side.mul(2)).mul(visible);
    return vec4(form.rg.mul(255).sub(128).div(100), mask, fract(seat.a.mul(17.5)).sub(0.5));
  });

  private readonly wet = Fn(([bead, normal]: N[]) => {
    const eye = normalize(cameraPosition.sub(positionWorld));
    const axis = reflect(eye.negate(), normalize(normal.mul(FLATTEN)));
    const curve = bead.w.mul(0.36);
    const lens = vec3(bead.x.negate(), bead.y.add(bead.x.mul(curve)), 0);
    const dir = normalize(axis.mul(0.65).add(lens.mul(0.81)).add(vec3(0, bead.x.pow2().mul(0.24).add(curve), 0)));
    const view = this.world(dir);
    const bottom = smoothstep(-0.35, 0.58, lens.y.add(curve));
    const focus = smoothstep(0.22, 0.84, lens.y.add(curve)).mul(smoothstep(1.07, 0.78, length(bead.xy)));
    const through = view.mul(vec3(0.34, 0.47, 0.56)).mul(bottom.mul(0.68).add(0.093));
    const gleam = normalize(normal.sub(lens.mul(0.98)));
    const half = normalize(eye.add(this.dawn.toward));
    const glint = pow(dot(gleam, half).max(0), 620).mul(0.64);
    const fill = this.dawn.ambient(normal).mul(focus.mul(curve.add(0.97)).add(0.027));
    return through.add(fill).add(this.dawn.sunlight.mul(glint));
  });

  private readonly worn = Fn(([mirror, at, normal]: N[]) => {
    const marks = texture(this.wear, at).rgb.toVar();
    const half = normalize(normalize(cameraPosition.sub(positionWorld)).add(this.dawn.toward));
    const facing = dot(normal, half).max(0);
    const lit = this.dawn.sunlight.mul(dot(normal, this.dawn.toward).max(0).mul(0.1)).add(this.dawn.ambient(normal));
    const scratch = this.dawn.sunlight.mul(pow(facing, 24).mul(0.5)).add(this.dawn.ambient(normal).mul(0.12)).mul(marks.r).mul(0.6);
    const rim = attribute('color', 'vec4').r.mul(RIM).toVar();
    const band = smoothstep(GASKET + 0.12, GASKET - 0.12, rim);
    const foam = lit.mul(0.008).mul(fine(vec3(at.mul(vec2(SPAN.x, SPAN.y)).mul(3), 2.5)).mul(0.5).add(0.8));
    const bevel = smoothstep(0.55, 0.1, rim).mul(this.dawn.sunlight.mul(pow(facing, 6).mul(0.12)).add(this.dawn.ambient(normal).mul(0.5)));
    return mix(mirror.mul(band.mul(0.38).oneMinus()).add(foam.mul(band)), lit.mul(0.7), marks.g.mul(0.2)).add(scratch).add(bevel);
  });

  private frozen(at: N, normal: N): N {
    return Fn(() => {
      const mm = at.mul(vec2(SPAN.x, SPAN.y)).toVar();
      const grown = texture(this.flowers, at).toVar();
      const cleared = texture(this.wiped, at).r;
      const level = this.thaw.mul(1.1).oneMinus().sub(cleared.mul(0.85)).toVar();
      const soft = texture(this.flowers, at, 1.65).toVar();
      const warming = smoothstep(0, 0.08, level.oneMinus());
      const height = soft.g.mul(0.75).add(grown.g.mul(0.25)).toVar();
      const remaining = level.sub(soft.r).add(height.sub(0.36).mul(0.16)).toVar();
      const width = fwidth(remaining).mul(0.9).add(0.038);
      const present = mix(1, smoothstep(width.negate(), width, remaining), warming).toVar();
      const soaked = smoothstep(-0.13, 0.02, remaining.negate()).mul(warming).toVar();
      const film = smoothstep(-0.09, 0, remaining).mul(soaked).mul(height.mul(2.5).min(1)).toVar();
      const bead = this.beads(at, level).toVar();
      const tilt = mix(grown.ba, soft.ba, soaked).sub(0.5).mul(2);
      const n = normalize(normal.add(vec3(tilt, 0).mul(present).mul(soaked.mul(-1.9).add(2.6)))).toVar();
      const bend = vec3(soft.ba.sub(0.5), 0).mul(film.mul(0.16));
      const base = this.mirrored(at, normal, bend).toVar();
      tsl.If(bead.z.greaterThan(0), () => {
        base.assign(mix(base, this.wet(bead, normal), bead.z.mul(0.84)));
      });
      const mirror = this.worn(base, at, normal).mul(this.dim.mul(0.4).oneMinus()).toVar();
      const depth = mix(grown.g, height, soaked).mul(present);
      const thick = smoothstep(0.1, 0.92, depth).toVar();
      const veil = mix(0.09, 0.95, pow(thick, 1.1)).mul(clouded(vec3(mm.mul(0.11), 3.1)).mul(0.5).add(0.88).clamp(0.4, 1)).mul(present);
      const sun = dot(n, this.dawn.toward).mul(0.88).add(0.12).max(0.05);
      const white = HOAR.mul(this.dawn.sunlight.mul(sun).mul(0.25).add(this.dawn.ambient(n).mul(1.05)));
      const dry = white.mul(thick.mul(0.55).add(0.55)).add(glitter(this.dawn, vec3(mm, 0), 5.5, n, 0.5).mul(0.7));
      const glint = pow(dot(n, normalize(normalize(cameraPosition.sub(positionWorld)).add(this.dawn.toward))).max(0), 160);
      const sheen = white.mul(0.074).add(this.dawn.sunlight.mul(glint.mul(0.16)));
      const ice = mix(mirror, dry, veil.mul(soaked.oneMinus())).add(sheen.mul(film)).toVar();
      tsl.If(this.dive.greaterThan(0.35), () => {
        const ahead = reflect(normalize(positionWorld.sub(cameraPosition)), normalize(normal.mul(FLATTEN)));
        ice.assign(mix(ice, this.world(ahead), smoothstep(0.35, 0.8, this.dive)));
      });
      const fogged = this.breath.mul(smoothstep(0.38, 1, at.y)).mul(smoothstep(0.55, 0.15, at.x.sub(0.5).abs())).mul(clouded(vec3(mm.mul(0.05), 0.5)).mul(0.4).add(0.6)).mul(0.42);
      return this.script.over(mix(ice, HOAR.mul(this.dawn.ambient(normal).add(this.dawn.sunlight.mul(0.05))), fogged.mul(this.dive.oneMinus())), at, mm, normal);
    })();
  }

  private liquid() {
    const m = new THREE.MeshBasicNodeMaterial({ transparent: true });
    const n = normalize(normalWorld);
    const base = wall(positionGeometry.mul(1000));
    const cap = vec4(n.sub(base).mul(vec3(1, -1, 0)), 0);
    const rim = pow(dot(n, normalize(cameraPosition.sub(positionWorld))).abs().oneMinus(), 2);
    m.colorNode = vec4(this.wet(cap, base).add(this.dawn.ambient(n).mul(rim.mul(0.4))), smoothstep(0.3, 0.5, this.thaw));
    return m;
  }

  private hanging() {
    const m = new THREE.MeshBasicNodeMaterial({ transparent: true });
    m.colorNode = Fn(() => {
      const n = normalize(normalWorld).toVar();
      const eye = normalize(cameraPosition.sub(positionWorld)).toVar();
      const into = refract(eye.negate(), n, float(1 / ICE)).toVar();
      const level = vec3(into.x, 0, into.z);
      const far = normalize(n.sub(level.mul(dot(n, level).mul(2).div(dot(level, level).max(0.01))))).toVar();
      const out = refract(into, far.negate(), float(ICE)).toVar();
      const facing = dot(n, eye).clamp(0, 1);
      const mirror = facing.oneMinus().pow(5).mul(0.98).add(0.02);
      const mm = positionGeometry.mul(1000).toVar();
      const turn = clouded(vec3(mm.mul(0.9))).mul(1.4);
      const rings = sin(mm.y.mul(9.5).add(turn)).mul(0.5).add(sin(mm.y.mul(5.3).add(turn.mul(1.7)).add(1)).mul(0.5)).mul(0.5).add(0.5).toVar();
      const speckle = smoothstep(0.12, 0.6, fine(vec3(mm.mul(vec3(5, 2.6, 5)))).add(fine(vec3(mm.mul(vec3(11, 7, 11)))).mul(0.6)));
      const core = smoothstep(0.62, 0.97, facing.add(clouded(vec3(mm.mul(1.3))).mul(0.12))).mul(speckle.mul(0.55).add(0.3)).mul(rings.mul(0.55).add(0.45)).toVar();
      const band = smoothstep(0.1, 0.24, facing).mul(smoothstep(0.55, 0.3, facing)).mul(rings.mul(0.7).add(0.3)).toVar();
      const open = smoothstep(-0.72, -0.1, out.z).toVar();
      const seen = this.dawn.sky(out, float(3)).mul(open);
      const half = normalize(eye.add(this.dawn.toward));
      const near = pow(dot(n, half).max(0), 900).mul(3);
      const deep = pow(dot(far.negate(), normalize(this.dawn.toward.sub(into))).max(0), 240).mul(0.9);
      const gloss = this.dawn.sky(reflect(eye.negate(), n), float(2)).mul(mirror).add(this.dawn.sunlight.mul(near.add(deep)));
      const white = HOAR.mul(this.dawn.ambient(n).mul(0.9).add(this.dawn.sunlight.mul(0.07)));
      const toward = dot(far.negate(), this.dawn.toward).max(0);
      const milk = white.mul(core.mul(0.85).add(rings.mul(0.09)).add(0.03)).add(white.add(this.dawn.sunlight.mul(toward.mul(0.16))).mul(band.mul(0.8)));
      const solid = open.mul(0.9).max(mirror).max(core.mul(0.72)).max(band.mul(0.75)).add(rings.mul(0.09)).add(0.05).clamp(0, 1);
      const light = seen.mul(0.9).add(gloss).add(milk);
      return vec4(light.div(solid.max(near.add(deep).clamp(0, 1))), solid.max(near.add(deep).clamp(0, 1)));
    })();
    return m;
  }

  private readonly behind = (at: N): N => {
    const grown = texture(this.flowers, at, 1);
    const left = this.thaw.mul(1.1).oneMinus().sub(grown.r);
    return smoothstep(-0.04, 0.04, left).mul(mix(0.1, 0.9, smoothstep(0.1, 0.8, grown.g)));
  };

  private readonly bonded = (at: N, side: N): N => {
    const teeth = clouded(vec3(at.mul(1.9), 0.4)).mul(0.34).add(fine(vec3(at.mul(7), 1.7)).mul(0.2));
    return smoothstep(0.62, 0.02, side.abs().add(teeth)).mul(0.8);
  };

  private readonly flawed = Fn(([at, dir, edge]: N[]) => {
    const slope = dir.xy.div(dir.z.negate().max(0.2));
    const seen = (depth: N) => at.xy.add(slope.mul(at.z.sub(depth)));
    const sun = this.dawn.toward;
    const glow = this.dawn.ambient(vec3(0, 0.7, 0.7)).mul(1.5).toVar();
    const sum = vec4(0).toVar();
    const low = seen(float(0.9)).toVar();
    const high = seen(float(1.9)).toVar();
    const packed = (p: N, seed: number) => {
      const swell = clouded(vec3(p.y.mul(0.5), p.x.mul(0.04), seed)).mul(0.5).add(1);
      const core = CORES.map(([x, y, long, wide, lean]) => smoothstep(1.5, 0.35, length(vec2(p.x.sub(x).sub(p.y.sub(y).mul(lean)).div(swell.mul(wide)), p.y.sub(y).div(long))))).reduce((a, b) => a.max(b));
      return core.mul(smoothstep(0.2, 0.75, fine(vec3(p.mul(vec2(6.5, 4.2)), seed)).mul(0.5).add(fine(vec3(p.mul(vec2(13, 9)), seed + 5)).mul(0.5)).add(0.5).add(core.mul(0.3))));
    };
    const near = CORES.map(([x, y, long]) => length(low.sub(vec2(x, y)).div(vec2(3, long * 1.7)))).reduce((a, b) => a.min(b));
    If(near.lessThan(1), () => {
      const cloud = packed(low, 2).mul(0.72).max(packed(high, 9).mul(0.5)).mul(smoothstep(0.5, 1.5, edge.mul(1.6)));
      sum.assign(vec4(glow.mul(0.95).add(this.dawn.sunlight.mul(0.055)), 1).mul(cloud));
    });
    const middle = mix(low, high, 0.6).toVar();
    const spread = fwidth(middle).length().toVar();
    for (const [x, y, lean, long] of NEEDLES) {
      const p = middle.sub(vec2(x, y)).toVar();
      If(length(p).lessThan(long + 0.8), () => {
        const s = p.x.mul(Math.cos(lean)).add(p.y.mul(Math.sin(lean)));
        const t = p.y.mul(Math.cos(lean)).sub(p.x.mul(Math.sin(lean))).add(s.mul(p.x.add(p.y)).mul(0.03));
        const row = t.div(s.mul(0.06).add(0.4));
        const h = speck(vec3(floor(row), x, y)).toVar();
        const along = s.div(long).sub(h.x.mul(0.8));
        const inside = smoothstep(0, 0.04, along).mul(smoothstep(h.y.mul(0.45).add(0.5), h.y.mul(0.45).add(0.42), along)).mul(smoothstep(2.6, 2.4, row.abs()));
        const knots = fract(s.mul(h.z.mul(0.7).add(0.35)).add(h.x.mul(7))).sub(0.5).abs();
        const wide = knots.oneMinus().mul(0.26).mul(h.y.mul(0.8).add(0.25));
        const across = fract(row).sub(0.5).sub(h.z.sub(0.5).mul(0.3)).abs();
        const soft = spread.mul(1.7).clamp(0.02, 0.5);
        const body = smoothstep(wide.add(soft), wide.sub(soft), across).mul(smoothstep(0.5, 0.42, knots)).mul(inside);
        const shine = smoothstep(wide.mul(0.35), wide, across).mul(0.6).add(0.25);
        const a = body.mul(shine).mul(edge).mul(smoothstep(0.35, 0.9, h.y).mul(0.75));
        sum.assign(mix(sum, vec4(glow.add(this.dawn.sunlight.mul(0.06)), 1), a));
      });
    }
    for (const [depth, size, seed, share] of [[2.1, 1.1, 3, 0.36], [1.1, 0.6, 23, 0.34]]) {
      const p = seen(float(depth)).div(size);
      const cell = floor(p);
      const h = speck(vec3(cell, seed)).toVar();
      const radius = h.z.pow(4).mul(0.26).add(0.045);
      const u = fract(p).sub(0.5).sub(h.xy.sub(0.5).mul(0.5)).mul(vec2(1, h.x.mul(0.45).add(0.55))).div(radius);
      const r = length(u);
      const width = fwidth(p).length().div(radius).clamp(0.05, 1);
      const group = smoothstep(0.24, 0.5, clouded(vec3(cell.mul(size * 0.21), 7)));
      const here = h.y.lessThan(group.mul(share)).select(float(1), float(0));
      const ring = smoothstep(width.add(1), 1, r).mul(smoothstep(0.45, 1, r).pow(2).mul(0.72).mul(u.y.mul(0.35).add(0.65)).add(0.06));
      const lit = smoothstep(0.42, 0.1, length(u.sub(sun.xy.mul(0.62)))).mul(0.8).add(smoothstep(0.3, 0.05, length(u.add(sun.xy.mul(0.66)))).mul(0.35));
      const a = ring.max(lit.mul(smoothstep(1, 0.9, r))).mul(here).mul(edge);
      sum.assign(mix(sum, vec4(glow.add(this.dawn.sunlight.mul(lit.mul(0.16).add(0.02))), 1), a));
    }
    for (const [x, y, lean, long, tilt] of [[-19.4, 25.5, 1.02, 6.2, 0.62], [21.6, 23.2, 2.05, 5.1, -0.55]]) {
      const along = vec2(Math.cos(lean), Math.sin(lean));
      const across = vec2(-Math.sin(lean), Math.cos(lean));
      const gap = (depth: number) => {
        const q = seen(float(depth)).sub(vec2(x, y));
        const s = dot(q, along);
        return vec2(dot(q, across).sub(s.mul(s).mul(0.035)).sub(clouded(vec3(s.mul(0.55), x, 0)).mul(0.5)).sub(depth * tilt), s);
      };
      const low = gap(0.35).toVar();
      const high = gap(2.5).toVar();
      const t = low.x.div(low.x.sub(high.x)).toVar();
      const s = mix(low.y, high.y, t);
      const reach = smoothstep(long, long * 0.7, s.abs().add(fine(vec3(t.mul(3), s.mul(0.7), x)).mul(1.6)));
      const inside = smoothstep(0, 0.05, t).mul(smoothstep(1, 0.8, t)).mul(low.x.mul(high.x).lessThan(0).select(float(1), float(0)));
      const ribs = fine(vec3(s.mul(1.4), t.mul(9), x)).mul(0.5).add(0.5).pow(2);
      sum.assign(mix(sum, vec4(glow.mul(ribs.add(0.4)).add(this.dawn.sunlight.mul(ribs.pow(3).mul(0.14))), 1), inside.mul(reach).mul(ribs.mul(0.6).add(0.3)).mul(edge)));
    }
    return vec4(sum.rgb.div(sum.a.max(0.001)), sum.a);
  });

  private readonly outline = Fn(([start]: N[]) => {
    const f = this.relief(start.xy).toVar();
    const up = wall(start).toVar();
    const right = normalize(vec3(up.z, 0, up.x.negate()));
    const out = right.mul(f.y.negate()).add(cross(up, right).mul(f.z.negate()));
    const away = cameraPosition.sub(positionWorld);
    const pixel = length(away).mul(2000).div(cameraProjectionMatrix.element(1).element(1).mul(screenSize.y));
    const side = dot(normalize(out.add(up.mul(0.0001))), normalize(away)).max(0).mul(THICK * SKIRT).div(pixel);
    const inside = side.mul(start.z.div(THICK * SKIRT).min(1)).add(f.a.max(0).div(pixel));
    return smoothstep(0, 2.1, inside).pow(1.4);
  });

  private cast() {
    const m = new THREE.MeshBasicNodeMaterial({ transparent: true });
    const raw = positionGeometry.mul(1000);
    const rise = raw.z.add(BEND).pow2().add(raw.x.pow2()).sqrt().sub(BEND).add(raw.y.pow2().div(2 * CROWN)).clamp(0, THICK);
    const foot = vec2(raw.x.mul(BEND).div(rise.add(BEND)), raw.y.mul(rise.div(CROWN).oneMinus()));
    const tall = rise.div(THICK).mul(this.relief(foot).r).toVar();
    const base = vec3(foot, float(BEND ** 2).sub(foot.x.pow2()).sqrt().sub(BEND).sub(foot.y.pow2().div(2 * CROWN)));
    m.positionNode = base.add(wall(foot).mul(tall)).div(1000);
    const start = varying(vec3(foot, tall));
    m.colorNode = vec4(Fn(() => {
      const here = this.relief(start.xy).toVar();
      const up = wall(start).toVar();
      const right = normalize(vec3(up.z, 0, up.x.negate())).toVar();
      const over = cross(up, right).toVar();
      const inward = (d: N) => vec3(dot(d, right), dot(d, over), dot(d, up));
      const outward = (d: N) => right.mul(d.x).add(over.mul(d.y)).add(up.mul(d.z));
      const eye = normalize(cameraPosition.sub(positionWorld)).toVar();
      const seen = inward(eye.negate()).toVar();
      const skin = (f: N) => normalize(vec3(f.yz.negate(), 1));
      const n = skin(here).toVar();
      const plain = reflect(eye.negate(), up).toVar();
      const bent = reflect(eye.negate(), normalize(up.mul(FLATTEN))).toVar();
      const world = (d: N) => {
        const out = d.z.lessThan(0).select(vec3(d.xy, d.z.negate()), d);
        return normalize(bent.add(outward(out)).sub(plain));
      };
      const at = vec3(start.xy, start.z.min(here.r)).toVar();
      const dir = refract(seen, n, float(1 / ICE)).toVar();
      const kept = vec3(1).toVar();
      const out = vec3(0, 0, 1).toVar();
      const room = float(0.05).toVar();
      const frost = float(0).toVar();
      const free = float(0).toVar();
      const flaw = this.flawed(at, dir, smoothstep(0.25, 0.9, here.a)).toVar();
      const path = float(0).toVar();
      Loop(MARCH.steps, () => {
        const next = at.add(dir.mul(MARCH.step)).toVar();
        path.addAssign(MARCH.step);
        If(next.z.lessThan(0), () => {
          at.addAssign(dir.mul(at.z.div(dir.z.negate().max(0.01))));
          const side = this.relief(at.xy).a;
          const lens = vec2(asin(at.x.div(BEND).clamp(-0.99, 0.99)).div(1.7708).add(0.5), float(44).sub(at.y).div(89));
          frost.assign(frost.max(this.bonded(at.xy, side)).max(this.behind(lens)));
          kept.mulAssign(this.tinted(lens, dir.z.abs().clamp(0.02, 1)));
          dir.assign(vec3(dir.xy, dir.z.abs()));
          at.z.assign(0.001);
          room.assign(this.relief(at.xy).r);
        }).Else(() => {
          const f = this.relief(next.xy).toVar();
          const left = f.a.lessThan(-0.03).select(float(-0.2), f.r.sub(next.z)).toVar();
          If(left.lessThan(0), () => {
            at.addAssign(dir.mul(room.div(room.sub(left)).clamp(0, 1).mul(MARCH.step)));
            const face = skin(this.relief(at.xy)).negate().toVar();
            const through = refract(dir, face, float(ICE)).toVar();
            If(length(through).greaterThan(0.1), () => {
              out.assign(through);
              free.assign(1);
              Break();
            });
            dir.assign(reflect(dir, face));
            room.assign(0.01);
          }).Else(() => {
            at.assign(next);
            room.assign(left);
          });
        });
      });
      const missed = free.lessThan(0.5);
      out.assign(missed.select(dir, out));
      kept.mulAssign(missed.select(float(0.35), float(1)));
      kept.mulAssign(out.z.lessThan(0).select(vec3(TINT.depth), vec3(1)));
      const away = world(out).toVar();
      const half = normalize(eye.add(this.dawn.toward));
      const shape = normalize(outward(n)).toVar();
      const facing = dot(eye, shape).clamp(0, 1);
      const mirror = facing.oneMinus().pow(5).mul(0.98).add(0.018);
      const ray = this.world(away).add(this.dawn.sunlight.mul(pow(dot(outward(out), this.dawn.toward).max(0), 260).mul(1.6)));
      const gloss = this.world(world(reflect(seen, n))).mul(mirror).add(this.dawn.sunlight.mul(pow(dot(shape, half).max(0), 1800).mul(4)));
      const hoar = HOAR.mul(this.dawn.ambient(shape).mul(1.1).add(this.dawn.sunlight.mul(0.09)));
      const haze = exp(path.mul(-0.064)).oneMinus();
      const body = mix(mix(ray.mul(kept), hoar, frost), hoar.mul(vec3(0.82, 0.94, 1.06)), haze);
      const side = normalize(right.mul(here.y.negate()).add(over.mul(here.z.negate())).add(up.mul(0.001)));
      const across = dot(side, this.dawn.toward).toVar();
      const edge = smoothstep(1.15, 0.05, here.a).pow(2.2).mul(clouded(vec3(start.xy.mul(0.55), 9)).mul(1.1).add(fine(vec3(start.xy.mul(2.3), 4)).mul(0.3)).add(0.75).clamp(0.2, 1.3));
      const entered = this.dawn.sunlight.mul(across.max(0).mul(0.05).add(across.negate().max(0).mul(0.12)).add(0.02)).add(this.dawn.ambient(up).mul(0.4));
      const inside = this.dawn.sunlight.mul(0.005).add(this.dawn.ambient(up).mul(0.07)).mul(exp(here.a.max(0).mul(-0.35)));
      const glow = entered.mul(edge).add(inside).mul(vec3(0.84, 0.96, 1.04));
      return mix(body.mul(1.25).add(glow), flaw.rgb, flaw.a).mul(mirror.oneMinus()).add(gloss);
    })(), smoothstep(0.4, 0, this.dim).mul(smoothstep(0.55, 0.34, this.dive)).mul(this.outline(start)));
    return m;
  }
}

const half = (data: Float32Array) => Uint16Array.from(data, (v) => THREE.DataUtils.toHalfFloat(v));
