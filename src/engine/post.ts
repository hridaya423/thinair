import * as THREE from 'three/webgpu';
import { bloom } from 'three/addons/tsl/display/BloomNode.js';
import { ao } from 'three/addons/tsl/display/GTAONode.js';
import { ssgi } from 'three/addons/tsl/display/SSGINode.js';
import { dither, rebound, tsl, type N } from '../core/tsl';
import { contact } from './contact';
import { develop, grain, sensor } from './film';
import { finer } from './finer';
import { Lens } from './lens';
import { advanceMotion, former, normalOf, present, remember, laid, worldMotion, worldNormal } from './motion';
import { Even } from './even';
import { Resolve } from './resolve';
import { shutter } from './shutter';
import type { Environment } from '../world/env';
import { penumbra } from '../world/snowlight';
import type { CloudSea } from '../world/clouds';
import type { Tier } from './quality';

const {
  asin, atan, clamp, diffuseColor, dot, float, Fn, getViewPosition, length, Loop, mix, mrt, normalize, output, pass, perspectiveDepthToViewZ, rtt,
  exp, screenSize, smoothstep, sqrt, step, uniform, uv, vec2, vec3, vec4,
} = tsl;

// A fixed lens preserves the shape of the image during acceleration.
// Increasing curvature with FOV made the centre zoom in at take-off.
const BEND = 0.2;
const VEIL = 0.019;
const LOCAL = 0.5;
const OPEN = 0.2;
const SHAFT = 700;
const KEEN = 0.84;
const EDGE = 0.36;
const READOUT = 0.008;
const SKEW = 0.012;
const ARM = 4;
const squash = (c: N) => c.div(c.add(1));
const ninefold = (at: N, size: N) => {
  const place = at.mul(size).sub(0.5).toConst();
  const f = place.fract().toConst();
  const ends = [f.oneMinus().add(1).toConst(), f.add(1).toConst()];
  const spots = [place.floor().add(vec2(1).div(ends[0])).sub(0.5).div(size).toConst(), place.floor().add(f.div(ends[1])).add(1.5).div(size).toConst()];
  return [[0, 0], [1, 0], [0, 1], [1, 1]].map(([x, y]) => ({ at: vec2(spots[x].x, spots[y].y).toConst(), share: ends[x].x.mul(ends[y].y) }));
};

export class Post {
  cut = true;
  readonly exposure = uniform(1);
  readonly rush = uniform(0);
  readonly balance = uniform(new THREE.Vector3(1, 1, 1));
  readonly blur = uniform(0.5);
  readonly lens = new Lens();
  private readonly reel = uniform(new THREE.Vector2());
  private readonly turned = new THREE.Quaternion();
  private readonly held = new THREE.Quaternion();
  private readonly optics = uniform(new THREE.Vector3(1, 1, 0));
  private readonly cabin = uniform(0);
  private readonly pipeline: THREE.RenderPipeline;
  private readonly scenePass: N;
  readonly distance: N;
  private readonly still: N;
  private readonly scaled: N[] = [];
  private readonly sunUv = uniform(new THREE.Vector2());
  private readonly sunSeen = uniform(0);
  private readonly sunAhead = uniform(0);
  private readonly bloomNode: N;
  private readonly point = new THREE.Vector3();

  constructor(
    private readonly renderer: THREE.WebGPURenderer,
    scene: THREE.Scene,
    air: THREE.Scene,
    private readonly camera: THREE.PerspectiveCamera,
    private readonly env: Environment,
    clouds: CloudSea,
    readonly tier: Tier,
  ) {
    if (tier.name !== 'low') env.sun.shadow.filterNode = penumbra(env.frame);
    const scenePass = pass(scene, camera, { type: THREE.HalfFloatType, samples: 0 });
    this.scenePass = scenePass;
    const surface = { ...(tier.name !== 'low' && { normal: worldNormal }), ...(tier.bounce && { albedo: laid(diffuseColor.rgb, output.a) }) };
    const targets = mrt({ output, motion: worldMotion, ...surface }) as N;
    for (const name of ['motion', ...Object.keys(surface)]) targets.setBlendMode(name, new THREE.BlendMode(THREE.MaterialBlending));
    scenePass.setMRT(targets);
    for (const name in surface) scenePass.getTexture(name).type = THREE.UnsignedByteType;
    const raw = scenePass.getTextureNode('output');
    const depth = scenePass.getTextureNode('depth');
    const motion = scenePass.getTextureNode('motion');

    let color: N = raw.rgb;
    const normal = tsl.sample((at: N) => normalOf(scenePass.getTextureNode('normal').sample(at).xy));
    const [world, inverse] = [uniform(camera.matrixWorld), uniform(camera.projectionMatrixInverse)];
    const ambientAt = (at: N) => env.lit(
      normalize(world.mul(vec4(normal.sample(at), 0)).xyz),
      world.mul(vec4(getViewPosition(at, depth.sample(at).r, inverse), 1)).xyz,
    ).div(Math.PI);
    const sunlight = (scale: number) => {
      const reached = this.target(vec4(contact(depth, camera, env.sunDir, this.frame), 0, 0, 1), scale);
      return () => {
        const offset = vec2(0.5).div(vec2(reached.size()));
        const cross = vec2(offset.x, offset.y.negate());
        return reached.sample(uv().add(offset)).r.add(reached.sample(uv().sub(offset)).r)
          .add(reached.sample(uv().add(cross)).r).add(reached.sample(uv().sub(cross)).r).mul(0.25);
      };
    };
    if (tier.name === 'medium') {
      const around = ao(depth, normal, camera) as N;
      around.resolutionScale = 0.3;
      around.samples.value = 8;
      around.radius.value = 1.4;
      around.useTemporalFiltering = true;
      const reached = sunlight(0.6);
      color = Fn(() => {
        const seen = raw.sample(uv()).rgb;
        const ambient = ambientAt(uv()).mul(0.9).min(seen);
        const closed = rebound(around.getTextureNode().sample(uv()).r, float(0.7)).oneMinus();
        const away = scenePass.getViewZNode().negate();
        return ambient.mul(closed.mul(smoothstep(140, 50, away)).oneMinus()).add(seen.sub(ambient).mul(reached()));
      })();
    }
    if (tier.bounce) {
      const [near, far] = [uniform(camera.near), uniform(camera.far)];
      const sources = tsl.sample((at: N) => vec4(raw.sample(at).rgb.min(float(1.3).div(this.exposure)).mul(step(ARM, perspectiveDepthToViewZ(depth.sample(at).r, near, far).negate())), 1));
      const around = ssgi(sources, depth, normal, camera) as N;
      around.resolutionScale = 0.5;
      [around.sliceCount.value, around.stepCount.value] = tier.bounce;
      around.radius.value = 7;
      around.useScreenSpaceSampling.value = false;
      around.thickness.value = 1.2;
      around.giIntensity.value = 3;
      const albedo = scenePass.getTextureNode('albedo');
      const reached = sunlight(1);
      const [glow, openness] = [around.getGINode(), around.getAONode()];
      const spot = (at: N) => getViewPosition(at, depth.sample(at).r, inverse);
      const steady = Fn(() => {
        const [here, facing] = [spot(uv()).toConst(), normal.sample(uv()).toConst()];
        const [sum, weight] = [vec4(0).toVar(), float(0).toVar()];
        const add = (at: N, near: N) => {
          const light = glow.sample(at).rgb.toConst();
          const share = near.div(dot(light, vec3(0.2126, 0.7152, 0.0722)).mul(this.exposure).mul(24).add(1)).toConst();
          sum.addAssign(vec4(light, openness.sample(at).r).mul(share));
          weight.addAssign(share);
        };
        add(uv(), float(0.02));
        for (const { at, share } of ninefold(uv(), vec2(glow.size()))) {
          add(at, smoothstep(0.02, 0.004, dot(spot(at).sub(here), facing).abs().div(here.z.abs().add(1))).mul(share));
        }
        return sum.div(weight);
      });
      color = Fn(() => {
        const seen = raw.sample(uv()).rgb;
        const paint = albedo.sample(uv()).rgb;
        const nearby = steady().toConst();
        const open = nearby.a;
        const light = nearby.rgb;
        const estimate = paint.mul(ambientAt(uv()));
        const least = seen.max(0).div(estimate.max(1e-5));
        const ambient = estimate.mul(least.x.min(least.y).min(least.z).min(1));
        const away = scenePass.getViewZNode().negate();
        const shaded = seen.sub(ambient.mul(1.3)).max(0).mul(reached().oneMinus());
        return seen.sub(shaded).add(paint.mul(light).sub(ambient.mul(rebound(open, paint).oneMinus())).mul(smoothstep(420, 120, away)));
      })();
    }
    const veil = this.target(clouds.fragment(depth), tier.cloudScale);
    color = clouds.blend(color, veil, uv());
    const composed = this.target(vec4(color.min(vec3(400)), 1), 1);
    const even = new Even(this.exposure);
    const resolved = new Resolve(composed, depth, motion, camera, even) as N;
    resolved.currentFrameWeight = 0.12;
    const drift = pass(air, camera, { type: THREE.HalfFloatType, samples: 0, depthBuffer: false }) as N;
    this.distance = this.target(vec4(scenePass.getViewZNode(), smoothstep(6, 185, scenePass.getViewZNode().negate()), exp(scenePass.getViewZNode().div(SHAFT)).oneMinus(), 1), 1);
    const motes = drift.getTextureNode();
    const still = resolved.getTextureNode();
    this.still = still;
    const radius = uv().sub(0.5);
    const opening = this.blur.mul(mix(0.3, 3.2, smoothstep(0.04, 0.4, dot(radius, radius))));
    const swept: N = tier.motionBlur ? shutter(still, motion, this.distance, opening, dither(this.frame), resolved.shake) : still;
    const sharp = rtt(Fn(() => {
      const offset = vec2(0.6).div(vec2(motes.size()));
      const cross = vec2(offset.x, offset.y.negate());
      const a = motes.sample(uv().add(offset)).add(motes.sample(uv().sub(offset)))
        .add(motes.sample(uv().add(cross))).add(motes.sample(uv().sub(cross))).mul(0.25);
      return vec4(even.press(swept.rgb.mul(a.a.oneMinus()).add(a.rgb).max(0)), still.sample(uv()).a);
    })(), null, null, { depthBuffer: false, type: THREE.HalfFloatType });

    const mist = this.target(Fn(() => {
      const sum = vec3(0).toVar();
      for (let x = -2; x <= 2; x++) for (let y = -2; y <= 2; y++) sum.addAssign(even.open(sharp.sample(uv().add(vec2(x, y).mul(vec2(0.0028, 0.005)))).rgb).min(vec3(30)));
      const sun = float(0).toVar();
      for (let i = 0; i < 25; i++) {
        const r = Math.sqrt((i + 0.5) / 25);
        const tap = vec2(Math.cos(i * 2.4) * r * 0.077, Math.sin(i * 2.4) * r * 0.122);
        const light = even.open(sharp.sample(uv().add(tap)).r).mul(this.exposure);
        sun.addAssign(smoothstep(0.19, 0.52, light));
      }
      return vec4(sum.div(25), smoothstep(1, 12, sun).oneMinus());
    })(), 0.125);
    const region = this.target(Fn(() => {
      const sum = vec2(0).toVar();
      for (let x = -3; x <= 3; x++) for (let y = -3; y <= 3; y++) {
        const weight = Math.exp((x * x + y * y) / -7);
        const light = dot(mist.sample(uv().add(vec2(x, y).mul(vec2(0.034, 0.055)))).rgb, vec3(0.2126, 0.7152, 0.0722));
        sum.addAssign(vec2(tsl.log2(light.mul(this.exposure).max(0.01)), 1).mul(weight));
      }
      return vec4(sum.x.div(sum.y), 0, 0, 1);
    })(), 0.03);
    this.bloomNode = bloom(sharp, 0.26, 0.72, 1) as N;
    this.bloomNode.highPassFn = Fn(([{ input, threshold }]: N[]) => {
      const c = even.open(input.rgb);
      return vec4(c.mul(smoothstep(threshold, threshold.mul(1.4), dot(c, vec3(0.2126, 0.7152, 0.0722))).add(VEIL)), 1);
    });
    const seen = dot(env.ambientUp, vec3(0.2126, 0.7152, 0.0722)).mul(this.exposure);
    const snow = this.lens.caked(uv(), this.aspect, seen.div(seen.add(0.12)).mul(0.68).add(0.22), tsl.texture(env.noise)).toVar();
    const drop = this.lens.drops(uv(), this.aspect, tsl.texture(env.noise)).toVar();
    const at = this.through(uv()).add(drop.xy).sub(this.reel.mul(uv().y.sub(0.5))).toVar();
    const texel = float(0.8).div(vec2(motion.size()));
    const span = [[1, 0.4], [-0.4, 1], [-1, -0.4], [0.4, -1]].map(([x, y]) => this.distance.sample(at.add(texel.mul(vec2(x, y)))).gb).reduce((a: N, b: N) => a.add(b)).mul(0.25).toVar();
    const [distant, airy] = [span.x, span.y];
    const glare = distant.mul(0.89).add(0.11);
    let lit: N = Fn(() => {
      const c = at.sub(0.5);
      const field = dot(c, c).mul(2).clamp(0, 1);
      const fringe = field.mul(0.0007).mul(this.cabin.oneMinus());
      const upscaled = smoothstep(1.15, 1.9, screenSize.x.div(float(motion.size().x)));
      const px = vec2(field.mul(0.12).add(0.86).add(upscaled.mul(0.1))).div(screenSize);
      const g = sharp.sample(at);
      const taps = [[0.9, 0.4], [-0.4, 0.9], [-0.9, -0.4], [0.4, -0.9]].map(([x, y]) => sharp.sample(at.add(px.mul(vec2(x, y)))).rgb.toConst());
      const spread = taps.reduce((a: N, b: N) => a.add(b)).mul(0.25);
      const [right, down, left, up] = taps.map((c: N) => squash(even.open(c)).toConst());
      const blurred = right.add(left).add(down).add(up).mul(0.25);
      const base = vec3(sharp.sample(at.sub(c.mul(fringe))).r, g.g, sharp.sample(at.add(c.mul(fringe))).b);
      const soft = squash(even.open(base));
      const detail = squash(even.open(g.rgb)).sub(blurred);
      const contrast = dot(detail.abs(), vec3(0.2126, 0.7152, 0.0722));
      const strength = mix(upscaled.mul(0.36).add(0.61), 0.94, field).mul(smoothstep(1, 4, g.a)).mul(this.cabin.mul(-0.35).add(1)).mul(distant.mul(-0.39).add(1));
      const top = right.max(left).max(down.max(up));
      const range = top.sub(right.min(left).min(down.min(up)));
      const bright = dot(blurred.div(blurred.oneMinus()), vec3(0.2126, 0.7152, 0.0722)).mul(this.exposure);
      const gain = strength.mul(smoothstep(0.28, 0.04, contrast)).mul(smoothstep(0.52, 0.12, range)).mul(mix(1, 0.6, smoothstep(0.45, 0.95, bright)));
      const room = top.sub(soft).max(0).mul(1.6).add(0.02).min(soft.oneMinus().mul(0.3));
      const optical = smoothstep(0.07, 0.32, range).mul(upscaled.mul(0.34).add(EDGE));
      const level = clamp(soft.add(clamp(detail.mul(gain), soft.mul(-0.3), room)), 0, 0.995);
      const crisp = even.open(mix(even.press(level.div(level.oneMinus())), spread, optical));
      return mix(crisp, mist.sample(at).rgb.mul(1.05), drop.z.add(snow.a.mul(2)).clamp(0, 1).mul(0.92));
    })().add(this.bloomNode.getTextureNode().sample(at).rgb.mul(mix(0.52, 1, distant).add(this.cabin.mul(0.54))));

    if (tier.rays) {
      const world = uniform(camera.matrixWorld);
      const bright = this.target(Fn(() => {
        const open = smoothstep(9000, 26000, scenePass.getViewZNode().negate());
        const c = still.sample(uv()).rgb.min(vec3(30));
        const d = uv().sub(this.sunUv).mul(vec2(this.aspect, 1));
        const offset = uv().sub(0.5).mul(vec2(this.aspect, -1)).mul(this.optics.y.mul(2));
        const ray = world.mul(vec4(normalize(vec3(offset, -1)), 0)).xyz;
        const cloud = tsl.texture(env.noise).sample(ray.zy.mul(vec2(0.15, 0.58)).add(env.time.mul(0.0007))).level(2).r;
        const thickness = smoothstep(0.32, 0.66, cloud.add(ray.y.sub(env.sunDir.y).mul(1.8)));
        return vec4(c.mul(open).mul(smoothstep(0.55, 0.0, length(d))), thickness);
      })(), 0.25);
      const rays = this.target(Fn(() => {
        const toSun = this.sunUv.sub(uv());
        const stepUv = toSun.mul(clamp(float(0.7).div(length(toSun).max(0.001)), 0, 0.92)).div(28);
        const p = uv().add(stepUv.mul(dither(this.frame))).toVar();
        const sum = vec3(0).toVar();
        const w = float(1).toVar();
        Loop(28, () => {
          sum.addAssign(bright.sample(p).rgb.mul(w));
          p.addAssign(stepUv);
          w.mulAssign(0.955);
        });
        const source = bright.sample(uv());
        const scatter = smoothstep(0.4, 1.6, source.g.mul(this.exposure));
        return vec4(sum.div(17), scatter.mul(source.a.sub(0.42)).mul(this.sunAhead));
      })(), 0.25);
      const lowSun = smoothstep(12, 3, env.sunEl);
      const amber = mix(vec3(1), vec3(1.38, 1.24, 0.6), lowSun);
      const shafts = ninefold(at, vec2(rays.size())).map((tap) => rays.sample(tap.at).mul(tap.share)).reduce((a: N, b: N) => a.add(b)).div(9);
      lit = lit.mul(shafts.a.mul(1.36).add(1)).add(shafts.rgb.mul(this.sunSeen).mul(amber).mul(0.14).mul(airy));
      const spots = [[0, 0], [0.006, 0.004], [-0.005, 0.007], [0.004, -0.008], [-0.007, -0.004]];
      const struck = spots.map(([x, y]) => dot(bright.sample(this.sunUv.add(vec2(x, y))).rgb, vec3(1 / 3))).reduce((a: N, b: N) => a.add(b)).div(5);
      const edge = this.sunUv.sub(0.5).abs();
      const framed = smoothstep(0.52, 0.47, edge.x).mul(smoothstep(0.52, 0.47, edge.y));
      const wide = vec2(this.aspect, 1);
      const slope = this.sunUv.sub(0.5).mul(wide).mul(this.optics.y.mul(2));
      const scale = this.optics.z.add(1).div(sqrt(dot(slope, slope).add(1)).mul(this.optics.z).add(1));
      const centre = slope.mul(scale).div(this.optics.x.mul(2)).div(wide).add(0.5);
      lit = lit.add(this.lens.flare(uv(), centre, this.aspect, smoothstep(14, 6.8, env.sunEl)).mul(env.sunColor).mul(amber).mul(struck.div(18).clamp(0, 1)).mul(framed).mul(this.sunAhead).mul(glare));
    }

    const lift = region.sample(at).r.add(0.6).mul(-LOCAL).clamp(-0.5, 1.7);
    lit = lit.mul(tsl.exp2(lift.mul(this.cabin.mul(-0.58).add(1))));
    const shade = mist.sample(at).a.mul(distant.oneMinus()).mul(smoothstep(1.6, 3, env.sunEl));
    this.pipeline = new THREE.RenderPipeline(renderer, this.grade(lit, snow, shade, mix(1, OPEN, distant)));
    this.pipeline.outputColorTransform = false;
  }

  private readonly aspect = uniform(1.777);
  private readonly frame = uniform(0);

  private readonly through = Fn(([q]: N[]) => {
    const { x: scale, y: tangent, z: d } = this.optics;
    const wide = vec2(this.aspect, 1);
    const p = q.sub(0.5).mul(2).mul(wide);
    const r = length(p).max(1e-4);
    const k = r.mul(scale).div(d.add(1));
    const angle = atan(k).add(asin(k.mul(d).div(sqrt(k.mul(k).add(1)))));
    const bent = tsl.tan(angle).div(tangent);
    return p.div(r).mul(bent).div(wide).mul(0.5).add(0.5);
  });

  private focus() {
    const tangent = Math.tan((this.camera.fov * Math.PI) / 360);
    const d = BEND;
    const corner = Math.hypot(this.camera.aspect, 1);
    const angle = Math.atan(tangent * corner);
    this.optics.value.set(((1 + d) * Math.sin(angle)) / (d + Math.cos(angle)) / corner, tangent, d);
  }

  private roll(lapse: number) {
    const { camera, turned, held, reel } = this;
    turned.setFromRotationMatrix(camera.matrixWorld);
    if (this.cut) {
      held.copy(turned);
      reel.value.set(0, 0);
      return;
    }
    held.invert().multiply(turned);
    const rate = (2 * READOUT * Math.sign(held.w)) / Math.max(lapse, READOUT) / (2 * Math.tan((camera.fov * Math.PI) / 360));
    reel.value.set((held.y * rate) / camera.aspect, held.x * rate).clampLength(0, SKEW);
    held.copy(turned);
  }

  private target(node: N, scale: number) {
    const t = rtt(node, null, null, { depthBuffer: false, type: THREE.HalfFloatType, resolutionScale: scale });
    this.scaled.push([t, scale]);
    return t;
  }

  private grade(hdr: N, snow: N, shade: N, cold: N) {
    return Fn(() => {
      const c = uv().sub(0.5);
      const r2 = dot(c.mul(vec2(1.05, 1)), c);
      const vignette = r2.mul(this.rush.mul(0.04).add(0.28)).oneMinus();
      const out = develop(sensor(hdr.mul(this.balance).mul(vignette).mul(this.exposure), this.exposure.clamp(0.25, 4), this.frame), cold).toVar();
      const blue = smoothstep(0.08, 0.22, out.b.sub(out.r)).mul(smoothstep(0.18, 0.38, out.g));
      const bounce = out.g.mul(vec3(0.79, 0.97, 1.08));
      out.assign(mix(out, bounce, blue.mul(shade).mul(0.3)));
      out.assign(mix(out, snow.rgb, snow.a));
      return vec4(grain(out, this.frame), 1);
    })();
  }

  setScale(scale: number) {
    this.scenePass.setResolutionScale(scale);
    finer(this.tier.rich ? scale * KEEN : scale);
    for (const [t, k] of this.scaled as unknown as [N, number][]) t.setResolutionScale(scale * k);
  }

  render() {
    const { env, camera } = this;
    camera.updateMatrixWorld();
    advanceMotion(camera, this.cut, env.time.value);
    this.roll(present.time.value - former.time.value);
    this.cut = false;
    remember(this.renderer, this.still.value, this.distance.value);
    this.frame.value = (this.frame.value + 1) % 64;
    this.aspect.value = camera.aspect;
    this.cabin.value = env.outside ? 0 : 1 - env.shelter;
    this.focus();
    // In the dark hut even narrow gaps in the boards scatter daylight.
    // Restore the snow threshold as the doors open.
    this.bloomNode.threshold.value = (3.6 - 3.06 * this.cabin.value) / this.exposure.value;
    const p = this.point.copy(env.sunDir.value).transformDirection(camera.matrixWorldInverse);
    const ahead = -p.z;
    if (ahead > 0.05) p.applyMatrix4(camera.projectionMatrix);
    else p.set(-3, -3, 0);
    this.balance.value.copy(env.balance);
    this.sunUv.value.set(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    this.sunAhead.value = ahead > 0.05 ? Math.min(1, ahead * 1.6) * (1 - env.night.value) : 0;
    this.sunSeen.value = this.sunAhead.value * Math.min(1, env.haze.value);
    this.pipeline.render();
  }

  async compile(report: (share: number) => void) {
    const { renderer } = this;
    const compile = renderer.compileAsync;
    renderer.compileAsync = (scene, camera) => compile.call(renderer, scene, camera, null, ({ loaded, total }) => report(loaded / total));
    try {
      await this.scenePass.compileAsync(renderer);
    } finally {
      renderer.compileAsync = compile;
    }
  }
}
