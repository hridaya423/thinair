import type * as THREE from 'three/webgpu';
import TAAUNode from 'three/addons/tsl/display/TAAUNode.js';
import { sampleCurrentDepth } from 'three/addons/tsl/utils/TAAUtils.js';
import { hasHistory } from './motion';
import { tsl, type N } from '../core/tsl';
import type { Even } from './even';

const { clamp, context, float, Fn, floor, getViewPosition, ivec2, length, max, min, mix, projectionDepth, select, smoothstep, uv, vec2, vec3, vec4, viewZToPerspectiveDepth } = tsl;

const LONGEST = 16;
const NEARBY = 0.06;
const APART = 1.5;
const YOUNG = 0.76;
const RUSHED = 0.4;
const FAINT = 0.012;
const TENSION = 0.68;
const TAPS = [[0, 0], [-1, -1], [0, -1], [1, -1], [-1, 0], [1, 0], [-1, 1], [0, 1], [1, 1]];

const lanczos = (square: N) => {
  const x = square.min(4).toConst();
  return x.mul(0.4).sub(1).pow2().mul(25 / 16).sub(9 / 16).mul(x.mul(0.25).sub(1).pow2());
};
const peak = (c: N) => max(c.r, max(c.g, c.b));
const spline = (x: N) => {
  const far = x.abs();
  return select(far.lessThan(0.5), x.mul(x).oneMinus().sub(0.25), max(float(1.5).sub(far), 0).pow2().mul(0.5));
};

export class Resolve extends (TAAUNode as unknown as new (...args: any[]) => any) {
  constructor(image: N, depth: N, motion: N, camera: THREE.Camera, private readonly even: Even) {
    super(image, depth, motion, camera);
  }

  setup(builder: any) {
    const output = super.setup(builder);
    this._resolveMaterial.contextNode = context(builder.getSharedContext());
    this._resolveMaterial.fragmentNode = this.accumulate();
    return output;
  }

  get shake() {
    return this._jitterOffset.div(vec2(this.beautyNode.size()));
  }

  private carried(at: N) {
    const { previousDepthNode, previousCameraProjectionMatrixInverse } = this._reprojection;
    const { x: near, y: far } = this._cameraNearFar;
    const eye = getViewPosition(at, projectionDepth(previousDepthNode.sample(at).r, near, far), previousCameraProjectionMatrixInverse);
    return viewZToPerspectiveDepth(eye.z, near, far);
  }

  private past(at: N) {
    const image = this._historyTextureNode;
    const size = vec2(image.size()).toConst();
    const p = at.mul(size);
    const c = floor(p.sub(0.5)).add(0.5).toConst();
    const f = p.sub(c).toConst();
    const w0 = f.mul(f.oneMinus().pow2()).mul(-TENSION);
    const w1 = f.mul(f).mul(f.mul(2 - TENSION).sub(3 - TENSION)).add(1).toConst();
    const w2 = f.mul(f.mul(f.mul(TENSION - 2).add(3 - 2 * TENSION)).add(TENSION)).toConst();
    const w3 = f.mul(f).mul(f.sub(1)).mul(TENSION);
    const w12 = w1.add(w2).toConst();
    const middle = c.add(w2.div(w12)).div(size).toConst();
    const low = c.sub(1).div(size).toConst();
    const high = c.add(2).div(size).toConst();
    const lo = w0.toConst();
    const hi = w3.toConst();
    const sum = vec3(0).toVar();
    const total = float(0).toVar();
    const least = vec3(1).toVar();
    const most = vec3(0).toVar();
    const centre = image.sample(middle).toConst();
    const tap = (s: N, w: N) => {
      const c = this.even.press(s.rgb).toConst();
      sum.addAssign(c.mul(w));
      total.addAssign(w);
      least.assign(min(least, c));
      most.assign(max(most, c));
    };
    tap(centre, w12.x.mul(w12.y));
    tap(image.sample(vec2(middle.x, low.y)), w12.x.mul(lo.y));
    tap(image.sample(vec2(low.x, middle.y)), lo.x.mul(w12.y));
    tap(image.sample(vec2(high.x, middle.y)), hi.x.mul(w12.y));
    tap(image.sample(vec2(middle.x, high.y)), w12.x.mul(hi.y));
    return vec4(clamp(sum.div(total), least, most), centre.a);
  }

  private readonly accumulate = Fn(() => {
    const here = uv();
    const size = vec2(this.beautyNode.size()).toConst();
    const spot = here.mul(size).toConst();
    const nearest = spot.sub(this._jitterOffset.add(0.5)).round().toConst();
    const depths = sampleCurrentDepth(this.depthNode, nearest, this._cameraNearFar) as N;
    const front = depths.get('closestDepth');
    const back = depths.get('farthestDepth');
    const edge = smoothstep(0.16, 0.65, back.sub(front).div(front.oneMinus().max(0.00003))).toConst();
    const velocity = this._reprojection.velocityNode.sample(here.sub(this.shake)).xy;
    const surface = here.sub(velocity.mul(vec2(0.5, -0.5)));
    const silhouette = this._reprojection.getHistoryUV(here, depths.get('closestPositionTexel'));
    const parted = length(silhouette.sub(surface).mul(size)).greaterThan(APART);
    const was = select(edge.greaterThan(0).or(parted), silhouette, surface).toConst();
    const before = this._reprojection.getPreviousDepth(was, this._cameraNearFar);
    const carried = this.carried(was).toConst();
    const inside = hasHistory.and(was.greaterThanEqual(0).all()).and(was.lessThanEqual(1).all());
    const slack = max(0.000015, front.oneMinus().mul(NEARBY)).toConst();
    const known = inside.and(front.sub(before).lessThanEqual(slack).or(front.sub(carried).abs().lessThan(slack))).toConst();

    const ratio = vec2(this._historyTextureNode.size()).div(size).min(1.99).toConst();
    const past = this.past(was).toConst();
    const held = select(known, past.a, 0).toConst();
    const pace = clamp(length(here.sub(was).mul(size)).div(96), 0, 1).toConst();
    const steady = smoothstep(0, 5, held).mul(smoothstep(RUSHED, 0.08, pace));
    const scale = mix(vec2(YOUNG), mix(ratio, ratio.mul(0.68).max(0.95), edge), steady).toConst();
    const sum = vec3(0).toVar();
    const weight = float(0).toVar();
    const total = float(0).toVar();
    const first = vec3(0).toVar();
    const second = vec3(0).toVar();
    const centre = vec3(0).toVar();
    const [darkest, brightest] = [vec3(1).toVar(), vec3(0).toVar()];
    for (const [x, y] of TAPS) {
      const tap = nearest.add(vec2(x, y));
      const from = spot.sub(tap.add(this._jitterOffset).add(0.5)).toConst();
      const d = from.mul(scale);
      const d2 = d.dot(d);
      const keen = lanczos(from.mul(scale.max(1)).pow2().dot(vec2(1))).toConst();
      const taper = d2.mul(0.77).oneMinus().max(0);
      const w = taper.mul(taper);
      const raw = this.beautyNode.load(ivec2(clamp(tap, vec2(0), size.sub(1)))).rgb;
      const c = this.even.press(raw.max(0).min(6e4)).toConst();
      if (!x && !y) centre.assign(c);
      darkest.assign(min(darkest, c));
      brightest.assign(max(brightest, c));
      sum.addAssign(c.mul(keen));
      total.addAssign(keen);
      weight.addAssign(w);
      const part = spline(from.x).mul(spline(from.y)).toConst();
      first.addAssign(c.mul(part));
      second.addAssign(c.mul(c).mul(part));
    }
    const covered = weight.greaterThan(1e-5).toConst();
    const now = select(covered.and(total.greaterThan(0.2)), clamp(sum.div(total.max(0.2)), darkest, brightest), centre).toConst();

    const mean = first.toConst();
    const spread = second.sub(mean.mul(mean)).max(0).sqrt().mul(mix(1.9, 1.15, pace)).add(1e-5).toConst();
    const off = past.rgb.sub(mean).toConst();
    const unit = off.div(spread).abs().toConst();
    const excess = max(unit.x, max(unit.y, unit.z)).max(1).toConst();
    const bound = clamp(mean.add(off.div(excess)), darkest, brightest);

    const middle = peak(mean).max(1e-3).toConst();
    const thin = smoothstep(0, 0.2, peak(now).sub(middle).abs().div(middle));
    const settled = inside.and(front.sub(before).abs().min(front.sub(carried).abs()).lessThanEqual(slack));
    const lock = select(settled, thin.mul(pace.mul(4).oneMinus().max(0)).mul(edge.mul(0.78).oneMinus()), 0).toConst();
    const kept = mix(bound, past.rgb, lock);
    const doubt = peak(off.abs().div(spread.add(FAINT))).sub(1).clamp(0, 1.5).mul(0.5).mul(lock.oneMinus());

    const count = held.mul(doubt.oneMinus()).toConst();
    const gained = select(covered, weight.mul(scale.x).mul(scale.y).max(0), 0).toConst();
    const share = select(known, max(gained.div(count.add(gained).max(1e-3)), gained.mul(this.currentFrameWeight)).min(1), 1);
    const fresh = mix(mean, now, smoothstep(0, 2, count));
    const blended = this.even.open(mix(kept, fresh, share));
    return vec4(blended, min(count.add(gained), LONGEST));
  });
}
