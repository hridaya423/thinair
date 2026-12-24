import type * as THREE from 'three/webgpu';
import { dither, tsl, type N } from '../core/tsl';

const { clamp, cross, dFdx, dFdy, dot, float, Fn, fwidth, getScreenPosition, getViewPosition, If, Loop, mix, normalize, perspectiveDepthToViewZ, smoothstep, uniform, uv, vec4 } = tsl;

const STEPS = 10;
const SPAN = 0.045;
const REACH = 380;
const NEAR = 0.5;

export function contact(depth: N, camera: THREE.PerspectiveCamera, sun: N, frame: N): N {
  const near = uniform(camera.near);
  const far = uniform(camera.far);
  const inverse = uniform(camera.projectionMatrixInverse);
  const projection = uniform(camera.projectionMatrix);
  const world = uniform(camera.matrixWorldInverse);
  const behind = (q: N) => perspectiveDepthToViewZ(depth.sample(q).r, near, far);
  return Fn(() => {
    const here = uv();
    const z = behind(here).toVar();
    const slack = z.negate().mul(0.0016).add(fwidth(z).mul(0.8)).toVar();
    const start = getViewPosition(here, depth.sample(here).r, inverse).toVar();
    const toSun = world.mul(vec4(sun, 0)).xyz.toVar();
    const surface = normalize(cross(dFdx(start), dFdy(start)));
    const facing = dot(surface.mul(dot(surface, start).lessThan(0).select(1, -1)), toSun);
    const worth = smoothstep(0.1, 0.3, facing).mul(smoothstep(-NEAR, -NEAR * 2.5, z)).mul(smoothstep(-REACH, -REACH * 0.6, z)).toVar();
    const shade = float(0).toVar();
    If(worth.greaterThan(0), () => {
      const reach = clamp(z.mul(-SPAN), 0.1, 5).toVar();
      const end = start.add(toSun.mul(reach)).toVar();
      const to = getScreenPosition(end, projection).toVar();
      const jitter = dither(frame);
      Loop(STEPS, ({ i }: { i: N }) => {
        const t = float(i).add(jitter).div(STEPS).pow(1.35).toVar();
        const gap = behind(mix(here, to, t)).sub(float(1).div(mix(float(1).div(start.z), float(1).div(end.z), t)));
        const struck = gap.greaterThan(slack).and(gap.lessThan(reach.mul(0.7)));
        shade.assign(shade.max(struck.select(t.pow(3).oneMinus(), 0)));
      });
      shade.mulAssign(worth);
    });
    return shade.oneMinus();
  })();
}
