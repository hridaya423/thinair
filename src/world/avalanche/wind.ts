import * as THREE from 'three/webgpu';
import { shared, tsl, type N } from '../../core/tsl';

const { dot, float, Fn, If, max, sin, smoothstep, vec3 } = tsl;

export const gust = shared(new THREE.Vector4());
export const force = shared(0);
export const gatePressure = shared(0);

export const avalancheWind = Fn(([world, place]: N[]) => {
  const shift = vec3(0).toVar();
  If(force.greaterThan(0), () => {
    const delta = place.xz.sub(gust.xy);
    const edge = dot(delta, gust.zw);
    const rel = edge.add(sin(place.w.mul(7)).mul(4));
    const amplitude = smoothstep(34, 2, rel).mul(smoothstep(-48, -8, rel)).mul(smoothstep(5200, 2100, dot(delta, delta)));
    const bend = sin(rel.mul(0.46).add(place.w)).mul(0.42).add(float(1));
    const flex = max(world.y.sub(place.y), 0).div(14).pow2().mul(force).mul(amplitude).mul(bend);
    shift.assign(vec3(gust.z, -0.055, gust.w).mul(flex));
  });
  return shift;
});
