import * as nodes from 'three/tsl';

export type N = any;
export const tsl = nodes as any;
export const shared = (value: unknown): N => tsl.uniform(value).setGroup(tsl.renderGroup);
export const hash3: N = tsl.Fn(([cell]: N[]) => tsl.fract(tsl.sin(tsl.vec3(
  tsl.dot(cell, tsl.vec2(12.9898, 78.233)), tsl.dot(cell, tsl.vec2(39.346, 11.135)), tsl.dot(cell, tsl.vec2(73.156, 52.235)),
)).mul(43758.5453)));
export const SNOW = { old: tsl.vec3(0.885, 0.885, 0.885), fresh: tsl.vec3(0.93, 0.925, 0.915) };
export const eased = (x: N, low: number, high: number): N => {
  const part = x.div(tsl.select(x.lessThan(0), low, high));
  return x.div(tsl.sqrt(part.mul(part).add(1)));
};
export const rebound = (open: N, albedo: N): N => {
  const cubic = albedo.mul(2.0404).sub(0.3324).mul(open).add(albedo.mul(-4.7951).add(0.6417)).mul(open).add(albedo.mul(2.7552).add(0.6903)).mul(open);
  return cubic.max(open).min(1);
};
export const dither = (frame: N): N => {
  const { dot, fract, screenCoordinate, vec2 } = tsl;
  return fract(fract(dot(screenCoordinate.xy.add(frame.mul(5.588238)), vec2(0.06711056, 0.00583715))).mul(52.9829189));
};
