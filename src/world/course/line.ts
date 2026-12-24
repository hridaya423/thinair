import { CatmullRomCurve3, Vector3 } from 'three';

export const line = new CatmullRomCurve3([
  [962, -495], [965.6, -508], [967.8, -523], [969.5, -535], [970, -545], [968, -555],
  [967, -573], [969, -598], [971, -619], [967, -633], [956, -647], [940, -660],
  [936, -674], [938, -697], [931, -718], [916, -736], [905, -752], [889, -765], [875, -773],
].map(([x, z]) => new Vector3(x, 0, z)));

const samples = line.getSpacedPoints(150);

export function byway(x: number, z: number, r: number) {
  if (x < 860 || x > 990 || z < -790 || z > -480) return false;
  return samples.some((p) => (x - p.x) ** 2 + (z - p.z) ** 2 < r * r);
}
