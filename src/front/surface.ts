import * as THREE from 'three/webgpu';
import { tsl, type N } from '../core/tsl';
import { type Dawn, speck } from './dawn';
import { clouded, fine } from './noise';

const {
  attribute, cameraPosition, cameraViewMatrix, cross, dFdx, dFdy, dot, floor, Fn, fract, fwidth, length, materialColor, mix, modelWorldMatrix, normalize, normalMap, normalView, normalWorld, positionGeometry, positionView, positionWorld, pow, smoothstep, texture, vec3, vec4,
} = tsl;

export const HOAR = vec3(0.86, 0.91, 0.97);

export function glitter(dawn: Dawn, at: N, scale: number, normal: N, density: number): N {
  const p = at.mul(scale);
  const h = speck(floor(p));
  const spot = smoothstep(0.42, 0.12, length(fract(p).sub(h.zxy.mul(0.4).add(0.3))));
  const facet = normalize(h.sub(0.5).mul(1.5).add(normal));
  const eye = normalize(cameraPosition.sub(positionWorld));
  const half = normalize(eye.add(dawn.toward));
  return dawn.sunlight.mul(pow(dot(facet, half).max(0), 260)).mul(smoothstep(1 - density, 1, h.z)).mul(spot).mul(3).mul(smoothstep(-0.05, 0.3, dot(normal, dawn.toward)));
}

function nylon(source: THREE.MeshStandardMaterial, dawn: Dawn, thaw: N) {
  const m = new THREE.MeshPhysicalNodeMaterial();
  THREE.MeshStandardMaterial.prototype.copy.call(m, source);
  m.vertexColors = false;
  const dye = attribute('color', 'vec4');
  const damp = smoothstep(0.45, 0.88, dye.g).mul(thaw).toVar();
  const fade = dye.r.mul(vec3(0.08, 0.044, 0.019));
  const base = materialColor.rgb.add(fade).mul(dye.b.mul(0.45).add(0.62)).mul(damp.mul(0.42).oneMinus());
  const through = dot(normalWorld, dawn.toward).negate().max(0).mul(0.034);
  m.colorNode = vec4(base, 1);
  m.roughnessNode = mix(texture(source.roughnessMap!).g, 0.48, damp);
  m.emissiveNode = base.mul(dawn.sunlight).mul(through);
  m.sheen = 0.48;
  m.sheenRoughness = 0.59;
  m.sheenColor.set(0xc7815a);
  return m;
}

function rimFrost(m: THREE.MeshStandardNodeMaterial, dawn: Dawn, thaw: N, mask: N, mm: N, coarse: N) {
  const p = mm.add(mm.yzx.mul(0.37)).sub(mm.zxy.mul(0.29)).toVar();
  const patch = clouded(mm.mul(0.157)).mul(0.39).add(clouded(p.mul(0.81)).mul(0.15));
  const dust = fine(mm.mul(2.71)).mul(0.17).mul(smoothstep(0.48, 0.14, coarse));
  const grit = fine(p.mul(8.37)).mul(0.11).mul(smoothstep(0.19, 0.056, coarse));
  const flakes = fine(mm.yzx.sub(p.mul(0.42)).mul(19.7)).mul(0.076).mul(smoothstep(0.09, 0.035, coarse));
  const field = mask.r.mul(0.92).add(patch).add(dust).add(grit).add(flakes).sub(thaw.mul(mask.b.mul(0.5).add(0.3))).sub(0.56).toVar();
  const band = fwidth(field).mul(0.68).add(0.091).toVar();
  const ice = smoothstep(band.negate(), band, field).toVar();
  const cover = ice.mul(0.14);
  const wet = mask.g.mul(smoothstep(0.2, 0.8, thaw)).mul(cover.oneMinus());
  m.colorNode = vec4(mix(materialColor.rgb.mul(wet.mul(0.45).oneMinus()), HOAR, cover.mul(0.82)), 1);
  const rough = m.roughnessMap ? texture(m.roughnessMap).g.mul(m.roughness) : m.roughness;
  m.roughnessNode = mix(mix(rough, 0.16, wet.mul(0.8)), 0.72, cover);
  const dx = dFdx(positionView).mul(1000);
  const dy = dFdy(positionView).mul(1000);
  const u = cross(dy, normalView);
  const v = cross(normalView, dx);
  const det = dot(dx, u);
  const slope = u.mul(dFdx(field)).add(v.mul(dFdy(field))).mul(det.sign()).div(det.abs().max(0.0001));
  const edge = ice.mul(ice.oneMinus()).mul(3).div(band);
  const skin = m.normalMap ? normalMap(texture(m.normalMap)) : normalView;
  m.normalNode = normalize(skin.sub(slope.mul(edge.mul(0.012).add(ice.mul(0.009)))));
  m.emissiveNode = glitter(dawn, p, 6.8, normalWorld, 0.48).mul(ice).mul(smoothstep(0.17, 0.04, coarse)).mul(0.32);
  return m;
}

export function frosted(source: THREE.MeshStandardMaterial, dawn: Dawn, thaw: N, name: string) {
  if (name === 'jacket') return nylon(source, dawn, thaw);
  const knit = /knit|merino/.test(name);
  const m = knit ? new THREE.MeshPhysicalNodeMaterial() : new THREE.MeshStandardNodeMaterial();
  THREE.MeshStandardMaterial.prototype.copy.call(m, source);
  m.vertexColors = false;
  m.side = source.side;
  if (/^(helmet|trim|strap|fleece|steel|topstitch|liner)/.test(name)) return m;
  const mask = attribute('color', 'vec4');
  const mm = positionGeometry.mul(1000).toVar();
  const coarse = length(fwidth(mm)).toVar();
  if (name === 'frame') return rimFrost(m, dawn, thaw, mask, mm, coarse);
  const cover = Fn(() => {
    const patch = clouded(mm.mul(0.16));
    const grit = fine(mm.mul(2.6)).mul(smoothstep(0.5, 0.12, coarse)).add(fine(mm.mul(9)).mul(0.6).mul(smoothstep(0.14, 0.04, coarse)));
    const amount = mask.r.mul(0.92).add(patch.mul(0.42)).add(grit.mul(0.2)).sub(thaw.mul(mask.b.mul(0.5).add(0.3)));
    return smoothstep(mix(0.5, 0.4, smoothstep(0.1, 0.5, coarse)), mix(0.62, 0.76, smoothstep(0.1, 0.5, coarse)), amount.add(speck(floor(mm.mul(7))).x.sub(0.5).mul(0.22).mul(smoothstep(0.16, 0.06, coarse))));
  })().mul(knit ? mix(0.2, 0.03, smoothstep(0.34, 0.93, thaw)) : 0.14).toVar();
  const wet = mask.g.mul(smoothstep(0.2, 0.8, thaw)).mul(cover.oneMinus());
  m.colorNode = vec4(mix(materialColor.rgb.mul(wet.mul(0.45).oneMinus()), HOAR, cover.mul(0.82)), 1);
  const rough = source.roughnessMap ? texture(source.roughnessMap).g.mul(source.roughness) : source.roughness;
  m.roughnessNode = mix(mix(rough, 0.16, wet.mul(0.8)), 0.72, cover);
  const grain = mm.mul(2.1);
  const here = fine(grain).toVar();
  const relief = vec3(fine(grain.add(vec3(0.3, 0, 0))), fine(grain.add(vec3(0, 0.3, 0))), fine(grain.add(vec3(0, 0, 0.3)))).sub(here).mul(smoothstep(0.5, 0.1, coarse));
  const skin = source.normalMap ? normalMap(texture(source.normalMap)) : normalView;
  const slope = cameraViewMatrix.mul(modelWorldMatrix.mul(vec4(relief, 0))).xyz;
  m.normalNode = normalize(mix(skin, normalView, cover.mul(0.45)).sub(slope.mul(cover).mul(3.4)));
  m.emissiveNode = glitter(dawn, mm, 4.2, normalWorld, 0.5).mul(cover).mul(smoothstep(0.3, 0.08, coarse)).mul(0.9);
  if (m instanceof THREE.MeshPhysicalNodeMaterial) {
    m.sheen = 0.55;
    m.sheenRoughness = 0.55;
    m.sheenColor.set(0x6b7484);
  }
  return m;
}
