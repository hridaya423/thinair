import * as THREE from 'three/webgpu';
import * as BufferGeometryUtils from 'three/addons/utils/BufferGeometryUtils.js';
import { rebound, SNOW, tsl, type N } from '../core/tsl';
import { worldMotion } from '../engine/motion';
import type { Environment } from './env';
import type { Cable } from './obstacles';
import { CRUST, type Terrain } from './terrain';

const {
  attribute, cameraPosition, cameraProjectionMatrix, cameraViewMatrix, cos, Fn, length, mix, mrt, normalize, normalGeometry, normalLocal,
  normalMap, normalWorldGeometry, positionGeometry, positionWorld, sin, smoothstep, step, texture, transformNormalToView, uv, varying,
  vec3, vec4, viewportSize,
} = tsl;

const enum Tag { Surface, Snow, Lamp, Flame, Glass, Cloth }
export const LEAN = 0.05;
const TAGS: Record<string, Tag> = { snow: Tag.Snow, lamp: Tag.Lamp, flame: Tag.Flame, cabin_glass: Tag.Glass };

const isTag = (tag: N, value: Tag) => step(value - 0.5, tag).mul(step(tag, value + 0.5));

export function turned(v: N) {
  const { w } = attribute('place', 'vec4');
  return vec3(v.x.mul(cos(w)).add(v.z.mul(sin(w))), v.y, v.z.mul(cos(w)).sub(v.x.mul(sin(w))));
}

export function swung(p: N, time: N) {
  const extra = attribute('extra', 'vec4');
  const gust = sin(time.mul(0.31).add(extra.x.mul(0.13))).mul(0.45).add(1);
  const a = sin(time.mul(1.45).add(extra.x)).add(sin(extra.x.mul(5.3)).mul(1.2)).mul(extra.y).mul(gust);
  const b = sin(time.mul(1.1).add(extra.x.mul(1.7))).add(sin(extra.x.mul(3.1)).mul(1.4)).mul(extra.y).mul(0.7).mul(gust);
  const side = vec3(p.x.mul(cos(a)).sub(p.y.mul(sin(a))), p.x.mul(sin(a)).add(p.y.mul(cos(a))), p.z);
  return vec3(side.x, side.y.mul(cos(b)).sub(side.z.mul(sin(b))), side.y.mul(sin(b)).add(side.z.mul(cos(b))));
}

export function mergeProp(node: THREE.Object3D) {
  const parts: THREE.BufferGeometry[] = [];
  const lamps: THREE.Vector3[] = [];
  const spacing = node.name.startsWith('groomer') ? 0.28 : 0.4;
  let atlas: THREE.MeshStandardMaterial | null = null;
  node.updateMatrixWorld(true);
  const inverse = node.matrixWorld.clone().invert();
  node.traverse((o) => {
    const mesh = o as THREE.Mesh;
    if (!mesh.isMesh) return;
    const source = mesh.material as THREE.MeshStandardMaterial;
    if (source.name === 'lantern_glass') return;
    let tag = TAGS[source.name] ?? Tag.Surface;
    for (let p: THREE.Object3D | null = o; p && p !== node; p = p.parent) if (p.userData.role === 'cloth') tag = Tag.Cloth;
    if (source.map && (tag === Tag.Surface || !atlas)) atlas = source;
    const from = mesh.geometry;
    const count = from.attributes.position.count;
    const g = new THREE.BufferGeometry();
    const plain = (name: string, size: number) => {
      const a = from.attributes[name];
      const out = new Float32Array(count * size);
      if (a) for (let i = 0; i < count; i++) for (let k = 0; k < size; k++) out[i * size + k] = a.getComponent(i, k);
      return new THREE.BufferAttribute(out, size);
    };
    g.setAttribute('position', plain('position', 3));
    g.setAttribute('normal', plain('normal', 3));
    g.setAttribute('uv', plain('uv', 2));
    const shade = plain('color', 2);
    if (!from.attributes.color) for (let i = 0; i < count; i++) shade.setXY(i, 1, 0);
    g.setAttribute('shade', shade);
    g.setAttribute('tag', new THREE.BufferAttribute(new Float32Array(count).fill(tag), 1));
    g.setIndex(from.index);
    g.applyMatrix4(inverse.clone().multiply(mesh.matrixWorld));
    parts.push(g);
    if (tag !== Tag.Lamp && tag !== Tag.Flame) return;
    const v = new THREE.Vector3();
    const seen: { sum: THREE.Vector3; n: number }[] = [];
    for (let i = 0; i < count; i++) {
      v.fromBufferAttribute(g.attributes.position as THREE.BufferAttribute, i);
      const near = seen.find((c) => c.sum.distanceTo(v.clone().multiplyScalar(c.n)) < spacing * c.n);
      if (near) {
        near.sum.add(v);
        near.n++;
      } else seen.push({ sum: v.clone(), n: 1 });
    }
    for (const c of seen) {
      const p = c.sum.divideScalar(c.n);
      if (!lamps.some((q) => q.distanceTo(p) < spacing)) lamps.push(p);
    }
  });
  return { geometry: BufferGeometryUtils.mergeGeometries(parts), lamps, atlas: atlas as unknown as THREE.MeshStandardMaterial };
}

export function propMaterial(source: THREE.MeshStandardMaterial, powdered: THREE.DataArrayTexture, env: Environment, terrain: Terrain, past: N, groomer: boolean, crooked = false, braced = false) {
  const m = new THREE.MeshStandardNodeMaterial({ side: THREE.DoubleSide });
  const place = attribute('place', 'vec4');
  const extra = attribute('extra', 'vec4');
  const tagIn = attribute('tag', 'float');
  const turn = turned;
  const is = isTag;
  const blown = (p: N, time: N) => {
    const wave = sin(p.x.mul(7).sub(time.mul(8)).add(extra.x)).mul(p.x).mul(0.11).mul(is(tagIn, Tag.Cloth));
    return swung(p, time).add(vec3(0, wave.mul(0.35), wave));
  };
  const lean = vec3(sin(place.x.mul(7.3)), 0, cos(place.z.mul(5.13))).mul(positionGeometry.y.max(0)).mul(LEAN);
  const stand = (time: N) => {
    const shaped = positionGeometry.mul(vec3(1, extra.w, 1));
    if (braced) return turn(shaped).add(place.xyz).add(vec3(sin(place.x.mul(7.3)), 0, cos(place.z.mul(5.13))).mul(shaped.y.sub(extra.x)).mul(extra.y));
    return crooked ? turn(shaped).add(place.xyz).add(lean) : turn(blown(shaped, time)).add(place.xyz);
  };
  m.positionNode = Fn(() => {
    normalLocal.assign(turn(normalGeometry));
    return stand(env.time);
  })();

  const local = varying(Fn(() => {
    const at = stand(env.time);
    const across = positionGeometry.x.add(positionGeometry.z).mul(0.67).add(extra.x);
    return vec4(at.y.sub(terrain.quickHeight(at.xz)), extra.z, across, positionGeometry.y);
  })());
  const above = local.x;
  const tag = varying(tagIn);
  const shade = varying(attribute('shade', 'vec2'));
  const snow = shade.y;
  const glass = is(tag, Tag.Glass);
  const light = is(tag, Tag.Lamp);
  const flame = is(tag, Tag.Flame);
  const bulb = light.add(flame);
  const bare = bulb.add(glass).oneMinus();
  const orm = texture(source.roughnessMap!, uv());
  const grain = texture(powdered, positionWorld.xz.add(positionWorld.y.mul(0.6)).div(2.1)).depth(CRUST);
  const paint = mix(texture(source.map!, uv()).rgb, mix(SNOW.old, SNOW.fresh, grain.b), snow);
  const finish = paint.mul(bare).add(vec3(0.14, 0.1, 0.055).mul(bulb)).add(vec3(0.012, 0.018, 0.024).mul(glass));
  m.colorNode = vec4(finish, 1);
  m.roughnessNode = mix(mix(orm.g, 0.82, snow), 0.09, glass.add(bulb));
  m.metalnessNode = orm.b.mul(snow.oneMinus()).mul(bare);
  const open = shade.x.mul(smoothstep(-0.05, 0.5, above).mul(0.3).add(0.7));
  m.aoNode = mix(open, rebound(open, tsl.float(0.9)), snow);
  const bumped = normalMap(texture(source.normalMap!, uv()));
  const powder = transformNormalToView(normalize(normalWorldGeometry.add(vec3(grain.r.sub(0.5).mul(0.6), 0, grain.g.sub(0.5).mul(0.6))))).mul(tsl.faceDirection);
  const joined = mix(transformNormalToView(terrain.sampleNormal(positionWorld.xz)), powder, smoothstep(0, 0.45, above.add(grain.b.sub(0.5).mul(0.3))));
  const normal = mix(bumped, joined, snow);
  m.normalNode = normalize(groomer ? mix(normal, tsl.normalView, glass) : normal);
  const woken = step(local.y, env.time);
  const warm = vec3(1.0, 0.62, 0.26).mul(light.mul(2.2)).add(vec3(1.0, 0.42, 0.07).mul(flame.mul(7))).add(vec3(0.9, 0.5, 0.2).mul(glass.mul(groomer ? 0 : 0.35)));
  const lit = warm.mul(woken).mul(env.lamp).mul(smoothstep(0, 3.2, env.sunEl).oneMinus());
  m.emissiveNode = lit;
  m.envNode = env.mirror;
  if (braced) {
    const run = texture(env.noise, tsl.vec2(local.z.mul(1.7), local.w.div(9))).rg;
    const chips = texture(env.noise, tsl.vec2(local.z.mul(2.9), local.w.mul(0.61))).g;
    const rust = smoothstep(0.58, 0.8, run.x.mul(0.62).add(chips.mul(0.38))).mul(bare).mul(snow.oneMinus());
    const chalky = paint.mul(run.y.mul(0.5).add(0.72));
    m.colorNode = vec4(mix(mix(finish, chalky, bare.mul(snow.oneMinus())), vec3(0.19, 0.095, 0.05), rust.mul(0.6)), 1);
    m.roughnessNode = mix(m.roughnessNode, 0.82, rust);
    m.metalnessNode = orm.b.mul(snow.oneMinus()).mul(bare).mul(rust.oneMinus());
  }
  if (groomer) {
    const film = texture(env.noise, tsl.vec2(local.z.mul(0.31), local.w.mul(0.23))).rg;
    const runs = texture(env.noise, tsl.vec2(local.z.mul(2.3), local.w.mul(0.17))).g;
    const low = smoothstep(2.3, 0.3, above);
    const grime = smoothstep(0.3, 0.72, film.x.mul(0.55).add(runs.mul(0.45)).add(low.mul(0.24))).mul(low.mul(0.5).add(0.28)).mul(snow.oneMinus()).mul(bulb.oneMinus());
    const caked = smoothstep(0.56, 0.64, film.y.mul(0.6).add(runs.mul(0.4)).add(smoothstep(1.35, 0.25, above).mul(0.17))).mul(smoothstep(1.7, 1.1, above)).mul(bare);
    const faded = mix(finish, vec3(tsl.dot(finish, vec3(0.3, 0.6, 0.1))), bare.mul(film.y.mul(0.24)));
    m.colorNode = vec4(mix(mix(faded, vec3(0.15, 0.135, 0.115), grime.mul(glass.mul(-0.55).add(1))), SNOW.old, caked), 1);
    m.roughnessNode = mix(m.roughnessNode, 0.85, grime.max(caked));
    m.metalnessNode = orm.b.mul(snow.oneMinus()).mul(bare).mul(grime.max(caked).oneMinus());
  }
  terrain.shade(m);

  if (past) {
    const project = cameraProjectionMatrix.mul(cameraViewMatrix);
    const here = varying(project.mul(vec4(stand(env.time), 1)));
    const there = varying(project.mul(vec4(stand(env.time.sub(past)), 1)));
    m.mrtNode = mrt({ motion: worldMotion.add(vec4(here.xy.div(here.w).sub(there.xy.div(there.w)), 0, 0)) });
  }
  return m;
}

export function ropes(cables: Cable[], terrain: Terrain) {
  const parts = cables.map((c) => {
    const thick = c.id.startsWith('cablecar') ? 0.045 : 0.028;
    const sides = 5;
    const centre: number[] = [];
    const around: number[] = [];
    const index: number[] = [];
    const t = new THREE.Vector3();
    const u = new THREE.Vector3();
    const v = new THREE.Vector3();
    c.points.forEach((p, i) => {
      t.subVectors(c.points[Math.min(i + 1, c.points.length - 1)], c.points[Math.max(i - 1, 0)]).normalize();
      u.set(0, 1, 0).cross(t).normalize();
      v.crossVectors(t, u);
      for (let k = 0; k < sides; k++) {
        const a = (k / sides) * Math.PI * 2;
        centre.push(p.x, p.y, p.z);
        around.push(u.x * Math.cos(a) + v.x * Math.sin(a), u.y * Math.cos(a) + v.y * Math.sin(a), u.z * Math.cos(a) + v.z * Math.sin(a), thick);
        if (!i) continue;
        const q = i * sides + k;
        const r = i * sides + ((k + 1) % sides);
        index.push(q - sides, r - sides, r, q - sides, r, q);
      }
    });
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(centre, 3));
    g.setAttribute('around', new THREE.Float32BufferAttribute(around, 4));
    g.setAttribute('normal', new THREE.Float32BufferAttribute(around.filter((_, i) => i % 4 !== 3), 3));
    g.setIndex(index);
    return g;
  });
  const m = new THREE.MeshStandardNodeMaterial({ metalness: 0.7, roughness: 0.45, color: new THREE.Color(0.35, 0.36, 0.37) });
  const around = attribute('around', 'vec4');
  m.positionNode = Fn(() => {
    const pixel = length(cameraPosition.sub(positionGeometry)).mul(2).div(cameraProjectionMatrix.element(1).y).div(viewportSize.y).abs();
    return positionGeometry.add(around.xyz.mul(around.w.max(pixel.mul(0.65))));
  })();
  terrain.shade(m);
  const mesh = new THREE.Mesh(BufferGeometryUtils.mergeGeometries(parts), m);
  mesh.frustumCulled = false;
  return mesh;
}
