import * as THREE from 'three/webgpu';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { noise1 } from '../../core/math';
import { shared, SNOW, tsl, type N } from '../../core/tsl';
import type { Environment } from '../env';
import type { Site } from '../site';
import type { Layout } from './layout';

const {
  abs, attribute, cos, exp, Fn, length, mix, normalGeometry, normalLocal, positionGeometry,
  sin, smoothstep, texture, varying, vec2, vec3,
} = tsl;

const nearby = [shared(new THREE.Vector4(0, 0, 0, 0)), shared(new THREE.Vector4(0, 0, 0, 0))];
const amber = vec3(1, 0.41, 0.1);

export function lanternSpill(albedo: N) {
  const flux = varying(Fn(() => {
    const total = tsl.float(0).toVar();
    tsl.If(nearby[0].w.greaterThan(0), () => {
      for (const source of nearby) {
        const offset = source.xyz.sub(tsl.positionWorld);
        const d2 = tsl.dot(offset, offset);
        const falloff = smoothstep(30, 5, d2).div(d2.add(0.32));
        total.addAssign(falloff.mul(source.w));
      }
    });
    return total;
  })());
  return amber.mul(albedo.rgb.mul(0.46).add(tsl.dot(albedo.rgb, vec3(0.14, 0.21, 0.05))).add(0.085)).mul(flux).mul(0.6);
}

function lantern() {
  const parts: THREE.BufferGeometry[] = [];
  const part = (g: THREE.BufferGeometry, paint: number, swing = 1, glass = 0) => {
    const n = g.attributes.position.count;
    const c = new THREE.Color(paint);
    const dye = new Float32Array(n * 4);
    for (let i = 0; i < n; i++) dye.set([c.r, c.g, c.b, swing + glass], 4 * i);
    parts.push(g.setAttribute('patina', new THREE.BufferAttribute(dye, 4)));
  };
  const steel = 0x45433f, red = 0xa2341d, brass = 0x987347;
  const turn = (points: number[][]) => new THREE.LatheGeometry(points.map(([r, h]) => new THREE.Vector2(r, h)), 16);
  const rod = (x: number, y: number, z: number, r: number, h: number) => new THREE.CylinderGeometry(r, r, h, 6).translate(x, y, z);
  part(rod(-0.34, -1.045, 0, 0.036, 2.32), 0xc8b897, -1);
  for (const y of [-0.125, -0.29]) part(rod(-0.34, y, 0, 0.037, 0.094), red, -1);
  part(rod(-0.34, 0.075, 0, 0.044, 0.062), steel, 0);
  part(new THREE.BoxGeometry(0.38, 0.027, 0.03).translate(-0.17, 0.09, 0), steel, 0);
  part(new THREE.TorusGeometry(0.044, 0.011, 5, 12, 4.9).rotateZ(1.46).translate(0, 0.046, 0), brass, 0);
  part(new THREE.TorusGeometry(0.031, 0.008, 5, 10).rotateY(Math.PI / 2).translate(0, -0.018, 0), steel);
  part(new THREE.TorusGeometry(0.144, 0.008, 5, 12, Math.PI).translate(0, -0.188, 0), steel);
  part(turn([[0, -0.58], [0.129, -0.58], [0.143, -0.564], [0.137, -0.497], [0.107, -0.47], [0, -0.47]]), red);
  part(turn([[0.102, -0.491], [0.132, -0.47], [0.133, -0.454], [0, -0.453]]), brass);
  part(turn([[0.075, -0.46], [0.112, -0.418], [0.121, -0.365], [0.092, -0.224], [0.09, -0.19]]), 0x896840, 1, 1);
  part(turn([[0, -0.217], [0.147, -0.213], [0.151, -0.208], [0.146, -0.206], [0.083, -0.172], [0.082, -0.125], [0, -0.124]]), red);
  part(turn([[0.07, -0.15], [0.094, -0.143], [0.09, -0.126], [0, -0.115]]), steel);
  const cap = new THREE.SphereGeometry(1, 22, 9, 0, Math.PI * 2, 0, Math.PI * 0.62);
  const at = cap.attributes.position;
  for (let i = 0; i < at.count; i++) {
    const x = at.getX(i), y = at.getY(i), z = at.getZ(i);
    const lump = noise1(x * 2.3 + z * 1.7 + 5, 31) * 0.34 + noise1(z * 3.1 - x * 1.9 + 9, 47) * 0.24;
    const wide = 0.118 + lump * 0.055;
    at.setXYZ(i, x * wide + 0.014, -0.176 + Math.max(y, -0.25) * (0.074 + lump * 0.045) + Math.abs(x) * 0.012, z * wide - 0.009);
  }
  cap.computeVertexNormals();
  part(cap, 0xffffff);
  for (let i = 0; i < 6; i++) {
    const a = Math.PI * i / 3;
    part(rod(0.138 * Math.cos(a), -0.329, 0.138 * Math.sin(a), i % 3 ? 0.005 : 0.015, 0.296), steel);
  }
  for (const h of [-0.276, -0.407]) part(new THREE.TorusGeometry(0.138, 0.005, 4, 16).rotateX(Math.PI / 2).translate(0, h, 0), steel);
  return mergeGeometries(parts);
}

export function stormLights(site: Site, group: THREE.Group, env: Environment, plan: Layout, bend: (h: N, root: N, top: N, flex: N) => N) {
  const batch = new THREE.Group();
  batch.name = 'Loose storm lanterns';
  group.add(batch);
  const rows = plan.lanterns;
  const roots = new THREE.InstancedBufferAttribute(new Float32Array(rows.length * 4), 4);
  const arm = new THREE.InstancedBufferAttribute(new Float32Array(rows.length * 3), 3);
  const strikes = new THREE.InstancedBufferAttribute(new Float32Array(rows.length * 3), 3);
  const sway = new THREE.InstancedBufferAttribute(new Float32Array(rows.length), 1);
  const lamps = rows.map(({ id, yaw, side, foot }, i) => {
    const [x, y, z, height, radius] = foot ? [foot.x, foot.y, foot.z, 2.15, 0] : plan.poles.slice(id * 6, id * 6 + 5);
    roots.setXYZW(i, x, y, z, height - 0.12);
    arm.setXYZ(i, Math.cos(yaw), Math.sin(yaw), radius > 0 ? 1 : 0);
    strikes.setXYZ(i, -100, 0, 0);
    return { id, x, z, side, near: false, at: -100, impulse: 0 };
  });
  const bounds = new THREE.Box2().setFromPoints(lamps.map(({ x, z }) => new THREE.Vector2(x, z))).expandByScalar(130);
  const add = (source: THREE.BufferGeometry, material: THREE.Material, name: string) => {
    const g = new THREE.InstancedBufferGeometry();
    g.attributes = source.attributes;
    g.index = source.index;
    g.instanceCount = lamps.length;
    g.setAttribute('anchor', roots).setAttribute('arm', arm).setAttribute('impact', strikes).setAttribute('sway', sway);
    const mesh = new THREE.Mesh(g, material);
    mesh.name = 'Loose ' + name;
    mesh.frustumCulled = false;
    batch.add(mesh);
    return mesh;
  };
  const base = attribute('anchor', 'vec4'), reach = attribute('arm', 'vec3');
  const angle = attribute('sway', 'float');
  const hinge = (p: N, a: N) => vec3(p.x, p.y.mul(cos(a)).sub(p.z.mul(sin(a))), p.z.mul(cos(a)).add(p.y.mul(sin(a))));
  const align = (p: N) => vec3(p.x.mul(reach.x).sub(p.z.mul(reach.y)), p.y, p.x.mul(reach.y).add(p.z.mul(reach.x)));
  const hook = base.xyz.add(vec3(0, base.w, 0)).add(align(vec3(0.34, 0, 0))).add(bend(base.w, base, base.y.add(base.w), reach.z));
  const centre = hook.add(align(hinge(vec3(0, -0.35, 0), angle)));
  const flicker = sin(env.time.mul(14).add(varying(base.x))).mul(0.041).add(1);
  const heat = vec3(1, 0.355, 0.065).mul(flicker);
  const tint = attribute('patina', 'vec4');
  const p = positionGeometry;
  const m = new THREE.MeshStandardNodeMaterial();
  m.positionNode = Fn(() => {
    const a = angle.mul(tint.w.clamp(0, 1));
    const on = tint.w.lessThan(0).select(reach.z.oneMinus(), 1);
    normalLocal.assign(align(hinge(normalGeometry, a)));
    return hook.add(align(hinge(p.mul(on), a)));
  })();
  const grain = texture(env.noise, p.xy.add(p.z.mul(0.49)).mul(3.4)).g;
  const own = varying(tsl.fract(base.x.mul(7.31)));
  const flaw = texture(env.noise, p.xy.add(p.zx.mul(0.7)).mul(vec2(9.1, 7.3)).add(own)).r;
  const capped = tsl.step(0.99, tint.r.min(tint.b));
  const enamel = tsl.step(tint.g.mul(4), tint.r);
  const bare = smoothstep(0.48, 0.54, flaw.mul(0.6).add(grain.mul(0.4)).add(smoothstep(0.135, 0.15, length(p.xz)).mul(0.07)));
  const rust = mix(vec3(0.045, 0.037, 0.034), vec3(0.17, 0.062, 0.022), smoothstep(0.35, 0.7, grain));
  const worn = mix(mix(tint.rgb, vec3(0.2, 0.1, 0.075), enamel.mul(flaw).mul(0.55)), rust, bare.mul(capped.oneMinus()).mul(enamel.mul(0.6).add(0.4)));
  const soot = smoothstep(-0.32, -0.2, p.y.add(grain.mul(0.052)));
  const frost = smoothstep(0.57, 0.81, grain.add(abs(p.y.add(0.35)).mul(1.3)));
  const glass = varying(tint.w).sub(1).max(0);
  const flame = exp(p.y.add(0.367).mul(13).pow2().negate());
  m.colorNode = mix(mix(worn.mul(grain.mul(0.57).add(0.62)), vec3(0.73, 0.8, 0.85), frost.mul(glass)), SNOW.fresh, capped);
  m.roughnessNode = mix(mix(0.36, 0.82, bare.max(flaw.mul(0.6))), 0.9, capped);
  m.emissiveNode = heat.mul(glass).mul(flame.mul(4.6).add(0.57)).mul(soot.mul(-0.92).add(1)).mul(frost.mul(-0.76).add(1));
  const backlight = smoothstep(1.3, 0.21, length(tsl.positionWorld.sub(varying(centre))));
  m.emissiveNode = tsl.add(m.emissiveNode, amber.mul(worn).mul(backlight).mul(glass.oneMinus()).mul(capped.mul(-0.15).add(0.25)));
  const lamp = add(lantern(), site.terrain.shade(m), 'lantern cages');
  lamp.receiveShadow = lamp.castShadow = true;

  const pool = new THREE.MeshBasicNodeMaterial({ transparent: true, blending: THREE.AdditiveBlending, depthWrite: false, fog: false });
  const foot = centre.xz.add(p.xy);
  pool.positionNode = vec3(foot.x, site.terrain.surface(foot).add(0.052), foot.y);
  const delta = tsl.positionWorld.sub(varying(centre));
  const ray = hinge(vec3(tsl.dot(delta.xz, varying(reach.xy)), delta.y, tsl.dot(delta.xz, varying(vec2(reach.y.negate(), reach.x)))), varying(angle).negate());
  const radial = length(ray.xz);
  const wire = abs(ray.z).min(abs(abs(ray.x).mul(0.8660254).sub(abs(ray.z).mul(0.5))));
  const penumbra = radial.mul(0.093).add(0.036).add(tsl.fwidth(wire).mul(0.5));
  const cage = smoothstep(0, penumbra, wire).oneMinus().mul(smoothstep(0.07, 0.35, radial));
  const r = length(delta.xz);
  const n = site.terrain.sampleNormal(tsl.positionWorld.xz);
  const beam = tsl.normalize(delta.negate());
  const bounce = tsl.dot(n, beam).max(0).mul(0.46).add(0.54);
  const relief = texture(env.noise, tsl.positionWorld.xz.mul(1.7)).r.mul(0.43).add(0.79);
  const falloff = tsl.float(2.48).div(tsl.dot(delta, delta).max(1.18)).min(1.12);
  const footprint = falloff.mul(smoothstep(4.08, 1.85, r)).mul(bounce).mul(relief).mul(cage.mul(-0.46).add(1));
  pool.colorNode = amber.mul(flicker).mul(footprint).mul(tsl.dot(env.ambientUp, vec3(0.21, 0.71, 0.08)).mul(0.7).add(0.05));
  add(new THREE.PlaneGeometry(8.2, 8.2, 21, 21).rotateY(Math.PI), pool, 'lantern pools');

  return {
    strike(id: number, dx: number, dz: number) {
      const i = lamps.findIndex((l) => l.id === id);
      if (i < 0) return;
      strikes.setXYZ(i, env.time.value, dx, dz);
      strikes.needsUpdate = true;
    },
    update(x: number, z: number) {
      if (!batch.visible && (x < bounds.min.x || x > bounds.max.x || z < bounds.min.y || z > bounds.max.y)) return;
      const now = env.time.value;
      batch.visible = false;
      let slot = 0;
      for (let i = 0; i < lamps.length; i++) {
        const light = lamps[i];
        const distance = (light.x - x) ** 2 + (light.z - z) ** 2;
        if (distance < 130 ** 2) batch.visible = true;
        if (!light.near && distance < 5.5 ** 2) {
          light.near = true;
          light.at = now;
          light.impulse = -light.side * (0.72 - distance * 0.013);
        }
        if (distance > 7 ** 2) light.near = false;
        const t = Math.max(0, now - light.at);
        const tilt = 0.05 * Math.sin(now * 3 + i) + light.impulse * Math.sin(t * 5.7) * Math.exp(-1.28 * t);
        sway.setX(i, tilt);
        if (distance < 225 && slot < nearby.length) {
          const a = arm.getX(i), b = arm.getY(i), swing = 0.35 * Math.sin(tilt);
          const y = roots.getY(i) + roots.getW(i) - 0.35 * Math.cos(tilt);
          nearby[slot++].value.set(light.x + a * 0.34 + b * swing, y, light.z + b * 0.34 - a * swing, Math.min(1, (225 - distance) / 155));
        }
      }
      while (slot < nearby.length) nearby[slot++].value.w = 0;
      if (batch.visible) sway.needsUpdate = true;
    },
  };
}
