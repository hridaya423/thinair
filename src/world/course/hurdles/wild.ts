import * as THREE from 'three/webgpu';
import { mulberry, noise1, smoothstep } from '../../../core/math';
import { tsl } from '../../../core/tsl';
import type { Environment } from '../../env';
import { BALES, PYLONS, spot } from '../../hurdles';
import type { Site } from '../../site';
import { brink, half, type Station, verge } from '../../track';
import { baleBody, baleMaterial } from './bale';
import { cascade } from './cascade';
import { padBody, padMaterial } from './pad';
import { spruce } from './spruce';
import { finish, mount, Surface, tau, white } from './surface';

const { sin, cos, PI } = Math;
const { attribute, positionGeometry, vec3 } = tsl;

function tower(steel: Surface, spec: typeof PYLONS[number], incoming: number, outgoing: number) {
  const second = spec === PYLONS[1];
  const zinc = 0x89969c, iron = 0x384247, dull = 0x767c7d;
  const v = (x: number, y: number, z: number) => new THREE.Vector3(x, y, z);
  const beam = (x: number, y: number, z: number, w: number, h: number, d: number, color: number, slope = 0) => {
    steel.grid(4, 3, (a, _, i, j) => {
      const edge = j === 1 || j === 2 ? 0.5 : 0;
      const dz = (i === 0 || i === 3 ? d : -d) * edge;
      steel.point(x + (i < 2 ? w : -w) * edge, y + (j < 2 ? -h : h) / 2 + slope * dz, z + dz, color, 0.91 + cos(a) * 0.1, 0.53);
    });
  };
  const top = spec.height - 1.3;
  const rail = (h: number) => second ? -0.71 + h * 0.011 : 0.66 - h * 0.005;
  steel.rod(v(0, 1.7, 0), v(0, top + 0.6, 0), 0.55, 0.42, zinc, 36, zinc, 0.42);
  for (const h of [2.45, 6.8, 11.7, top]) {
    const r = 0.62 - h * 0.011;
    steel.rod(v(0, h - 0.055, 0), v(0, h + 0.041, 0), r, r, iron, 28);
    steel.rod(v(0, h + 0.041, 0), v(0, h + 0.083, 0), r, r - 0.04, white, 28);
  }
  for (const side of [-1, 1]) {
    steel.rod(v(rail(2.34), 2.34, side * 0.22), v(rail(top), top, side * 0.22), 0.029, 0.029, dull);
    for (let h = 3; h < top; h += 1.68) beam(rail(h) * 0.8, h, side * 0.22, 0.37, 0.05, 0.02, dull);
    steel.rod(v(0, top - 1.4, 0), v(side * 2.18, top, 0), 0.102, 0.102, iron);
    const x = side * 2.78;
    const grade = (incoming + outgoing) / 2;
    beam(x, top + 0.27, 0, 0.23, 0.56, 2.9, zinc, grade);
    beam(x, top + 0.55, 0, 0.27, 0.09, 2.95, white, grade);
    for (const z of [-1.05, -0.36, 0.36, 1.05]) {
      const h = top + 0.68 + z * (z > 0 ? incoming : outgoing);
      const rubber = 0x252724, rim = 0x636e71, grease = 0x372e24;
      const face = [
        [0, 0.287, rubber], [0.059, 0.287, rubber], [0.073, 0.304, rim], [0.096, 0.304, zinc],
        [0.108, 0.281, rim], [0.108, 0.238, iron], [0.076, 0.212, iron], [0.076, 0.158, iron],
        [0.122, 0.133, rim], [0.154, 0.124, zinc], [0.166, 0.101, rim], [0.166, 0.066, grease],
        [0.203, 0.061, iron], [0.226, 0.048, rim], [0.226, 0, iron],
      ];
      for (const sign of [-1, 1]) {
        steel.grid(32, face.length - 1, (a, _, i, j) => {
          const [d, r, paint] = face[j];
          steel.point(x + sign * d, h - r * sin(a) * sign, z + r * cos(a), paint, 0.9 + 0.08 * sin(i * 7 + z), 0.56);
        });
        for (let i = 0; i < 6; i++) {
          const a = i * PI / 3 + z;
          const bolt = (d: number) => v(x + sign * d, h + 0.086 * sin(a), z + 0.086 * cos(a));
          steel.rod(bolt(0.16), bolt(0.182), 0.015, 0.013, iron, 6, zinc);
        }
      }
    }
  }
  beam(0, top, 0, 6.02, 0.41, 0.51, iron);
  beam(0, top + 0.24, 0, 6.09, 0.13, 0.58, white);
  for (let i = 0; i < 32; i++) {
    const h = 2.54 + 0.32 * i;
    steel.rod(v(rail(h), h, -0.23), v(rail(h), h, 0.23), 0.024, 0.024, zinc);
  }
}

function chair(steel: Surface, x: number, y: number, z: number) {
  const iron = 0x354149, seat = 0xa2341b;
  const p = (u: number, h: number, d: number) => new THREE.Vector3(x + u, y + h, z + d);
  const bar = (a: THREE.Vector3, b: THREE.Vector3, r = 0.031, color = iron) => steel.rod(a, b, r, r, color, 6);
  bar(p(0, 0.061, 0.23), p(0, -0.061, -0.23), 0.092);
  bar(p(0, 0, 0), p(0, -0.57, 0.19), 0.068);
  bar(p(0, -0.57, 0.19), p(0, -1.39, -0.21), 0.051);
  for (const side of [-1, 1]) {
    const w = side * 0.81;
    bar(p(0, -1.39, -0.21), p(w, -1.92, -0.25), 0.044);
    bar(p(w, -1.92, -0.25), p(w, -2.97, -0.18), 0.044);
    bar(p(w, -2.97, -0.18), p(w, -2.97, 0.48));
    bar(p(w, -2.55, -0.22), p(w, -2.55, 0.46));
    bar(p(w, -2.55, 0.46), p(w, -2.97, 0.48));
  }
  for (let i = 0; i < 5; i++) {
    const d = i * 0.125 - 0.11, h = -2.8 + i * 0.124;
    bar(p(-0.8, -2.91, d), p(0.8, -2.91, d), 0.072, seat);
    bar(p(-0.8, h, -0.16), p(0.8, h, -0.16), 0.068, seat);
  }
  steel.lump(x - 0.05, y - 2.81, z + 0.15, 0.86, 0.22, 0.36, white, 1, 14);
  steel.lump(x, y - 2.23, z - 0.16, 0.83, 0.09, 0.115, white, 1, 12);
}

function bendSign(steel: Surface, x: number, y: number, z: number, yaw: number) {
  const p = (u: number, h: number, d = 0) => new THREE.Vector3(x + cos(yaw) * u - sin(yaw) * d, y + h, z + sin(yaw) * u + cos(yaw) * d);
  const random = mulberry(88);
  const wide = 1.56, tall = 1.1, low = 1.62;
  const at = (u: number, v: number, d: number) => {
    const bent = 0.05 * smoothstep(0.72, 1, u) * smoothstep(0.7, 1, v) + 0.012 * sin(u * 5 + v * 2);
    return p((u - 0.5) * wide, low + v * tall - u * 0.05, d - bent);
  };
  const paint = 0xb52a1c, cream = 0xc9c3b2, zinc = 0x777a78, rust = 0x4c2f20;
  for (const u of [0.2, 0.8]) {
    const foot = p((u - 0.5) * wide, -0.5, -0.075), head = p((u - 0.5) * wide + 0.02, low + tall * (u < 0.5 ? 0.96 : 1.07), -0.075);
    steel.rod(foot, head, 0.052, 0.046, 0x6d5745, 8, 0x8a7a66, 0.9);
    steel.lump(foot.x, y + 0.02, foot.z, 0.27, 0.13, 0.23);
  }
  for (const [d, face] of [[0.012, 1], [-0.012, 0]]) steel.grid(22, 14, (_, v, i) => {
    const u = i / 22;
    const edge = Math.min(u, 1 - u, v, 1 - v);
    const worn = noise1(u * 9 + v * 3, 31) * 0.5 + noise1(v * 11 - u * 4, 47) * 0.5;
    const chipped = edge < 0.01 && noise1(u * 17 + v * 23, 53) > 0.6;
    const q = at(u, v, d);
    steel.point(q.x, q.y, q.z, !face || chipped ? zinc : paint, 0.86 + worn * 0.24 - (1 - v) ** 3 * 0.3 + v * 0.1, 0.52 + worn * 0.14);
  }, false);
  steel.grid(4, 1, (_, k, i) => {
    const [u, v] = [[0, 0], [1, 0], [1, 1], [0, 1]][i];
    const q = at(u, v, k ? 0.012 : -0.012);
    steel.point(q.x, q.y, q.z, zinc, 0.8, 0.45);
  });
  const line = (u: number, v: number, du: number, dv: number, w: number, color: number, light = 1) => {
    const size = Math.hypot(du * wide, dv * tall);
    const across = [-dv * tall / size * w / wide, du * wide / size * w / tall];
    steel.grid(1, 5, (_, k, i) => {
      const q = at(u + du * k + across[0] * (0.5 - i), v + dv * k + across[1] * (0.5 - i), 0.0145);
      steel.point(q.x, q.y, q.z, color, light, 0.6);
    }, false);
  };
  for (const [h, r] of [[0.33, 0.185], [0.65, 0.16]]) steel.grid(24, 1, (a, k) => {
    const q = at(0.31 + sin(a) * (r - (1 - k) * 0.085) / wide, h + cos(a) * (r - (1 - k) * 0.085) / tall, 0.0145);
    steel.point(q.x, q.y, q.z, cream, 0.86 + 0.1 * noise1(a * 2, 61), 0.6);
  });
  for (const side of [-1, 1]) line(0.602, 0.49 + side * 0.3, 0.197, side * -0.272, 0.095, cream, 0.93);
  for (let i = 0; i < 17; i++) line(0.12 + random() * 0.72, 0.08 + random() * 0.8, (random() - 0.4) * 0.17, (random() - 0.5) * 0.1, 0.0025 + random() * 0.004, i % 3 ? 0xb5796c : 0x4b2a24, 0.9);
  for (const u of [0.2, 0.8]) for (const v of [0.13, 0.87]) {
    const q = at(u, v, 0.016);
    steel.lump(q.x, q.y, q.z, 0.017, 0.017, 0.012, zinc, 0.7, 6);
    line(u, v - 0.02, 0.004, -0.05 - random() * 0.07, 0.011, rust, 1.1);
  }
  steel.grid(7, 40, (a, k) => {
    const load = Math.max(0, 0.6 + noise1(k * 5.3, 71) * 0.75 + noise1(k * 17, 72) * 0.16) * smoothstep(0, 0.05, k) * smoothstep(1, 0.93, k);
    const q = at(k, 1, sin(a) * (0.014 + load * 0.03) - 0.004);
    steel.point(q.x, q.y - 0.006 + (cos(a) * 0.5 + 0.5) * load * 0.085, q.z, white);
  });
}

function lift(site: Site, group: THREE.Group, line: Station[], env: Environment) {
  const steel = new Surface();
  const [a, b] = PYLONS.map(({ s, at }) => spot(line, s, at));
  const y = site.field.height(a.x, a.z);
  const drop = y - site.field.height(b.x, b.z);
  const run = Math.hypot(b.x - a.x, b.z - a.z);
  const heading = Math.atan2(b.x - a.x, a.z - b.z);
  tower(steel, PYLONS[0], 57 / 166, (drop + 5.6) / run);
  const start = steel.points.length;
  tower(steel, PYLONS[1], (drop - 5.6) / run, 55 / 167);
  for (let k = start; k < steel.points.length; k += 3) {
    steel.points[k + 1] -= drop;
    steel.points[k + 2] -= run;
  }
  const top = PYLONS[0].height - 0.29;
  const supports = steel.points.length / 3;
  const rope = (t: number) => top - drop * t - 5.6 * t * (1 - t);
  for (const x of [-2.78, 2.78]) {
    const span = (from: number, length: number, height: (t: number) => number) => {
      steel.grid(5, 30, (a, t) => steel.point(x + sin(a) * 0.034, height(t) + cos(a) * 0.034, -from - length * t, 0x26282a, 1, 0.46));
    };
    span(-166, 166, (t) => top + (1 - t) * (70 - 13 * t));
    span(0, run, rope);
    span(run, 167, (t) => top - drop - t * (43 + 12 * (1 - t)));
  }
  const ropes = steel.points.length / 3;
  chair(steel, -2.78, rope(0.23), -run * 0.23);
  for (const [s, head] of [[-166, top + 70], [run + 167, top - drop - 43]]) {
    const ground = site.field.height(a.x + s * sin(heading), a.z - s * cos(heading)) - y;
    const hub = (h: number, x = 0, z = 0) => new THREE.Vector3(x, h, z - s);
    const iron = 0x303638, zinc = 0x89969c, red = 0xb9351e;
    steel.rod(hub(ground - 1), hub(head + 0.31), 0.73, 0.43, zinc, 16);
    steel.rod(hub(head - 0.47), hub(head + 0.25), 0.67, 0.65, iron, 20);
    steel.lump(0, head + 0.26, -s, 0.71, 0.16, 0.73, white, 1, 18);
    const rim = [[2.61, -0.14], [2.81, -0.14], [2.81, -0.054], [2.75, 0], [2.81, 0.058], [2.81, 0.13], [2.61, 0.13], [2.61, -0.14]];
    steel.grid(48, rim.length - 1, (a, _, i, j) => {
      const [r, h] = rim[j];
      steel.point(r * sin(a), head + h, r * cos(a) - s, j === 3 ? iron : j === 6 ? white : red, 0.93 + 0.071 * sin(i));
    });
    for (let i = 0; i < 12; i++) {
      const a = i * PI / 6;
      const spoke = (r: number, h: number) => hub(head + h, r * sin(a), r * cos(a));
      steel.rod(spoke(0.52, 0), spoke(2.7, 0), 0.154, 0.086, red, 5);
      steel.rod(spoke(0.62, 0.12), spoke(2.67, 0.088), 0.068, 0.045, white, 5);
    }
    for (const side of [-1, 1]) {
      steel.rod(hub(head - 3.37), hub(head - 0.66, side * 1.95), 0.117, 0.117, zinc);
      steel.rod(hub(head - 0.66), hub(head - 0.66, side * 2.17), 0.14, 0.14, iron);
      steel.rod(hub(ground, side * 0.23, 0.81), hub(head - 0.52, side * 0.23, 0.81), 0.041, 0.041, iron);
    }
    for (let h = ground + 0.32; h < head - 0.52; h += 0.34) {
      steel.rod(hub(h, -0.23, 0.81), hub(h, 0.23, 0.81), 0.029, 0.029, zinc, 5);
    }
  }
  const post = PYLONS[0].s + 38.5;
  const edge = verge(post, -1);
  const level = (out: number) => {
    const p = site.beside(post, -edge - out);
    return site.field.height(p.x, p.z);
  };
  const crest = Math.max(level(1.3), brink(post, -1, level(half(post) - edge - 1), level(2.2)).top - 0.2);
  const sign = site.beside(post, -edge - 1.3);
  const dx = sign.x - a.x, dz = sign.z - a.z;
  bendSign(steel, dx * cos(heading) + dz * sin(heading), crest - y,
    dz * cos(heading) - dx * sin(heading), sign.heading - heading - 0.56);
  const mesh = mount(group, 'Lift towers 7 and 8', { ...a, heading }, y, steel, finish(site, env, 2.4, 1.7));
  const [near, far] = PYLONS.map(({ radius, s }) => ({ radius, seed: s, y: 0, z: 0 }));
  const pads = new THREE.Mesh(padBody([near, { ...far, y: -drop, z: -run }]), padMaterial(site, env));
  pads.name = 'Tower pads';
  pads.castShadow = pads.receiveShadow = true;
  mesh.add(pads);
  mesh.geometry.userData.lift = { supports, ropes, second: start / 3, drop };
}

function hay(site: Site, group: THREE.Group, line: Station[], env: Environment) {
  const random = mulberry(3365);
  const { rows } = BALES;
  const straw = 0xe5b958, dry = 0xffdd8a;
  const instances = (source: THREE.BufferGeometry, count: number, name: string, mat: THREE.MeshStandardNodeMaterial, reach: number) => {
    const g = new THREE.InstancedBufferGeometry();
    g.index = source.index;
    g.attributes = source.attributes;
    g.instanceCount = count;
    const p = spot(line, BALES.s, 0);
    g.boundingSphere = new THREE.Sphere(new THREE.Vector3(p.x, site.field.height(p.x, p.z), p.z), reach);
    const mesh = new THREE.Mesh(g, mat);
    mesh.name = name;
    mesh.receiveShadow = true;
    group.add(mesh);
    return mesh;
  };
  const heading = spot(line, BALES.s, 0).heading;
  const bales = instances(baleBody(), rows.length, 'Bound straw', baleMaterial(site, env, heading), 4);
  bales.castShadow = true;
  const roots = new THREE.InstancedBufferAttribute(new Float32Array(rows.length * 4), 4);
  const impact = new THREE.InstancedBufferAttribute(new Float32Array(rows.length * 3), 3);
  rows.forEach(([d, back], i) => {
    const p = spot(line, BALES.s + back, d);
    roots.setXYZW(i, p.x, site.field.height(p.x, p.z), p.z, p.heading + random() * tau);
    impact.setXYZ(i, -1, 0.16 * sin(3.64 * i - 1.23), Math.abs(d) === (back ? 1 : 1.5) ? Math.sign(d) : 0);
  });
  bales.geometry.setAttribute('root', roots);
  bales.geometry.setAttribute('strike', impact);
  const local = positionGeometry;
  const sheaf = new Surface();
  for (const side of [-1, 1]) {
    sheaf.grid(1, 2, (_, t, i) => {
      const w = (i * 2 - 1) * (t === 0.5 ? 0.94 : 0.43);
      sheaf.point(w + side * t * t, t - 0.5, side * w + t, t > 0.5 ? dry : straw, 0.72 + random() * 0.52);
    }, false);
  }
  const perBale = 86;
  const flying = new THREE.MeshStandardNodeMaterial({ side: THREE.DoubleSide, roughness: 0.88 });
  const bits = instances(sheaf.geometry(), rows.length * perBale, 'Loose straw', site.terrain.shade(flying), 46);
  bits.geometry.instanceCount = 0;
  const start = new THREE.InstancedBufferAttribute(new Float32Array(rows.length * perBale * 4), 4);
  const end = new THREE.InstancedBufferAttribute(new Float32Array(rows.length * perBale * 4), 4);
  const shape = new THREE.InstancedBufferAttribute(new Float32Array(rows.length * perBale * 3), 3);
  bits.geometry.setAttribute('origin', start);
  bits.geometry.setAttribute('landing', end);
  bits.geometry.setAttribute('piece', shape);
  const from = attribute('origin', 'vec4'), to = attribute('landing', 'vec4'), piece = attribute('piece', 'vec3');
  const t = env.time.sub(from.w).div(to.w.max(0.01)).clamp(0, 1);
  const travelled = t.mul(tsl.float(2).sub(t));
  const drop = tsl.mix(from.y, to.y, t).add(t.mul(t.oneMinus()).mul(4.905).mul(to.w).mul(to.w));
  const drift = tsl.mix(from.xz, to.xz, travelled);
  const spin = t.mul(piece.z).add(piece.z);
  const centre = vec3(drift.x, drop, drift.y);
  const size = tsl.smoothstep(0.17, 1.65, tsl.distance(centre, tsl.cameraPosition));
  const fragment = local.mul(vec3(piece.x, piece.y, piece.x)).mul(size);
  const tumble = (p: typeof local) => {
    const y = p.y.mul(tsl.cos(spin)).sub(p.z.mul(tsl.sin(spin)));
    const z = p.y.mul(tsl.sin(spin)).add(p.z.mul(tsl.cos(spin)));
    const a = spin.mul(0.63);
    return vec3(p.x.mul(tsl.cos(a)).sub(z.mul(tsl.sin(a))), y, p.x.mul(tsl.sin(a)).add(z.mul(tsl.cos(a))));
  };
  flying.positionNode = tsl.Fn(() => {
    tsl.normalLocal.assign(tumble(tsl.normalLocal));
    return centre.add(tumble(fragment));
  })();
  flying.colorNode = attribute('tint', 'vec4').rgb;
  const resetBales = () => {
    for (let i = 0; i < rows.length; i++) impact.setX(i, -1);
    impact.needsUpdate = true;
    bits.geometry.instanceCount = 0;
  };
  const burst = (id: number, vx: number, vz: number) => {
    if (!Number.isInteger(id) || id < 0 || id >= rows.length || impact.getX(id) >= 0) return;
    const time = env.time.value;
    impact.setX(id, time);
    impact.needsUpdate = true;
    for (let j = 0; j < perBale; j++) {
      const i = bits.geometry.instanceCount++;
      const x = roots.getX(id) + random() - 0.5, z = roots.getZ(id) + random() - 0.5;
      const clump = j < 3, dust = j >= 58;
      const r = clump ? 0.016 + random() * 0.014 : 0.002 + random() * 0.004;
      const duration = 0.62 + random() * 0.9;
      const carry = duration * (0.07 + random() * (dust ? 0.11 : 0.25));
      const dx = x + vx * carry + (random() - 0.5) * 7;
      const dz = z + vz * carry + (random() - 0.5) * 7;
      start.setXYZW(i, x, roots.getY(id) + 0.25 + random(), z, time);
      end.setXYZW(i, dx, site.field.height(dx, dz) + r * 0.44, dz, duration);
      shape.setXYZ(i, r, dust ? 0.009 + random() * 0.027 : 0.088 + random() * 0.21, 7 + random() * 19);
    }
    start.needsUpdate = end.needsUpdate = shape.needsUpdate = true;
  };
  return { burst, resetBales };
}

export function wild(site: Site, group: THREE.Group, env: Environment) {
  const line = site.course.points.map<Station>((p) => [p.x, p.z, p.y, p.s]);
  spruce(site, group, line, env);
  cascade(site, group, line, env);
  lift(site, group, line, env);
  return hay(site, group, line, env);
}
