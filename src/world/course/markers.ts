import * as THREE from 'three/webgpu';
import { noise1 } from '../../core/math';
import { rebound, SNOW, tsl, type N } from '../../core/tsl';
import { SnowLight } from '../snowlight';
import type { Site } from '../site';

const { texture, vec3 } = tsl;
const fences = [
  [2045, 2079, -1], [2160, 2198, 1], [2404, 2424, -1], [2580, 2612, 1],
  [2679, 2700, -1], [2880, 2904, 1], [3146, 3175, 1], [3270, 3306, 1],
  [3352, 3388, -1], [3580, 3612, 1], [4360, 4400, 1],
];

type Point = (h: number) => THREE.Vector3;

function materials(site: Site, map: THREE.Texture) {
  const { maps, env } = site.terrain;
  const slat = new THREE.MeshStandardNodeMaterial({ roughness: 0.84 });
  const p = tsl.positionWorld;
  const across = tsl.varying(tsl.positionGeometry.x.add(tsl.positionGeometry.y));
  const broad = texture(maps.noise, p.xz.mul(0.31).add(p.y.mul(0.2))).rg;
  const grain = texture(map, tsl.vec2(p.x.add(p.z).mul(0.21), across.mul(0.19).add(broad.r))).b;
  const fibre = texture(maps.noise, tsl.vec2(p.x.sub(p.z).mul(0.17), across.mul(0.83).add(broad.g))).r;
  const worn = tsl.smoothstep(0.38, 0.66, broad.r.mul(0.7).add(fibre.mul(0.3)));
  const tone = tsl.mix(vec3(1), vec3(1.05, 1.32, 1.62), worn.mul(0.8));
  slat.colorNode = tone.mul(fibre.mul(0.75).add(0.62)).mul(tsl.smoothstep(0.62, 0.3, grain).mul(0.45).add(0.6));
  site.terrain.shade(slat);
  const fluff = new THREE.MeshStandardNodeMaterial({ roughness: 0.85 });
  fluff.colorNode = SNOW.fresh;
  fluff.normalNode = tsl.transformNormalToView(tsl.normalize(tsl.normalWorldGeometry.add(vec3(fibre.sub(0.5), 0, broad.g.sub(0.5)).mul(0.5))));
  fluff.aoNode = rebound(tsl.smoothstep(-0.6, 0.5, tsl.normalWorldGeometry.y), tsl.float(0.9));
  (fluff as N).setupLightingModel = () => new SnowLight(env.sunColor);
  site.terrain.shade(fluff);
  return { slat, fluff };
}

function loaf() {
  const g = new THREE.SphereGeometry(0.5, 9, 8).rotateX(Math.PI / 2);
  const { position } = g.attributes;
  for (let i = 0; i < position.count; i++) {
    const z = position.getZ(i);
    position.setZ(i, Math.sign(z) * Math.sqrt(Math.abs(z) / 2));
  }
  g.computeVertexNormals();
  return g;
}

class Timber {
  readonly slats: THREE.InstancedMesh;
  readonly caps: THREE.InstancedMesh;
  private readonly piece = new THREE.Object3D();
  private readonly color = new THREE.Color();

  constructor(slat: THREE.Material, fluff: THREE.Material) {
    this.slats = new THREE.InstancedMesh(new THREE.BoxGeometry(), slat, 1024);
    this.slats.count = 0;
    this.slats.receiveShadow = true;
    this.caps = new THREE.InstancedMesh(loaf(), fluff, 1600);
    this.caps.name = 'Loose snow caps';
    this.caps.count = 0;
    this.caps.receiveShadow = this.caps.castShadow = true;
  }

  beam(a: THREE.Vector3, b: THREE.Vector3, width: number, depth: number, paint: number) {
    const { piece, slats } = this;
    piece.position.lerpVectors(a, b, 0.5);
    piece.lookAt(b);
    piece.scale.set(width, depth, a.distanceTo(b));
    piece.updateMatrix();
    slats.setMatrixAt(slats.count, piece.matrix);
    slats.setColorAt(slats.count++, this.color.setHex(paint));
  }

  mound(p: THREE.Vector3, to: THREE.Vector3, width: number, height: number, length: number) {
    const { piece, caps } = this;
    piece.position.copy(p);
    piece.lookAt(to);
    piece.scale.set(width, height, length);
    piece.updateMatrix();
    caps.setMatrixAt(caps.count++, piece.matrix);
  }

  board(a: THREE.Vector3, b: THREE.Vector3) {
    const own = noise1(a.x * 3.1 + a.z, 91), end = noise1(b.x * 2.3 + b.z, 92);
    a.y += own * 0.05;
    b.y += end * 0.05;
    this.beam(a, b, 0.055 + Math.abs(own) * 0.03, 0.17 + end * 0.035, [0x77513a, 0x6a4b38, 0x84694f, 0x5d4334][Math.floor((own + 1) * 2)]);
    this.boardSnow(a, b, own, end);
  }

  private boardSnow(a: THREE.Vector3, b: THREE.Vector3, own: number, end: number) {
    const reach = a.distanceTo(b);
    for (let t = 0.05 + Math.abs(end) * 0.08; t < 0.96;) {
      const load = noise1(a.x + a.z + t * 9, 93);
      const span = 0.22 + Math.abs(own + load) * 0.16;
      if (load > -0.42) {
        const p = new THREE.Vector3().lerpVectors(a, b, Math.min(t + span / 2, 0.97));
        p.y += 0.085;
        this.mound(p, p.clone().add(b).sub(a), 0.13 + load * 0.035, 0.12 + load * 0.075, span * reach * 1.12);
      }
      t += span;
    }
  }
}

function brokenFence(timber: Timber, ground: (s: number, d: number) => THREE.Vector3) {
  for (const side of [-1, 1]) {
    let last: THREE.Vector3 | undefined;
    for (let i = 0; i < 6; i++) {
      const p = side < 0 ? ground(2386 - i * 2.5, -12.45 - i * 0.95) : ground(2391 + i * 3, -10.75);
      const top = p.clone();
      top.y += 1.28 + noise1(i, side + 41) * 0.24;
      p.y -= 0.26;
      timber.beam(p, top, 0.15, 0.14, 0x513829);
      top.y -= 0.19;
      if (last) timber.board(last, top.clone());
      else timber.board(top.clone(), side < 0 ? ground(2387, -11.9) : ground(2389, -10.8));
      last = top;
    }
  }
}

function crossedSkis(timber: Timber, base: THREE.Vector3) {
  const at = (x: number, y: number, z = 0) => new THREE.Vector3(x, y, z).add(base);
  for (const hand of [-1, 1]) {
    const ski = (y: number, z = 0) => at(hand * (y - 0.87) * 0.42, y, hand * 0.035 + z);
    timber.beam(ski(-0.42), ski(1.78), 0.124, 0.047, 0xa1171b);
    timber.beam(ski(1.78), ski(1.88), 0.125, 0.05, 0xffe7ba);
    timber.beam(ski(1.88), ski(2.04, 0.042), 0.13, 0.05, 0xb31721);
    timber.beam(ski(2.04, 0.042), ski(2.12, 0.13), 0.115, 0.045, 0x462e24);
    timber.beam(ski(0.47, 0.04), ski(0.63, 0.04), 0.144, 0.116, 0x302822);
  }
  timber.beam(at(-0.47, 1.18, 0.09), at(0.47, 1.2, 0.09), 0.06, 0.76, 0xf5e8ca);
  timber.beam(at(-0.49, 1.47, 0.13), at(0.49, 1.49, 0.13), 0.018, 0.29, 0xe21b14);
  timber.beam(at(0.04, 0.88, 0.14), at(0.04, 1.34, 0.14), 0.115, 0.026, 0x402e25);
  timber.beam(at(-0.13, 1.23, 0.14), at(0.05, 1.32, 0.14), 0.026, 0.084, 0x402e25);
}

function rails(timber: Timber) {
  let last: THREE.Vector3 | undefined, prev = 0;
  return (s: number, side: number, h: number, tilt: number, at: Point) => {
    const lost = noise1(s * 1.3, side + 94);
    const end = at(h * 0.62 + noise1(s * 2.7, 96) * 0.07);
    timber.beam(at(-0.76), end, 0.13 + lost * 0.02, 0.13, lost > 0.3 ? 0x6d5743 : 0x5b4131);
    if (lost > -0.55) timber.mound(end, at(2), 0.19 + lost * 0.03, 0.19 + lost * 0.05, 0.11 + Math.abs(lost) * 0.14);
    if (last && prev === s - 3) {
      const a = last.clone(), b = end.clone();
      a.y -= 0.19;
      b.y -= 0.19;
      if (lost > 0.52) b.y -= 0.5;
      timber.board(a, b);
      a.y -= 0.53 + lost * 0.06;
      b.y -= lost > 0.52 ? 0.03 : 0.51 - lost * 0.05;
      if (tilt > -0.05) timber.beam(a, b, 0.062, 0.15 + lost * 0.02, lost < -0.4 ? 0x8d7455 : 0x583c2a);
    }
    prev = s;
    last = end;
  };
}

function pistePole(timber: Timber, s: number, h: number, tilt: number, at: Point) {
  const mark = 0.37 + noise1(s * 0.7, 97) * 0.13;
  timber.beam(at(-0.65), at(h - mark - 0.16), 0.09, 0.09, 0x4a3529);
  timber.beam(at(h - mark - 0.16), at(h - mark), 0.096, 0.096, 0xd8c7a2);
  timber.beam(at(h - mark), at(h), 0.1, 0.1, [0xd9401f, 0xb8482e, 0xe03a14][Math.abs(Math.round(s / 12)) % 3]);
  timber.mound(at(h + 0.01), at(h + 1), 0.13, 0.13, 0.07 + Math.abs(tilt) * 0.5);
}

export function markers(site: Site, group: THREE.Group, map: THREE.Texture) {
  const { slat, fluff } = materials(site, map);
  const timber = new Timber(slat, fluff);
  group.add(timber.slats, timber.caps);
  const ground = (s: number, d: number) => {
    const { x, z } = site.beside(s, d);
    return new THREE.Vector3(x, site.field.height(x, z), z);
  };
  brokenFence(timber, ground);
  const base = ground(2391, -10.85);
  base.y += 0.54;
  crossedSkis(timber, base);
  const rail = rails(timber);
  return (s: number, side: number, w: number, top: number, outside: boolean) => {
    if (side === -1 && s >= 3760 && s <= 3799) return;
    const fence = fences.find(([a, b, hand]) => side === hand && s >= a && s <= b && (s - a) % 3 === 0);
    const pole = outside && s % 12 === 0;
    if (!fence && !pole) return;
    const p = site.beside(s, side * (fence?.[0] === 2404 ? 16 : w + (fence ? 1.26 : 0.8)));
    const tilt = noise1(s, 85) * 0.16;
    const at = (h: number) => new THREE.Vector3(p.x + tilt * h, top + h, p.z - tilt * h * 0.6);
    const h = 1.26 + noise1(s, 76) * 0.32;
    if (fence) rail(s, side, h, tilt, at);
    if (pole) pistePole(timber, s, h, tilt, at);
  };
}
