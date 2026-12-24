import * as THREE from 'three/webgpu';
import { clamp, lerp, mulberry, smoothstep, TAU } from '../core/math';
import { shared } from '../core/tsl';
import type { Course } from '../game/course';
import type { Runner } from '../game/race';
import type { Flight } from '../rider/flight';
import { plumage, REACH } from './chough';
import type { Environment } from './env';
import type { Terrain } from './terrain';
import { half } from './track';

const COUNT = 30;
const ROOF = 27;
const ROOM = 1.2;
const SHOWN = 0.58;
const random = mulberry(375);
const turn = new THREE.Euler(0, 0, 0, 'YXZ');
const rotation = new THREE.Quaternion();
const gaze = new THREE.Vector3();
const up = new THREE.Vector3();
const rivalRay = new THREE.Vector3();
const relative = new THREE.Vector3();
const miss = new THREE.Vector3();
const sight = new THREE.Vector3();
const lean = new THREE.Quaternion();
const line = { x: 0, y: 0, z: 0, s: 0 };

function clearRay(ray: THREE.Vector3, depth: number, radius: number) {
  miss.copy(relative).addScaledVector(ray, -depth);
  if (miss.lengthSq() >= radius * radius) return;
  if (ray === rivalRay) {
    const gap = radius * radius - miss.lengthSq();
    miss.crossVectors(gaze, ray);
    if (miss.lengthSq() < 1e-8) miss.copy(up);
    miss.normalize();
    const offset = relative.dot(miss);
    relative.addScaledVector(miss, (offset < 0 ? -1 : 1) * Math.sqrt(offset * offset + gap) - offset);
    return;
  }
  if (miss.lengthSq() < 1e-8) miss.copy(up);
  relative.copy(miss).setLength(radius).addScaledVector(ray, depth);
}

function present(at: THREE.Vector3, eye: THREE.Vector3, face: number, amount: number) {
  const back = miss.set(0, 1, 0).applyQuaternion(rotation);
  const view = sight.subVectors(at, eye).normalize().multiplyScalar(face);
  const shown = back.dot(view);
  const missing = Math.max(0, Math.asin(SHOWN) - Math.asin(clamp(shown, -1, 1))) * smoothstep(-0.75, -0.25, shown);
  back.cross(view);
  if (back.lengthSq() < 1e-6) return;
  rotation.premultiply(lean.setFromAxisAngle(back.normalize(), missing * amount));
}

function lip(course: Course, s: number) {
  const p = course.at(s);
  const h = course.heading(s);
  return [-1, 0, 1].map(side => {
    const x = side * (half(s) - 1.18);
    return {
      point: new THREE.Vector3(p.x + x * Math.cos(h), p.y + (side ? 2.2 : 0.15), p.z + x * Math.sin(h)),
      ray: new THREE.Vector3(), radius: side ? 2.4 : 2.8, range: 0,
    };
  });
}

function perch(i: number) {
  if (i >= ROOF) return new THREE.Vector3(224.2 + (i - ROOF) * 0.39, 1775.1 - (i - ROOF) * 0.44, -953.9);
  const x = 190.43 + i * 0.356 + random() * 0.12;
  return new THREE.Vector3(x, x < 197.4 ? 1770.51 + (x - 190) * 0.026 : 1769.86, -914.37 + Math.min(7, x - 190.4) * 0.375);
}

const PARTIES = [
  { size: 2, ahead: 4.2, lane: -2.3, height: 0.7 },
  { size: 1, ahead: 6.4, lane: 3.4, height: 1.3 },
  { size: 2, ahead: 17, lane: 6.5, height: 3.6 },
  { size: 4, ahead: 33, lane: -10.5, height: 8.2 },
  { size: 1, ahead: 23, lane: -5.5, height: 1.8 },
  { size: 3, ahead: 40, lane: 9.5, height: 5.4 },
  { size: 2, ahead: 28, lane: 12, height: 10.5 },
  { size: 1, ahead: 37, lane: -4, height: 4.1 },
  { size: 1, ahead: 15, lane: 2.5, height: 4.4 },
  { size: 3, ahead: 43, lane: -13, height: 6.2 },
  { size: 2, ahead: 21, lane: -8.5, height: 5.8 },
  { size: 5, ahead: 36, lane: 4.5, height: 12.5 },
  { size: 2, ahead: 45, lane: 1.5, height: 7.1 },
  { size: 1, ahead: 30, lane: 7.5, height: 2.6 },
];

const birds = PARTIES.flatMap((party) => {
  const mood = random() * TAU;
  const delay = random() * 0.16;
  const sweep = random() * 1.1 + 0.7;
  const loose = 0.9 + party.ahead * 0.045;
  return Array.from({ length: party.size }, (_, k) => {
    const angle = mood + k * 2.4 + random() * 0.9;
    const reach = k ? loose * (0.6 + random() * 0.9) : 0;
    return {
      phase: mood + random() * 0.7, stroke: random() * TAU, rate: (3.3 + random() * 1.1) * TAU, side: Math.sign(party.lane),
      ahead: party.ahead + reach * Math.sin(angle * 1.7) * 1.4, lane: party.lane + reach * Math.cos(angle), height: party.height + reach * Math.sin(angle) * 0.6,
      delay: delay + random() * 0.05, size: 0.92 + random() * 0.15, sweep, far: Math.max(0, party.ahead - 12) * 0.045,
    };
  });
}).map((bird, i) => ({ ...bird, perch: perch(i) }));

const buffer = () => new THREE.InstancedInterleavedBuffer(new Float32Array(COUNT * 12), 12);

export class Flock {
  readonly group = new THREE.Group();
  private readonly markers: ReturnType<typeof lip>;
  private readonly current = buffer();
  private readonly previous = buffer();
  private readonly nearest = buffer();
  private readonly nearestLast = buffer();
  private readonly ranks = Array.from({ length: COUNT }, (_, i) => i);
  private readonly ranges = new Float32Array(COUNT);
  private readonly eye = shared(new THREE.Vector3());
  private readonly detail: THREE.InstancedBufferGeometry;
  private readonly place = new THREE.InterleavedBufferAttribute(this.current, 4, 0);
  private readonly attitude = new THREE.InterleavedBufferAttribute(this.current, 4, 4);
  private readonly stroke = new THREE.InterleavedBufferAttribute(this.current, 4, 8);
  private readonly crumbs = new THREE.InstancedMesh(new THREE.IcosahedronGeometry(1), new THREE.MeshBasicNodeMaterial({ color: 0xdee7ee }), ROOF);
  private readonly matrix = new THREE.Matrix4();
  private age = -1;
  private clock = 0;
  private early = 0;

  constructor(private readonly env: Environment, terrain: Terrain, private readonly course: Course, models: Map<string, THREE.Mesh>) {
    this.markers = [...lip(course, 3409.4), ...lip(course, 3479.4)];
    const bird = (name: string, close: boolean) => {
      const model = models.get(name)!.geometry;
      const g = new THREE.InstancedBufferGeometry();
      g.setIndex(model.index);
      for (const [key, a] of Object.entries(model.attributes)) g.setAttribute(key, a);
      ['place', 'attitude', 'stroke'].forEach((key, i) => {
        g.setAttribute(key, new THREE.InterleavedBufferAttribute(close ? this.nearest : this.current, 4, i * 4));
        g.setAttribute(key + 'Last', new THREE.InterleavedBufferAttribute(close ? this.nearestLast : this.previous, 4, i * 4));
      });
      g.instanceCount = COUNT;
      const mesh = new THREE.Mesh(g, plumage(env, terrain, this.group, this.eye, close));
      mesh.frustumCulled = false;
      mesh.castShadow = !close;
      this.group.add(mesh);
      return g;
    };
    this.detail = bird('Chough', true);
    bird('Distant', false);
    this.crumbs.frustumCulled = false;
    this.group.add(this.crumbs);
    this.reset();
  }

  reset() {
    this.group.visible = false;
    this.clock = this.early = 0;
    this.age = -1;
  }

  get sitting() {
    return this.age < 0;
  }

  startle() {
    if (this.age < 0) {
      this.age = 0;
      this.early = -1;
    }
  }

  private remember() {
    this.previous.array.set(this.current.array);
    this.previous.needsUpdate = true;
  }

  update(dt: number, s: number, flight: Flight, camera: THREE.PerspectiveCamera, rival: Runner | null = null) {
    if (s < 3200 || s > 3830) {
      this.group.visible = false;
      return;
    }
    const first = !this.group.visible;
    this.group.visible = true;
    if (!first) this.remember();
    dt = clamp(dt, 0, 0.1);
    const speed = clamp(flight.speed, 16, 62);
    const trigger = 3415 - 0.6 * speed;
    const time = this.clock += dt;
    if (this.age < 0 && s >= trigger) {
      this.age = (s - trigger) / speed;
    } else if (this.age >= 0) {
      if (this.early < 0) this.early = Math.max(0, (trigger - s) / speed);
      this.age += dt;
    }
    const { position: eye, quaternion } = camera;
    gaze.set(0, 0, -1).applyQuaternion(quaternion);
    up.set(0, 1, 0).applyQuaternion(quaternion);
    const gust = Math.sin(time * 2.9);
    const base = this.course.at(s, line);
    const h = this.course.heading(s);
    const across = (flight.pos.x - base.x) * Math.cos(h) + (flight.pos.z - base.z) * Math.sin(h);
    for (let i = 0; i < this.markers.length; i++) {
      const m = this.markers[i];
      m.range = m.ray.subVectors(m.point, eye).length();
      if (m.range) m.ray.divideScalar(m.range);
    }
    const range = rival?.seen ? rivalRay.subVectors(rival.pose.pos, eye).length() : 0;
    if (range) rivalRay.divideScalar(range);
    const overtake = smoothstep(45, 61, speed) * smoothstep(3415, 3500, s);
    const launchTime = lerp(0.44, 0.59, smoothstep(30, 37, speed)) + this.early * 0.6;
    this.crumbs.visible = this.age >= 0 && this.age < 1.6;
    for (let i = 0; i < COUNT; i++) {
      const b = birds[i];
      const { perch: p, phase, side, delay, far } = b;
      const t = Math.max(0, this.age - delay);
      const wave = time * b.sweep + phase;
      const hop = Math.max(0, Math.sin(wave * 1.2) - 0.96) * 2;
      const airborne = smoothstep(0, 0.22, t);
      const approach = smoothstep(3500, 3523, s - delay * 26);
      const point = s + b.ahead * (1 - approach * 0.43) + Math.sin(wave) * (i < 3 ? 1.4 : 2.25) - (i % 5 === 2 ? 21 * overtake : 0);
      const dive = smoothstep(3511, 3524, s - delay * 37);
      const rise = Math.max(0, s - 3524 - delay * 58);
      const flare = smoothstep(0, 5.4, rise);
      const climb = Math.max(0, rise - 4) * smoothstep(4, 26, rise);
      const stroke = Math.sin(b.stroke * 2.7 + t * (2.1 + b.sweep * 0.71));
      const flap = Math.max(1 - smoothstep(0.44, 0.92, t), smoothstep(-0.12, 0.6, stroke), flare);
      const gather = smoothstep(-0.45, -1, stroke) * (0.13 + delay * 1.25) * (1 - flare);
      const fold = (1 - airborne) * (1 - (i % 7 === 0 ? hop * 4 : 0)) + Math.max(gather, dive * (1 - flare) * (0.73 + delay), 0.34 * smoothstep(0.1, 1, Math.sin(wave * 1.9)) * (1 - flap)) * airborne;
      const beat = airborne * flap * (1 - fold) * 0.8;
      const angle = time * b.rate + b.stroke + 0.31 * Math.sin(wave);
      const wind = Math.sin(time * 1.7 + phase * 0.52);
      const drift = Math.sin(time * 2.2 + birds[(i + 1) % COUNT].phase);
      const clear = smoothstep(3493, 3508, s) * (1 - dive);
      const lane = b.lane + wind * 1.25 + gust * 0.55 + drift * 0.36 + across * 0.9
        + side * (climb * (0.51 + delay) + clear * (1.6 + delay * 7));
      const head = this.course.heading(point);
      const path = this.course.at(point, line);
      const assembly = smoothstep(0, launchTime + delay + far, t);
      const join = smoothstep(0, 0.6 + far, t - this.early);
      const lift = b.height + 0.68 * Math.sin(wave * 1.38) + 0.29 * gust + clear * 1.7 - (i < 3 ? 0.49 : 0);
      const fall = dive * (1 - smoothstep(2, 21, rise)) * (b.height + 0.6 + b.ahead * 0.33);
      const y0 = p.y + hop + Math.sin(assembly * Math.PI) * (0.7 + delay * 3);
      const skim = i >= 22 && i < ROOF ? smoothstep(3420, 3444, s) * smoothstep(3497, 3477, s) : 0;
      const altitude = Math.max(eye.y + lift - fall, path.y + 0.82);
      let x = lerp(p.x, path.x + lane * Math.cos(head), join);
      let z = lerp(p.z, path.z + lane * Math.sin(head), assembly);
      let y = lerp(y0, altitude + climb * (0.88 + delay), assembly) - beat * Math.sin(angle) * 0.024;
      if (skim > 0) {
        const at = s + 7.5 + (b.ahead - 36) * 1.3 + gust;
        const shadow = this.course.at(at, line);
        const direction = this.course.heading(at);
        const offset = across * 0.55 + side * (1.6 + 1.1 * wind + delay * 8);
        const sun = this.env.sunDir.value;
        const height = 6.5 + 1.8 * Math.cos(wave + b.stroke);
        x = lerp(x, shadow.x + Math.cos(direction) * offset + sun.x * height, skim);
        y = lerp(y, shadow.y + sun.y * height, skim);
        z = lerp(z, shadow.z + Math.sin(direction) * offset + sun.z * height, skim);
      }
      if (i === 16) {
        const sun = this.env.sunDir.value;
        const cross = smoothstep(3424, 3459, s) * smoothstep(3490, 3459, s);
        x = lerp(x, eye.x + sun.x * 4.5, cross);
        y = lerp(y, eye.y + sun.y * 4.5, cross);
        z = lerp(z, eye.z + sun.z * 4.5 + (3459 - s) * 0.19, cross);
      }
      relative.set(x - eye.x, y - eye.y, z - eye.z);
      if (t && s < 3481) {
        for (let j = 0; j < this.markers.length; j++) {
          const m = this.markers[j];
          const along = relative.dot(m.ray);
          if (along > 0 && along < m.range) clearRay(m.ray, along, 0.4 + m.radius * along / m.range);
        }
      }
      const depth = relative.dot(gaze);
      if (depth > 0 && depth < 23) {
        clearRay(gaze, depth, (depth * 0.145 + 0.43) * smoothstep(23, 20, depth));
      }
      if (range) {
        const along = relative.dot(rivalRay);
        if (along > 0 && along < range) clearRay(rivalRay, along, 1.501);
      }
      for (let j = 0; j < i && t > 0; j++) {
        miss.fromArray(this.current.array, j * 12).sub(eye).sub(relative);
        const near = miss.length();
        if (near > 1e-4 && near < ROOM) relative.addScaledVector(miss, (1 - ROOM / near) * airborne);
      }
      if (relative.lengthSq() < 1e-8) relative.copy(up);
      const apart = relative.length();
      const away = smoothstep(8, 4.6, apart) * airborne * Math.sign(relative.x * Math.cos(head) + relative.z * Math.sin(head));
      if (apart < 9) relative.setLength(lerp(apart, 4.5 + apart * apart / 18, airborne));
      relative.add(eye);
      const roll = -side * Math.sin(assembly * Math.PI) * 0.6 + wind * 0.5 + drift * 0.24 + gust * 0.4 - side * (flare * 0.64 + clear * 0.36) - away * 0.5;
      const pitch = lerp(0.28, lerp(-0.19, 0.13, smoothstep(3440, 3480, s)) + 0.19 * Math.sin(wave) - dive * 1.1 + flare * 1.47, assembly);
      turn.set(pitch + clear * 0.17, -head - (1 - assembly) * (1.15 + wind * 0.41) - 0.36 * Math.cos(wave) + roll * airborne * 0.34 - side * (clear * 0.46 + flare * 0.48) - away * 0.3, roll * airborne);
      rotation.setFromEuler(turn);
      present(relative, eye, i % 3 ? 1 : -1, airborne);
      this.place.setXYZW(i, relative.x, relative.y, relative.z, b.size);
      this.attitude.setXYZW(i, rotation.x, rotation.y, rotation.z, rotation.w);
      this.stroke.setXYZW(i, angle, beat, airborne, fold);
      if (this.crumbs.visible && i < ROOF) {
        const radius = t > 0 && t < 1.35 ? 0.034 + delay * 0.32 : 0;
        this.matrix.makeScale(radius, radius * 0.7, radius * 1.2).setPosition(p.x + t * wind, p.y - 4.9 * t * t, p.z - t * (1.1 + delay * 5));
        this.crumbs.setMatrixAt(i, this.matrix);
      }
    }
    if (this.crumbs.visible) this.crumbs.instanceMatrix.needsUpdate = true;
    if (first) this.remember();
    this.current.needsUpdate = true;
    this.sort(eye);
  }

  private sort(eye: THREE.Vector3) {
    const { ranks, ranges, current, previous, nearest, nearestLast } = this;
    this.eye.value.copy(eye);
    let count = 0;
    for (let i = 0; i < COUNT; i++) {
      ranges[i] = Math.hypot(this.place.getX(i) - eye.x, this.place.getY(i) - eye.y, this.place.getZ(i) - eye.z);
      if (ranges[i] < REACH.none) count++;
    }
    ranks.sort(this.byRange);
    for (let k = 0; k < count; k++) {
      for (let j = 0; j < 12; j++) {
        nearest.array[k * 12 + j] = current.array[ranks[k] * 12 + j];
        nearestLast.array[k * 12 + j] = previous.array[ranks[k] * 12 + j];
      }
    }
    this.detail.instanceCount = count;
    nearest.needsUpdate = nearestLast.needsUpdate = true;
  }

  private readonly byRange = (a: number, b: number) => this.ranges[a] - this.ranges[b];
}
