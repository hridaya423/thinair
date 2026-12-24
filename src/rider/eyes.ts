import { Euler, type PerspectiveCamera, Quaternion, Vector3 } from 'three';
import { clamp, damp, lerp, noise1, smoothstep, Spring, wrapAngle } from '../core/math';
import type { Avatar } from './avatar';
import type { Flight } from './flight';
import type { Heightfield } from '../world/heightfield';
import type { Pose } from './pose';
import { Contact, contacts, solid } from '../world/course/contacts';

const euler = new Euler();
const turn = new Quaternion();
const seat = new Vector3();
const push = new Vector3();
const clearance = new Contact();
const safe = new Vector3();
const GRIND = 2.6;
const ROOM = 0.5;
const REACH = 0.6;
const LEVEL = 25 * Math.PI / 180;
const LENS = { still: 82, slow: 87, fast: 92, boost: 2.5, most: 102 };
const TUCK = 0.24;
const INERTIA = { give: 0.0055, most: 0.06, nod: 0.0016 };
const up = new Vector3(0, 1, 0);
const FALL = { yaw: 0.6, up: 0.75, down: -0.4, rate: 16 };
const top = (field: Heightfield, at: Vector3, x: number, z: number) => field.top(at.x + x, at.z + z, at.y + ROOM);

export class Eyes {
  roll = 1;
  shake = 1;
  readonly free = { yaw: 0, pitch: 0 };
  gaze: { yaw: number; pitch: number; weight: number } = { yaw: 0, pitch: 0, weight: 0 };
  thrust = 0;
  fear = 0;
  private yaw = 0;
  private pitch = 0;
  private lean = 0;
  private fov = LENS.slow;
  private time = 0;
  private trauma = 0;
  private aloft = 0;
  private rattle = 0;
  private readonly drop = new Spring(95, 12);
  private readonly nod = new Spring(80, 10);
  private readonly side = new Spring(70, 11);
  private readonly gape = new Spring(26, 7.5);
  private readonly lag = new Spring(120, 15);
  private readonly squat = new Spring(60, 14);
  private pace = 0;
  private readonly free2 = { yaw: 0, pitch: 0 };

  constructor(readonly camera: PerspectiveCamera) {
    camera.rotation.order = 'YXZ';
  }

  snap(pose: Pose, f: Flight) {
    this.free.yaw = this.free.pitch = this.free2.yaw = this.free2.pitch = 0;
    this.gaze.weight = this.thrust = this.fear = this.time = 0;
    this.fov = f.speed === 0 ? LENS.still : LENS.slow;
    this.yaw = pose.heading;
    this.pitch = f.climb * 0.6 - 0.16;
    this.lean = 0;
    this.trauma = this.rattle = 0;
    this.aloft = f.mode === 'snow' ? 0 : 1;
    this.pace = f.speed;
    for (const s of [this.drop, this.nod, this.side, this.gape, this.lag, this.squat]) s.reset();
  }

  impact(strength: number) {
    this.drop.velocity -= strength * 0.16;
    this.nod.velocity -= strength * 0.075;
    this.trauma = Math.min(1, this.trauma + strength * 0.045);
  }

  leave(strength: number) {
    this.drop.velocity += 0.7 + strength * 0.35;
    this.nod.velocity -= 0.35 + strength * 0.35;
    this.gape.velocity += 10 + strength * 14;
  }

  knock(strength: number) {
    this.trauma = Math.min(1, this.trauma + strength);
    this.side.velocity += strength * (Math.sin(this.time * 91) > 0 ? 1.6 : -1.6);
  }

  flinch(side: number, strength: number) {
    this.side.velocity -= side * strength * 1.5;
    this.nod.velocity -= strength * 0.12;
    this.trauma = Math.min(1, this.trauma + strength * 0.18);
  }

  private clear(at: Vector3, { field }: Flight) {
    for (let i = 0; i < 3; i++) {
      const deep = top(field, at, 0, 0) + ROOM - at.y;
      if (deep <= 0) return;
      push.set(top(field, at, -REACH, 0) - top(field, at, REACH, 0), 2 * REACH, top(field, at, 0, -REACH) - top(field, at, 0, REACH)).normalize();
      at.addScaledVector(push, deep * push.y);
    }
  }

  update(pose: Pose, f: Flight, avatar: Avatar, rough: number, dt: number) {
    this.time += dt;
    const step = Math.min(dt, 0.033);
    const cam = this.camera;
    const rush = smoothstep(12, 50, f.speed);
    const inAir = f.mode === 'air' || f.mode === 'cable' ? 1 : 0;
    this.aloft = damp(this.aloft, inAir, inAir ? 7 : 16, dt);
    this.trauma = Math.max(0, this.trauma - dt * 1.7);

    const course = Math.atan2(f.vel.x, -f.vel.z);
    const drift = f.speed > 4 ? clamp(wrapAngle(course - pose.heading), -0.5, 0.5) : 0;
    const free = smoothstep(3, 18, f.altitude) * this.aloft;
    const down = f.mode === 'crash';
    const reach = Math.hypot(f.blow.x - cam.position.x, f.blow.z - cam.position.z);
    const struck = down ? clamp(wrapAngle(Math.atan2(f.blow.x - cam.position.x, cam.position.z - f.blow.z) - pose.heading), -FALL.yaw, FALL.yaw) : 0;
    const wantYaw = pose.heading + (down ? struck : drift * 0.4 + pose.bank * lerp(0.11, 0.2, free));
    this.yaw += wrapAngle(wantYaw - this.yaw) * (1 - Math.exp(-13 * dt));
    const rest = lerp(-0.27, -0.17, this.aloft) - f.charge * 0.05 + (1 - this.aloft) * Math.abs(pose.bank) * 0.07;
    const follow = pose.climb * lerp(0.8, 0.62, this.aloft);
    this.pitch = down
      ? damp(this.pitch, clamp(Math.atan2(f.blow.y - cam.position.y, Math.max(reach, 1)), FALL.down, FALL.up), FALL.rate, dt)
      : damp(this.pitch, clamp(follow + rest, -1.15, 0.6), lerp(11, 5.5, this.aloft), dt);
    const tilt = pose.bank * lerp(0.36, 0.52, this.aloft);
    const horizon = LEVEL * Math.tanh(tilt / LEVEL);
    this.lean = damp(this.lean, lerp(horizon, tilt, free * 0.4) * this.roll, 8, dt);

    const drop = this.drop.step(clamp((1 - pose.load) * 0.05, -0.09, 0.08), step);
    const nod = this.nod.step(clamp((pose.load - 1) * -0.035, -0.09, 0.06), step);
    const side = this.side.step(0, step);
    this.gape.step(0, step);
    const gain = dt > 0 ? clamp((f.speed - this.pace) / dt, -16, 16) : 0;
    this.pace = f.speed;
    const lag = this.lag.step(clamp(gain * INERTIA.give, -INERTIA.most, INERTIA.most), step);
    const squat = this.squat.step(-TUCK * (1 - this.aloft) * Math.max(f.charge, avatar.dive), step);

    const grit = f.rubbing ? GRIND * rush : f.mode === 'snow' ? rush * (0.35 + rough * 1.1) * (1 + Math.abs(pose.bank) * 0.7) : f.mode === 'wall' ? 0.8 : 0;
    this.rattle = damp(this.rattle, grit, grit > this.rattle ? 18 : 26, dt);
    const buffet = this.aloft * rush * rush * 0.22;
    const t = this.time;
    const jolt = this.shake * (this.rattle + this.trauma * this.trauma * 3.2 + this.thrust * 0.75 + this.fear * this.fear * 0.9);
    const fine = (seed: number, rate: number) => noise1(t * rate, seed);
    const heave = Math.sin(t * 1.65) * 0.006 * (1 - rush);

    avatar.eyePoint(seat);
    push.set(
      side * 0.05 + fine(1, 26) * 0.01 * jolt,
      drop + squat + heave + fine(2, 34) * 0.0136 * jolt + fine(4, 5) * 0.02 * buffet * this.shake,
      lag + fine(3, 24) * 0.005 * jolt,
    ).applyAxisAngle(up, -this.yaw);
    cam.position.copy(seat).add(push);
    if (!f.tube) this.clear(cam.position, f);
    if (contacts) {
      safe.copy(f.pos).y += 1.05;
      const p = cam.position;
      if (contacts.capsule(safe.x, safe.y, safe.z, p.x, p.y, p.z, 0.28, clearance, solid)) {
        const distance = Math.hypot(clearance.x - safe.x, clearance.y - safe.y, clearance.z - safe.z);
        p.lerpVectors(safe, p, clamp((distance - 0.3) / Math.max(0.01, safe.distanceTo(p)), 0, 1));
      }
    }

    const k = 1 - Math.exp(-9 * dt);
    this.free2.yaw += (this.free.yaw - this.free2.yaw) * k;
    this.free2.pitch += (this.free.pitch - this.free2.pitch) * k;
    const g = this.gaze;
    const idle = 1 - smoothstep(0, 6, f.speed);
    const yaw = lerp(this.yaw + this.free2.yaw, g.yaw, g.weight) + fine(5, 9) * 0.0045 * jolt + fine(9, 0.4) * 0.02 * idle;
    const pitch = lerp(this.pitch + this.free2.pitch, g.pitch, g.weight) + nod + lag * INERTIA.nod / INERTIA.give + fine(6, 32) * 0.0068 * jolt + fine(7, 3.3) * 0.006 * buffet + fine(10, 0.5) * 0.012 * idle;
    const roll = this.lean * (1 - g.weight) + side * 0.08 + fine(8, 20) * 0.0056 * jolt;
    euler.set(pitch, -yaw, -roll, 'YXZ');
    cam.quaternion.setFromEuler(euler);
    if (pose.spin || pose.flip) {
      const spin = this.roll === 1 ? pose.spin : Math.sin(pose.spin) * this.roll * 0.5;
      const flip = this.roll === 1 ? pose.flip : Math.sin(pose.flip) * this.roll * 0.5;
      cam.quaternion.multiply(turn.setFromEuler(euler.set(flip, 0, -spin, 'YXZ')));
    }
    const restFov = lerp(LENS.still, LENS.slow, smoothstep(0, 15, f.speed));
    const wide = lerp(restFov, LENS.fast, smoothstep(8, 50, f.speed)) + this.thrust * LENS.boost + (cam.aspect < 1 ? 6 : 0);
    this.fov = damp(this.fov, lerp(wide, 70, g.weight), this.thrust > 0.5 ? 9 : 3.6, dt);
    cam.fov = clamp(this.fov + this.gape.value, 45, LENS.most);
    cam.updateProjectionMatrix();
  }
}
