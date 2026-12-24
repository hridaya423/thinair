import * as THREE from 'three/webgpu';
import { clamp, damp, lerp, noise1, saturate, smoothstep, Spring } from '../core/math';
import { tsl } from '../core/tsl';
import { Rigid } from '../engine/motion';
import { Contact, contacts, solid } from '../world/course/contacts';
import type { Environment } from '../world/env';
import type { Terrain } from '../world/terrain';
import { Fray } from './fray';
import type { Flight } from './flight';
import { Pose } from './pose';
import { OWN } from '../game/riders';
import { SkiGear } from './skis';
import { Suit } from './suit';
import { EYE, Risers } from './webbing';
import { SAIL } from './sail';
import { watch } from './watch';
import { toggle } from './toggle';
import { TIP, Wing } from './wing';

const {
  length, positionGeometry, smoothstep: fade, uniform, vec2, vec4,
} = tsl;

const SIDES: Side[] = ['L', 'R'];
const LIMBS = SIDES.map((side, index) => ({
  side, index, riser: `riser_${side}`, thigh: `thigh_${side}`, shin: `shin_${side}`, foot: `foot_${side}`, ski: `ski_${side}`,
  clavicle: `clavicle_${side}`, upperarm: `upperarm_${side}`, forearm: `forearm_${side}`, hand: `hand_${side}`, grip: `grip_${side}`,
}));
const REACH = { radius: 0.3, steps: 6, x: 0.05, y: -0.31, z: -0.33 };
const UP = new THREE.Vector3(0, 1, 0);
const FORWARD = new THREE.Vector3(0, 0, -1);
const PIVOT = 2.5;
const HARNESS = 1.12;
const BUNDLE = 0.045;
const RISER = { low: 0.52, side: 0.56, up: 0.07, behind: -0.27 };

const SKEW = { step: 0.15, most: 9, boot: 0.19, ahead: 1.2, hang: 0.37, lift: 0.32, thick: 0.18, rate: 20 };
const met = new Contact();

const v0 = new THREE.Vector3();
const v1 = new THREE.Vector3();
const v2 = new THREE.Vector3();
const v3 = new THREE.Vector3();
const knee = new THREE.Vector3();
const bed = new THREE.Quaternion();
const pivot = new THREE.Vector3();
const q0 = new THREE.Quaternion();
const q1 = new THREE.Quaternion();
const q2 = new THREE.Quaternion();
const m0 = new THREE.Matrix4();
const m1 = new THREE.Matrix4();
const m2 = new THREE.Matrix4();
const upperAt = new THREE.Vector3();
const boneDir = new THREE.Vector3();
const goal = new THREE.Vector3();
const eyeAt = new THREE.Vector3();
const shoulderAt = new THREE.Vector3();
const frame = new THREE.Quaternion();
const linkAt = new THREE.Vector3();
const pole0 = new THREE.Vector3();
const BACK = new THREE.Vector3(0, 0, 1);
const bx = new THREE.Vector3();
const by = new THREE.Vector3();
const bz = new THREE.Vector3();
const qSet = new THREE.Quaternion();
const qBase = new THREE.Quaternion();
const e0 = new THREE.Euler();

type Side = 'L' | 'R';

export type RiderState = Pick<Flight, 'mode' | 'speed' | 'charge' | 'normal' | 'trick'> & Partial<Pick<Flight, 'obstacles' | 'wingRoom' | 'altitude' | 'field'>> & { rub?: number; landing?: number };

interface Stance {
  f: RiderState;
  crouch: number;
  swing: number;
  speed: number;
  dt: number;
  ground: number;
  buzz: number;
  shift: number;
  idle: number;
  brace: number;
  rub: number;
}

type Limb = (typeof LIMBS)[number];
type Hold = ReturnType<Avatar['hold']>;

class RiderGroup extends THREE.Group {
  override updateMatrixWorld(force?: boolean) {
    if (this.visible) super.updateMatrixWorld(force);
  }
}

export class Avatar {
  readonly group = new RiderGroup();
  readonly wing: Wing;
  readonly light = new THREE.PointLight(0xffc48a, 0, 38, 1.7);
  brake = 0;
  dive = 0;
  steer = 0;
  private readonly draw = new Spring(940, 42);
  private readonly thrust = new Spring(880, 39);
  private readonly shock = new Spring(315, 20);
  private readonly pulse = new Spring(95, 18);
  private kneeRest = 0;
  private readonly amber = this.light.color.clone();
  private pitch = 0;
  private readonly crystals?: Fray;
  private glance = -1;
  private look = 0;
  private readonly spinner = new THREE.Group();
  private readonly body = new THREE.Group();
  private readonly bones = new Map<string, THREE.Bone>();
  private readonly restQ = new Map<string, THREE.Quaternion>();
  private readonly restP = new Map<string, THREE.Vector3>();
  private readonly nowQ = new Map<string, THREE.Quaternion>();
  private readonly motion: Rigid;
  private readonly suit: Suit;
  private readonly sockets = new Map<string, THREE.Object3D>();
  private readonly toggles: { mesh: THREE.Mesh; motion: Rigid }[];
  private readonly watch?: Rigid;
  readonly elapsed = uniform(0);
  private readonly skis: SkiGear | null = null;
  private readonly shy = [0, 0];
  private readonly trackBed = uniform(0);
  private readonly sleeves: THREE.Mesh[] = [];
  private readonly closeBody: THREE.Mesh[] = [];
  private readonly farBody: THREE.Mesh[] = [];
  private close = true;
  private readonly risers: Risers | null = null;
  private readonly lag = new Spring(74, 10.5);
  private readonly legs = new Spring(54, 7.8);
  private readonly seat = new Spring(61, 11.5);
  private flightTime = 0;
  private recovery = 0;
  private trailing = 1;
  private readonly sway = new Spring(40, 6.5);
  private readonly recoil = new Spring(144, 12);
  private readonly canopyPose = new Pose();
  private readonly crouch = new Spring(150, 17);
  private air = 0;
  private lean = 0;
  private skew = 0;
  private pressure = 1;
  private gradient = 0;
  private wall = 0;
  private cable = 0;
  private time = 0;
  private readonly slope = new THREE.Quaternion();
  private readonly foot = { L: new THREE.Vector3(), R: new THREE.Vector3() };

  constructor(model: THREE.Object3D, detail: 0 | 1, env: Environment, terrain: Terrain, private readonly ghost: THREE.Color | null = null) {
    model.updateMatrixWorld(true);
    model.traverse((o) => {
      if ((o as THREE.Bone).isBone) {
        this.bones.set(o.name, o as THREE.Bone);
        this.restQ.set(o.name, o.getWorldQuaternion(new THREE.Quaternion()));
        this.restP.set(o.name, o.getWorldPosition(new THREE.Vector3()));
        this.nowQ.set(o.name, new THREE.Quaternion());
      } else if (o.parent && (o.parent as THREE.Bone).isBone) this.sockets.set(o.name, o);
    });
    this.wing = new Wing(env, terrain, ghost);
    if (ghost) this.crystals = new Fray(this.wing, env, terrain);
    this.group.add(this.spinner);
    this.spinner.position.y = PIVOT;
    this.spinner.add(this.body, this.wing.group);
    this.body.add(model);
    this.lantern(null);
    if (!ghost) this.spinner.add(this.light);
    this.motion = new Rigid(this.body);
    this.suit = new Suit(this.wing, env, terrain, this.motion, !!ghost, this.restP.get('foot_R')!);
    this.toggles = [-1, 1].map((side) => toggle(env, terrain, this.wing, !!ghost, side));
    this.body.add(...this.toggles.map((t) => t.mesh));
    if (!ghost) {
      this.risers = new Risers(env, terrain, this.wing);
      this.body.add(this.risers.group);
      this.risers.follow(this.body, this.wing);
    }

    let sheets: THREE.MeshPhysicalMaterial | undefined;
    model.traverse((o) => {
      const mesh = o as THREE.SkinnedMesh;
      if (!mesh.isMesh) return;
      const lod = mesh.name.includes('lod1') || mesh.parent?.name.includes('lod1') ? 1 : 0;
      const arms = mesh.name.startsWith('rider_arms');
      mesh.visible = !!ghost || arms || lod === detail;
      if (!mesh.visible) return;
      if (ghost) (lod ? this.farBody : this.closeBody).push(mesh);
      mesh.frustumCulled = false;
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      if (!ghost && !arms) mesh.geometry = bare(mesh);
      if (arms) {
        this.sleeves.push(mesh);
        sheets = mesh.material as THREE.MeshPhysicalMaterial;
      }
      mesh.material = this.suit.skin(mesh.material as THREE.MeshPhysicalMaterial, arms);
    });
    if (ghost) this.contact(terrain);
    else {
      const sides = SIDES.map((s) => ({ bone: this.bones.get(`ski_${s}`)!, ankle: this.restP.get(`foot_${s}`)!, side: s === 'L' ? -1 : 1 }));
      this.watch = watch(this.bones.get('forearm_L')!, this.wing.kit, env, this.elapsed);
      this.skis = new SkiGear(env, terrain, this.wing, sides, sheets!.emissiveMap!, sheets!.clearcoatRoughnessMap!);
    }
  }

  private contact(terrain: Terrain) {
    const m = new THREE.MeshBasicNodeMaterial({ transparent: true, depthWrite: false, color: 0x1e293a });
    const patch = new THREE.PlaneGeometry(1.42, 2.35, 4, 10).rotateX(-Math.PI / 2);
    const p = positionGeometry;
    const world = tsl.modelWorldMatrix.mul(vec4(p, 1)).xyz;
    const gap = terrain.surface(world.xz).add(this.trackBed).sub(world.y);
    m.positionNode = p.add(tsl.modelWorldMatrixInverse.mul(vec4(0, gap.add(0.014), 0, 0)).xyz);
    const shade = (foot: THREE.Vector3) => {
      const d = p.xz.sub(uniform(foot).xz);
      const strip = fade(0.128, 0.021, d.x.abs()).mul(fade(0.86, 0.34, d.y.abs()));
      return strip.mul(0.43).add(fade(0.46, 0, length(d.mul(vec2(1, 0.61)))).mul(0.21));
    };
    const close = fade(0.17, 0.052, tsl.varying(gap.abs())).mul(this.suit.aloft.oneMinus()).mul(this.wing.fray.oneMinus());
    m.opacityNode = shade(this.foot.L).add(shade(this.foot.R)).mul(close);
    const mesh = new THREE.Mesh(patch, m);
    mesh.frustumCulled = false;
    this.body.add(mesh);
  }

  lantern(at: THREE.Vector3 | null) {
    if (at) this.light.position.set(at.x, at.y - PIVOT, at.z);
    else this.light.position.set(0, HARNESS + 2.7 - PIVOT, 0);
  }

  warm() {
    for (const mesh of this.closeBody) mesh.visible = true;
    for (const mesh of this.farBody) mesh.visible = true;
    if (this.crystals) this.crystals.mesh.visible = true;
  }

  wear(kit: number) {
    this.wing.kit.wear(kit, !!this.ghost && kit <= OWN);
  }

  get fray(): number {
    return this.wing.fray.value;
  }

  set fray(value: number) {
    this.wing.fray.value = saturate(value);
  }

  private parentQ(name: string) {
    const parent = this.bones.get(name)!.parent!;
    return this.nowQ.get(parent.name) ?? q2.identity();
  }

  private put(name: string, model: THREE.Quaternion) {
    const now = this.nowQ.get(name)!.copy(model);
    this.bones.get(name)!.quaternion.copy(this.parentQ(name)).invert().multiply(now);
  }

  private turn(name: string, x: number, y: number, z: number) {
    const parent = this.bones.get(name)!.parent!;
    const rest = this.restQ.get(name)!;
    qBase.identity();
    const parentRest = this.restQ.get(parent.name);
    if (parentRest) qBase.copy(this.nowQ.get(parent.name)!).multiply(qSet.copy(parentRest).invert());
    qBase.multiply(qSet.setFromEuler(e0.set(x, y, z, 'YXZ'))).multiply(rest);
    this.put(name, qBase);
  }

  private at(name: string, out: THREE.Vector3) {
    const bone = this.bones.get(name)!;
    out.set(0, 0, 0);
    let b: THREE.Object3D | null = bone;
    while (b && (b as THREE.Bone).isBone) {
      out.applyQuaternion(b.quaternion).add(b.position);
      b = b.parent;
    }
    return out;
  }

  private aim(name: string, dir: THREE.Vector3, pole: THREE.Vector3, restPole: THREE.Vector3) {
    const rest = this.restQ.get(name)!;
    const from = v2.copy(UP).applyQuaternion(rest);
    basis(m0, from, restPole);
    basis(m1, dir, pole);
    m1.multiply(m0.transpose());
    this.put(name, qBase.setFromRotationMatrix(m1).multiply(rest));
  }

  private reach(upper: string, lower: string, end: string, target: THREE.Vector3, pole: THREE.Vector3, restPole: THREE.Vector3) {
    const a = this.at(upper, upperAt);
    const l1 = this.restP.get(upper)!.distanceTo(this.restP.get(lower)!);
    const l2 = this.restP.get(lower)!.distanceTo(this.restP.get(end)!);
    const d = v1.subVectors(target, a);
    const dist = clamp(d.length(), Math.abs(l1 - l2) + 0.02, l1 + l2 - 0.004);
    d.normalize();
    const x = (l1 * l1 - l2 * l2 + dist * dist) / (2 * dist);
    const h = Math.sqrt(Math.max(0, l1 * l1 - x * x));
    const side = v3.copy(pole).addScaledVector(d, -pole.dot(d)).normalize();
    knee.copy(a).addScaledVector(d, x).addScaledVector(side, h);
    this.aim(upper, boneDir.subVectors(knee, a).normalize(), pole, restPole);
    const tip = a.addScaledVector(d, dist);
    this.aim(lower, tip.sub(knee).normalize(), pole, restPole);
  }

  reset(pose: Pose, f: RiderState) {
    this.time = 0;
    this.glance = -1;
    this.look = 0;
    this.suit.gust.value.set(0, 3.7);
    this.shy.fill(0);
    this.lag.reset(pose.bank);
    this.legs.reset(pose.bank);
    this.seat.reset();
    this.flightTime = this.recovery = 0;
    this.draw.reset(pose.bank);
    this.pitch = pose.climb * 0.6 - 0.16;
    this.thrust.reset();
    this.shock.reset();
    this.pulse.reset();
    this.kneeRest = 0;
    this.dive = this.brake = this.steer = 0;
    this.wing.reset();
    this.sway.reset();
    this.recoil.reset();
    this.crouch.reset(0.3);
    this.air = f.mode === 'snow' ? 0 : 1;
    this.suit.aloft.value = this.air;
    this.lean = this.wall = this.cable = this.skew = 0;
    this.gradient = pose.climb;
    this.pressure = 1;
    this.skis?.reset(f.mode === 'snow');
    this.update(pose, f, 0);
    this.snap();
  }

  approach(distance: number, side: number, dt: number) {
    this.close = distance < (this.close ? 9 : 7);
    for (const mesh of this.closeBody) mesh.visible = this.close;
    for (const mesh of this.farBody) mesh.visible = !this.close;
    if (distance < 15 && this.fray < 0.36 && this.glance < 0) {
      this.glance = 0;
      this.look = side > 0 ? -1 : 1;
    }
    if (this.glance >= 0) this.glance += clamp(dt, 0, 0.05);
  }

  land(strength: number, snow: number) {
    this.shock.velocity -= Math.min(6.5, strength * 0.68);
    this.crouch.velocity += strength * 0.55;
    this.sway.velocity -= strength * 0.05;
    this.skis?.land(strength, snow);
  }

  update(pose: Pose, f: RiderState, dt: number, deployed = 1, snow = 0) {
    dt = clamp(dt, 0, 0.05);
    this.time += dt;
    const step = Math.min(dt, 0.033);
    const aloft = f.mode === 'air' || f.mode === 'wall' || f.mode === 'cable' ? 1 : 0;
    this.air = damp(this.air, f.mode === 'cable' ? 0.25 : aloft, aloft ? 7 : 13, dt);
    this.wall = damp(this.wall, f.mode === 'wall' ? 1 : 0, 12, dt);
    this.cable = damp(this.cable, f.mode === 'cable' ? 1 : 0, 12, dt);
    const { air, wall } = this;
    this.lean = damp(this.lean, pose.bank, 11, dt);
    const swing = this.lag.step(pose.bank, step);
    const compression = (pose.climb - this.gradient) * f.speed * 0.21;
    this.gradient = damp(this.gradient, pose.climb, 8, dt);
    const load = this.ghost ? 1 + Math.abs(pose.bank) * 0.64 + compression + (aloft ? 0 : air * 2.6) : pose.load;
    this.pressure = damp(this.pressure, clamp(load, 0.2, 3), 14, dt);
    const surge = this.sway.step(clamp((this.pressure - 1) * -0.1 + pose.climb * 0.12, -0.5, 0.5), step);
    const speed = saturate(f.speed / 45);
    const wantCrouch = f.mode === 'snow' ? 0.34 + f.charge * 0.55 + speed * 0.16 + Math.abs(pose.bank) * 0.18 : f.mode === 'cable' ? 0.5 + f.charge * 0.35 : 0.2;
    const crouch = clamp(this.crouch.step(wantCrouch + (this.pressure - 1) * 0.14 * (1 - air), step), 0.02, 1.1);

    this.group.position.copy(pose.pos);
    q0.setFromAxisAngle(UP, -pose.heading);
    this.group.quaternion.copy(q0);
    this.spinner.rotation.set(pose.flip, 0, -pose.spin);

    q1.setFromUnitVectors(UP, v0.copy(f.normal).applyQuaternion(qBase.copy(q0).invert()));
    this.slope.slerp(q1, dt === 0 ? 1 : 1 - Math.exp(-15 * dt));
    const pitch = clamp(pose.climb, -1.1, 1);
    const brace = clamp(this.lean * 2, -1, 1);
    e0.set(pitch * 0.55 + surge * 0.8, 0, lerp(-swing * 1.02, brace * 1.12, wall), 'YXZ');
    q1.setFromEuler(e0);
    q0.copy(this.slope).slerp(q1, smoothstep(0, 1, air));
    this.body.quaternion.copy(q0);
    v0.set(0, lerp(0, HARNESS, air), 0);
    this.body.position.copy(v0).sub(v1.copy(v0).applyQuaternion(q0));
    this.body.position.y -= PIVOT;
    if (this.ghost) {
      this.trackBed.value = 0.048 * smoothstep(10, 5, f.speed) * (1 - air);
      this.body.position.y += this.trackBed.value;
    }

    const wing = this.wing;
    wing.group.visible = f.mode !== 'crash' && deployed > 0;
    if (this.risers) this.risers.group.visible = wing.group.visible;
    const recoil = this.ghost ? this.recoil.step(f.rub ?? 0, step) : 0;
    const room = f.wingRoom ?? 0;
    const gain = lerp(0.72, 1.06, air);
    const roll = (this.ghost ? this.lean : pose.bank) * gain;
    const angle = lerp(roll + recoil * 0.84, clamp(room + roll * 0.1 + recoil * 0.84, -0.83, 0.83), smoothstep(0, 0.45, Math.abs(room)));
    const canopy = this.canopyPose;
    canopy.pos.copy(pose.pos);
    canopy.heading = pose.heading;
    canopy.climb = pose.climb;
    canopy.bank = angle * (1 - wall * 1.33) / gain;
    wing.contact.update(canopy, air, f.obstacles?.tubes[0] ?? wing.tube, wing.group.scale, wing.offset, dt);
    // Carry the sail in the pack under the roof. After the eave, the
    // centre rises behind the rider before the tips spread under load.
    if (deployed < 1) {
      wing.group.scale.x *= lerp(BUNDLE, 1, deployed ** 1.45);
      wing.group.scale.y *= lerp(BUNDLE, 1, deployed);
      wing.group.scale.z *= 0.055 + 0.945 * deployed;
    }
    wing.tucked.value.set(wing.contact.left, wing.contact.right);
    const wingRoll = canopy.bank * gain * wing.group.scale.x;
    const attack = lerp(-0.02, pitch * 0.8, air) + noise1(this.time * 1.2, 7) * 0.023 + surge * 0.28 + this.brake * 0.036 + Math.abs(recoil) * 0.55;
    this.wing.group.quaternion.setFromEuler(e0.set(attack + 0.48 * (1 - deployed), 0, -wingRoll + noise1(this.time * 0.7, 9) * 0.02 * (1 - air), 'YXZ'));
    v1.set(0, HARNESS + 0.16 - crouch * 0.2 * (1 - air), 0);
    this.wing.group.position.set(v1.x, v1.y - PIVOT, v1.z);
    this.wing.group.position.add(this.wing.offset);
    this.wing.load.value = this.pressure;
    this.wing.flutter.value = lerp(0.27, 1, speed) / clamp(this.pressure, 0.54, 1.48) + Math.abs(recoil) * 3;
    const flare = this.brake;

    if (!this.ghost) {
      const steer = this.steer * 0.86 + pose.bank * 0.14;
      const dive = Math.max(this.dive, f.charge * 0.72);
      const tuck = smoothstep(0.4, 0.94, f.charge) * smoothstep(0.57, 0.12, Math.abs(steer)) * (1 - flare) * (1 - air);
      this.kneeRest = damp(this.kneeRest, tuck, tuck > this.kneeRest ? 9 : 17, dt);
      const steps = Math.ceil(dt * 90);
      for (let i = 0; i < steps; i++) {
        this.draw.step(clamp(steer, -1, 1), dt / steps);
        this.thrust.step(clamp(dive - flare * 1.3, -1, 1), dt / steps);
        this.shock.step(0, dt / steps);
        this.pulse.step(wing.surge.value, dt / steps);
      }
      const lamp = wing.level.value + wing.surge.value * 8;
      this.light.color.copy(this.amber).multiplyScalar(Math.min(1, (wing.level.value + this.pulse.value * 4.5 + 0.01) / (lamp + 0.01)));
      this.pitch = damp(this.pitch, pitch * lerp(0.8, 0.62, air) - 0.27 + air * 0.1 - f.charge * 0.05, 8, dt);
      frame.copy(this.body.quaternion).invert().multiply(qSet.setFromEuler(e0.set(this.pitch, -this.lean * 0.12, -this.lean * lerp(0.36, 0.52, air), 'YXZ')));
    }
    if (!this.ghost) this.skew = damp(this.skew, this.clearSkis(pose), SKEW.rate, dt);
    this.pose(f, crouch, swing, speed, dt);
    if (deployed > 0 && deployed < 0.55) {
      // The pack zipper is 8 cm above its lamp. Follow that socket
      // through the crouch, then transfer the load to the harness.
      v1.copy(this.sockets.get('lantern')!.position);
      v1.y += 0.08;
      v1.applyQuaternion(this.nowQ.get('chest')!).add(this.at('chest', v0));
      v1.applyQuaternion(this.body.quaternion).add(this.body.position);
      v1.sub(v2.set(0, BUNDLE * SAIL.hang, 0).applyQuaternion(wing.group.quaternion));
      wing.group.position.lerp(v1, 1 - smoothstep(0, 0.55, deployed));
    }
    if (this.ghost) {
      this.body.updateWorldMatrix(true, false);
      this.wing.group.updateWorldMatrix(false, false);
    } else this.group.updateMatrixWorld(true);
    this.rig();
    if (this.crystals) {
      this.crystals.mesh.visible = this.fray > 0.015 && this.fray < 0.985 && this.wing.cover.value > 0;
      if (this.crystals.mesh.visible) {
        this.crystals.head.value.copy(eyeAt).applyMatrix4(m0);
        this.crystals.wind.value.set(0, -Math.sin(pitch), Math.cos(pitch)).applyQuaternion(qSet.copy(this.wing.group.quaternion).invert());
      }
    }
    this.watch?.advance();
    this.skis?.update(dt, f.speed, f.mode === 'snow', this.pressure, this.lean, snow);
    this.suit.dust.value = (this.skis?.load.value as number) ?? 0;
    this.suit.flap.value = saturate(f.speed / 30) ** 2 * (0.85 + noise1(this.time * 4, 17) * 0.25);
    this.suit.gust.value.x += dt * (1 + noise1(this.time * 0.9, 81) * 0.6);
    this.suit.gust.value.y += dt * (1.09 + noise1(this.time * 1.1, 82) * 0.6);
    const cloth = smoothstep(0, 1, this.air) + (this.ghost ? 0 : speed * 0.19 * (1 - this.air));
    this.suit.aloft.value = damp(this.suit.aloft.value, cloth, 13, dt);
    for (const mesh of this.sleeves) if (mesh.morphTargetInfluences) mesh.morphTargetInfluences[0] = this.suit.aloft.value;
    this.motion.advance();
    for (const t of this.toggles) t.motion.advance();
    this.risers?.update(dt, pose.load, f.speed);
    if (this.ghost) this.wing.track();
    this.wing.motion.advance();
    this.wing.update(dt, pose.pos, pose.heading);
  }

  private clearSkis({ pos, heading, climb }: Pose) {
    if (!contacts) return 0;
    const reach = SKEW.ahead + this.air * SKEW.hang;
    const y = pos.y + SKEW.lift;
    const rise = Math.tan(clamp(climb, -1, 1)) * reach;
    const c = Math.cos(heading), s = Math.sin(heading);
    let away = 0;
    for (let k = 0; k <= SKEW.most; k++) {
      const turn = away * k * SKEW.step;
      const x = Math.sin(heading - turn) * reach, z = -Math.cos(heading - turn) * reach;
      let clear = true;
      for (const side of [-SKEW.boot, SKEW.boot]) {
        const bx = pos.x + c * side, bz = pos.z + s * side;
        if (!contacts.capsule(bx, y, bz, bx + x, y + rise, bz + z, SKEW.thick, met, solid, Math.min(y, y + rise) - 0.1)) continue;
        clear = false;
        away ||= (met.x - pos.x) * c + (met.z - pos.z) * s > 0 ? 1 : -1;
        break;
      }
      if (clear) return turn;
    }
    return away * SKEW.most * SKEW.step;
  }

  private clearHand(i: number, s: number, target: THREE.Vector3, dt: number) {
    if (!contacts) return;
    let tuck = 0;
    for (let k = 0; k <= REACH.steps; k++) {
      tuck = k / REACH.steps;
      const hand = this.tucked(s, target, tuck, v1).applyMatrix4(this.body.matrixWorld);
      if (!contacts.capsule(hand.x, hand.y - 0.1, hand.z, hand.x, hand.y + 0.1, hand.z, REACH.radius, met, solid)) break;
      if (v2.set(met.x, met.y, met.z).sub(this.group.position).applyQuaternion(q2.copy(this.group.quaternion).invert()).x * s < 0) break;
    }
    this.shy[i] = damp(this.shy[i], tuck, tuck > this.shy[i] ? 26 : 5, dt);
    this.tucked(s, target, this.shy[i], target);
  }

  private tucked(s: number, target: THREE.Vector3, amount: number, out: THREE.Vector3) {
    return out.lerpVectors(target, v2.set(s * REACH.x, REACH.y, REACH.z).applyQuaternion(frame).add(eyeAt), amount);
  }

  private pose(f: RiderState, crouch: number, swing: number, speed: number, dt: number) {
    const ground = 1 - this.air;
    // Transfer weight to the seat only after clearing the snow. On
    // approach the skier stands back up before the boots make contact.
    const hanging = f.mode === 'air' && !f.trick
      ? smoothstep(0.16, 1.9, f.altitude ?? 2) * (1 - (f.landing ?? 0)) * clamp(1.24 - speed * 0.36, 0, 1)
      : 0;
    this.seat.step(hanging, Math.min(dt, 0.033));
    const stance: Stance = {
      f, crouch, swing, speed, dt, ground,
      buzz: noise1(this.time * 17, 3) * speed * ground,
      shift: this.lean * 0.34 * ground,
      idle: 1 - smoothstep(5, 13, f.speed),
      brace: this.wall * clamp(this.lean * 2, -1, 1),
      rub: f.rub ?? 0,
    };
    this.put('root', this.restQ.get('root')!);
    this.hips(stance);
    this.torso(stance);
    this.timeFlight(f, dt);
    const stride = this.stride(stance);
    if (stride.plant) this.bedUnder(f, stride.approach);
    for (const limb of LIMBS) this.leg(limb, stance, stride);
    const head = this.at('head', v0);
    eyeAt.set(0, 0.052, 0.128).applyQuaternion(this.nowQ.get('head')!).add(head);
    for (const limb of LIMBS) this.arm(limb, stance);
  }

  private hips({ crouch, ground, buzz, shift }: Stance) {
    const { air, lean } = this;
    const drop = lerp(0.075 + crouch * 0.31, 0.06 + this.seat.value * 0.067, air);
    const x = shift + Math.sin(this.time * 1.3) * 0.012;
    const y = this.restP.get('hips')!.y - drop - Math.abs(lean) * 0.13 * ground + buzz * 0.006;
    const z = lerp(0.048 + 0.162 * crouch, 0.035 - this.seat.value * 0.073, air);
    this.bones.get('hips')!.position.set(-x, y, -z);
  }

  private torso({ crouch, swing, speed, ground, idle, brace, rub }: Stance) {
    const { air, lean } = this;
    const glanceAt = this.glance - idle * 2.04;
    const glance = this.look * smoothstep(0, 0.3, glanceAt) * smoothstep(1.12, 0.5, glanceAt) * (1 - speed * 0.62);
    const fold = lerp(-0.43 * crouch - 0.105, -0.085 - speed * 0.18, air);
    const seat = this.seat.value * air;
    this.turn('hips', lerp(-0.1, 0.32, air) + seat * 0.177, lean * -0.16 * ground, lean * -0.32 * ground);
    this.turn('spine', fold * 0.5, lean * 0.12, lean * 0.2 * ground - swing * 0.04 * air - brace * 0.29 - rub * 0.8);
    this.turn('chest', fold * 0.42 - Math.abs(rub) * 0.36, lean * 0.12 + glance * 0.16 + rub * 0.55, lean * 0.18 * ground - brace * 0.16 - rub * 0.53);
    this.turn('neck', -fold * 0.4 + 0.02 - seat * 0.082, glance * 0.48, 0);
    this.turn('head', -fold * 0.45 + lerp(0.02, -0.27, air) - seat * 0.095, lean * -0.36 + glance * 0.72, lean * 0.12 + glance * 0.09 - brace * 0.41);
  }

  private timeFlight(f: RiderState, dt: number) {
    if (f.mode === 'air') {
      this.recovery = 0.15 * smoothstep(0, 0.28, this.flightTime);
      this.trailing = this.legs.value < -0.08 ? -1 : 1;
    } else this.recovery = Math.max(0, this.recovery - dt);
    this.flightTime = f.mode === 'air' ? this.flightTime + dt : 0;
  }

  private stride({ f, dt }: Stance) {
    const { air, lean } = this;
    const skiing = f.mode === 'snow';
    const lift = smoothstep(0.04, 0.92, f.altitude ?? 2);
    const floating = skiing ? 0 : air * (1 - (f.landing ?? 0)) * (f.mode === 'air' ? lift : 1);
    const approach = f.mode === 'air' && lift < 1;
    const plant = air > 0.001 && (skiing || !!f.landing || approach);
    const edge = clamp(lean * (1.1 + (this.pressure - 1) * 0.22), -1, 1);
    const lag = clamp(this.legs.step(edge, Math.min(dt, 0.033)), -1, 1);
    const sweep = Math.sin(5.8 * this.flightTime) * Math.exp(-this.flightTime * 1.15);
    const tuck = f.trick ? 1 : 0;
    const drift = Math.sin(this.time * 2.35 + 0.7);
    const scissor = clamp(lag * 0.87 + drift * 0.38 + sweep * 0.4, -1, 1);
    const cross = smoothstep(0.08, 0.27, this.flightTime) * saturate(Math.abs(edge - lag) * 0.84 + sweep * 0.62 + tuck + Math.abs(scissor) * 0.23);
    const spread = lerp(0.175 + Math.abs(lean) * 0.05, 0.127 - cross * 0.033, floating) + this.cable * 0.05;
    return { floating, approach, plant, edge, lag, sweep, tuck, drift, scissor, cross, spread };
  }

  private bedUnder(f: RiderState, approach: boolean) {
    q1.copy(this.body.quaternion).invert();
    pivot.copy(this.body.position);
    pivot.y += PIVOT - this.trackBed.value;
    pivot.applyQuaternion(q1);
    const pos = this.group.position;
    if (approach && f.field) f.field.normal(pos.x, pos.z, v0);
    else v0.copy(f.normal);
    bed.setFromUnitVectors(UP, v0.applyQuaternion(q0.copy(this.group.quaternion).invert())).premultiply(q1);
  }

  private leg(limb: Limb, { swing, speed, ground, buzz, shift, idle, brace }: Stance, stride: ReturnType<Avatar['stride']>) {
    const { lean, wall } = this;
    const { floating, plant, edge, lag, sweep, tuck, drift, scissor, cross, spread } = stride;
    const s = limb.index ? 1 : -1;
    const late = s === this.trailing ? smoothstep(0, 0.15, this.recovery) : 0;
    const free = smoothstep(0.08, 0.96, s * edge) * speed * (1 - this.cable);
    const stagger = edge * 0.104 + buzz * 0.008;
    const raised = s * scissor;
    const swingLeg = (raised * 0.073 + sweep * 0.06) * (1 - wall);
    const target = this.foot[limb.side];
    target.set(s * spread + shift * 0.08, 0.163 + free * 0.078 + late * 0.098, -0.055 + s * stagger + free * 0.055 + late * 0.062);
    if (plant) target.applyQuaternion(bed).sub(pivot);
    const seat = this.seat.value;
    const ankle = lerp(0.355 + seat * 0.141 + swingLeg + tuck * 0.2, 0.248 + s * brace * 0.056, wall);
    const hang = v3.set(s * spread + (swing - lean) * 0.13, ankle, -0.32 - seat * 0.244 + raised * 0.142 + sweep * 0.082 + wall * 0.17);
    target.lerp(hang, floating);
    const pole = pole0.set(s * 0.1 + lean * 0.22 * ground, 0.12, -1).normalize();
    this.reach(limb.thigh, limb.shin, limb.foot, target, pole, FORWARD);
    const roll = lerp(lean * 0.59 - s * (free * 0.35 + late * 0.15), lag * 0.14 - s * (0.09 + cross * 0.15) - brace * 0.38, floating);
    const nose = lerp((this.ghost ? idle * 0.034 : 0) - free * 0.044 + late * 0.06, 0.082 + seat * 0.092 + tuck * 0.22 - this.brake * 0.086 - wall * 0.12 - sweep * 0.21 - raised * 0.088, floating);
    const yaw = lerp(s * (0.012 - free * 0.044), s * (0.024 + cross * 0.132 + drift * 0.036) + (edge - lag) * 0.088, floating) + this.skew;
    q0.setFromEuler(e0.set(nose, yaw, -roll, 'YXZ'));
    if (plant) q0.premultiply(q1.identity().slerp(bed, 1 - floating));
    this.put(limb.foot, qBase.copy(q0).multiply(this.restQ.get(limb.foot)!));
    this.put(limb.ski, qBase.copy(q0).multiply(this.restQ.get(limb.ski)!));
  }

  private arm(limb: Limb, stance: Stance) {
    const { speed, ground, idle, dt } = stance;
    const i = limb.index;
    const s = i ? 1 : -1;
    const hold = this.hold(i, s, stance);
    const { pull, lift, flare, travel } = hold;
    const trimBrake = i ? this.wing.brakeR : this.wing.brakeL;
    trimBrake.value = damp(trimBrake.value, saturate(this.brake * 0.75 + s * this.lean * 0.55 + travel * 0.7), 14, dt);
    const jar = noise1(this.time * 19, 40 + i) * speed * lerp(0.009, 0.005, this.air);
    this.turn(limb.clavicle, 0, 0, s * (0.12 + lift * 0.14 - pull * 0.2));
    const target = goal;
    if (this.ghost) this.handSeen(target, i, s, stance, hold, jar);
    else {
      this.handOwn(target, i, s, stance, hold, jar);
      if (i && this.kneeRest > 0.001) this.onKnee(target, limb);
      this.clearHand(i, s, target, dt);
    }
    const draw = clamp(pull + flare * 0.76 + travel * 3 - lift * 0.56, -0.6, 1);
    const pole = pole0.set(s * (0.68 - idle * ground * 0.38 - draw * 0.31), -0.61 - idle * ground * 0.46 - draw * 0.46, 0.39 + draw * 0.32).normalize();
    this.reach(limb.upperarm, limb.forearm, limb.hand, target, pole, BACK);
    this.suit.bunch.value.setComponent(i, saturate((0.655 - target.distanceTo(this.at(limb.upperarm, v0))) * 3 + draw * 0.37 + (this.pressure - 1) * 0.22));
    this.wrist(limb, s, speed, hold);
  }

  private hold(i: number, s: number, { idle, rub }: Stance) {
    const dive = Math.max(0, this.thrust.value);
    const flare = Math.max(0, -this.thrust.value);
    const kick = this.pulse.value;
    const tug = s * (this.ghost ? this.lean + rub * 0.85 : this.draw.value);
    const free = (1 - idle) * (1 - Math.min(1, Math.abs(tug) * 1.6 + flare + dive + kick));
    const phase = this.time * (i ? 1.31 : 1.16) + i * 2.1;
    const squeeze = smoothstep(0.12, 0.88, noise1(phase, 19 + i)) * free;
    const beat = (this.time + (i ? 1.35 : 4.24)) % (i ? 6.34 : 7.75);
    const grip = smoothstep(0, 0.16, beat) * smoothstep(0.41, 0.18, beat) * free;
    const tap = smoothstep(0.14, 0.34, beat) * smoothstep(0.64, 0.35, beat) * free;
    const travel = squeeze * 0.085 + tap * 0.055 - grip * 0.038;
    return { pull: Math.max(tug, 0), lift: Math.max(-tug, 0), dive, flare, kick, squeeze, grip, tap, travel };
  }

  private handSeen(target: THREE.Vector3, i: number, s: number, { crouch, ground, idle }: Stance, { pull, lift, travel }: Hold, jar: number) {
    const { air } = this;
    const chest = this.at('chest', v0);
    const rest = 0.41 - ground * crouch * 0.115;
    const check = saturate((this.wing.load.value - 1) * 0.23) * air;
    const adjust = noise1(this.time * 1.8, 40 + i) * 0.034;
    target.set(chest.x + s * (0.35 - pull * 0.045 + lift * 0.085), chest.y + rest + air * 0.11 - pull * 0.33 + lift * 0.09 + jar + adjust - check - idle * (i ? 0.08 : 0.205) - travel, chest.z - 0.278 + check * 0.24 + adjust);
  }

  private handOwn(target: THREE.Vector3, i: number, s: number, { speed, ground, buzz, idle }: Stance, { pull, lift, dive, flare, kick, grip, travel }: Hold, jar: number) {
    const { air } = this;
    const trim = noise1(this.time * 2.3, 12 + i) * (0.016 + speed * 0.012);
    const rest = idle * ground;
    const drift = idle * air;
    const wide = 0.493 + speed * 0.053 - pull * 0.132 - dive * 0.012 - flare * 0.088 - kick * 0.06 - rest * 0.14 - drift * 0.085;
    const high = -0.117 + air * 0.091 - pull * 0.16 + lift * 0.115 - dive * 0.101 - flare * 0.139 + this.shock.value - kick * 0.093 - rest * (i ? 0.066 : 0.081) + drift * 0.065;
    const reach = 0.226 + speed * 0.047 + pull * 0.081 + lift * 0.015 + dive * 0.055 + flare * 0.04 + drift * 0.107 + rest * 0.115;
    target.set(
      s * (wide + trim * 0.48 - travel * 0.49 - grip * 0.055) + noise1(this.time * 1.3, 50 + i) * 0.013,
      clamp(high, -0.33, 0.135) + trim + jar + buzz * 0.008 - travel,
      -reach + noise1(this.time * 1.4, 60 + i) * 0.018 - trim * 0.32 - travel * 0.44 - grip * 0.055,
    ).applyQuaternion(frame).add(eyeAt);
  }

  private onKnee(target: THREE.Vector3, limb: Limb) {
    const thigh = this.at(limb.shin, v0);
    thigh.y += 0.096;
    thigh.z += 0.082;
    target.lerp(thigh, this.kneeRest);
  }

  private wrist(limb: Limb, s: number, speed: number, { pull, lift, flare, squeeze, grip, tap }: Hold) {
    const i = limb.index;
    qBase.copy(this.nowQ.get(limb.forearm)!).multiply(qSet.copy(this.restQ.get(limb.forearm)!).invert());
    const tension = this.ghost ? 0 : clamp(pull * 0.2 + flare * 0.16 + (this.pressure - 1) * 0.09 - lift * 0.08, -0.12, 0.3);
    const loose = this.ghost ? 0 : 0.045 + speed * 0.025;
    const fuss = noise1(this.time * (i ? 0.83 : 0.71), 90 + i);
    this.suit.lifted.value.setComponent(i, 0.0068 * smoothstep(0.1, 0.55, fuss) * (1 - squeeze) * (1 - saturate(pull + flare)));
    qBase.multiply(qSet.setFromEuler(e0.set(
      grip * 0.21 - tap * 0.12 + tension + noise1(this.time * (i ? 2.1 : 1.7), 92 + i) * loose,
      s * grip * 0.22 + noise1(this.time * (i ? 1.3 : 1.6), 94 + i) * loose,
      s * (tap * 0.11 - grip * 0.27 - tension * 0.4) + noise1(this.time * (i ? 5.3 : 6.1), 96 + i) * loose * 0.4,
    )));
    this.put(limb.hand, qBase.multiply(this.restQ.get(limb.hand)!));
  }

  private rig() {
    const down = m0.copy(this.wing.group.matrixWorld).invert().multiply(this.body.matrixWorld);
    this.eyePoint(eyeAt).applyMatrix4(m2.copy(this.body.matrixWorld).invert());
    this.risers?.eye.copy(eyeAt);
    for (let i = 0; i < 2; i++) {
      const s = i ? 1 : -1;
      if (this.risers) {
        const tension = clamp(this.pressure - 1, -0.7, 1);
        shoulderAt.set(eyeAt.x + s * RISER.low, eyeAt.y - 0.24, eyeAt.z + 0.1);
        linkAt.set(eyeAt.x + s * RISER.side + this.lean * 0.063, eyeAt.y + RISER.up + tension * 0.024, eyeAt.z + RISER.behind + this.sway.value * 0.18);
        this.risers.set(i as 0 | 1, shoulderAt, linkAt);
      } else {
        const clip = this.sockets.get(LIMBS[i].riser)!;
        linkAt.copy(clip.position).applyQuaternion(this.nowQ.get('chest')!).add(this.at('chest', v0));
      }
      if (this.ghost) {
        this.wing.held[i].value.copy(linkAt).applyMatrix4(down);
        this.wing.held[i + 4].value.copy(this.wing.held[i].value);
      }
    }
    const up = m2.copy(this.body.matrixWorld).invert().multiply(this.wing.group.matrixWorld);
    v1.set(-1.5, 4.2, 1.5).applyMatrix4(up);
    pole0.set(1.5, 4.2, 1.5).applyMatrix4(up);
    for (const limb of LIMBS) {
      const i = limb.index;
      const t = this.toggles[i].mesh;
      const wrist = this.suit.wrists[i];
      m1.makeRotationFromQuaternion(this.nowQ.get(limb.forearm)!).setPosition(this.at(limb.forearm, v0));
      if (this.close) wrist.delta.value.copy(wrist.last).multiply(m2.copy(m1).invert());
      wrist.last.copy(m1);
      const socket = this.sockets.get(limb.grip)!;
      t.position.copy(socket.position).applyQuaternion(this.nowQ.get(socket.parent!.name)!).add(this.at(socket.parent!.name, v0));
      by.subVectors(i ? pole0 : v1, t.position).normalize().lerp(boneDir.set(i ? -0.35 : 0.35, 0.8, 0.45), this.shy[i] * 0.85).normalize();
      bz.copy(BACK).applyQuaternion(this.nowQ.get(limb.hand)!);
      t.quaternion.setFromRotationMatrix(basis(m1, by, v3.copy(bz)));
      (this.wing.held[2 + i].value as THREE.Vector3).copy(t.position).addScaledVector(by, this.ghost ? 0.163 : EYE.toggle).applyMatrix4(down);
    }
  }

  ring(i: number, out: THREE.Vector3) {
    const { mesh } = this.toggles[i];
    mesh.updateWorldMatrix(true, false);
    return out.set(0, 0.146, 0).applyMatrix4(mesh.matrixWorld);
  }

  eyePoint(out: THREE.Vector3) {
    const head = this.at('head', v0);
    q0.copy(this.nowQ.get('head')!);
    out.set(0, 0.052, 0.128).applyQuaternion(q0).add(head);
    this.body.updateWorldMatrix(true, false);
    return out.applyMatrix4(this.body.matrixWorld);
  }

  ski(i: 0 | 1, out: THREE.Vector3) {
    const ski = LIMBS[i].ski;
    return out.set(0, this.ghost ? -0.36 : 0, 0).applyQuaternion(this.nowQ.get(ski)!).add(this.at(ski, v0)).applyMatrix4(this.body.matrixWorld);
  }

  tip(i: 0 | 1, out: THREE.Vector3) {
    return out.set(i ? TIP.x : -TIP.x, TIP.y, TIP.z).applyMatrix4(this.wing.group.matrixWorld);
  }

  snap() {
    this.motion.snap();
    for (const wrist of this.suit.wrists) wrist.delta.value.identity();
    this.watch?.snap();
    this.skis?.snap();
    for (const t of this.toggles) t.motion.snap();
    this.risers?.snap();
    this.wing.motion.snap();
  }
}

function bare(mesh: THREE.SkinnedMesh) {
  const ski = mesh.skeleton.bones.map((b) => b.name.startsWith('ski_'));
  const joints = mesh.geometry.getAttribute('skinIndex');
  const index = mesh.geometry.index!.array;
  const kept: number[] = [];
  for (let i = 0; i < index.length; i += 3) if (!ski[joints.getX(index[i])]) kept.push(index[i], index[i + 1], index[i + 2]);
  const g = mesh.geometry.clone();
  g.setIndex(kept);
  return g;
}

function basis(m: THREE.Matrix4, dir: THREE.Vector3, pole: THREE.Vector3) {
  by.copy(dir).normalize();
  bz.copy(pole).addScaledVector(by, -pole.dot(by)).normalize();
  bx.crossVectors(by, bz);
  return m.makeBasis(bx, by, bz);
}
