import { PerspectiveCamera, Quaternion, Vector3 } from 'three';
import { damp, lerp, Spring } from '../core/math';
import type { Avatar, RiderState } from '../rider/avatar';
import type { Controls, Flight } from '../rider/flight';
import { Pose } from '../rider/pose';
import type { Flurry } from '../world/flurry';
import type { Tags } from './tags';

const BANK = 0.42;
const ROLL = 0.3;
const TURN = 0.1;
const NOD = 0.07;
const WIDE = 7;
const RUSH = 46;
const RISE = 7;
const SLIDE = 9;
const FLAKES = 0.62;
const SHUTTER = 0.011;
const HOP = 2.6;
const REST = 0.3;

export class Still {
  private readonly pose = new Pose();
  private readonly place = new Vector3();
  private readonly aim = new Quaternion();
  private readonly eye = new Vector3();
  private readonly now = new Vector3();
  private readonly wind = new Vector3();
  private readonly hands = { left: new Vector3(), right: new Vector3() };
  private readonly hop = new Spring(70, 8);
  private body!: RiderState;
  private fov = 92;
  private lean = 0;
  private push = 0;
  private charge = 0;

  constructor(private readonly camera: PerspectiveCamera, private readonly avatar: Avatar, private readonly flight: Flight, private readonly flurry: Flurry, readonly tags: Tags) {}

  begin(pose: Pose) {
    const { camera, avatar } = this;
    Object.assign(this.pose, { heading: pose.heading, bank: pose.bank, climb: pose.climb, load: 1, spin: 0, flip: 0 }).pos.copy(pose.pos);
    this.body = Object.create(this.flight, { charge: { value: 0, writable: true } }) as RiderState;
    this.place.copy(camera.position);
    this.aim.copy(camera.quaternion);
    this.fov = camera.fov;
    avatar.eyePoint(this.eye);
    this.lean = this.push = this.charge = 0;
    this.hop.reset();
    this.tags.show(this.place);
  }

  end() {
    const { camera, avatar } = this;
    this.tags.hide();
    camera.position.copy(this.place);
    camera.quaternion.copy(this.aim);
    camera.fov = this.fov;
    camera.updateProjectionMatrix();
    avatar.steer = avatar.brake = avatar.dive = 0;
    this.flurry.blown.value.set(0, 0, 0);
  }

  step(controls: Controls, bank: number, dt: number) {
    const { steer, pitch, hold, released } = controls;
    const { camera, avatar, pose, body, eye, now, wind, flurry, hands } = this;
    const step = Math.min(dt, 0.033);
    this.lean = damp(this.lean, steer, 7, dt);
    this.push = damp(this.push, pitch, 6, dt);
    if (released) this.hop.velocity += this.charge * HOP;
    this.charge = body.charge = hold ? Math.min(1, this.charge + dt * 2.4) : damp(this.charge, 0, 16, dt);
    const { lean, push } = this;
    const dive = Math.max(0, push);
    const lift = Math.max(0, -push);
    pose.bank = bank + lean * BANK;
    avatar.steer = steer;
    avatar.dive = dive;
    avatar.brake = lerp(REST, 1, lift);
    avatar.update(pose, body, dt);

    avatar.eyePoint(now).sub(eye);
    camera.position.copy(this.place).add(now);
    camera.position.y += this.hop.step(0, step) + lift * 0.12;
    camera.quaternion.copy(this.aim);
    camera.rotateY(-lean * TURN);
    camera.rotateX(lift * NOD - dive * NOD * 0.4);
    camera.rotateZ(-lean * ROLL);
    camera.fov = this.fov + dive * WIDE - lift * WIDE * 0.4;
    camera.updateProjectionMatrix();
    camera.updateMatrixWorld();

    const { heading } = pose;
    const pace = dive * RUSH;
    const side = lean * SLIDE;
    wind.set(-Math.sin(heading) * pace - Math.cos(heading) * side, -lift * RISE, Math.cos(heading) * pace - Math.sin(heading) * side);
    flurry.blown.value.addScaledVector(wind, dt);
    flurry.travel.value.copy(wind).negate();
    flurry.held.value = SHUTTER;
    flurry.density.value = FLAKES;

    avatar.ring(0, hands.left);
    avatar.ring(1, hands.right);
    this.tags.step(camera, this.aim, hands, controls, lean, dt);
  }
}
