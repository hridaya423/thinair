import * as THREE from 'three/webgpu';
import { damp } from '../core/math';

const TURN = { x: 0.034, y: 0.02 };
const SLIDE = { x: 0.085, y: 0.04 };
const BREATH = { x: 0.35, y: 0.22 };
const AWAKE = 40;

export class Hover {
  private readonly place = new THREE.Vector3();
  private readonly aim = new THREE.Quaternion();
  private readonly pointer = { x: 0, y: 0 };
  private x = 0;
  private y = 0;
  private weight = 0;
  private time = 0;
  private idle = 0;

  constructor(private readonly camera: THREE.PerspectiveCamera, private readonly calm: boolean) {
    addEventListener('pointermove', (e) => {
      this.pointer.x = (e.clientX / innerWidth) * 2 - 1;
      this.pointer.y = (e.clientY / innerHeight) * 2 - 1;
      this.idle = 0;
    });
  }

  step(live: boolean, on: boolean, dt: number) {
    const { camera, place, aim, pointer } = this;
    if (live) {
      place.copy(camera.position);
      aim.copy(camera.quaternion);
    }
    if (this.calm) return false;
    if (!on) this.idle = 0;
    else this.idle += dt;
    const awake = on && this.idle < AWAKE;
    const was = this.weight;
    this.weight = damp(was, awake ? 1 : 0, on ? 1.6 : 9, dt);
    if (this.weight < 1e-3) {
      this.weight = this.time = this.x = this.y = 0;
      if (!live && was) this.rest();
      return was > 0;
    }
    this.time += dt;
    this.x = damp(this.x, pointer.x + Math.sin(this.time * 0.42) * BREATH.x, 2.4, dt);
    this.y = damp(this.y, pointer.y + Math.sin(this.time * 0.9) * BREATH.y, 2.4, dt);
    if (!live) this.rest();
    const [x, y] = [this.x * this.weight, this.y * this.weight];
    camera.translateX(x * SLIDE.x);
    camera.translateY(-y * SLIDE.y);
    camera.rotateY(-x * TURN.x);
    camera.rotateX(-y * TURN.y);
    return true;
  }

  private rest() {
    this.camera.position.copy(this.place);
    this.camera.quaternion.copy(this.aim);
  }
}
