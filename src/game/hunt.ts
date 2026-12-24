import type * as THREE from 'three/webgpu';
import { clamp, DEG, saturate, smoothstep } from '../core/math';

export interface Slab {
  begin(s: number, across: number): void;
  update(dt: number, front: number, camera: THREE.Camera, cover?: number): void;
  engulf(progress: number, approach?: number): void;
  reset(): void;
}

const CRACK = { from: 3507, lead: 40, held: 24, until: 3620 };
const PACE = { speed: 37, lag: 34, grip: 0.36 };
const GRACE = { lag: 34, seconds: 1.4 };
const FEAR = 60;
const WHITE = 0.36;

export class Hunt {
  active = false;
  front = 0;
  dip = 0;
  private rim = 0;
  private grace = 0;
  private fear = 0;
  private white = 0;

  constructor(private readonly slab: Slab | null) {}

  reset() {
    this.active = false;
    this.rim = this.dip = 0;
    this.front = this.grace = this.white = 0;
    this.slab?.reset();
  }

  expose() {
    this.slab?.begin(CRACK.from, 0);
  }

  get near() {
    return this.active ? this.fear : 0;
  }

  get buried() {
    return this.white === WHITE;
  }

  get blind() {
    return this.white > 0;
  }

  spare(s: number, caught = false) {
    if (!this.active) return;
    this.white = caught ? WHITE : 0;
    this.front = Math.min(this.front, s - GRACE.lag);
    this.grace = GRACE.seconds;
  }

  run(dt: number, s: number, across: number, speed: number) {
    if (s >= 3480 && s < 3610) {
      this.rim += clamp(dt, 0, 0.05);
      this.dip = 8 * DEG * smoothstep(0.3, 0.63, this.rim) * smoothstep(3610, 3550, s);
    } else this.dip = this.rim = 0;
    if (!this.active) {
      if (s < CRACK.from) return false;
      this.active = true;
      this.front = s - CRACK.lead;
      this.slab?.begin(s, across);
    }
    this.grace -= dt;
    const lag = s - this.front;
    const pace = PACE.speed + (lag - PACE.lag) * PACE.grip;
    this.front += (this.grace > 0 ? Math.min(pace, speed) : pace) * dt;
    if (s < CRACK.until) this.front = Math.min(this.front, s - CRACK.held);
    this.fear = saturate(1 - (s - this.front) / FEAR);
    return s < this.front;
  }

  show(dt: number, camera: THREE.Camera) {
    if (!this.active) return;
    this.slab?.update(dt, this.front, camera, smoothstep(0, 0.11, this.white));
    this.white = Math.max(0, this.white - Math.min(dt, 0.05));
  }
}
