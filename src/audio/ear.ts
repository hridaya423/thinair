import { clamp } from '../core/math';
import type { Point, SoundField } from './field';

export interface Moving extends Point { vx?: number; vy?: number; vz?: number }

const SOUND = 325;
const JUMP = 120;
const HIDDEN = 750;

export class Ear {
  x = 0;
  y = 0;
  z = 0;
  yaw = 0;
  vx = 0;
  vy = 0;
  vz = 0;
  field: SoundField | undefined;

  move(x: number, y: number, z: number, yaw: number, step: number) {
    const dx = x - this.x, dy = y - this.y, dz = z - this.z;
    const still = Math.hypot(dx, dy, dz) > JUMP * step;
    this.vx = still ? 0 : dx / step;
    this.vy = still ? 0 : dy / step;
    this.vz = still ? 0 : dz / step;
    this.x = x;
    this.y = y;
    this.z = z;
    this.yaw = yaw;
  }

  reset() {
    this.x = this.y = this.z = this.yaw = this.vx = this.vy = this.vz = 0;
  }

  beside(right: number, up: number, ahead: number, along = 0): Moving {
    const cos = Math.cos(this.yaw), sin = Math.sin(this.yaw);
    return {
      x: this.x + right * cos + ahead * sin, y: this.y + up, z: this.z + right * sin - ahead * cos,
      vx: this.vx * along, vy: this.vy * along, vz: this.vz * along,
    };
  }

  doppler(at: Moving, after = 0) {
    const vx = (at.vx ?? 0) - this.vx, vy = (at.vy ?? 0) - this.vy, vz = (at.vz ?? 0) - this.vz;
    const dx = at.x - this.x + vx * after, dy = at.y - this.y + vy * after, dz = at.z - this.z + vz * after;
    const closing = -(dx * vx + dy * vy + dz * vz) / Math.max(1, Math.hypot(dx, dy, dz));
    return 1 + clamp(closing, -60, 60) / SOUND;
  }

  brightness(at: Point) {
    const d = Math.hypot(at.x - this.x, at.y - this.y, at.z - this.z);
    const air = 20000 / (1 + (d / 45) ** 0.75);
    return this.field?.hides(this, at) ? Math.min(air, HIDDEN) : air;
  }
}
