import { Vector3 } from 'three';
import { clamp, smoothstep } from '../../core/math';
import type { Pose } from '../../rider/pose';
import { RISE, SAIL } from '../../rider/sail';
import type { Tube } from '../obstacles';
import { Contact, contacts, Matter, solid } from './contacts';

const up = new Vector3(0, 1, 0);
const origin = new Vector3(), tip = new Vector3(), mid = new Vector3();
const hit = new Contact();

export function fold(tube: Tube | undefined, pose: Pose, scale: Vector3, offset: Vector3) {
  offset.set(0, 0, 0);
  scale.setScalar(1);
  if (!tube) return;
  const { pos } = pose;
  const x = pos.x - tube.x, z = pos.z - tube.z;
  const along = x * tube.dx + z * tube.dz;
  const across = z * tube.dx - x * tube.dz;
  const lift = pos.y - tube.y0 - along * tube.slope;
  if (along < -17 || along > tube.length + 17 || Math.abs(across) > tube.radius + 2 || lift > tube.radius + tube.lift) return;
  const t = smoothstep(-17, -4, Math.min(along, tube.length - along));
  const pull = (across - clamp(across * 0.86, -2.1, 2.1)) * t;
  offset.set(tube.dz * pull, -Math.max(0, lift - 0.6) * t, -tube.dx * pull);
  scale.set(1 - t * 0.49, 1 - t * 0.39, 1 - t * 0.32);
}

export class CanopyContact {
  left = 0;
  right = 0;

  update(pose: Pose, air: number, tube: Tube | undefined, scale: Vector3, offset: Vector3, dt: number) {
    fold(tube, pose, scale, offset);
    origin.copy(pose.pos).add(offset);
    origin.y += 1.18 + air * 0.1;
    offset.applyAxisAngle(up, pose.heading);
    if (!contacts) return;
    const pitch = pose.climb * air * 0.8 - 0.02 * (1 - air);
    const bank = pose.bank * (0.72 + air * 0.34) * scale.x;
    const c = Math.cos(pose.heading), s = Math.sin(pose.heading);
    const sin = Math.sin(bank), cos = Math.cos(bank);
    const cp = Math.cos(pitch), sp = Math.sin(pitch);
    const mask = solid & ~(1 << Matter.Bell);
    for (let side = -1; side <= 1; side += 2) {
      let tuck = Math.max(0, (side < 0 ? this.left : this.right) - dt * 2.8);
      for (let i = 0; i <= 3; i++) {
        const a = side * i * 0.28;
        const reach = Math.sin(a) * SAIL.radius * scale.x, lift = (Math.cos(a) * SAIL.radius + RISE) * scale.y;
        const x = reach * cos + lift * sin;
        const h = lift * cos - reach * sin;
        const chord = (1.03 - 0.056 * i * i) * scale.z;
        const back = h * sp + 0.5 * cp * scale.z;
        tip.set(x*c-back*s, h*cp-0.5*sp*scale.z, x*s+back*c).add(origin);
        const cloth = i && contacts.capsule(mid.x,mid.y,mid.z,tip.x,tip.y,tip.z,0.43,hit,mask);
        if (cloth || contacts.capsule(tip.x+s*chord,tip.y+sp*chord,tip.z-c*chord,tip.x-s*chord,tip.y-sp*chord,tip.z+c*chord,0.46,hit,mask)
          || contacts.capsule(origin.x,origin.y,origin.z,tip.x,tip.y,tip.z,0.3,hit,mask)) {
          tuck = 1;
          break;
        }
        mid.copy(tip);
      }
      if (side < 0) this.left = tuck;
      else this.right = tuck;
    }
    if (this.left === 1 && this.right === 1) {
      for (let i=1; i<=5; i++) {
        const height = i*0.46;
        if (!contacts.capsule(origin.x,origin.y,origin.z,origin.x,origin.y+height,origin.z,0.5,hit,mask)) continue;
        scale.y *= Math.max(0.08, (height-0.46)/2.3);
        scale.z *= 0.55;
        break;
      }
    }
  }
}
