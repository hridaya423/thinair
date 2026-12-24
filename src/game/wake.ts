import { Vector3 } from 'three';
import { damp, smoothstep } from '../core/math';
import type { Avatar, RiderState } from '../rider/avatar';
import type { Flight } from '../rider/flight';
import type { Pose } from '../rider/pose';
import { LANDING, SHED, WALL, type Burst, type Spray } from '../world/spray';
import type { Tracks } from '../world/tracks';

const VAPOUR = 14;
const GRIND = { out: 0.9, up: 0.75, front: 1.9, away: 2.2, keep: 0.98, rise: 2.4, rate: 26000 };

export interface Skier {
  avatar: Avatar;
  state: RiderState;
  pose: Pose;
  vel: Vector3;
  slip: number;
  snow: number;
}

const FEET = [0, 1] as const;

export class Wake {
  private readonly spot = new Vector3();
  private readonly aloft = [false, false];
  private shock = 0;
  private grinding = false;
  private shocked = 0;
  private readonly sink = new Float32Array(2);
  private readonly burst: Burst = { x: 0, y: 0, z: 0, vx: 0, vy: 0, vz: 0, keep: 0, dx: 0, dy: 0, dz: 0, spread: 1, size: 1, ahead: 0, lift: 1, puffs: 0.3, body: 0 };

  constructor(private readonly tracks: Tracks, private readonly spray: Spray) {}

  clear() {
    this.tracks.reset();
    this.shock = this.shocked = 0;
    this.sink.fill(0);
    this.aloft.fill(false);
    this.grinding = false;
    this.spray.reset();
  }

  leave(first: 0 | 2) {
    for (const i of FEET) {
      this.tracks.lift(first + i);
      this.spray.close(first + i);
    }
  }

  follow(first: 0 | 2, { avatar, state, pose, vel, slip, snow }: Skier, dt: number) {
    const { tracks, spray } = this;
    const own = first === 0;
    if (own && this.shocked > 0) {
      this.shocked = Math.max(0, this.shocked - dt);
      if (state.mode === 'snow') {
        this.plume(pose.pos, vel, 7800 * this.shocked, dt);
        const dust = this.spot.set(0, 0, 0).applyMatrix4(avatar.wing.group.matrixWorld);
        this.dust(dust, vel, pose.heading, 0, 0, 0, 0);
        this.burst.keep = 0.52;
        this.burst.spread = 2.4;
        this.burst.dy = -2.1;
        this.burst.size = 0.63;
        this.burst.puffs = 0.17;
        spray.emit(SHED, 3100 * this.shock, dt, this.burst);
      }
      if (this.shocked <= 0) {
        spray.close(LANDING);
        spray.close(SHED);
      }
    }
    const carve = Math.abs(pose.bank);
    const edge = pose.bank * 0.45 + slip * 0.55;
    const skid = Math.abs(slip);
    const skidForce = smoothstep(0.012, 0.24, skid);
    const load = smoothstep(0.8, 2.8, pose.load);
    const dig = smoothstep(0.045, 0.59, carve * 0.58 + skid * 0.92) * smoothstep(7, 21, state.speed);
    const pace = smoothstep(5, 32, state.speed);
    const brake = own ? avatar.brake : 0;
    const aloft = state.mode !== 'snow';
    const loose = aloft ? 0 : Math.max(0, snow);
    const yieldSnow = 1 + Math.min(0, snow) * 0.982;
    const rider = first / 2;
    this.sink[rider] = damp(this.sink[rider], loose * (0.041 + 0.025 * pace), 17, dt);
    avatar.group.position.y -= this.sink[rider];
    const turned = this.aloft[rider] !== aloft;
    this.aloft[rider] = aloft;
    for (const i of FEET) {
      const id = first + i;
      if (turned) spray.close(id);
      if (aloft || state.speed < 0.3) {
        tracks.lift(id, aloft ? dt : 0);
        if (own || state.speed < VAPOUR) spray.close(id);
        else this.vapour(id, avatar.tip(i, this.spot), dt);
        continue;
      }
      const p = avatar.ski(i, this.spot);
      // Project each sole onto the local snow plane. The inside foot can
      // lift well clear while the rider is still in ground contact.
      const { pos } = pose;
      const n = state.normal;
      const clearance = (p.x - pos.x) * n.x + (p.y - pos.y) * n.y + (p.z - pos.z) * n.z;
      const contact = 1 - smoothstep(0.042, 0.108, clearance - this.sink[rider]);
      if (contact < 0.04) {
        tracks.lift(id);
        spray.close(id);
        continue;
      }
      const s = i ? 1 : -1;
      const outer = 1 - 0.83 * smoothstep(0, 0.34, s * edge);
      const shear = outer * (dig * (0.86 + load * 0.36) + skidForce * 0.34);
      const thrown = pace * (loose * 0.42 + load * (0.15 + loose * 0.26));
      const bite = contact * yieldSnow;
      const pressure = Math.min(1, shear + brake * smoothstep(1, 10, state.speed) + thrown) * bite;
      const lateral = s * (0.36 + brake * 3.6 + loose * 1.2) - Math.sign(edge) * shear * (4.4 + skidForce * 2.1);
      this.dust(p, vel, pose.heading, lateral, Math.min(1, shear + thrown) * bite, brake * bite, pace);
      this.burst.body = pressure;
      this.burst.ahead = 0.88 + 0.54 * pressure;
      this.burst.lift += loose * (1.1 + 1.2 * load);
      this.burst.size += loose * 0.38;
      this.burst.puffs += loose * 0.17 + (own ? 0 : 0.31);
      if (!own) {
        this.burst.keep *= 0.65;
        this.burst.dy += pace * 1.69;
        this.burst.lift += pace * 2.1;
        this.burst.size += 0.57;
        this.burst.spread += 1.16;
      }
      spray.cut(id, pose.heading, pressure, loose * pace * bite, brake);
      spray.emit(id, (own ? 700 : 3900) * pace * bite + pressure * (own ? 28000 : 13200), dt, this.burst);
      const groove = (0.34 + load * 0.23 + carve * 0.5 * outer + loose * 0.38) * bite;
      tracks.press(id, p.x, p.z, 0.05 + carve * 0.044 + skid * 0.055, groove, skid);
    }
  }

  private dust(at: Vector3, vel: Vector3, heading: number, out: number, dig: number, brake: number, pace: number) {
    const { burst } = this;
    const effort = Math.min(1, dig + brake);
    burst.x = at.x;
    burst.y = at.y + 0.02;
    burst.z = at.z;
    burst.vx = vel.x;
    burst.vy = vel.y;
    burst.vz = vel.z;
    burst.keep = 0.49 + effort * 0.51;
    burst.dx = Math.cos(heading) * out;
    burst.dy = 0.35 + dig * 5.5 + brake * 4.4;
    burst.dz = Math.sin(heading) * out;
    burst.ahead = effort * 0.98 + dig * 0.3;
    burst.spread = 0.3 + pace * 0.5 + effort * 0.5;
    burst.puffs = 0.1 + effort * 0.05 + dig * 0.02 + brake * 0.2;
    burst.size = 0.35 + effort * 0.65 + brake * 0.5 + dig * 0.25;
    burst.lift = 0.3 + dig * 5 + brake * 1.4;
    burst.body = Math.max(dig, brake);
  }

  rub(f: Flight, dt: number) {
    if (this.shocked > 0) return;
    if (!f.rubbing) {
      if (this.grinding) this.spray.close(WALL);
      this.grinding = false;
      return;
    }
    this.grinding = true;
    const c = Math.cos(f.heading);
    const s = Math.sin(f.heading);
    const out = GRIND.out * f.sideSign;
    const pace = smoothstep(8, 34, f.speed);
    this.spot.set(f.pos.x + c * out + s * GRIND.front, f.pos.y + GRIND.up, f.pos.z + s * out - c * GRIND.front);
    this.dust(this.spot, f.vel, f.heading, -f.sideSign * GRIND.away, 0.4 * pace, 0, pace);
    this.burst.keep = GRIND.keep;
    this.burst.dy = GRIND.rise;
    this.spray.emit(WALL, GRIND.rate * pace, dt, this.burst);
  }

  private vapour(id: number, tip: Vector3, dt: number) {
    const { burst } = this;
    burst.x = tip.x;
    burst.y = tip.y;
    burst.z = tip.z;
    burst.vx = burst.vy = burst.vz = burst.dx = burst.dz = burst.ahead = burst.keep = 0;
    burst.dy = 0.4;
    burst.spread = 0.12;
    burst.size = 0.55;
    burst.lift = 0;
    burst.puffs = 1;
    burst.body = 0;
    this.spray.emit(id, 260, dt, burst);
  }

  land(f: Flight, strength: number, layer: number) {
    const snow = 1 + Math.min(0, layer) + 0.58 * Math.max(0, layer);
    this.shock = Math.min(1, smoothstep(1.8, 7, strength) * snow);
    this.shocked = this.shock * 0.24;
    this.spray.close(LANDING);
    this.plume(f.pos, f.vel, (580 + strength * 510) * snow, 1);
    if (!this.shocked) this.spray.close(LANDING);
  }

  private plume(at: Vector3, vel: Vector3, rate: number, dt: number) {
    const { burst, shock } = this;
    burst.x = at.x;
    burst.y = at.y + 0.05;
    burst.z = at.z;
    burst.vx = vel.x;
    burst.vy = Math.min(0, vel.y) * 0.35;
    burst.vz = vel.z;
    burst.keep = 0.93;
    burst.ahead = 0;
    burst.dx = 2.3 + shock * 4.6;
    burst.dy = 1.2 + shock * 2.8;
    burst.dz = 0;
    burst.spread = 1 + shock * 0.8;
    burst.puffs = 0.5 + shock * 0.05;
    burst.body = shock;
    burst.size = 1.1 + shock * 0.7;
    burst.lift = 1.6 + shock * 1.3;
    this.spray.emit(LANDING, rate, dt, burst);
  }
}
