import { Vector3 } from 'three';
import { clamp } from '../../core/math';
import type { Flight } from '../../rider/flight';
import type { Post } from '../obstacles';
import { Contact, contacts, Matter, solid } from './contacts';

const soft = (1 << Matter.Leaves) | (1 << Matter.Flag);
const radius = 0.5;
const at = new Vector3();
const hit = new Contact();
const near = [new Contact(), new Contact()];
const NET = { clear: 0.5, stiff: 5, deep: 1.2, reach: 1.2, seek: 1.3, follow: 0.15, settle: 22, loud: 3, rest: 0.05, fade: 10 };
export const netPoint = new Vector3();
export const netPull = new Vector3();

export class Impact {
  private readonly start = new Vector3();
  private readonly normal = new Vector3();
  private readonly mesh = new Vector3();
  readonly spot = new Vector3();
  private readonly rope = new Vector3();
  private give = 0;
  private rate = 0;
  private stiff = 0;
  private held = false;
  private brush = 0;

  reset() {
    netPull.setScalar(0);
    this.brush = this.give = this.rate = 0;
    this.held = false;
  }

  begin(f: Flight) {
    this.start.copy(f.pos);
    if (this.held) f.vel.addScaledVector(this.mesh,this.rate);
  }

  private span(x: number, y: number, z: number, from: Vector3) {
    const n = this.mesh;
    if (!contacts!.capsule(x,y+0.35,z,x,y+1.35,z,NET.clear+this.give+0.4,hit,1 << Matter.Net)) return false;
    if (!this.held) n.set(from.x-hit.x,0,from.z-hit.z).normalize();
    const { x: nx, z: nz } = n;
    let ends = 0;
    for (const side of [-1,1]) {
      const px = hit.x+nz*side*NET.reach, pz = hit.z-nx*side*NET.reach;
      if (contacts!.capsule(px,y+0.35,pz,px,y+1.35,pz,NET.seek,near[ends],1 << Matter.Net)) ends++;
    }
    const a = ends ? near[0] : hit, b = ends > 1 ? near[1] : hit;
    n.set(a.z-b.z,0,b.x-a.x);
    if (n.lengthSq() < 0.25) n.set(nx,0,nz);
    n.normalize();
    if (n.x*nx+n.z*nz < 0) n.negate();
    if (this.held) n.set(nx+(n.x-nx)*NET.follow,0,nz+(n.z-nz)*NET.follow).normalize();
    this.rope.set((a.x+b.x)/2,0,(a.z+b.z)/2);
    return true;
  }

  private off(p: Vector3) {
    return (p.x-this.rope.x)*this.mesh.x+(p.z-this.rope.z)*this.mesh.z;
  }

  private catch(f: Flight) {
    const n = this.mesh;
    const into = -f.vel.dot(n);
    if (into <= 0) return;
    this.held = true;
    this.give = clamp(NET.clear-this.off(at),0,NET.clear);
    this.rate = into;
    this.stiff = Math.max(NET.stiff,into/(Math.E*NET.deep));
    f.events.push(into > NET.loud ? { type:'glance', value:into, label:'net', side:0 } : { type:'brush', value:0.4, label:'net', side:0 });
  }

  private lean(f: Flight, dt: number) {
    const { pos, vel } = f;
    const n = this.mesh;
    if (!this.span(pos.x,pos.y,pos.z,this.start)) {
      this.held = false;
      return;
    }
    const out = vel.dot(n);
    this.rate = Math.max(this.rate,-out);
    this.rate -= (this.stiff*this.stiff*this.give+2*this.stiff*this.rate)*dt;
    this.give += this.rate*dt;
    const deep = NET.clear-this.off(pos);
    if (this.rate <= 0 && deep < NET.rest) {
      this.held = false;
      return;
    }
    if (this.rate <= 0) this.give = Math.min(this.give,deep);
    pos.addScaledVector(n,(deep+this.rate*dt-this.give)*(1-Math.exp(-NET.settle*dt))-this.rate*dt);
    vel.addScaledVector(n,-Math.min(out,0));
    f.face();
    vel.addScaledVector(n,-this.rate);
    pos.y = Math.max(pos.y,f.field.height(pos.x,pos.z));
    netPoint.set(pos.x,pos.y+1.2,pos.z).addScaledVector(n,this.give-NET.clear);
    netPull.copy(n).multiplyScalar(-this.give);
  }

  post(f: Flight, p: Post, d: number) {
    const t = Math.min(1,p.trunk / Math.max(d,0.01));
    return f.obstacles.backed(p.x+(f.pos.x-p.x)*t, f.pos.y, p.z+(f.pos.z-p.z)*t);
  }

  resolve(f: Flight, dt: number, slam: number) {
    if (!contacts) return;
    const { pos, vel } = f;
    this.brush = Math.max(0,this.brush-dt);
    if (this.held) this.lean(f,dt);
    else netPull.multiplyScalar(Math.exp(-NET.fade*dt));
    const n = this.normal;
    const steps = Math.max(1, Math.ceil(this.start.distanceTo(pos) / 0.24));
    const ground = f.surface(pos.x,pos.y,pos.z);
    const c = Math.cos(f.heading), s = Math.sin(f.heading);
    const mask = solid & ~(f.mode === 'crash' ? 0 : 1 << Matter.Pad) & ~(1 << Matter.Bore)
      & ~(f.mode === 'cable' ? 1 << Matter.Cable : 0) & ~(1 << Matter.Bank);
    for (let i=1;i<=steps;i++) {
      const { x,y,z } = at.lerpVectors(this.start,pos,i/steps);
      const above = Math.max(y + (vel.y < -2 ? -0.14 : 0.08), Math.min(y+0.34,ground+0.27));
      if (f.mode !== 'crash') {
        if (!this.held && contacts.capsule(x,y+0.35,z,x,y+1.35,z,NET.clear,hit,1 << Matter.Net,above) && this.span(x,y,z,this.start)) {
          this.catch(f);
          if (this.held) {
            pos.copy(at);
            return this.lean(f,dt);
          }
        } else if (!this.brush && contacts.capsule(x,y+0.35,z,x,y+1.35,z,radius,hit,soft,above)) {
          this.brush = 0.28;
          const branch = hit.kind === Matter.Leaves;
          if (branch) vel.multiplyScalar(0.955);
          const side = (hit.x-x)*c + (hit.z-z)*s < 0 ? -1 : 1;
          f.events.push({ type:'brush', value:branch ? 0.6 : 0.23, label:branch ? 'tree' : 'flag', side:branch ? side : 0 });
        }
      }
      const body = contacts.capsule(x,y+0.4,z,x,y+1.32,z,radius,hit,mask,above);
      if (!body && !contacts.capsule(x-0.6*s,y+0.1,z+0.6*c,x+0.83*s,y+0.1,z-0.83*c,0.31,hit,mask,above)) continue;
      const feet = hit.y-y;
      if (feet < 0.48 && hit.y < f.field.height(hit.x,hit.z)+0.36) continue;
      if (hit.kind === Matter.Roof && feet < 0.38 && ground >= y-0.32) continue;
      if (hit.kind === Matter.Cable || (hit.kind === Matter.Cabin || hit.kind === Matter.Hard) && feet > 1.28) {
        const under = feet > 0.65;
        const level = hit.y + (under ? -1.85 : 0.17);
        if (!under || level >= ground) {
          pos.y = under ? Math.min(pos.y,level) : Math.max(pos.y,level);
          vel.y = under ? Math.min(vel.y,-2) : Math.max(vel.y,2);
          if (!this.brush && f.mode !== 'crash') f.events.push({type:'glance',value:f.speed,label:hit.kind===Matter.Cabin?'cabin':hit.kind===Matter.Cable?'cable':'edge',side:0});
          this.brush = 0.14;
          return;
        }
      }
      if (feet < (hit.kind === Matter.Roof ? 0.45 : 0.22) && f.mode === 'air' && vel.y > -8 && hit.kind !== Matter.Trunk) {
        pos.y = hit.y + 0.16;
        vel.y = Math.max(vel.y,2);
        if (!this.brush) f.events.push({type:'glance',value:f.speed,label:'edge',side:0});
        this.brush = 0.16;
        return;
      }
      const along = body ? 0 : clamp((hit.x-this.start.x)*s-(hit.z-this.start.z)*c,-0.6,0.83);
      n.set(this.start.x+s*along-hit.x, this.start.y+(body ? clamp(hit.y-this.start.y,0.4,1.32) : 0.1)-hit.y, this.start.z-c*along-hit.z);
      if (n.lengthSq() < 1e-8) n.copy(vel).negate();
      n.normalize();
      const into = -vel.dot(n);
      if (into <= 0) continue;
      pos.lerpVectors(this.start,pos,(i-1)/steps);
      vel.addScaledVector(n,into);
      if (f.mode === 'crash') return;
      if (into > slam || (into > 0.8 * f.speed && into > 9)) {
        this.spot.set(hit.x,hit.y,hit.z);
        return hit.kind === Matter.Trunk ? 'tree' : hit.kind === Matter.Rail ? 'rail' : 'wall';
      }
      vel.addScaledVector(n, Math.min(3,into*0.5));
      f.face();
      if (into > 2) f.events.push({ type:'glance', value:into, label:'edge', side:0 });
      return;
    }
  }
}
