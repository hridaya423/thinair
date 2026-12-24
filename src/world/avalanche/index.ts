import * as THREE from 'three/webgpu';
import { clamp, damp, saturate, smoothstep } from '../../core/math';
import type { N } from '../../core/tsl';
import type { Tier } from '../../engine/quality';
import { FINISH, type Course } from '../../game/course';
import type { Environment } from '../env';
import type { Terrain } from '../terrain';
import { debris } from './debris';
import { Flow } from './flow';
import { fracture } from './fracture';
import { powder } from './powder';
import { bed, Face, plates } from './release';
import type { Runout } from './runout';
import { torrent } from './torrent';
import { crystals, reflection, veil } from './veil';
import { force, gatePressure, gust } from './wind';

interface AirPass {
  air: THREE.Object3D;
  depth: N;
  exposure?: N;
  balance?: N;
  runout?: Runout;
}

export class Avalanche {
  readonly group = new THREE.Group();
  private readonly air = new THREE.Group();
  private readonly flow: Flow;
  private readonly seam: THREE.Mesh;
  private readonly grains: THREE.Mesh;
  private readonly curtain: THREE.Mesh;
  private readonly blocks: ReturnType<typeof debris>;
  private readonly bank: THREE.Mesh;
  private readonly release = new THREE.Group();
  private readonly face: Face;
  private readonly slide: THREE.Mesh;
  private readonly ice?: THREE.Mesh;
  private readonly runout?: Runout;
  private approach = 0;
  private speed = 36;
  private readonly point = { x: 0, y: 0, z: 0, s: 0 };

  constructor(env: Environment, terrain: Terrain, private readonly course: Course, tier: Tier, lumps: { chunk: THREE.BufferGeometry; snow: THREE.Texture }, atlas: THREE.Texture, pass?: AirPass) {
    const flow = this.flow = new Flow(course);
    this.runout = pass?.runout;
    const face = this.face = new Face(course);
    this.release.add(bed(face, flow, env, terrain), plates(face, flow, env, terrain));
    this.seam = fracture(flow, env, terrain);
    this.blocks = debris(flow, env, terrain, tier, lumps, pass?.depth);
    this.curtain = veil(flow, env, pass?.exposure, pass?.balance);
    this.bank = powder(flow, env, terrain, tier, pass?.depth, atlas);
    this.slide = torrent(face, flow, env, terrain, atlas, pass?.depth);
    this.air.add(this.slide);
    this.group.add(this.seam, this.blocks.mesh, this.release);
    this.grains = crystals(flow, env, pass?.depth, tier.rich ? 2200 : 1200, pass?.exposure, pass?.balance);
    this.air.add(this.bank, this.blocks.trails, this.curtain, this.grains);
    if (pass && !this.runout) {
      this.ice = reflection(flow, env, terrain, pass.depth);
      this.air.add(this.ice);
    }
    (pass?.air ?? this.group).add(this.air);
    this.reset();
  }

  begin(s: number, across: number) {
    this.reset();
    this.flow.start.value = s;
    this.flow.across.value = across;
    if (s > 3600) this.flow.age.value = Math.max(7, (s - 3507) / 31);
    this.release.visible = s < 3900;
    this.slide.visible = s <= 3600;
    this.group.visible = this.air.visible = this.grains.visible = true;
  }

  update(dt: number, front: number, camera: THREE.Camera, cover = 0) {
    if (!this.group.visible) return;
    const f = this.flow;
    dt = clamp(dt, 0, 0.05);
    f.age.value += dt;
    const age = f.age.value;
    const progress = f.lake.value;
    const { x, z } = camera.position;
    if (dt > 0 && f.lead.value) {
      const pace = f.eye.value.distanceTo(camera.position) / dt;
      this.speed = damp(this.speed, Math.min(60, pace), 3.5, dt);
    }
    f.eye.value.copy(camera.position);
    const lead = this.course.project(x, z, front, 170).s;
    if (progress > 0) front += (lead - 6 - front) * this.approach;
    if (this.runout && progress > 0) f.volume.value = this.runout.update(this.course, front, progress);
    f.travel.value = f.front.value ? clamp(front - f.front.value, 0, 4) : 0;
    gatePressure.value = smoothstep(-31, -8, front - FINISH) * smoothstep(51, 7, front - FINISH) * smoothstep(0, 0.052, progress);
    f.front.value = front;
    f.lead.value = lead;
    const reach = 24 - 7 * smoothstep(26, 51, this.speed);
    const passed = f.tip.value;
    f.tip.value = front + ((lead - front) * 0.9 + reach) * smoothstep(0.18, 1.35, age);
    f.pace.value = passed ? clamp(f.tip.value - passed, 0, 3) : 0;
    f.step.value = dt;
    f.white.value = progress > 0 ? smoothstep(0.31, 0.416, progress) * smoothstep(0.94, 0.65, progress) : cover;
    this.curtain.visible = f.white.value > 0;
    this.grains.visible = progress > 0.16 || (age > 0.6 && age < 9 && lead - front < 70);
    this.bank.visible = f.white.value < 1 && progress < 0.44 && f.volume.value < 1;
    if (this.ice) this.ice.visible = progress > 0.12 && progress < 0.44;
    const blocks = this.blocks;
    blocks.mesh.visible = (progress === 0 && lead < 4400 && cover < 1) || (progress > 0.04 && progress < 0.395);
    blocks.trails.visible = blocks.mesh.visible;
    blocks.mesh.geometry.instanceCount = progress > 0 ? blocks.whole : age < 6.1 ? blocks.total : blocks.chips;
    this.seam.visible = age < 6;
    this.release.visible = lead < 3900;
    this.slide.visible = this.release.visible && age < 7;
    const p = this.course.at(f.tip.value, this.point);
    const heading = this.course.heading(p.s);
    const ahead = this.course.heading(lead);
    f.forward.value.set(Math.sin(ahead), -Math.cos(ahead));
    gust.value.set(p.x, p.z, Math.sin(heading), -Math.cos(heading));
    const impact = age < 5.6 ? this.face.buffet(age, gust.value) : 0;
    force.value = smoothstep(0.5, 2, age) * smoothstep(0.48, 0.16, progress) * (1 + 2.8 * impact);
    if (progress === 1) this.reset();
  }

  engulf(amount: number, approach = smoothstep(0.1, 0.445, amount)) {
    this.flow.lake.value = saturate(amount);
    this.approach = saturate(approach);
  }

  reset() {
    this.group.visible = this.air.visible = false;
    this.speed = 36;
    this.approach = 0;
    this.runout?.reset();
    this.flow.tip.value = this.flow.lead.value = this.flow.front.value = 0;
    this.flow.age.value = this.flow.lake.value = this.flow.white.value = this.flow.volume.value = 0;
    force.value = gatePressure.value = this.flow.travel.value = 0;
  }
}
