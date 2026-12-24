import * as THREE from 'three/webgpu';
import { clone } from 'three/addons/utils/SkeletonUtils.js';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { smoothstep } from '../core/math';
import { tsl, type N } from '../core/tsl';
import { Rigid } from '../engine/motion';
import type { Environment } from '../world/env';
import type { Terrain } from '../world/terrain';
import { canopy, livery, palette } from './kit';
import { fold } from '../world/course/fold';
import type { Tube } from '../world/obstacles';
import { Avatar } from './avatar';
import { RISE, SAIL } from './sail';
import type { World } from '../world/world';
import type { Runner } from '../game/race';

const { attribute, dot, mix, mrt, normalWorld, positionGeometry, sin, cos, uv, vec3 } = tsl;
const FULL = { from: 90, to: 110 };
const matrix = new THREE.Matrix4();
const scale = new THREE.Vector3();
const offset = new THREE.Vector3();

function arch() {
  const cols = 12;
  const rows = [0, 0.38, 1];
  const p: number[] = [], tex: number[] = [], index: number[] = [];
  for (let i = 0; i <= cols; i++) {
    const u = i * 2 / cols - 1;
    const chord = SAIL.chord * Math.sqrt(1 - u * u * 0.86);
    const a = SAIL.arc * u;
    rows.forEach((c, j) => {
      const profile = 0.8 * (0.2969 * Math.sqrt(c) - 0.126 * c - 0.3516 * c ** 2 + 0.2843 * c ** 3 - 0.1015 * c ** 4);
      const r = SAIL.radius + chord * (c * (1 - c) * 0.12 + profile);
      p.push(Math.sin(a) * r, Math.cos(a) * r + RISE + 1.2, (c - 0.3) * chord + u * u * 0.32);
      tex.push(u, c);
      const k = i * rows.length + j;
      if (i && j) index.push(k - rows.length - 1, k - rows.length, k, k - rows.length - 1, k, k - 1);
    });
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(p, 3));
  g.setAttribute('uv', new THREE.Float32BufferAttribute(tex, 2));
  g.setIndex(index);
  g.computeVertexNormals();
  return g;
}

function lit(env: Environment, terrain: Terrain, colour: N) {
  const m = new THREE.MeshBasicNodeMaterial({ side: THREE.DoubleSide, transparent: true, alphaTest: 0.012 });
  m.forceSinglePass = true;
  const sun = dot(normalWorld, env.sunDir).max(0).mul(0.28).add(0.03);
  m.colorNode = colour.mul(env.ambientHere.mul(1.04).add(env.sunColor.mul(sun).mul(terrain.sunlit(tsl.positionWorld))));
  return m;
}

export class Pack {
  readonly group = new THREE.Group();
  private readonly mesh: THREE.InstancedMesh;
  private readonly look = new THREE.InstancedBufferAttribute(new Float32Array(4), 4);
  private readonly drift = new THREE.InstancedBufferAttribute(new Float32Array(4), 4);
  private readonly folded = new THREE.InstancedBufferAttribute(new Float32Array(4), 4);
  private readonly last = new THREE.Vector3();
  private readonly actor: Avatar;
  private readonly tube?: Tube;
  private fresh = true;
  private warming = true;

  constructor(rider: THREE.Object3D, world: World) {
    const { env, terrain } = world;
    this.actor = new Avatar(clone(rider), 0, env, terrain, new THREE.Color());
    this.tube = world.ground.obstacles.tubes[0];
    const man = new THREE.BoxGeometry(0.4, 1.4, 0.45).translate(0, 0.72, -0.28);
    const g = mergeGeometries([arch(), man])!;
    g.setAttribute('folded', this.folded);
    g.setAttribute('flight', this.look);
    g.setAttribute('drift', this.drift);
    const f = attribute('flight', 'vec4');
    const p = positionGeometry;
    const wing = tsl.step(2, p.y);
    const kit = palette(f.x);
    const m = lit(env, terrain, mix(vec3(0.055), canopy(kit.slot, uv().x, uv().y, kit.bleach), wing));
    const a = f.z.mul(wing);
    const pitch = f.w.mul(wing);
    const y = p.y.sub(1.2);
    const h = p.x.mul(sin(a)).add(y.mul(cos(a)));
    const prev = attribute('drift', 'vec4');
    const delta = vec3(p.x.mul(cos(a)).sub(y.mul(sin(a))), h.mul(cos(pitch)).sub(p.z.mul(sin(pitch))).add(1.2), h.mul(sin(pitch)).add(p.z.mul(cos(pitch)))).sub(p);
    const folded = attribute('folded', 'vec4');
    const wingPos = vec3(delta.x.mul(cos(prev.w)).sub(delta.z.mul(sin(prev.w))), delta.y, delta.x.mul(sin(prev.w)).add(delta.z.mul(cos(prev.w))));
    const shrink = p.add(delta).mul(vec3(0.49, 0.39, 0.32)).mul(folded.w);
    const tuck = vec3(shrink.x.mul(cos(prev.w)).sub(shrink.z.mul(sin(prev.w))), shrink.y, shrink.x.mul(sin(prev.w)).add(shrink.z.mul(cos(prev.w))));
    m.positionNode = tsl.positionLocal.add(wingPos).add(folded.xyz.sub(tuck).mul(wing));
    m.opacityNode = f.y;
    this.mesh = new THREE.InstancedMesh(g, m, 1);
    this.mesh.frustumCulled = false;
    m.mrtNode = mrt({ motion: new Rigid(this.mesh).motion(tsl.positionWorld, tsl.positionLocal.add(prev.xyz)) });
    this.group.add(this.actor.group, this.mesh);
  }

  get near() {
    return this.actor.group.visible ? this.actor : null;
  }

  snap() {
    this.drift.setXYZ(0, 0, 0, 0);
    this.drift.needsUpdate = true;
    if (this.actor.group.visible) this.actor.snap();
  }

  reset() {
    this.warming = false;
    this.fresh = true;
    this.group.visible = false;
    this.actor.wing.shade(0);
  }

  update(rival: Runner | null, eye: THREE.Vector3, dt: number, deployed = 1) {
    dt = Math.min(Math.max(dt, 0), 0.05);
    const { actor, mesh, last } = this;
    this.group.visible = true;
    if (dt === 0 && this.warming) {
      actor.warm();
      actor.group.visible = mesh.visible = true;
      actor.group.position.copy(eye);
      mesh.setMatrixAt(0, matrix.makeTranslation(eye.x, eye.y, eye.z));
      mesh.instanceMatrix.needsUpdate = true;
      return;
    }
    this.warming = false;
    const before = actor.group.visible && !this.fresh;
    actor.group.visible = mesh.visible = false;
    actor.wing.shade(0);
    if (!rival?.seen || rival.fray >= 1) return;
    const { pose, state, bib, fray } = rival;
    const { pos, heading } = pose;
    const distance = this.fresh ? Math.min(Math.abs(rival.ahead), pos.distanceTo(eye)) : pos.distanceTo(eye);
    const full = smoothstep(FULL.to, FULL.from, distance);
    fold(this.tube, pose, scale, offset);
    if (full > 0) {
      actor.group.visible = true;
      actor.wing.cover.value = full;
      actor.fray = fray;
      actor.wing.tube = this.tube;
      if (!before) {
        actor.wear(bib);
        actor.reset(pose, state);
      }
      actor.approach(distance, (eye.x - pos.x) * Math.cos(heading) + (eye.z - pos.z) * Math.sin(heading), dt);
      actor.update(pose, state, dt, deployed);
    }
    if (this.fresh || last.distanceToSquared(pos) > 100) last.copy(pos);
    if (full < 1) this.distant(rival, (1 - full) * (1 - fray));
    last.copy(pos);
    this.fresh = false;
  }

  private distant({ bib, pose: p, state }: Runner, cover: number) {
    const { mesh, last } = this;
    const air = state.mode === 'air' ? 1 : 0;
    mesh.visible = true;
    mesh.setMatrixAt(0, matrix.makeRotationY(-p.heading).setPosition(p.pos));
    this.drift.setXYZW(0, last.x - p.pos.x, last.y - p.pos.y, last.z - p.pos.z, p.heading);
    this.folded.setXYZW(0, offset.x, offset.y, offset.z, (1 - scale.x) / 0.49);
    this.look.setXYZW(0, livery(bib), cover, -p.bank * (0.72 + 0.34 * air) * scale.x, p.climb * air * 0.8);
    mesh.instanceMatrix.needsUpdate = this.look.needsUpdate = this.drift.needsUpdate = this.folded.needsUpdate = true;
  }
}
