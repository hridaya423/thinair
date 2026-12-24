import * as THREE from 'three/webgpu';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { clamp, Spring } from '../core/math';
import { tsl, type N } from '../core/tsl';
import { travelled } from '../engine/motion';
import type { Controls } from '../rider/flight';
import { sewn, steel } from '../rider/webbing';
import type { Environment } from '../world/env';
import { hutLight } from '../world/course/hut';
import type { Terrain } from '../world/terrain';

const { attribute, dot, float, max, min, mix, mrt, normalize, positionGeometry, positionViewDirection, positionWorld, sin, smoothstep, texture, transformNormalToView, uniformArray, vec2, vec3, normalGeometry, cameraPosition } = tsl;

const SPOTS = ['climb', 'ahead', 'wing', 'left', 'right', 'skis'] as const;
export type Spot = typeof SPOTS[number];
export type Signs = { tags: Record<Spot, [key: string, does: string, extra?: string]>; strap: [key: string, does: string][] };

const PAGE = { width: 2048, height: 1452 };
const TALL = { x: 0.15, y: 0.193, px: 512, py: 659 };
const LONG = { x: 0.45, y: 0.11, px: 1536, py: 375 };
const STRAP = { x: 1.02, y: 0.045, px: 2048, py: 90, reach: 3.6, sag: 0.38 };
const CELLS: Record<Spot | 'strap', [x: number, y: number]> = { left: [0, 0], right: [512, 0], climb: [1024, 0], ahead: [1536, 0], wing: [0, 670], skis: [512, 670], strap: [0, 1350] };
const HEM = 0.016;
const ROWS: Record<'climb' | 'ahead' | 'wing', [x: number, y: number]> = { climb: [-0.435, 0.31], ahead: [0, 0.27], wing: [0.435, 0.31] };
const LENS = 0.72;
const SHARE = 0.23;
const HUNG = 0.6;
const TOP = 0.405;
const GIRTH = 0.95;
const DROP = 0.035;
const INWARD = 0.17;
const LOWEST = 0.46;
const LINK = 0.045;
const KNOT = HEM + 0.005 - TALL.y;
const BESIDE = (LONG.x + TALL.x) / 2 + 0.03;
const CLOTH = 0;
const CORD = 1;
const STEEL = 2;
const PARTS = SPOTS.length + 1 + 7;
const LEAD = SPOTS.length + 1;
const RED = vec3(0.4, 0.024, 0.016);
const THREAD = vec3(0.8, 0.78, 0.73);
const PRESSED = 0.12;

type Cell = { x: number; y: number; px: number; py: number };

function part(g: THREE.BufferGeometry, id: number, kind: number, cloth?: (x: number, y: number) => [u: number, v: number, x: number, y: number], half: [number, number] = [1, 1]) {
  const { position } = g.attributes;
  const n = position.count;
  const fill = (size: number, of: (i: number) => number[]) => new THREE.BufferAttribute(new Float32Array(n * size).map((_, i) => of(Math.floor(i / size))[i % size]), size);
  g.setAttribute('part', fill(4, () => [id, kind, half[0], half[1]]));
  g.setAttribute('sewing', fill(4, (i) => cloth?.(position.getX(i), position.getY(i)) ?? [0, 0, 0, 0]));
  g.deleteAttribute('uv');
  return g;
}

function sheet(id: number, name: Spot, { x: w, y: h, px, py }: Cell, eyes: number[]) {
  const g = new THREE.PlaneGeometry(w, h, 28, 20);
  const { position } = g.attributes;
  for (let i = 0; i < position.count; i++) {
    const x = position.getX(i);
    const y = position.getY(i);
    const u = (2 * x) / w;
    const loose = 0.5 - y / h;
    const wave = Math.sin(y * 31 + id * 2.1 + x * 9) * 0.0032 + Math.sin(x * 47 + id * 3.7 + y * 14) * 0.0018;
    const edge = Math.abs(u) > 0.96 || Math.abs(y) > h * 0.485 ? Math.sin(x * 900 + y * 1300 + id) * 0.0005 : 0;
    position.setXYZ(i, x + edge, y - h / 2 + HEM + edge, -u * u * w * 0.06 + (wave + loose * loose * 0.012) * (0.25 + loose));
  }
  g.computeVertexNormals();
  const [cx, cy] = CELLS[name];
  const cloth = part(g, id, CLOTH, (x, y) => [(cx + (x / w + 0.5) * px) / PAGE.width, (cy + ((HEM - y) / h) * py) / PAGE.height, x, y + h / 2 - HEM], [w / 2, h / 2]);
  const rings = eyes.map((x) => part(new THREE.TorusGeometry(0.0062, 0.0021, 10, 28).translate(x, 0, 0.0014 - (2 * x / w) ** 2 * w * 0.06), id, STEEL));
  return [cloth, ...rings];
}

function strap(id: number) {
  const { x: long, y: wide, reach, sag, px, py } = STRAP;
  const g = new THREE.PlaneGeometry(reach, wide, 90, 3);
  const { position } = g.attributes;
  for (let i = 0; i < position.count; i++) {
    const x = position.getX(i);
    position.setZ(i, Math.sin(x * 5.3) * 0.004 - (position.getY(i) / wide) * 0.006);
  }
  g.computeVertexNormals();
  const [cx, cy] = CELLS.strap;
  const cloth = part(g, id, CLOTH, (x, y) => [(cx + 2 + clamp(x / long + 0.5, 0, 1) * (px - 4)) / PAGE.width, (cy + (0.5 - y / wide) * py) / PAGE.height, y, x], [wide / 2, reach]);
  for (let i = 0; i < position.count; i++) position.setY(i, position.getY(i) + sag * ((position.getX(i) / reach) * 2) ** 2);
  return cloth;
}

const SPREAD = LONG.x / 2 - 0.02;

function kit() {
  const tags = SPOTS.flatMap((name, i) => sheet(i, name, name === 'skis' ? LONG : TALL, name === 'skis' ? [-SPREAD, SPREAD] : [0]));
  const cords = Array.from({ length: 7 }, (_, i) => part(new THREE.CylinderGeometry(0.0013, 0.0013, 1, 9, 1, true).translate(0, 0.5, 0), LEAD + i, CORD));
  return mergeGeometries([...tags, strap(SPOTS.length), ...cords])!;
}

const right = new THREE.Vector3();
const up = new THREE.Vector3();
const back = new THREE.Vector3();
const from = new THREE.Vector3();
const to = new THREE.Vector3();
const scale = new THREE.Vector3();
const euler = new THREE.Euler();
const turn = new THREE.Quaternion();
const TILT = [0.13, -0.05, -0.14, 0.16, -0.18, 0.03];
const ABOVE: Partial<Record<Spot, number>> = { left: 0, right: 2, skis: 1 };

export class Tags {
  readonly mesh: THREE.Mesh;
  private readonly page = document.createElement('canvas');
  private readonly pen = this.page.getContext('2d', { willReadFrequently: true })!;
  private readonly picture = new THREE.CanvasTexture(this.page);
  private readonly now = Array.from({ length: PARTS }, () => new THREE.Matrix4());
  private readonly last = Array.from({ length: PARTS }, () => new THREE.Matrix4());
  private readonly sway = SPOTS.map(() => new Spring(46, 3.2));
  private readonly nod = SPOTS.map(() => new Spring(52, 4.4));
  private readonly pull = SPOTS.map(() => new Spring(210, 17));
  private readonly pressed = SPOTS.map(() => false);
  private readonly before = new THREE.Vector3();
  private lean = 0;
  private clock = 0;
  private fresh = true;
  private chained = false;
  private burst = 0;

  constructor(env: Environment, terrain: Terrain) {
    this.page.width = PAGE.width;
    this.page.height = PAGE.height;
    this.picture.flipY = false;
    this.picture.anisotropy = 8;
    this.mesh = new THREE.Mesh(kit(), this.material(env, terrain));
    this.mesh.frustumCulled = false;
    this.mesh.castShadow = this.mesh.receiveShadow = true;
    this.mesh.visible = false;
  }

  private material(env: Environment, terrain: Terrain) {
    const m = new THREE.MeshStandardNodeMaterial({ side: THREE.DoubleSide }) as N;
    const kind = attribute('part', 'vec4');
    const sewing = attribute('sewing', 'vec4');
    const id = kind.x.add(0.5).toInt();
    const pose = uniformArray(this.now).element(id);
    const past = uniformArray(this.last).element(id);
    const at = tsl.vec4(positionGeometry, 1);
    m.positionNode = pose.mul(at).xyz;
    m.mrtNode = mrt({ motion: travelled(tsl.modelWorldMatrix.mul(past.mul(at)).xyz) });

    const cloth = kind.y.lessThan(CORD - 0.5);
    const metal = kind.y.greaterThan(STEEL - 0.5);
    const half = kind.zw;
    const spot = sewing.zw;
    const read = (x: number, y: number) => texture(this.picture, sewing.xy.add(vec2(x / PAGE.width, y / PAGE.height))).r;
    const ink = read(0, 0);
    const rise = vec2(read(-2, 0).sub(read(2, 0)), read(0, 2).sub(read(0, -2)));
    const weave = sewn(spot, RED, half.x);
    const inset = min(half.x.sub(spot.x.abs()), half.y.sub(spot.y.abs()));
    const run = mix(spot.x, spot.y, tsl.step(half.x.sub(spot.x.abs()), half.y.sub(spot.y.abs())));
    const seam = smoothstep(0.0011, 0.0004, inset.sub(0.0052).abs()).mul(smoothstep(-0.2, 0.3, sin(run.mul(Math.PI * 2 / 0.0062))));
    const satin = sin(spot.x.add(spot.y.mul(0.35)).mul(Math.PI * 2 / 0.0016));
    const thread = THREAD.mul(satin.mul(0.07).add(0.95)).mul(weave.albedo.y.div(RED.y).clamp(0.6, 1.15).mul(0.35).add(0.66));
    const sewnOn = max(ink, seam.mul(0.8));
    const braid = sin(positionGeometry.y.mul(260)).mul(sin(tsl.atan(positionGeometry.z, positionGeometry.x).mul(2).add(positionGeometry.y.mul(130)))).mul(0.16).add(0.92);
    const s = steel(positionGeometry);
    const fabric = mix(weave.albedo, thread, sewnOn);
    m.colorNode = metal.select(s.albedo, cloth.select(fabric, vec3(0.055, 0.052, 0.05).mul(braid)));
    m.roughnessNode = metal.select(s.roughness, cloth.select(mix(weave.roughness, 0.5, ink), 0.75));
    m.metalnessNode = metal.select(1, 0);
    const grain = weave.normal.xy.mul(2).sub(1).mul(ink.oneMinus()).mul(0.5).add(rise.mul(0.7)).add(vec2(satin.mul(ink).mul(0.12), 0));
    const local = normalize(normalGeometry.add(cloth.select(vec3(grain, 0), vec3(0))));
    const eye = transformNormalToView(normalize(pose.mul(tsl.vec4(local, 0)).xyz));
    m.normalNode = eye.mul(dot(eye, positionViewDirection).greaterThan(0).select(1, -1));
    const view = normalize(cameraPosition.sub(positionWorld));
    const flat = normalize(tsl.varying(pose.mul(tsl.vec4(normalGeometry, 0)).xyz));
    const behind = max(dot(flat.mul(dot(flat, view).greaterThan(0).select(1, -1)), env.sunDir).negate(), 0);
    const backlight = env.sunColor.mul(behind).mul(0.16).mul(terrain.sunlit(positionWorld));
    m.emissiveNode = cloth.select(fabric.mul(backlight.add(hutLight.mul(1.7))), vec3(0));
    m.envNode = env.mirror;
    m.aoNode = float(1);
    terrain.shade(m);
    return m as THREE.Material;
  }

  write({ tags, strap }: Signs) {
    const { pen } = this;
    pen.fillStyle = '#000';
    pen.fillRect(0, 0, PAGE.width, PAGE.height);
    pen.fillStyle = '#fff';
    pen.textBaseline = 'alphabetic';
    const line = (text: string, x: number, y: number, size: number, room: number, weight = 400, align: CanvasTextAlign = 'center') => {
      pen.textAlign = align;
      pen.font = `${weight} ${size}px "Thin Air"`;
      const wide = pen.measureText(text).width;
      const fit = Math.min(1, room / wide);
      if (fit < 1) pen.font = `${weight} ${size * fit}px "Thin Air"`;
      pen.fillText(text, x, y - size * (1 - fit) * 0.36);
    };
    for (const name of SPOTS) {
      const [x, y] = CELLS[name];
      const [key, does, extra] = tags[name];
      if (name === 'skis') {
        const [first, rest] = does.split(', ');
        line(key, x + 90, y + 262, 220, 560, 700, 'left');
        line(`${first},`, x + 720, y + 180, 104, 700, 400, 'left');
        line(rest, x + 720, y + 290, 104, 700, 400, 'left');
        continue;
      }
      const lift = extra ? 0 : 34;
      line(key, x + 256, y + 372 + lift, 400, 400, 700);
      if (does !== key) line(does, x + 256, y + 482 + lift, 100, 420);
      if (!extra) continue;
      const [when, what] = extra.split(': ');
      line(`${when}:`, x + 256, y + 552, 60, 440);
      line(what, x + 256, y + 614, 60, 440);
    }
    const [x, y] = CELLS.strap;
    const room = strap.map(([key, does]) => {
      pen.font = '700 66px "Thin Air"';
      const wide = pen.measureText(key).width + 20;
      pen.font = '400 66px "Thin Air"';
      return [wide, pen.measureText(does).width];
    });
    const space = (STRAP.px - 160 - room.flat().reduce((a, b) => a + b, 0)) / Math.max(1, strap.length - 1);
    let left = x + 80;
    for (const [i, [key, does]] of strap.entries()) {
      line(key, left, y + 68, 66, 999, 700, 'left');
      line(does, left + room[i][0], y + 68, 66, 999, 400, 'left');
      left += room[i][0] + room[i][1] + space;
    }
    this.picture.needsUpdate = true;
  }

  show(place: THREE.Vector3) {
    this.mesh.position.copy(place);
    this.mesh.updateMatrixWorld(true);
    this.mesh.visible = this.fresh = true;
    this.lean = this.burst = 0;
    for (const spring of [...this.sway, ...this.nod, ...this.pull]) spring.reset();
  }

  hide() {
    this.mesh.visible = false;
  }

  boost() {
    this.burst = 0.45;
    for (const spring of this.nod) spring.velocity += 5;
  }

  step(camera: THREE.PerspectiveCamera, aim: THREE.Quaternion, hands: Record<'left' | 'right', THREE.Vector3>, { steer, pitch, hold }: Controls, lean: number, dt: number) {
    const { now, last, sway, nod, pull, before, mesh: { position: origin } } = this;
    const step = Math.min(dt, 0.02);
    for (let i = 0; i < PARTS; i++) last[i].copy(now[i]);
    this.clock += dt;
    this.burst -= dt;
    const kick = (lean - this.lean) * 5.5;
    this.lean = lean;
    const wind = Math.max(0, pitch);
    const tall = 2 * LENS * Math.tan((camera.fov * Math.PI) / 360);
    const wide = tall * camera.aspect;
    const fit = clamp(camera.aspect / 1.5, 0.55, 1);
    right.set(1, 0, 0).applyQuaternion(aim);
    up.set(0, 1, 0).applyQuaternion(aim);
    back.set(0, 0, 1).applyQuaternion(aim);
    const on = this.pressed;
    on[0] = pitch < -PRESSED;
    on[1] = pitch > PRESSED;
    on[2] = this.burst > 0;
    on[3] = steer < -PRESSED;
    on[4] = steer > PRESSED;
    on[5] = hold;
    const base = (tall * HUNG * fit * SHARE) / TALL.y;
    const eye = before.copy(camera.position).sub(origin);
    if (this.fresh) this.chained = Math.min(this.reach(camera, hands.left, to), this.reach(camera, hands.right, to)) < (SHARE * fit - LOWEST) * tall;

    const beam = now[SPOTS.length];
    beam.makeBasis(right, up, back).scale(scale.setScalar(base * GIRTH));
    beam.setPosition(to.copy(eye).addScaledVector(up, TOP * tall * HUNG).addScaledVector(back, -HUNG));

    for (let i = 0; i < SPOTS.length; i++) {
      const name = SPOTS[i];
      sway[i].velocity += kick * (1 + i * 0.07);
      const ripple = Math.sin(this.clock * (17 + i * 1.7) + i * 2) * wind;
      const swing = sway[i].step(ripple * 0.05, step) + TILT[i] * 0.16;
      const flap = nod[i].step(wind * 0.5 + ripple * 0.09, step);
      const near = pull[i].step(on[i] ? 1 : 0, step);
      let size = base * (1 + near * 0.16);
      const over = this.chained ? ABOVE[name] : undefined;
      if (over !== undefined) {
        from.set(0, KNOT, -0.002).applyMatrix4(now[over]);
        to.copy(from).addScaledVector(up, -LINK * base);
      } else if (name === 'left' || name === 'right') {
        from.copy(hands[name]);
        to.copy(from).sub(camera.position).applyQuaternion(turn.copy(camera.quaternion).invert());
        const depth = clamp(-to.z, 0.34, 0.8);
        size = (tall * depth * fit * SHARE / TALL.y) * (1 + near * 0.16);
        const edge = (wide * depth) / 2 - TALL.x * size * 0.6;
        const side = name === 'left' ? -1 : 1;
        to.x = side * clamp(side * to.x - INWARD, Math.min(BESIDE * size, edge), edge);
        to.y = Math.max(to.y - DROP, (SHARE * fit - LOWEST) * tall * depth);
        to.z = 0.04 - depth;
        to.applyQuaternion(camera.quaternion).add(camera.position).sub(origin);
        from.sub(origin);
      } else if (name === 'skis') {
        to.copy(hands.left).add(hands.right).multiplyScalar(0.5).sub(origin).sub(eye);
        const low = clamp(to.dot(up), -0.12 * tall * HUNG, 0) - 0.21 * tall * HUNG;
        to.copy(eye).addScaledVector(up, low).addScaledVector(back, -HUNG);
      } else {
        const [x, y] = ROWS[name];
        const across = x * tall * HUNG * fit;
        to.copy(eye).addScaledVector(right, across).addScaledVector(up, y * tall * HUNG).addScaledVector(back, -HUNG);
        const drop = STRAP.sag * ((across / (base * GIRTH) / STRAP.reach) * 2) ** 2;
        from.copy(eye).addScaledVector(right, across).addScaledVector(up, TOP * tall * HUNG + (drop - STRAP.y / 2) * base * GIRTH).addScaledVector(back, -HUNG);
      }
      euler.set(flap - 0.04, TILT[i], swing);
      now[i].compose(to, turn.copy(aim).multiply(quaternion.setFromEuler(euler)), scale.setScalar(size));
      if (name === 'skis') {
        for (let k = 0; k < 2; k++) {
          const side = k ? 1 : -1;
          to.set(side * SPREAD, 0, 0.002).applyMatrix4(now[i]);
          if (over === undefined) from.copy(k ? hands.right : hands.left).sub(origin);
          else from.set(side * TALL.x * 0.38, KNOT, -0.002).applyMatrix4(now[over]);
          this.tie(LEAD + 5 + k, to, from, base);
        }
      } else this.tie(LEAD + i, to, from, base);
    }
    if (this.fresh) for (let i = 0; i < PARTS; i++) last[i].copy(now[i]);
    this.fresh = false;
  }

  private reach(camera: THREE.PerspectiveCamera, hand: THREE.Vector3, out: THREE.Vector3) {
    out.copy(hand).sub(camera.position).applyQuaternion(turn.copy(camera.quaternion).invert());
    return (out.y - DROP) / clamp(-out.z, 0.34, 0.8);
  }

  private tie(id: number, a: THREE.Vector3, b: THREE.Vector3, thick: number) {
    along.subVectors(b, a);
    const length = along.length();
    turn.setFromUnitVectors(Y, along.divideScalar(length || 1));
    this.now[id].compose(a, turn, scale.set(thick, length, thick));
  }
}

const quaternion = new THREE.Quaternion();
const along = new THREE.Vector3();
const Y = new THREE.Vector3(0, 1, 0);
