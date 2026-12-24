import * as THREE from 'three/webgpu';
import { Rigid, Slid } from '../engine/motion';
import { tsl, type N } from '../core/tsl';
import type { Environment } from '../world/env';
import type { Terrain } from '../world/terrain';
import { canopy, Kit } from './kit';
import { RISE, SAIL, Tips } from './sail';
import type { Tube } from '../world/obstacles';
import { CanopyContact } from '../world/course/fold';
import { parasols } from '../world/parasol';

const {
  abs, attribute, cameraPosition, cameraProjectionMatrix, cameraViewMatrix, clamp, cos, cross, dot, float, floor, Fn, fract, fwidth, length,
  max, mix, modelWorldMatrix, mrt, mx_noise_float, normalize, positionViewDirection, positionGeometry, positionWorld, pow, select, sin, smoothstep, sqrt,
  step, transformNormalToView, uniform, varying, vec2, vec3, vec4, viewportSize,
} = tsl;

export const CELLS = SAIL.cells;
const PER_CELL = 6;
const UPPER = 15;
const LOWER = 11;
const { arc: ARC, radius: RADIUS } = SAIL;
const CLOSE = { gone: 0.2, whole: 0.83 };
export const TIP = new THREE.Vector3(Math.sin(ARC) * RADIUS, Math.cos(ARC) * RADIUS + RISE, 0.44);

export class Wing {
  tube?: Tube;
  readonly contact = new CanopyContact();
  readonly tucked = uniform(new THREE.Vector2());
  readonly group = new THREE.Group();
  readonly offset = new THREE.Vector3();
  readonly kit = new Kit();
  readonly cover = uniform(1);
  readonly fray = uniform(0);
  readonly brakeL = uniform(0);
  readonly brakeR = uniform(0);
  readonly flutter = uniform(0.3);
  readonly level = uniform(0);
  readonly surge = uniform(0);
  readonly load = uniform(1);
  readonly held = [0, 1, 2, 3, 4, 5].map(() => uniform(new THREE.Vector3()));
  readonly motion: Rigid;
  private readonly slid = this.held.map(() => new Slid());
  readonly clock = uniform(0);
  private readonly tips = new Tips();
  private readonly flex = uniform(new THREE.Vector2());

  constructor(private readonly env: Environment, private readonly terrain: Terrain, private readonly dye: THREE.Color | null = null) {
    this.motion = new Rigid(this.group);
    const cloth = new THREE.Mesh(sheet(), this.cloth());
    cloth.frustumCulled = false;
    cloth.receiveShadow = true;
    const lines = this.lines();
    this.group.add(cloth, lines);
  }

  private readonly chord = (u: N) => sqrt(max(float(1).sub(u.mul(u).mul(0.86)), 0.02)).mul(SAIL.chord);

  private readonly shape = Fn(([u, c, side]: N[]) => {
    const t = this.clock;
    const chord = this.chord(u);
    const cell = u.mul(0.5).add(0.5).mul(CELLS);
    const f = fract(cell);
    const bulge = pow(max(sin(f.mul(Math.PI)), 0), 0.8);
    const root = sqrt(max(c, 0.0001));
    const airfoil = root.mul(0.2969).sub(c.mul(0.126)).sub(c.mul(c).mul(0.3516)).add(c.mul(c).mul(c).mul(0.2843)).sub(c.mul(c).mul(c).mul(c).mul(0.1015)).mul(5);
    const camber = c.mul(c.oneMinus()).mul(0.12);
    const fat = airfoil.mul(0.168).mul(bulge.mul(0.224).add(0.853));
    const upper = camber.add(fat);
    const lower = camber.sub(fat.mul(0.5));
    const h = mix(lower, upper, side).mul(chord);

    const brake = select(u.lessThan(0), this.brakeL, this.brakeR);
    const tail = pow(smoothstep(0.55, 1, c), 1.5);
    const reach = smoothstep(0.06, 0.28, abs(u)).mul(smoothstep(1.02, 0.78, abs(u)));
    const pulled = brake.mul(tail).mul(reach).mul(chord).mul(0.4);

    // The leading edge is pressurised. Wrinkles travel downstream to
    // the free trailing edge, where a brake line can pull them taut.
    const gust = sin(u.mul(13).add(c.mul(5)).sub(t.mul(11.3))).add(sin(u.mul(38).sub(t.mul(27)).add(c.mul(12))).mul(0.55));
    const loose = this.flutter.mul(0.014).mul(tail.mul(brake.mul(-0.64).add(1)).add(u.mul(u).mul(0.18)).add(0.025));
    const tip = mix(this.flex.x, this.flex.y, smoothstep(-0.5, 0.5, u)).mul(u.mul(u));
    const a = u.mul(ARC).mul(this.load.sub(1).mul(0.019).add(1));
    // Each second rib carries suspension lines. The greatest spanwise
    // billow is BETWEEN these attachment points, not directly above one.
    const between = cos(cell.mul(Math.PI)).oneMinus().mul(0.5);
    const scallop = between.mul(0.014).mul(this.load.clamp(0.4, 1.6));
    const lip = smoothstep(0.11, 0, c).mul(bulge).mul(chord);
    const r = float(RADIUS).add(h).sub(pulled).add(gust.mul(loose)).add(scallop)
      .sub(tip.mul(c.mul(0.44).add(0.56))).add(lip.mul(side.sub(0.66)).mul(0.045));
    const x = sin(a).mul(r);
    const y = cos(a).mul(r).add(RISE);
    const sweep = u.mul(u).mul(0.32);
    const intake = lip.mul(side.mul(0.047).sub(0.022));
    const z = c.sub(0.3).mul(chord).add(sweep).sub(pulled.mul(0.25)).sub(intake).add(tip.mul(0.83));
    const fold = mix(this.tucked.x, this.tucked.y, smoothstep(-0.22, 0.22, u));
    const curl = fold.mul(smoothstep(0.12, 1, abs(u)));
    return vec3(x.mul(fold.mul(-0.82).add(1)), y.mul(fold.mul(-0.53).add(1)).sub(curl.mul(0.44)), z.mul(fold.mul(-0.5).add(1)).add(curl.mul(0.3)));
  });

  private cloth() {
    const m = new THREE.MeshStandardNodeMaterial({ side: THREE.DoubleSide, metalness: 0 });
    (m as N).envNode = this.env.mirror;
    const g = positionGeometry;
    const p = this.shape(g.x, g.y, g.z);
    const e = 0.007;
    const outward = g.z.mul(2).sub(1);
    const du = this.shape(g.x.add(e), g.y, g.z).sub(this.shape(g.x.sub(e), g.y, g.z));
    const cl = clamp(g.y.sub(e), 0.0005, 1);
    const dc = this.shape(g.x, clamp(g.y.add(e), 0, 1), g.z).sub(this.shape(g.x, cl, g.z));
    m.positionNode = p;
    const normal = varying(normalize(cross(dc, du)).mul(outward));
    const grid = varying(g);
    const u = grid.x;
    const c = grid.y;
    const crinkle = vec3(
      mx_noise_float(vec2(u.mul(130), c.mul(19))).add(mx_noise_float(vec2(u.mul(52).add(c.mul(30)), c.mul(8)))),
      mx_noise_float(vec2(u.mul(96).add(7), c.mul(27))),
      mx_noise_float(vec2(u.mul(160), c.mul(12).add(3))),
    );
    const n = normalize(normalize(normal).add(crinkle.mul(0.077)));
    const eyeNormal = transformNormalToView(n);
    m.normalNode = eyeNormal.mul(dot(eyeNormal, positionViewDirection).greaterThan(0).select(1, -1));
    const top = step(0.5, grid.z);
    const cell = u.mul(0.5).add(0.5).mul(CELLS);
    const f = fract(cell);
    const index = floor(cell);
    let albedo: N = canopy(this.kit.slot, u, c, this.kit.bleach);
    if (this.dye) albedo = mix(albedo, vec3(0.53, 0.59, 0.64), smoothstep(0.14, 0.54, this.fray).mul(0.85));
    const vent = smoothstep(0.026, 0.094, min2(f, f.oneMinus()));
    const mouth = smoothstep(0.018, 0.002, c).mul(vent).mul(smoothstep(0.495, 0.41, abs(grid.z.sub(0.5))));
    albedo = mix(albedo, albedo.mul(0.048).add(0.003), mouth);
    const span = u.mul(RADIUS * ARC);
    const chordwise = c.mul(this.chord(u));
    const thread = (v: N) => {
      const wide = fwidth(v).div(0.016);
      return smoothstep(0.13, 0.02, abs(fract(v.div(0.016)).sub(0.5))).mul(smoothstep(0.6, 0.2, wide));
    };
    const ripstop = max(thread(span), thread(chordwise));
    const reach = min2(f, f.oneMinus()).mul((RADIUS * ARC * 2) / CELLS);
    const stitched = smoothstep(0.011, 0.004, reach);
    const join = (at: number) => smoothstep(0.007, 0.002, abs(chordwise.sub(float(at).mul(this.chord(u)))));
    const panels = max(max(join(0.24), join(0.55)), join(0.82));
    const tab = (row: number) => smoothstep(0.038, 0.014, reach.add(abs(c.sub(row)).mul(this.chord(u)).mul(0.55)));
    const tabs = max(max(tab(0.09), tab(0.32)), max(tab(0.6), tab(0.975))).mul(top.oneMinus());
    const piping = smoothstep(0.012, 0.006, c.oneMinus().mul(this.chord(u)));
    const seams = max(stitched.mul(0.26), panels.mul(0.18));
    const rib = smoothstep(0.06, 0.002, reach).mul(smoothstep(0.02, 0.21, c)).mul(smoothstep(1, 0.68, c));
    const pucker = sin(c.mul(165).add(crinkle.y.mul(4)).add(reach.mul(118))).mul(rib).mul(0.065);
    const weave = mx_noise_float(vec2(span.mul(3.1), chordwise.mul(4.3))).mul(0.085).add(pucker).add(1);
    let cloth: N = albedo.mul(seams.oneMinus()).mul(ripstop.mul(0.09).add(0.975)).mul(weave).mul(rib.mul(-0.14).add(1));
    cloth = mix(cloth, this.kit.trim, piping.mul(top.oneMinus()).mul(0.85));
    cloth = cloth.mul(tabs.mul(-0.4).add(1));
    m.colorNode = vec4(cloth, 1);
    m.roughnessNode = float(0.61).add(seams.mul(0.8)).sub(ripstop.mul(0.05));

    const world = positionWorld;
    const nw = normalize(modelWorldMatrix.mul(vec4(n, 0)).xyz);
    const view = normalize(cameraPosition.sub(world));
    const facing = nw.mul(dot(nw, view).greaterThan(0).select(1, -1));
    const behind = max(dot(facing, this.env.sunDir).negate(), 0);
    const localSun = normalize(tsl.modelWorldMatrixInverse.mul(vec4(this.env.sunDir, 0)).xyz);
    const across = localSun.x.mul(cos(u.mul(ARC))).sub(localSun.y.mul(sin(u.mul(ARC))));
    const thickness = smoothstep(0, 0.18, c).mul(smoothstep(1, 0.3, c));
    const wall = abs(fract(cell.add(across.mul(0.59).mul(thickness)).add(0.5)).sub(0.5));
    const ribs = smoothstep(0.2, 0.025, wall).mul(thickness);
    const spreader = abs(abs(fract(cell.mul(0.5)).sub(0.5)).sub(abs(c.sub(0.32)).mul(1.42)));
    const tape = smoothstep(0.046, 0.012, spreader).mul(smoothstep(0.71, 0.57, c));
    const inner = max(tape.mul(0.35), ribs.mul(0.49)).mul(top.oneMinus());
    const shade = max(max(stitched.mul(0.7), panels.mul(0.47)), max(inner, tabs.mul(0.84))).oneMinus().mul(ripstop.mul(0.14).add(0.96)).mul(rib.mul(-0.46).add(1));
    const lobe = max(dot(view.negate(), this.env.sunDir), 0).pow(5).mul(1.4).add(1);
    const transmission = cloth.mul(0.79).add(sqrt(cloth.max(0)).mul(0.21));
    const through = this.env.sunColor.mul(transmission).mul(vec3(1.0, 0.92, 0.81)).mul(behind).mul(0.47).mul(smoothstep(0.48, 0.08, this.fray)).mul(lobe).mul(shade).mul(this.terrain.sunlit(world)).mul(mouth.oneMinus());

    const mid = (CELLS - 1) / 2;
    const away = abs(index.sub(mid)).div(mid + 0.5);
    const fill = smoothstep(0.05, -0.05, away.sub(this.level.mul(1.12).sub(0.06)));
    const body = pow(max(sin(f.mul(Math.PI)), 0), 0.55);
    const volume = smoothstep(0, 0.14, c).mul(smoothstep(1.02, 0.25, c)).mul(0.85).add(0.15);
    const flicker = sin(this.clock.mul(9).add(index.mul(2.3))).mul(0.05).add(sin(this.clock.mul(3.1).add(index)).mul(0.05)).add(0.95);
    const heat = mix(vec3(1.0, 0.33, 0.07), vec3(1.0, 0.62, 0.26), body.mul(volume));
    const paper = mix(vec3(1), albedo.mul(1.25), 0.72);
    const lantern = heat.mul(body.mul(volume).mul(1.05).add(0.06)).mul(fill).mul(flicker).mul(paper).mul(mouth.mul(1.6).add(1));
    m.emissiveNode = through.add(lantern.mul(this.surge.mul(3).add(1)).mul(this.env.lamp).mul(1.5));
    m.mrtNode = mrt({ motion: this.motion.motion() });
    if (this.dye) {
      const tear = mx_noise_float(vec2(u.mul(18), c.mul(4))).mul(0.068).add(mx_noise_float(vec2(u.mul(103), c.mul(16))).mul(0.04));
      this.fade(m, c.oneMinus().mul(0.43).add(0.05).add(tear.mul(0.55)));
    }
    return m;
  }

  fade(material: THREE.NodeMaterial, limit: N = float(0.45)) {
    const depth = smoothstep(CLOSE.gone, CLOSE.whole, length(positionWorld.sub(cameraPosition)));
    const edge = smoothstep(-0.058, 0.042, limit.max(0.04).sub(this.fray));
    material.transparent = true;
    material.forceSinglePass = true;
    material.opacityNode = this.cover.mul(depth).mul(edge);
    material.maskShadowNode ??= this.cover.greaterThan(0.5).and(limit.greaterThan(this.fray));
    material.alphaTest = 0.012;
  }

  private lines() {
    const anchors: number[] = [];
    const starts: number[] = [];
    const rows = [0.09, 0.32, 0.6];
    const rib = (i: number) => (1 + 2 * i) * 2 / CELLS;
    const pair = (i: number) => Math.floor(i / 2) * 2 + 0.5;
    for (const side of [-1, 1]) {
      for (const row of rows) {
        for (let i = 0; i < 7; i++) {
          anchors.push(side * rib(i), row, side * rib(Math.min(pair(i), 6)), 0);
          starts.push(i % 2 ? 0.625 : this.dye && (i !== 0 || row !== rows[0]) ? 0.125 : 0);
        }
      }
      for (let i = 0; i < 6; i++) {
        anchors.push(side * rib(i + 1), 0.975, side * rib(pair(i) + 1), 1);
        starts.push(i % 2 ? 0.625 : i === 0 ? 0 : 0.25);
      }
    }
    const count = anchors.length / 4;
    const segments = this.dye ? 8 : 16;
    const corners: number[] = [];
    const index: number[] = [];
    for (let i = 0; i <= segments; i++) {
      corners.push(i / segments, -1, 0, i / segments, 1, 0);
      if (i < segments) index.push(i * 2, i * 2 + 2, i * 2 + 1, i * 2 + 1, i * 2 + 2, i * 2 + 3);
    }
    const strip = new THREE.InstancedBufferGeometry();
    strip.setAttribute('position', new THREE.Float32BufferAttribute(corners, 3));
    strip.setIndex(index);
    strip.setAttribute('anchor', new THREE.InstancedBufferAttribute(new Float32Array(anchors), 4));
    strip.setAttribute('startAt', new THREE.InstancedBufferAttribute(new Float32Array(starts), 1));
    strip.instanceCount = count;
    const m = new THREE.MeshBasicNodeMaterial({ transparent: true, depthWrite: false, side: THREE.DoubleSide });
    m.forceSinglePass = true;
    const anchor = attribute('anchor', 'vec4');
    const [riserL, riserR, handL, handR, rearL, rearR] = this.held;
    const brake = anchor.w.greaterThan(0.5);
    const rear = anchor.y.greaterThan(0.2);
    const left = anchor.x.lessThan(0);
    const link = select(rear, select(left, rearL, rearR), select(left, riserL, riserR));
    const base = select(brake, select(left, handL, handR), link);
    const top = this.shape(anchor.x, anchor.y, 0);
    const fork = mix(base, this.shape(anchor.z, anchor.y, 0), 0.625);
    const stem = mix(base, this.shape(select(left, -0.46, 0.46), 0.975, 0), 0.25);
    const riser = link.add(vec3(select(left, -0.117, 0.117), 0.48, -0.045));
    const id = anchor.x.mul(91.7).add(anchor.y.mul(37.3));
    const path = (k: N) => {
      const low = k.div(0.625);
      const high = k.sub(0.625).div(0.375);
      const brakePath = mix(mix(base, stem, k.mul(4)), mix(stem, fork, k.sub(0.25).div(0.375)), step(0.25, k));
      const web = this.dye ? mix(mix(link, riser, k.mul(8)), mix(riser, fork, k.sub(0.125).mul(2)), step(0.125, k)) : mix(base, fork, low);
      const straight = mix(select(brake, brakePath, web), mix(fork, top, high), step(0.625, k));
      const bow = sin(mix(low, high, step(0.625, k)).mul(Math.PI));
      const slack = float(1.1).sub(this.load).clamp(0, 1);
      const sag = vec3(0, -1, 0.7).mul(bow).mul(slack.mul(0.09).add(0.014).add(anchor.w.mul(0.05)));
      const phase = id.mul(select(brake, smoothstep(0.25, 0.45, k), 1));
      const hum = sin(k.mul(23).add(this.clock.mul(61)).add(phase)).add(sin(k.mul(41).sub(this.clock.mul(97)).add(phase.mul(2))).mul(0.5));
      return straight.add(sag).add(vec3(hum, hum.mul(0.4), 0).mul(bow).mul(this.flutter.mul(0.0032)));
    };
    const start = attribute('startAt', 'float');
    const progress = max(positionGeometry.x, start);
    const webbing = brake.not().and(start.equal(0)).and(progress.lessThanEqual(0.125));
    const ends = Fn(() => path(progress))();
    const ahead = Fn(() => path(progress.add(0.02)).sub(path(progress.sub(0.02))))();
    const fade = varying(float(0));
    const acrossWorld = varying(vec3(0));
    const spot = varying(vec3(0));
    m.vertexNode = Fn(() => {
      const world = modelWorldMatrix.mul(vec4(ends, 1));
      spot.assign(world.xyz);
      const a = cameraProjectionMatrix.mul(cameraViewMatrix.mul(world));
      const along = modelWorldMatrix.mul(vec4(ahead, 0)).xyz;
      const b = cameraProjectionMatrix.mul(cameraViewMatrix.mul(world.add(vec4(along.mul(0.1), 0))));
      const dir = b.xy.mul(a.w).sub(a.xy.mul(b.w)).mul(viewportSize);
      const side = normalize(vec2(dir.y.negate(), dir.x).add(1e-5));
      const root = float(1).sub(smoothstep(0.02, 0.32, progress));
      let diameter = mix(float(0.00175), float(0.001), smoothstep(0.52, 0.7, progress)).add(root.mul(0.0012));
      if (this.dye) diameter = select(webbing, 0.014, diameter.add(select(brake, 0.001, 0)));
      const px = diameter.div(a.w.max(0.2)).mul(viewportSize.y).mul(cameraProjectionMatrix.element(1).y).mul(0.5);
      const ghostly = this.dye ? smoothstep(CLOSE.gone, CLOSE.whole, a.w).mul(this.cover).mul(smoothstep(0.06, -0.03, this.fray.sub(select(brake, 0.45, anchor.y.oneMinus().mul(0.42).add(0.05))))).mul(smoothstep(44, 14, a.w)) : float(1);
      const split = smoothstep(0.57, 0.88, progress);
      const width = max(px, this.dye ? mix(1.66, 1.22, split) : root.mul(0.45).add(1.45));
      // Keep the trunks readable against sunlit snow when a real cord
      // projects to a fraction of a pixel. The forks taper into the sail.
      const coverage = this.dye
        ? max(px.div(width).mul(0.9), mix(0.54, 0.36, split))
        : clamp(px.div(1.55), root.mul(0.24).add(0.16), 1);
      fade.assign(coverage.mul(ghostly));
      const flat = normalize(cross(along, cameraPosition.sub(world.xyz)));
      const screen = cameraViewMatrix.mul(vec4(flat, 0)).xy;
      acrossWorld.assign(flat.mul(dot(screen, side).sign()));
      return vec4(a.xy.add(side.mul(positionGeometry.y).mul(width).div(viewportSize).mul(a.w)), a.zw);
    })();
    const k = varying(progress);
    const across = varying(positionGeometry.y);
    const lit = Fn(() => {
      const toEye = normalize(cameraPosition.sub(spot));
      const n = acrossWorld.mul(across).add(toEye.mul(sqrt(max(float(1).sub(across.mul(across)), 0))));
      return max(dot(normalize(n), this.env.sunDir), 0).mul(0.3).add(max(dot(toEye.negate(), this.env.sunDir), 0).pow(6).mul(0.25)).mul(this.terrain.sunlit(spot));
    })();
    const white = vec3(0.52, 0.5, 0.46);
    const yellow = this.kit.glove;
    const red = this.kit.trim;
    const row = varying(anchor.y);
    const hand = varying(anchor.w);
    let cord: N = mix(yellow, red, step(0.2, row));
    cord = mix(cord, white, step(0.45, row));
    cord = mix(cord, this.kit.trim, step(0.5, hand));
    if (this.dye) {
      // Dark lower cascades stay legible against backlit snow. The brake
      // lines are dyed all the way down to the two handles.
      cord = mix(vec3(0.026, 0.032, 0.042), cord, mix(0.058, 0.56, hand));
      cord = mix(cord, vec3(0.024, 0.027, 0.03), smoothstep(0.137, 0.106, k).mul(hand.oneMinus()));
    }
    cord = mix(cord, white, smoothstep(0.2, 0.64, k).mul(this.dye ? 0.19 : 0.83));
    const underside = smoothstep(0.38, 0.82, normalize(spot.sub(cameraPosition)).y);
    cord = cord.mul(underside.mul(smoothstep(0.42, 0.85, k)).mul(-0.82).add(1));
    cord = cord.mul(step(0.72, fract(k.mul(520).add(across.mul(0.6)))).mul(-0.3).add(1.07));
    const beat = sin(k.mul(26).sub(this.clock.mul(11))).mul(0.5).add(0.5);
    const ember = vec3(1.0, 0.46, 0.14).mul(pow(this.level, 1.5)).mul(beat.mul(0.75).add(0.35)).mul(this.surge.mul(4).add(1)).mul(this.env.lamp).mul(1.1);
    m.colorNode = cord.mul(this.env.ambientHere.mul(1.1).add(this.env.sunColor.mul(lit))).add(this.dye ? ember.mul(0.07) : ember);
    m.opacityNode = fade;
    if (this.dye) m.alphaTest = 0.014;
    const [slidL, slidR, drawnL, drawnR, aftL, aftR] = this.slid.map(({ by }) => by);
    const moved = select(rear, select(left, aftL, aftR), select(left, slidL, slidR));
    const slid = select(brake, select(left, drawnL, drawnR), moved).mul(progress.oneMinus());
    const world = modelWorldMatrix.mul(vec4(ends, 1)).xyz;
    m.mrtNode = mrt({ motion: this.motion.motion(world, ends.add(slid)) });
    m.fog = false;
    const mesh = new THREE.Mesh(strip, m);
    const sun = tsl.modelWorldMatrixInverse.mul(vec4(this.env.sunDir, 0)).xyz;
    const lateral = normalize(cross(ahead, sun));
    const trunk = anchor.y.lessThan(0.15).and(abs(anchor.x).mul(7.5).floor().mod(2).equal(0));
    const width = select(trunk.or(brake.and(abs(anchor.x).lessThan(0.24))), 0.013, 0);
    m.castShadowPositionNode = ends.add(lateral.mul(positionGeometry.y).mul(width).mul(smoothstep(1, 0.45, progress)));
    m.maskShadowNode = this.cover.greaterThan(0.5).and(this.fray.lessThan(0.4));
    mesh.castShadow = true;
    mesh.frustumCulled = false;
    mesh.renderOrder = 5;
    return mesh;
  }

  track() {
    for (let i = 0; i < this.slid.length; i++) this.slid[i].advance(this.held[i].value);
  }

  reset() {
    this.clock.value = 0;
    this.contact.left = this.contact.right = 0;
    this.tips.reset();
    this.flex.value.set(0, 0);
    this.brakeL.value = this.brakeR.value = 0;
  }

  update(dt: number, pos: THREE.Vector3, heading: number) {
    this.tips.update(dt, pos.x, pos.z, heading, this.env.time.value, this.load.value, this.brakeL.value, this.brakeR.value);
    this.flex.value.set(this.tips.left.value, this.tips.right.value);
    this.clock.value += dt * (0.6 + this.flutter.value * 0.8);
    this.shade();
  }

  shade(cover = this.group.visible ? this.cover.value : 0) {
    const { x, y } = this.tucked.value;
    parasols[this.dye ? 1 : 0].cast(this.group.matrixWorld, (x + y) / 2, this.kit.shell.value, cover * Math.max(0, 1 - this.fray.value * 2.5));
  }
}

const min2 = (a: N, b: N) => tsl.min(a, b);

function sheet() {
  const w = CELLS * PER_CELL + 1;
  const rows = UPPER + LOWER;
  const pos = new Float32Array(w * rows * 3);
  for (let j = 0; j < rows; j++) {
    const up = j < UPPER;
    const k = up ? 1 - j / (UPPER - 1) : (j - UPPER) / (LOWER - 1);
    const c = k * k * 0.75 + k * 0.25;
    for (let i = 0; i < w; i++) pos.set([(i / (w - 1)) * 2 - 1, c, up ? 1 : 0], (j * w + i) * 3);
  }
  const index: number[] = [];
  for (let j = 0; j < rows - 1; j++) {
    for (let i = 0; i < w - 1; i++) {
      const a = j * w + i;
      index.push(a, a + 1, a + w, a + 1, a + w + 1, a + w);
    }
  }
  const g = new THREE.BufferGeometry();
  // Join the upper and lower profile at each tip. Keep these faces on
  // the same animated vertices as the two skins.
  for (const edge of [0, w - 1]) {
    let a = UPPER - 1, b = UPPER;
    while (a > 0 || b < rows - 1) {
      const nextTop = (UPPER - a) / (UPPER - 1);
      const nextBottom = (b - UPPER + 1) / (LOWER - 1);
      index.push(a * w + edge, b * w + edge, (nextTop <= nextBottom ? --a : ++b) * w + edge);
    }
  }
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  g.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(pos.length).fill(0.577), 3));
  g.setIndex(index);
  return g;
}

