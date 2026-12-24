import * as THREE from 'three/webgpu';
import { shared, tsl, type N } from '../core/tsl';
import { type Cover, patches, quads } from './patches';

const { abs, attribute, clamp, exp, float, floor, Fn, fract, length, max, mix, normalize, positionGeometry, select, sin, smoothstep, step, texture, varying, vec2, vec3, vec4 } = tsl;

const CAP = 12000;
const GAP = 0.45;
const SPANS = [{ span: 22, ahead: 8, turn: 1 }, { span: 66, ahead: 25, turn: 2 }, { span: 360, ahead: 120, turn: 4 }];
const STALE = 0.03;
const FINE = 0.045;
const WIDE = 1.9;
const DEEP = 0.045;
const AIR = 40 / 60;
const DISTANT = 4;
const CRATER = 0.75;
export const RUT = -1;
export const PAW = -2;
export const TAIL = -3;
const CRUMBS = [[0.071, 1.02, 0.05], [0.034, 0.86, 0.026]];

interface Trail {
  x: number;
  z: number;
  dx: number;
  dz: number;
  air: number;
  open: boolean;
}

const hash = (p: N) => fract(sin(vec3(p.dot(vec2(127.1, 311.7)), p.dot(vec2(269.5, 183.3)), p.dot(vec2(113.5, 271.9)))).mul(43758.5453));

const drift = (p: N) => {
  const i = floor(p);
  const f = fract(p);
  const u = f.mul(f).mul(f.mul(-2).add(3));
  const at = (x: number, y: number) => hash(i.add(vec2(x, y))).x;
  return mix(mix(at(0, 0), at(1, 0), u.x), mix(at(0, 1), at(1, 1), u.x), u.y).sub(0.5);
};

const stamp = (frame: N, size: number, live: boolean) => {
  const ends = attribute('ends', 'vec4');
  const form = attribute('form', 'vec4');
  const along = normalize(ends.zw.sub(ends.xy).add(1e-5));
  const side = vec2(along.y.negate(), along.x);
  const crater = step(1.5, abs(form.z));
  const half = max(form.x.mul(WIDE), frame.z.div(size).mul(2.2));
  const extension = live ? 0.06 : select(form.z.equal(TAIL).and(form.w.greaterThan(0)), float(0), float(0.06));
  const at = mix(ends.xy, ends.zw, positionGeometry.x).add(along.mul(positionGeometry.x.sub(0.5).mul(extension))).add(side.mul(positionGeometry.y.mul(half)));
  const q = at.sub(frame.xy).div(frame.z).mul(2);
  const world = varying(at);
  const uv = varying(vec2(positionGeometry.x, positionGeometry.y));
  const heading = varying(side);
  const forward = varying(along);
  const spec = varying(vec4(half.div(WIDE), form.y.mul(form.x.div(half.div(WIDE))), form.z, form.w));
  const vertex = vec4(q.x, q.y.negate(), 0, 1);

  const sample = Fn(() => {
    const rut = step(-1.5, spec.z).mul(step(spec.z, 1.5));
    const uneven = drift(world.div(2.3).add(5)).mul(0.62).add(drift(world.div(0.41)).mul(0.36)).mul(rut).add(1);
    const width = spec.x.mul(uneven);
    const skipped = live ? float(1) : mix(1, smoothstep(-0.26, 0.05, drift(world.div(3.1).add(11)).add(drift(world.div(0.63)).mul(0.4))), rut);
    const depth = spec.y.mul(DEEP).mul(drift(world.div(1.7)).mul(0.9).add(1)).mul(skipped);
    const ragged = drift(world.div(1.13)).mul(0.22).add(drift(world.div(0.21)).mul(0.1)).add(drift(world.div(0.029)).mul(0.05));
    const skid = spec.z.clamp(0, 1);
    const radial = vec2(uv.x.sub(0.5).mul(2), uv.y);
    const lumps = hash(floor(world.div(0.09))).x.sub(0.5);
    const arch = smoothstep(0.4, 0.09, radial.x.add(0.19).abs());
    const sole = abs(radial.y.add(arch.mul(spec.w).mul(0.13))).mul(arch.mul(0.79).add(WIDE));
    const boot = max(abs(radial.x).mul(1.13), sole).mul(0.73).add(length(vec2(radial.x, sole)).mul(0.27)).add(ragged.mul(0.9));
    const dent = live ? length(radial).mul(WIDE).mul(1.02).add(lumps.mul(skid).mul(0.35)) : boot;
    const r = select(crater.greaterThan(0.5), dent, abs(uv.y).mul(WIDE).div(uneven)).add(ragged.mul(step(frame.z.div(size), FINE)));
    const lean = select(uv.y.greaterThan(0), spec.w, spec.w.negate()).mul(0.6).add(1);
    const groove = (x: N) => smoothstep(0.55, 1.05, x).oneMinus();
    const rim = (x: N) => exp(x.sub(1.3).div(0.24).pow2().negate()).mul(0.4);
    const banked = live ? lean : mix(lean, lean.mul(smoothstep(-0.06, 0.16, ragged.add(radial.x.mul(0.21)))), crater);
    const shape = (x: N) => rim(x).mul(banked).sub(groove(x));
    const slope = shape(r.add(0.03)).sub(shape(r.sub(0.03))).div(0.06).mul(depth).div(width);
    const out = select(crater.greaterThan(0.5), normalize(radial.add(1e-5)).x.mul(forward).add(normalize(radial.add(1e-5)).y.mul(heading)), heading.mul(uv.y.sign()));
    const gradient = out.mul(slope).toVar();
    const height = shape(r).mul(depth).toVar();
    const cover = max(groove(r), rim(r).mul(2)).toVar();
    const print = () => vec4(gradient, height, clamp(cover, 0, 1).mul(smoothstep(0.02, 0.2, spec.y)).mul(skipped));
    if (!live) {
      const clod = step(0.001, spec.w);
      const taper = mix(uv.x.mul(-0.69).add(0.94), 0.64, clod);
      const cross = uv.y.add(ragged.mul(0.42)).div(taper);
      const tail = smoothstep(0, 0.17, uv.x).mul(smoothstep(1, 0.26, uv.x)).mul(smoothstep(1, 0, abs(cross)));
      const lump = length(vec2(radial.x, cross)).add(ragged.mul(1.32));
      const crest = mix(tail, smoothstep(1, 0.15, lump), clod);
      const raised = mix(1, smoothstep(0.075, 0.16, spec.w), clod);
      const bank = depth.mul(crest).mul(raised);
      const tilt = heading.mul(cross).mul(bank).mul(-3.6).div(width.mul(taper));
      const ridgeTilt = forward.mul(radial.x).mul(bank).mul(-6).div(spec.w.max(0.08)).mul(clod);
      const deposit = vec4(tilt.add(ridgeTilt), bank, smoothstep(0, 0.18, crest).mul(raised.mul(0.82).add(0.18)));
      const slide = uv.y.mul(WIDE).add(radial.x.pow2().mul(spec.w).mul(0.42)).add(ragged.mul(1.85));
      const fan = length(vec2(radial.x, slide.mul(uv.x.mul(-0.65).add(1.32))));
      const smear = smoothstep(0.98, 0.51, fan.add(ragged));
      const ridge = exp(slide.mul(spec.w).sub(0.86).div(0.16).pow2().negate()).mul(smoothstep(1, 0.4, abs(radial.x)));
      const score = sin(slide.mul(width).mul(78).add(ragged.mul(5))).mul(0.085).add(ragged);
      const slopeAcross = score.mul(smear).add(ridge.mul(spec.w).mul(0.32));
      const scuff = vec4(heading.mul(slopeAcross), depth.mul(ridge.mul(1.5).sub(smear.mul(0.57))), max(smear, ridge));
      return select(spec.z.lessThan(-3.5), scuff, select(spec.z.lessThan(-2.5), deposit, print()));
    }

    const clumps = drift(world.div(0.31)).add(drift(world.div(0.8))).toVar();
    const wide = step(frame.z.div(size), FINE).mul(step(-0.5, spec.z)).mul(spec.y.min(1.2)).mul(smoothstep(0.98, 1.12, r)).mul(smoothstep(WIDE, 1.2, r));
    for (const [pitch, scarce, tall] of CRUMBS) {
      const cell = world.add(vec2(drift(world.div(pitch * 3.7)), drift(world.div(pitch * 3.7).add(7.3))).mul(pitch * 2.6)).div(pitch);
      const seed = hash(floor(cell).add(pitch * 1000));
      const off = fract(cell).sub(seed.xy.mul(0.6).add(0.2));
      const radius = seed.z.mul(seed.z).mul(0.34).add(0.08);
      const thrown = wide.mul(step(scarce, fract(seed.x.mul(7.7)).add(clumps.mul(0.6))));
      const dome = radius.mul(radius).sub(off.dot(off)).max(0).sqrt();
      height.addAssign(dome.mul(tall).mul(thrown));
      gradient.addAssign(off.negate().div(dome.max(0.06)).mul(thrown).mul(step(0.001, dome)).mul(0.4));
      cover.assign(max(cover, step(0.001, dome).mul(thrown)));
    }

    const phase = world.dot(heading).mul(210).add(hash(floor(world.div(0.4))).x.mul(6));
    const comb = skid.mul(groove(r));
    height.addAssign(sin(phase).mul(0.0035).mul(comb));
    gradient.addAssign(heading.mul(tsl.cos(phase).mul(0.45)).mul(comb));
    return print();
  });

  return { vertex, sample };
};

function segments(points: Float32Array = new Float32Array(CAP * 4), shapes: Float32Array = new Float32Array(CAP * 4)) {
  const g = new THREE.InstancedBufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(new Float32Array([0, -1, 0, 1, -1, 0, 1, 1, 0, 0, 1, 0]), 3));
  g.setIndex([0, 1, 2, 0, 2, 3]);
  const ends = new THREE.InstancedBufferAttribute(points, 4);
  const form = new THREE.InstancedBufferAttribute(shapes, 4);
  g.setAttribute('ends', ends);
  g.setAttribute('form', form);
  g.instanceCount = 0;
  return { g, ends, form };
}

function brush(geometry: THREE.InstancedBufferGeometry, frame: N, size: number, mode: 'paint' | 'add' | 'old') {
  const m = new THREE.NodeMaterial();
  m.transparent = true;
  m.depthTest = m.depthWrite = false;
  m.side = THREE.DoubleSide;
  const { vertex, sample } = stamp(frame, size, mode === 'paint');
  m.vertexNode = vertex;
  if (mode === 'add') {
    Object.assign(m, { blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneFactor });
    m.fragmentNode = Fn(() => {
      const s = sample();
      return vec4(s.xy.mul(s.w).mul(-DISTANT), 0, s.z.negate().max(0).div(DEEP));
    })();
  } else m.fragmentNode = sample();
  const mesh = new THREE.Mesh(geometry, m);
  mesh.frustumCulled = false;
  return mesh;
}

class Window {
  readonly frame = shared(new THREE.Vector3(0, 0, 1));
  readonly scene = new THREE.Scene();
  dirty = true;

  constructor(readonly span: number, readonly ahead: number, readonly turn: number, readonly size: number, readonly layer: number, geometry: THREE.InstancedBufferGeometry) {
    this.frame.value.z = span;
    this.scene.add(brush(geometry, this.frame, size, 'paint'));
  }

  under(geometry: THREE.InstancedBufferGeometry) {
    const mesh = brush(geometry, this.frame, this.size, 'old');
    mesh.renderOrder = -1;
    this.scene.add(mesh);
  }

  uv(xz: N) {
    return xz.sub(this.frame.xy).div(this.span).add(0.5);
  }

  due(x: number, z: number, tick: number) {
    const cell = this.span / this.size;
    const u = Math.round(x / cell) * cell;
    const v = Math.round(z / cell) * cell;
    const frame = this.frame.value;
    const gone = Math.max(Math.abs(frame.x - u), Math.abs(frame.y - v));
    if (gone > 0) this.dirty = true;
    if (!this.dirty || (tick % this.turn !== this.turn >> 1 && gone < this.span * STALE)) return false;
    this.dirty = false;
    frame.set(u, v, this.span);
    return true;
  }
}

export class Tracks {
  prepare?: () => void;
  private readonly live = segments();
  private old: ReturnType<typeof segments> | null = null;
  private readonly windows: Window[];
  private readonly trails = new Map<number, Trail>();
  private readonly camera = new THREE.OrthographicCamera();
  private readonly target: THREE.RenderTarget;
  private readonly clear = new THREE.Color();
  private readonly drawn = new Set<number>();
  private tick = 0;
  private head = 0;
  private from = CAP;
  private to = 0;

  constructor(private readonly size: number, readonly relief: THREE.Texture) {
    this.target = new THREE.RenderTarget(size, size, {
      depth: SPANS.length, type: THREE.HalfFloatType, format: THREE.RGBAFormat, depthBuffer: false, generateMipmaps: true,
      minFilter: THREE.LinearMipmapLinearFilter, magFilter: THREE.LinearFilter, anisotropy: 8,
    });
    this.windows = SPANS.map(({ span, ahead, turn }, i) => new Window(span, ahead, turn, size, i, this.live.g));
  }

  private stir() {
    for (const w of this.windows) w.dirty = true;
  }

  lay(ends: Float32Array, form: Float32Array) {
    this.stir();
    const old = segments(ends, form);
    old.g.instanceCount = ends.length / 4;
    this.old = old;
    if (this.size >= 2048) for (const w of this.windows) w.under(old.g);
  }

  cover(cover: Cover) {
    this.stir();
    const g = quads(cover);
    for (const w of this.windows) w.scene.add(patches(g, this.relief, w.frame));
  }

  scuff(ends: number[], form: number[]) {
    if (this.size < 1536) return;
    this.stir();
    const marks = segments(new Float32Array(ends), new Float32Array(form));
    marks.g.instanceCount = ends.length / 4;
    for (const w of this.windows) if (w.span < 100) w.under(marks.g);
  }

  imprint(renderer: THREE.WebGPURenderer, target: THREE.RenderTarget, span: number) {
    this.prepare?.();
    this.prepare = undefined;
    if (!this.old) return;
    const mark = brush(this.old.g, shared(new THREE.Vector3(0, 0, span)), target.width, 'add');
    const scene = new THREE.Scene().add(mark);
    const auto = renderer.autoClear;
    renderer.autoClear = false;
    renderer.setRenderTarget(target);
    renderer.render(scene, this.camera);
    renderer.setRenderTarget(null);
    renderer.autoClear = auto;
    mark.material.dispose();
    if (this.size < 2048) mark.geometry.dispose();
    this.old = null;
  }

  private read(w: Window, xz: N, lod: N | null, grads: [N, N] | null = null) {
    const p = w.uv(xz);
    const edge = max(abs(p.x.sub(0.5)), abs(p.y.sub(0.5)));
    const layer = texture(this.target.texture, p).depth(w.layer);
    const s = grads ? layer.grad(grads[0].div(w.span), grads[1].div(w.span)) : layer.level(lod);
    return s.mul(smoothstep(0.5, 0.46, edge));
  }

  surface(xz: N, ex: N, ey: N): N {
    const inside = (w: Window) => smoothstep(w.span * 0.5, w.span * 0.42, length(xz.sub(w.frame.xy)));
    const [near, middle, far] = this.windows;
    const wide = mix(this.read(far, xz, null, [ex, ey]), this.read(middle, xz, null, [ex, ey]), inside(middle));
    return mix(wide, this.read(near, xz, null, [ex, ey]), inside(near));
  }

  near(xz: N, pixel: N): N {
    const [near] = this.windows;
    return this.read(near, xz, max(tsl.log2(pixel.div(float(near.span / near.size))), 0));
  }

  bank(xz: N, ex: N, ey: N): N {
    return this.read(this.windows[1], xz, null, [ex, ey]).b;
  }

  press(id: number, x: number, z: number, width: number, depth: number, skid: number) {
    let t = this.trails.get(id);
    if (!t) this.trails.set(id, (t = { x, z, dx: 0, dz: 0, air: 0, open: false }));
    if (!t.open) {
      if (t.air > AIR) this.push(x - CRATER, z, x + CRATER, z, CRATER / WIDE, Math.min(0.7 + t.air * (60 / 160), 1.8), 2, 0);
      Object.assign(t, { x, z, dx: 0, dz: 0, air: 0, open: true });
      return;
    }
    const d = Math.hypot(x - t.x, z - t.z);
    if (d < GAP) return;
    if (d < 7) {
      const dx = (x - t.x) / d;
      const dz = (z - t.z) / d;
      const bend = Math.max(-1, Math.min(1, (t.dx * dz - t.dz * dx) * 14));
      this.push(t.x, t.z, x, z, width * (1 + skid * 2.2), depth, Math.min(skid, 1), bend);
      t.dx = dx;
      t.dz = dz;
    }
    t.x = x;
    t.z = z;
  }

  private push(x0: number, z0: number, x1: number, z1: number, width: number, depth: number, kind: number, bend: number) {
    const i = this.head % CAP;
    const o = i * 4;
    const e = this.live.ends.array;
    const f = this.live.form.array;
    e[o] = x0;
    e[o + 1] = z0;
    e[o + 2] = x1;
    e[o + 3] = z1;
    f[o] = width;
    f[o + 1] = depth;
    f[o + 2] = kind;
    f[o + 3] = bend;
    this.head++;
    this.from = Math.min(this.from, i);
    this.to = Math.max(this.to, i + 1);
    this.live.g.instanceCount = Math.min(this.head, CAP);
  }

  lift(id: number, dt = 0) {
    const t = this.trails.get(id);
    if (!t) return;
    t.open = false;
    // A raised inside ski breaks its groove without storing a second
    // landing for when it settles back onto the snow.
    t.air = dt > 0 ? t.air + dt : 0;
  }

  reset() {
    this.stir();
    this.trails.clear();
    this.head = 0;
    this.live.g.instanceCount = 0;
  }

  update(renderer: THREE.WebGPURenderer, x: number, z: number, dx: number, dz: number) {
    if (this.to > this.from) {
      this.stir();
      for (const a of [this.live.ends, this.live.form]) {
        a.clearUpdateRanges();
        a.addUpdateRange(this.from * 4, (this.to - this.from) * 4);
        a.needsUpdate = true;
      }
      this.from = CAP;
      this.to = 0;
    }
    this.tick++;
    renderer.getClearColor(this.clear);
    const alpha = renderer.getClearAlpha();
    renderer.setClearColor(0x000000, 0);
    const memory = (renderer.backend as N).get(this.target.texture);
    memory.mipmapLayers = this.drawn;
    for (const w of this.windows) {
      if (!w.due(x + dx * w.ahead, z + dz * w.ahead, this.tick)) continue;
      this.drawn.add(w.layer);
      renderer.setRenderTarget(this.target, w.layer);
      renderer.render(w.scene, this.camera);
    }
    renderer.setRenderTarget(null);
    renderer.setClearColor(this.clear, alpha);
  }
}
