import * as THREE from 'three/webgpu';
import { clamp } from '../core/math';
import { tsl, type N } from '../core/tsl';
import { crystals } from './crystal';
import type { Dawn } from './dawn';
import { fine } from './noise';

const { attribute, cameraPosition, cross, dot, float, Fn, mix, normalize, positionGeometry, positionWorld, pow, reflect, refract, smoothstep, uniform, varying, vec3, vec4, modelNormalMatrix, normalGeometry, faceDirection } = tsl;

const BODY = 20;
const FLAKE = 28;
const FADE = 0.1;

export interface Drift { body: Float32Array; index: Uint32Array; flakes: Float32Array }

export class Snow {
  readonly group = new THREE.Group();
  amount = 1;
  private readonly gone = uniform(0);
  private readonly beds: { geometry: THREE.InstancedBufferGeometry; mesh: THREE.Mesh; ranks: Float32Array }[] = [];

  constructor({ body, index, flakes }: Drift, private readonly dawn: Dawn, private readonly thaw: N, share: number) {
    const geometry = new THREE.BufferGeometry();
    lay(geometry, new THREE.InterleavedBuffer(body, BODY));
    geometry.setAttribute('position', new THREE.InterleavedBufferAttribute((geometry.getAttribute('a') as THREE.InterleavedBufferAttribute).data, 3, 0));
    geometry.setIndex(new THREE.BufferAttribute(index, 1));
    const mesh = new THREE.Mesh(geometry, this.packed());
    mesh.castShadow = true;
    mesh.frustumCulled = false;
    this.group.add(mesh);

    const material = this.crystal();
    const water = this.bead();
    const kinds: number[][] = [];
    for (let i = 0; i < flakes.length; i += FLAKE) if (((i / FLAKE) * 0.618034) % 1 < share) (kinds[flakes[i + 24]] ??= []).push(i);
    crystals().forEach((shape, kind) => {
      const rows = (kinds[kind] ?? []).sort((x, y) => flakes[y + 6] - flakes[x + 6]);
      if (!rows.length) return;
      const table = new Float32Array(rows.length * FLAKE);
      rows.forEach((at, i) => table.set(flakes.subarray(at, at + FLAKE), i * FLAKE));
      lay(shape, new THREE.InstancedInterleavedBuffer(table, FLAKE));
      const bed = new THREE.Mesh(shape, kind === 15 ? water : material);
      bed.frustumCulled = false;
      this.group.add(bed);
      if (kind === 15) shape.instanceCount = rows.length;
      else this.beds.push({ geometry: shape, mesh: bed, ranks: Float32Array.from(rows, (at) => flakes[at + 6]) });
    });
  }

  melt(thaw: number) {
    const gone = this.gone.value = 1 + FADE * 0.1 - (1 + FADE * 1.1) * this.amount * (1 - 0.32 * clamp(thaw, 0, 1));
    for (const { geometry, mesh, ranks } of this.beds) {
      let low = 0;
      let high = ranks.length;
      while (low < high) {
        const middle = (low + high) >> 1;
        if (ranks[middle] > gone) low = middle + 1;
        else high = middle;
      }
      geometry.instanceCount = low;
      mesh.visible = low > 0;
    }
  }

  private seat() {
    const [a, b] = [attribute('a', 'vec4'), attribute('b', 'vec4')];
    const grown = smoothstep(this.gone, this.gone.add(FADE), b.z).toVar();
    return { at: a.xyz.add(vec3(a.w, b.xy).mul(grown.oneMinus())), grown };
  }

  private light(outer: N) {
    const { dawn } = this;
    const [b, c, d, e] = ['b', 'c', 'd', 'e'].map((name) => varying(attribute(name, 'vec4')));
    const through = (v: N) => {
      const low = c.x.add(c.y.mul(v.y).add(c.z.mul(v.z)).add(c.w.mul(v.x)).mul(1.732));
      const high = d.x.mul(v.x).mul(v.y).add(d.y.mul(v.y).mul(v.z)).add(d.w.mul(v.x).mul(v.z)).mul(3.873).add(d.z.mul(v.z.mul(v.z).mul(3).sub(1)).mul(1.118)).add(e.x.mul(v.x.mul(v.x).sub(v.y.mul(v.y))).mul(1.936));
      return low.add(high.mul(0.85)).clamp(0, 1);
    };
    const sun = through(dawn.toward).toVar();
    const open = c.x.mul(1.9).clamp(0, 1).toVar();
    const wet = smoothstep(this.gone.add(0.3), this.gone.add(0.04), b.z).mul(smoothstep(0.2, 0.7, this.thaw)).mul(smoothstep(3, 0.3, b.w)).toVar();
    const tint = mix(vec3(0.7, 0.83, 0.97), vec3(1), open.sqrt());
    const sky = dawn.ambient(outer).mul(open.mul(0.72).add(0.28)).mul(tint);
    const warm = dawn.sunlight.mul(sun.mul(sun.mul(0.6).add(0.4))).div(Math.PI);
    return { sun, open, wet, sky, warm };
  }

  private packed() {
    const m = new THREE.MeshBasicNodeMaterial({ side: THREE.DoubleSide });
    const { at, grown } = this.seat();
    m.positionNode = at;
    m.maskNode = varying(grown).greaterThan(0.5);
    const outer = normalize(varying(attribute('e', 'vec4').yzw));
    const home = varying(attribute('a', 'vec4').xyz);
    m.colorNode = Fn(() => {
      const { wet, sky, warm } = this.light(outer);
      const face = dot(outer, this.dawn.toward).mul(0.35).add(0.65).max(0).mul(0.42);
      return vec4(sky.mul(vec3(0.86, 0.94, 1)).add(warm.mul(face)).mul(0.8).mul(fine(home.mul(4200)).mul(0.3).add(fine(home.mul(11000)).mul(0.35)).add(0.9)).mul(wet.mul(0.4).oneMinus()), 1);
    })();
    return m;
  }

  private bead() {
    const { dawn } = this;
    const m = new THREE.MeshBasicNodeMaterial({ transparent: true, depthWrite: false });
    const [a, b, e, f] = ['a', 'b', 'e', 'f'].map((name) => attribute(name, 'vec4'));
    const melted = smoothstep(this.gone.add(FADE * 0.5), this.gone.sub(FADE), b.z).mul(smoothstep(0.15, 0.5, this.thaw));
    const spun = (v: N) => e.yzw.mul(v.x).add(cross(f.xyz, e.yzw).mul(v.y)).add(f.xyz.mul(v.z));
    m.positionNode = a.xyz.add(spun(positionGeometry.mul(vec3(1, 1, 0.62))).mul(f.w).mul(melted));
    const dome = varying(modelNormalMatrix.mul(spun(normalGeometry)));
    m.colorNode = Fn(() => {
      const { sun, open } = this.light(normalize(dome));
      const n = normalize(dome).toVar();
      const eye = normalize(cameraPosition.sub(positionWorld)).toVar();
      const fresnel = pow(dot(n, eye).clamp(0, 1).oneMinus(), 4).mul(0.9).add(0.04);
      const mirror = dawn.sky(reflect(eye.negate(), n), float(1)).mul(open.add(0.3)).mul(fresnel);
      const flash = dawn.sunlight.mul(pow(dot(n, normalize(eye.add(dawn.toward))).max(0), 900)).mul(sun).mul(2.2);
      const pooled = dawn.sunlight.mul(pow(dot(n, dawn.toward).negate().add(0.25).max(0), 3)).mul(sun).mul(0.12);
      const alpha = fresnel.add(0.3).min(1);
      return vec4(mirror.add(flash).add(pooled).div(alpha), alpha);
    })();
    m.mrtNode = tsl.mrt({ near: vec4(0) });
    return m;
  }

  private crystal() {
    const { dawn } = this;
    const m = new THREE.MeshBasicNodeMaterial({ side: THREE.DoubleSide, alphaToCoverage: true });
    const [e, f, g] = ['e', 'f', 'g'].map((name) => attribute(name, 'vec4'));
    const { at, grown } = this.seat();
    const x = e.yzw;
    const z = f.xyz;
    const y = cross(z, x);
    const spun = (v: N) => x.mul(v.x).add(y.mul(v.y)).add(z.mul(v.z));
    m.positionNode = at.add(spun(positionGeometry).mul(f.w).mul(grown.mul(0.8).add(0.2)));
    const facet = varying(modelNormalMatrix.mul(spun(normalGeometry)));
    const outer = normalize(varying(g.yzw));
    const rim = varying(attribute('rim', 'float'));
    const shade = Fn(() => {
      const { wet, sky, warm, sun, open } = this.light(outer);
      const grit = vec3(fine(positionGeometry.mul(13)), fine(positionGeometry.yzx.mul(12).add(3)), fine(positionGeometry.zxy.mul(14).add(5)));
      const n = normalize(normalize(facet).mul(faceDirection).add(grit.mul(0.35))).toVar();
      const eye = normalize(cameraPosition.sub(positionWorld)).toVar();
      const facing = dot(n, eye).clamp(0, 1);
      const fresnel = pow(facing.oneMinus(), 5).mul(0.98).add(0.02);
      const lit = dot(n, dawn.toward).toVar();
      const across = lit.abs().mul(0.36).add(lit.max(0).mul(0.3)).add(0.08);
      const rimed = fine(positionGeometry.mul(11)).mul(0.3).add(1);
      const body = sky.mul(dot(n, outer).mul(0.18).add(0.92)).add(warm.mul(across)).mul(mix(0.5, 1.12, rim).mul(rimed));
      const bent = refract(eye.negate(), n, 1 / 1.31);
      const clear = dawn.sky(bent, float(3)).mul(open).add(dawn.sunlight.mul(pow(dot(bent, dawn.toward).max(0), 24)).mul(sun).mul(0.35));
      const mirror = dawn.sky(reflect(eye.negate(), n), float(2)).mul(open).mul(fresnel);
      const half = normalize(eye.add(dawn.toward));
      const flash = dawn.sunlight.mul(pow(dot(n, half).max(0), 420)).mul(sun).mul(1.6);
      const glass = mix(0.34, 0.1, rim);
      return vec4(mix(body.mul(wet.mul(0.42).oneMinus()), clear, glass.add(wet.mul(0.3))).add(mirror).add(flash), mix(0.42, 1.2, rim));
    })();
    m.colorNode = shade;
    return m;
  }
}

function lay(geometry: THREE.BufferGeometry, table: THREE.InterleavedBuffer) {
  for (let i = 0; i < table.stride / 4; i++) geometry.setAttribute('abcdefg'[i], new THREE.InterleavedBufferAttribute(table, 4, i * 4));
}
