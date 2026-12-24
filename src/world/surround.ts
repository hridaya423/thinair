import * as THREE from 'three/webgpu';
import { tsl, type N } from '../core/tsl';

const {
  abs, clamp, cos, cross, cubeTexture, dot, float, floor, Fn, fract, log2, Loop, max, mix, normalize, select, sin, smoothstep, sqrt, texture, uniform, uv, vec2, vec3, vec4,
} = tsl;

export const MIRRORED = 2;

const TILE = 64;
const LOBES = [0.35, 0.6, 0.85, 1];
const TAPS = 32;
const SETTLE = 0.12;
export const JUMP = 40;

interface Seen { getUV(node: N, builder: N): N; getTextureLevel(node: N): N }

class Surroundings extends THREE.Node {
  constructor(private readonly look: (dir: N, roughness: N) => N) {
    super('vec3');
  }

  setup(builder: THREE.NodeBuilder) {
    const { getUV, getTextureLevel } = (builder as unknown as { context: Seen }).context;
    return this.look(getUV(this, builder), getTextureLevel(this));
  }
}

export const surroundings = (look: (dir: N, roughness: N) => N): N => tsl.nodeObject(new Surroundings(look));

const side = (v: N) => vec2(select(v.x.greaterThanEqual(0), 1, -1), select(v.y.greaterThanEqual(0), 1, -1));

const fold = Fn(([dir]: N[]) => {
  const n = dir.div(abs(dir.x).add(abs(dir.y)).add(abs(dir.z)));
  const p = n.xz;
  return select(n.y.greaterThanEqual(0), p, abs(p.yx).oneMinus().mul(side(p))).mul(0.5).add(0.5);
});

const unfold = Fn(([q]: N[]) => {
  const p = q.mul(2).sub(1);
  const y = abs(p.x).add(abs(p.y)).oneMinus();
  const low = p.sub(side(p).mul(max(y.negate(), 0)));
  return normalize(vec3(low.x, y, low.y));
});

export class Surround {
  readonly node: N;
  private readonly cube: THREE.CubeRenderTarget;
  private readonly eye: THREE.CubeCamera;
  private readonly atlas = new THREE.RenderTarget(TILE * LOBES.length, TILE, { type: THREE.HalfFloatType, depthBuffer: false });
  private readonly quad: THREE.QuadMesh;
  private readonly turn = uniform(0);
  private readonly settle = uniform(1);
  private face = -1;
  private rests = false;
  private kept: THREE.LightShadow[] = [];

  constructor(size: number, private readonly shadows: () => THREE.LightShadow[]) {
    this.cube = new THREE.CubeRenderTarget(size, { type: THREE.HalfFloatType, generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter });
    this.eye = new THREE.CubeCamera(1, 60000, this.cube);
    this.eye.layers.set(MIRRORED);
    const m = new THREE.NodeMaterial();
    m.transparent = true;
    m.depthTest = m.depthWrite = false;
    m.fragmentNode = vec4(this.gather(size), this.settle);
    this.quad = new THREE.QuadMesh(m);
    this.node = surroundings((dir, roughness) => this.reflect(dir, roughness));
  }

  get seen() { return this.cube; }

  private gather(size: number) {
    return Fn(() => {
      const strip = uv().x.mul(LOBES.length);
      const tile = floor(strip);
      const n = unfold(vec2(fract(strip), uv().y)).toVar();
      const r = select(tile.lessThan(1), LOBES[0], select(tile.lessThan(2), LOBES[1], LOBES[2]));
      const a2 = r.mul(r).mul(r).mul(r);
      const diffuse = tile.greaterThan(LOBES.length - 1.5);
      const t = normalize(cross(select(abs(n.y).lessThan(0.9), vec3(0, 1, 0), vec3(1, 0, 0)), n)).toVar();
      const b = cross(n, t).toVar();
      const texel = (6 * size * size) / (4 * Math.PI);
      const sum = vec4(0).toVar();
      Loop(TAPS, ({ i }: N) => {
        const u = float(i).add(fract(this.turn.mul(0.754877))).div(TAPS);
        const phi = float(i).mul(2.399963).add(this.turn.mul(1.32471));
        const z = select(diffuse, sqrt(u.oneMinus()), sqrt(u.oneMinus().div(u.mul(a2.sub(1)).add(1))));
        const s = sqrt(max(z.mul(z).oneMinus(), 0));
        const h = t.mul(cos(phi).mul(s)).add(b.mul(sin(phi).mul(s))).add(n.mul(z));
        const l = select(diffuse, h, h.mul(z.mul(2)).sub(n));
        const nl = dot(n, l);
        const lobe = z.mul(z).mul(a2.sub(1)).add(1);
        const density = select(diffuse, z.div(Math.PI), a2.div(lobe.mul(lobe).mul(Math.PI * 4)));
        const level = max(log2(float(texel).div(density.max(1e-4).mul(TAPS))).mul(0.5).add(0.5), 0);
        const weight = select(diffuse, 1, max(nl, 0));
        sum.addAssign(vec4(cubeTexture(this.cube.texture, l).level(level).rgb.mul(weight), weight));
      });
      return sum.rgb.div(max(sum.w, 1e-3));
    })();
  }

  private lobe(at: N, tile: number) {
    const inner = clamp(at, 0.5 / TILE, 1 - 0.5 / TILE);
    return (texture(this.atlas.texture, vec2(inner.x.add(tile).div(LOBES.length), inner.y), 0) as N).rgb;
  }

  reflect(dir: N, roughness: N): N {
    return Fn(() => {
      const at = fold(dir);
      const out = cubeTexture(this.cube.texture, dir).level(roughness.mul(11)).rgb.toVar();
      out.assign(mix(out, this.lobe(at, 0), smoothstep(0.2, LOBES[0], roughness)));
      for (let k = 1; k < LOBES.length; k++) out.assign(mix(out, this.lobe(at, k), clamp(roughness.sub(LOBES[k - 1]).div(LOBES[k] - LOBES[k - 1]), 0, 1)));
      return out;
    })();
  }

  async compile(renderer: THREE.WebGPURenderer, scene: THREE.Scene, position: THREE.Vector3, report: (share: number) => void) {
    this.aim(renderer, position);
    const side = this.eye.children[0] as THREE.PerspectiveCamera;
    const culled: THREE.Object3D[] = [];
    scene.traverseVisible((object) => {
      if (!object.frustumCulled || !object.layers.test(side.layers)) return;
      culled.push(object);
      object.frustumCulled = false;
    });
    renderer.setRenderTarget(this.cube);
    try {
      await renderer.compileAsync(scene, side, null, ({ loaded, total }) => report(loaded / total));
    } finally {
      renderer.setRenderTarget(null);
      for (const object of culled) object.frustumCulled = true;
    }
  }

  private aim(renderer: THREE.WebGPURenderer, position: THREE.Vector3) {
    const { eye } = this;
    if (eye.coordinateSystem !== renderer.coordinateSystem) {
      eye.coordinateSystem = renderer.coordinateSystem;
      eye.updateCoordinateSystem();
    }
    const far = eye.position.distanceToSquared(position) > JUMP * JUMP;
    eye.position.copy(position);
    eye.updateMatrixWorld();
    return far;
  }

  update(renderer: THREE.WebGPURenderer, scene: THREE.Scene, position: THREE.Vector3) {
    const { cube, eye } = this;
    const fresh = this.aim(renderer, position) || this.face < 0;
    this.rests = !this.rests && !fresh;
    if (this.rests) return;
    if (!this.kept.length) this.kept = this.shadows();
    for (const s of this.kept) s.autoUpdate = false;
    for (let i = fresh ? 0 : (this.face + 1) % 6; ; i++) {
      this.face = i;
      cube.texture.mipmapsAutoUpdate = i === 5;
      renderer.setRenderTarget(cube, i);
      renderer.render(scene, eye.children[i] as THREE.PerspectiveCamera);
      if (!fresh || i === 5) break;
    }
    for (const s of this.kept) s.autoUpdate = true;
    this.turn.value = (this.turn.value + 1) % 64;
    this.settle.value = fresh ? 1 : SETTLE;
    const { autoClear } = renderer;
    renderer.autoClear = false;
    renderer.setRenderTarget(this.atlas);
    this.quad.render(renderer);
    renderer.setRenderTarget(null);
    renderer.autoClear = autoClear;
  }
}
