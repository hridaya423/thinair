import * as THREE from 'three/webgpu';
import { bloom } from 'three/addons/tsl/display/BloomNode.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { clamp, smoothstep as smooth } from '../core/math';
import { tsl, type N } from '../core/tsl';
import { develop, grain, portray } from '../engine/film';
import { Dawn, type Place } from './dawn';
import { Glass } from './glass';
import { Range } from './range';
import { Fuzz } from './rime';
import { frame, type Shot, sway } from './shot';
import { type Drift, Snow } from './snow';
import { frosted } from './surface';
import { Weather } from './weather';

const { cos, dot, float, Fn, Loop, mix, mrt, output, pass, positionView, screenCoordinate, screenSize, sin, smoothstep, sqrt, uniform, uv, vec2, vec3, vec4 } = tsl;

const WIPE = { width: 256, height: 128, radius: 11 };
const GRASP = { near: 0.03, far: 0.07, most: 0.012, grow: 0.024 };
const TAPS = 28;
const PROBES = 8;
const BOKEH = { taps: 20, radius: 0.075, level: 3.4 };
const BEND = 0.115;
const ARC = 1.7708;
const FREEZE = 0.12;
const BLUR = { shutter: 1 / 100, taps: 13, most: 0.05 };

interface Parts { shell: THREE.Group; cloth: THREE.Group; ice: THREE.Group; flowers: THREE.Texture; wear: THREE.Texture; drift: Drift; fuzz: Float32Array; range: Uint8Array }

function unshuffled(planes: Uint8Array, stride: number, width: number) {
  const count = planes.length / width;
  const rows = count / stride;
  const out = new Uint8Array(planes.length);
  for (let byte = 0; byte < width; byte++) {
    for (let i = 0; i < count; i++) out[i * width + byte] = planes[byte * count + (i % stride) * rows + Math.floor(i / stride)];
  }
  return out;
}

export async function loadParts(base: string): Promise<Parts> {
  const loader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder);
  const bytes = async (name: string) => {
    const res = await fetch(base + name);
    if (!res.ok) throw new Error(`${name}: ${res.status}`);
    return res;
  };
  const model = async (name: string) => (await loader.parseAsync(await (await bytes(name)).arrayBuffer(), base)).scene;
  const planes = async (name: string) => new Uint8Array(await new Response((await bytes(name)).body!.pipeThrough(new DecompressionStream('deflate'))).arrayBuffer());
  const table = async (name: string, stride: number) => Float32Array.from(new Uint16Array(unshuffled(await planes(name), stride, 2).buffer), THREE.DataUtils.fromHalfFloat);
  const map = async (name: string) => {
    const image = await createImageBitmap(await (await bytes(name)).blob(), { premultiplyAlpha: 'none', colorSpaceConversion: 'none' });
    const t = new THREE.Texture(image);
    t.flipY = false;
    t.anisotropy = 8;
    t.generateMipmaps = true;
    t.minFilter = THREE.LinearMipmapLinearFilter;
    t.needsUpdate = true;
    return t;
  };
  const linked = async (name: string) => {
    const index = new Uint32Array(unshuffled(await planes(name), 1, 4).buffer);
    for (let i = 1; i < index.length; i++) index[i] += index[i - 1];
    return index;
  };
  const [shell, cloth, ice, flowers, wear, body, index, flakes, fuzz, range] = await Promise.all([model('shell.glb'), model('cloth.glb'), model('ice.glb'), map('flowers.webp'), map('wear.avif'), table('snow.body.bin', 20), linked('snow.index.bin'), table('snow.flakes.bin', 28), table('fuzz.bin', 12), planes('range.bin')]);
  return { shell, cloth, ice, flowers, wear, drift: { body, index, flakes }, fuzz, range: unshuffled(range, 4, 1) };
}

export class Portrait {
  private readonly camera = new THREE.PerspectiveCamera(20, 16 / 9, 0.004, 40);
  private readonly dawn = new Dawn();
  readonly glass: Glass;
  private readonly weather: Weather;
  private readonly scene = new THREE.Scene();
  private readonly rig = new THREE.Group();
  private readonly thaw = uniform(0);
  private readonly wind = uniform(new THREE.Vector3());
  private readonly focus = uniform(0.363);
  private readonly tick = uniform(0);
  private readonly fuzz: Fuzz;
  private readonly snow: Snow;
  private readonly range: Range;
  private readonly valley = new THREE.RenderTarget(1, 1, { depthBuffer: false, generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter, anisotropy: 4 });
  private readonly wiped = new Uint8Array(WIPE.width * WIPE.height);
  private readonly wipe: THREE.DataTexture;
  private readonly pipeline: THREE.RenderPipeline;
  private readonly drawn: ReturnType<typeof pass>;
  private readonly size = new THREE.Vector2();
  private readonly last = new THREE.Vector2(-9, -9);
  private readonly ray = new THREE.Ray();
  private readonly turned = new THREE.Matrix4();
  private readonly title: THREE.Object3D[] = [];
  private readonly far = uniform(0);
  private readonly rush = uniform(0);
  private frozen = 0;
  private readonly before = { time: 0, reach: 0 };

  constructor(private readonly renderer: THREE.WebGPURenderer, parts: Parts, rich: boolean) {
    const { scene, rig, dawn } = this;
    this.wipe = new THREE.DataTexture(this.wiped, WIPE.width, WIPE.height, THREE.RedFormat);
    this.wipe.minFilter = this.wipe.magFilter = THREE.LinearFilter;
    this.wipe.needsUpdate = true;
    this.range = new Range(parts.range, dawn, rich ? 1024 : 512, rich ? 1 : 2);
    const surround = dawn.seen(this.range.cube.texture);
    this.glass = new Glass(dawn, parts.flowers, parts.wear, this.wipe, this.valley.texture);
    this.weather = new Weather(dawn, rich ? 420 : 260);
    const share = rich ? 1 : 0.6;
    for (const part of [parts.shell, parts.cloth, parts.ice]) {
      part.updateMatrixWorld(true);
      part.traverse((o) => {
        const mesh = o as THREE.Mesh;
        if (!mesh.isMesh) return;
        const { name } = mesh;
        if (/^powder/.test(name)) {
          mesh.visible = false;
          return;
        }
        mesh.material = this.dress(mesh);
        if (/^letter/.test(name)) this.title.push(mesh);
        mesh.castShadow = !/glass|letter|drop|icicle/.test(name);
        mesh.receiveShadow = true;
        mesh.frustumCulled = false;
      });
    }
    this.fuzz = new Fuzz(parts.fuzz, dawn, this.wind, share);
    this.snow = new Snow(parts.drift, dawn, this.thaw, share);
    rig.add(parts.shell, parts.cloth, parts.ice, this.snow.group, this.fuzz.mesh);
    scene.add(rig, dawn.sun, dawn.sun.target, this.weather.group);
    Object.assign(scene, { environmentNode: surround });

    const drawn = this.drawn = pass(scene, this.camera, { type: THREE.HalfFloatType, samples: 4 });
    const targets = mrt({ output, near: vec4(positionView.z.negate().reciprocal(), 0, 0, 1) });
    targets.setBlendMode('near', new THREE.BlendMode(THREE.MaterialBlending));
    drawn.setMRT(targets);
    const image = drawn.getTextureNode('output');
    const nearness = drawn.getTextureNode('near');
    const behind = tsl.rtt(Fn(() => {
      const p = uv().mul(2).sub(1).mul(vec2(1, -1));
      const { right, up, ahead } = this.rays;
      const dir = tsl.normalize(ahead.add(right.mul(p.x)).add(up.mul(p.y))).toVar();
      const seen = dawn.sky(dir).toVar();
      tsl.If(this.far.greaterThan(0.5), () => {
        const sum = vec3(0).toVar();
        Loop(BOKEH.taps, ({ i }: N) => {
          const a = float(i).mul(2.399963);
          const r = sqrt(float(i).add(0.5).div(BOKEH.taps)).mul(BOKEH.radius);
          sum.addAssign(dawn.sky(tsl.normalize(dir.add(vec3(cos(a).mul(r), sin(a).mul(r), 0))), float(BOKEH.level)));
        });
        seen.assign(sum.div(BOKEH.taps));
      });
      return vec4(seen, 1);
    })(), null, null, { type: THREE.HalfFloatType });
    (behind as N).setResolutionScale(0.25);
    const filled = (at: N) => {
      const c = image.sample(at);
      return c.rgb.add(behind.sample(at).rgb.mul(c.a.clamp(0, 1).oneMinus()));
    };
    const reach = (at: N) => {
      const open = float(1).sub(nearness.sample(at).r.mul(this.focus));
      const front = smoothstep(0, 1, open.negate().sub(GRASP.near).max(0).mul(3));
      const back = open.sub(GRASP.far).max(0).mul(GRASP.grow).min(GRASP.most);
      return back.add(front.mul(GRASP.most));
    };
    const soft = tsl.rtt(Fn(() => {
      const at = uv();
      const own = reach(at).toVar();
      const mine = nearness.sample(at).r.toVar();
      const past = mine.mul(mine.mul(0.012).oneMinus()).toVar();
      const ratio = vec2(screenSize.y.div(screenSize.x), 1);
      const cell = screenCoordinate.xy.floor().mod(4);
      const spin = cell.x.mul(5).add(cell.y.mul(7)).mod(16).add(0.5).div(16).mul(6.283);
      const sum = vec4(filled(at), 1).toVar();
      const disc = own.mul(1.25).add(0.0008).toVar();
      Loop(PROBES, ({ i }: N) => {
        const a = float(i).mul(2.399963).add(spin);
        const r = float(i).add(1).div(PROBES).mul(GRASP.most);
        const theirs = reach(at.add(vec2(cos(a), sin(a)).mul(r).mul(ratio)));
        disc.assign(theirs.greaterThan(r).select(disc.max(theirs), disc));
      });
      disc.assign(disc.min(GRASP.most));
      Loop(TAPS, ({ i }: N) => {
        const a = float(i).mul(2.399963).add(spin);
        const r = sqrt(float(i).add(0.5).div(TAPS)).mul(disc);
        const p = at.add(vec2(cos(a), sin(a)).mul(r).mul(ratio));
        const theirs = reach(p);
        const behind = nearness.sample(p).r.lessThan(past);
        const w = smoothstep(r.sub(0.0012), r.add(0.0004), behind.select(theirs.min(own), theirs));
        sum.addAssign(vec4(filled(p).min(vec3(24)).mul(w), w));
      });
      return vec4(sum.rgb.div(sum.w), smoothstep(0.05, 0.4, sum.w.sub(1).div(TAPS)).mul(smoothstep(0.0009, 0.0024, disc)));
    })(), null, null, { type: THREE.HalfFloatType });
    (soft as N).setResolutionScale(0.5);
    const clean = tsl.rtt(Fn(() => {
      const at = uv();
      const px = vec2(2).div(screenSize);
      const sum = vec4(0).toVar();
      for (const x of [-1, 0, 1]) for (const y of [-1, 0, 1]) sum.addAssign(soft.sample(at.add(px.mul(vec2(x, y)))).mul((2 - Math.abs(x)) * (2 - Math.abs(y)) / 16));
      return vec4(mix(filled(at), sum.rgb, sum.a.max(smoothstep(0.0009, 0.0024, reach(at)))), 1);
    })(), null, null, { type: THREE.HalfFloatType });
    const glow = bloom(clean, 0.34, 0.62, 1.6) as N;
    const graded = Fn(() => {
      const c = uv().sub(0.5);
      const vignette = dot(c.mul(vec2(1.1, 1)), c).mul(1.05).oneMinus();
      const sharp = clean.sample(uv()).rgb.toVar();
      tsl.If(this.rush.abs().greaterThan(0.0004), () => {
        const jitter = tsl.interleavedGradientNoise(screenCoordinate.xy);
        for (let i = 1; i < BLUR.taps; i++) sharp.addAssign(clean.sample(c.mul(float(i).sub(jitter).div(BLUR.taps).sub(0.5).mul(this.rush).add(1)).add(0.5)).rgb);
        sharp.divAssign(BLUR.taps);
      });
      const light = sharp.add(glow.getTextureNode().sample(uv()).rgb);
      const seen = light.mul(vignette).mul(dawn.exposure).toVar();
      return vec4(grain(mix(portray(seen, 0), develop(seen, 0), smoothstep(0.35, 0.8, this.glass.dive)), this.tick), 1);
    })();
    this.pipeline = new THREE.RenderPipeline(renderer, graded);
    this.pipeline.outputColorTransform = false;
  }

  private readonly rays = { right: uniform(new THREE.Vector3()), up: uniform(new THREE.Vector3()), ahead: uniform(new THREE.Vector3()) };

  private dress(mesh: THREE.Mesh): THREE.Material {
    if (/^drop/.test(mesh.name)) return this.glass.water;
    if (mesh.name === 'icicles') return this.glass.icicle;
    const source = mesh.material as THREE.MeshStandardMaterial;
    const { name } = mesh;
    if (name === 'glass' || name === 'glass_lens') return this.glass.material;
    if (/^letter/.test(name)) {
      mesh.renderOrder = 1;
      return this.glass.letters;
    }
    return frosted(source, this.dawn, this.thaw, name);
  }

  async compile() {
    const { renderer, range, drawn } = this;
    await Promise.all([range.compile(renderer), drawn.compileAsync(renderer)]);
  }

  receive(picture: ImageBitmap, tilt: number) {
    this.glass.tilt.value = tilt;
    const { valley, renderer } = this;
    const { width, height } = picture;
    const { device, get } = renderer.backend as unknown as { device: GPUDevice; get(t: THREE.Texture): { texture: GPUTexture } };
    if (valley.width !== width || valley.height !== height) {
      valley.setSize(width, height);
      renderer.initRenderTarget(valley);
    }
    device.queue.copyExternalImageToTexture({ source: picture }, { texture: get.call(renderer.backend, valley.texture).texture }, [width, height]);
    (renderer.backend as unknown as { generateMipmaps(t: THREE.Texture): void }).generateMipmaps(valley.texture);
    picture.close();
  }

  stand(place: Place | null) {
    this.dawn.stand(place);
    this.range.stand(place);
    this.far.value = place?.faces.length ? 1 : 0;
  }

  name(shown: boolean) {
    for (const letter of this.title) letter.visible = shown;
  }

  snowed(value: number) {
    this.snow.amount = value;
  }

  dissolve(step: number) {
    if (this.valley.width > 1) this.glass.live.value = Math.min(1, this.glass.live.value + step);
  }

  touch(x: number, y: number) {
    const { ray, rig, camera } = this;
    ray.origin.setFromMatrixPosition(camera.matrixWorld);
    ray.direction.set(x, y, 0.5).unproject(camera).sub(ray.origin).normalize();
    ray.applyMatrix4(this.turned.copy(rig.matrixWorld).invert());
    const { origin: o, direction: d } = ray;
    const a = d.x * d.x + d.z * d.z;
    const b = o.x * d.x + (o.z + BEND) * d.z;
    const root = b * b - a * (o.x * o.x + (o.z + BEND) ** 2 - BEND * BEND);
    if (root < 0) return;
    const t = (-b - Math.sqrt(root)) / a;
    const at = Math.asin(clamp((o.x + d.x * t) / BEND, -1, 1)) / ARC + 0.5;
    const down = (0.044 - (o.y + d.y * t)) / 0.089;
    if (Math.hypot(at - this.last.x, (down - this.last.y) / 2) > 0.002) this.rub(at, down);
    this.last.set(at, down);
  }

  private rub(x: number, y: number) {
    const { width, height, radius } = WIPE;
    const cx = x * width;
    const cy = y * height;
    for (let j = Math.max(0, Math.floor(cy - radius)); j <= Math.min(height - 1, cy + radius); j++) {
      for (let i = Math.max(0, Math.floor(cx - radius)); i <= Math.min(width - 1, cx + radius); i++) {
        const d = Math.hypot(i - cx, j - cy) / radius;
        if (d < 1) this.wiped[j * width + i] = Math.min(255, this.wiped[j * width + i] + 70 * (1 - d * d));
      }
    }
    this.wipe.needsUpdate = true;
  }

  private freeze(t: number) {
    if (t - this.frozen < FREEZE) return;
    this.frozen = t;
    const { wiped } = this;
    let left = 0;
    for (let i = 0; i < wiped.length; i++) if (wiped[i]) left += wiped[i] -= Math.min(2, wiped[i]);
    if (left) this.wipe.needsUpdate = true;
  }

  render(shot: Shot, day: number, thaw: number) {
    const { renderer, camera, rig, dawn, glass, rays } = this;
    renderer.getDrawingBufferSize(this.size);
    camera.aspect = this.size.x / this.size.y;
    const t = shot.time;
    const reach = this.focus.value = frame(camera, shot);
    const { before } = this;
    const since = t - before.time;
    const speed = since > 0 && since < 0.2 ? Math.log(before.reach / reach) / since : 0;
    this.rush.value = clamp(speed * BLUR.shutter, -BLUR.most, BLUR.most) * (1 - smooth(0.4, 0.75, shot.dive));
    before.time = t;
    before.reach = reach;
    dawn.set(day);
    this.thaw.value = thaw;
    this.snow.melt(thaw);
    glass.thaw.value = thaw;
    glass.dive.value = shot.dive;
    glass.dim.value = shot.panel;
    glass.aspect.value = camera.aspect;
    this.weather.time.value = t;
    glass.breath.value = this.weather.fog();
    this.tick.value = Math.floor(t * 60) % 64;
    this.freeze(t);
    sway(rig, t);
    const gust = 0.5 + 0.5 * Math.sin(t * 0.8) * Math.sin(t * 0.43 + 1);
    (this.wind.value as THREE.Vector3).set(0.6 + gust + 0.3 * Math.sin(t * 9), 0.15 * Math.sin(t * 7.3), -0.3 * gust);
    const tan = Math.tan((camera.fov * Math.PI) / 360);
    this.fuzz.pixel.value = (2 * tan) / this.size.y;
    const e = camera.matrixWorld.elements;
    (rays.right.value as THREE.Vector3).set(e[0], e[1], e[2]).multiplyScalar(tan * camera.aspect);
    (rays.up.value as THREE.Vector3).set(e[4], e[5], e[6]).multiplyScalar(tan);
    (rays.ahead.value as THREE.Vector3).set(-e[8], -e[9], -e[10]);
    this.range.update(renderer, day);
    this.pipeline.render();
  }
}
