import * as THREE from 'three/webgpu';
import { tsl, type N } from '../src/core/tsl';
import type { Game } from '../src/game/game';
import { PROBES, RECORD, rise } from '../src/world/probes';
import type { World } from '../src/world/world';

const { cos, cross, cubeTexture, dot, float, Fn, Loop, min, screenCoordinate, select, sin, sqrt, uniform, vec3, vec4 } = tsl;
const { x0, z0, cell, cols, rows, layers } = PROBES;
const FACE = 32;
const TAPS = 640;
const REACH = 72;
const SOFT = 30;
const TILE = 8;
const WIDE = 260;
const ROW = 600;
const COEFFICIENTS = 3;

interface Column { index: number; x: number; z: number; base: number; weight: number; s: number }

const project = (cube: THREE.CubeRenderTarget, first: N, brightest: N) => Fn(() => {
  const part = screenCoordinate.x.sub(0.5).sub(first).round();
  const sum = vec4(0).toVar();
  Loop(TAPS, ({ i }: N) => {
    const y = float(i).add(0.5).div(TAPS).mul(2).oneMinus();
    const flat = sqrt(y.mul(y).oneMinus());
    const turn = float(i).mul(2.399963);
    const d = vec3(cos(turn).mul(flat), y, sin(turn).mul(flat));
    const seen = min(cubeTexture(cube.texture, d).level(1).rgb, brightest);
    const one = select(part.lessThan(0.5), seen.r, select(part.lessThan(1.5), seen.g, seen.b));
    sum.addAssign(vec4(one, d.mul(one).mul(2)));
  });
  return sum.div(TAPS);
})();

function columns(world: World) {
  const { line } = world.meta;
  const { field } = world.ground;
  const found: Column[] = [];
  for (let j = 0; j < rows; j++) for (let i = 0; i < cols; i++) {
    const x = x0 + (i + 0.5) * cell;
    const z = z0 + (j + 0.5) * cell;
    let best = REACH;
    let s = -1;
    for (let k = 0; k < line.length - 1; k++) {
      const [ax, az, , from] = line[k];
      const [bx, bz, , to] = line[k + 1];
      if (to < 1800 || from > 4600) continue;
      const l2 = (bx - ax) ** 2 + (bz - az) ** 2;
      const t = Math.min(1, Math.max(0, ((x - ax) * (bx - ax) + (z - az) * (bz - az)) / l2));
      const d = Math.hypot(x - ax - (bx - ax) * t, z - az - (bz - az) * t);
      if (d < best) [best, s] = [d, from + (to - from) * t];
    }
    if (s < 0) continue;
    const share = Math.min(1, Math.max(0, (REACH - 2 * cell - best) / SOFT));
    found.push({ index: j * cols + i, x, z, base: field.height(x, z), weight: share * share * (3 - 2 * share), s });
  }
  return found;
}

function tiles(all: Column[]) {
  const groups = new Map<number, Column[]>();
  for (const c of all) {
    const key = Math.floor(Math.floor(c.index / cols) / TILE) * 1000 + Math.floor((c.index % cols) / TILE);
    groups.set(key, [...groups.get(key) ?? [], c]);
  }
  return [...groups.values()].sort((a, b) => a[0].s - b[0].s);
}

export async function bake(game: Game, renderer: THREE.WebGPURenderer, share: number, shares: number) {
  const { world } = game.stage;
  const { scene, env, litter } = world;
  const sow = litter.update.bind(litter) as (x: number, z: number) => void;
  litter.update = (x, z) => sow(x, z);
  renderer.setAnimationLoop(null);
  const { device } = renderer.backend as unknown as { device: GPUDevice };
  const [dressed, heavens] = scene.children.filter((o) => o.renderOrder === 1000);
  heavens.layers.enable(0);
  const kept = new Set<THREE.Object3D>([
    heavens, world.terrain.core, ...world.terrain.rings, world.forest.group, world.village.group, world.props.group, world.lamps.group, world.boulders.group, world.litter.group,
  ]);
  const mountains = scene.children[scene.children.indexOf(world.litter.group) + 1];
  kept.add(mountains);
  dressed.visible = false;
  for (const o of scene.children) if (!(o as THREE.Light).isLight && !kept.has(o)) o.visible = false;
  console.log('light', 'scene', scene.children.map((o) => `${o.type}:${o.name}:${o.visible}:${o.children.length}`).join(' '));

  const cube = new THREE.CubeRenderTarget(FACE, { type: THREE.HalfFloatType, generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter });
  const eye = new THREE.CubeCamera(0.12, 60000, cube);
  eye.coordinateSystem = renderer.coordinateSystem;
  eye.updateCoordinateSystem();
  const faces = eye.children as THREE.PerspectiveCamera[];
  const camera = new THREE.PerspectiveCamera(90, 1, 0.12, 60000);

  const csm = (world as unknown as { csm: N }).csm;
  csm.updateBefore = () => {};
  const [sun, ...rest] = csm.lights as (THREE.Light & { shadow: THREE.DirectionalLightShadow; target: THREE.Object3D })[];
  for (const l of rest) l.shadow.autoUpdate = l.shadow.needsUpdate = false;

  const settle = (group: Column[]) => {
    const at = new THREE.Vector3();
    for (const c of group) at.add(new THREE.Vector3(c.x, c.base, c.z));
    at.divideScalar(group.length);
    env.setProgress(group[Math.floor(group.length / 2)].s);
    camera.position.set(at.x, at.y + 10, at.z);
    camera.updateMatrixWorld();
    world.update(renderer, camera, FACE);
    for (const ring of world.terrain.rings) ring.visible = true;
    csm._cascades.forEach((v: THREE.Vector2, i: number) => v.set(i ? 2 : -1, i ? 2 : 1));
    csm.maxFar = WIDE - 30;
    sun.position.copy(at).addScaledVector(env.sunDir.value, 900);
    sun.target.position.copy(at);
    sun.updateMatrixWorld();
    sun.target.updateMatrixWorld();
    const { shadow } = sun;
    Object.assign(shadow.camera, { left: -WIDE, right: WIDE, top: WIDE, bottom: -WIDE, near: 1, far: 1800 });
    shadow.camera.updateProjectionMatrix();
    shadow.mapSize.set(4096, 4096);
    shadow.bias = -0.2 / 1800;
    shadow.normalBias = 0.12;
    shadow.autoUpdate = false;
    shadow.needsUpdate = true;
  };

  const all = columns(world);
  const every = tiles(all);
  const groups = every.slice(Math.floor((every.length * share) / shares), Math.floor((every.length * (share + 1)) / shares));
  const probes = groups.flatMap((g) => g.length).reduce((a, b) => a + b, 0) * layers;
  const target = new THREE.RenderTarget(ROW * COEFFICIENTS, Math.ceil(probes / ROW), { type: THREE.FloatType, depthBuffer: false });
  const first = uniform(0);
  const brightest = uniform(1);
  const m = new THREE.NodeMaterial();
  m.depthTest = m.depthWrite = false;
  m.fragmentNode = project(cube, first, brightest);
  const quad = new THREE.QuadMesh(m);
  console.log('light', all.length, 'columns', groups.length, 'tiles', probes, 'probes');

  settle(groups[0]);
  eye.position.set(groups[0][0].x, groups[0][0].base + 1.5, groups[0][0].z);
  eye.updateMatrixWorld();
  scene.traverseVisible((o) => { o.userData.culled = o.frustumCulled; o.frustumCulled = false; });
  renderer.setRenderTarget(cube);
  await renderer.compileAsync(scene, faces[0]);
  scene.traverse((o) => { if ('culled' in o.userData) o.frustumCulled = o.userData.culled; });

  const start = performance.now();
  const levels: number[] = [];
  let n = 0;
  for (const [k, group] of groups.entries()) {
    settle(group);
    const up = env.ambientUp.value as THREE.Color;
    const level = up.r * 0.2126 + up.g * 0.7152 + up.b * 0.0722;
    const sunny = env.sunColor.value as THREE.Color;
    brightest.value = (Math.max(sunny.r, sunny.g) + up.b) * 0.6;
    for (const c of group) {
      for (let y = 0; y < layers; y++) {
        eye.position.set(c.x, c.base + rise(y), c.z);
        eye.updateMatrixWorld();
        for (let f = 0; f < 6; f++) {
          cube.texture.mipmapsAutoUpdate = f === 5;
          renderer.setRenderTarget(cube, f);
          renderer.render(scene, faces[f]);
        }
        first.value = (n % ROW) * COEFFICIENTS;
        const row = Math.floor(n / ROW);
        target.viewport.set(first.value, row, COEFFICIENTS, 1);
        target.scissor.set(first.value, row, COEFFICIENTS, 1);
        target.scissorTest = true;
        renderer.autoClear = false;
        renderer.setRenderTarget(target);
        quad.render(renderer);
        renderer.autoClear = true;
        levels.push(level);
        n++;
      }
      await device.queue.onSubmittedWorkDone();
    }
    if (k % 20 === 0) console.log('light', share, k, 'of', groups.length, ((performance.now() - start) / 1000).toFixed(0), 's');
  }
  renderer.setRenderTarget(null);
  const read = await renderer.readRenderTargetPixelsAsync(target, 0, 0, target.width, target.height) as Float32Array;
  return pack(world, groups.flat(), read, target.width, levels);
}

function pack(world: World, all: Column[], read: Float32Array, width: number, levels: number[]) {
  const { field } = world.ground;
  const out = new Uint32Array(all.length * RECORD);
  const floats = new Float32Array(out.buffer);
  const halves = new Uint16Array(out.buffer);
  const half = THREE.DataUtils.toHalfFloat;
  const values = new Map<number, Float32Array | null>();
  all.forEach((c, k) => {
    for (let y = 0; y < layers; y++) {
      const n = k * layers + y;
      const inside = field.roof(c.x, c.z) > c.base + rise(y) - 0.4;
      const from = (Math.floor(n / ROW) * width + (n % ROW) * COEFFICIENTS) * 4;
      values.set(c.index * layers + y, inside ? null : read.slice(from, from + 12).map((v) => (v * Math.PI) / levels[n]));
    }
  });
  let lost = 0;
  for (let round = 0; round < 6; round++) {
    const mended: [number, Float32Array][] = [];
    for (const [key, value] of values) {
      if (value) continue;
      const near = [key - layers, key + layers, key - layers * cols, key + layers * cols, ...(key % layers < layers - 1 ? [key + 1] : [])]
        .map((k) => values.get(k)).filter((v): v is Float32Array => !!v);
      if (near.length) mended.push([key, near[0].map((_, i) => near.reduce((sum, v) => sum + v[i], 0) / near.length)]);
      else if (round === 5) lost++;
    }
    for (const [key, value] of mended) values.set(key, value);
  }
  console.log('light', 'unfilled', lost);
  all.forEach((c, k) => {
    out[k * RECORD] = c.index;
    floats[k * RECORD + 1] = c.base;
    floats[k * RECORD + 2] = c.weight;
    for (let y = 0; y < layers; y++) {
      const value = values.get(c.index * layers + y);
      for (let i = 0; i < 12; i++) halves[(k * RECORD + 3) * 2 + y * 12 + i] = half(value ? value[i] : i % 4 ? 0 : 1);
    }
  });
  return new Uint8Array(out.buffer);
}
