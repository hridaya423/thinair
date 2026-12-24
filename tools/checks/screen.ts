import { readdirSync, readFileSync, statSync } from 'node:fs';
import assert from 'node:assert/strict';
import * as THREE from 'three/webgpu';
import { Cadence, FrameQueue, ScaleGovernor, TIERS } from '../../src/engine/quality';
import { Flight } from '../../src/rider/flight';
import { Heightfield } from '../../src/world/heightfield';
import { reachOf, Scatter, ScatterView } from '../../src/world/scatter';
import { settleSnow } from '../../src/world/villageparts';
import { field, obstacles, check } from './base';

check('moving between scenery batches updates the live bounds and only uploads changed props', () => {
  const place = new Float32Array([0, 2000, 0, 0, 7, 2001, 0, 0, 50, 2040, 0, 0]);
  const extra = new Float32Array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
  const reach = new Float32Array([3, 2, 1]);
  const shape = new THREE.BoxGeometry().translate(2, 0, 0);
  assert.ok(reachOf([shape]) > 2.5);
  const batch = new Scatter({ place, extra, kind: new Uint8Array(3), reach },
    [[shape]], new THREE.MeshBasicMaterial(), [10], [3]);
  const [[mesh]] = batch.meshes;
  const g = mesh.geometry;
  const location = g.getAttribute('place') as THREE.InterleavedBufferAttribute;
  const detail = g.getAttribute('extra') as THREE.InterleavedBufferAttribute;
  assert.equal(location.data, detail.data);
  assert.deepEqual([location.data.stride, location.offset, detail.offset], [8, 0, 4]);
  batch.update(0, 0, 0);
  assert.ok(mesh.visible && mesh.frustumCulled);
  assert.equal(g.instanceCount, 2);
  assert.ok(g.boundingSphere!.containsPoint(new THREE.Vector3(-3, 2000, 0)));
  assert.ok(g.boundingSphere!.containsPoint(new THREE.Vector3(9, 2001, 0)));
  const initial = location.data.version;
  batch.update(1, 0, 0);
  assert.equal(location.data.version, initial);
  extra[1] = 5;
  batch.update(1, 0, 0);
  assert.equal(location.data.version, initial + 1);
  assert.equal(detail.getY(0), 5);
  batch.update(50, 0, 0);
  assert.equal(g.instanceCount, 1);
  assert.equal(location.getX(0), 50);
  assert.deepEqual(g.boundingSphere!.center.toArray(), [50, 2040, 0]);
  assert.equal(g.boundingSphere!.radius, 1);
  batch.update(100, 0, 0);
  assert.ok(!mesh.visible && g.instanceCount === 0);
  batch.expose();
  assert.ok(mesh.visible && !mesh.frustumCulled);
  batch.update(0, 0);
  assert.ok(mesh.visible && mesh.frustumCulled);
  assert.equal(g.instanceCount, 2);
  assert.deepEqual(location.data.updateRanges, [{ start: 0, count: 16 }]);
});

check('a shadow camera looking between buildings skips only the empty gap', () => {
  const camera = new THREE.OrthographicCamera(-3, 3, 3, -3, 0.1, 30);
  const view = new THREE.Frustum().setFromProjectionMatrix(camera.projectionMatrix);
  const place = new Float32Array([-12, 0, -8, 0, 12, 0, -8, 0]);
  const items = { place, extra: new Float32Array(8), kind: new Uint8Array(2), reach: new Float32Array([1, 1]) };
  const batch = new Scatter(items, [[new THREE.BoxGeometry()]], new THREE.MeshBasicMaterial(), [30], [2]);
  const [[mesh]] = batch.meshes;
  batch.update(0, 0, 0);
  assert.ok(view.intersectsObject(mesh));
  assert.ok(!mesh.intersectsFrustum(view));
  place[4] = 3.8;
  batch.update(0, 0, 0);
  assert.ok(mesh.intersectsFrustum(view));
});

check('the ground draw list is reused until the visible batch or its data changes', () => {
  const extra = new Float32Array(8);
  const items = { place: new Float32Array([-2, 0, 0, 1, 2, 0, 0, 1]), extra, kind: new Uint8Array([0, 1]),
    altitude: new Float32Array([100, 100]), reach: new Float32Array([1, 1]) };
  const shape = new THREE.BoxGeometry();
  const batch = new Scatter(items, [[shape], [shape]], new THREE.MeshBasicMaterial(), [10], [2], 0);
  const bundle = batch.group as THREE.BundleGroup;
  assert.ok(bundle.isBundleGroup);
  batch.update(0, 0, 0);
  const first = bundle.version;
  batch.update(1, 0, 0);
  assert.equal(bundle.version, first);
  extra.fill(4);
  batch.update(1, 0, 0);
  assert.equal(bundle.version, first + 1);
  batch.update(30, 0, 0);
  assert.equal(bundle.version, first + 2);
  batch.expose();
  assert.equal(bundle.version, first + 3);
  batch.update(0, 0);
  assert.ok(batch.meshes.every(([mesh]) => mesh.visible && !mesh.frustumCulled));
});

check('village path edges settle into the actual slope without lowering the snow on a roof', () => {
  const field = new Heightfield(Float32Array.from({ length: 64 }, (_, i) => 100 + i % 8 + 2 * Math.floor(i / 8)), 8, 4);
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute([0.75, 160, -0.25, 0.75, 168, -0.25, 0.75, 172, -0.25], 3));
  g.setAttribute('color', new THREE.Float32BufferAttribute([0, 0, 0.8, 0.33, 0, 0, 0.8, 1, 0, 0, 0.6, 0.33], 4));
  settleSnow(g, field);
  const { position, clearance } = g.attributes;
  assert.ok(Math.abs(position.getY(0) - (100 + 4.25 + 2 * 3.25 + 0.15)) < 1e-5);
  assert.ok(Math.abs(clearance.getX(0) - 0.15) < 1e-5);
  assert.deepEqual([position.getY(1), position.getY(2)], [168, 172]);
  assert.deepEqual([g.boundingBox!.min.y, g.boundingBox!.max.y], [position.getY(0), 172]);
});

check('view culling protects offscreen shadows and follows a dive, turn and resize', () => {
  const camera = new THREE.PerspectiveCamera(76, 1.7, 0.1, 2000);
  camera.position.y = 2000;
  const shape = new THREE.BoxGeometry();
  const place = new Float32Array([0, 0.3, -42, 0, 0, 0.7, 42, 0, 90, 0.6, -42, 0]);
  const altitude = new Float32Array([2000, 2000, 2000]);
  const reach = new Float32Array([1, 1, 1]);
  const items = { place, extra: new Float32Array(12), altitude, kind: new Uint8Array(3), reach };
  const pair = new Scatter(items, [[shape, shape]], new THREE.MeshBasicMaterial(), [100, 100], [3, 3], 1, [0, 0]);
  const [[casting, visible]] = pair.meshes;
  visible.geometry.computeBoundingSphere(); // Three sorts the first draw
  const view = new ScatterView();
  const look = () => {
    camera.updateProjectionMatrix();
    camera.updateMatrixWorld();
    view.update(camera);
    pair.update(0, 0, 3, view);
    assert.equal(casting.geometry.instanceCount, 3);
    assert.ok(!visible.frustumCulled);
    return visible.geometry.instanceCount;
  };
  assert.equal(look(), 1);
  assert.equal(visible.geometry.getAttribute('place').getZ(0), -42);
  camera.aspect = 3.5;
  assert.equal(look(), 2);
  camera.rotation.y = Math.PI;
  assert.equal(look(), 1);
  assert.equal(visible.geometry.getAttribute('place').getZ(0), 42);
  camera.rotation.set(-Math.PI / 2, 0, 0.8);
  assert.equal(look(), 0);
  camera.position.y += 200;
  assert.equal(look(), 3);
});

check('the cached frustum admits the screen corners throughout a bank and a batch stride', () => {
  const camera = new THREE.PerspectiveCamera(86, 2.4, 0.1, 2000);
  const view = new ScatterView();
  const edge = new THREE.Vector3();
  for (const pitch of [0, -0.5, -1.4]) {
    for (const axis of ['x', 'y', 'z'] as const) {
      camera.position.set(0, 0, 0);
      camera.rotation.set(pitch, 0.32, 0.28);
      camera.fov = 86;
      camera.updateProjectionMatrix();
      camera.updateMatrixWorld();
      view.update(camera);
      const saved = view.version;
      camera.rotation[axis] += 5.99 * Math.PI / 180;
      camera.position.set(2, 1, -1.9);
      camera.fov += 0.99;
      camera.updateProjectionMatrix();
      camera.updateMatrixWorld();
      view.update(camera);
      assert.equal(view.version, saved);
      for (const x of [-1, 1]) for (const y of [-1, 1]) {
        for (const depth of [0.86, 0.998, 0.99994]) {
          edge.set(x, y, depth).unproject(camera);
          assert.ok(!view.outside(edge.x, edge.y, edge.z, edge.x ** 2 + edge.z ** 2, 3));
        }
      }
    }
  }
});

check('two pictures at the same moment do not break the last glide', () => {
  const f = new Flight(field, obstacles);
  f.reset(-850, -563, -1.4, 18);
  for (const dt of [1 / 60, 0, 1 / 60]) f.coast(dt, -1, 2.4, 0.85);
  for (const v of [f.bank, f.heading, f.speed, f.pos.x, f.pos.y, f.pos.z]) assert.ok(Number.isFinite(v));
});

check('slow graphics leave at most two pictures pending and resume on the first completion', async () => {
  const done: Array<() => void> = [];
  const frames = new FrameQueue({ onSubmittedWorkDone: () => new Promise<void>((resolve) => done.push(resolve)) });
  const paint = () => { if (!frames.full) frames.submitted(); };
  for (let i = 0; i < 120; i++) paint();
  assert.equal(done.length, 2);
  done.shift()!();
  await Promise.resolve();
  assert.equal(frames.full, false);
  paint();
  assert.equal(frames.full, true);
  for (const finish of done) finish();
  await Promise.resolve();
  assert.equal(frames.full, false);
});

check('a fast screen shows each picture for the same time when the graphics card cannot follow', () => {
  const drive = (refresh: number, cost: (i: number) => number) => {
    const cadence = new Cadence();
    const gaps: number[] = [];
    let now = 0;
    let free = 0;
    let last = 0;
    for (let i = 0; i < 1600; i++) {
      now = Math.max(now + refresh, Math.ceil(free / refresh - 1e-6) * refresh);
      if (!cadence.due(now, true)) continue;
      free = Math.max(free, now) + cost(i);
      gaps.push(now - last);
      last = now;
    }
    const end = gaps.slice(-200);
    return { every: cadence.every, spread: Math.max(...end) - Math.min(...end) };
  };
  assert.deepEqual([drive(1000 / 120, () => 6).every, drive(1000 / 60, () => 9).every], [1, 1]);
  const uneven = drive(1000 / 120, (i) => (i % 3 ? 7 : 10));
  assert.equal(uneven.every, 2);
  assert.ok(uneven.spread < 0.01, `spread ${uneven.spread}`);
  assert.equal(drive(1000 / 165, (i) => (i % 3 ? 5 : 8)).every, 2);
});

check('a busy processor does not lower the resolution, a busy graphics card does', () => {
  const drive = (delta: number) => {
    const governor = new ScaleGovernor(TIERS.ultra);
    for (let i = 0; i < 40; i++) {
      if (governor.doubts) governor.learn({ delta });
      governor.sample(30);
    }
    return governor.scale;
  };
  assert.equal(drive(5), TIERS.ultra.maxScale);
  assert.ok(drive(25) < TIERS.ultra.maxScale);
  const weak = new ScaleGovernor(TIERS.medium);
  for (let i = 0; i < 400; i++) {
    if (weak.doubts) weak.learn({ delta: 40 });
    weak.sample(40);
  }
  assert.equal(weak.room.pixels, TIERS.medium.relief!.pixels);
  assert.equal(weak.scale, TIERS.medium.relief!.minScale);
});

check('a small window gets full resolution inside the same pixel budget', () => {
  for (const tier of Object.values(TIERS)) {
    const governor = new ScaleGovernor(tier);
    assert.equal(governor.over(tier.pixels), tier.maxScale);
    assert.equal(governor.over(tier.pixels / 9), 1);
    for (const output of [tier.pixels, tier.pixels / 1.5, tier.pixels / 9]) {
      assert.ok(output * governor.over(output) ** 2 <= tier.pixels * tier.maxScale ** 2 * 1.0001);
    }
  }
});

check('a GPU bottleneck can lower the drawing size even in a small window', () => {
  for (const tier of Object.values(TIERS)) {
    const governor = new ScaleGovernor(tier);
    const area = Math.min(tier.pixels / 4, 1280 * 720);
    let scale = governor.over(area);
    assert.equal(scale, 1);
    for (let i = 0; i < 400; i++) {
      if (governor.doubts) governor.learn({ delta: 32 });
      if (!governor.sample(33)) continue;
      const next = governor.over(area);
      assert.ok(next < scale);
      scale = next;
    }
    assert.ok(scale < 1);
    assert.equal(governor.room, tier);
    for (let i = 0; i < 8000; i++) governor.sample(14);
    assert.equal(governor.over(area), 1);
  }
});

check('the loading bar expects the real size of the assets', () => {
  const files = readdirSync('public', { recursive: true, withFileTypes: true }).filter((f) => f.isFile());
  const bytes = files.reduce((sum, f) => sum + statSync(`${f.parentPath}/${f.name}`).size, 0);
  const expected = Number(/BYTES = ([\d.e]+)/.exec(readFileSync('src/main.ts', 'utf8'))![1]);
  assert.ok(Math.abs(bytes / expected - 1) < 0.08, `${bytes} bytes, expected ${expected}`);
});

check('every 2D canvas stays off the graphics card, or the title of a Mac freezes for 4 s', () => {
  for (const name of readdirSync('src', { recursive: true, encoding: 'utf8' }).filter((f) => f.endsWith('.ts'))) {
    for (const [call] of readFileSync(`src/${name}`, 'utf8').matchAll(/getContext\('2d'.*/g)) assert.match(call, /willReadFrequently: true/, name);
  }
});
