import * as THREE from 'three/webgpu';
import { vec4 } from 'three/tsl';
import { force } from '../../src/world/avalanche/wind';

export async function overdraw(game) {
  const { renderer } = game.stage.post;
  const { camera, course } = game;
  const avalanche = game.hunt.slab;
  const scene = new THREE.Scene();
  const material = new THREE.MeshBasicNodeMaterial({ depthWrite: false, depthTest: false, transparent: true, blending: THREE.AdditiveBlending });
  material.vertexNode = avalanche.bank.material.vertexNode;
  material.colorNode = vec4(1);
  const mesh = new THREE.Mesh(avalanche.bank.geometry, material);
  mesh.frustumCulled = false;
  scene.add(mesh);
  const target = new THREE.RenderTarget(640, 360, { depthBuffer: false, type: THREE.HalfFloatType });
  const previous = renderer.getRenderTarget();
  const eye = camera.clone();
  const rows = {};
  try {
    const { flow } = avalanche;
    avalanche.begin(3507, 0);
    avalanche.update(1, 3467, eye);
    if (flow.age.value !== 0.05) throw new Error('Delta clamp failed');
    for (const t of [0.44, 0.5, 0.65]) {
      avalanche.engulf(t);
      avalanche.update(1 / 60, 4480, eye);
      if (flow.white.value !== 1 || !avalanche.curtain.visible) throw new Error('Incomplete cover');
    }
    avalanche.reset();
    if (avalanche.group.visible || avalanche.air.visible || force.value || flow.white.value || flow.lake.value || flow.age.value) throw new Error('Incomplete reset');
    for (const s of [3650, 3780, 3950, 4080, 4230, 4350, 4495, 4540]) {
      const start = course.at(s);
      const floor = game.stage.world.ground.field;
      eye.position.set(start.x, floor.height(start.x, start.z) + 1.8, start.z);
      const lake = s === 4540;
      for (const direction of lake ? [-1] : [1, -1]) {
        const p = course.at(s + 41 * direction);
        eye.lookAt(p.x, floor.height(p.x, p.z) + (direction > 0 ? 2 : 12), p.z);
        const samples = [];
        for (let i = 0; i < 12; i++) {
          avalanche.begin(3507, 0);
          avalanche.flow.age.value = (s - 3507) / 34 + i * 0.27;
          if (lake) avalanche.engulf(0.2 + i * 0.02);
          avalanche.update(0, s - 39, eye);
          mesh.visible = avalanche.bank.visible;
          renderer.setRenderTarget(target);
          renderer.render(scene, eye);
          const pixels = await renderer.readRenderTargetPixelsAsync(target, 0, 0, 640, 360);
          let count = 0;
          for (let j = 0; j < pixels.length; j += 4) count += THREE.DataUtils.fromHalfFloat(pixels[j]);
          samples.push(count / (640 * 360));
        }
        const mean = samples.reduce((a, b) => a + b) / samples.length;
        rows[s + (direction > 0 ? ' forward' : ' back')] = [mean, Math.max(...samples)].map((v) => +v.toFixed(2));
      }
    }
  } finally {
    renderer.setRenderTarget(previous);
    target.dispose();
    material.dispose();
  }
  return rows;
}
