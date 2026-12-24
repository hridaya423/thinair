import * as THREE from 'three/webgpu';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import type { Assets } from './world';

const loader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder);

export const loadScene = async (assets: Assets, path: string) => {
  const gltf = await loader.parseAsync(await assets.buffer(path), assets.base);
  await Promise.all((await gltf.parser.getDependencies('texture') as THREE.Texture[]).map((t) => assets.fit(t)));
  gltf.scene.updateMatrixWorld(true);
  return gltf;
};

export async function loadNodes(assets: Assets, path: string) {
  const { scene } = await loadScene(assets, path);
  return new Map(scene.children.map((o) => [o.name, o]));
}

export async function loadModels(assets: Assets, path: string) {
  const { scene } = await loadScene(assets, path);
  const out = new Map<string, THREE.Mesh>();
  scene.traverse((o) => {
    const mesh = o as THREE.Mesh;
    if (mesh.isMesh) out.set(mesh.name, mesh);
  });
  return out;
}
