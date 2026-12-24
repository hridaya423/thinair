import * as THREE from 'three/webgpu';
import * as BufferGeometryUtils from 'three/addons/utils/BufferGeometryUtils.js';
import { clearShell } from './course/piste';
import { cargo, pack, type Parcel } from './parcel';
import { shadowed, weathered } from './villageparts';

const BLOCK = 640;
const KINDS = ['wall', 'roofsnow', 'caster'] as const;

export interface Shell {
  blocks: [kind: typeof KINDS[number], geometry: Parcel][];
  faces: Float32Array;
}

function repaint({ attributes: { color, normal } }: THREE.BufferGeometry) {
  for (let i = 0; i < color.count; i++) {
    if (Math.abs(normal.getY(i)) >= 0.1) continue;
    const layer = Math.round(color.getZ(i) * 8);
    if (color.getY(i) > 0.89 && layer !== 4) color.setZ(i, 3 / 8);
    else if (layer === 2 && color.getY(i) > 0.65) color.setZ(i, 7 / 8);
  }
}

function upright({ geometry, matrixWorld }: THREE.Mesh, out: number[]) {
  const p = [0, 1, 2].map(() => new THREE.Vector3());
  const n = new THREE.Vector3();
  const side = new THREE.Vector3();
  const { position, color } = geometry.attributes;
  const index = geometry.index!;
  for (let k = 0; k < index.count; k += 3) {
    p.forEach((q, i) => q.fromBufferAttribute(position, index.getX(k + i)).applyMatrix4(matrixWorld));
    n.subVectors(p[1], p[0]).cross(side.subVectors(p[2], p[0]));
    if (n.lengthSq() < 0.02 || Math.abs(n.normalize().y) > 0.2) continue;
    const at = index.getX(k);
    out.push(p[0].x, p[0].y, p[0].z, p[1].x, p[1].y, p[1].z, p[2].x, p[2].y, p[2].z, n.x, n.z, color.getY(at), color.getZ(at));
  }
}

export function buildShell(scene: THREE.Object3D, traced: boolean): Shell {
  const blocks = new Map<string, Record<typeof KINDS[number], THREE.BufferGeometry[]>>();
  const faces: number[] = [];
  scene.traverse((o) => {
    const m = o as THREE.Mesh;
    if (!m.isMesh) return;
    const { name } = m.material as THREE.Material;
    if (traced && name === 'wall') upright(m, faces);
    const g = clearShell(m.geometry.clone().applyMatrix4(m.matrixWorld));
    const solid = new THREE.BufferGeometry().setIndex(g.index);
    solid.setAttribute('position', name === 'roofsnow' ? shadowed(g) : g.attributes.position);
    if (name === 'roofsnow' && g.index) weathered(g);
    if (name === 'wall') repaint(g);
    g.computeBoundingSphere();
    const { x, z } = g.boundingSphere!.center;
    const key = `${Math.floor(x / BLOCK)} ${Math.floor(z / BLOCK)}`;
    const block = blocks.get(key) ?? { wall: [], roofsnow: [], caster: [] };
    blocks.set(key, block);
    block[name === 'roofsnow' ? 'roofsnow' : 'wall'].push(g);
    if (name !== 'roof') block.caster.push(solid);
  });
  return {
    blocks: [...blocks.values()].flatMap((block) => KINDS.filter((kind) => block[kind].length).map((kind): Shell['blocks'][number] => [kind, pack(BufferGeometryUtils.mergeGeometries(block[kind]))])),
    faces: new Float32Array(faces),
  };
}

export const shellCargo = ({ blocks, faces }: Shell) => [...cargo(blocks.map(([, geometry]) => geometry)), faces.buffer as ArrayBuffer];
