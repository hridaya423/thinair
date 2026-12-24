import * as THREE from 'three/webgpu';

export interface Parcel {
  attributes: [name: string, array: THREE.TypedArray, size: number, normalized: boolean][];
  index: THREE.TypedArray | undefined;
  sphere: [x: number, y: number, z: number, radius: number];
}

export function pack(g: THREE.BufferGeometry): Parcel {
  g.computeBoundingSphere();
  const { center, radius } = g.boundingSphere!;
  return {
    attributes: Object.entries(g.attributes).map(([name, a]) => [name, a.array, a.itemSize, a.normalized]),
    index: g.index?.array,
    sphere: [center.x, center.y, center.z, radius],
  };
}

export function unpack({ attributes, index, sphere: [x, y, z, radius] }: Parcel) {
  const g = new THREE.BufferGeometry();
  for (const [name, array, size, normalized] of attributes) g.setAttribute(name, new THREE.BufferAttribute(array, size, normalized));
  if (index) g.setIndex(new THREE.BufferAttribute(index, 1));
  g.boundingSphere = new THREE.Sphere(new THREE.Vector3(x, y, z), radius);
  return g;
}

export const cargo = (parcels: Parcel[]) => [...new Set(parcels.flatMap(({ attributes, index }) => [...attributes.map(([, array]) => array.buffer), ...(index ? [index.buffer] : [])]))] as ArrayBuffer[];
