import * as THREE from 'three/webgpu';

type Builder = { object: THREE.Object3D };
const observer = (THREE as unknown as { NodeMaterialObserver: { prototype: { containsNode(builder: Builder): boolean } } }).NodeMaterialObserver.prototype;
const { containsNode } = observer;

observer.containsNode = function (builder) {
  return !builder.object.userData.still && containsNode.call(this, builder);
};

export function still<O extends THREE.Object3D>(root: O) {
  root.traverse((o) => {
    o.userData.still = true;
  });
  return root;
}

export function fix<O extends THREE.Object3D>(root: O) {
  root.updateMatrixWorld(true);
  root.matrixWorldAutoUpdate = false;
  still(root).traverse((o) => {
    o.matrixAutoUpdate = o.matrixWorldAutoUpdate = false;
    (o as O & { static: boolean }).static = true;
  });
  return root;
}
