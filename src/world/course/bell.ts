import * as THREE from 'three/webgpu';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { clamp } from '../../core/math';
import { tsl } from '../../core/tsl';
import type { Environment } from '../env';
import type { Site } from '../site';

const { mix, positionGeometry, smoothstep, texture, vec3 } = tsl;

export function streetBell(site: Site, group: THREE.Group, env: Environment) {
  const bridge = group.getObjectByName('footbridge');
  if (!bridge) return;
  const pivot = new THREE.Vector3(5.4, 6.12, 1);
  const { x, y, z } = pivot.clone().applyMatrix4(bridge.matrixWorld);
  const radius = 0.81, drop = 2.04;
  site.obstacles.addPost({ x, z, y0: y - drop, height: drop - 0.38, trunk: radius, crown: 0, kind: 'bell' });

  const iron = site.terrain.shade(new THREE.MeshStandardNodeMaterial({ color: 0x47342b, roughness: 0.48, metalness: 0.53 }));
  const oxide = texture(env.noise, positionGeometry.xy.add(positionGeometry.z.mul(0.56)).mul(1.17)).r;
  iron.colorNode = mix(vec3(0.046, 0.052, 0.054), vec3(0.176, 0.069, 0.027), smoothstep(0.48, 0.74, oxide));
  const hardware: THREE.BufferGeometry[] = [];
  for (const side of [-1, 1]) {
    const a = side * 0.72;
    hardware.push(new THREE.BoxGeometry(0.105, 2.9, 0.14).translate(a, 1.38, 0));
    hardware.push(new THREE.BoxGeometry(0.31, 0.44, 0.33).translate(a, 2.72, 0));
    for (const y of [2.61, 2.82]) hardware.push(new THREE.CylinderGeometry(0.043, 0.043, 0.37, 6).rotateX(Math.PI / 2).translate(a, y, 0));
    hardware.push(new THREE.CylinderGeometry(0.17, 0.17, 0.19, 12).rotateZ(Math.PI / 2).translate(a, 0, 0));
    hardware.push(new THREE.BoxGeometry(0.073, 1.64, 0.095).rotateZ(-side * 0.68).translate(side * 1.23, 2.1, 0));
  }
  hardware.push(new THREE.CylinderGeometry(0.078, 0.078, 1.85, 12).rotateZ(Math.PI / 2));
  const yoke = new THREE.Mesh(mergeGeometries(hardware), iron);
  yoke.position.copy(pivot);
  bridge.add(yoke);
  const boards = [];
  for (let i = -3; i <= 3; i++) {
    const h = 4.62 - 0.049 * i * i;
    boards.push(new THREE.BoxGeometry(0.302, h, 0.085).translate(i * 0.31 + 0.31, 2.58 - h / 2, -1.53));
  }
  const lime = new THREE.MeshStandardNodeMaterial({ roughness: 0.88 });
  const worn = texture(env.noise, positionGeometry.xy.mul(tsl.vec2(1.7, 0.19))).r;
  lime.colorNode = vec3(0.89, 0.85, 0.72).mul(worn.mul(0.52).add(0.65));
  const back = new THREE.Mesh(mergeGeometries(boards), site.terrain.shade(lime));
  back.receiveShadow = true;
  yoke.add(back);

  const profile = [
    [0, -0.03], [0.13, -0.03], [0.14, -0.29], [0.25, -0.36], [0.39, -0.4], [0.43, -0.47],
    [0.42, -0.51], [0.44, -0.53], [0.44, -0.56], [0.42, -0.58], [0.435, -0.7], [0.465, -1.06],
    [0.51, -1.34], [0.57, -1.55], [0.6, -1.57], [0.6, -1.6], [0.59, -1.61], [0.63, -1.71],
    [0.72, -1.85], [radius, -1.96], [radius, -2.01], [0.79, -drop], [0.66, -2], [0.55, -1.82],
    [0.45, -1.58], [0.38, -1.24], [0.33, -0.65], [0.26, -0.54], [0, -0.52],
  ];
  const bronze = new THREE.MeshStandardNodeMaterial({ metalness: 0.84, roughness: 0.26 });
  bronze.envNode = env.mirror;
  const p = positionGeometry;
  const verdigris = texture(env.noise, p.xy.add(p.z.mul(0.41)).mul(0.62)).g;
  const edge = smoothstep(-1.84, -2, p.y);
  const gold = mix(vec3(0.61, 0.27, 0.064), vec3(0.99, 0.62, 0.21), edge);
  bronze.colorNode = mix(gold, vec3(0.045, 0.105, 0.085), smoothstep(0.41, 0.79, verdigris).mul(edge.oneMinus()));
  bronze.roughnessNode = mix(verdigris.mul(0.37).add(0.24), 0.23, edge);
  const bell = new THREE.Mesh(new THREE.LatheGeometry(profile.reverse().map(([r, h]) => new THREE.Vector2(r, h)), 48), site.terrain.shade(bronze));
  bell.receiveShadow = yoke.receiveShadow = true;
  yoke.add(bell);
  const tongue = new THREE.Mesh(mergeGeometries([
    new THREE.CylinderGeometry(0.052, 0.072, 1.64, 10).translate(0, -0.82, 0),
    new THREE.SphereGeometry(0.16, 14, 9).translate(0, -1.58, 0),
  ]), iron);
  tongue.position.y = -0.5;
  bell.add(tongue);

  let struck = -Infinity, impulse = 0;
  return {
    strike(vx: number, vz: number) {
      struck = env.time.value;
      impulse = clamp(-(vx * Math.sin(bridge.rotation.y) + vz * Math.cos(bridge.rotation.y)) / 53, -0.92, 0.92);
    },
    update() {
      const now = env.time.value;
      const t = struck === -Infinity ? 0 : Math.max(0, now - struck);
      const swing = impulse * Math.exp(-0.48 * t);
      const wind = 0.048 * Math.sin(now * 3.6) + 0.012 * Math.sin(now * 6.2);
      bell.rotation.x = wind + swing * Math.sin(t * 2.64);
      tongue.rotation.x = -0.35 * swing * Math.sin(t * 6.1);
      if (t > 14) struck = -Infinity;
    },
  };
}
