import * as THREE from 'three/webgpu';
import { clamp, lerp, smoothstep } from '../core/math';

interface View { fov: number; distance: number; yaw: number; pitch: number; roll: number; aim: THREE.Vector3 }

// The first live frame also supplies the cover while the worker starts.
// Keep the entire name in frame even if downloading stops at the first byte.
export const OPENING: View = { fov: 20, distance: 0.362, yaw: -0.098, pitch: 0.022, roll: 0.018, aim: new THREE.Vector3(0, -0.003, 0) };
const REST: View = { fov: 20, distance: 0.312, yaw: 0, pitch: 0.035, roll: 0, aim: new THREE.Vector3(0, -0.002, 0) };
const CLOSE = { distance: 0.135, aim: new THREE.Vector3(0, 0.012, 0) };
const SWING = { x: 0.115, y: 0.062 };
const SWAY = { turn: 0.022, nod: 0.012 };
const NATIVE = 16 / 9;
// Stop before the lower cut of the jacket comes into view.
const NARROW = 2;

const aim = new THREE.Vector3();

export interface Shot { arrive: number; panel: number; dive: number; x: number; y: number; time: number }

export function frame(camera: THREE.PerspectiveCamera, shot: Shot) {
  const near = smoothstep(0, 1, shot.arrive);
  const close = smoothstep(0, 1, shot.panel);
  const dive = shot.dive;
  const narrow = clamp(NATIVE / camera.aspect, 1, NARROW);
  const calm = 1 - smoothstep(0, 0.4, dive);
  const free = near * (1 - close * 0.7);
  const turn = (lerp(OPENING.yaw, REST.yaw, near) + (shot.x * SWING.x + Math.sin(shot.time * 0.31) * SWAY.turn) * free) * calm;
  const nod = (lerp(OPENING.pitch, REST.pitch, near) - (shot.y * SWING.y + Math.sin(shot.time * 0.47) * SWAY.nod) * free) * calm;
  const start = lerp(OPENING.distance, REST.distance, near);
  const reach = lerp(start, CLOSE.distance, close) * narrow;
  const distance = reach * (1 - dive) ** 2 + 0.004;
  aim.copy(OPENING.aim).lerp(REST.aim, near).lerp(CLOSE.aim, close).multiplyScalar(1 - smoothstep(0, 0.6, dive));
  camera.fov = lerp(lerp(OPENING.fov, REST.fov, near), 64, clamp(dive, 0, 1) ** 2);
  camera.position.set(Math.sin(turn) * Math.cos(nod), Math.sin(nod), Math.cos(turn) * Math.cos(nod)).multiplyScalar(distance).add(aim);
  camera.up.set(Math.sin(lerp(OPENING.roll, 0, near)), 1, 0);
  camera.lookAt(aim);
  camera.updateProjectionMatrix();
  camera.updateMatrixWorld();
  return distance;
}

export function sway(rig: THREE.Object3D, t: number) {
  rig.position.y = Math.sin((t / 4.6) * Math.PI * 2) * 0.0009;
  rig.rotation.set(Math.sin(t * 0.52) * 0.006, Math.sin(t * 0.37) * 0.012, Math.sin(t * 0.29) * 0.004);
  rig.updateMatrixWorld();
}
