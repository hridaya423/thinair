import * as THREE from 'three/webgpu';

const BEND = 0.115;
const CROWN = 0.3;
const LIFT = 0.0012;
const LEVEL = 0.128;
type Seat = { x: number; y: number; tilt: number };
const SEATS: Record<string, Seat> = {
  race: { x: -0.0515, y: -0.014, tilt: -0.067 },
  learn: { x: 0.05, y: -0.014, tilt: 0.067 },
  left: { x: -0.051, y: -0.0185, tilt: -0.1 },
  right: { x: 0.05, y: -0.0185, tilt: 0.09 },
  crown: { x: 0, y: 0.026, tilt: 0 },
  course: { x: 0, y: 0.008, tilt: 0 },
  tabs: { x: 0, y: 0.0365, tilt: 0 },
  rows: { x: 0, y: 0.0085, tilt: 0 },
};

export const seatOf = (el: HTMLElement) => SEATS[el.dataset.seat!];

const DESIGN = 45;
let dot = 1;

export function measure() {
  dot = LEVEL / (DESIGN * Number.parseFloat(getComputedStyle(document.documentElement).fontSize));
  return dot;
}

const right = new THREE.Vector3();
const up = new THREE.Vector3();
const out = new THREE.Vector3();
const seat = new THREE.Vector3();
const plane = new THREE.Matrix4();
const screen = new THREE.Matrix4();

export function sit(el: HTMLElement, camera: THREE.PerspectiveCamera, body: THREE.Object3D) {
  const { x, y, tilt } = seatOf(el);
  const z = Math.sqrt(BEND * BEND - x * x) - BEND - (y * y) / (2 * CROWN);
  out.set(x, (y / CROWN) * BEND, z + BEND).normalize();
  right.set(0, 1, 0).cross(out).normalize();
  up.crossVectors(out, right);
  right.applyAxisAngle(out, tilt);
  up.applyAxisAngle(out, tilt);
  seat.set(x, y, z).addScaledVector(out, LIFT);
  plane.makeBasis(right.multiplyScalar(dot), up.multiplyScalar(-dot), out.multiplyScalar(dot)).setPosition(seat).premultiply(body.matrixWorld);
  screen.makeScale(innerWidth / 2, -innerHeight / 2, 1).setPosition(innerWidth / 2, innerHeight / 2, 0);
  screen.multiply(camera.projectionMatrix).multiply(camera.matrixWorldInverse).multiply(plane);
  el.style.transform = `matrix3d(${screen.elements.map((v) => v.toFixed(10)).join()}) translate(-50%, -50%)`;
}
