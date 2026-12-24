import * as THREE from 'three/webgpu';
import type { Post } from '../engine/post';
import { luminance } from '../world/probes';
import type { World } from '../world/world';
import type { Place } from './dawn';

const BOUNCE = { sun: 0.6, albedo: 0.86 };
const FACE = 0.1;
const BRIGHT = 0.8;
const NEUTRAL = 0.75;
const OPEN = { least: 1.4, most: 3, dark: 0.42 };

const ahead = new THREE.Vector3();
const color = new THREE.Color();

export async function here(renderer: THREE.WebGPURenderer, { env, surround }: World, post: Post, camera: THREE.PerspectiveCamera, sunny: boolean): Promise<Place> {
  camera.getWorldDirection(ahead);
  const turn = Math.atan2(ahead.x, -ahead.z);
  const { x, y, z } = env.sunDir.value as THREE.Vector3;
  const light = env.sunColor.value as THREE.Color;
  const sky = env.ambientHere.value as THREE.Color;
  const beam = sunny ? 1 : 0;
  const balance = (post.balance.value as THREE.Vector3).toArray();
  const seen = balance.map((v, i) => v * (light.toArray()[i] * beam * FACE + sky.toArray()[i] / Math.PI));
  const grey = luminance(color.fromArray(seen));
  const [r, g, b] = balance.map((v, i) => v * (grey / seen[i]) ** NEUTRAL);
  const rise = Math.max(0, y) * BOUNCE.sun * beam;
  const place = {
    toward: [x * Math.cos(turn) + z * Math.sin(turn), y, x * Math.sin(turn) - z * Math.cos(turn)],
    sun: [light.r * r * beam, light.g * g * beam, light.b * b * beam],
    above: [sky.r * r, sky.g * g, sky.b * b].map((v) => v / Math.PI),
    below: color.copy(light).multiplyScalar(rise).add(sky).multiplyScalar(BOUNCE.albedo / Math.PI).toArray().map((v, i) => v * [r, g, b][i]),
    tint: [r, g, b],
    printed: post.exposure.value as number,
    turn,
  } as Omit<Place, 'faces' | 'side' | 'exposure'>;
  const white = luminance(color.fromArray(place.sun)) * FACE + luminance(color.fromArray(place.above));
  const wanted = Math.max(BRIGHT / (white * place.printed), OPEN.least);
  const exposure = place.printed * Math.min(wanted, OPEN.most * (wanted / OPEN.most) ** OPEN.dark);
  const cube = surround?.seen;
  const faces = cube ? await Promise.all([0, 1, 2, 3, 4, 5].map((face) => renderer.readRenderTargetPixelsAsync(cube, 0, 0, cube.width, cube.width, 0, face) as Promise<Uint16Array>)) : [];
  return { ...place, exposure, faces, side: cube?.width ?? 0 };
}
