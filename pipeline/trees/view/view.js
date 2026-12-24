import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { bakeMaterial, treeMaterial } from './tree-material.js';
import { impostorMesh, loadImpostors } from './impostor.js';

const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
document.body.append(renderer.domElement);

const gltf = await new GLTFLoader().loadAsync('/models/trees.glb');
const meshes = Object.fromEntries(gltf.scene.children.map((m) => [m.name, m]));
const source = gltf.scene.children[0].material;
for (const map of [source.map, source.normalMap, source.aoMap]) map.anisotropy = 8;
const shaded = treeMaterial(source);
let impostors = null;

const LIGHTS = {
  side: { azimuth: 80, elevation: 12, sun: [1.0, 0.72, 0.46], power: 4.2, zenith: '#2c5f8f', horizon: '#c9d6dd' },
  back: { azimuth: 178, elevation: 9, sun: [1.0, 0.66, 0.34], power: 4.6, zenith: '#35607f', horizon: '#f2cf98' },
  noon: { azimuth: 30, elevation: 26, sun: [1.0, 0.92, 0.82], power: 3.4, zenith: '#2a69a8', horizon: '#bcd4e4' },
};

function sky(light, direction) {
  return new THREE.Mesh(new THREE.SphereGeometry(900, 32, 16), new THREE.ShaderMaterial({
    side: THREE.BackSide, depthWrite: false, fog: false,
    uniforms: {
      zenith: { value: new THREE.Color(light.zenith) }, horizon: { value: new THREE.Color(light.horizon) },
      sunDir: { value: direction }, sunColour: { value: new THREE.Color(...light.sun) },
    },
    vertexShader: 'varying vec3 d; void main() { d = position; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
    fragmentShader: `uniform vec3 zenith, horizon, sunDir, sunColour; varying vec3 d;
      void main() {
        vec3 v = normalize(d);
        vec3 c = mix(horizon, zenith, pow(clamp(v.y, 0.0, 1.0), 0.55));
        c += sunColour * (pow(max(dot(v, sunDir), 0.0), 24.0) * 0.5 + pow(max(dot(v, sunDir), 0.0), 900.0) * 6.0);
        gl_FragColor = vec4(c, 1.0);
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
      }`,
  }));
}

function stage(job) {
  const light = LIGHTS[job.light];
  const az = THREE.MathUtils.degToRad(light.azimuth);
  const el = THREE.MathUtils.degToRad(light.elevation);
  const direction = new THREE.Vector3(Math.sin(az) * Math.cos(el), Math.sin(el), Math.cos(az) * Math.cos(el));
  const scene = new THREE.Scene();
  scene.fog = new THREE.FogExp2(new THREE.Color(light.horizon), 0.0011);
  scene.add(sky(light, direction));
  const ambient = new THREE.HemisphereLight(0x8fb4e0, 0xaab4c4, 1.35);
  scene.add(ambient);
  const sun = new THREE.DirectionalLight(new THREE.Color(...light.sun), light.power);
  sun.position.copy(direction).multiplyScalar(90);
  sun.castShadow = true;
  sun.shadow.mapSize.set(4096, 4096);
  const reach = 24;
  Object.assign(sun.shadow.camera, { left: -reach, right: reach, top: reach, bottom: -reach, near: 1, far: 220 });
  sun.shadow.bias = -0.0004;
  sun.shadow.normalBias = 0.04;
  scene.add(sun);
  const ground = new THREE.Mesh(new THREE.PlaneGeometry(1800, 1800),
    new THREE.MeshStandardMaterial({ color: new THREE.Color(0.72, 0.76, 0.82), roughness: 0.9 }));
  ground.rotation.x = -Math.PI / 2;
  ground.receiveShadow = true;
  if (!job.noGround) scene.add(ground);
  const lighting = {
    sunDirection: direction, sunColour: sun.color.clone().multiplyScalar(light.power),
    sky: ambient.color.clone().multiplyScalar(ambient.intensity),
    ground: ambient.groundColor.clone().multiplyScalar(ambient.intensity),
  };
  return { scene, lighting };
}

window.render = async (job) => {
  renderer.setSize(job.width, job.height, false);
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFShadowMap;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 0.95;
  renderer.setRenderTarget(null);
  const { scene, lighting } = stage(job);
  const camera = new THREE.PerspectiveCamera(job.fov, job.width / job.height, 0.1, 2000);
  camera.position.fromArray(job.eye);
  camera.lookAt(...job.at);
  for (const item of job.trees) {
    let mesh;
    if (item.lod === 'impostor') {
      impostors ??= await loadImpostors('/textures/');
      mesh = impostorMesh(impostors, item.name, lighting);
      mesh.position.fromArray(item.at);
    } else {
      mesh = meshes[`${item.name}_lod${item.lod}`].clone();
      mesh.material = shaded;
      mesh.position.fromArray(item.at);
      mesh.castShadow = mesh.receiveShadow = true;
    }
    scene.add(mesh);
  }
  renderer.render(scene, camera);
  return renderer.domElement.toDataURL('image/png');
};

const IDENTITY = Array.from({ length: 256 }, (_, i) => i);
const TO_LINEAR = IDENTITY.map((i) => (i <= 10 ? i / 3294.6 : ((i / 255 + 0.055) / 1.055) ** 2.4));
const toSrgb = (c) => 255 * (c <= 0.0031308 ? c * 12.92 : 1.055 * c ** (1 / 2.4) - 0.055);

// Orthographic tile at 4x supersampling; returns coverage-weighted RGBA bytes as base64.
window.bake = (job) => {
  const { name, azimuth, elevation, width, height, size, centre, mode } = job;
  const factor = 4;
  const target = new THREE.WebGLRenderTarget(width * factor, height * factor);
  const camera = new THREE.OrthographicCamera(-size[0] / 2, size[0] / 2, size[1] / 2, -size[1] / 2, 1, 200);
  const az = THREE.MathUtils.degToRad(azimuth);
  const el = THREE.MathUtils.degToRad(elevation);
  camera.position.set(Math.sin(az) * Math.cos(el), Math.sin(el), Math.cos(az) * Math.cos(el)).multiplyScalar(80);
  camera.position.y += centre;
  camera.lookAt(0, centre, 0);
  const scene = new THREE.Scene();
  const mesh = meshes[`${name}_lod0`].clone();
  mesh.material = bakeMaterial(source, mode);
  scene.add(mesh);
  renderer.toneMapping = THREE.NoToneMapping;
  renderer.shadowMap.enabled = false;
  renderer.setRenderTarget(target);
  renderer.setClearColor(0x000000, 0);
  renderer.clear();
  renderer.render(scene, camera);
  const big = new Uint8Array(width * height * factor * factor * 4);
  renderer.readRenderTargetPixels(target, 0, 0, width * factor, height * factor, big);
  target.dispose();
  mesh.material.dispose();
  const out = new Uint8Array(width * height * 4);
  const stride = width * factor * 4;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let r = 0, g = 0, b = 0, a = 0, n = 0;
      for (let j = 0; j < factor; j++) {
        const row = ((height - 1 - y) * factor + (factor - 1 - j)) * stride + x * factor * 4;
        for (let i = 0; i < factor; i++) {
          const p = row + i * 4;
          if (big[p + 3] === 0) continue;
          const decode = mode === 0 ? TO_LINEAR : IDENTITY;
          r += decode[big[p]]; g += decode[big[p + 1]]; b += decode[big[p + 2]]; a += big[p + 3]; n++;
        }
      }
      const q = (y * width + x) * 4;
      if (!n) continue;
      const rgb = [r / n, g / n, b / n];
      out.set(mode === 0 ? rgb.map(toSrgb) : rgb, q);
      out[q + 3] = mode === 0 ? (255 * n) / (factor * factor) : a / n;
    }
  }
  let text = '';
  for (let i = 0; i < out.length; i += 32768) text += String.fromCharCode.apply(null, out.subarray(i, i + 32768));
  return btoa(text);
};

window.bounds = (name) => {
  const p = meshes[`${name}_lod0`].geometry.attributes.position;
  return Array.from({ length: p.count }, (_, i) => [p.getX(i), p.getY(i), p.getZ(i)]);
};
window.ready = true;
