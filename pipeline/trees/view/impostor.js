// Reference impostor: camera-facing quad that picks the nearest baked view and relights it.
import * as THREE from 'three';

export async function loadImpostors(base) {
  const layout = await (await fetch(`${base}tree_impostors.json`)).json();
  const loader = new THREE.TextureLoader();
  const [albedo, normal] = await Promise.all(['tree_impostor_albedo.webp', 'tree_impostor_normal.webp']
    .map((file) => loader.loadAsync(base + file)));
  albedo.colorSpace = THREE.SRGBColorSpace;
  for (const texture of [albedo, normal]) {
    texture.flipY = false;
    texture.premultiplyAlpha = false;
    texture.anisotropy = 4;
  }
  return { layout, albedo, normal };
}

export function impostorMesh({ layout, albedo, normal }, name, lighting) {
  const variant = layout.variants[name];
  const material = new THREE.ShaderMaterial({
    side: THREE.DoubleSide,
    uniforms: {
      albedo: { value: albedo }, normalSnow: { value: normal }, rect: { value: new THREE.Vector4() },
      sunDir: { value: lighting.sunDirection }, sunColour: { value: lighting.sunColour },
      skyColour: { value: lighting.sky }, groundColour: { value: lighting.ground },
      foliage: { value: variant.foliage },
    },
    vertexShader: `uniform vec4 rect; varying vec2 vUv; varying vec3 vView;
      void main() {
        vUv = rect.xy + vec2(uv.x, 1.0 - uv.y) * rect.zw;
        vec4 world = modelMatrix * vec4(position, 1.0);
        vView = world.xyz - cameraPosition;
        gl_Position = projectionMatrix * viewMatrix * world;
      }`,
    fragmentShader: `uniform sampler2D albedo, normalSnow; uniform vec3 sunDir, sunColour, skyColour, groundColour; uniform float foliage;
      varying vec2 vUv; varying vec3 vView;
      void main() {
        vec4 base = texture2D(albedo, vUv);
        if (base.a < 0.5) discard;
        vec4 packed = texture2D(normalSnow, vUv);
        vec3 n = normalize(packed.xyz * 2.0 - 1.0);
        vec3 light = sunColour * max(dot(n, sunDir), 0.0) * 0.76 + mix(groundColour, skyColour, n.y * 0.5 + 0.5);
        float against = pow(max(dot(normalize(vView), sunDir), 0.0), 3.0);
        vec3 through = vec3(1.1, 1.0, 0.55) * sunColour * (1.0 - packed.a) * foliage * (0.014 + 0.125 * against);
        gl_FragColor = vec4(base.rgb * (light * 0.3183 + through), 1.0);
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
      }`,
  });
  const [width, height] = variant.size;
  const geometry = new THREE.PlaneGeometry(width, height);
  const mesh = new THREE.Mesh(geometry, material);
  const centre = new THREE.Vector3();
  const offset = new THREE.Vector3();
  const pivot = new THREE.Group();
  pivot.add(mesh);
  mesh.position.y = variant.centre;
  mesh.frustumCulled = false;
  mesh.onBeforeRender = (renderer, scene, camera) => {
    centre.set(0, variant.centre, 0).add(pivot.position);
    offset.subVectors(camera.position, centre);
    const azimuth = (Math.atan2(offset.x, offset.z) / (Math.PI * 2) + 1) % 1;
    const elevation = Math.atan2(offset.y, Math.hypot(offset.x, offset.z)) * THREE.MathUtils.RAD2DEG;
    const level = elevation > (layout.elevations[0] + layout.elevations[1]) / 2 ? 1 : 0;
    const view = variant.views[level * layout.azimuths + (Math.round(azimuth * layout.azimuths) % layout.azimuths)];
    material.uniforms.rect.value.set(view[0] / layout.atlas[0], view[1] / layout.atlas[1],
      variant.tile[0] / layout.atlas[0], variant.tile[1] / layout.atlas[1]);
    material.uniformsNeedUpdate = true;
    const yaw = Math.atan2(offset.x, offset.z);
    const pitch = -THREE.MathUtils.degToRad(layout.elevations[level]);
    mesh.quaternion.setFromEuler(new THREE.Euler(pitch, yaw, 0, 'YXZ'));
    mesh.updateMatrixWorld();
    mesh.modelViewMatrix.multiplyMatrices(camera.matrixWorldInverse, mesh.matrixWorld);
  };
  return pivot;
}
