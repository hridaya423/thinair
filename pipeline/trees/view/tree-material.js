// Reference shading for trees.glb. The review renders and the impostor bake both use it, so LODs match.
import * as THREE from 'three';

export const SURFACE = /* glsl */`
bool treePad(vec2 uv) { return uv.x > 0.5 && uv.x < 0.875 && uv.y > 0.5 && uv.y < 0.75; }
float treeSnow(vec3 mask, vec4 tree, float underside) {
  return smoothstep(0.0, 0.3, mask.b - (1.0 - tree.g)) * (1.0 - underside);
}
vec3 treeSurface(vec3 base, vec3 mask, vec4 tree, vec2 uv, float white) {
  base = mix(treePad(uv) ? vec3(0.052, 0.068, 0.030) : base, vec3(0.80, 0.84, 0.90), white);
  float occlusion = mix(tree.r, mix(tree.r, 1.0, 0.6), white);
  return base * mix(1.0, occlusion, 0.85) * mix(mix(0.4, 1.2, mask.r), 1.0, white);
}
// Snow pads rest on top: gone from below and once the load is shed.
bool treeHidden(vec2 uv, vec3 mask, vec4 tree, float underside) {
  return treePad(uv) && (underside > 0.5 || mask.b - (1.0 - tree.g) < 0.06);
}
// The bare-twig tiles lose coverage down the mip chain; foliage and bark do not.
float treeAlphaScale(vec2 uv) {
  if (uv.x < 0.5 || uv.y < 0.75) return 1.0;
  vec2 dx = dFdx(uv * 4096.0), dy = dFdy(uv * 4096.0);
  return 1.0 + 0.09 * max(0.0, 0.5 * log2(max(dot(dx, dx), dot(dy, dy))));
}
float treeUnderside(bool front, float towardEyeY) {
  return front ? 0.0 : smoothstep(0.0, 0.07, -towardEyeY);
}
`;

export function treeMaterial(source, translucency = 1.0) {
  const material = source.clone();
  material.vertexColors = false;
  material.aoMapIntensity = 0.6;
  material.onBeforeCompile = (shader) => {
    shader.uniforms.translucency = { value: translucency };
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', '#include <common>\nattribute vec4 color;\nvarying vec4 vTree;')
      .replace('#include <begin_vertex>', '#include <begin_vertex>\nvTree = color;');
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', `#include <common>\nvarying vec4 vTree;\nuniform float translucency;\n${SURFACE}`)
      .replace('#include <map_fragment>', `#include <map_fragment>
  vec3 treeMask = texture2D(aoMap, vAoMapUv).rgb;
  float towardEyeY = (vec4(normalize(vViewPosition), 0.0) * viewMatrix).y;
  float underside = treeUnderside(gl_FrontFacing, towardEyeY);
  if (treeHidden(vMapUv, treeMask, vTree, underside)) discard;
  diffuseColor.a *= treeAlphaScale(vMapUv);
  diffuseColor.rgb = treeSurface(diffuseColor.rgb, treeMask, vTree, vMapUv, treeSnow(treeMask, vTree, underside));`)
      .replace('#include <normal_fragment_begin>', `#include <normal_fragment_begin>
  normal *= faceDirection;
  nonPerturbedNormal = normal;
  tbn = mat3(tbn[0] * faceDirection, tbn[1] * faceDirection, tbn[2] * faceDirection);`)
      .replace('#include <lights_physical_fragment>', `#include <lights_physical_fragment>
  material.specularColor *= 0.15;
  material.specularColorBlended *= 0.15;
  material.specularF90 = 0.04;`)
      .replace('#include <emissivemap_fragment>', `#include <emissivemap_fragment>
  #if NUM_HEMI_LIGHTS > 0
    totalEmissiveRadiance += diffuseColor.rgb * hemisphereLights[0].groundColor * (0.3 * underside);
  #endif
  #if NUM_DIR_LIGHTS > 0
    float against = pow(saturate(dot(-normalize(vViewPosition), directionalLights[0].direction)), 3.0);
    totalEmissiveRadiance += diffuseColor.rgb * vec3(1.35, 1.0, 0.4) * directionalLights[0].color *
      (translucency * treeMask.g * vTree.r * (0.02 + 0.2 * against));
  #endif`);
  };
  return material;
}

export function bakeMaterial(source, mode) {
  return new THREE.ShaderMaterial({
    side: THREE.DoubleSide,
    uniforms: {
      map: { value: source.map }, normalMap: { value: source.normalMap }, mask: { value: source.aoMap },
      mode: { value: mode },
    },
    vertexShader: /* glsl */`
      attribute vec4 color;
      varying vec4 vTree; varying vec2 vUv; varying vec3 vNormalW; varying vec3 vWorld;
      void main() {
        vTree = color; vUv = uv; vNormalW = normal;
        vWorld = (modelMatrix * vec4(position, 1.0)).xyz;
        gl_Position = projectionMatrix * viewMatrix * vec4(vWorld, 1.0);
      }`,
    fragmentShader: /* glsl */`
      #define BAKED_LOAD 0.72
      uniform sampler2D map, normalMap, mask; uniform int mode;
      varying vec4 vTree; varying vec2 vUv; varying vec3 vNormalW; varying vec3 vWorld;
      ${SURFACE}
      vec3 perturbed(vec3 n) {
        vec3 q0 = dFdx(vWorld), q1 = dFdy(vWorld);
        vec2 st0 = dFdx(vUv), st1 = dFdy(vUv);
        vec3 q1perp = cross(q1, n), q0perp = cross(n, q0);
        vec3 t = q1perp * st0.x + q0perp * st1.x, b = q1perp * st0.y + q0perp * st1.y;
        float det = max(dot(t, t), dot(b, b));
        float s = det == 0.0 ? 0.0 : inversesqrt(det);
        vec3 m = texture2D(normalMap, vUv).xyz * 2.0 - 1.0;
        return normalize(mix(n, normalize(mat3(t * s, b * s, n) * m), treePad(vUv) ? 0.8 : 0.5));
      }
      void main() {
        vec4 base = texture2D(map, vUv);
        if (base.a * treeAlphaScale(vUv) < 0.5) discard;
        vec3 m = texture2D(mask, vUv).rgb;
        vec3 toEye = vec3(viewMatrix[0][2], viewMatrix[1][2], viewMatrix[2][2]);
        float underside = treeUnderside(gl_FrontFacing, toEye.y);
        vec4 tree = vTree * vec4(1.0, BAKED_LOAD, 1.0, 1.0);
        if (treeHidden(vUv, m, tree, underside)) discard;
        if (mode == 0) {
          gl_FragColor = sRGBTransferOETF(vec4(treeSurface(base.rgb, m, tree, vUv, 0.0), 1.0));
        } else {
          gl_FragColor = vec4(perturbed(normalize(vNormalW)) * 0.5 + 0.5, max(treeSnow(m, tree, underside), 0.01));
        }
      }`,
  });
}
