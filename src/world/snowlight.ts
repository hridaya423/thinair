import * as THREE from 'three/webgpu';
import { shared, tsl, type N } from '../core/tsl';

const {
  cameraWorldMatrix, clamp, cos, diffuseColor, dot, float, Fn, fract, If, int, ivec2, max, mix, normalView, positionViewDirection, pow, reference, renderGroup, screenCoordinate, sin, smoothstep, texture, textureLoad, vec2, vec3, vec4,
} = tsl;

const SUN = 0.009;
const SCATTER = [0.82, 0.97, 1.14] as const;
const SOFT = [0.62, 0.7, 0.78] as const;
const FILL = 0.36;
const CARRIED = [0.6, 0.84, 1] as const;

export const SHEER = { steps: 16384, through: 0.2 };
export const paling = shared(new THREE.Vector3(1, 1, 1));

export const penumbra = (frame: N) => Fn(([inputs]: N[], builder: unknown) => {
  const { reversedDepthBuffer } = (builder as { renderer: { reversedDepthBuffer: boolean } }).renderer;
  const { depthTexture, shadowCoord, shadow, depthLayer } = inputs as unknown as { depthTexture: THREE.DepthTexture; shadowCoord: N; shadow: THREE.LightShadow; depthLayer: number };
  const camera = shadow.camera as THREE.OrthographicCamera;
  const of = (name: string, type: string, owner: object) => (reference(name, type, owner) as N).setGroup(renderGroup);
  const size = of('mapSize', 'vec2', shadow);
  const width = of('right', 'float', camera).sub(of('left', 'float', camera));
  const range = of('far', 'float', camera).sub(of('near', 'float', camera));
  const spin = fract(sin(dot(screenCoordinate.xy, vec2(12.9898, 78.233)).mod(6.2832)).mul(43758.5453).add(frame.mul(0.618))).mul(6.2832);
  const seek = max(float(0.45).div(width), float(1.5).div(size.x));
  const blocker = float(0).toVar();
  const veil = vec2(0).toVar();
  for (const offset of [vec2(0), vec2(1, 0), vec2(-1, 0), vec2(0, 1), vec2(0, -1)]) {
    const at = ivec2(shadowCoord.xy.add(offset.mul(seek)).mul(size));
    const d = textureLoad(depthTexture, at, int(0)).x;
    const gap = (reversedDepthBuffer ? d.sub(shadowCoord.z) : shadowCoord.z.sub(d)).toConst();
    const step = d.mul(SHEER.steps);
    blocker.assign(max(blocker, gap));
    veil.addAssign(vec2(step.sub(step.round()).abs().lessThan(0.002).select(SHEER.through, 0), 1).mul(gap.greaterThan(0).select(1, 0)));
  }
  const out = float(1).toVar();
  If(blocker.greaterThan(0), () => {
    const gap = blocker.mul(range);
    const radius = clamp(gap.mul(SUN).div(width), float(0.8).div(size.x), float(0.32).div(width));
    const axis = vec2(cos(spin), sin(spin)).mul(radius);
    const across = vec2(axis.y.negate(), axis.x);
    let lit: N = float(0);
    for (let i = 0; i < 7; i++) {
      const r = Math.sqrt((i + 0.5) / 7);
      const delta = axis.mul(Math.cos(i * 2.4) * r).add(across.mul(Math.sin(i * 2.4) * r));
      const s = texture(depthTexture, shadowCoord.xy.add(delta)) as N;
      lit = lit.add((depthLayer !== undefined && depthTexture.isArrayTexture ? s.depth(depthLayer) : s).compare(shadowCoord.z));
    }
    out.assign(mix(lit.div(7), 1, veil.x.div(veil.y.max(1))));
  });
  return out;
});

type Light = { lightDirection: N; lightColor: N; reflectedLight: N };

export class SnowLight extends (THREE as unknown as { PhysicalLightingModel: new () => any }).PhysicalLightingModel {
  constructor(private readonly sun: N, private readonly shadowed: N = float(1), private readonly glint: N = vec3(0), private readonly mirrored: N = float(0), private readonly calm: N = normalView, private readonly plane: N | null = null) {
    super();
  }

  direct({ lightDirection, lightColor, reflectedLight }: Light, builder: unknown) {
    const visible = clamp(dot(lightColor, vec3(1)).div(dot(this.sun, vec3(1)).max(1e-4)), 0, 1);
    const facing = (this.plane ?? this.calm).dot(lightDirection);
    const faced = this.plane ? smoothstep(-0.16, 0.05, facing) : float(1);
    const height = cameraWorldMatrix.mul(vec4(lightDirection, 0)).y.max(0);
    const full = visible.mul(this.shadowed.min(1)).mul(clamp(facing.div(height.add(0.1)), 0, 1));
    const light = lightColor.mul(faced).mul(this.shadowed).mul(mix(vec3(1), vec3(...SCATTER), visible.mul(visible.oneMinus()).mul(4))).mul(mix(paling, vec3(1), full));
    super.direct({ lightDirection, lightColor: light, reflectedLight }, builder);
    const nl = normalView.dot(lightDirection);
    const albedo = diffuseColor.rgb.mul(1 / Math.PI);
    const under = mix(vec3(nl), vec3(this.calm.dot(lightDirection)), vec3(...SOFT));
    reflectedLight.directDiffuse.addAssign(light.mul(albedo).mul(clamp(under, 0, 1).sub(clamp(nl, 0, 1))));
    const carried = lightColor.mul(this.shadowed.oneMinus().max(0)).mul(clamp(facing, 0, 1)).mul(vec3(...CARRIED)).mul(FILL);
    reflectedLight.directDiffuse.addAssign(carried.mul(albedo));
    const bleed = clamp(under.add(0.35).div(1.35), 0, 1).sub(clamp(under, 0, 1));
    reflectedLight.directDiffuse.addAssign(light.mul(albedo).mul(bleed).mul(vec3(0.5, 0.72, 1.0)).mul(0.55));
    const toward = pow(clamp(dot(positionViewDirection.negate(), lightDirection), 0, 1), 3);
    const graze = pow(clamp(dot(normalView, positionViewDirection), 0, 1).oneMinus(), 3);
    reflectedLight.directSpecular.addAssign(light.mul(clamp(nl, 0, 1)).mul(albedo).mul(toward.mul(graze).mul(1.3).add(toward.mul(0.1))));
    const exposed = clamp(dot(light, vec3(0.333)).div(dot(lightColor, vec3(0.333)).max(1e-4)), 0, 1);
    reflectedLight.directSpecular.addAssign(lightColor.mul(this.glint).mul(pow(exposed, 4)).mul(smoothstep(0.02, 0.2, nl)).mul(smoothstep(0.08, 0.5, visible)));
  }

  indirectSpecular(builder: any) {
    super.indirectSpecular(builder);
    builder.context.reflectedLight.indirectSpecular.mulAssign(this.mirrored.oneMinus());
  }
}
