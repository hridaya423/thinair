import * as THREE from 'three/webgpu';
import { rebound, SNOW, tsl, type N } from '../core/tsl';
import type { Rigid } from '../engine/motion';
import { hutLight } from '../world/course/hut';
import type { Environment } from '../world/env';
import type { Terrain } from '../world/terrain';
import { CRYSTALS, grains, KNIT, WEAVE } from './grain';
import type { Wing } from './wing';

const {
  attribute, cameraPosition, clamp: clampT, cos, dot, float, Fn, fwidth, length, max, mix, modelViewProjection, mrt, mx_noise_float, normalLocal,
  normalMap, normalWorld, normalize, positionGeometry, positionLocal, positionWorld, pow, sin, smoothstep: fade, texture, uniform, uv, vec2, vec3,
  vec4, fract,
} = tsl;

const GRAIN = 0.02;
const RING = 0.366;
const TURN = (Math.PI * 2) / RING;
const FOLD = { from: -0.24, long: 0.4, deep: 0.016 };
const FIST = { x: 0.62522, y: 1.08919, z: -0.01698 };
const DYED = 0.56;

interface Look {
  m: N;
  source: THREE.MeshPhysicalMaterial;
  view: N;
  albedo: N;
  bump: N;
  orm: N;
  reflection: N;
}

type Sleeve = ReturnType<typeof sleeveFields>;

function bareLook(source: THREE.MeshPhysicalMaterial, arms: boolean, aloft: N): Look {
  const m = new THREE.MeshPhysicalNodeMaterial({ side: THREE.DoubleSide }) as N;
  m.name = source.name;
  const albedo: N = source.map ? texture(source.map, uv()).rgb : vec3(...source.color.toArray());
  let bump: N = source.normalMap ? texture(source.normalMap, uv()).xyz : null;
  if (source.clearcoatNormalMap) bump = mix(bump, texture(source.clearcoatNormalMap, uv()).xyz, aloft);
  const orm: N = source.roughnessMap ? texture(source.roughnessMap, uv()) : null;
  if (orm) {
    m.roughnessNode = orm.g;
    m.metalnessNode = arms ? tsl.float(0) : orm.b;
    m.aoNode = orm.r;
  } else {
    m.roughness = source.roughness;
    m.metalness = source.name === 'rider_goggles' ? source.metalness : Math.min(source.metalness, 0.6);
  }
  return { m, source, view: normalize(cameraPosition.sub(positionWorld)), albedo, bump, orm, reflection: vec3(0) };
}

function sleeveFields(orm: N) {
  const metres = attribute('uv1', 'vec2');
  const right = positionGeometry.x.greaterThan(0);
  const cell = fract(metres.div(0.0052)).sub(0.5);
  return {
    metres, right, cell,
    near: (code: number) => clampT(orm.b.sub(code).abs().mul(3).oneMinus(), 0, 1),
    woven: fade(0.2, 0.1, orm.b),
    seen: fade(0.0028, 0.001, length(fwidth(metres))),
    rib: fade(0.16, 0.05, cell.abs()),
    spot: metres.add(right.select(vec2(3.1, 1.7), vec2(0))),
  };
}

function knit(look: Look, { metres, near }: Sleeve) {
  const { orm, bump } = look;
  const layer = orm.b.mul(3).round().min(KNIT);
  const grain = mix(texture(grains(), metres.div(GRAIN)).depth(layer.toInt()), vec4(0.5, 0.5, 1, 0.5), clampT(orm.b.sub(0.66).mul(3), 0, 1));
  look.albedo = look.albedo.mul(grain.a.sub(0.5).mul(0.22).add(1));
  look.bump = vec3(bump.xy.add(grain.xy.sub(0.5).mul(float(0.25).add(near(0.33).mul(1.05)).add(near(0.66).mul(0.45)))), bump.z);
}

function soil(look: Look, { metres, spot, woven, seen, rib }: Sleeve, crease: N, ridge: N) {
  const thread = max(rib.x, rib.y).mul(seen).mul(woven);
  const dirt = mx_noise_float(spot.mul(vec2(31, 19))).add(mx_noise_float(spot.mul(vec2(97, 71))).mul(0.5));
  const hem = fade(0.02, 0.125, metres.y.oneMinus().add(dirt.mul(0.035)));
  const damp = clampT(hem.mul(0.75).add(fade(0.3, 0.75, dirt).mul(0.4)), 0, 1).mul(woven);
  const tired = ridge.mul(0.17).add(fade(-0.1, -0.7, dirt).mul(0.16)).mul(woven);
  let albedo = look.albedo.mul(thread.mul(0.09).add(mx_noise_float(metres.mul(760)).mul(seen).mul(woven).mul(0.14)).add(1));
  albedo = mix(albedo, dot(albedo, vec3(0.3, 0.5, 0.2)).mul(0.75).add(0.02), tired.add(woven.mul(0.1)));
  look.albedo = mix(albedo, albedo.mul(vec3(0.5, 0.46, 0.44)), max(damp, crease.mul(0.32).mul(woven)));
  return { damp, tired };
}

function scuff(look: Look, { spot, near }: Sleeve) {
  const grease = fade(0.08, 0.6, mx_noise_float(spot.mul(38)).add(mx_noise_float(spot.mul(140)).mul(0.5))).mul(near(0.33));
  const knock = fade(0.88, 0.97, look.orm.b).mul(fade(0.1, 0.55, mx_noise_float(spot.mul(vec2(340, 290))).mul(0.6).add(mx_noise_float(spot.mul(75)).mul(0.7))));
  look.albedo = mix(look.albedo.mul(grease.mul(-0.42).add(1)), vec3(0.17, 0.165, 0.155), knock.mul(0.34));
  return grease;
}

function mirroredSky(view: N, env: Environment) {
  const reflected = tsl.reflect(view.negate(), normalWorld);
  const sky = fade(-0.055, 0.075, reflected.y);
  return env.around(reflected).mul(mix(vec3(0.92, 0.98, 1), vec3(0.32, 0.66, 1.15), sky));
}

function lens(look: Look, env: Environment) {
  look.albedo = vec3(0.082, 0.216, 0.28);
  look.reflection = mirroredSky(look.view, env).mul(0.043);
}

function bootSnow(p: N) {
  const boot = fade(0.385, 0.29, p.y).mul(fade(0.039, 0.085, p.y)).mul(fade(0.42, 0.29, p.z.abs()));
  const clumps = mx_noise_float(p.mul(49)).add(mx_noise_float(p.mul(215)).mul(0.42));
  return fade(0.19, 0.58, clumps.add(normalWorld.y.mul(0.29)).sub(p.y.mul(0.94))).mul(boot);
}

function unravel() {
  const p = positionGeometry;
  const sleeve = fade(0.17, 0.57, p.x.abs()).mul(fade(1.02, 1.15, p.y));
  return float(0.814).sub(p.y.mul(0.116)).sub(sleeve.mul(0.23)).add(mx_noise_float(p.mul(11)).mul(0.07)).add(mx_noise_float(p.mul(55)).mul(0.032));
}

function pulledForward() {
  return Fn(() => {
    const p = modelViewProjection.toVar();
    return vec4(p.xy, p.z.min(p.w.mul(p.w.mul(0.01).oneMinus())), p.w);
  })();
}

export class Suit {
  readonly dust = uniform(0.3);
  readonly flap = uniform(0);
  readonly gust = uniform(new THREE.Vector2());
  readonly lifted = uniform(new THREE.Vector2());
  readonly bunch = uniform(new THREE.Vector2());
  readonly aloft = uniform(0);
  readonly wrists = [0, 1].map(() => ({ last: new THREE.Matrix4(), delta: uniform(new THREE.Matrix4()) }));

  constructor(
    private readonly wing: Wing, private readonly env: Environment, private readonly terrain: Terrain,
    private readonly motion: Rigid, private readonly ghost: boolean, private readonly ankle: THREE.Vector3,
  ) {}

  skin(source: THREE.MeshPhysicalMaterial, arms: boolean) {
    const { env, terrain } = this;
    const look = bareLook(source, arms, this.aloft);
    const { m } = look;
    m.envNode = arms ? env.surround : env.mirror;
    if (arms) this.sew(look);
    else this.bodyCloth(look, env);
    const { albedo, bump } = look;
    const cloth = float(1).sub(m.metalnessNode ?? float(m.metalness));
    m.sheenNode = albedo.mul(arms ? 0.16 : 0.32).add(0.012).mul(cloth).mul(fade(0.4, 0.62, m.roughnessNode ?? float(m.roughness)));
    m.sheenRoughnessNode = float(0.55);
    m.receivedShadowPositionNode = positionWorld.add(normalWorld.mul(0.018)).add(env.sunDir.mul(arms ? 0.09 : 0));
    m.colorNode = vec4(albedo, 1);
    if (bump) m.normalNode = normalMap(bump);
    m.emissiveNode = this.spill(look, env, terrain, arms);
    if (this.ghost) this.wing.fade(m, unravel());
    else if (arms) m.vertexNode = pulledForward();
    else {
      m.maskNode = length(positionWorld.sub(cameraPosition)).greaterThan(1.2);
      m.maskShadowNode = tsl.bool(true);
    }
    const old = arms ? tsl.select(positionGeometry.x.lessThan(0), this.wrists[0].delta.mul(vec4(positionLocal, 1)), this.wrists[1].delta.mul(vec4(positionLocal, 1))).xyz : positionLocal;
    m.mrtNode = mrt({ motion: this.motion.motion(positionWorld, old) });
    terrain.shade(m);
    return m;
  }

  private spill({ albedo, orm, reflection, view }: Look, env: Environment, terrain: Terrain, arms: boolean) {
    const edge = pow(clampT(dot(view, normalWorld), 0, 1).oneMinus(), 4);
    const back = max(dot(view.negate(), env.sunDir), 0);
    const halo = arms ? vec3(0) : env.sunColor.mul(edge.mul(back).mul(0.09).mul(albedo.add(0.12))).mul(terrain.sunlit(positionWorld));
    return halo
      .add(reflection)
      .add(hutLight.mul(albedo.add(0.009)).mul(orm ? orm.r.mul(0.78).add(0.16) : 1))
      .add(albedo.mul(vec3(1.0, 0.5, 0.18)).mul(this.wing.level).mul(max(normalWorld.y, 0).mul(0.5).add(0.12)).mul(env.lamp).mul(0.5));
  }

  private sew(look: Look) {
    const { m, source, orm } = look;
    look.albedo = this.wing.kit.arms(look.albedo, orm.b);
    const sleeve = sleeveFields(orm);
    const { metres, woven, near } = sleeve;
    knit(look, sleeve);
    if (!this.ghost) look.albedo = look.albedo.mul(woven.max(near(0.66).mul(0.75)).mul(DYED - 1).add(1));
    const fold = this.folds(source.clearcoatMap!, metres);
    const crease = fold.height.negate().mul(420).clamp(0, 1);
    const { damp, tired } = soil(look, sleeve, crease, fold.height.mul(420).clamp(0, 1));
    const grease = scuff(look, sleeve);
    const shake = this.ripple(metres);
    m.aoNode = rebound(orm.r.mul(crease.mul(0.6).mul(woven).oneMinus()), look.albedo);
    look.bump = this.wrinkled(look, sleeve, fold.normal, shake.slope);
    const { snow, melt } = this.dusted(look, sleeve, crease);
    m.roughnessNode = mix(orm.g.sub(damp.mul(0.08)).sub(melt.mul(woven.mul(-0.17).add(0.3))).sub(grease.mul(0.12)).add(tired.mul(0.2)).max(woven.mul(0.28).add(0.2)), float(0.75), snow);
    m.specularIntensityNode = snow.mul(-0.6).add(1);
    m.positionNode = this.billow(source.roughnessMap!, shake.height, fold.height);
  }

  private wrinkled({ source, bump }: Look, { metres, right, near, woven, seen, cell, rib }: Sleeve, folded: N, slope: N) {
    const crinkle = texture(source.clearcoatMap!, metres.mul(right.select(3.1, -2.6)).add(right.select(0.37, 0.12))).xy.sub(0.5).mul(near(0.33));
    return vec3(bump.xy.add(folded.mul(woven)).add(crinkle.mul(0.55)).sub(slope.mul(this.lee(normalLocal)).mul(woven).mul(0.5)).add(cell.mul(rib).mul(seen).mul(woven).mul(0.55)), bump.z);
  }

  private dusted(look: Look, { spot, woven }: Sleeve, crease: N) {
    const caught = fade(-0.25, 0.75, normalWorld.y).mul(crease.mul(0.75).add(0.25)).mul(this.dust.mul(0.9).add(0.1)).mul(woven.mul(0.3).add(0.7));
    const patch = mx_noise_float(spot.mul(vec2(44, 61))).mul(0.34).add(mx_noise_float(spot.mul(170)).mul(0.13));
    const clump = texture(grains(), spot.div(0.047)).depth(CRYSTALS);
    const pile = clump.a.mul(0.52).add(texture(grains(), spot.yx.div(0.021)).depth(CRYSTALS).a.mul(0.3)).add(patch).add(caught.mul(0.85)).sub(1.035);
    const snow = fade(-0.05, 0.26, pile).mul(0.95);
    const melt = fade(0.12, 0.4, patch.add(caught)).mul(snow.oneMinus());
    look.albedo = mix(look.albedo.mul(melt.mul(-0.38).add(1)), SNOW.old, snow);
    look.bump = mix(look.bump, vec3(clump.xy.sub(0.5).mul(0.7).add(0.5), 1), snow);
    return { snow, melt };
  }

  private billow(kinds: THREE.Texture, shake: N, fold: N) {
    const shell = fade(0.2, 0.1, texture(kinds, uv()).level(0).b);
    const wind = shake.mul(this.lee(normalLocal));
    return positionLocal.add(normalLocal.mul(wind.add(fold).mul(shell))).add(this.finger().mul(shell.oneMinus()));
  }

  private bodyCloth(look: Look, env: Environment) {
    const { source } = look;
    if (source.map) look.albedo = this.wing.kit.body(look.albedo, source.name === 'rider_cloth', this.ghost ? this.ankle : undefined);
    const weave = texture(grains(), uv().mul(110)).depth(WEAVE);
    if (look.bump) look.bump = vec3(look.bump.xy.sub(0.5).mul(1.45).add(weave.xy.sub(0.5).mul(0.7)).add(0.5), look.bump.z);
    const albedo = look.albedo.mul(weave.a.sub(0.5).mul(0.2).add(1));
    const green = clampT(albedo.g.sub(max(albedo.r, albedo.b)).mul(9), 0, 1);
    look.albedo = mix(albedo, vec3(0.04, 0.043, 0.05).add(albedo.g.mul(0.05)), green).mul(0.98).add(0.008);
    if (!this.ghost) return;
    if (source.name === 'rider_cloth') this.flutter(look);
    if (source.name === 'rider_goggles') lens(look, env);
    if (source.name === 'rider_gear') this.hardGear(look, env);
  }

  private flutter(look: Look) {
    const p = positionGeometry;
    const side = p.x.abs();
    const waist = fade(0.98, 1.05, p.y).mul(fade(1.39, 1.23, p.y));
    const shoulder = fade(1.31, 1.48, p.y).mul(fade(1.62, 1.52, p.y)).mul(fade(0.08, 0.22, side));
    const elbow = fade(0.29, 0.408, side).mul(fade(0.55, 0.44, side));
    const pull = tsl.select(p.x.lessThan(0), this.bunch.x, this.bunch.y);
    const loose = max(waist, max(shoulder, elbow)).mul(pull.mul(0.42).add(0.88));
    const wind = sin(this.gust.x.mul(22).add(p.x.mul(36)).sub(p.z.mul(24))).mul(this.flap);
    const phase = p.y.mul(91).add(side.mul(35)).add(sin(p.z.mul(26).sub(p.x.mul(17))).mul(1.7)).add(wind.mul(0.58)).sub(pull.mul(side).mul(6));
    const fold = sin(phase).add(sin(phase.mul(1.53).sub(p.x.mul(81))).mul(0.47));
    const gather = fold.mul(loose);
    look.m.positionNode = positionLocal.add(normalLocal.mul(gather.mul(0.007).add(loose.mul(wind).mul(0.004))));
    look.albedo = look.albedo.mul(tsl.varying(gather.clamp(-1.3, 0.58)).mul(0.34).add(1));
    look.bump = vec3(look.bump.xy.add(tsl.varying(vec2(sin(phase), cos(phase)).mul(loose)).mul(0.13)), look.bump.z);
  }

  private hardGear(look: Look, env: Environment) {
    const { m, orm } = look;
    const { kit } = this.wing;
    const p = positionGeometry;
    const shell = fade(1.765, 1.79, p.y).mul(fade(0.66, 0.4, orm.g));
    const stripe = fade(0.024, 0.019, p.x.abs());
    const enamel = mix(vec3(0.033, 0.049, 0.062), kit.trim, stripe);
    const offset = p.y.sub(p.z.add(0.047).mul(-0.11).add(1.766)).abs();
    const band = fade(0.024, 0.019, offset).mul(fade(-0.142, -0.107, p.z));
    const braid = mix(vec3(0.014, 0.017, 0.022), kit.silk, fade(0.005, 0.002, offset.sub(0.012).abs()).mul(0.55));
    const hard = shell.mul(band.oneMinus());
    const packed = bootSnow(p);
    look.albedo = mix(mix(mix(look.albedo, enamel, shell), braid, band), SNOW.old, packed);
    look.reflection = mirroredSky(look.view, env).mul(hard).mul(0.019);
    m.clearcoatNode = hard.mul(0.86);
    m.clearcoatRoughnessNode = float(0.19);
    m.roughnessNode = mix(mix(orm.g, float(0.235), hard), float(0.74), packed);
    m.metalnessNode = orm.b.mul(packed.oneMinus());
  }

  private lee(normal: N) {
    return fade(-0.1, 0.45, normal.y.sub(normal.z).mul(Math.SQRT1_2));
  }

  private folds(map: THREE.Texture, metres: N) {
    const right = positionGeometry.x.greaterThan(0);
    const pull = right.select(this.bunch.y, this.bunch.x);
    const along = metres.y.oneMinus();
    const v = along.sub(FOLD.from).add(pull.sub(0.4).mul(0.014)).div(FOLD.long).clamp(0.01, 0.99);
    const cloth = texture(map, vec2(metres.x.div(RING), v.add(right.select(1, 0)).mul(0.5)));
    const elbow = fade(0.13, 0.02, along.abs());
    const taut = this.aloft.mul(0.3);
    const depth = pull.mul(0.5).add(0.5).mul(elbow.mul(0.45).add(0.55)).sub(taut.mul(elbow.oneMinus())).max(0.15);
    return { height: cloth.b.sub(0.5).mul(FOLD.deep).mul(depth), normal: cloth.xy.sub(0.5).mul(depth).mul(1.35) };
  }

  private finger() {
    const side = positionGeometry.x.sign();
    const p = positionGeometry.sub(vec3(side.mul(FIST.x), FIST.y, FIST.z));
    const across = vec3(side.mul(-0.1422), -0.0552, -0.9883);
    const up = vec3(side.mul(0.6537), 0.7445, -0.1356);
    const off = dot(p, across);
    const radial = p.sub(across.mul(off));
    const far = length(radial);
    const digit = fade(0.0195, 0.0235, off).mul(fade(0.052, 0.047, off)).mul(fade(0.06, 0.045, far));
    const tip = fade(0.012, -0.022, dot(p, up));
    return radial.div(far.max(0.001)).mul(digit).mul(tip).mul(tsl.select(side.greaterThan(0), this.lifted.y, this.lifted.x));
  }

  private ripple(metres: N) {
    const along = metres.y.oneMinus();
    const loose = fade(-0.2, -0.1, along).mul(fade(0.125, 0.07, along)).mul(this.flap).mul(this.aloft.mul(0.5).add(0.5));
    const gust = tsl.select(positionGeometry.x.greaterThan(0), this.gust.y, this.gust.x);
    const wave = (rise: number, turns: number, rate: number, size: number) => {
      const k = vec2(turns * TURN, rise);
      const phase = metres.x.mul(k.x).add(along.mul(rise)).add(gust.mul(rate));
      return { height: sin(phase).mul(size), slope: k.mul(cos(phase)).mul(size) };
    };
    const [long, short] = [wave(65, 1, 71, 0.0027), wave(139, -2, 123, 0.00066)];
    const swell = sin(along.mul(31).add(metres.x.mul(TURN)).add(gust.mul(23))).mul(0.4).add(0.6).mul(loose);
    return { height: long.height.add(short.height).mul(swell), slope: long.slope.add(short.slope).mul(swell) };
  }
}
