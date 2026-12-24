import * as THREE from 'three/webgpu';
import * as BufferGeometryUtils from 'three/addons/utils/BufferGeometryUtils.js';
import { lerp, mulberry, smoothstep } from '../../../core/math';
import { rebound, SNOW, tsl } from '../../../core/tsl';
import type { Environment } from '../../env';
import { snagged, vinyl } from './pad';
import { BUS, FOUNTAIN, SHED, spot } from '../../hurdles';
import type { Site } from '../../site';
import type { Station } from '../../track';

const { attribute, mix, positionGeometry, smoothstep: fade, texture, uv, vec2, vec3 } = tsl;

function surface(env: Environment, atlas: THREE.Texture) {
  const m = new THREE.MeshStandardNodeMaterial();
  const tint = attribute('color', 'vec4');
  const info = attribute('uv1', 'vec2');
  const tag = info.x;
  const is = (k: number) => tag.sub(k).abs().lessThan(0.25);
  const p = positionGeometry;
  const coord = p.xz.add(p.y.mul(vec2(0.27, 1.17)));
  const flow = p.xz.mul(4.8).add(p.y.mul(vec2(0.23, 0.51)));
  const detail = is(2).select(flow, coord.mul(2.1));
  const grain = texture(env.noise, detail).rgb;
  const dirt = texture(env.noise, coord.mul(vec2(0.76, 0.11))).r;
  const grime = fade(0.94, 0.12, p.y.add(dirt.mul(0.37))).mul(0.72);
  const soaked = fade(1.55, 0.1, p.y.add(dirt.sub(0.5).mul(1.85)));
  const foot = info.y.add(dirt.sub(0.5).mul(1.15));
  const board = texture(atlas, uv()).rgb.mul(dirt.mul(0.3).add(0.85));
  const grey = tsl.dot(board, vec3(0.24, 0.66, 0.1));
  const silver = fade(0.62, 0.95, dirt.mul(0.39).add(tint.b.mul(0.95)));
  const wood = mix(board, vec3(grey).mul(vec3(1.14, 1.16, 1.21)), silver.mul(0.91).add(0.08));
  const across = tsl.fract(tag.sub(3).mul(512)).sub(0.5).abs().mul(0.16);
  const below = info.y.sub(0.845).abs().min(info.y.sub(3.67).abs());
  const drip = fade(0.021, 0.005, across.add(grain.g.sub(0.5).mul(0.016))).mul(fade(0.18, 0, below)).mul(fade(0.88, 0.85, info.y).max(fade(3.43, 3.59, info.y)));
  const base = tint.rgb.pow(2.2);
  const marks = grain.g.mul(0.21).add(dirt.mul(0.09)).add(0.85);
  const chips = texture(env.noise, detail.mul(4.3)).rgb;
  const rimed = fade(0.3, -0.16, foot.add(grain.r.sub(0.5).mul(0.35))).mul(fade(0.3, 0.62, chips.r.mul(0.6).add(grain.b.mul(0.4))));
  const granite = grain.b.mul(0.21).add(chips.b.mul(0.75)).add(chips.g.mul(0.38)).add(dirt.mul(0.34)).add(0.15);
  const patina = fade(0.53, 0.76, dirt.mul(0.8).add(grain.g.mul(0.23)));
  const salt = fade(0.55, 0.73, chips.b).mul(patina).mul(0.58);
  const enamel = mix(base.mul(patina.mul(0.39).negate().add(1.11)), vec3(0.51, 0.49, 0.37), salt);
  const strapped = p.y.sub(1.191).abs().min(p.y.sub(2.229).abs());
  const pvc = vinyl(env, vec2(p.x, p.y).add(p.z.mul(vec2(0.9, 0.13))), fade(0.24, 0.03, strapped), p.y.sub(0.95), fade(-0.1, 0.1, p.x).mul(0.61));
  const print = fade(0.3, 0.5, base.g);
  const cracked = fade(0.6, 0.66, texture(env.noise, coord.mul(vec2(2.9, 1.7))).g.mul(0.6).add(chips.r.mul(0.4))).mul(fade(0.35, 0.6, pvc.broad.r)).mul(0.85);
  const padded = pvc.wear(mix(pvc.dye, vec3(0.58, 0.57, 0.53).mul(pvc.fine.r.mul(0.2).add(0.85)), print.mul(cracked.oneMinus())));
  const isPad = is(0).and(tint.r.greaterThan(0.7)).and(p.y.greaterThan(0.9));
  const dusted = snagged(tsl.normalWorldGeometry, p.y.sub(0.95), pvc.broad, pvc.fine);
  const paint = isPad.select(mix(padded, SNOW.old, dusted), is(5).select(mix(enamel, vec3(0.103, 0.064, 0.038), grime.mul(chips.r.mul(0.73).add(0.65))), base));
  const finish = is(6).select(granite, marks);
  const ripple = grain.rgb.sub(0.5).mul(0.24).add(chips.sub(0.5).mul(0.14));
  const crumpled = vec3(pvc.tilt.x, pvc.tilt.y, pvc.tilt.x.mul(0.4)).mul(isPad.select(0.9, 0));
  const normal = tsl.normalWorldGeometry.add(crumpled).add(ripple.mul(is(2).select(1, is(6).select(0.89, is(4).select(0.44, 0.13))))).normalize();
  const load = tsl.sin(p.x.mul(4.1).add(p.z.mul(2.3))).add(tsl.sin(p.z.mul(5.7).sub(p.x.mul(1.9)))).add(tsl.sin(p.x.mul(9.3).add(p.y.mul(3))).mul(0.5));
  m.positionNode = p.add(vec3(0, load.mul(0.034).mul(is(4).select(1, 0)), 0));
  m.normalNode = tsl.transformNormalToView(normal);
  const streak = grain.r.sub(0.5).mul(0.65).add(chips.g.sub(0.5).mul(0.33));
  const frost = fade(0.93, 1.126, p.y.add(streak.mul(0.144))).mul(fade(1.24, 1.08, p.y))
    .add(fade(2.056, 2.235, p.y.add(streak.mul(0.112))));
  const facing = tsl.dot(tsl.normalView, tsl.positionViewDirection).abs();
  const milk = fade(0.3, 0.95, facing.add(streak.mul(1.1))).mul(fade(0.2, 0.75, grain.b.add(chips.r.mul(0.3))));
  const ice = mix(mix(vec3(0.27, 0.29, 0.29), vec3(0.74, 0.77, 0.77), milk), SNOW.old, frost);
  const back = tsl.dot(env.sunDir, tsl.positionWorld.sub(tsl.cameraPosition).normalize()).max(0).pow(5);
  const through = env.sunColor.mul(vec3(0.25, 0.3, 0.31)).mul(back.mul(0.16));
  const wet = is(6).select(soaked.mul(0.52), 0);
  const boards = mix(tint.rgb.pow(1.73).mul(wood).mul(drip.mul(0.68).oneMinus()), SNOW.old.mul(0.55), rimed);
  m.colorNode = is(2).select(ice, is(3).select(boards, is(4).select(mix(SNOW.old, SNOW.fresh, grain.b), paint.mul(finish).mul(wet.oneMinus()))));
  m.aoNode = is(4).select(rebound(tint.a, tsl.float(0.9)), tint.a);
  m.emissiveNode = through.mul(is(2).select(facing.oneMinus().mul(0.75).add(0.18).mul(frost.oneMinus()).mul(streak.add(1)), 0));
  m.metalnessNode = is(1).select(0.81, 0);
  m.roughnessNode = is(1).select(0.29, is(2).select(frost.mul(0.31).add(0.13), is(5).select(0.42, is(7).select(0.72, isPad.select(pvc.rough, wet.negate().add(0.87))))));
  return m;
}

function windows(env: Environment) {
  const m = new THREE.MeshStandardNodeMaterial({ transparent: true, depthWrite: false });
  const edge = uv().sub(0.5).abs();
  const ice = texture(env.noise, uv().mul(1.72).add(positionGeometry.xz.mul(0.28))).rgb;
  const frost = fade(0.428, 0.555, edge.x.max(edge.y).add(ice.r.sub(0.53).mul(0.168)));
  m.colorNode = mix(vec3(0.011, 0.026, 0.042), vec3(0.8), frost.mul(ice.g.mul(0.6).add(0.37)));
  m.opacityNode = frost.mul(0.21).add(ice.g.mul(0.08)).add(0.7);
  m.envNode = env.mirror;
  m.roughnessNode = frost.mul(0.51).add(ice.g.mul(0.09)).add(0.093);
  return m;
}

function busPlates(coach: THREE.Mesh) {
  const canvas = new OffscreenCanvas(512, 240);
  const g = canvas.getContext('2d', { willReadFrequently: true })!;
  const rect = (x: number, y: number, w: number, h: number, r: number, color: string) => {
    g.fillStyle = color;
    g.beginPath();
    g.roundRect(x, y, w, h, r);
    g.fill();
  };
  const yellow = '#ffd243', ink = '#10191d';
  rect(0, 0, 512, 240, 0, yellow);
  rect(7, 7, 498, 226, 15, ink);
  rect(14, 14, 484, 212, 9, yellow);
  rect(49, 31, 414, 129, 19, ink);
  for (let i = 0; i < 5; i++) rect(64 + i * 80, 50, 64, i === 4 ? 95 : 49, 5, yellow);
  for (const x of [131, 338]) {
    rect(x - 43, 127, 86, 86, 43, yellow);
    rect(x - 35, 135, 70, 70, 35, ink);
  }
  for (const x of [63, 449]) for (const y of [27, 213]) rect(x - 7, y - 7, 14, 14, 7, '#ac9567');
  const random = mulberry(2990);
  const scratch = (color: string, width: number, reach: number) => {
    g.strokeStyle = color;
    g.lineWidth = width;
    g.beginPath();
    const x = random() * 512, y = random() * 240, a = random() * 0.9 - 0.3;
    g.moveTo(x, y);
    g.lineTo(x + Math.cos(a) * reach, y + Math.sin(a) * reach);
    g.stroke();
  };
  for (let i = 0; i < 26; i++) scratch(`rgba(126,112,86,${0.2 + random() * 0.5})`, 0.6 + random() * 1.6, 20 + random() * 90);
  for (let i = 0; i < 90; i++) {
    const x = random() * 512, r = 3 + random() ** 3 * 26;
    rect(x - r, 240 - random() ** 2 * 90 - r, r * 2, r * 1.4, r * 0.6, `rgba(84,68,48,${0.05 + random() * 0.1})`);
  }
  for (let i = 0; i < 70; i++) {
    const x = random() * 512, r = 4 + random() * 15;
    rect(x - r, random() * 7 - r * 0.8, r * 2, r * 1.5, r * 0.7, '#eef0ef');
  }
  const map = new THREE.CanvasTexture(canvas);
  map.colorSpace = THREE.SRGBColorSpace;
  const plates = new THREE.InstancedMesh(new THREE.BoxGeometry(1.96, 0.92, 0.047), new THREE.MeshStandardMaterial({ map, roughness: 0.58 }), 2);
  for (let i = 0; i < 2; i++) plates.setMatrixAt(i, new THREE.Matrix4().makeRotationZ(i ? -0.038 : 0.017).setPosition(i ? 4.45 : -4.45, 3.54, -0.277));
  plates.receiveShadow = plates.castShadow = true;
  coach.add(plates);
}

function fitPads(geo: THREE.BufferGeometry) {
  const { position, color, uv1 } = geo.attributes;
  for (let i = 0; i < position.count; i++) {
    const x = position.getX(i), y = position.getY(i), z = position.getZ(i);
    const tag = uv1.getX(i);
    const buckle = tag === 1 && Math.abs(Math.abs(x) - 0.693) < 0.06 && z > 0.53;
    if (tag !== 0 && !buckle) continue;
    const side = Math.sign(x);
    const u = Math.abs(x) - 0.973;
    const wrinkle = Math.sin(y * 16 + u * 9) * Math.sin(y * 8 - u * 14) * 0.008;
    position.setXYZ(i, side * (1.067 + u * 0.755), 1 + (y - 1) * 0.91 + side * u * 0.044, z + wrinkle);
    if (color.getX(i) > 0.84 && color.getY(i) < 0.4) {
      const rim = smoothstep(2.45, 2.52, y + wrinkle * 4);
      color.setXYZ(i, 0.82 + rim * 0.06, 0.22 + rim * 0.7, 0.14 + rim * 0.81);
    }
  }
  geo.computeBoundingSphere();
}

function fitCoach(geo: THREE.BufferGeometry) {
  const { position, color, uv1 } = geo.attributes;
  for (let i = 0; i < position.count; i++) {
    const y = position.getY(i), z = position.getZ(i);
    if (y < 1.24 || y > 3.14) continue;
    const snow = uv1.getX(i) === 4;
    if (snow) {
      const setback = 0.44 + 0.09 * Math.sin(position.getX(i) * 2.3);
      position.setZ(i, z - Math.max(z, 0) * setback);
    } else if (y >= 2.49 && y < 2.71 && uv1.getX(i) === 0) {
      color.setXYZ(i, 1, 0.655, 0.055);
      uv1.setX(i, 5);
    }
    position.setY(i, y + 0.26 * smoothstep(1.24, 2.29, y) * Math.min(1, Math.max(0, (3.1 - y) / 0.4)));
  }
  geo.computeBoundingSphere();
}

function fitPipes(fountain: THREE.Mesh) {
  const { geometry } = fountain;
  const { color, uv1 } = geometry.attributes;
  const index = geometry.index!;
  const keep: number[] = [];
  for (let i = 0; i < index.count; i += 3) {
    const v = index.getX(i);
    if (uv1.getX(v) !== 1 || color.getX(v) > 0.55) keep.push(v, index.getX(i + 1), index.getX(i + 2));
  }
  geometry.setIndex(keep);
  const lathe = (profile: number[][]) => new THREE.LatheGeometry(profile.map(([r, y]) => new THREE.Vector2(r, y)), 32);
  const flange = [[0, 0.1], [0.055, 0.1], [0.055, 0.03], [0.078, 0.026], [0.084, 0.018], [0.084, 0], [0.118, -0.004], [0.124, -0.012], [0.124, -0.1]];
  const nozzle = [[0.05, -0.03], [0.066, -0.03], [0.071, -0.024], [0.071, 0.02], [0.066, 0.028], [0.05, 0.034]];
  const spout = [[0.29, 1.66], [0.42, 1.673], [0.55, 1.703], [0.628, 1.69], [0.664, 1.64], [0.669, 1.585]].map(([r, y]) => new THREE.Vector3(r, y, 0));
  const parts = [0, 1, 2, 3].flatMap((k) => {
    const sag = [0, -0.05, 0.035, -0.02][k];
    return [
      lathe(flange).rotateZ(-Math.PI / 2).translate(0.325, 1.661, 0),
      new THREE.TubeGeometry(new THREE.CatmullRomCurve3(spout), 36, 0.049, 28),
      lathe(nozzle).translate(0.669, 1.606, 0),
    ].map((g) => g.rotateX(sag).rotateY(k * Math.PI / 2 + 0.081));
  });
  const pipes = BufferGeometryUtils.mergeGeometries(parts);
  const { count } = pipes.attributes.position;
  pipes.setAttribute('color', new THREE.BufferAttribute(new Float32Array(Array.from({ length: count }, () => [0.44, 0.325, 0.216, 0.8]).flat()), 4));
  pipes.setAttribute('uv1', new THREE.BufferAttribute(new Float32Array(Array.from({ length: count }, () => [1, 0]).flat()), 2));
  const mesh = new THREE.Mesh(pipes, fountain.material);
  mesh.castShadow = mesh.receiveShadow = true;
  fountain.add(mesh);
}

function anchor(site: Site, line: Station[], s: number, offset: number) {
  const { x, z, heading: h } = spot(line, s, offset);
  return { x, z, h, y: site.field.height(x, z) };
}

function fitBarn(site: Site, line: Station[], barn: THREE.Mesh) {
  const a = anchor(site, line, SHED.s, SHED.centre);
  const b = anchor(site, line, SHED.s + SHED.length, SHED.centre);
  const roof = Math.max(a.y, b.y);
  const p = barn.geometry.attributes.position;
  for (let i = 0; i < p.count; i++) {
    const u = p.getX(i), y = p.getY(i), t = -p.getZ(i) / SHED.length;
    const x = lerp(a.x + Math.cos(a.h) * u, b.x + Math.cos(b.h) * u, t);
    const z = lerp(a.z + Math.sin(a.h) * u, b.z + Math.sin(b.h) * u, t);
    const gate = lerp(a.y, b.y, t);
    const floor = y < 1 ? site.field.height(x, z) : gate;
    const level = lerp(floor, roof, smoothstep(SHED.door, SHED.eaves + 0.61, y));
    const info = barn.geometry.attributes.uv1;
    if (info.getX(i) === 3) info.setX(i, 3 + t * 100 / 512);
    info.setY(i, y);
    p.setXYZ(i, x - a.x, y + level - roof, z - a.z);
  }
  barn.position.set(a.x, roof, a.z);
  barn.geometry.computeVertexNormals();
  barn.geometry.computeBoundingBox();
  barn.geometry.computeBoundingSphere();
}

export function built(site: Site, group: THREE.Group, models: Map<string, THREE.Mesh>, atlas: THREE.Texture, env: Environment) {
  const solid = surface(env, atlas);
  const line = site.course.points.map<Station>((p) => [p.x, p.z, p.y, p.s]);
  const bus = anchor(site, line, BUS.s, BUS.centre);
  const stone = anchor(site, line, FOUNTAIN.s, FOUNTAIN.centre);
  for (const [name, mesh] of models) {
    const glass = name === 'glass';
    if (glass || name === 'coach') fitCoach(mesh.geometry);
    if (name === 'fountain') fitPads(mesh.geometry);
    mesh.material = glass ? windows(env) : solid;
    if (name === 'fountain') fitPipes(mesh);
    mesh.castShadow = !glass;
    mesh.receiveShadow = true;
    if (name === 'barn') fitBarn(site, line, mesh);
    else {
      const { x, y, z, h } = name === 'fountain' ? stone : bus;
      mesh.position.set(x, y, z);
      mesh.rotation.y = -h - (name === 'fountain' ? 0 : BUS.yaw);
    }
    group.add(mesh);
  }
  const coach = models.get('coach')!;
  busPlates(coach);
  const light = coach.localToWorld(new THREE.Vector3(2.035, 2.168, 1.052));
  site.seeds.push({ x: light.x, y: light.y, z: light.z, yaw: 0, width: 0.26, height: 0.26, kind: 'lamp', owner: -1 });
}
