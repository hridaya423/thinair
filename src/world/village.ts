import * as THREE from 'three/webgpu';
import * as BufferGeometryUtils from 'three/addons/utils/BufferGeometryUtils.js';
import { removed } from './course/piste';
import { dither, rebound, SNOW, tsl, type N } from '../core/tsl';
import type { Environment } from './env';
import { BALCONY, type VillageData } from './ground';
import type { LampSeed } from './lamps';
import { PATCH, ROOF, STEEP } from './patches';
import { unpack } from './parcel';
import { mirrored } from './rays';
import { Scatter, type ScatterView } from './scatter';
import type { Shell } from './shell';
import { SnowLight } from './snowlight';
import { fixtures } from './fixtures';
import { cordwood, DOORS, garageDoor, settleSnow } from './villageparts';
import { surroundings } from './surround';
import { CHOP, CRUST, WIND, type Terrain } from './terrain';
import { WIND_DIR } from './wind';
import { chimneySteam } from './steam';

const {
  abs, attribute, cameraPosition, clamp, cos, cross, dFdx, dFdy, dot, faceDirection, float, floor, fract, fwidth, int, length, max, mix, normalize, normalGeometry,
  normalWorldGeometry, positionGeometry, positionWorld, select, sin, smoothstep, step, texture, transformNormalToView, uv, varying, vec2, vec3, vec4,
} = tsl;

interface CladMaps {
  albedo: THREE.DataArrayTexture;
  normal: THREE.DataArrayTexture;
  snow: THREE.DataArrayTexture;
  noise: THREE.Texture;
}

const ROUGH = [0.86, 0.76, 0.72, 0.9, 0.88, 0.62, 0.74, 0.84];
const BOARDS = 15;
const COURSE = 3 / 23;
const STOREY = 2.8;
const WOOD = [1, 1, 1, 0, 0, 1, 1, 1];
const METAL = ['metal', 'zinc'];
const STRIDE = 24;
const AGED = 0.73;
const HONEY = vec3(0.46, 0.2, 0.068);
const FADED = vec3(0.36, 0.235, 0.145);
const TANNED = 0.45;
const WINDWARD = vec2(...WIND_DIR);

type Surfaces = VillageData & { materials: Record<string, { texture?: string }> };

export const CASTERS = 1;

export class Village {
  readonly group = new THREE.Group();
  private readonly kit: Scatter;
  private readonly horizon: Scatter;

  constructor(
    data: VillageData,
    shell: Shell,
    kit: Map<string, THREE.Object3D>,
    kitItems: Float32Array,
    private readonly maps: CladMaps,
    private readonly env: Environment,
    private readonly terrain: Terrain,
    far: number,
  ) {
    const materials = { wall: this.wall(), roofsnow: this.snow() };
    const caster = new THREE.MeshBasicNodeMaterial({ side: THREE.DoubleSide });
    for (const [kind, parcel] of shell.blocks) {
      const mesh = new THREE.Mesh(unpack(parcel), kind === 'caster' ? caster : materials[kind]);
      // Each block spans a long street. The bounding sphere can touch
      // every shadow cascade even when the entire street is behind us.
      if (kind === 'roofsnow') settleSnow(mesh.geometry, terrain.field);
      else mesh.geometry.computeBoundingBox();
      const extent = mesh.geometry.boundingBox!;
      mesh.intersectsFrustum = (frustum) => frustum.intersectsBox(extent);
      if (kind === 'caster') {
        mesh.castShadow = true;
        mesh.layers.set(CASTERS);
      } else mesh.receiveShadow = true;
      this.group.add(mesh);
    }

    const names = Object.keys(data.modules).filter((name) => data.modules[name].count);
    const n = Object.values(data.modules).reduce((sum, m) => sum + m.count, 0);
    const place = new Float32Array(n * 4);
    const extra = new Float32Array(n * 4);
    const kind = new Uint8Array(n);
    names.forEach((name, k) => kind.fill(k, data.modules[name].offset, data.modules[name].offset + data.modules[name].count));
    for (let i = 0; i < n; i++) {
      place.set(kitItems.subarray(i * 8, i * 8 + 4), i * 4);
      extra.set(kitItems.subarray(i * 8 + 4, i * 8 + 8), i * 4);
    }
    const silver = new Set(data.buildings.filter(({ rand }) => (Math.round(rand * 255) / 255 * 53.7) % 1 >= AGED).map(({ id }) => id));
    for (let j = 2; j < extra.length; j += 4) if (silver.has(extra[j])) extra[j] *= -1;
    const shape = (name: string, lod: number) => name.startsWith('win') ? ledged(merged(kit.get(`${name}_lod${lod}`)!, data as Surfaces)) : merged(kit.get(`${name}_lod${lod}`)!, data as Surfaces);
    const shapes = names.map((name) => {
      const first = shape(name, 0);
      return [first, ['prop_towel', 'prop_skis', 'prop_planter', 'prop_dish'].includes(name) ? first : shape(name, 1)];
    });
    const railed = names.map((name, k) => (BALCONY.test(name) || name === 'chimney' || name === 'dormer' ? k : -1)).filter((k) => k >= 0);
    const some = railed.flatMap((k) => Array.from({ length: data.modules[names[k]].count }, (_, i) => data.modules[names[k]].offset + i));
    const distant = { place: new Float32Array(some.length * 4), extra: new Float32Array(some.length * 4), kind: new Uint8Array(some.length) };
    some.forEach((from, to) => {
      distant.place.set(place.subarray(from * 4, from * 4 + 4), to * 4);
      distant.extra.set(extra.subarray(from * 4, from * 4 + 4), to * 4);
      distant.kind[to] = railed.indexOf(kind[from]);
    });
    const skyline = railed.map((k) => [BALCONY.test(names[k]) ? silhouette(shapes[k][1]) : shapes[k][1]]);
    balconies(names, shapes, kind, place, extra, shape);
    belongings(names, shapes, kind, place, data.cladding);
    fixtures(names, shapes, kind, place);
    const reach = fittingBounds(shapes, kind, extra);
    this.kit = new Scatter({ place, extra, kind, reach }, shapes, this.fittings(false), [far * 0.24, far], [420, 2600], 1);
    const limits = fittingBounds(skyline, distant.kind, distant.extra);
    this.horizon = new Scatter({ ...distant, reach: limits }, skyline, this.fittings(true), [2200], [6500], 0, [far - STRIDE]);
    this.group.add(this.kit.group, this.horizon.group);
    this.horizon.group.add(chimneySteam(data.modules.chimney, kitItems, env, terrain));
  }

  private shade(m: THREE.MeshStandardNodeMaterial) {
    const beyond = this.terrain.sunlitFar(positionWorld.add(this.env.sunDir.mul(3.8)));
    (m as N).sunlightNode = tsl.Fn(([shadow]: N[]) => shadow.mul(this.terrain.sunlit(positionWorld)).mul(beyond));
    return m;
  }

  private wall() {
    const m = new THREE.MeshStandardNodeMaterial({ metalness: 0 });
    const { noise } = this.maps;
    const c = tsl.vertexColor();
    const layer = int(c.b.mul(8).add(0.35));
    const at = uv();
    const marks = attribute('uv1', 'vec2');
    const wood = tsl.array(WOOD.map((w) => float(w))).element(layer) as N;
    const plaster = step(abs(c.b.mul(8).sub(3)), 0.4);
    const bay = floor(at.x.div(3)).add(floor(c.g.mul(97)));
    const stain = texture(noise, at.div(vec2(9, 23)).add(c.g.mul(7))).rg as N;
    const drifting = stain.sub(0.5).mul(5.2);
    const smooth = at.add(drifting.mul(plaster));
    const laid = smooth.add(vec2(0, floor(fract(sin(bay.mul(12.99)).mul(437.5)).mul(23)).mul(COURSE).mul(plaster.oneMinus())));
    const scanned = texture(this.maps.albedo, laid.div(3)).depth(layer).rgb as N;
    const packed = this.packed(laid, layer);
    const broad = stain.r;
    const plank = packed.z.mul(2.3).add(floor(at.x.div(3)).mul(0.37));
    const run = texture(noise, vec2(mix(at.x.div(3.7), plank.add(at.x.div(31)), wood), at.y.div(13)).add(c.g.mul(3))).g as N;
    const high = marks.x;
    const sheltered = smoothstep(1.5, 0.2, c.a.mul(4));
    const boarded = step(0.5, layer);
    const single = this.board(packed.z, at, c.g);
    const board = mix(0.5, this.blurred(single, at), mix(0.5, 1, boarded));
    const weather = this.south(normalWorldGeometry).mul(0.5).add(broad.mul(0.35)).add(run.mul(0.35)).add(c.g.mul(0.2)).add(c.a.mul(0.14)).sub(sheltered.mul(0.5));
    const away = this.away();
    const lot = fract(c.g.mul(53.7));
    const aged = step(AGED, lot);
    const tanned = step(TANNED, lot).mul(aged.oneMinus());
    const near = mix(vec3(1.12, 1.04, 0.9), vec3(0.7, 0.72, 0.76), lot);
    const patch = mix(0.5, this.blurred(fract(single.mul(6.7)), at), boarded);
    const sawn = this.timber(scanned, board, mix(weather, aged, away));
    const planks = mix(sawn, dot(sawn, vec3(0.21, 0.72, 0.07)).mul(vec3(1.28, 0.96, 0.62)), patch.mul(0.65)).mul(patch.mul(0.4).add(0.8)).mul(mix(near, vec3(0.95), away.mul(aged))).mul(tanned.mul(0.38).oneMinus());
    const faded = this.larch(planks, patch, layer, at, high, weather);
    const kept = mix(vec3(1), vec3(0.5, 0.39, 0.32), sheltered.mul(run.mul(0.5).add(0.5)));
    const exposed = smoothstep(0.35, 0.75, run.mul(0.55).add(broad.mul(0.3)).add(this.south(normalWorldGeometry).mul(0.2)).add(c.a.mul(0.12))).mul(sheltered.oneMinus());
    const toned = mix(scanned, mix(faded, this.honey(scanned, broad, patch).mul(mix(vec3(1), vec3(0.62, 0.53, 0.5), tanned)), away.mul(aged.oneMinus())), wood);
    const drip = texture(noise, vec2(at.x.div(0.55), at.y.div(5)).add(c.g.mul(5))).g as N;
    const caked = texture(noise, at.div(vec2(5.3, 3.1))).r as N;
    const rain = smoothstep(0.5, 0.85, run.mul(0.6).add(broad.mul(0.4))).mul(sheltered.mul(0.7).oneMinus());
    const splash = smoothstep(1.5, 0.2, high.add(caked.sub(0.5).mul(1.6)));
    const sill = marks.y.mul(smoothstep(0.24, 0.72, drip.add(marks.y.mul(0.36))));
    const leak = smoothstep(0.6, 0.78, drip.mul(0.7).add(broad.mul(0.3))).mul(smoothstep(0.1, 0.9, c.a)).mul(wood.mul(0.2).oneMinus());
    const wept = smoothstep(0.5, 0.72, drip.mul(0.75).add(broad.mul(0.25))).mul(smoothstep(0.62, 0.12, c.a.add(run.mul(0.25)))).mul(step(0.35, fract(c.g.mul(17.3))));
    const rusted = sill.mul(smoothstep(0.5, 0.72, broad.mul(0.5).add(drip.mul(0.5)))).mul(plaster.mul(0.5).add(0.3));
    const veins = caked.sub(0.5);
    const crack = smoothstep(1.1, 0.3, abs(veins).div(fwidth(veins).max(0.00001))).mul(smoothstep(0.009, 0.003, fwidth(at.x))).mul(smoothstep(0.5, 0.62, caked.mul(0.5).add(broad.mul(0.5)))).mul(plaster).mul(0.5);
    const pale = dot(toned, vec3(0.21, 0.72, 0.07)).mul(vec3(1.5, 1.42, 1.32));
    const bleached = mix(toned, mix(toned, pale, exposed.mul(0.2).max(splash.mul(0.5)).mul(away.oneMinus())).mul(kept), wood);
    let soiled = mix(mix(bleached.mul(crack.oneMinus()), toned.mul(vec3(0.56, 0.57, 0.53)), rain.mul(0.55).max(leak.mul(0.8)).max(wept.mul(0.75)).max(sill.mul(wood.mul(away.oneMinus()).mul(0.7).add(0.2))).add(splash.mul(plaster).mul(0.2)).min(0.8)), vec3(0.24, 0.12, 0.06), rusted);
    const rime = smoothstep(0.52, 0.6, caked.mul(0.4).add(drip.mul(0.6)).add(smoothstep(0.4, 0, high).mul(0.35)).sub(0.2)).mul(smoothstep(0.5, 0.15, high)).mul(marks.y.oneMinus());
    const zinc = step(0.62, normalWorldGeometry.y).mul(step(abs(high.sub(0.75)), 0.001));
    const cell = vec2(at.x.div(3.2), at.y.div(2.8));
    const room = fract(sin(dot(floor(cell), vec2(12.99, 78.23)).add(floor(c.g.mul(255).add(0.5)).mul(0.357))).mul(437.58));
    const within = abs(fract(cell).sub(vec2(0.5, 0.54))), blur = fwidth(at.x).div(3.2).add(0.02);
    const merged = smoothstep(0.12, 0.4, blur);
    const glazed = mix(smoothstep(blur.add(0.27), float(0.27).sub(blur), within.x).mul(smoothstep(blur.add(0.24), float(0.24).sub(blur), within.y)), 0.26, merged).mul(step(room, 0.88)).mul(smoothstep(0.16, 0.42, fwidth(at.x))).mul(smoothstep(1, 3, high));
    const lined = mix(smoothstep(blur.add(0.07), float(0.07).sub(blur).max(0), abs(fract(cell.y).sub(0.1))), 0.14, merged).mul(smoothstep(0.16, 0.42, fwidth(at.x))).mul(smoothstep(1, 3, high));
    const inside = fract(room.mul(7.7));
    const view = mix(mix(vec3(0.03, 0.036, 0.045), vec3(0.17, 0.2, 0.24), step(0.38, inside)), vec3(0.42, 0.4, 0.35), step(0.7, inside));
    const loaded = mix(smoothstep(blur.add(0.045), float(0.045).sub(blur).max(0), abs(fract(cell.y).sub(0.21))), 0.09, merged).mul(step(0.3, fract(room.mul(17.9))));
    soiled = mix(mix(soiled, view, glazed.mul(0.8)), soiled.mul(0.4), lined.mul(0.75));
    soiled = mix(soiled, SNOW.old, loaded.mul(smoothstep(0.16, 0.42, fwidth(at.x))).mul(smoothstep(1, 3, high)).mul(0.42));
    const sheet = step(0.72, fract(c.g.mul(29.3)));
    const shakes = mix(scanned.mul(vec3(0.62, 0.5, 0.42)), vec3(0.17, 0.175, 0.18), sheet).mul(broad.mul(0.7).add(0.45));
    const residue = smoothstep(0.56, 0.66, caked.mul(0.6).add(drip.mul(0.4)));
    m.colorNode = vec4(mix(mix(soiled, SNOW.old, rime), mix(shakes, SNOW.old, residue), zinc), 1);
    m.normalNode = transformNormalToView(relief(positionWorld, normalWorldGeometry, at, embossed(packed)));
    m.roughnessNode = mix(mix(tsl.array(ROUGH.map((r) => float(r))).element(layer), 0.82, rime), mix(0.34, 0.85, residue), zinc);
    m.aoNode = c.r.mul(smoothstep(0, 0.38, c.a).mul(0.5).add(0.5)).mul(smoothstep(0, 0.8, high).mul(0.45).add(0.55));
    return this.shade(m);
  }

  private packed(at: N, layer: N) {
    const raw = texture(this.maps.normal, at.div(3)).depth(layer).xyz as N;
    const board = mix(raw.z.mul(BOARDS).round().div(BOARDS), raw.z, smoothstep(0.035, 0.06, fwidth(at.x)));
    return vec3(raw.xy, board).mul(2).sub(1);
  }

  private board(own: N, at: N, house: N) {
    const cell = floor(at.div(vec2(3, 3.9)).add(vec2(0, own.mul(1.81))));
    const shift = fract(sin(dot(cell, vec2(12.99, 78.23)).add(house.mul(37))).mul(437.58));
    return abs(fract(own.mul(0.5).add(0.5).add(shift)).mul(2).sub(1));
  }

  private blurred(own: N, at: N) {
    return mix(own, 0.5, smoothstep(0.035, 0.08, fwidth(at.x)));
  }

  private larch(planks: N, patch: N, layer: N, at: N, high: N, weather: N) {
    const golden = step(abs(float(layer).sub(4)).sub(2).abs(), 0.4);
    const worn = smoothstep(9, 0, high).mul(0.3).add(weather.mul(0.25)).add(patch.mul(-0.55)).add(0.5).clamp(0, 0.8);
    const grey = dot(planks, vec3(0.21, 0.72, 0.07)).mul(vec3(1.12, 0.98, 0.84));
    const width = fwidth(at.y).max(0.012);
    const nailed = smoothstep(width, 0, abs(fract(at.y.div(STOREY)).sub(0.5)).mul(STOREY)).mul(float(0.02).div(width).min(1)).mul(0.6);
    return mix(planks, grey, worn.mul(golden)).mul(nailed.mul(golden).oneMinus());
  }

  private south(n: N) {
    return n.z.mul(0.5).add(0.5);
  }

  private away() {
    return smoothstep(45, 200, varying(length(positionWorld.sub(cameraPosition))));
  }

  private honey(boards: N, stain: N, patch: N) {
    return mix(HONEY, FADED, stain.mul(0.7).add(patch.mul(0.7)).sub(0.2).clamp(0, 1)).mul(patch.mul(0.5).add(0.75)).mul(dot(boards, vec3(0.21, 0.72, 0.07)).mul(1.5).add(0.45)).mul(stain.mul(0.5).add(0.75));
  }

  private timber(scanned: N, board: N, weather: N) {
    const silver = vec3(1.35, 1.22, 1.04).mul(dot(scanned, vec3(0.21, 0.72, 0.07)));
    const larch = scanned.mul(vec3(1, 1.1, 1.16));
    return mix(larch, silver, smoothstep(0.62, 1.2, weather.add(board.mul(0.2))).mul(0.85)).mul(board.mul(0.4).add(0.8));
  }

  private snow() {
    const m = new THREE.MeshStandardNodeMaterial({ metalness: 0 });
    const { env } = this;
    const world = positionWorld;
    const c = tsl.vertexColor();
    const near = smoothstep(90, 10, length(world.sub(cameraPosition)));
    const d2 = texture(this.maps.snow, world.xz.add(world.y.mul(0.7)).div(13)).depth(WIND) as N;
    const drifted = step(0.7, c.b);
    const path = drifted.mul(step(c.a, 0.97));
    const packed = smoothstep(0.78, 0.98, c.b);
    const thawed = packed.mul(c.g.oneMinus());
    const cut = clamp(c.b.mul(2), 0, 1).mul(drifted.oneMinus());
    const n = normalWorldGeometry;
    const along = world.x.add(world.z);
    const wobble = texture(this.maps.noise, vec2(along.div(9), world.y.div(3))).rg as N;
    const height = uv().x.add(wobble.x.sub(0.5).mul(0.16));
    const layer = (at: number, thin: number) => smoothstep(thin, thin * 0.35, abs(height.sub(at)));
    const seam = layer(0.13, 0.058).max(layer(0.38, 0.039).mul(wobble.y.mul(1.6).min(1))).max(layer(0.55, 0.03).mul(0.8)).mul(cut);
    const mid = smoothstep(420, 60, length(world.sub(cameraPosition)));
    const smooth = drifted.lessThan(0.5).and(cut.lessThan(0.02));
    const wx = dFdx(world), wy = dFdy(world);
    const sampled = (map: THREE.Texture, lift: number, span: number, layer: number, shift = 0) => (texture(map, world.xz.add(world.y.mul(lift)).div(span).add(shift)).depth(layer)
      .grad(wx.xz.add(wx.y.mul(lift)).div(span), wy.xz.add(wy.y.mul(lift)).div(span)) as N).rgb;
    const grains = tsl.Fn(() => {
      const [first, second, third] = [vec3(0.5).toVar(), vec3(0.5).toVar(), vec3(0.5).toVar()];
      tsl.If(smooth, () => {
        first.assign(sampled(this.terrain.tracks.relief, 0, PATCH, ROOF));
        second.assign(sampled(this.terrain.tracks.relief, 0, PATCH * 4.3, ROOF));
      }).Else(() => {
        first.assign(sampled(this.maps.snow, 0.4, 2.1, CRUST));
        second.assign(sampled(this.maps.snow, 0.5, 5.3, WIND));
        third.assign(sampled(this.maps.snow, 0.6, 5.7, CHOP, 0.23));
      });
      return tsl.mat3(first, second, third);
    })().toVar() as N;
    const [ripples, banks, mound] = [0, 1, 2].map((k) => grains.element(k) as N);
    const [crust, swell] = [ripples, banks].map((v) => tsl.select(smooth, vec3(0.5), v) as N);
    const detail = drifted.max(cut.mul(0.47)).mul(0.9).add(0.1);
    const above = attribute('clearance', 'float');
    const rim = smoothstep(0.55, 0.04, above).mul(drifted).mul(packed.mul(0.7).oneMinus());
    const heap = mix(float(1), mound.b.mul(0.5).add(crust.b.mul(near).mul(0.2)).add(0.45).min(1), mid.mul(detail));
    const grime = smoothstep(0.95, 0.5, c.r.add(wobble.y.sub(0.5).mul(0.35))).mul(drifted).mul(rim.mul(0.85).oneMinus()).mul(0.8);
    const tilt = crust.rg.sub(0.5).mul(near).add(swell.rg.sub(0.5).mul(mid)).add(mound.rg.sub(0.5).mul(mid)).mul(detail).add(d2.rg.sub(0.5).mul(detail.add(0.28)));
    const flat = world.xz.add(world.y.mul(vec2(0.6, 0.45)));
    const ex = dFdx(flat), ey = dFdy(flat);
    const lightward = normalize(env.sunDir.xz.add(1e-5));
    const trodden = tsl.Fn(() => {
      const out = vec4(0).toVar();
      tsl.If(drifted.greaterThan(0.5).and(length(world.sub(cameraPosition)).lessThan(45)), () => {
        const chop = (p: N) => texture(this.maps.snow, p.div(4.6)).depth(CHOP).grad(ex.div(4.6), ey.div(4.6)) as N;
        const downwind = (p: N) => vec2(dot(p, WINDWARD).div(3.1), dot(p, vec2(WINDWARD.y.negate(), WINDWARD.x)).div(1.15));
        const ripple = (texture(this.maps.snow, downwind(flat)).depth(WIND).grad(downwind(ex), downwind(ey)) as N).rg.sub(0.5);
        const lump = chop(flat);
        const cast = chop(flat.add(lightward.mul(0.06))).b.sub(lump.b);
        const blown = vec2(ripple.x.mul(WINDWARD.x.mul(0.37)).sub(ripple.y.mul(WINDWARD.y)), ripple.x.mul(WINDWARD.y.mul(0.37)).add(ripple.y.mul(WINDWARD.x)));
        const fade = smoothstep(45, 22, length(world.sub(cameraPosition)));
        out.assign(vec4(lump.rg.sub(0.5).mul(2.1).add(blown.mul(0.9)), lump.b.sub(0.47), smoothstep(0.02, 0.2, cast)).mul(fade));
      });
      return out;
    })().toVar();
    const flatness = smoothstep(0.55, 0.85, n.y).mul(drifted.oneMinus()).mul(cut.oneMinus());
    const crusted = ripples.xy.sub(0.5).mul(0.3).add(banks.yx.sub(0.5).mul(vec2(1, -1)).mul(0.28)).mul(2 * STEEP).mul(flatness).mul(smoothstep(0.3, 0.7, wobble.y).mul(0.75).add(0.25));
    const raked = dot(trodden.xy, lightward).mul(1.1).add(trodden.z.mul(0.5)).sub(dot(crusted, lightward).mul(0.4)).clamp(-0.6, 0.4);
    const rut = abs(uv().y).sub(0.175);
    const width = fwidth(uv().y);
    const footprint = smoothstep(0.28, 0.09, width).mul(smoothstep(0.01, 0.18, c.a)).mul(drifted.oneMinus());
    const groove = smoothstep(width.mul(0.42).add(0.079), 0.014, abs(rut)).mul(footprint);
    const carve = vec2(0.38, 0.925).mul(tsl.sign(uv().y)).mul(rut.mul(-8)).mul(groove);
    const melt = c.g.oneMinus().mul(drifted.oneMinus());
    const clean = mix(SNOW.old, SNOW.fresh, d2.b);
    m.colorNode = vec4(mix(mix(mix(mix(clean, vec3(0.55, 0.62, 0.68), seam.mul(0.62)), vec3(0.62, 0.74, 0.8), melt.mul(0.7)), vec3(0.55, 0.52, 0.47), grime.mul(0.5)).mul(mix(vec3(1), vec3(0.8, 0.85, 0.88), rim.mul(mound.b.mul(0.7).add(0.6)).min(1))).mul(mix(vec3(1), mix(vec3(0.72, 0.68, 0.62), vec3(0.91, 0.9, 0.87), path).mul(crust.b.mul(0.5).add(0.75)), packed.mul(path.mul(mound.b.oneMinus()).mul(0.7).oneMinus()))), vec3(0.085, 0.07, 0.055), thawed), 1);
    const settled = mix(n, this.terrain.sampleNormal(world.xz), rim.mul(0.8));
    const turned = clamp(dot(settled.xz, normalize(env.sunDir.xz.add(1e-5))), -0.35, 0.35).mul(drifted).mul(1.4).add(1);
    m.normalNode = transformNormalToView(normalize(settled.add(vec3(tilt.x.add(carve.x).add(trodden.x.mul(0.6)).sub(crusted.x), seam.mul(-0.4), tilt.y.add(carve.y).add(trodden.y.mul(0.6)).sub(crusted.y)))));
    m.roughnessNode = mix(float(0.82), 0.24, melt);
    m.aoNode = rebound(mix(mix(c.r, 1, path.mul(0.75)).mul(heap), this.terrain.openness(world.xz).sky.mul(mix(1, heap, 0.7)), rim).mul(groove.mul(0.4).oneMinus()), float(0.9)).mul(turned).mul(raked.mul(0.6).add(1));
    m.emissiveNode = this.terrain.throughSnow(cut.mul(0.4).max(melt));
    const thin = above.sub(crust.b.mul(0.5).add(mound.b.mul(0.5)).sub(0.3).max(0).mul(0.2));
    m.maskNode = drifted.lessThan(0.5).or(packed.greaterThan(path.mul(mound.b).mul(0.9).add(0.3))).or(smoothstep(0, 0.15, thin.add(trodden.z.mul(0.12)).add(path.mul(0.06))).greaterThan(dither(env.frame)));
    (m as N).setupLightingModel = () => new SnowLight(env.sunColor, raked.mul(1.5).add(1).sub(trodden.w.mul(0.8)).max(0.06));
    return this.shade(m);
  }

  private glazing(glass: N, out: N, own: N) {
    const { env } = this;
    const snow = env.ambientUp.add(env.sunColor.mul(env.sunDir.y.max(0)).mul(0.5)).mul(0.85 / Math.PI);
    return surroundings((dir, rough) => {
      const sky = env.skyRadiance(normalize(vec3(dir.x, dir.y.max(0.02), dir.z)));
      return mix(mirrored(dir, out, own, rough, glass, env.frame, () => mix(snow, sky, smoothstep(-0.05, 0.06, dir.y))).mul(mix(1, 3, glass.mul(dot(dir, out).clamp(0, 1)))), env.around(dir).div(Math.PI), smoothstep(0.16, 0.5, rough));
    });
  }

  private fittings(distant: boolean) {
    const m = new THREE.MeshStandardNodeMaterial({ side: THREE.DoubleSide });
    const { noise } = this.maps;
    const place = attribute('place', 'vec4');
    const extra = attribute('extra', 'vec4');
    const paint = attribute('paint', 'vec4');
    const spot = attribute('spot', 'vec4');
    const c = cos(place.w);
    const s = sin(place.w);
    const turn = (v: N) => vec3(v.x.mul(c).add(v.z.mul(s)), v.y, v.z.mul(c).sub(v.x.mul(s)));
    const pile = step(0.7, paint.g).mul(step(spot.z, -0.5)).mul(smoothstep(-0.02, 0.15, positionGeometry.y)).mul(smoothstep(0.42, 0.22, positionGeometry.y));
    const depth = sin(positionGeometry.x.mul(2.9).add(extra.w.mul(22))).mul(0.021).add(extra.w.mul(0.083)).sub(0.018);
    const lot = (k: number) => fract(sin(extra.w.mul(k).add(place.y)).mul(437.58));
    const kept = step(sin(place.w).mul(-0.9).add(cos(place.w).mul(0.44)).mul(0.25).add(0.42), lot(91.7));
    const span = lot(57.3).mul(0.72).add(0.28);
    const sill = step(1.5, paint.b);
    const heaped = vec3(positionGeometry.x.mul(span).add(lot(33.1).sub(0.5).mul(span.oneMinus()).mul(1.2)), positionGeometry.y.add(paint.b.sub(2).mul(lot(21.9).mul(1.5).sub(0.65).add(positionGeometry.x.mul(lot(63.7).sub(0.5)).mul(2.4)).max(-0.9))), positionGeometry.z.mul(lot(77.7).mul(0.3).add(0.75))).mul(vec3(1, 1, kept));
    m.positionNode = turn(mix(positionGeometry, heaped, sill).mul(vec3(extra.x, extra.y, 1))).add(place.xyz).add(vec3(0, pile.mul(depth), 0));
    const n = normalize(varying(turn(normalGeometry))).mul(faceDirection);
    const tint = varying(paint);
    const traits = varying(vec4(spot.z, fract(extra.w.mul(0.618).add(abs(extra.z).mul(0.37))), fract(abs(extra.z).mul(0.7548)), spot.w));
    const aged = varying(step(extra.z, 0));
    const [kind, own, house, open] = [traits.x, traits.y, traits.z, abs(traits.w)];
    const layer = int(max(kind, 0).add(0.5));
    const wooden = step(-0.5, kind);
    const timbered = tsl.array(WOOD.map((w) => float(w))).element(layer) as N;
    if (distant) {
      const rail = mix(mix(HONEY, FADED, own).mul(0.8), vec3(0.3, 0.27, 0.23), aged);
      m.colorNode = vec4(mix(tint.rgb, mix(vec3(0.3), rail, timbered), wooden), 1);
      m.normalNode = transformNormalToView(n);
      m.aoNode = open;
      m.roughness = 0.92;
      return this.shade(m);
    }
    const at = varying(spot.xy).add(vec2(house.mul(5), own.mul(0.4)));
    const scanned = texture(this.maps.albedo, at.div(3)).depth(layer).rgb as N;
    const packed = this.packed(at, layer);
    const broad = texture(noise, positionWorld.xz.add(positionWorld.y).div(vec2(7, 11))).r as N;
    const down = smoothstep(-0.2, -0.75, n.y);
    const board = this.blurred(this.board(packed.z, vec2(at.x, 0), own), at);
    const seep = texture(noise, at.div(vec2(1.9, 1.1))).g as N;
    const ledge = varying(positionGeometry.zy);
    const rail = step(0.72, ledge.x).mul(step(ledge.y, 1.16)).mul(step(0.02, ledge.y));
    const weather = this.south(n).mul(0.4).add(broad.mul(0.4)).add(house.mul(0.4)).add(own.mul(0.08));
    const shutters = step(4.5, kind).mul(step(kind, 5.5));
    const paintwork = mix(vec3(0.076, 0.116, 0.118), vec3(0.28, 0.068, 0.032), step(0.46, house)).mul(board.mul(0.36).add(0.78));
    const alcove = step(traits.w, -0.001).mul(smoothstep(0.16, 2.37, ledge.y).mul(0.4).add(0.2));
    const streak = smoothstep(0.48, 0.72, seep).mul(smoothstep(0.52, -0.18, ledge.y)).mul(step(0.52, ledge.x));
    const away = this.away();
    const planks = mix(this.timber(scanned, board, mix(weather, aged, away)), this.honey(scanned, broad, own), away.mul(aged.oneMinus())).mul(mix(vec3(1), mix(vec3(0.5, 0.33, 0.21), vec3(0.66, 0.64, 0.6), step(0.45, house)), step(6.5, kind)));
    const textured = mix(scanned, mix(planks, paintwork, shutters), timbered).mul(tint.r.sub(2).clamp(0, 1).mul(0.8).oneMinus()).mul(streak.mul(-0.25).add(1));
    const dye = fract(own.mul(7.13).add(step(kind, -3.5).mul(0.47)));
    const cloth = mix(mix(vec3(0.5, 0.47, 0.42), vec3(0.05, 0.1, 0.16), step(0.4, dye)), vec3(0.24, 0.07, 0.04), step(0.78, dye));
    const edge = ledge.y.sub(mix(0.71, 0.51, step(kind, -3.5))).abs();
    const hem = smoothstep(0.041, 0.012, edge);
    const stripe = smoothstep(0.16, 0.12, edge.sub(0.23).abs()).mul(step(0.65, fract(own.mul(19))));
    const weave = mix(cloth, vec3(0.66, 0.54, 0.32), hem.max(stripe)).mul(seep.mul(0.41).add(0.81));
    const sash = step(0.5, tint.g).mul(step(tint.g, 0.65)).mul(step(-1.5, kind));
    const joinery = mix(mix(vec3(0.17, 0.1, 0.055), vec3(0.26, 0.235, 0.2), step(0.45, house)), vec3(0.6, 0.57, 0.51), step(0.85, house));
    const painted = mix(mix(tint.rgb, joinery, sash).mul(own.mul(0.08).add(0.95)), weave, step(kind, -2.5));
    const glass = step(kind, -4.5);
    const snow = step(0.7, tint.g).mul(step(kind, -0.5)).mul(step(-1.5, kind));
    const ice = step(tint.a, 0.2).mul(step(kind, -0.5)).mul(step(-1.5, kind));
    const flat = mix(mix(mix(painted, mix(SNOW.old, SNOW.fresh, broad), snow), vec3(0.66, 0.76, 0.81), ice), tint.rgb, glass);
    const ripple = vec3(0, sin(ledge.y.mul(140).add(seep.mul(9))).mul(0.22), 0).add(vec3(seep, broad, seep).sub(0.5).mul(0.7));
    m.colorNode = vec4(select(wooden.greaterThan(0.5), textured, flat), 1);
    m.normalNode = transformNormalToView(select(wooden.greaterThan(0.5), relief(positionWorld, n, at, embossed(packed)), normalize(n.add(ripple.mul(ice)))));
    m.roughnessNode = mix(mix(tint.a, 0.15, glass), seep.mul(0.4).add(0.12), ice);
    m.metalnessNode = step(kind, -1.5).mul(step(-2.5, kind)).mul(0.7);
    const sky = mix(open.mul(mix(1, 0.7, down)).mul(alcove.oneMinus()), open.mul(0.64).add(0.36), rail.max(sash));
    m.aoNode = mix(sky, rebound(open, float(0.9)), snow);
    m.emissiveNode = this.terrain.throughSnow(ice.mul(2));
    m.envNode = this.glazing(glass, n, own);
    return this.shade(m);
  }

  expose() {
    this.kit.expose();
    this.horizon.expose();
  }

  update(x: number, z: number, view: ScatterView) {
    this.kit.update(x, z, 5, view);
    this.horizon.update(x, z, STRIDE, view);
  }
}

const embossed = (packed: N) => vec3(packed.xy.mul(1.1), packed.xy.dot(packed.xy).oneMinus().max(0.1).sqrt());

function relief(world: N, n: N, at: N, bump: N) {
  const dp1 = dFdx(world);
  const dp2 = dFdy(world);
  const duv1 = dFdx(at);
  const duv2 = dFdy(at);
  const side1 = cross(dp2, n);
  const side2 = cross(n, dp1);
  const t = side1.mul(duv1.x).add(side2.mul(duv2.x));
  const b = side1.mul(duv1.y).add(side2.mul(duv2.y));
  const scale = max(dot(t, t), dot(b, b)).max(1e-20).inverseSqrt();
  return normalize(t.mul(bump.x.mul(scale)).add(b.mul(bump.y.mul(scale))).add(n.mul(bump.z.max(0.35))));
}

// Fittings rotate around place.xyz. Enclose both detail levels, including
// the procedural snow on a sill, before applying the size of each opening.
function fittingBounds(shapes: THREE.BufferGeometry[][], kind: Uint8Array, extra: Float32Array) {
  const extents = shapes.map((lods) => {
    const extent = new THREE.Vector3();
    for (const g of lods) {
      const { position, paint } = g.attributes;
      for (let i = 0; i < position.count; i++) {
        const x = Math.abs(position.getX(i));
        const tag = paint.getZ(i);
        const drift = tag >= 1.5 ? Math.abs(tag - 2) * Math.max(0.9, 0.85 + 1.2 * x) : 0;
        extent.x = Math.max(extent.x, x + (tag >= 1.5 ? 0.6 : 0));
        extent.y = Math.max(extent.y, Math.abs(position.getY(i)) + drift);
        extent.z = Math.max(extent.z, Math.abs(position.getZ(i)) * 1.05);
      }
    }
    return extent;
  });
  return Float32Array.from(kind, (k, i) => {
    const { x, y, z } = extents[k];
    return Math.hypot(x * extra[i * 4], y * extra[i * 4 + 1], z) + 0.1;
  });
}

function balconies(names: string[], shapes: THREE.BufferGeometry[][], kind: Uint8Array, place: Float32Array, extra: Float32Array, shape: (name: string, lod: number) => THREE.BufferGeometry) {
  const slat = names.indexOf('balc_slat');
  const plank = names.indexOf('balc_plank');
  const shut = shapes.push([shape('closed', 0), shape('closed', 1)]) - 1;
  const half = shapes.push([shape('half_closed', 0), shape('half_closed', 1)]) - 1;
  const room = shapes.push([shape('winter_room', 0), shape('winter_room', 1)]) - 1;
  const occupied = new Set<string>();
  const bay = (j: number) => `${place[j]} ${place[j + 1]} ${place[j + 2]}`;
  for (let i = 0; i < kind.length; i++) {
    const name = names[kind[i]], j = i * 4;
    if (name.startsWith('prop_')) occupied.add(bay(j));
  }
  const towel = names.indexOf('prop_towel');
  const skis = names.indexOf('prop_skis');
  const leaves = (name: string, left: number, right: number) => shapes.push([0, 1].map((lod) => swung(shape(name, lod), left, right))) - 1;
  const shuttered = names.indexOf('win_shutter');
  const states = shuttered < 0 ? [] : [[0.34, 0.09], [3.05, 0.13], [0.06, 3.1], [3.1, 3.06], [0.16, 0.71]].map(([left, right]) => leaves('win_shutter', left, right));
  const linen = shapes[towel][0].clone().scale(1.21, 1.36, 1).translate(-0.32, -0.4212, 0.02);
  const scarf = shapes[towel][0].clone().scale(0.54, 0.83, 1).translate(0.39, 0.199, 0);
  const { position, spot } = linen.attributes;
  for (let i = 0; i < position.count; i++) {
    const x = position.getX(i), y = position.getY(i);
    position.setZ(i, position.getZ(i) + (1.17 - y) * (0.04 + 0.05 * Math.sin(x * 19)));
    spot.setZ(i, -4);
  }
  linen.computeVertexNormals();
  const laundry = BufferGeometryUtils.mergeGeometries([linen, scarf]);
  const wash = shapes.push([laundry, laundry]) - 1;
  for (let i = 0; i < kind.length; i++) {
    const j = i * 4;
    const seed = Math.abs(Math.sin(place[j] * 73.8 + place[j + 1] * 53.2 + place[j + 2]) * 367.7) % 1;
    if (kind[i] === plank || kind[i] === slat) {
      if (seed > 0.965 && !occupied.has(bay(j))) kind[i] = room;
      else if (seed > 0.93) kind[i] = shut;
      else if (seed > 0.875) kind[i] = half;
    }
    if (kind[i] === shuttered && seed < 0.55) kind[i] = states[Math.floor(seed / 0.55 * states.length)];
    if (names[kind[i]]?.startsWith('icicles') && Math.cos(place[j + 3]) > 0.33) extra[j + 1] *= 1.05 + seed * 0.32;
    if (kind[i] === towel && seed < 0.56) kind[i] = wash;
    if (names[kind[i]]?.startsWith('rail_snow')) {
      const overhang = 0.048 * seed;
      place[j] += Math.sin(place[j + 3]) * overhang;
      place[j + 2] += Math.cos(place[j + 3]) * overhang;
    }
    if (kind[i] === skis) {
      const reach = 0.12 + seed * 0.38;
      place[j] += Math.sin(place[j + 3]) * reach;
      place[j + 2] += Math.cos(place[j + 3]) * reach;
      extra[j + 1] *= 0.88 + seed * 0.3;
    }
  }
}

function belongings(names: string[], shapes: THREE.BufferGeometry[][], kind: Uint8Array, place: Float32Array, cladding: string[]) {
  const { position, paint, spot } = shapes[names.indexOf('chimney')][0].attributes;
  for (let i = 0; i < position.count; i++) if (spot.getZ(i) > -0.5) paint.setX(i, 2 + smoothed(position.getY(i) - 0.4));
  const garage = names.indexOf('garage'), logs = names.indexOf('prop_logs');
  const wooden = ['boards_orange', 'boards_dark', 'boards_silver'].map((name) => cladding.indexOf(name));
  const doors = garage < 0 ? [] : DOORS.map((door, i) => shapes.push(garageDoor(shapes[garage], wooden, door, cladding, 31 + i)) - 1);
  const stacks = logs < 0 ? [] : [() => 1.56, (x: number) => 1.28 - smoothed(x) * 0.62, (x: number) => 0.7 + 0.16 * Math.sin(x * 6)]
    .map((top, i) => shapes.push([cordwood(71 + i, top), shapes[logs][1]]) - 1);
  for (let i = 0; i < kind.length; i++) {
    const seed = Math.abs(Math.sin(place[i * 4] * 51.7 + place[i * 4 + 1] * 7.3 + place[i * 4 + 2] * 33.1) * 731.3) % 1;
    if (kind[i] === garage) kind[i] = [garage, ...doors][Math.floor(seed * (doors.length + 1))];
    else if (kind[i] === logs) kind[i] = stacks[Math.floor(seed * stacks.length)];
  }
}

const smoothed = (x: number) => Math.min(1, Math.max(0, (x - 0.6) / 0.6)) ** 2;

function swung(from: THREE.BufferGeometry, left: number, right: number) {
  const g = from.clone();
  const { position, normal, spot } = g.attributes;
  for (let i = 0; i < position.count; i++) {
    const x = position.getX(i), side = Math.sign(x), out = Math.abs(x) - 0.68;
    if (Math.round(spot.getZ(i)) !== 5 || out < -0.02) continue;
    const a = side < 0 ? left : right;
    const c = Math.cos(a), s = Math.sin(a), deep = position.getZ(i) - 0.13;
    position.setX(i, side * (0.68 + out * c + deep * s));
    position.setZ(i, 0.13 + out * s + deep * c * (a > 1.6 ? -1 : 1) + (a > 1.6 ? 0.06 : 0));
    const nx = normal.getX(i) * side, nz = normal.getZ(i);
    normal.setXYZ(i, side * (nx * c - nz * s), normal.getY(i), nx * s + nz * c);
  }
  return g;
}

function ledged(g: THREE.BufferGeometry) {
  const { position, paint, spot } = g.attributes;
  const snow = Array.from({ length: position.count }, (_, i) => i).filter((i) => Math.round(spot.getZ(i)) === -1 && paint.getY(i) > 0.7);
  const base = Math.min(...snow.map((i) => position.getY(i)));
  for (const i of snow) if (position.getY(i) < base + 0.4) paint.setZ(i, 2 + position.getY(i) - base);
  return g;
}

function silhouette(from: THREE.BufferGeometry) {
  const { position, spot, paint } = from.attributes;
  let front = 0;
  let wide = 0;
  for (let i = 0; i < position.count; i++) {
    wide = Math.max(wide, Math.abs(position.getX(i)));
    if (position.getY(i) < 1 && position.getZ(i) > position.getZ(front)) front = i;
  }
  const deep = position.getZ(front) * 0.96;
  const parts = [
    { box: new THREE.BoxGeometry(wide * 2, 1.15, deep).translate(0, 0.42, deep / 2), kind: spot.getZ(front), tint: [paint.getX(front), paint.getY(front), paint.getZ(front), paint.getW(front)], open: 0.9 },
    { box: new THREE.PlaneGeometry(wide * 1.92, 0.13).translate(0, 1.04, deep + 0.02), kind: -1, tint: [0.9, 0.9, 0.89, 0.9], open: 0.84 },
  ].map(({ box, kind, tint, open }) => {
    const { count } = box.attributes.position;
    const at = box.attributes.position;
    box.setAttribute('paint', new THREE.BufferAttribute(new Float32Array(Array.from({ length: count }, () => tint).flat()), 4));
    box.setAttribute('spot', new THREE.BufferAttribute(new Float32Array(Array.from({ length: count }, (_, i) => [at.getX(i) + at.getZ(i), at.getY(i), kind, open]).flat()), 4));
    box.deleteAttribute('uv');
    return box;
  });
  return BufferGeometryUtils.mergeGeometries(parts);
}

function merged(node: THREE.Object3D, data: Surfaces) {
  const parts: THREE.BufferGeometry[] = [];
  node.traverse((o) => {
    const mesh = o as THREE.Mesh;
    if (!mesh.isMesh) return;
    const from = mesh.geometry;
    const g = new THREE.BufferGeometry();
    const count = from.attributes.position.count;
    const source = mesh.material as THREE.MeshStandardMaterial;
    g.setAttribute('position', source.name === 'shade' ? new THREE.BufferAttribute(new Float32Array(Array.from({ length: count * 3 }, (_, i) => from.attributes.position.getComponent(Math.floor(i / 3), i % 3) + (i % 3 === 2 ? 0.012 : 0))), 3) : from.attributes.position);
    g.setAttribute('normal', from.attributes.normal);
    const texture = source.name === 'frame' ? 'boards_silver' : source.name === 'shade' ? 'boards_orange' : data.materials[source.name]?.texture;
    const kind = texture ? data.cladding.indexOf(texture) : METAL.includes(source.name) ? -2 : source.name === 'cloth' ? -3 : source.name === 'glazing' ? -5 : -1;
    const paint = new Float32Array(count * 4);
    const spot = new Float32Array(count * 4);
    const shade = from.attributes.color;
    const at = from.attributes.uv;
    for (let i = 0; i < count; i++) {
      paint.set([source.color.r, source.color.g, source.color.b, texture ? ROUGH[kind] : source.roughness], i * 4);
      const ao = shade ? shade.getX(i) : 1;
      spot.set([at.getX(i), at.getY(i), kind, source.name === 'shade' ? -ao : ao], i * 4);
    }
    g.setAttribute('paint', new THREE.BufferAttribute(paint, 4));
    g.setAttribute('spot', new THREE.BufferAttribute(spot, 4));
    g.setIndex(from.index);
    parts.push(g);
  });
  return BufferGeometryUtils.mergeGeometries(parts);
}

export function windowSeeds(panes: Float32Array): LampSeed[] {
  const out: LampSeed[] = [];
  for (let i = 0; i < panes.length; i += 8) {
    if (removed.has(panes[i + 6])) continue;
    out.push({ x: panes[i], y: panes[i + 1], z: panes[i + 2], yaw: panes[i + 3], width: panes[i + 4], height: panes[i + 5], owner: panes[i + 6], kind: panes[i + 7] === 5 ? 'arch' : 'window' });
  }
  return out;
}
