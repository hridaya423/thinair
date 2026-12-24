import * as THREE from 'three/webgpu';
import { rebound, SNOW, tsl, type N } from '../core/tsl';
import { loadNodes } from './models';
import { loadContacts } from './course/contacts';
import { CHOP, CRUST } from './terrain';
import type { Heightfield } from './heightfield';
import { PORTALS } from './hurdles';
import type { Obstacles } from './obstacles';
import type { Site } from './site';
import type { Assets } from './world';

const { attribute, materialColor, materialMetalness, materialRoughness, mix, vec4 } = tsl;

interface Solid {
  type: 'box' | 'cylinder' | 'tube';
  c: number[];
  half: number[];
  yaw?: number;
  pitch?: number;
  roll?: number;
  base: number[];
  r: number;
  h: number;
  axis: string;
}

interface Pane {
  x: number;
  y: number;
  z: number;
  yaw: number;
  w: number;
  h: number;
  open?: boolean;
}

interface Piece {
  collision: Solid[];
  panes: Pane[];
}

type Pieces = Awaited<ReturnType<typeof loadPieces>>;

export async function loadPieces(assets: Assets) {
  const [{ pieces }, nodes] = await Promise.all([assets.json<{ pieces: Record<string, Piece> }>('data/setpieces.json'), loadNodes(assets, 'models/setpieces.glb'), loadContacts(assets)]);
  return { data: pieces, nodes };
}

function weathered(source: THREE.MeshStandardMaterial, site: Site, dusted: boolean, tunnel: Piece | undefined, bridge: boolean) {
  const m = new THREE.MeshStandardNodeMaterial({
    map: source.map, normalMap: source.normalMap, roughnessMap: source.roughnessMap, metalnessMap: source.metalnessMap,
    color: source.color, roughness: source.roughness, metalness: source.metalness, side: source.side,
  });
  if (dusted) {
    const c = attribute('color', 'vec4');
    const p = tsl.positionWorld;
    const granules = tsl.texture(site.terrain.snow, p.xz.add(p.y.mul(0.71)).div(1.72)).depth(CRUST).b;
    const mantle = mix(SNOW.old, SNOW.fresh, granules);
    m.colorNode = vec4(mix(materialColor.rgb, mantle, c.g), 1);
    m.roughnessNode = mix(materialRoughness, 0.82, c.g);
    m.metalnessNode = materialMetalness.mul(c.g.oneMinus());
    m.aoNode = mix(c.r, rebound(c.r, tsl.float(0.9)), c.g);
  }
  if (tunnel && source.name === 'mural') {
    if (m.map) m.map.anisotropy = 8;
    const p = tsl.positionGeometry;
    const stain = tsl.texture(site.terrain.snow, p.zy.div(tsl.vec2(4.7, 17))).depth(CHOP).b;
    const chalk = tsl.smoothstep(0.52, 0.85, stain.add(tsl.smoothstep(2, 0, p.y).mul(0.34)));
    m.colorNode = mix(materialColor.rgb.mul(2), tsl.vec3(0.42, 0.41, 0.39), chalk.mul(0.5));
    m.roughnessNode = stain.mul(0.22).add(0.65);
  } else if (tunnel && source.name === 'snow') {
    const p = tsl.positionGeometry;
    const at = tsl.modelWorldMatrix.mul(vec4(p, 1)).xyz;
    const load = tsl.sin(p.z.mul(0.83).add(p.x.mul(0.41))).add(tsl.sin(p.x.mul(1.27).sub(p.z.mul(0.57)))).add(tsl.sin(p.x.mul(3.1).add(p.y.mul(1.7)).add(p.z)).mul(0.4));
    m.positionNode = p.add(tsl.vec3(0, load.mul(0.13).mul(tsl.smoothstep(3.5, 7, p.y)), 0));
    const height = tsl.varying(at.y.sub(site.terrain.quickHeight(at.xz)));
    const scuff = tsl.texture(source.normalMap!, tsl.uv()).r.sub(0.5);
    const foot = tsl.smoothstep(0.85, 0.12, height.add(scuff)).mul(tsl.smoothstep(5.6, 7, p.x.abs()));
    const lip = tsl.smoothstep(0.38, 0.07, p.z.add(63.55).add(scuff).abs());
    const streak = (x: number, z: number) => {
      const d = p.z.add(z);
      const across = p.x.add(x).add(d.mul(0.39)).add(tsl.sin(d.mul(1.82)).mul(0.22));
      return tsl.length(tsl.vec2(across.mul(0.49), d.mul(0.17)));
    };
    const scour = tsl.smoothstep(1.06, 0.42, streak(3.8, 26).min(streak(1.6, 51)).add(scuff.mul(2.85)));
    const roof = tsl.smoothstep(6.1, 8.3, p.y);
    const dirt = foot.max(roof.mul(lip.max(scour.mul(0.71))));
    m.colorNode = mix((m.colorNode ?? materialColor).rgb, tsl.vec3(0.42, 0.39, 0.35), dirt.mul(0.8));
    m.roughnessNode = mix(m.roughnessNode ?? materialRoughness, 0.38, scour.mul(roof));
  } else if (tunnel && source.name === 'atlas') {
    const p = tsl.positionGeometry;
    const runoff = tsl.texture(site.terrain.snow, tsl.vec2(p.x.add(p.z).div(2.3), p.y.div(14))).depth(CHOP).b;
    const seam = tsl.smoothstep(0.57, 0.28, runoff);
    const wet = tsl.smoothstep(3.8, 0.2, p.y.add(runoff.sub(0.5).mul(1.65)));
    const mouth = tsl.smoothstep(3, 0.7, p.z.abs().min(p.z.add(64).abs()));
    const stands = tsl.modelWorldMatrix.mul(vec4(p, 1)).xyz;
    const above = tsl.varying(stands.y.sub(site.terrain.quickHeight(stands.xz)));
    const soaked = tsl.smoothstep(0.75, 0.1, above.add(runoff.sub(0.5).mul(0.9))).mul(tsl.smoothstep(5.95, 6.05, tsl.length(tsl.vec2(p.x, p.y.sub(3.4)))));
    const scale = soaked.mul(0.95).add(wet.mul(0.28)).add(seam.mul(0.46)).mul(mouth);
    const radius = tsl.length(tsl.vec2(p.x, p.y.sub(3.4)));
    const lining = tsl.smoothstep(0.18, 0.09, radius.sub(5.6).abs()).mul(mouth.oneMinus());
    const bleed = tsl.texture(site.terrain.snow, tsl.vec2(p.z.div(13), p.x.sub(p.y).div(19))).depth(CHOP).b;
    const concrete = tsl.vec3(0.4, 0.39, 0.37).mul(bleed.mul(0.3).add(runoff.mul(0.2)).add(0.75));
    const masonry = tsl.smoothstep(5.95, 6.05, radius).mul(mouth);
    const stone = (m.colorNode ?? materialColor).rgb;
    const grey = tsl.dot(stone, tsl.vec3(0.3, 0.6, 0.1)).mul(tsl.vec3(0.84, 0.86, 0.85)).mul(bleed.mul(0.9).add(0.45));
    const joint = tsl.smoothstep(0.82, 0.99, tsl.normalGeometry.z.abs()).mul(lining);
    m.colorNode = mix(mix(stone, grey, masonry.mul(0.8)), concrete, lining.mul(0.86)).mul(scale.mul(0.6).oneMinus()).mul(joint.mul(0.3).oneMinus());
    m.metalnessNode = mix(m.metalnessNode ?? materialMetalness, 0.07, lining);
    m.roughnessNode = mix(mix(m.roughnessNode ?? materialRoughness, 0.72, lining), 0.24, wet.mul(0.81).max(soaked));
  }
  if (tunnel && (source.name === 'atlas' || source.name === 'mural')) {
    const p = tsl.positionGeometry;
    const ends = p.z.abs().min(p.z.add(64).abs());
    const portal = tsl.smoothstep(24, 0, ends).pow(3).mul(tsl.smoothstep(1, 4, p.y).mul(0.48).add(0.52));
    const radial = tsl.length(tsl.vec2(p.x, p.y.sub(3.4)));
    const inner = tsl.smoothstep(5.96, 5.68, radial);
    let bounce = portal.mul(inner);
    if (source.name === 'atlas') {
      let gap = tsl.float(64);
      for (const pane of tunnel.panes) if (pane.open) gap = gap.min(p.z.sub(pane.z).abs());
      const reveal = tsl.length(tsl.vec2(gap, p.y.sub(3.4).abs()).sub(0.83).max(0));
      const spread = tsl.smoothstep(3.9, 0, reveal).pow(3).mul(tsl.smoothstep(4.3, 5.45, p.x)).mul(tsl.smoothstep(6.58, 6.34, p.x));
      bounce = bounce.add(spread.mul(tsl.smoothstep(5.52, 6.3, p.x).mul(1.35).add(0.62)));
    }
    const texture = m.colorNode ?? materialColor;
    m.emissiveNode = site.terrain.env.ambientUp.div(Math.PI).mul(bounce).mul(texture.rgb);
  }
  if (bridge && source.name === 'atlas') {
    const p = tsl.positionGeometry;
    const grain = tsl.texture(site.terrain.snow, p.xy.mul(tsl.vec2(0.42, 2.1))).depth(CHOP).b;
    const y = p.y.add(grain.sub(0.5).mul(0.055));
    const beam = tsl.smoothstep(8.75, 8.78, y).mul(tsl.smoothstep(9.02, 8.99, y)).mul(tsl.smoothstep(1.07, 1.12, p.z.abs()));
    const band = beam.mul(tsl.smoothstep(0.18, 0.5, grain).mul(0.45).add(0.55));
    const ochre = tsl.vec3(0.92, 0.56, 0.16);
    m.colorNode = mix((m.colorNode ?? materialColor).rgb, ochre, band);
  }
  site.terrain.shade(m);
  if (tunnel && (source.name === 'atlas' || source.name === 'mural')) {
    const p = tsl.positionGeometry;
    const depth = p.z.abs().min(p.z.add(64).abs());
    const uneven = tsl.texture(site.terrain.snow, p.zy.div(tsl.vec2(6.1, 8.3))).depth(CHOP).b.sub(0.5).mul(3);
    const inner = tsl.smoothstep(5.96, 5.68, tsl.length(tsl.vec2(p.x, p.y.sub(3.4))));
    const reach = mix(1, tsl.smoothstep(6, 0, depth.add(uneven)), inner);
    const lit = (m as N).sunlightNode;
    (m as N).sunlightNode = tsl.Fn(([shadow]: N[]) => lit(shadow).mul(reach));
  }
  return m;
}

function tuckLining(g: THREE.BufferGeometry) {
  const p = g.attributes.position;
  for (let i = 0; i < p.count; i++) {
    const z = p.getZ(i);
    const joint = z - Math.round(z / 2.4) * 2.4;
    if (Math.abs(Math.abs(joint) - 0.25) > 0.001) continue;
    const radius = Math.hypot(p.getX(i), p.getY(i) - 3.4);
    if (Math.abs(radius - 5.6) < 0.001 && Math.abs(g.attributes.normal.getZ(i)) > 0.99) {
      p.setXY(i, p.getX(i) * 0.999, 3.4 + (p.getY(i) - 3.4) * 0.999);
    }
    if (radius > 6.1 && Math.min(Math.abs(z), Math.abs(z + 64)) < 3) {
      const x = p.getX(i), y = p.getY(i);
      p.setXY(i, x + 0.15 * Math.sin(y * 2.3 + x * 0.9) + 0.06 * Math.sin(y * 5.1 - x * 3.7), y + 0.15 * Math.sin(x * 2.1 - y * 0.8) + 0.06 * Math.sin(x * 4.7 + y * 3.1));
    }
    if (Math.abs(radius - 5.63) < 0.001) p.setXYZ(i, p.getX(i) * 0.995, 3.4 + (p.getY(i) - 3.4) * 0.995, z - Math.sign(joint) * 0.035);
  }
}

interface Slab {
  m: THREE.Matrix4;
  half: number[];
}

class Builder {
  readonly places: Record<string, THREE.Object3D> = {};
  private readonly materials = new Map<THREE.Material, THREE.Material>();
  private owner = -100;

  constructor(private readonly site: Site, private readonly pieces: Pieces, private readonly group: THREE.Group) {}

  place(name: string, x: number, y: number, z: number, yaw: number, pitch = 0) {
    const { nodes } = this.pieces;
    const node = nodes.get(name);
    if (!node) return null;
    const lod = new THREE.LOD();
    lod.name = name;
    lod.position.set(x, y, z);
    lod.rotation.set(pitch, yaw, 0, 'YXZ');
    node.position.set(0, 0, 0);
    lod.addLevel(this.dress(node, name), 0);
    const low = nodes.get(`${name}_lod1`);
    if (low) {
      low.position.set(0, 0, 0);
      lod.addLevel(this.dress(low, name), 160);
      low.traverse((o) => (o.castShadow = false));
    }
    lod.addLevel(new THREE.Object3D(), 1100);
    this.group.add(lod);
    lod.updateMatrixWorld(true);
    this.places[name] = lod;
    const owner = this.owner--;
    this.solids(name, lod, owner);
    this.windows(name, lod, yaw, owner);
    this.lamps(name, owner);
    return lod;
  }

  private dress(node: THREE.Object3D, name: string) {
    const { materials, pieces, site } = this;
    const tunnel = name === 'tunnel';
    const bridge = name === 'footbridge';
    node.traverse((o) => {
      const mesh = o as THREE.Mesh;
      if (!mesh.isMesh) return;
      const source = mesh.material as THREE.MeshStandardMaterial;
      if (tunnel && (source.name === 'atlas' || source.name === 'mural')) tuckLining(mesh.geometry);
      let m = tunnel || bridge ? undefined : materials.get(source);
      if (!m) {
        m = weathered(source, site, !!mesh.geometry.attributes.color, tunnel ? pieces.data.tunnel : undefined, bridge);
        if (!tunnel && !bridge) materials.set(source, m);
      }
      mesh.material = m;
      mesh.castShadow = mesh.receiveShadow = true;
    });
    return node;
  }

  private solids(name: string, root: THREE.Object3D, owner: number) {
    const { field, obstacles } = this.site;
    const slabs: Slab[] = [];
    for (const s of this.pieces.data[name].collision) {
      if (s.type === 'cylinder' && s.axis === 'y') {
        const at = new THREE.Vector3().fromArray(s.base).applyMatrix4(root.matrixWorld);
        obstacles.addPost({ x: at.x, z: at.z, y0: at.y, height: s.h, trunk: s.r, crown: 0, kind: 'pole' });
      }
      if (s.type !== 'box') continue;
      const local = new THREE.Matrix4().makeRotationFromEuler(new THREE.Euler(s.pitch ?? 0, s.yaw ?? 0, s.roll ?? 0, 'YXZ')).setPosition(s.c[0], s.c[1], s.c[2]);
      const box = { m: local.premultiply(root.matrixWorld), half: s.half };
      if (s.half[1] < 0.5) slabs.push(box);
      else walls(obstacles, box, owner);
    }
    if (name === 'chapel' || name === 'footbridge') slabs.forEach((slab) => raiseRoof(field, slab));
  }

  private windows(name: string, root: THREE.Object3D, yaw: number, owner: number) {
    for (const p of this.pieces.data[name].panes) {
      if (p.open) continue;
      const at = new THREE.Vector3(p.x, p.y, p.z).applyMatrix4(root.matrixWorld);
      this.site.seeds.push({ x: at.x, y: at.y, z: at.z, yaw: yaw + p.yaw, width: p.w, height: p.h, kind: 'window', owner });
    }
  }

  private lamps(name: string, owner: number) {
    for (const o of this.pieces.nodes.get(name)!.children) {
      if (!/^(lamp|lantern)_/.test(o.name)) continue;
      const at = o.getWorldPosition(new THREE.Vector3());
      this.site.seeds.push({ x: at.x, y: at.y, z: at.z, yaw: 0, width: 0.5, height: 0.5, kind: 'lamp', owner });
    }
  }
}

function walls(obstacles: Obstacles, { m, half }: Slab, owner: number) {
  const corners = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([i, j]) => new THREE.Vector3(i * half[0], 0, j * half[2]).applyMatrix4(m));
  const { y } = new THREE.Vector3().setFromMatrixPosition(m);
  for (let i = 0; i < 4; i++) {
    const a = corners[i];
    const b = corners[(i + 1) % 4];
    if (Math.hypot(b.x - a.x, b.z - a.z) < 0.05) continue;
    obstacles.addWall({ ax: a.x, az: a.z, bx: b.x, bz: b.z, y0: y - half[1], y1: y + half[1], owner });
  }
}

function raiseRoof(field: Heightfield, { m, half }: Slab) {
  const g = field.roofs;
  if (!g) return;
  const e = m.elements;
  const det = e[0] * e[10] - e[8] * e[2];
  if (Math.abs(det) < 0.2) return;
  const cx = e[12] + e[4] * half[1];
  const cy = e[13] + e[5] * half[1];
  const cz = e[14] + e[6] * half[1];
  const rx = Math.abs(e[0]) * half[0] + Math.abs(e[8]) * half[2];
  const rz = Math.abs(e[2]) * half[0] + Math.abs(e[10]) * half[2];
  for (let j = Math.floor((cz - rz - g.z0) / g.cell); j <= (cz + rz - g.z0) / g.cell; j++) {
    for (let i = Math.floor((cx - rx - g.x0) / g.cell); i <= (cx + rx - g.x0) / g.cell; i++) {
      if (i < 0 || j < 0 || i >= g.cols || j >= g.rows) continue;
      const px = g.x0 + (i + 0.5) * g.cell - cx;
      const pz = g.z0 + (j + 0.5) * g.cell - cz;
      const u = (px * e[10] - pz * e[8]) / det;
      const w = (pz * e[0] - px * e[2]) / det;
      if (Math.abs(u) > half[0] + 0.25 || Math.abs(w) > half[2] + 0.25) continue;
      const y = cy + e[1] * u + e[9] * w;
      g.data[j * g.cols + i] = Math.max(g.data[j * g.cols + i], Math.round((y - 1050) / 0.025));
    }
  }
}

function facing({ course }: Site, x: number, z: number) {
  const p = course.at(course.project(x, z, 0, Infinity).s);
  return Math.atan2(p.x - x, p.z - z);
}

function placeTunnel(builder: Builder, { field, obstacles }: Site, tunnel: Piece) {
  const { mouth, end, length } = PORTALS;
  const run = Math.hypot(end.x - mouth.x, end.z - mouth.z);
  const dx = (end.x - mouth.x) / run;
  const dz = (end.z - mouth.z) / run;
  const y0 = field.height(mouth.x, mouth.z) - 0.25;
  const slope = (field.height(mouth.x + dx * length, mouth.z + dz * length) - 0.25 - y0) / length;
  if (!builder.place('tunnel', mouth.x, y0, mouth.z, Math.atan2(-dx, -dz), Math.atan(slope))) return;
  const bore = tunnel.collision.find((s) => s.type === 'tube') as unknown as { r: number; centre: number[] };
  obstacles.tubes.push({ x: mouth.x, z: mouth.z, dx, dz, length, y0, slope, radius: bore.r, lift: bore.centre[1] });
}

function placeFootbridge(builder: Builder, { course, field }: Site) {
  const p = course.at(course.project(365, -966, 0, Infinity).s);
  builder.place('footbridge', p.x, field.height(p.x, p.z), p.z, -course.heading(p.s));
}

function placeChapel(builder: Builder, site: Site) {
  const yaw = facing(site, 484, -930);
  builder.place('chapel', 484, site.floor(484, -930, yaw, 4, 7) + 0.5, -930, yaw);
}

function placeRefuge(builder: Builder, site: Site) {
  const { x, z } = flattest(site);
  const yaw = facing(site, x, z);
  const low = site.floor(x, z, yaw, 3.5, 2.5);
  builder.place('refuge', x, low + (site.field.height(x, z) - low) * 0.5 + 0.1, z, yaw);
}

function flattest(site: Site) {
  const spot = { x: 1085, z: 1475, slope: Infinity };
  for (let x = 1065; x <= 1115; x += 4) {
    for (let z = 1450; z <= 1500; z += 4) {
      const slope = site.slope(x, z);
      if (slope >= spot.slope || site.lineDistance(x, z) < 14) continue;
      Object.assign(spot, { x, z, slope });
    }
  }
  return spot;
}

function placeStation(builder: Builder, { field }: Site, nodes: Pieces['nodes']) {
  if (!builder.place('cable_station', 80, field.height(80, -900), -900, Math.atan2(860, -310))) return null;
  const { children } = nodes.get('cable_station')!;
  const dock = ['rope_L', 'rope_R'].flatMap((name) => children.find((o) => o.name === name)?.getWorldPosition(new THREE.Vector3()) ?? []);
  return dock.length === 2 ? dock : null;
}

export function buildPieces(site: Site, pieces: Pieces, group: THREE.Group) {
  const builder = new Builder(site, pieces, group);
  placeTunnel(builder, site, pieces.data.tunnel);
  placeFootbridge(builder, site);
  placeChapel(builder, site);
  placeRefuge(builder, site);
  return { dock: placeStation(builder, site, pieces.nodes), places: builder.places };
}
