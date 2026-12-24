import { Matrix4, Quaternion, Vector3 } from 'three';
import { layout } from '../src/world/course/layout';

const [hard, roof, bank, tree, leaves, net, flag, stake, bale, cable, bell, rail, bore, rock, pad, cabin] =
  [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
const frac = (n: number) => n - Math.floor(n);
const key = (i: number, j: number, k: number) => ((i + 1024) * 2048 + k + 1024) * 2048 + j;
const block = (x: number, y: number, z: number) => key(x >> 3, y >> 3, z >> 3);
const index = (x: number, y: number, z: number) => ((x & 7) << 6) + ((z & 7) << 3) + (y & 7);
const priority = [0, 6, 5, 4, 6, 1, 3, 1, 2, 3, 2, 4, 6, 4, 5, 6, 6];

export async function survey(game, flags: string[]) {
  const { props, forest, village, boulders, ground: { field, obstacles } } = game.stage.world;
  const { course } = game;
  const info = flags.includes('--stats');
  const issues: string[] = [];
  const cells = new Map<number, Uint8Array>();
  const probes: [string, number, number, number, number][] = [];
  const corridor = new Set<number>();
  for (let s = 1868; s <= 4520; s += 4) {
    const p = course.at(s);
    for (let i = -8; i <= 8; i++) for (let j = -8; j <= 8; j++) {
      if (i * i + j * j <= 49) corridor.add((Math.floor(p.x / 16) + i) * 4096 + Math.floor(p.z / 16) + j);
    }
  }
  const inside = (x, z) => corridor.has(Math.floor(x / 16) * 4096 + Math.floor(z / 16));
  let label = '', serial = 0, lastProbe = -1, triangles = 0, last = -1, active: Uint8Array;
  let count = 0;
  let template: Map<number, number[]> | undefined;
  const cached = new Map();
  const trees: number[] = [], models: number[][][] = [];
  const put = (x: number, y: number, z: number, type: number) => {
    if (template) {
      const key = ((Math.round(x*7)+512)*1024 + Math.round(y*7))*1024+Math.round(z*7);
      if (!template.has(key)) template.set(key,[x,y,z,type]);
      return;
    }
    const a = Math.round(x * 4), b = Math.round(y * 4), c = Math.round(z * 4);
    const k = block(a, b, c);
    if (k !== last) {
      last = k;
      active = cells.get(k)!;
      if (!active) {
        active = new Uint8Array(512);
        cells.set(k, active);
        if (serial !== lastProbe || count % 7 === 0) {
          probes.push([label, x, y, z, type]);
          lastProbe = serial;
        }
        count++;
      }
    }
    const slot = index(a, b, c);
    if (priority[type] >= priority[active[slot]]) active[slot] = type;
  };

  function raster(ax, ay, az, bx, by, bz, cx, cy, cz, type) {
    const ab = (ax-bx)**2 + (ay-by)**2 + (az-bz)**2;
    const ac = (ax-cx)**2 + (ay-cy)**2 + (az-cz)**2;
    const bc = (bx-cx)**2 + (by-cy)**2 + (bz-cz)**2;
    if (Math.max(ab, ac, bc) <= 0.075) {
      put((ax+bx+cx)/3, (ay+by+cy)/3, (az+bz+cz)/3, type);
      return;
    }
    if (bc > ab && bc >= ac) return raster(bx,by,bz,cx,cy,cz,ax,ay,az,type);
    if (ac > ab) return raster(ax,ay,az,cx,cy,cz,bx,by,bz,type);
    const x = (ax+bx)/2, y = (ay+by)/2, z = (az+bz)/2;
    raster(ax,ay,az,x,y,z,cx,cy,cz,type);
    raster(x,y,z,bx,by,bz,cx,cy,cz,type);
  }

  const v = new Vector3(), q = new Quaternion(), m = new Matrix4(), scale = new Vector3();
  const mesh = (name, g, mat, kind, warp?, limit = Infinity) => {
    serial++;
    label = name;
    const p = g.attributes.position, idx = g.index?.array;
    const xyz = new Float32Array(p.count * 3);
    for (let i = 0; i < p.count; i++) {
      v.fromBufferAttribute(p, i);
      if (warp) warp(v, i);
      v.applyMatrix4(mat).toArray(xyz, 3 * i);
    }
    const length = Math.min(limit, idx?.length ?? p.count);
    let seen = false;
    for (let j = 0; j < length; j += 3) {
      const a = (idx ? idx[j] : j) * 3, b = (idx ? idx[j+1] : j+1) * 3, c = (idx ? idx[j+2] : j+2) * 3;
      if (!kind && !inside(xyz[a], xyz[a+2])) continue;
      let type = kind === tree ? (p.getX(a/3)**2 + p.getZ(a/3)**2 < 0.31**2 ? tree : leaves) :
        g.attributes.freeEnd?.getX(a/3) > 0 ? flag : kind || (g.attributes.color ? roof : hard);
      const lift = g.userData.lift;
      if (lift) {
        if(a/3 >= lift.supports && a/3 < lift.ropes) type = cable;
        if(a/3 < lift.supports && p.getY(a/3)+(a/3>=lift.second ? lift.drop : 0)<2.38) type = pad;
      }
      if(name==='Tower pads') type = pad;
      if(name==='street_cabin' || name==='cablecar_cabin') type = cabin;
      if(name==='Fallen spruce' && type!==flag) type = rail;
      if(name==='footbridge' && xyz[a+1] > bridgeY+9.5 && xyz[a+1]<bridgeY+11.68) type=rail;
      triangles++;
      if ((!seen || j % 6000 === 0) && kind !== tree) {
        seen = true;
        probes.push([name, (xyz[a]+xyz[b]+xyz[c])/3, (xyz[a+1]+xyz[b+1]+xyz[c+1])/3, (xyz[a+2]+xyz[b+2]+xyz[c+2])/3, type]);
      }
      raster(xyz[a],xyz[a+1],xyz[a+2],xyz[b],xyz[b+1],xyz[b+2],xyz[c],xyz[c+1],xyz[c+2],type);
    }
  };

  const kit = Object.keys((await (await fetch('/data/village.json')).json()).modules);
  function scatter(s, family, list?) {
    const { place, kind, extra } = s.items;
    for (let i = 0; i < kind.length; i++) {
      const o = i * 4, x = place[o], y = place[o+1], z = place[o+2], yaw = place[o+3];
      if (!inside(x, z)) continue;
      const g = s.bins[kind[i]][0].mesh.geometry;
      const name = list?.[i].name ?? (family === 'kit' ? kit[kind[i]] : family);
      m.makeRotationY(yaw);
      if (family === 'rock') m.makeRotationFromQuaternion(q.fromArray(extra, o)).scale(scale.setScalar(yaw));
      else if (family === 'tree') {
        const seed = extra[o+1], w = 0.84 + frac(13.7 * seed) * 0.72;
        const lean = frac(29.3 * seed) ** 2.5 * 0.14;
        m.elements[4] = Math.cos(seed*97)*lean;
        m.elements[6] = Math.sin(seed*97)*lean;
        m.scale(scale.set(w,1,w).multiplyScalar(extra[o]));
      } else m.scale(family === 'kit' ? scale.set(extra[o],extra[o+1],1) : scale.set(1,list[i].scale,1));
      m.setPosition(x,y,z);
      if (family === 'tree') {
        if (!cached.has(g)) {
          template = new Map();
          mesh(name,g,new Matrix4(),tree);
          models[kind[i]] = [...template.values()].sort((a,b)=>a[1]-b[1]);
          cached.set(g,models[kind[i]]);
          template = undefined;
        } else triangles += (g.index?.count ?? g.attributes.position.count) / 3;
        trees.push(x,y,z,yaw,extra[o],extra[o+1],kind[i]);
        if(flags.includes('--bake')) continue;
        serial++;
        for (const p of cached.get(g)) {
          v.fromArray(p).applyMatrix4(m);
          put(v.x,v.y,v.z,p[3]);
        }
      } else mesh(name, g, m, family === 'rock' ? rock : hard);
      if (info && list && /snow_cannon|groomer|street_cabin/.test(name)) console.log('solid',name,x,y,z,yaw);
    }
  }

  const plan: ReturnType<typeof layout> = window.plan;
  const panels = (g, rows) => {
    for (let o = 0; o < rows.length; o += 11) {
      const [x,y,z,h,dx,dy,dz,style] = rows.slice(o, o+8);
      const l = Math.hypot(dx,dz);
      mesh(style === 2 ? 'net' : 'flag',g,m.identity(),style === 2 ? net : flag,(v,i) => {
        const drop = 1 - g.attributes.uv.getY(i);
        let u = g.attributes.uv.getX(i);
        if (style === 3) u += (0.5-u)*drop*0.99;
        const sag = style === 2 ? u*(1-u) : 0;
        v.set(x+dx*u-dz/l*sag*0.44, y+dy*u-drop*h-sag*0.55, z+dz*u+dx/l*sag*0.44);
      });
    }
  };
  const bridgeY = props.group.getObjectByName('footbridge').position.y;
  props.course.start.doors(1);
  props.group.updateMatrixWorld(true);
  const traverse = (node, family = '') => {
    if (node.isLOD) {
      traverse(node.levels[0].object, node.name);
      for (const child of node.children) if (!node.levels.some(l=>l.object===child)) traverse(child, 'bell');
      return;
    }
    if (!node.isMesh) {
      for (const child of node.children) traverse(child, family);
      return;
    }
    const g = node.geometry, attr = g.attributes;
    if (attr.place || attr.rut || node.name.startsWith('Loose ')) return;
    if (node.isInstancedMesh) {
      for (let i=0;i<node.count;i++) {
        node.getMatrixAt(i,m);
        m.premultiply(node.matrixWorld);
        mesh('fence',g,m,rail);
      }
    } else if (attr.start) panels(g,node.material.transparent ? plan.nets : plan.cloth);
    else if (attr.paint) {
      for (let o=0;o<plan.poles.length;o+=6) {
        const [x,y,z,h,r,paint] = plan.poles.slice(o,o+6);
        mesh('stake',g,m.makeScale(Math.abs(r),h,Math.abs(r)).setPosition(x,y,z),r>0 ? stake : paint===1 ? net : hard,undefined,144);
      }
    } else if (attr.strike) {
      for(let i=0;i<attr.root.count;i++) mesh(node.name,g,m.makeRotationY(-attr.root.getW(i)).setPosition(v.fromBufferAttribute(attr.root,i)),bale);
    } else if (attr.around) {
      mesh('cable',g,node.matrixWorld,cable,(v,i)=>v.addScaledVector(scale.fromBufferAttribute(attr.around,i),attr.around.getW(i)));
    } else if (!node.material.transparent || node.name === 'glass') {
      const banner = g.type === 'PlaneGeometry';
      const type = attr.profile ? bank : banner ? flag : family === 'tunnel' ? bore : family === 'bell' ? bell :
        family === 'footbridge' || family === 'chapel' || node.name === 'barn' || node.name === 'coach' ? roof : hard;
      mesh(family || node.name || (attr.profile ? 'bank' : 'finish'),g,node.matrixWorld,type,banner ? (v,i)=>{
        const u = attr.uv.getX(i), slack = u*(1-u)*4;
        v.y -= slack*0.55;
        v.z += slack*0.36*(1.6-attr.uv.getY(i));
      } : undefined);
    }
  };
  const stamp = label => { if (info) console.log('solid',label,performance.now()/1000,cells.size); };
  stamp('start');
  traverse(props.group);
  stamp('props');
  for (const child of village.group.children) if (child.isMesh && !child.castShadow) mesh('village', child.geometry, child.matrixWorld, 0);
  for (const {scatter: s,list} of window.scatters) scatter(s,'prop',list);
  stamp('village');
  scatter(village.kit,'kit');
  stamp('kit');
  for (const s of boulders.fields) scatter(s,'rock');
  stamp('rock');
  scatter(forest.near,'tree');
  stamp('trees');
  if (info) console.log('solid', triangles,'triangles',cells.size,'blocks',probes.length,'probes');
  if (flags.includes('--bake')) {
    const raw = new Uint8Array(cells.size * 144);
    const header = new Uint16Array(raw.buffer);
    let off=0;
    const starts = new Int32Array(17);
    for (const k of [...cells.keys()].sort((a,b)=>a-b)) {
      const row = cells.get(k)!;
      starts.fill(0);
      for(let i=0;i<512;i++) {
        const type = row[i];
        if (!type) continue;
        if (!starts[type]) {
          header[off/2] = k;
          header[off/2+1] = Math.floor(k/65536);
          header[off/2+2] = Math.floor(k/4294967296);
          header[off/2+3] = type;
          starts[type] = off+8;
          off+=72;
        }
        raw[starts[type]+(i>>3)] |= 1<<(i&7);
      }
    }
    if (off>raw.length) throw Error('Too many overlapping layers');
    const assets = [new Uint32Array([off,trees.length/7,models.length]),raw.subarray(0,off),new Float32Array(trees)];
    for (const model of models) {
      const points = new Int16Array(model.length*4);
      for (let j=0;j<model.length;j++) {
        for(let k=0;k<3;k++) points[j*4+k]=Math.round(model[j][k]*128);
        points[j*4+3]=model[j][3];
      }
      assets.push(new Uint32Array([points.length]),points);
    }
    const blob = new Blob(assets).stream().pipeThrough(new CompressionStream('gzip'));
    const bytes = new Uint8Array(await new Response(blob).arrayBuffer());
    let data='';
    for(let i=0;i<bytes.length;i+=32768) data+=String.fromCharCode(...bytes.subarray(i,i+32768));
    return {bake:btoa(data),issues};
  }

  const hit = {} as any;
  const misses = new Set<string>();
  const report = (problem, name, x, y, z) => {
    const { s, across } = course.project(x,z,3200,1500);
    const issue = problem+' '+name+' s='+s.toFixed(1)+' across='+across.toFixed(1)+' y='+y.toFixed(1);
    if (!misses.has(issue)) issues.push(issue);
    misses.add(issue);
  };
  const body = obstacles.contacts;
  for (const [name,x,y,z,type] of probes) {
    if (field.height(x,z)>y+0.1) continue;
    for (const speed of [60,200]) {
      const step = speed/432;
      for (const wing of [false,true]) {
        const direction = speed===60 ? 1 : -1;
        let caught = false;
        for(let d=-0.55;d<=0.55;d+=step) {
          const px=x+direction*d;
          if (body) {
            if (wing) {
              caught = body.capsule(px,y,z-1.64,px,y,z+1.64,0.36,hit) ||
                body.capsule(px,y-2,z-1.4,px,y+2,z+1.4,0.27,hit);
            } else {
              caught = body.capsule(px,y-0.6,z,px,y+0.6,z,0.5,hit) ||
                body.capsule(px-0.75,y,z,px+0.85,y,z,0.31,hit);
            }
          } else if (!wing) {
            caught = obstacles.nearestWall(px,y,z,0.83,hit) || Math.abs(field.roof(px,z)-y)<0.4;
            obstacles.forPosts(px,z,4,(p,r)=>{ if(y>=p.y0 && y<p.y0+p.height && r<p.trunk+0.42) caught=true; });
          } else caught = type===bell;
          if(caught) break;
        }
        if(!caught) {
          if (info && issues.length < 5) console.log('solid detail',name,x,y,z,type,body.capsule(x,y,z,x,y,z,1,hit),hit.distance);
          report(wing?'wing':'body',name,x,y,z);
        }
      }
    }
  }
  const visible = (x,y,z) => {
    if (field.height(x,z)>y-0.4) return true;
    for (let i=Math.round(x*4)-2;i<=Math.round(x*4)+2;i++) for (let j=Math.round(y*4)-2;j<=Math.round(y*4)+2;j++) for (let k=Math.round(z*4)-2;k<=Math.round(z*4)+2;k++) {
      if ((x-i/4)**2+(y-j/4)**2+(z-k/4)**2 <= 0.16 && cells.get(block(i,j,k))?.[index(i,j,k)]) return true;
    }
    return false;
  };
  for (const wall of new Set([...obstacles.walls.values()].flat())) {
    const x=(wall.ax+wall.bx)/2,z=(wall.az+wall.bz)/2;
    if(!inside(x,z)) continue;
    for(let y=Math.max(wall.y0,field.height(x,z))+0.5;y<wall.y1;y+=1) {
      if (!visible(x,y,z) && (!body || obstacles.backed(x,y-0.85,z))) {
        let support = false;
        for (let a = -0.85; a <= 0.86; a += 0.1) if (visible(x,y+a,z)) support = true;
        if (!support) report('invisible','wall '+wall.owner,x,y,z);
      }
    }
  }
  if (body) {
    const data = body.data;
    for (let i = 0; i < data.length; i+=72) {
      const k = body.key(i);
      const row = cells.get(k);
      for(let p=0; p<64; p++) {
        let bits = data[i+8+p];
        while (bits) {
          const bit = 31-Math.clz32(bits & -bits);
          bits &= bits-1;
          if(row?.[p*8+bit]) continue;
          const x=(Math.floor(k/4194304)-1024)*2+(p>>3)/4;
          const z=(Math.floor(k/2048)%2048-1024)*2+(p&7)/4;
          const y=(k%2048)*2+bit/4;
          if(!visible(x,y,z)) report('invisible','material '+data[i+6],x,y,z);
        }
      }
    }
  }
  return {issues};
}
