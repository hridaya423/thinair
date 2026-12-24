import { type Contact, Matter } from './contacts';

export const TRUNK = { width: 0.8, spread: 1.2, widthSeed: 13.7, leanSeed: 29.3, exponent: 1.7, lean: 0.15, angle: 97 };

const THIN = 0.72;

const cell = (x: number, z: number) => x * 4096 + z;
const local = (x: number, y: number, z: number) => (x*64 + z)*64 + y;
const frac = (n: number) => n - Math.floor(n);
const step = (a: number, b: number, v: number) => {
  const t = Math.min(1, Math.max(0, (v-a)/(b-a)));
  return t*t*(3-2*t);
};
const LOPPED = 3;
const FORK = 8;
const BARE = new Set([4, 5, 10]);
const LEAST = 0.28;

export const seedOf = (wide: number, turn: number) => (Math.floor(turn*12) + Math.min(0.95, Math.max(0.01, (wide-TRUNK.width)/TRUNK.spread)) + frac(turn*12)*0.04)/TRUNK.widthSeed;

function girth(rise: number, side: number, seed: number, variant: number) {
  const top = variant < LOPPED && frac(seed*67.3) < 0.1 ? frac(seed*151.7)*0.2+0.72 : 2;
  const ragged = Math.sin(rise*(seed*9+15)+side*1.9+seed*61) + Math.sin(rise*43+side*3.1+seed*131)*0.7;
  const lost = step(0.13,0.05,Math.abs(rise-frac(seed*17.9)*0.6-0.12))*step(0.1,0.6,side)*frac(seed*83.3);
  const bare = frac(seed*191.3) < 0.18 ? step(0,0.7,side)*step(0.92,0.7,rise)*0.55 : 0;
  const slim = frac(seed*23.7)*(0.05+0.21*rise);
  const snapped = step(0.03,0.2,top+side*0.035+ragged*0.012-rise);
  const skirt = step(0.62,0.95,frac(seed*47.9))*0.15;
  const lifted = step(-0.01,0.05,rise-skirt+side*0.02+ragged*0.008);
  return Math.min(1,Math.max(0.3,0.98-slim+ragged*0.1-side*0.06-lost*0.6-bare))*(snapped*lifted*0.85+0.15);
}

class Crown {
  readonly bins = new Map<number, number[]>();
  radius = 0;
  height = 0;
  readonly stem: Int16Array;

  constructor(readonly points: Int16Array, readonly variant: number) {
    this.stem = new Int16Array(points.length/2);
    for (let i=0; i<points.length; i+=4) {
      const x = points[i], y = points[i+1], z = points[i+2];
      this.radius = Math.max(this.radius,Math.hypot(x,z));
      this.height = Math.max(this.height,y);
      const key = local(x>>7,y>>7,z>>7);
      let bin = this.bins.get(key);
      if (!bin) this.bins.set(key, bin=[]);
      bin.push(i);
    }
    const wood = new Map<number, number[]>();
    for (let i=0; i<points.length; i+=4) {
      if (points[i+3] !== Matter.Trunk) continue;
      const level = points[i+1]>>6;
      const list = wood.get(level);
      if (list) list.push(i);
      else wood.set(level,[i]);
    }
    for (let i=0; i<points.length; i+=4) {
      let best = Infinity;
      for (const o of wood.get(points[i+1]>>6) ?? []) {
        const d = (points[o]-points[i])**2 + (points[o+2]-points[i+2])**2;
        if (d>=best) continue;
        best = d;
        this.stem[i/2] = points[o];
        this.stem[i/2+1] = points[o+2];
      }
    }
    if (variant !== FORK) for (const list of wood.values()) {
      for (const axis of [0, 2]) {
        const mean = list.reduce((sum,i) => sum+points[i+axis],0)/list.length;
        for (const i of list) this.stem[i/2+axis/2] = mean;
      }
    }
    for (let i=0; i<points.length; i+=4) if (points[i+3] === Matter.Trunk && points[i+1] > THIN*this.height) points[i+3] = Matter.Leaves;
  }
}

export class Spruces {
  private readonly shapes = new Map<number, Uint8Array>();
  private readonly grid = new Map<number, number[]>();
  private readonly trees: Float32Array;
  private readonly models: Crown[] = [];
  private readonly transforms: Float32Array;

  constructor(bytes: Uint8Array, base: number, count: number, n: number) {
    this.trees = new Float32Array(bytes.buffer, base, count*7);
    this.transforms = new Float32Array(count*7);
    base += this.trees.byteLength;
    for (let i=0; i<n; i++) {
      const size = new Uint32Array(bytes.buffer, base, 1)[0];
      this.models.push(new Crown(new Int16Array(bytes.buffer, base+4, size), i));
      base += 4 + size*2;
    }
    for (let j=0; j<this.trees.length; j+=7) this.insert(j);
  }

  plant(place: Float32Array, extra: Float32Array, kind: Uint8Array) {
    const lookup = new Map<number, number>();
    for (let j=0; j<this.trees.length; j+=7) lookup.set(this.trees[j]*8192+this.trees[j+2],j);
    this.grid.clear();
    this.shapes.clear();
    for (let i=0; i<kind.length; i++) {
      const o = i*4;
      const j = lookup.get(place[o]*8192+place[o+2]);
      if (j === undefined) continue;
      this.trees.set([place[o],place[o+1],place[o+2],place[o+3],extra[o],extra[o+1],kind[i]],j);
      this.insert(j);
    }
  }

  private shape(j: number) {
    let out = this.shapes.get(j);
    if (out) return out;
    const { points, stem, height, variant } = this.models[this.trees[j+6]];
    const seed = this.trees[j+5], lx = Math.cos(seed*211), lz = Math.sin(seed*211);
    out = new Uint8Array(points.length/4).fill(255);
    if (BARE.has(variant)) {
      this.shapes.set(j,out);
      return out;
    }
    for (let i=0; i<out.length; i++) {
      if (points[i*4+3] === Matter.Trunk) {
        if (variant !== FORK) out[i] = 255*Math.min(1,1/(TRUNK.width+frac(seed*TRUNK.widthSeed)*TRUNK.spread));
        continue;
      }
      const x = points[i*4]-stem[i*2], z = points[i*4+2]-stem[i*2+1];
      out[i] = 255*girth(points[i*4+1]/height,(x*lx+z*lz)/(Math.hypot(x,z)||1),seed,variant);
    }
    this.shapes.set(j,out);
    return out;
  }

  private insert(j: number) {
    const t = this.trees, model = this.models[t[j+6]];
    const seed = t[j+5], scale = t[j+4]/128;
    const wide = (TRUNK.width+frac(seed*TRUNK.widthSeed)*TRUNK.spread)*scale;
    const lean = frac(seed*TRUNK.leanSeed)**TRUNK.exponent*TRUNK.lean;
    const c = Math.cos(t[j+3]), s = Math.sin(t[j+3]);
    const height = model.height*scale, reach = model.radius*wide+lean*height;
    this.transforms.set([c,s,Math.cos(seed*TRUNK.angle)*lean,Math.sin(seed*TRUNK.angle)*lean,wide,scale,reach],j);
    for (let i=Math.floor((t[j]-reach)/8);i<=Math.floor((t[j]+reach)/8);i++) {
      for (let k=Math.floor((t[j+2]-reach)/8);k<=Math.floor((t[j+2]+reach)/8);k++) {
        const key = cell(i,k);
        let list = this.grid.get(key);
        if (!list) this.grid.set(key, list = []);
        list.push(j);
      }
    }
  }

  capsule(ax: number, ay: number, az: number, dx: number, dy: number, dz: number, inv: number, radius: number, mask: number, above: number, out: Contact) {
    const t = this.trees, m = this.transforms;
    let best = out.distance*out.distance;
    const low = Math.max(above, Math.min(ay,ay+dy)-radius);
    const high = Math.max(ay,ay+dy)+radius;
    const x0 = Math.floor((Math.min(ax,ax+dx)-radius)/8), x1 = Math.floor((Math.max(ax,ax+dx)+radius)/8);
    const z0 = Math.floor((Math.min(az,az+dz)-radius)/8), z1 = Math.floor((Math.max(az,az+dz)+radius)/8);
    for (let i=x0;i<=x1;i++) for (let k=z0;k<=z1;k++) {
      const list = this.grid.get(cell(i,k));
      if (!list) continue;
      for (let l=0;l<list.length;l++) {
        const j = list[l], model = this.models[t[j+6]], points = model.points;
        const c=m[j], s=m[j+1], u=m[j+2], v=m[j+3], wide=m[j+4], scale=m[j+5];
        if (high<t[j+1]+points[1]*scale || low>t[j+1]+model.height*scale) continue;
        const x = ax-t[j]-(ay-t[j+1])*u, z = az-t[j+2]-(ay-t[j+1])*v;
        const a = (x*c-z*s)/(128*wide), b = (x*s+z*c)/(128*wide);
        const da = ((dx-dy*u)*c-(dz-dy*v)*s)/(128*wide), db = ((dx-dy*u)*s+(dz-dy*v)*c)/(128*wide);
        const r = radius*1.02/(128*wide);
        const r0 = Math.max(points[1]>>7,Math.floor((low-t[j+1])/(128*scale)));
        const r1 = Math.min(model.height>>7,Math.floor((high-t[j+1])/(128*scale)));
        const limit = Math.ceil(model.radius/128);
        const slim = this.shape(j), stem = model.stem;
        const out0 = (v: number) => v < 0 ? v/LEAST : v, out1 = (v: number) => v > 0 ? v/LEAST : v;
        for (let p=Math.max(-limit,Math.floor(out0(Math.min(a,a+da)-r)));p<=Math.min(limit,Math.floor(out1(Math.max(a,a+da)+r)));p++) {
          for (let q=Math.max(-limit,Math.floor(out0(Math.min(b,b+db)-r)));q<=Math.min(limit,Math.floor(out1(Math.max(b,b+db)+r)));q++) {
            for (let h=r0;h<=r1;h++) {
              const bin = model.bins.get(local(p,h,q));
              if (!bin) continue;
              for (let n=0;n<bin.length;n++) {
                const o=bin[n];
                if (!(mask & (1<<points[o+3]))) continue;
                const lift = points[o+1]*scale, py = t[j+1]+lift;
                if (py<low || py>high) continue;
                const g = slim[o/4]/255, sx = stem[o/2], sz = stem[o/2+1];
                const lx = sx+(points[o]-sx)*g, lz = sz+(points[o+2]-sz)*g;
                const px = t[j]+(lx*c+lz*s)*wide+lift*u;
                const pz = t[j+2]+(lz*c-lx*s)*wide+lift*v;
                const f = Math.min(1,Math.max(0,((px-ax)*dx+(py-ay)*dy+(pz-az)*dz)*inv));
                const d = (px-ax-f*dx)**2+(py-ay-f*dy)**2+(pz-az-f*dz)**2;
                if (d>=best) continue;
                best=d;
                out.x=px;
                out.y=py;
                out.z=pz;
                out.kind=points[o+3];
              }
            }
          }
        }
      }
    }
    out.distance = Math.sqrt(best);
  }
}
