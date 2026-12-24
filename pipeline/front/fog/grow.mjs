import { mkdirSync, writeFileSync } from 'node:fs';

const out = '.cache/front/fog';
mkdirSync(out, { recursive: true });
const W = 2560, H = 1440, steps = 30, critical = 17.5;
let seed = 481516;
function random() {
  seed ^= seed << 13;
  seed ^= seed >>> 17;
  seed ^= seed << 5;
  return (seed >>> 0) / 4294967296;
}

const field = new Float32Array(W * H);
for (const scale of [460, 202, 98, 47, 19]) {
  const nx = Math.ceil(W / scale) + 1;
  const noise = Float32Array.from({ length: nx * (Math.ceil(H / scale) + 1) }, () => random() - .5);
  const smooth = x => x*x*(3-2*x);
  for (let y = 0; y < H; y++) {
    const fy = smooth((y / scale) % 1);
    for (let x = 0; x < W; x++) {
      const fx = smooth((x / scale) % 1);
      const k = Math.floor(y / scale) * nx + Math.floor(x / scale);
      field[y*W+x] += Math.pow(scale / 460, .38) * (
        (1-fy) * ((1-fx)*noise[k] + fx*noise[k+1]) + fy * ((1-fx)*noise[k+nx] + fx*noise[k+nx+1]));
    }
  }
}
const wetting = new Float32Array(W * H);
for (let y = 0; y < H; y++) {
  for (let x = 0; x < W; x++) {
    const i = y*W+x;
    const d = ((x-1250)/910)**2 + ((y-726)/740)**2;
    wetting[i] = Math.min(2.45, Math.exp(1.55*field[i]-.4));
    field[i] = Math.min(1, Math.exp(-d * Math.exp(.55*field[i])) * .93 + .07);
  }
}
writeFileSync(out+'/plume.bin', field);

const cell = 6, cols = Math.ceil(W/cell), rows = Math.ceil(H/cell);
const grid = Array.from({ length: cols*rows }, () => []);
let drops = [], merges = 0, water = 0, runoff = 0, slides = 0;
const trail = [];
function insert(d, fresh) {
  restart: for (;;) {
    const x0 = Math.max(0,Math.floor((d.x-d.r)/cell)), x1 = Math.min(cols-1,Math.floor((d.x+d.r)/cell));
    const y0 = Math.max(0,Math.floor((d.y-d.r)/cell)), y1 = Math.min(rows-1,Math.floor((d.y+d.r)/cell));
    for (let j = y0; j <= y1; j++) {
      for (let i = x0; i <= x1; i++) {
        for (const b of grid[j*cols+i]) {
          if (!b.alive || (b.x-d.x)**2 + (b.y-d.y)**2 >= (b.r+d.r)**2) continue;
          if (fresh) return false;
          const v = d.r**3 + b.r**3;
          d.x += (b.x-d.x) * (b.r**3/v);
          d.y += (b.y-d.y) * (b.r**3/v);
          d.r = Math.cbrt(v);
          d.speed = Math.max(d.speed, b.speed);
          b.alive = false;
          merges++;
          continue restart;
        }
      }
    }
    for (let j = y0; j <= y1; j++)
      for (let i = x0; i <= x1; i++) grid[j*cols+i].push(d);
    return true;
  }
}

function spawn(count, old) {
  for (let i = 0; i < count; i++) {
    const x = random()*W, y = random()*H;
    const index = Math.floor(y)*W+Math.floor(x);
    const humidity = field[index];
    if (random() > (old ? (1-humidity)**2 * (i<720 ? 1 : wetting[index]) : .19+.81*humidity)) continue;
    const r = old ? .72 + (i < 720 ? 18 : i < 5000 ? 7.8 : 3.1) * random()**2.45 : .18 + .4*random();
    const d = { x, y, r, speed: 0, alive:true };
    if (insert(d, true)) {
      drops.push(d);
      water += r**3;
    }
  }
}

spawn(52000, true);
for (let t = 0; t < steps; t++) {
  for (const bucket of grid) bucket.length = 0;
  for (const d of drops) {
    const idx = Math.min(H-1,Math.floor(d.y))*W+Math.max(0,Math.min(W-1, Math.floor(d.x)));
    const h = field[idx];
    const flux = (.048 + .44*(1-h)**2 * wetting[idx]) * (.7+.6*random()) * (1.65-1.6*t/steps);
    water += flux;
    d.r = Math.cbrt(d.r**3 + flux);
    if (d.r > critical) {
      if (!d.speed) slides++;
      d.speed = Math.min(d.r * .89, d.speed + .32 + (d.r-critical)*1.5);
      d.x += d.speed*(.19*Math.sin(d.y*.041 + d.x*.37) + .39*(random()-.5));
      d.y += d.speed;
      trail.push(d.x,d.y,d.r,t);
      if (d.y-d.r > H || d.x+d.r < 0 || d.x-d.r > W) {
        runoff += d.r**3;
        d.alive = false;
        continue;
      }
    }
    insert(d, false);
  }
  drops = drops.filter(d => d.alive);
  spawn(13000+Math.round(30000*(t/steps)**4),false);
}
const result = new Float32Array(drops.length*4);
let retained = 0;
for (const [i,d] of drops.entries()) {
  retained += d.r**3;
  result.set([d.x,d.y,d.r,d.speed],i*4);
}
const error = Math.abs(1-(retained+runoff)/water);
if (!(error < 1e-9)) throw Error('Water balance failed');
console.log({count:drops.length, merges, slides, water, runoff, error});
console.log([.5,1,1.5,2,3,5,8,12,16].map(r => [r,drops.filter(d=>d.r>r).length]));
writeFileSync(out+'/drops.bin', result);
writeFileSync(out+'/paths.bin', new Float32Array(trail));

