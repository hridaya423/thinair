import { headless } from './headless';
import { Contact, Matter, solid } from '../src/world/course/contacts';
import { half } from '../src/world/track';
import { HURDLES, TRUNKS } from '../src/world/hurdles';

const {ground:{field,obstacles},course} = headless();
const hit = new Contact();
const marks = new Map();
for (let s=1868; s<=4520; s+=0.25) {
  if (HURDLES.some(h=>s>h.s-3 && s<h.s+h.length+3)) continue;
  const p=course.at(s),h=course.heading(s);
  for(let u=-half(s)+0.25; u<half(s)-0.24; u+=0.25) {
    const x=p.x+u*Math.cos(h),z=p.z+u*Math.sin(h),y=field.height(x,z);
    const kind=obstacles.contacts!.capsule(x,y+0.48,z,x,y+1.58,z,0.22,hit,solid);
    if(!kind || kind===Matter.Trunk && TRUNKS.some(t=>Math.abs(s-t.s)<2 && Math.abs(u-t.at)<2)) continue;
    if(hit.y<field.height(hit.x,hit.z)+0.3) continue;
    const key=kind*10000+Math.floor(s/10);
    const mark=marks.get(key);
    if(!mark || Math.abs(mark.u)>Math.abs(u)) marks.set(key,{s,u,x,y,z,kind});
  }
}
for(const middle of [2852,2960,3304]) {
  let width=0, best=0;
  for(let u=-7;u<=7;u+=0.25) {
    let free = true;
    for(let s=middle-9;s<=middle+12;s+=0.25) {
      const p=course.at(s),h=course.heading(s);
      const x=p.x+u*Math.cos(h),z=p.z+u*Math.sin(h),y=field.height(x,z);
      if (Math.abs(u)>half(s) || obstacles.contacts!.capsule(x,y+0.48,z,x,y+1.44,z,0.42,hit,solid)) {
        free=false;
        break;
      }
    }
    width=free ? width+0.25 : 0;
    best=Math.max(best,width);
  }
  console.log(middle,'continuous clear width',best-0.25);
  if(best-0.25<5) process.exitCode=1;
}
if(process.argv.includes('--all')) for(const {s,u,x,y,z,kind} of marks.values()) console.log(s.toFixed(1),u.toFixed(1),kind,x.toFixed(1),y.toFixed(1),z.toFixed(1));
