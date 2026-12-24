import assert from 'node:assert/strict';
import { headless } from './headless';
import { cases, reset } from './solid.cases';
import { Flight } from '../src/rider/flight';
import { netPull } from '../src/world/course/impact';

const {course,ground:{field,obstacles}} = headless();
const f = new Flight(field,obstacles);
const still = {steer:0,pitch:0,hold:false,pressed:false,released:false};
const expected = {
  under:'', underside:'crash wall', deck:'crash wall', rail:'crash rail',
  landing:'touch roof', pier:'crash wall', net:'glance net', balcony:'crash wall',
  'roof-edge':'glance edge', pylon:'crash pylon', cabin:'glance wall', blower:'crash wall',
};

for (const r of cases(course,field)) {
  reset(f,r);
  if (r.name==='net') f.guide.course = r.h+1;
  let stretch = 0;
  for(let j=0;j<(r.name==='net'?150:72);j++) {
    f.step(1/120,still);
    stretch = Math.max(stretch,netPull.length());
  }
  const events = f.events.map(e=>(e.type+' '+e.label).trim());
  const along = (f.pos.x-r.x)*Math.sin(r.h)-(f.pos.z-r.z)*Math.cos(r.h);
  const target = expected[r.name];
  if (target) assert.ok(events.includes(target), r.name+' '+events);
  assert.equal(f.mode==='crash',target.startsWith('crash'),r.name);
  if (r.name==='under') assert.ok(along>12);
  if (r.name==='landing') assert.ok(f.mode==='snow' && along>8);
  if (r.name==='deck' || r.name==='rail' || r.name==='pier') assert.ok(along<6,r.name);
  if (r.name==='net') assert.ok(stretch>0.8 && stretch<1.3 && netPull.length()<0.3 && f.speed<r.speed*0.75);
  if (process.argv.includes('--stats')) console.log(r.name,along.toFixed(1),f.mode,events.join(', '));
}
