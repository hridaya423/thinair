import { headless } from './headless';
import { HURDLES, LOG } from '../src/world/hurdles';
import { Flight, GRIP } from '../src/rider/flight';
import { Ride } from '../src/game/ride';
import { Pilot } from '../src/game/pilot';
import { Apex } from '../src/game/apex';

const {ground:{field,obstacles},course} = headless();
const dark = {seeds:[],forNear(){},light(){return false},isLit(){return false}};
const dt = 1/120;
const baseline = Object.create(obstacles, { contacts:{value:undefined}, backed:{value:()=>true} });
const reference = new Flight(field,baseline);
reference.impact.resolve = () => undefined;
const old = new Ride(reference,course,dark,[]);
const fresh = new Ride(new Flight(field,obstacles),course,dark,[]);
let tested=0, failures=0;

function drive(ride:Ride, start:number, end:number, speed:number, bold:number, line?:Apex) {
  const pilot = new Pilot(course,{bold,drift:0});
  if (line) Object.assign(pilot,{line});
  ride.start(start,speed);
  const hits:string[] = [];
  let touched = '';
  while(ride.s<end && ride.time<155) {
    ride.step(dt,pilot.update(ride.flight,ride.s,dt,ride.light),ride.time);
    for(const c of ride.cues) if(c.type==='ride') {
      const {type,label} = c.event;
      if(type==='glance' && !touched) touched = label+' '+ride.s.toFixed(1);
      if(type==='crash') hits.push(label+' '+ride.s.toFixed(1)+'/'+ride.across.toFixed(1)+' h='+ride.flight.altitude.toFixed(1));
    }
    ride.cues.length=0;
  }
  return {hits,touched,rescues:ride.rescues};
}

function compare(tag:string,start:number,end:number,speed:number,bold:number,line?:Apex) {
  tested++;
  const before = drive(old,start,end,speed,bold,line);
  const after = drive(fresh,start,end,speed,bold,line);
  if(after.hits.length>before.hits.length || after.rescues>before.rescues) {
    failures++;
    console.log(tag,speed,'before',before,'after',after);
  } else if(process.argv.includes('--stats') && (before.hits.length || after.hits.length)) console.log(tag,speed,before.hits,after.hits);
}
for (const h of HURDLES) for(const lane of h.lanes) {
  const line = new Apex(course,HURDLES.map(k=>k===h?lane:k.lanes[0]),GRIP.snow*0.83,0.7);
  for(const speed of h===LOG && lane===2.8 ? [20,28,36,37,38,39,40,44] : [20,28,36,44]) compare(h.s+'/'+lane,h.s-60,h.s+h.length+6,speed,0.5,line);
}
for(const bold of [0.25,0.5,0.9]) compare('bot '+bold,1868,4520,12,bold);
if (process.argv.includes('--stats')) console.log(tested,'compared',failures,'regressions');
if (failures) process.exitCode=1;
