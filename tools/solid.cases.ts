export function cases(course,field) {
  const at = (s,u) => {
    const p=course.at(s),h=course.heading(s);
    const x=p.x+u*Math.cos(h),z=p.z+u*Math.sin(h);
    return {x,z,y:field.height(x,z),h};
  };
  const bridge = course.project(365,-966,0,Infinity).s;
  const b = at(bridge,0);
  const y = b.y;
  const balcony = {x:295.18,y:1790.508,z:-942.825,h:2.266};
  const net = at(4468,-7.5);
  const run = (name,target,feet,speed=25,vy=0,angle=0,back=6,camera=[4,2.6,6])=>{
    const h=target.h+angle;
    const x=target.x-Math.sin(h)*back,z=target.z+Math.cos(h)*back;
    return {name, x,y:feet,z,h,vy,speed,camera,s:course.project(x,z,3200,1500).s};
  };
  return [
    run('under',b,y+2.7),
    run('underside',b,y+4.3,21,11,0,5.4,[5,-0.4,6]),
    run('deck',b,y+8.25),
    run('rail',b,y+9.56),
    run('landing',b,y+14.2,17,-4.5,Math.PI/2,5,[5,3,6]),
    run('pier',at(bridge,-10.6),y+4.8,25,0,0,6,[4,1.5,7]),
    run('net',net,net.y+0.34,20,0,-1,5),
    run('balcony',balcony,balcony.y+0.1),
    run('roof-edge',balcony,1793.75,23,0),
    run('pylon',at(2060,0),at(2054,0).y+0.1,25,-9),
    run('cabin',at(2736,-4.2),1867.9,25,0,0,6,[6,3.7,5]),
    run('blower',{x:933.111,y:1942.54,z:-395.663,h:1.348},1944.6,25,-5),
  ];
}
export function reset(f,r) {
  f.reset(r.x,r.z,r.h,r.speed,Math.max(0,r.y-f.field.height(r.x,r.z)));
  f.vel.set(Math.sin(r.h)*r.speed,r.vy,-Math.cos(r.h)*r.speed);
  f.climb=Math.atan2(r.vy,r.speed);
}
