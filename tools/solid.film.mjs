import { chromium } from 'playwright-core';
import { mkdirSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { gpuArgs, slot } from './gpu.mjs';

const dir = '.cache/shots/solid';
mkdirSync(dir, { recursive:true });
const free = await slot();
const browser = await chromium.launch({channel:'chrome',headless:true,args:gpuArgs()});
try {
  const page = await browser.newPage({viewport:{width:640,height:360}});
  await page.routeWebSocket(/.*/,()=>{});
  await page.route('**/src/rehearse.ts*',route=>route.fulfill({contentType:'text/javascript',
    body:'export function rehearse(q,game,renderer,frame) {window.renderFrame = frame;}'}));
  page.on('pageerror',e=>console.error(e.message.slice(0,200)));
  page.on('console',m=>{if(m.type()==='error') console.error(m.text().slice(0,200))});
  await page.goto('http://localhost:5231/?fixed=0.016667&q=low&bare');
  await page.waitForFunction(()=>window.renderFrame||document.body.dataset.error,null,{timeout:41000});
  const error = await page.evaluate(()=>document.body.dataset.error);
  if(error) throw Error(error);
  const names = await page.evaluate(async()=>{
    const {cases,reset} = await import('/tools/solid.cases.ts');
    const {Contact,solid} = await import('/src/world/course/contacts.ts');
    const {game:g} = window, f=g.flight;
    const runs=cases(g.course,f.field);
    document.querySelector('#ui').style.display='none';
    const still={steer:0,pitch:0,hold:false,pressed:false,released:false};
    g.bot={controls:still,update:()=>still};
    const probe=new Contact();
    window.take=(i,frame)=>{
      const r=runs[i];
      if (!frame) {
        g.begin(r.s,r.speed);
        reset(f,r);
        g.track.reset(f);
        g.show.avatar.reset(g.track.view,f);
        g.show.eyes.snap(g.track.view,f);
        g.watch=()=>{
          const cam=g.stage.camera,p=cam.position;
          if(f.obstacles.contacts.capsule(p.x,p.y,p.z,p.x,p.y,p.z,0.16,probe,solid)) window.clips++;
          g.stage.post.lens.clear();
          if(r.name==='under'||r.name==='deck') return;
          const [x,y,z]=r.camera;
          const h=r.h,at=g.track.view.pos;
          cam.near = 0.08;
          const side=['pylon','net','rail'].includes(r.name)?-1:1;
          cam.position.set(Math.cos(h)*x*side-Math.sin(h)*z,y,Math.sin(h)*x*side+Math.cos(h)*z).add(at);
          cam.up.set(0,1,0);
          cam.lookAt(at.x+Math.sin(h)*1.25,at.y+1.7,at.z-Math.cos(h)*1.25);
          cam.fov=53;
          cam.updateProjectionMatrix();
        };
        window.clips=0;
        for(let a=0;a<4;a++) window.renderFrame(0);
      } else {
        for(let a=0;a<6;a++) window.renderFrame(1/60);
      }
      return [f.mode,window.clips,f.pos.y.toFixed(1),g.ride.time.toFixed(2)];
    };
    return runs.map(r=>r.name);
  });
  for (const [i,name] of names.entries()) {
    if(process.argv.length>2 && !process.argv.slice(2).includes(name)) continue;
    const log=[];
    for(let j=0;j<6;j++) {
      log.push(await page.evaluate(([i,j])=>window.take(i,j),[i,j]));
      await page.screenshot({path:dir+'/'+name+'_'+j+'.jpg',type:'jpeg',quality:91});
    }
    console.log(name,log.map(([m,n,y,t])=>m[0]+y+'@'+t+'/'+n).join(' '));
    const base=dir+'/'+name;
    execFileSync('ffmpeg',['-loglevel','error','-y','-framerate','10','-i',base+'_%d.jpg','-vf','format=yuv420p','-c:v','libx264','-preset','ultrafast',base+'.mp4']);
    execFileSync('ffmpeg',['-loglevel','error','-y','-i',base+'.mp4','-vf','scale=400:225,tile=3x2','-frames:v','1',base+'.jpg']);
  }
} finally {
  await browser.close();
  free();
}
