import fs from 'node:fs/promises';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {browserOptions, launchCaptureBrowser} from './browser.mjs';
const [ws,out,defaultRuntime,planPath]=process.argv.slice(2);
const rt=process.env.C3D_RUNTIME_JS || defaultRuntime;
const plan=JSON.parse(await fs.readFile(planPath));
const {serveDirs,launchBrowser,importMapHtml}=await import(pathToFileURL(path.join(rt,'lib/host_env.mjs')));
const html='<!doctype html>'+importMapHtml()+'<body></body>';
const host=await serveDirs({mounts:{'/src/':path.join(ws,'src'),'/assets/':path.join(ws,'public/assets')},
  routes:{'/host':{body:html,type:'text/html'},'/capture.mjs':{body:await fs.readFile(new URL('./frame_host.mjs',import.meta.url)),type:'text/javascript'}}});
let runner,page;
try {
  runner=await launchCaptureBrowser(launchBrowser, rt); page=await runner.browser.newPage();
  await page.setRequestInterception(true);
  page.on('request',req=>req.url().startsWith(host.base+'/') || req.url().startsWith('data:') ? req.continue() : req.abort());
  await page.goto(host.base+'/host', browserOptions());
  const info=await page.evaluate(async p=>(await import('/capture.mjs')).boot(p),plan);
  const frames=[];
  for(let i=0;i<plan.frames;i++) {
    const key=[0,Math.floor(plan.frames/2),plan.frames-1].includes(i);
    const passes=plan.views ? ['rgb','instance'] : key ? ['rgb','gray','instance','semantic','region','depth'] : ['gray'];
    const {camera,media}=await page.evaluate((i,p)=>window.sample(i,p),i,passes);
    const tag=String(i).padStart(3,'0'); const files={};
    for(const [pass,b64] of Object.entries(media)) {
      files[pass]=pass+'-'+tag+'.png';
      await fs.writeFile(path.join(out,files[pass]),Buffer.from(b64,'base64'));
    }
    frames.push({index:i,t_sec:camera.t_sec,camera,passes:files});
  }
  await fs.writeFile(path.join(out,'frames.json'),JSON.stringify({...info,renderer:runner.renderer,frames}));
} finally {
  if(page) await page.close();if(runner) await runner.release();await host.close();
}
