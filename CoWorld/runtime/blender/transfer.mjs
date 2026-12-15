// Execute scene code only in the existing restricted browser, never in Blender.
import fs from 'node:fs/promises';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {browserOptions, launchCaptureBrowser} from '../capture/browser.mjs';
const [ws,out,defaultRuntime]=process.argv.slice(2);
const rt=process.env.C3D_RUNTIME_JS || defaultRuntime;
const {serveDirs,launchBrowser,importMapHtml}=await import(pathToFileURL(path.join(rt,'lib/host_env.mjs')));
const html='<!doctype html>'+importMapHtml()+'<body></body>';
const host=await serveDirs({mounts:{'/src/':path.join(ws,'src'),'/assets/':path.join(ws,'public/assets')},
  routes:{'/host':{body:html,type:'text/html'}}});
let runner,page;
try {
  runner=await launchCaptureBrowser(launchBrowser,rt);
  page=await runner.browser.newPage();
  await page.setRequestInterception(true);
  page.on('request',req=>req.url().startsWith(host.base+'/') || req.url().startsWith('data:') ? req.continue() : req.abort());
  await page.goto(host.base+'/host', browserOptions());
  const size=await page.evaluate(async()=>{
    const T=await import('three');
    const {GLTFLoader}=await import('three/addons/loaders/GLTFLoader.js');
    const {createScene}=await import('/src/scene.js');
    const renderer=new T.WebGLRenderer();
    renderer.setSize(768,432);
    const manager=new T.LoadingManager();
    const loaders={manager,gltf:new GLTFLoader(manager),texture:new T.TextureLoader(manager),cube:new T.CubeTextureLoader(manager)};
    const {scene,cameras,update}=await createScene({THREE:T,renderer,loaders});
    update?.(0,0);
    scene.updateMatrixWorld(true);
    const nodes=[], geometry=[], materials=[], geo=new Map(), mats=new Map(), refs=[];
    const gaps=new Set(['procedural lighting and shader parity','motion outside 0–1.5s']);
    const textures=[], ids=new Map();
    function texture(map) {
      if(!map) return null;
      if(ids.has(map)) return ids.get(map);
      try {
        const image=map.image;
        if(!image || !image.width || !image.height || image.width*image.height>16777216) throw Error();
        const canvas=document.createElement('canvas');
        canvas.width=image.width;
        canvas.height=image.height;
        const ctx=canvas.getContext('2d');
        if(image.data) {
          if(!(image.data instanceof Uint8Array) || image.data.length!==canvas.width*canvas.height*4) throw Error();
          ctx.putImageData(new ImageData(new Uint8ClampedArray(image.data),canvas.width,canvas.height),0,0);
        } else ctx.drawImage(image,0,0);
        if(!map.flipY) {
          ctx.translate(0,canvas.height);
          ctx.scale(1,-1);
          ctx.drawImage(canvas,0,0);
        }
        if(map.rotation || !map.repeat.equals(new T.Vector2(1,1)) || map.offset.lengthSq()) gaps.add('texture transforms');
        ids.set(map,textures.length);
        textures.push({png:canvas.toDataURL().split(',')[1],srgb:map.colorSpace===T.SRGBColorSpace});
        return ids.get(map);
      } catch {
        gaps.add('unsupported base-color texture');
        return null;
      }
    }
    function material(m) {
      if(!mats.has(m)) {
        if(m.normalMap || m.bumpMap || m.roughnessMap) gaps.add('normal, bump and roughness maps');
        if(m.isShaderMaterial) gaps.add('custom shader approximated');
        mats.set(m,materials.length);
        materials.push({map:texture(m.map),name:m.name || m.type, color:m.color?.toArray() || [.23,.32,.35],
          roughness:m.roughness??.7, metalness:m.metalness??0, opacity:m.opacity??1});
      }
      return mats.get(m);
    }
    function mesh(n) {
      const g=n.geometry;
      if(!geo.has(g)) {
        const p=g.getAttribute('position'), uv=g.getAttribute('uv');
        const vertex=Array.from({length:p.count},(_,i)=>[p.getX(i),p.getY(i),p.getZ(i)]);
        const tex=uv ? Array.from({length:p.count},(_,i)=>[uv.getX(i),uv.getY(i)]):null;
        const indices=g.index?.array || vertex.map((_,i)=>i);
        const faces=[], slots=[];
        const start=g.drawRange.start, end=Math.min(indices.length,start+g.drawRange.count);
        for(let i=start;i+2<end;i+=3) {
          faces.push([indices[i],indices[i+1],indices[i+2]]);
          slots.push(g.groups.find(gr=>gr.start<=i && i<gr.start+gr.count)?.materialIndex??0);
        }
        geo.set(g,geometry.length);
        geometry.push({vertex,faces,slots,tex});
      }
      return {geometry:geo.get(g),materials:[].concat(n.material).map(material)};
    }
    function visit(n,parent) {
      if(!n.visible) return;
      const i=nodes.length;
      const entry={parent,name:n.name || n.type,id:n.userData.coworldId,zone:n.userData.c3d_zone,
        matrix:n.matrix.toArray(),keys:[]};
      nodes.push(entry);
      refs.push([n,entry]);
      if(n.isDirectionalLight) entry.sun={color:n.color.toArray(),power:n.intensity,
        direction:n.target.getWorldPosition(new T.Vector3()).sub(n.getWorldPosition(new T.Vector3())).normalize().toArray()};
      if(n.isMesh) {
        const shape=mesh(n);
        if(n.isSkinnedMesh || n.morphTargetInfluences?.length) gaps.add('skinning and morphs');
        if(n.isInstancedMesh) {
          for(let k=0;k<n.count;k++) {
            const local=new T.Matrix4();
            n.getMatrixAt(k,local);
            nodes.push({...shape,name:entry.name+'_'+k,parent:i,matrix:local.toArray(),keys:[]});
          }
          gaps.add('instance colors and per-instance animation');
        } else Object.assign(entry,shape);
      } else if(n.isLine || n.isPoints || n.isSprite) gaps.add('non-mesh primitives');
      for(const c of n.children) visit(c,i);
    }
    visit(scene,null);
    const paths=cameras.map(c=>({name:c.name,keys:[]}));
    function sampleCameras() {
      cameras.forEach((c,i)=>paths[i].keys.push({position:[...c.position],lookAt:[...c.lookAt],fov:c.fov}));
    }
    sampleCameras();
    for(let f=1;f<=36;f++) {
      update?.(f/24,1/24);
      sampleCameras();
      scene.updateMatrixWorld(true);
      for(const [n,entry] of refs) {
        const m=n.matrix.toArray();
        if(entry.keys.length || m.some((v,i)=>Math.abs(v-entry.matrix[i])>1e-6)) {
          if(!entry.keys.length && f>1) entry.keys.push([f,entry.matrix]);
          entry.keys.push([f+1,m]);
        }
      }
    }
    window.transfer=JSON.stringify({nodes,geometry,materials,textures,cameras:paths,gaps:[...gaps]});
    return window.transfer.length;
  });
  const file=await fs.open(out,'wx');
  try {
    for(let i=0;i<size;i+=1000000) await file.writeFile(await page.evaluate(
      start=>window.transfer.slice(start,start+1000000),i));
  } finally {await file.close();}
} finally {
  if(page) await page.close();
  if(runner) await runner.release();
  await host.close();
}
