import * as T from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
import {createScene} from '/src/scene.js';

async function hash(value) {
  const bytes = ArrayBuffer.isView(value) ? value : new TextEncoder().encode(JSON.stringify(value));
  const sum = await crypto.subtle.digest('SHA-256', bytes);
  return Array.from(new Uint8Array(sum), b=>b.toString(16).padStart(2,'0')).join('');
}

async function materialKey(m) {
  const data=m.toJSON();
  delete data.uuid; delete data.metadata; delete data.images; delete data.textures;
  if(m.uniforms) {
    data.uniforms={};
    for(const [name,u] of Object.entries(m.uniforms)) {
      const v=u.value;
      data.uniforms[name]=v?.isTexture ? [v.name,v.isRenderTargetTexture, v.image?.data ? await hash(v.image.data) : null] : v?.toArray ? v.toArray() : v;
    }
  }
  for(const k of Object.keys(m)) {
    const tex=m[k];
    if(!tex?.isTexture) continue;
    const image=tex.image;
    let bytes=image?.data;
    if(!bytes && image?.width) {
      const c=document.createElement('canvas'); c.width=image.width; c.height=image.height;
      const ctx=c.getContext('2d');ctx.drawImage(image,0,0);bytes=ctx.getImageData(0,0,c.width,c.height).data;
    }
    data[k]=[tex.name,tex.wrapS,tex.wrapT,tex.colorSpace,tex.matrix.toArray(),bytes ? await hash(bytes) : null];
  }
  return hash(data);
}

export async function boot(plan) {
  const {width,height,fps,frames}=plan;
  const renderer=new T.WebGLRenderer({antialias:false,preserveDrawingBuffer:true});
  renderer.setSize(width,height);
  renderer.toneMapping=T.ACESFilmicToneMapping;
  const manager=new T.LoadingManager();
  const loaders={manager,gltf:new GLTFLoader(manager),texture:new T.TextureLoader(manager),cube:new T.CubeTextureLoader(manager)};
  const {scene,cameras,update}=await createScene({THREE:T,renderer,loaders});
  update?.(0,0); scene.updateMatrixWorld(true);
  const rows=[], meshes=[], owners=new Map(), ids=new Map(), classes=new Map(), regions=new Map();
  const environment={object_id:'__environment__',parts:[],materials:[],triangles:0};
  // The scene can carry its own stable ID above every zone. Keep that identity
  // with the protected environment, outside the editable object and mask tables.
  if(scene.userData.coworldId && !scene.userData.c3d_zone) {
    environment.scene_id=scene.userData.coworldId;
  }
  const geoCache=new Map(),matCache=new Map();
  const shapes=plan.measure_mesh_shape ? new Map() : null;
  const shapeCache=new Map();
  async function geometryKey(g) {
    if(geoCache.has(g)) return geoCache.get(g);
    const attrs=[];
    for(const [name,attr] of Object.entries(g.attributes).sort()) {
      attrs.push([name,attr.itemSize,await hash(attr.array || attr.data.array)]);
    }
    const key=await hash([attrs,g.index ? await hash(g.index.array) : null,g.groups,g.drawRange]);
    geoCache.set(g,key);return key;
  }
  async function visit(n,owner,zone) {
    zone=n.userData.c3d_zone || zone;
    if(n.userData.coworldId && !(n===scene && environment.scene_id)) {
      const id=n.userData.coworldId;
      if(ids.has(id) || id===environment.scene_id) throw Error('duplicate object ID '+id);
      if(!zone) throw Error('missing zone '+id);
      if(!regions.has(zone)) regions.set(zone,regions.size+1);
      if(!classes.has(n.name)) classes.set(n.name,classes.size+1);
      const b=new T.Box3().setFromObject(n,true);
      const paths=n.userData.editPaths || [];
      owner={zone_id:zone,object_id:id,node_name:n.name,parent_id:owner?.object_id||null,class_id:n.name,
        world_aabb_m:[b.min.toArray(),b.max.toArray()],transform:n.matrixWorld.toArray(),edit_paths:paths,editable:paths.length>0,
        instance_id:rows.length+1,region_code:regions.get(zone),class_code:classes.get(n.name),parts:[],materials:[],triangles:0};
      ids.set(id,owner);rows.push(owner);
    }
    if(n.userData.c3d_zone && n.children.some(c=>!c.userData.coworldId)) throw Error('missing stable ID in '+zone);
    if(n.isMesh) {
      const row=owner || environment;
      const local=owner ? new T.Matrix4().fromArray(owner.transform).invert().multiply(n.matrixWorld) : n.matrixWorld;
      const instances=n.isInstancedMesh ? await hash(n.instanceMatrix.array) : null;
      row.parts.push([await geometryKey(n.geometry),local.toArray(),n.visible,instances]);
      if(shapes) {
        const geometry=n.geometry;
        if(!shapeCache.has(geometry)) {
          const position=geometry.attributes.position;
          const {count,itemSize,normalized}=position;
          const coordinates=new Float64Array(count*3);
          for(let i=0;i<count;i++) {
            coordinates[i*3]=position.getX(i);
            coordinates[i*3+1]=position.getY(i);
            coordinates[i*3+2]=position.getZ(i);
          }
          shapeCache.set(geometry,await hash([count,itemSize,normalized,await hash(coordinates),
            geometry.index ? await hash(geometry.index.array) : null,geometry.drawRange]));
        }
        if(!shapes.has(row.object_id)) shapes.set(row.object_id,[]);
        shapes.get(row.object_id).push([shapeCache.get(geometry),local.toArray(),instances,n.count ?? 1]);
      }
      for(const m of [].concat(n.material)) {
        if(!matCache.has(m)) matCache.set(m,await materialKey(m));
        row.materials.push(matCache.get(m));
      }
      row.triangles+=(n.geometry.index?.count ?? n.geometry.attributes.position.count)/3*(n.count ?? 1);
      owners.set(n,owner);meshes.push(n);
    }
    for(const c of n.children) await visit(c,owner,zone);
  }
  await visit(scene,null,null);
  const meshShape={};
  if(shapes) {
    for(const [id, parts] of shapes) meshShape[id]=await hash(parts);
  }
  for(const row of [...rows,environment]) {
    row.geometry_sha256=await hash(row.parts);row.material_sha256=await hash(row.materials);
    if(row!==environment) {
      row.local_geometry_sha256=await hash(row.parts.map(([key,matrix,visible,instances])=>
        [key,matrix.map(value=>Math.round(value*1e9)/1e9),visible,instances]));
    }
    delete row.parts; delete row.materials;
  }
  const target=ids.get(plan.object_id) || rows.find(r=>r.editable);
  if(!target || (plan.object_id && target.object_id!==plan.object_id)) throw Error('missing capture target');
  const original=meshes.map(n=>[n.material,n.visible,n.onBeforeRender]),background=scene.background,fog=scene.fog;
  const noHook=()=>{};
  const cam=new T.PerspectiveCamera(48,width/height,.10,200);
  const close=cameras[cameras.length-1];
  const focus=new T.Vector3().fromArray(close.lookAt),offset=new T.Vector3().fromArray(close.position).sub(focus);
  const axis=new T.Vector3(0,1,0);
  const gray=new T.MeshStandardMaterial({color:0xb9b9b9,roughness:.85,side:T.DoubleSide});
  const codes=new Map();
  function coded(value,depth=false) {
    const key=depth ? 'depth' : value;
    if(!codes.has(key)) codes.set(key,new T.ShaderMaterial({
      side:T.DoubleSide,toneMapped:false,blending:T.NoBlending,
      uniforms:{code:{value:new T.Vector3(value&255,(value>>8)&255,(value>>16)&255).divideScalar(255)}},
      vertexShader:`varying float z;void main(){vec4 p=vec4(position,1.);
      #ifdef USE_INSTANCING
      p=instanceMatrix*p;
      #endif
      p=modelViewMatrix*p;z=-p.z;gl_Position=projectionMatrix*p;}`,
      fragmentShader:depth ? 'varying float z;void main(){float mm=floor(z*1000.+.5);if(mm>65535.) mm=0.;gl_FragColor=vec4(mod(mm,256.)/255.,floor(mm/256.)/255.,0.,1.);}' :
        'uniform vec3 code;void main(){gl_FragColor=vec4(code,1.);}'
    }));
    return codes.get(key);
  }
  function draw(pass) {
    const raw=!['rgb','gray'].includes(pass);
    scene.background=raw ? new T.Color(0) : pass==='gray' ? new T.Color(.42,.42,.42) : background;
    scene.fog=raw ? null : fog;
    for(const [i,n] of meshes.entries()) {
      const owner=owners.get(n);
      n.visible=original[i][1] && (pass==='rgb' || !n.name.startsWith('Sky'));
      n.onBeforeRender=pass==='rgb' ? original[i][2] : noHook;
      const value=(pass==='region' ? owner?.region_code : pass==='semantic' ? owner?.class_code : owner?.instance_id) || 0;
      n.material=pass==='rgb' ? original[i][0] : pass==='gray' ? gray : coded(value,pass==='depth');
    }
    renderer.render(scene,cam);
    return renderer.domElement.toDataURL('image/png').split(',')[1];
  }
  window.sample=(i,passes)=>{
    const inspection=plan.views?.[i];
    const t=inspection ? 0 : i/fps;
    if(i && !inspection) update?.(t,1/fps);
    const authored=plan.mode==='survey' ? cameras[Math.round(i*(cameras.length-1)/Math.max(1,frames-1))] : null;
    if(inspection) {
      cam.fov=inspection.fov;
      cam.far=inspection.far;
      cam.position.fromArray(inspection.position);
      cam.lookAt(new T.Vector3().fromArray(inspection.lookAt));
    } else if(authored) {
      cam.fov=authored.fov;
      cam.position.fromArray(authored.position); cam.lookAt(new T.Vector3().fromArray(authored.lookAt));
    } else {
      cam.fov=close.fov; cam.position.copy(offset).applyAxisAngle(axis,.62*i/Math.max(1,frames-1)).add(focus);
      cam.lookAt(focus);
    }
    cam.updateProjectionMatrix();cam.updateMatrixWorld();
    const camera={camera_id:inspection?.name || authored?.name || 'orbit-'+i,world_from_camera:cam.matrixWorld.toArray(),projection_matrix:cam.projectionMatrix.toArray(),
      near:cam.near,far:cam.far,width,height,t_sec:t};
    const media={};for(const pass of passes) media[pass]=draw(pass);
    for(const [i,n] of meshes.entries()) [n.material,n.visible,n.onBeforeRender]=original[i];
    scene.background=background;scene.fog=fog;
    return {camera,media};
  };
  return {registry:rows,environment,cameras,target:target.object_id,three:T.REVISION,
    ...(shapes ? {mesh_shape:meshShape} : {})};
}
