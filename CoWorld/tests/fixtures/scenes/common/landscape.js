import * as T from 'three';
import {Water} from 'three/addons/objects/Water.js';
import {makeSky} from './lib/sky.js';
import {box, oval} from './forms.js';

export function landscape(scene,garden) {
  const haze = garden ? 0xc9c6a1 : 0xa48c99;
  scene.background=new T.Color(haze);
  scene.fog=new T.Fog(haze,20,115);
  makeSky(scene,{elevationDeg:garden ? 22 : 1,azimuthDeg:35});
  const key=new T.DirectionalLight(garden ? 0xffe3b1 : 0xffbea1,garden ? 2.4 : 1.4);
  key.position.set(14,13,9);
  key.castShadow=true;
  key.shadow.mapSize.set(2048,2048);
  Object.assign(key.shadow.camera,{left:-22,right:22,top:22,bottom:-22});
  scene.add(key,new T.HemisphereLight(garden ? 0xffead1 : 0x9eb5f4,0x645a4f,1.35));
  const ground=box(scene,220,1,220,garden ? 0xc1af89 : 0x514e55,0,-0.52,0);
  ground.name='Ground';
  for(let n=0;n<25;n++) {
    const a=n*6.283/25;
    const hill=oval(scene,17,5+3*Math.sin(n*2.6),11,garden ? 0x48624b : 0x4d536a,65*Math.cos(a),1,65*Math.sin(a));
    hill.name='SkyRidge';
  }
  const surface=new T.PlaneGeometry(garden ? 7.2 : 125,garden ? 4.3 : 75,96,64);
  surface.rotateX(-Math.PI/2);
  const pos=surface.attributes.position;
  const original=pos.array.slice();
  if(garden) {
    for(let i=0;i<pos.count;i++) {
      const u=original[i*3]/3.6,v=original[i*3+2]/2.15;
      pos.setXYZ(i,3.6*u*Math.sqrt(1-v*v/2),0,2.15*v*Math.sqrt(1-u*u/2));
    }
  }
  const size=128, normalBytes=new Uint8Array(size*size*4);
  for(let j=0;j<size;j++) for(let i=0;i<size;i++) {
    const u=2*Math.PI*i/size,v=2*Math.PI*j/size,k=4*(j*size+i);
    const dx=.20*Math.sin(3*u+2*v)+.13*Math.cos(5*u-v);
    const dz=.32*Math.cos(u+5*v)+.13*Math.sin(3*u-4*v);
    normalBytes.set([128+110*dx,128+110*dz,246,255],k);
  }
  const normals=new T.DataTexture(normalBytes,size,size);
  normals.wrapS=normals.wrapT=T.RepeatWrapping;
  normals.magFilter=T.LinearFilter; normals.needsUpdate=true;
  // Water's reflector expects a local XY surface and a world-space upward normal.
  surface.rotateX(Math.PI/2);
  const water=new Water(surface,{textureWidth:512,textureHeight:512,waterNormals:normals,
    sunDirection:new T.Vector3(-.4,.32,-.82).normalize(),sunColor:garden ? 0xffe7ba : 0xf5bba2,
    waterColor:garden ? 0x436553 : 0x345264,distortionScale:garden ? .75 : 1.15,fog:true});
  water.rotation.x=-Math.PI/2;
  water.material.uniforms.size.value=garden ? 4.5 : 3.5;
  water.name='Water'; water.position.set(0,0.035,garden ? 0 : 36.9);
  scene.add(water);
  if(garden) {
    for(let i=0;i<62;i++) {
      const z=(i-30)*0.20;
      const half=Math.abs(z)<2.3 ? 3.85*Math.sqrt(Math.max(0,1-z*z/5.29)) : 0;
      for(const sign of [-1,1]) box(scene,9-half,0.018,0.041,0xb2a17d,sign*(half+9)/2,-0.009,z);
    }
  } else {
    const quay=box(scene,38,0.84,6,0x706860,0,0.40,-3.9);
    quay.name='GroundQuay';
    for(let i=-18;i<=18;i++) box(scene,.95,.23,.16, i%3 ? 0x8d786b : 0x9b8878,i,.65,-.83);
  }
  return {update(t) {
    water.material.uniforms.time.value=t*1.3;
    for(let i=0;i<pos.count;i++) {
      const x=pos.getX(i),y=pos.getY(i);
      pos.setZ(i,.030*Math.sin(x*2+y*3-t*2)+.019*Math.cos(x*3-y*1.7+t*1.8));
    }
    pos.needsUpdate=true; surface.computeVertexNormals();
  }};
}
