import * as T from 'three';
import {object,box,round} from '../forms.js';
export function build() {
  const g=new T.Group(); g.name='Waterfront'; const boats=[];
  for(const [i,x] of [-6,.5,7].entries()) {
    const p=object(g,'boat-'+i,'FishingBoat',x,2.35+i%2*1.9);
    const hull=new T.Shape();
    hull.moveTo(-1.75,0); hull.quadraticCurveTo(-.8,-.95,1.25,-.63);
    hull.lineTo(1.70,0); hull.lineTo(1.25,.63); hull.quadraticCurveTo(-.8,.95,-1.75,0);
    const geo=new T.ExtrudeGeometry(hull,{depth:.44,bevelEnabled:true,bevelThickness:.09,bevelSize:.08,bevelSegments:2});
    geo.rotateX(-Math.PI/2);
    const m=new T.Mesh(geo,new T.MeshStandardMaterial({color:[0x8e4644,0x496c75,0x8b795a][i]})); p.add(m);
    box(p,1.02,.70,.98,0xe2c5a0,.40,.82,0);
    box(p,1.20,.11,1.13,0x555d5c,.40,1.23,0);
    box(p,.57,.28,.025,0x48565e,.40,.91,.50);
    round(p,.046,.058,2,8,0x735842,-.67,1.45,0);
    boats.push(p);
  }
  g.userData.update=t=>boats.forEach((b,i)=>{b.position.y=.10+.10*Math.sin(1.45*t+i); b.rotation.z=.08*Math.sin(t*1.8+i);b.rotation.y=.20*Math.sin(t+i);});
  return g;
}
