import * as T from 'three';
import {object,box,round} from '../forms.js';
import {buildCottage} from '../cottage.js';
export function build() {
  const g=new T.Group(); g.name='Quayside';
  for(const [i,x] of [-8,-2,4].entries()) {
    const house=object(g,'cottage-'+i,'FishingCottage',x,-3.5,i===1 ? 'src/hero.js' : null);
    house.position.y=.82;
    buildCottage(house,[0xb28a68,0x97a5a0,0xb39683][i]);
    if(i===1) detail(house);
  }
  const l=object(g,'lighthouse','Lighthouse',11,-4);
  l.position.y=.82;
  for(let i=0;i<5;i++) round(l,.93-i*.073,1-i*.073,1.08,24,i%2===0 ? 0xddd1ba : 0x96554d,0,.54+i*1.08,0);
  round(l,.98,.98,.14,20,0x474b4d,0,5.47,0);
  const lamp=new T.MeshStandardMaterial({color:0xffe0a1,emissive:0xffc072,emissiveIntensity:2});
  round(l,.44,.44,.73,14,lamp,0,5.89,0);
  for(let i=0;i<8;i++) round(l,.045,.045,.85,6,0x40474b,.61*Math.cos(i*Math.PI/4),5.96,.61*Math.sin(i*Math.PI/4));
  round(l,.05,.88,.50,12,0x62464a,0,6.63,0);
  const pivot=new T.Group(); pivot.position.y=5.92; l.add(pivot);
  const beam=round(pivot,1.02,.08,6,24,new T.MeshBasicMaterial({color:0xffdca0,transparent:true,opacity:.10,depthWrite:false}),3,0,0);
  beam.rotation.z=-Math.PI/2;
  g.userData.update=t=>{pivot.rotation.y=t*.8;};
  return g;
}
import {detail} from '../hero.js';
