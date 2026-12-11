import * as T from 'three';
import {object,box,round,oval} from '../forms.js';
import {buildBridge} from '../bridge.js';

export function build() {
  const g=new T.Group(); g.name='PondCourt';
  buildBridge(object(g,'bridge','TimberBridge',0,0,'src/bridge.js'));
  for(const side of [-1,1]) {
    const p=object(g,'lantern-'+side,'StoneLantern',side*3.65,1.25);
    round(p,.48,.55,.20,8,0x69685c,0,.10,0);
    round(p,.17,.24,.74,8,0x89867a,0,.54,0);
    box(p,.70,.15,.70,0x736f65,0,.97,0);
    for(const x of [-.22,.22]) for(const z of [-.22,.22]) box(p,.11,.48,.11,0x827d73,x,1.22,z);
    round(p,.14,.57,.28,4,0x645f55,0,1.61,0).rotation.y=Math.PI/4;
    oval(p,.14,.19,.14,0x827e70,0,1.82,0);
  }
  const tree=object(g,'maple','JapaneseMaple',-3.7,-2.8);
  round(tree,.18,.36,2.3,9,0x514236,0,1.15,0);
  for(let i=0;i<14;i++) {
    const a=i*2.4,r=1.25+Math.sin(i)*.45;
    const b=round(tree,.055,.13,1.65,7,0x584639,r*.46*Math.cos(a),2.38,r*.46*Math.sin(a));
    b.rotation.z=-.8*Math.cos(a); b.rotation.x=.8*Math.sin(a);
    oval(tree,1.05,.54,.87,[0x9f3028,0xc34d26,0xac291c][i%3],r*Math.cos(a),3+.29*Math.sin(i*3),r*Math.sin(a));
  }
  const fish=[];
  for(let i=0;i<3;i++) {
    const koi=object(g,'koi-'+i,'Koi',i-1,1.4);
    oval(koi,.30,.07,.10,i%2 ? 0xffdeb7 : 0xe7813a,0,.06,0);
    oval(koi,.11,.045,.12,0xdf904a,-.27,.055,0);
    fish.push(koi);
  }
  g.userData.update=t=>fish.forEach((f,i)=>{f.position.x=(i-1)*1.2+.32*Math.sin(t+i); f.rotation.y=.4*Math.cos(t+i);});
  return g;
}
