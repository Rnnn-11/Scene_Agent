import * as T from 'three';
import {box} from './forms.js';

export function buildCottage(g,tone) {
  box(g,3.5,.40,2.65,0x857e73,0,.2,0);
  box(g,3.4,2.25,2.55,tone,0,1.50,0);
  for(const side of [-1,1]) {
    const roof=box(g,3.95,.18,1.79,0x604b49,0,3.02,side*.72);
    roof.rotation.x=side*.55;
  }
  const lit=new T.MeshStandardMaterial({color:0xffcf84,emissive:0xffae55,emissiveIntensity:1.55});
  for(const x of [-1,1]) box(g,.75,.88,.075,lit,x,1.67,1.29);
  box(g,.71,1.63,.08,0x544541,0,1.20,1.29);
  box(g,.40,.91,.42,0x896d63,-1.20,3.42,-.46);
}
