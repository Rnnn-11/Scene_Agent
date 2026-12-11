import {box} from './forms.js';

export function buildBridge(g) {
  for(let n=-10;n<=10;n++) {
    const x=n*.29, y=.20+.74*(1-(n/10)**2);
    const board=box(g,.30,.15,1.26,0x926443,x,y,0);
    board.rotation.z=-.48*n/10;
    if(n%5===0) for(const sign of [-1,1]) {
      box(g,.12,.69,.12,0x6d4531,x,y+.35,sign*.61);
    }
  }
  for(const x of [-2.78,2.78]) for(const z of [-.49,.49]) box(g,.17,.36,.18,0x574135,x,.18,z);
}
