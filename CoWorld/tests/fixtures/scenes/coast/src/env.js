import {landscape} from './landscape.js';
export const SUN_AZIMUTH_DEG=35;
export function heightAt(x,z){return z <= -.90 && z>=-6.9 && Math.abs(x)<=19 ? .82 : -.02;}
export function buildEnv({scene}){return landscape(scene,false);}
