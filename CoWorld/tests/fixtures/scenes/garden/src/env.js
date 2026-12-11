import {landscape} from './landscape.js';
export const SUN_AZIMUTH_DEG=35;
export function heightAt(x,z){return -.02;}
export function buildEnv({scene}){return landscape(scene,true);}
