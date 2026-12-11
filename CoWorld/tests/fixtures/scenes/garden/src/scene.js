import {build as build0} from './zones/pond_court.js';
import {heightAt, buildEnv} from './env.js';
export async function createScene({THREE,renderer,loaders}) {
  const scene=new THREE.Scene();
  const ctx={THREE,renderer,loaders,scene,heightAt,assets:{}};
  const env=buildEnv(ctx);
  const zones=[build0(ctx)];
  for(const z of zones){z.userData.c3d_zone=z.name;scene.add(z);}
  return {scene,cameras:[{"name": "Arrival", "position": [8.0, 4.6, 10.0], "lookAt": [0.0, 1.0, 0.0], "fov": 45.0}, {"name": "Bridge", "position": [3.8, 2.5, 5.1], "lookAt": [0.0, 1.0, 0.0], "fov": 48.0}],update(t,dt){env.update(t,dt);for(const z of zones) z.userData.update?.(t,dt);}};
}
