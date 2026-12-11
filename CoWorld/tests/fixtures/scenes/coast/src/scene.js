import {build as build0} from './zones/quayside.js';
import {build as build1} from './zones/waterfront.js';
import {heightAt, buildEnv} from './env.js';
export async function createScene({THREE,renderer,loaders}) {
  const scene=new THREE.Scene();
  const ctx={THREE,renderer,loaders,scene,heightAt,assets:{}};
  const env=buildEnv(ctx);
  const zones=[build0(ctx), build1(ctx)];
  for(const z of zones){z.userData.c3d_zone=z.name;scene.add(z);}
  return {scene,cameras:[{"name": "Harbour", "position": [12.0, 6.0, 16.0], "lookAt": [0.0, 2.0, -2.0], "fov": 48.0}, {"name": "Facade", "position": [2.0, 3.3, 5.0], "lookAt": [-2.0, 1.9, -3.0], "fov": 50.0}],update(t,dt){env.update(t,dt);for(const z of zones) z.userData.update?.(t,dt);}};
}
