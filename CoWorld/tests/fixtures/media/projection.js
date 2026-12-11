export async function createScene({THREE}) {
  const scene=new THREE.Scene();
  const zone=new THREE.Group(); zone.userData.c3d_zone="Calibration";scene.add(zone);
  for(const [id,x] of [["left",-1],["right",1]]) {
    const mesh=new THREE.Mesh(new THREE.BoxGeometry(1,1,1),new THREE.MeshBasicMaterial({color:0xffffff}));
    mesh.name=id;mesh.userData.coworldId=id;mesh.position.set(x,0,-.5);zone.add(mesh);
  }
  return {scene,cameras:[{name:"front",position:[0,0,5],lookAt:[0,0,0],fov:60}],update(){}};
}
