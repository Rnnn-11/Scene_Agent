import * as T from 'three';

export function part(parent, geometry, color, x, y, z) {
  const material = color?.isMaterial ? color : new T.MeshStandardMaterial({color, roughness: 0.76});
  const mesh = new T.Mesh(geometry, material);
  mesh.position.set(x, y, z);
  mesh.castShadow = mesh.receiveShadow = true;
  parent.add(mesh);
  return mesh;
}
export function box(p,w,h,d,c,x,y,z) { return part(p,new T.BoxGeometry(w,h,d),c,x,y,z); }
export function round(p,top,base,h,n,c,x,y,z) { return part(p,new T.CylinderGeometry(top,base,h,n),c,x,y,z); }
export function oval(p,w,h,d,c,x,y,z) {
  const m=part(p,new T.IcosahedronGeometry(1,1),c,x,y,z);
  m.scale.set(w,h,d);
  return m;
}
export function object(parent,id,name,x,z,path) {
  const g=new T.Group();
  g.name=name;
  g.userData.coworldId=id;
  g.userData.editPaths=path ? [path] : [];
  g.position.set(x,0,z);
  parent.add(g);
  return g;
}
