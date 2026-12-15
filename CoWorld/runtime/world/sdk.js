// Local axes: +Y up, +Z street. The assembler owns instance transforms.
export function palette(T) {
  const cache = new Map();
  return (color, roughness=.78, metalness=0) => {
    const key = [color, roughness, metalness].join('/');
    if (!cache.has(key)) cache.set(key, new T.MeshStandardMaterial({color, roughness, metalness}));
    return cache.get(key);
  };
}

export function kit(T, material=palette(T)) {
  function mesh(parent, name, geometry, finish, x, y, z) {
    const obj = new T.Mesh(geometry, finish.isMaterial ? finish : material(finish));
    obj.name = name;
    obj.position.set(x,y,z);
    obj.castShadow = obj.receiveShadow = true;
    parent.add(obj);
    return obj;
  }
  function box(parent, name, w,h,d, finish, x,y,z) {
    if (![w,h,d].every(n => n>0 && Number.isFinite(n))) throw Error('bad geometry '+name);
    return mesh(parent,name,new T.BoxGeometry(w,h,d),finish,x,y,z);
  }
  function extrude(parent, name, points, depth, finish) {
    const shape = new T.Shape(points.map(p => new T.Vector2(...p)));
    shape.closePath();
    return mesh(parent,name,new T.ExtrudeGeometry(shape,{depth, bevelEnabled:false}),finish,0,0,-depth/2);
  }
  function group(parent, name) {
    const g=new T.Group();
    g.name=name;
    parent.add(g);
    return g;
  }
  return {mesh,box,extrude,group,material};
}

export function make(T, spec, tools=kit(T)) {
  const {mesh,box,extrude,group,material}=tools;
  const {kind,variant:v,color,size:[w,h,d]}=spec;
  const root=new T.Group();
  if(kind==='building') {
    const rise=Math.min(h*.26, w*(.30+.05*(v%3)));
    const eave=h-rise;
    const trim=[0xf1dfc3,0xd6d2b9,0xd2bb9c][v%3];
    const roof=[0x39404b,0x794337,0x524945][v%3];
    box(root,'Masonry',w,eave,d,color,0,eave/2,0);
    const top=group(root,'Roof');
    extrude(top,'Gables',[[-w/2,eave],[w/2,eave],[0,h-.05]],d,color);
    const slope=Math.atan2(rise,w/2);
    for(const sign of [-1,1]) {
      const tile=box(top,'Tiles',Math.hypot(w/2,rise)+.08,.08,d+.12,
                     roof,sign*w/4,eave+rise/2,0);
      tile.rotation.z=-sign*slope;
    }
    box(top,'Chimney',.38,rise*.57,.48,color,w*.29,h-rise*.32,-d*.18);
    const floors=Math.min(16,Math.max(1,Math.round(eave/3)));
    const story=eave/floors;
    const glass=material(0x30434b,.29,.22);
    for(const [i,name] of ['Front','East','Rear','West'].entries()) {
      const side=group(root,name);
      side.rotation.y=i*Math.PI/2;
      const width=i%2 ? d:w, depth=i%2 ? w:d;
      side.position.set(Math.sin(side.rotation.y)*depth/2,0,Math.cos(side.rotation.y)*depth/2);
      const cols=Math.min(12,Math.max(1,Math.floor(width/(1.75+(v%5)*.09))));
      const pitch=width/cols;
      box(side,'Cornice',width,.13,.14,trim,0,eave-.09,.045);
      for(let f=0;f<floors;f++) {
        if(f) box(side,'Belt',width,.065,.07,trim,0,f*story,.02);
        for(let j=0;j<cols;j++) {
          const x=(j-(cols-1)/2)*pitch;
          const door=f===0 && (i===0 || i===2) && j===v%cols;
          const a=pitch*(door?.61:.53), b=story*(door?.81:.53);
          const y=door?b/2:story*(f+.52);
          box(side,'Surround',a*1.14,b*1.09,.085,trim,x,y,.045);
          box(side,door?'Door':'Glass',a,b,.046,door?0x46372c:glass,x,y,.105);
          if(!door) {
            box(side,'Mullion',a*.055,b,.04,trim,x,y,.14);
            box(side,'Transom',a,b*.043,.04,trim,x,y+.11*b,.14);
            box(side,'Sill',a*1.23,.09,.21,trim,x,y-b*.55,.099);
          }
        }
      }
    }
  } else if(kind==='tree') {
    mesh(root,'Trunk',new T.CylinderGeometry(w*.045,w*.06,h*.54,8),0x59432f,0,h*.27,0);
    const crown=mesh(root,'Crown',new T.IcosahedronGeometry(1,1),color,0,h*.68,0);
    crown.scale.set(w/2,h*.32,d/2);
    crown.rotation.y=v;
  } else if(kind==='path') {
    box(root,'Surface',w,h,d,color,0,h/2,0);
    for(const s of [-1,1]) box(root,'Curb',w*.055,.09,d,0xaaa092,s*w*.468,h+.04,0);
  } else if(kind==='prop') {
    box(root,'Body',w,h,d,color,0,h/2,0);
  } else if(kind!=='group') throw Error('custom task needs an author');
  return root;
}

export function travel(obj, from, to, seconds) {
  if(!(seconds>0)) throw Error('positive trip duration required');
  return t => obj.position.lerpVectors(from,to,Math.max(0,Math.min(1,t/seconds)));
}
