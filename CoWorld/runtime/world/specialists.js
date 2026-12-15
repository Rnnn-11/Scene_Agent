// Executable design parameters, independent of camera distance.
export function detailHouse(T, root, spec, tools, design) {
  const {box, material} = tools;
  const trim = material(design.trim);
  const tile = material(design.roof);
  const accent = material(design.accent);
  const trimNames = new Set(['Cornice', 'Surround', 'Sill', 'Mullion', 'Transom', 'Lintel', 'Belt']);
  for (const face of ['Front', 'East', 'Rear', 'West', 'Roof']) {
    const panel = root.getObjectByName(face);
    if (!panel?.children.length) throw Error('Missing architectural component ' + spec.id + '/' + face);
    panel.userData.coworldId = 'cw3/' + spec.id + '/' + face;
    panel.userData.editPaths = ['src/assets/cw3_' + spec.id + '.js'];
    for (const piece of [...panel.children]) {
      if (piece.name === 'Tiles') piece.material = tile;
      if (trimNames.has(piece.name)) piece.material = trim;
      if (piece.name === 'Door') piece.material = accent;
      if (piece.name !== 'Glass') continue;
      const {x, y} = piece.position;
      const {width: w, height: h} = piece.geometry.parameters;
      if (design.detail === 'shutters') {
        for (const side of [-1, 1]) {
          box(panel, 'Shutter', w*.21, h*1.04, .055, accent, x+side*w*.69, y, .09);
          for (const v of [-.31, .31]) {
            box(panel, 'Shutter rail', w*.19, h*.055, .04, trim, x+side*w*.69, y+h*v, .126);
          }
        }
      } else if (design.detail === 'planters') {
        box(panel, 'Window box', w*.86, .14, .17, accent, x, y-h*.55+.11, .19);
        for (const dx of [-.28, 0, .28]) {
          const leaf = tools.mesh(panel, 'Leaves', new T.IcosahedronGeometry(.105, 0),
            material(0x435632), x+w*dx, y-h*.55+.2, .19);
          leaf.scale.x = w*1.25;
        }
      }
    }
  }
  return root;
}

export function lightScene(T, scene, spec) {
  const sun = new T.DirectionalLight(spec.key, spec.key_strength);
  const fill = new T.HemisphereLight(spec.sky, spec.ground, spec.fill_strength);
  sun.name = 'CoWorld key';
  fill.name = 'CoWorld fill';
  const az = spec.azimuth_deg*Math.PI/180, el = spec.elevation_deg*Math.PI/180;
  sun.position.set(Math.sin(az)*Math.cos(el), Math.sin(el), Math.cos(az)*Math.cos(el)).multiplyScalar(50);
  scene.add(sun, fill);
  return {sun, fill};
}
