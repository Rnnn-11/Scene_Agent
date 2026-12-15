// V4 pitched houses. Keep detail independent of camera distance and layer.
export function finishHouse(T, root, spec, tools, style) {
  const {box, material} = tools;
  const {size: [w, h, d], variant} = spec;
  if (Math.min(w, d) < 2 || h < 2.5) return root;
  if (/\b(brick|brickwork|masonry)\b|砖墙|砖房|砖砌/i.test(spec.brief + ' ' + style)) {
    addMasonry(T, root, variant);
  }
  const roof = root.getObjectByName('Roof');
  const eave = root.getObjectByName('Masonry').geometry.parameters.height;
  const trim = root.getObjectByName('Cornice').material;
  const metal = material(0x564c43, .64, .24);
  const base = material([0x756457, 0x8f8272, 0x635951][variant % 3]);
  const shades = [0x476067, 0x39494c, 0x273b40, 0x556367];
  const chimney = roof.getObjectByName('Chimney');
  const crown = chimney.position.y + chimney.geometry.parameters.height / 2;
  box(roof, 'Coping', .47, .08, .55, base, chimney.position.x, crown, chimney.position.z);
  box(roof, 'Ridge', .16, .09, d + .14, metal, 0, h - .01, 0);
  for (const [i, name] of ['Front', 'East', 'Rear', 'West'].entries()) {
    const wall = root.getObjectByName(name);
    const width = i % 2 ? d : w;
    const sign = (variant + i) % 2 ? 1 : -1;
    const height = Math.min(.34, eave * .07);
    box(wall, 'Plinth', width, height, .085, base, 0, height / 2, .03);
    box(wall, 'Downpipe', .075, eave - .19, .08, metal, sign * (width / 2 - .12),
        (eave - .19) / 2, .085);
    let index = 0;
    for (const opening of [...wall.children]) {
      const {x, y} = opening.position;
      if (opening.name === 'Glass') {
        const choice = (variant * 3 + 7 * index++ + i) % 11;
        opening.material = material(shades[choice % shades.length], .28, .19);
        if (choice < 3) {
          const {width: a, height: b} = opening.geometry.parameters;
          box(wall, 'Lintel', a * 1.2, .085, .14, trim, x, y + b * .55, .065);
        }
      }
      if (opening.name === 'Door') {
        const {width: a, height: b} = opening.geometry.parameters;
        const wood = material([0x2c433d, 0x4d291e, 0x304054][variant % 3]);
        opening.material = wood;
        for (const u of [-.19, .19]) {
          for (const v of [.26, .57]) {
            box(wall, 'Door panel', a * .31, b * .25, .036, wood, x + u * a, b * v, .143);
          }
        }
        box(wall, 'Transom light', a * .82, b * .16, .025, material(0x19282d, .2), x, b * .85, .14);
        box(wall, 'Transom bar', .035, b * .16, .03, wood, x, b * .85, .165);
        box(wall, 'Pull', .045, .17, .075, material(0xbb9658, .32, .45), x + a * .39, b * .43, .16);
        box(wall, 'Threshold', a * 1.12, .085, .24, trim, x, .043, .11);
      }
    }
  }
  return root;
}

// Map mortar joints in local metres so side returns match the front and rear.
function addMasonry(T, house, variant) {
  const pixels = new Uint8Array(256 * 256 * 4);
  let seed = variant + 19;
  for (let y = 0; y < 256; y++) {
    const row = Math.floor(y / 8);
    for (let x = 0; x < 256; x++) {
      const offset = x + (row % 2) * 8;
      const col = Math.floor(offset / 16) % 16;
      const joint = offset % 16 === 0 || y % 8 === 0;
      seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
      const tone = 202 + ((row * 71 + col * 51 + row * col + variant * 7) % 39) + (seed >>> 28);
      const value = joint ? 158 : tone;
      const index = (y * 256 + x) * 4;
      pixels[index] = pixels[index + 1] = pixels[index + 2] = value;
      pixels[index + 3] = 255;
    }
  }
  const map = new T.DataTexture(pixels, 256, 256);
  map.wrapS = map.wrapT = T.RepeatWrapping;
  map.generateMipmaps = true;
  map.minFilter = T.LinearMipmapLinearFilter;
  map.magFilter = T.LinearFilter;
  map.needsUpdate = true;
  const finish = house.getObjectByName('Masonry').material.clone();
  finish.map = map;
  for (const name of ['Masonry', 'Gables', 'Chimney']) {
    const piece = house.getObjectByName(name);
    const {position, normal, uv} = piece.geometry.attributes;
    for (let i = 0; i < position.count; i++) {
      const along = Math.abs(normal.getX(i)) > .5 ? position.getZ(i) : position.getX(i);
      uv.setXY(i, along / 4, (position.getY(i) + piece.position.y) / 4);
    }
    piece.material = finish;
  }
}
