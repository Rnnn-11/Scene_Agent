"""Emit deterministic, separately importable Three.js modules inside the candidate."""
import json
from pathlib import Path

from ..workspace import Failure, filehash, digest

SDK = Path('runtime/world/sdk.js')
FACADES = Path('runtime/world/facades.js')
SPECIALISTS = Path('runtime/world/specialists.js')
LIB = 'src/assets/cw3_sdk.js'
ASSEMBLY = 'src/assets/cw3_assembly.js'


def compile_modules(world, plan, custom, *, facades=False, designs=None):
    ordered = world.order(plan)
    if {n.id for n in ordered if n.kind in ('custom', 'motion')} != set(custom):
        raise Failure('invalid_graph', 'missing or unrelated author output')
    modules = {LIB: SDK.read_text()}
    if facades:
        modules[LIB] += '\n' + FACADES.read_text()
    assembly = ["import {kit} from './cw3_sdk.js';"]
    if designs:
        modules[LIB] += '\n' + SPECIALISTS.read_text()
        assembly.append("import {lightScene} from './cw3_sdk.js';")
    bindings = []
    zones = {r.id: r.zone for r in plan.regions}
    for i, node in enumerate(ordered):
        if node.kind == 'group':
            continue
        data = json.dumps(node.model_dump(), ensure_ascii=False, sort_keys=True)
        if node.id in custom:
            modules[node.path] = custom[node.id]
        elif designs and node.kind == 'building':
            design = json.dumps(designs['buildings'][node.id], ensure_ascii=False)
            style = json.dumps(world.style, ensure_ascii=False)
            modules[node.path] = (
                "import {make, finishHouse, detailHouse} from './cw3_sdk.js';\n"
                f"export const spec = {data};\nexport const design = {design};\n"
                "export function build(T, tools) {\n"
                f"  const root = finishHouse(T, make(T, spec, tools), spec, tools, {style});\n"
                "  return detailHouse(T, root, spec, tools, design);\n}\n")
        elif facades and node.kind == 'building':
            style = json.dumps(world.style, ensure_ascii=False)
            modules[node.path] = ("import {make, finishHouse} from './cw3_sdk.js';\n"
                                  f"export const spec = {data};\n"
                                  "export function build(T, tools) { return finishHouse(T,make(T,spec,tools),spec,tools," + style + "); }\n")
        else:
            modules[node.path] = ("import {make} from './cw3_sdk.js';\n"
                                  f"export const spec = {data};\n"
                                  "export function build(T, tools) { return make(T,spec,tools); }\n")
        assembly.append(f"import {{build as part{i}}} from './{Path(node.path).name}';")
        bindings.append(f'  add(part{i}, {data}, {json.dumps(zones[node.region])});')
    assembly.append("""
export function mountWorld(T, scene) {
  const zones=new Map(), updates=[], tools=kit(T);
  scene.traverse(n => {if(n.userData.c3d_zone) zones.set(n.userData.c3d_zone,n);});
  scene.updateMatrixWorld(true);
  function add(build, spec, zone) {
    const parent=zones.get(zone);
    if(!parent) throw Error('unbound district '+zone);
    const part=build(T,tools,spec);
    if(!part?.isObject3D) throw Error('invalid part '+spec.id);
""" + ("""    if(spec.kind==='motion' && typeof part.userData.update!=='function') throw Error('missing animation '+spec.id);
""" if designs else "") + """    const anchor=new T.Group();
    anchor.name=spec.id;
    anchor.position.fromArray(spec.base);
    anchor.rotation.y=spec.yaw*Math.PI/180;
    anchor.userData.coworldId='cw3/'+spec.id;
    anchor.userData.editPaths=['src/assets/cw3_'+spec.id+'.js'];
    anchor.add(part);
    parent.attach(anchor);
    if(part.userData.update) updates.push((t,dt)=>part.userData.update(t,dt));
  }
""")
    if designs:
        climate = json.dumps(designs['environment'], ensure_ascii=False)
        assembly.append(f'  const lighting = lightScene(T, scene, {climate});')
        modules[ASSEMBLY] = '\n'.join(assembly + bindings + [
            '  const tick = (t,dt)=>updates.forEach(fn=>fn(t,dt));',
            '  tick.lighting = lighting;', '  return tick;', '}', ''])
        return modules
    assembly += bindings + ['  return (t,dt)=>updates.forEach(fn=>fn(t,dt));', '}']
    modules[ASSEMBLY] = '\n'.join(assembly) + '\n'
    return modules


def install(ws, modules):
    for rel, text in modules.items():
        path = ws / rel
        if path.is_symlink() or (path.exists() and filehash(path) != digest(text.encode())):
            raise Failure('protected_change', rel)
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_text(text)
