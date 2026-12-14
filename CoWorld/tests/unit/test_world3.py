from pathlib import Path
import pytest
from coworld.scene_records import ScenePlan
from coworld.workspace import Failure
from coworld.world.graph import World, Part


def plan():
    return ScenePlan(intent_sha256='f', capabilities=[], assumptions=[], spatial_relations=[],
        edit_granularity='object', regions=[dict(id='town', zone='Town', center=[0.,0.,0.],
        extents=[100.,20.,100.], editable_paths=['src/zones/town.js'],
        neighbors=[], shared_resources=['src/env.js'])], acceptance=[dict(id='a', text='open',
        intent_ids=[], method='native_reopen', hard=True)])


def part(name='rear', kind='building', parent='town'):
    return Part(id=name, parent=parent, region='town', kind=kind, base=[0.,0.,0.],
                size=[5.,10.,8.], yaw=0., variant=5, color='#ba856a', accessible=True,
                brief='rear dwelling', checks=['complete facade'])


def test_graph():
    w = World(style='brick', nodes=[part('block','group'), part(parent='block')])
    p = plan()
    assert [n.id for n in w.order(p)] == ['rear', 'block']
    assert w.permissions(p).regions[0].editable_paths[-1] == part().path
    assert part().path not in p.regions[0].editable_paths


@pytest.mark.parametrize('nodes', [
    [part(),part()], [part('sdk')], [part(parent='absent')], [part('a','group','a')],
    [part('a','group','b'),part('b','group','a')], [part('empty','group')],
    [part().model_copy(update={'region':'other'})],
    [part().model_copy(update={'base':[102.,0.,0.]})]])
def test_invalid_graph(nodes):
    with pytest.raises(Failure):
        World(style='brick',nodes=nodes).order(plan())


def test_native_sdk(tmp_path):
    import subprocess
    from coworld.world.compiler import compile_modules, install
    nodes = [part('house' + str(i), kind) for i, kind in enumerate(['building','tree','path','prop'])]
    modules = compile_modules(World(style='brick', nodes=nodes), plan(), {})
    install(tmp_path, modules)
    three = Path('vendor/3dcodeverse/harness/runtime_js/node_modules/three/build/three.module.js').resolve()
    js = """
import assert from 'node:assert/strict';
import {mountWorld} from './src/assets/cw3_assembly.js';
const scene = new T.Scene(), zone = new T.Group();
zone.userData.c3d_zone='Town';
zone.position.x = 3;
scene.add(zone);
mountWorld(T,scene)(0,0);
assert.equal(zone.children.length,4);
const house = zone.children[0];
assert.equal(house.userData.coworldId,'cw3/house0');
for(const face of ['Front','East','Rear','West']) {
  assert(house.getObjectByName(face).getObjectByName('Glass'));
}
assert(house.getObjectByName('Roof'));
const b=new T.Box3().setFromObject(house);
assert(Math.abs(b.getCenter(new T.Vector3()).x)<.1);
assert(b.max.y>=9.9 && b.min.y>-.12);
"""
    (tmp_path/'verify.mjs').write_text(f"import * as T from '{three.as_uri()}';\n"+js)
    subprocess.run(['node','verify.mjs'], cwd=tmp_path, check=True)
    (tmp_path/part('house0').path).write_text('untracked change')
    with pytest.raises(Failure):
        install(tmp_path,modules)
