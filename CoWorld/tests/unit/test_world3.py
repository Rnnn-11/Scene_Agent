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


def test_task_recovery(tmp_path,monkeypatch):
    from coworld.world.scheduler import configure,schedule
    cfg=configure(dict(codex={'model':'fixture'} ,budgets={}))
    calls=[]
    def invoke(self,stage,root,log,payload,**kwargs):
        calls.append(stage)
        if stage=='world_director':
            return World(style='brick',nodes=[part(),part('clock','motion')]).model_dump()
        if len(calls)==2:
            raise Failure('interrupted','test')
        return {'source':'export function build(T){return new T.Group()}'}
    monkeypatch.setattr('coworld.adapters.codex.CodexAgent.invoke',invoke)
    args=(tmp_path,plan(),dict(prompt='fixture',must_have=[]),cfg,[])
    with pytest.raises(Failure):
        schedule(*args)
    schedule(*args)
    schedule(*args)
    assert calls==['world_director','world_author','world_author']
    (tmp_path/'world/tasks/author-clock/result.json').write_text('{}')
    with pytest.raises(Failure,match='result.json'):
        schedule(*args)


def test_media_scoped_to_use(tmp_path):
    from coworld.world.media import references
    from coworld.scene_records import artifact
    from coworld.workspace import write
    p=tmp_path/'layout-proposals/video/0.png'
    p.parent.mkdir(parents=True)
    p.write_bytes(b'fixture')
    write(p.parents[1]/'admission.json',dict(decisions=[dict(index=1,admit=True,cue='foam',
        roles=['motion_hint'],targets=['town'],image=artifact(tmp_path,p).model_dump())]))
    assert references(tmp_path,[p],'town')==([],[])
    assert references(tmp_path,[p],'elsewhere',True)==([],[])
    assert references(tmp_path,[p],'town',True)[0]==[p]
    p.write_text('changed')
    with pytest.raises(Failure):
        references(tmp_path,[p],'town',True)


def test_active_evidence():
    from coworld.world.active import next_views
    w=World(style='brick',nodes=[part(),part('b')])
    capture=dict(registry=[dict(object_id='cw3/rear',world_aabb_m=[[-2,0,-2],[2,5,2]]),
                           dict(object_id='cw3/b',world_aabb_m=[[-3,0,-11],[3,10,-4]])])
    data=dict(objects={'cw3/rear':dict(views={}), 'cw3/b':dict(views={'x':5000})})
    views=next_views(w,capture,data,limit=1)
    assert len(views)==2 and all(v['name'].startswith('detail-rear-') for v in views)
    assert not any(v['name'].endswith('-rear') for v in views)
    assert next_views(w,capture,data,skip=['b','rear'])==[]


def test_library_only_accepts_versioned_data(tmp_path):
    from coworld.world.library import freeze
    from coworld.world.compiler import SDK
    from coworld.workspace import write,filehash
    path=tmp_path/'recipes.json'
    data=dict(sdk_sha256=filehash(SDK),sources=['a','b'],recipes=[
        dict(kind='tree',variant=2,color='#438964',independent_sources=2)])
    write(path,data)
    assert freeze(path)['sha256']==filehash(path)
    write(path,dict(data,sources=['a','a']))
    with pytest.raises(Failure):
        freeze(path)
    write(path,dict(data,code='untrusted'))
    with pytest.raises(ValueError):
        freeze(path)
