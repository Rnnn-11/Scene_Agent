from copy import deepcopy
from pathlib import Path
import subprocess

import pytest

from coworld.coverage_repair import JointDetail, paired_targets
from coworld.scene_records import ScenePlan, verify_artifact
from coworld.workspace import Failure, read, write
from coworld.world.atlas import LayerWorld, within_parts
from coworld.world.graph import Part, World
from coworld.world.massing import (
    clearance_advisories,
    conflicts,
    intersects,
    planned_cameras,
    point_in_volume,
    save_whitebox,
    segment_hits_volume,
)
from coworld.world.pipeline import settings
from coworld.world.quality import FACES, register_quality
from coworld.world.scheduler import mount, schedule
from coworld.world.specialists import District, apply_district


def scene():
    plan = ScenePlan(intent_sha256='fixture', capabilities=[], assumptions=[], spatial_relations=[],
        edit_granularity='object', regions=[
            dict(id='street', zone='Town', center=[0., 5., 0.], extents=[24., 12., 20.],
                 editable_paths=[], shared_resources=[], neighbors=[])],
        acceptance=[dict(id='open', text='reopen', intent_ids=[], method='native_reopen', hard=True)])
    graph = LayerWorld(style='brick', nodes=[
        dict(id=name, kind=kind, parent='street' if kind == 'group' else 'row', region='street',
             layer='secondary', accessible=True, base=[x, 0., 0.], size=[5., 9., 4.],
             yaw=0., variant=2, color='#994433', brief=name, checks=['detail'])
        for name, kind, x in [('row', 'group', 0.), ('a', 'building', -3.), ('b', 'building', 3.),
                              ('bench', 'custom', -9.), ('boat', 'motion', 9.)]])
    return plan, graph


def test_rotated_volumes_and_scope():
    plan, graph = scene()
    world, _ = graph.split()
    a, b = world.nodes[1:3]
    assert not intersects(a, b)
    b.base[0] = 2.
    assert not intersects(a, b)
    b.yaw = 45.
    assert intersects(a, b)
    b.base[1] = 9.
    assert not intersects(a, b)
    b.base = [0., 0., 9.]
    assert conflicts(world, plan, {'street'}) == [dict(kind='outside_region', ids=['b'])]
    b.base = [10., 0., 0.]
    assert conflicts(world, plan, {'street'}) == [
        dict(kind='outside_region', ids=['b']),
        dict(kind='motion_blocked', ids=['b', 'boat']),
    ]
    for key in ['row', 'unknown']:
        with pytest.raises(Failure, match='foreign placement'):
            apply_district(world, plan, 'street', District(placements=[dict(id=key, x=0., z=0., yaw=0.)],
                           additions=[], rationale='invalid'), set())


def test_joint_scope():
    _, graph = scene()
    a, b = graph.nodes[1:3]
    regions = {k: dict(parent='row', region='street') for k in ['a', 'b']}
    items = [JointDetail(region=k, partner=p, quality=55, defect='clash', action='correct', views=['a','b'])
             for k, p in [('a','b'), ('b','a')]]
    assert paired_targets(items[0], items, regions) == items
    regions['b']['parent'] = 'elsewhere'
    with pytest.raises(Failure):
        paired_targets(items[0], items, regions)
    original = {n.oid: dict(zone_id='Town', edit_paths=[n.path], transform=[0]) for n in (a,b)}
    changed = deepcopy(original)
    changed[b.oid]['material'] = 'bronze'
    assert within_parts(original, changed, [a, b])
    assert not within_parts(original, changed, [a])
    changed[a.oid]['transform'] = [10]
    assert not within_parts(original, changed, [a, b])


def test_missing_face_stays_unknown():
    _, layered = scene()
    world, layers = layered.split()
    report = dict(objects={'cw3/a/'+face: dict(views={'view':64}) for face in FACES if face != 'Rear'})
    reviews = dict(a=dict(quality=90, defect=''), b=dict(quality=60, defect='broken door'))
    quality = register_quality(world, layers, report, reviews, {n.id:n.checks for n in world.nodes})
    assert quality['objects']['a']['missing_views'] == ['Rear']
    assert quality['groups']['row']['descendants'] == {'unverified':3, 'defect':1}


def test_schedule_and_native_modules(cfg, tmp_path, monkeypatch):
    plan, layered = scene()
    cfg = settings(cfg, specialists=True, max_calls=60)
    calls = []
    def invoke(self, stage, root, log, payload, **kw):
        calls.append(stage)
        assert not self.cfg['shell_tool']
        if stage == 'world_director':
            return layered.model_dump()
        if stage == 'world_district':
            if 'validation_feedback' not in payload:
                return dict(placements=[dict(id='b', x=-3., z=0., yaw=0.)], additions=[], rationale='invalid')
            assert 'overlapping_buildings' in payload['validation_feedback']['error']
            tree = dict(layered.nodes[1].model_dump(), id='elm', kind='tree', base=[0.,0.,-8.])
            return dict(placements=[], additions=[tree], rationale='tree behind the row')
        assert (tmp_path/'world/whitebox/scene.obj').exists()
        if stage == 'world_environment':
            return dict(sky='#abcdee', ground='#826332', key='#ffdabc', key_strength=2.,
                        fill_strength=1., azimuth_deg=25., elevation_deg=28., terrain_and_horizon='extend',
                        checks=['soft shadows'])
        if stage == 'world_buildings':
            ids = ['a', 'b'] if 'validation_feedback' in payload else ['a', 'a']
            return dict(houses=[dict(id=k, trim='#e0ddd8', roof='#636363', accent='#226655',
                                      detail='shutters' if k=='a' else 'planters', checks=['check sill']) for k in ids])
        if stage in ('world_author', 'world_animation'):
            update = ''
            if stage == 'world_animation' and 'syntax_repair' in payload:
                update = 'root.userData.update = t => {root.position.z=t};'
            return dict(source="export function build(T, tools) { const root=new T.Group();"
                               "tools.box(root,'Hull',1,1,1,0xeeeeee,0,.5,0);" + update + " return root; }")
        raise AssertionError(stage)

    monkeypatch.setattr('coworld.adapters.codex.CodexAgent.invoke', invoke)
    args = (tmp_path, plan, dict(prompt='town', must_have=[]), cfg, [])
    schedule(*args)
    assert calls == ['world_director','world_district','world_district','world_environment',
                     'world_buildings','world_buildings','world_author','world_animation','world_animation']
    graph = World.model_validate(read(tmp_path/'world/graph.json'))
    report = read(tmp_path/'world/whitebox/review.json')
    assert report['graph_sha256'] == graph.fingerprint()
    assert verify_artifact(tmp_path, report['obj']).read_text().count('\no ') == 5
    schedule(*args)
    assert len(calls) == 9
    work = tmp_path/'workspace'
    payload = {}
    mount(tmp_path, work, payload, True, specialists=True)
    assert payload['world_assembly']['environment']['key_strength'] == 2.
    three = Path('vendor/3dcodeverse/harness/runtime_js/node_modules/three/build/three.module.js').resolve()
    js = """
import assert from 'node:assert/strict';
import {mountWorld} from './src/assets/cw3_assembly.js';
const scene = new T.Scene(), zone = new T.Group();
zone.userData.c3d_zone = 'Town';
scene.add(zone);
const tick = mountWorld(T,scene);
assert.equal(tick.lighting.sun.intensity, 2);
assert.equal(zone.children.length, 5);
const a=zone.getObjectByName('a'), b=zone.getObjectByName('b');
for (const name of ['Front','East','Rear','West']) {
  assert.equal(a.getObjectByName(name).userData.coworldId, 'cw3/a/'+name);
  assert(a.getObjectByName(name).getObjectByName('Shutter'));
  assert(b.getObjectByName(name).getObjectByName('Window box'));
}
tick(1.5, 0);
assert.equal(zone.getObjectByName('boat').children[0].position.z, 1.5);
"""
    (work/'verify.mjs').write_text(f"import * as T from '{three.as_uri()}';\n"+js)
    subprocess.run(['node', 'verify.mjs'], cwd=work, check=True)
    (tmp_path/'world/tasks/environment/result.json').write_text('{}')
    with pytest.raises(Failure, match='environment/result.json'):
        schedule(*args)


def test_whitebox_route_motion_and_camera_clearance(tmp_path):
    plan, graph = scene()
    world, _ = graph.split()
    lane = Part(
        id='lane', parent='row', region='street', kind='path',
        base=[0., 0., 5.], size=[12., 0.1, 3.], yaw=0., variant=0,
        color='#888888', accessible=True, brief='quay walkway', checks=['clear width'],
    )
    bridge = Part(
        id='bridge', parent='row', region='street', kind='custom',
        base=[9., 0., 0.], size=[6., 5., 4.], yaw=0., variant=0,
        color='#aa9988', accessible=True, brief='arched bridge', checks=['arch vault'],
    )
    world.nodes.extend([lane, bridge])

    # Clear layout: buildings at z=0 (depth 4 -> z in [-2, 2]) do not block lane (z in [3.5, 6.5])
    # and custom bridge overlapping motion boat is an advisory, not a false error.
    cams = [
        dict(name='QuayView', points=[[0., 2., 5.]]),
        dict(name='Crane', points=[[0., 2., 8.], [0., 4., 5.]]),
    ]
    assert conflicts(world, plan, {'street'}, cameras=cams) == []
    advisories = clearance_advisories(world)
    assert len(advisories) == 1 and advisories[0]['kind'] == 'custom_motion_overlap'
    assert advisories[0]['ids'] == ['bridge', 'boat']

    # Building encroaching onto thin path slab triggers path_blocked (2.5m headroom).
    world.nodes[1].base = [0., 0., 4.]  # building a at z=4 (z in [2, 6]) overlaps lane (z in [3.5, 6.5])
    errs = conflicts(world, plan, {'street'}, cameras=cams)
    assert dict(kind='path_blocked', ids=['a', 'lane']) in errs
    assert dict(kind='camera_collision', ids=['a'], camera='QuayView') in errs
    assert dict(kind='camera_collision', ids=['a'], camera='Crane') in errs

    # Overhead span above 2.5m headroom does not block the walkway.
    world.nodes[1].base = [0., 2.6, 4.]
    assert not any(e['kind'] == 'path_blocked' for e in conflicts(world, plan, {'street'}))

    # Rotated building camera trajectory clip check.
    world.nodes[1].base = [-3., 0., 0.]
    world.nodes[1].yaw = 45.
    assert point_in_volume([-3., 2., 0.], world.nodes[1], margin=0.35)
    assert segment_hits_volume([-8., 2., 0.], [2., 2., 0.], world.nodes[1], margin=0.35)
    assert not segment_hits_volume([-8., 2., 6.], [2., 2., 6.], world.nodes[1], margin=0.35)

    # plan.json camera extraction + whitebox review.json honest verified/unverified reporting.
    write(tmp_path / 'planning/workspace/plan.json', {
        'cameras': [
            {'name': 'Arrival', 'position': [0., 2.5, 6.]},
            {'name': 'Crane', 'position': [0., 2., 8.], 'keyframes': [{'position': [0., 4., 5.]}]},
        ]
    })
    extracted = planned_cameras(tmp_path)
    assert [c['name'] for c in extracted] == ['Arrival', 'Crane']
    assert len(extracted[1]['points']) == 2

    world.nodes[1].yaw = 0.
    save_whitebox(tmp_path, world, plan)
    review = read(tmp_path / 'world/whitebox/review.json')
    assert review['checked_cameras'] == 2
    assert 'route_clearance' in review['verified']
    assert 'motion_volume_clearance' in review['verified']
    assert 'camera_clearance' in review['verified']
    assert 'animation' in review['unverified']
    assert len(review['advisories']) == 1
    assert review['advisories'][0]['kind'] == 'custom_motion_overlap'

