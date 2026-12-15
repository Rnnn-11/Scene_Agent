"""Two fixed rows. Use scripted decisions, actual Three.js, masks and production gallery."""
from coworld.scene_records import ScenePlan, artifact
from coworld.workspace import read, snapshot, write
from coworld.world.active import inspect_assets
from coworld.world.atlas import delivery_atlas
from coworld.world.graph import World
from coworld.world.pipeline import settings
from coworld.world.scheduler import mount, schedule


def test_specialist_streets(tmp_path, cfg, monkeypatch):
    cfg = settings({**cfg, 'active_assets': 6}, specialists=True, max_calls=60)
    plan = ScenePlan(intent_sha256='fixture', capabilities=[], assumptions=[], spatial_relations=[],
        edit_granularity='object', regions=[
            dict(id=name, zone=name, center=[0., 4., z], extents=[20., 11., 10.],
                 editable_paths=[], shared_resources=[], neighbors=[neighbor])
            for name, z, neighbor in [('front', 5., 'rear'), ('rear', -5., 'front')]],
        acceptance=[dict(id='open', text='reopen', intent_ids=[], method='native_reopen', hard=True)])
    write(tmp_path/'scene-plan.json', plan.model_dump())
    def invoke(self, stage, root, log, payload, **kwargs):
        if stage == 'world_director':
            return dict(style='brick', nodes=[
                dict(id=f'{region.id}_{i}', parent=region.id, region=region.id, kind='building',
                     base=[x, 0., region.center[2]], size=[5., 8.5+i*.45, 5.], yaw=0., variant=i,
                     color=['#974b37','#bb966e','#91614a'][i], brief='house', accessible=True,
                     checks=['rear doorway'], layer='core' if region.id=='front' else 'secondary')
                for region in plan.regions for i,x in enumerate([-5.5,0.,5.5])])
        if stage == 'world_district':
            return dict(placements=[], additions=[], rationale='Rows have a clear lane.')
        if stage == 'world_environment':
            return dict(sky='#fff4eb', ground='#dbc1af', key='#ffe8c7', fill_strength=1.7,
                        key_strength=2.7, azimuth_deg=211., elevation_deg=38.,
                        terrain_and_horizon='flat street', checks=['light on rear doors'])
        assert stage == 'world_buildings'
        return dict(houses=[dict(id=n['id'], detail=['planters','shutters','plain'][i],
                                 trim='#ebdbba', roof=['#573233','#34404a','#724835'][i],
                                 accent='#285450', checks=['side returns'])
                            for i,n in enumerate(payload['buildings'])])
    monkeypatch.setattr('coworld.adapters.codex.CodexAgent.invoke', invoke)
    schedule(tmp_path, plan, dict(prompt='Two rows of houses', must_have=[]), cfg, [])
    world = World.model_validate(read(tmp_path/'world/graph.json'))
    ws = tmp_path/'workspace'
    mount(tmp_path, ws, {}, True, specialists=True)
    write(ws/'spec.json', dict(prompt='Two rows of houses'))
    write(ws/'plan.json', plan.model_dump())
    (ws/'src/scene.js').write_text("""
import {mountWorld} from './assets/cw3_assembly.js';
export function createScene({THREE:T}) {
  const scene = new T.Scene();
  scene.background = new T.Color(0xcedce5);
  const ground = new T.Mesh(new T.PlaneGeometry(160,160),new T.MeshStandardMaterial({color:0x827772}));
  ground.rotation.x = -Math.PI/2;
  scene.add(ground);
  for(const zone of ['front','rear']) {
    const group = new T.Group();
    group.userData.c3d_zone = zone;
    scene.add(group);
  }
  const update = mountWorld(T,scene);
  return {scene, update, cameras:[{position:[0,4,12],lookAt:[0.,3.,0.]}]};
}
""")
    snap = snapshot(tmp_path, ws, 'fixture')
    folder = tmp_path/'completion/active-00'
    layers = read(tmp_path/'world/layers.json')
    inspect_assets(ws, folder, plan, world, cfg, layers=layers,
                   survey_dir=tmp_path/'coverage'/snap['revision'])
    ref = artifact(tmp_path, folder/'before/coverage.json')
    selected = dict(snapshot=snap, evidence=[ref.model_dump()])
    atlas = read(tmp_path/delivery_atlas(tmp_path, ws, selected, cfg).path)
    quality = read(tmp_path/atlas['quality']['path'])
    assert len(quality['objects']) == 6
    for row in quality['objects'].values():
        assert row['components']['Rear'] and row['components']['Roof']
        assert row['status'] == 'unverified'  # No semantic judge was invoked.
    assert all(row['status']=='observed' for row in atlas['objects'].values())
