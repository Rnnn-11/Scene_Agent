"""Matched native captures of both sides of two rows. No API or judge calls."""
from coworld.scene_coverage import inspect_scene, write_gallery
from coworld.scene_records import ScenePlan, verify_artifact
from coworld.workspace import read, write
from coworld.world.atlas import LayerWorld, perimeter_views, summarize
from coworld.world.compiler import compile_modules, install
from coworld.world.scheduler import check_bindings


def test_two_rows(tmp_path, cfg):
    districts = [('front', 5., 'core'), ('rear', -5., 'secondary')]
    plan = ScenePlan(intent_sha256='fixture', capabilities=[], assumptions=[], spatial_relations=[],
        edit_granularity='object', regions=[
            dict(id=name, zone=name, center=[0., 4., z], extents=[19., 11., 10.],
                 editable_paths=[], shared_resources=[], neighbors=[]) for name, z, _ in districts],
        acceptance=[dict(id='open', text='reopen', intent_ids=[], method='native_reopen', hard=True)])
    graph, layers = LayerWorld(style='masonry', nodes=[
        dict(id=f'{name}_{i}', kind='building', parent=name, region=name, layer=layer, accessible=True,
             base=[x, 0., z], size=[5., 8.5 + i*.45, 5.], yaw=0., variant=i,
             color=['#974b37', '#bb966e', '#91614a'][i], brief='rowhouse', checks=['rear facade'])
        for name, z, layer in districts for i, x in enumerate([-5.5, 0., 5.5])]).split()
    measurements = []
    for version in ('v3', 'v4'):
        out = tmp_path / version
        ws = out / 'workspace'
        install(ws, compile_modules(graph, plan, {}, facades=version == 'v4'))
        write(ws / 'spec.json', dict(prompt='two rows of houses'))
        write(ws / 'plan.json', plan.model_dump())
        (ws / 'src/scene.js').write_text("""
import {mountWorld} from './assets/cw3_assembly.js';
export function createScene({THREE:T}) {
  const scene = new T.Scene();
  scene.background = new T.Color(0xcedce5);
  scene.add(new T.HemisphereLight(0xfff4eb, 0xdbc1af, 1.7));
  const sun = new T.DirectionalLight(0xffe8c7, 2.7);
  sun.position.set(-5, 7, -4);
  scene.add(sun);
  const ground = new T.Mesh(new T.PlaneGeometry(160,160),new T.MeshStandardMaterial({color:0x827772}));
  ground.rotation.x = -Math.PI/2;
  scene.add(ground);
  for(const zone of ['front','rear']) {
    const group = new T.Group();
    group.userData.c3d_zone = zone;
    scene.add(group);
  }
  const update = mountWorld(T,scene);
  return {scene, update, cameras:[{position:[0,4,12],lookAt:[0,4,0]}]};
}
""")
        extra = perimeter_views(plan) + [
            dict(name='rear-door', position=[2., 2., -14.], lookAt=[0., 3., -7.5],
                 region='rear', fov=55, far=150.)]
        report = inspect_scene(ws, out, plan, cfg, extra=extra)
        registry = read(verify_artifact(out, report['capture']))
        check_bindings(graph, plan, registry)
        write_gallery(out, report)
        atlas = summarize(graph, layers, report)
        assert atlas['cells']['rear']['secondary']['observed'] == 3
        assert atlas['cells']['front']['core']['observed'] == 3
        measurements.append({r['object_id']: r for r in registry['registry']})
    before, after = measurements
    assert before.keys() == after.keys()
    for oid in before:
        assert before[oid]['transform'] == after[oid]['transform']
        assert before[oid]['geometry_sha256'] != after[oid]['geometry_sha256']
        assert before[oid]['material_sha256'] != after[oid]['material_sha256']
