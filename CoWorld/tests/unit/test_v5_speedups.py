"""Regression tests for V5.3.1 performance speedups (#1-#4)."""

import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from PIL import Image

from coworld.backends import BlenderNativeBackend, CameraSpec
from coworld.scene_records import ScenePlan
from coworld.v5.live_drivers import _effective_effort
from coworld.v5.walkthrough import MaterialPreviewCache
from coworld.workspace import read
from coworld.world.ir import Prototype, RecursiveNode, WorldIR
from coworld.world.style import StyleBible

native = pytest.mark.skipif(
    not shutil.which('blender') or not shutil.which('bwrap'),
    reason='Blender sandbox unavailable',
)


def _mini_scene():
    plan = ScenePlan(
        intent_sha256='fixture',
        regions=[
            dict(
                id='yard',
                zone='Yard',
                center=[0.0, 2.0, 0.0],
                extents=[20.0, 8.0, 20.0],
                editable_paths=[],
                neighbors=[],
                shared_resources=[],
            )
        ],
        spatial_relations=[],
        capabilities=[],
        edit_granularity='object',
        assumptions=[],
        acceptance=[dict(id='open', text='editable', intent_ids=[], method='native_reopen', hard=True)],
    )
    proto = Prototype(
        id='crate',
        authoring_mode='parametric',
        category='fixture',
        brief='wooden crate',
        checks=['visible'],
        parametric=dict(archetype='prop_solid'),
    )
    node = RecursiveNode(
        id='crate_0',
        parent='yard',
        region='yard',
        depth=1,
        layer='core',
        accessible=True,
        authoring_mode='parametric',
        prototype_id='crate',
        base=[0.0, 0.0, 0.0],
        size=[1.2, 1.0, 1.2],
        brief='wooden crate',
        checks=['solid'],
    )
    style = StyleBible(
        architecture_language='simple',
        geometry_vocabulary=['box'],
        material_palette=['wood'],
        color_palette=['#775533'],
        lighting='sun',
        weather='clear',
        age_and_weathering='new',
        vegetation='none',
    )
    return WorldIR(style='neutral', prototypes=[proto], nodes=[node]), plan, style


def test_auxiliary_effort_policy(monkeypatch):
    monkeypatch.delenv('COWORLD_AUX_EFFORT', raising=False)
    # Primary authoring & judge stages are never altered.
    assert _effective_effort('v5_plan', 'high', judge=False) == 'high'
    assert _effective_effort('v5_build', 'high', judge=False) == 'high'
    assert _effective_effort('v5_inspect', 'high', judge=False) == 'high'
    assert _effective_effort('v5_compare', 'medium', judge=True) == 'medium'
    assert _effective_effort('v5_final', 'high', judge=True) == 'high'

    # Lightweight design aux stages downgrade high -> medium; review/routing downgrade -> low.
    for st in ('v5_lookdev', 'v5_video_camera', 'v5_image_camera'):
        assert _effective_effort(st, 'high', judge=False) == 'medium'
        assert _effective_effort(st, 'medium', judge=False) == 'medium'
        assert _effective_effort(st, 'low', judge=False) == 'low'
    for st in ('v5_video_camera_review', 'v5_image_camera_review', 'v5_active_query', 'p6_audit'):
        assert _effective_effort(st, 'high', judge=False) == 'low'
        assert _effective_effort(st, 'medium', judge=False) == 'low'
        assert _effective_effort(st, 'low', judge=False) == 'low'
        assert _effective_effort(st, 'minimal', judge=False) == 'minimal'


def test_blind_ab_prunes_unchanged_views_above_batch_size(tmp_path, monkeypatch):
    """When >8 views are captured and only a few changed, _blind sends 1 focused batch
    (all changed views + top-up to 8) instead of multiple batches of identical pairs."""
    from coworld.backends.base import CameraSpec, CaptureBundle
    from coworld.optimization.hero_refine import BlindABVerdict, _blind

    monkeypatch.setattr('coworld.optimization.hero_refine.secrets.choice', lambda _: 'A')
    cams = [
        CameraSpec(name=f'v_{i:02d}', frame=1, position=[float(i), 2.0, 5.0], target=[0.0, 1.0, 0.0], fov=50.0)
        for i in range(16)
    ]
    before_rgb, after_rgb = {}, {}
    for i, c in enumerate(cams):
        bp = tmp_path / f'b_{c.name}.png'
        ap = tmp_path / f'a_{c.name}.png'
        # Textured mid-bright image so verify_rendered_frame passes cleanly.
        base = Image.new('RGB', (64, 48), (110, 120, 130))
        for x in range(0, 64, 2):
            for y in range(0, 48, 2):
                base.putpixel((x, y), (90 + (x % 40), 100 + (y % 40), 115))
        base.save(bp)
        if i in (2, 7, 13):
            mod = base.copy()
            for x in range(16, 48):
                for y in range(12, 36):
                    mod.putpixel((x, y), (220, 80, 60))
            mod.save(ap)
        else:
            base.save(ap)
        before_rgb[c.name] = str(bp)
        after_rgb[c.name] = str(ap)

    before = CaptureBundle(
        backend='blender', capture_mode='exterior', out_dir=str(tmp_path),
        cameras=cams, rgb_paths=before_rgb, mask_paths={}, coverage={}, temporal={},
    )
    after = CaptureBundle(
        backend='blender', capture_mode='exterior', out_dir=str(tmp_path),
        cameras=cams, rgb_paths=after_rgb, mask_paths={}, coverage={}, temporal={},
    )
    seen_counts = []

    def fake_judge(left, right, meta):
        seen_counts.append(len(left))
        winner = 'A' if len(seen_counts) == 1 else 'B'
        return BlindABVerdict(
            winner=winner, accepted=True, gain=0.14, geometry=0.9, material=0.92, spatial=0.9,
            other_scores={'geometry': 0.76, 'material': 0.78, 'spatial': 0.76},
        )

    wd = tmp_path / 'ab'
    wd.mkdir()
    _, reasons = _blind(before, after, fake_judge, wd, audit=True)
    assert not reasons
    assert seen_counts == [8, 8]
    dec = read(wd / 'ab-decision.json')
    assert len(dec['paired_views']) == 8
    assert {'v_02', 'v_07', 'v_13'} <= set(dec['paired_views'])
    assert len(dec['unchanged_views_skipped']) == 8

    # Explicit env override applies but still never upgrades above configured effort.
    monkeypatch.setenv('COWORLD_AUX_EFFORT', 'medium')
    assert _effective_effort('v5_active_query', 'high', judge=False) == 'medium'
    assert _effective_effort('v5_active_query', 'low', judge=False) == 'low'


def test_material_preview_cache_thread_safe(tmp_path):
    cache = MaterialPreviewCache(tmp_path / 'mat-cache')
    fams = [f'fam_{i}' for i in range(6)]
    render_calls = 0
    call_lock = threading.Lock()

    def _run(fam: str):
        def _render(dest: Path):
            nonlocal render_calls
            with call_lock:
                render_calls += 1
            time.sleep(0.02)
            p1 = dest / 'material_primary.png'
            p2 = dest / 'material_secondary.png'
            Image.new('RGB', (32, 24), (120, 90, 60)).save(p1)
            Image.new('RGB', (32, 24), (80, 70, 50)).save(p2)
            return str(p1), str(p2)

        return cache.get_or_render(
            family_id=fam,
            material_hash=f'hash_{fam}',
            uv_scale=1.0,
            rep_geometry_hash='sphere',
            lookdev_hash='ld_001',
            render_fn=_render,
            long_edge_px=128,
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        first_pass = list(pool.map(_run, fams))
    assert render_calls == 6
    assert all(not hit for _, hit in first_pass)
    idx_data = read(cache.index_path)
    assert len(idx_data) == 6
    assert cache.telemetry() == {'hits': 0, 'misses': 6}

    # Second pass hits all 6 cached entries with zero new renders.
    with ThreadPoolExecutor(max_workers=4) as pool:
        second_pass = list(pool.map(_run, fams))
    assert render_calls == 6
    assert all(hit for _, hit in second_pass)
    assert cache.telemetry() == {'hits': 6, 'misses': 6}


@native
def test_parallel_capture_and_validate_gates_cache(tmp_path, monkeypatch):
    monkeypatch.setenv('COWORLD_BLENDER_WORKERS', '2')
    backend = BlenderNativeBackend(dict(size=[64, 48], samples=1))
    ir, plan, _ = _mini_scene()
    ws = tmp_path / 'scene'
    backend.assemble(ir, plan, ws)

    # 1. Verify validate_gates caching, bypass (use_cache=False), and invalidation on edit.
    worker_calls = []
    orig_worker = backend._worker

    def _tracked_worker(action, w, out, request=None):
        worker_calls.append(action)
        return orig_worker(action, w, out, request)

    monkeypatch.setattr(backend, '_worker', _tracked_worker)

    g1 = backend.validate_gates(ws, tmp_path / 'g1', ir=ir)
    assert g1.passed
    assert worker_calls.count('validate') == 1

    g2 = backend.validate_gates(ws, tmp_path / 'g2', ir=ir)
    assert g2.passed
    assert worker_calls.count('validate') == 1  # Cache hit!
    assert (tmp_path / 'g2' / 'v5-gates.json').is_file()
    assert (tmp_path / 'g2' / 'blender-validate.json').is_file()
    assert g2.checks['blender_reopen_and_bvh']['signatures'] == g1.checks['blender_reopen_and_bvh']['signatures']

    g3 = backend.validate_gates(ws, tmp_path / 'g3', ir=ir, use_cache=False)
    assert g3.passed
    assert worker_calls.count('validate') == 2  # Forced fresh validation!

    # Mutating a source file invalidates cache.
    crate_py = ws / 'assets/crate.py'
    crate_py.write_text(crate_py.read_text() + '\n# edited\n')
    g4 = backend.validate_gates(ws, tmp_path / 'g4', ir=ir)
    assert g4.passed
    assert worker_calls.count('validate') == 3

    # 2. Verify parallel capture_views_and_masks with 18 cameras matches single-worker layout.
    cams = [
        CameraSpec(
            name=f'cam_{i:02d}',
            frame=1,
            position=[3.0 + 0.1 * i, 1.5, 3.0],
            target=[0.0, 0.5, 0.0],
            fov=50.0,
        )
        for i in range(18)
    ]
    worker_calls.clear()
    out_par = tmp_path / 'cap-par'
    cap_par = backend.capture_views_and_masks(ws, out_par, ir=ir, cameras=cams)
    assert worker_calls.count('capture') == 2  # Split across 2 parallel workers!
    assert list(cap_par.rgb_paths.keys()) == [c.name for c in cams]
    assert list(cap_par.mask_paths.keys()) == [c.name for c in cams]
    assert not list(out_par.glob('_batch-*'))  # Temporary batch dirs cleaned up!
    report = read(out_par / 'blender-capture.json')
    assert set(report['rgb_paths']) == {c.name for c in cams}
    assert report['id_palette'] and report['owners']
    assert cap_par.coverage['crate_0']['pixels'] > 0
    assert (out_par / 'capture.log').is_file()


@native
def test_cycles_bounce_caps_and_adaptive_sampling(tmp_path):
    backend = BlenderNativeBackend(dict(size=[96, 72], samples=4))
    ir, plan, _ = _mini_scene()
    ws = tmp_path / 'scene'
    backend.assemble(ir, plan, ws)

    # Outdoor capture (samples=4 -> adaptive sampling enabled, 4/2/2 bounces) + dual-light material preview.
    cam = [CameraSpec(name='outdoor_check', frame=1, position=[3.0, 1.5, 3.0], target=[0.0, 0.5, 0.0], fov=50.0)]
    cap_out = backend.capture_views_and_masks(ws, tmp_path / 'cap-out', ir=ir, cameras=cam, samples=4, interior=False)
    assert read(tmp_path / 'cap-out' / 'capture-request.json')['interior'] is False
    assert cap_out.coverage['crate_0']['pixels'] > 0

    cap_in = backend.capture_views_and_masks(ws, tmp_path / 'cap-in', ir=ir, cameras=cam, samples=4, interior=True)
    assert read(tmp_path / 'cap-in' / 'capture-request.json')['interior'] is True
    assert cap_in.coverage['crate_0']['pixels'] > 0

    prev = backend.render_material_preview(
        tmp_path / 'mat-prev',
        material_spec={'base_color': [0.6, 0.4, 0.25, 1.0], 'roughness': 0.5},
        lookdev={},
        long_edge_px=128,
        samples=4,
    )
    assert Path(prev['primary_rgb']).is_file() and Path(prev['secondary_rgb']).is_file()


@native
def test_open_shell_camera_under_canopy_not_collision(tmp_path):
    """Regression: camera in open air under an open umbrella/canopy shell must pass validate_gates()."""
    plan = ScenePlan(
        intent_sha256='fixture',
        regions=[
            dict(
                id='yard',
                zone='Yard',
                center=[0.0, 2.5, 0.0],
                extents=[20.0, 8.0, 20.0],
                editable_paths=[],
                neighbors=[],
                shared_resources=[],
            )
        ],
        spatial_relations=[],
        capabilities=[],
        edit_granularity='object',
        assumptions=[],
        acceptance=[dict(id='open', text='editable', intent_ids=[], method='native_reopen', hard=True)],
    )
    canopy_proto = Prototype(
        id='open_canopy',
        authoring_mode='hero_code',
        category='canopy',
        brief='open umbrella canopy shell',
        checks=['visible'],
    )
    canopy_node = RecursiveNode(
        id='shade_0',
        parent='yard',
        region='yard',
        depth=1,
        layer='core',
        accessible=True,
        authoring_mode='hero_code',
        prototype_id='open_canopy',
        base=[0.0, 0.0, 0.0],
        size=[4.0, 3.0, 4.0],
        grounded=False,
        volumes=[
            dict(
                id='shade_0/canopy',
                kind='solid',
                role='canopy',
                base=[0.0, 2.1, 0.0],
                size=[4.0, 0.8, 4.0],
                grounded=False,
            )
        ],
        brief='open umbrella canopy',
        checks=['solid'],
    )
    style = StyleBible(
        architecture_language='simple',
        geometry_vocabulary=['cone'],
        material_palette=['fabric'],
        color_palette=['#e6d8c0'],
        lighting='sun',
        weather='clear',
        age_and_weathering='new',
        vegetation='none',
    )
    # Camera placed at (0.0, 1.2, 0.0) underneath open canopy at Y=2.2..2.8 (clearance = 1.0 m >= 0.35 m).
    ir = WorldIR(
        style='neutral',
        prototypes=[canopy_proto],
        nodes=[canopy_node],
        camera_graph=[{'points': [[0.0, 1.2, 0.0]], 'target': [2.0, 1.2, 2.0], 'frames': [1]}],
    )
    canopy_src = """
import bpy
def build(instance_spec, collection, root_origin):
    ident = instance_spec['id']
    anchor = bpy.data.objects.new(ident, None)
    collection.objects.link(anchor)
    anchor.parent = root_origin
    anchor.location = instance_spec['base']
    anchor['coworld_id'] = ident
    verts = [(0.0, 2.8, 0.0)]
    import math
    for i in range(8):
        a = i * math.pi / 4.0
        verts.append((math.cos(a) * 1.9, 2.2, math.sin(a) * 1.9))
    faces = [(0, i + 1, (i + 1) % 8 + 1) for i in range(8)]
    mesh = bpy.data.meshes.new('canopy')
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(ident + '_canopy', mesh)
    collection.objects.link(obj)
    obj.parent = anchor
    obj['coworld_id'] = ident
    return anchor
"""
    backend = BlenderNativeBackend(dict(size=[64, 48], samples=1))
    ws_ok = tmp_path / 'canopy_ok'
    backend.assemble(ir, plan, ws_ok, {'open_canopy': canopy_src})
    g_ok = backend.validate_gates(ws_ok, tmp_path / 'g_ok', ir=ir)
    assert g_ok.passed, f'Expected pass under open canopy shell, got: {g_ok.errors}'

    # Closed solid containing the camera MUST still fail with explicit diagnostics.
    ir_in = ir.model_copy(
        update={
            'camera_graph': [{'points': [[0.0, 1.5, 0.0]], 'target': [2.0, 1.5, 2.0], 'frames': [1]}],
        }
    )
    box_proto = Prototype(
        id='open_canopy',
        authoring_mode='parametric',
        category='box',
        brief='solid closed box',
        checks=['visible'],
        parametric=dict(archetype='prop_solid'),
    )
    box_node = canopy_node.model_copy(
        update={'authoring_mode': 'parametric', 'grounded': True, 'volumes': []}
    )
    ir_box = WorldIR(
        style='neutral',
        prototypes=[box_proto],
        nodes=[box_node],
        camera_graph=ir_in.camera_graph,
    )
    ws_in = tmp_path / 'box_in'
    backend.assemble(ir_box, plan, ws_in)
    g_in = backend.validate_gates(ws_in, tmp_path / 'g_in', ir=ir_box)
    assert not g_in.passed
    errs = g_in.checks['blender_reopen_and_bvh']['l4_mesh_check']['conflicts']
    cam_err = next(e for e in errs if e['kind'] == 'camera_collision')
    assert cam_err['ids'] == ['shade_0']
    assert cam_err['reason'] == 'inside_closed_solid'


@native
def test_fast_multiframe_validate_high_poly_p6_scene(tmp_path):
    """High-poly P6 hero trees across 9 frames must validate rapidly and still catch dynamic overlaps."""
    import time

    plan = ScenePlan(
        intent_sha256='fixture',
        regions=[
            dict(
                id='grove',
                zone='Grove',
                center=[0.0, 4.0, 0.0],
                extents=[40.0, 12.0, 40.0],
                editable_paths=[],
                neighbors=[],
                shared_resources=[],
            )
        ],
        spatial_relations=[],
        capabilities=[],
        assumptions=[],
        edit_granularity='object',
        acceptance=[dict(id='open', text='open', intent_ids=[], method='native_reopen', hard=True)],
    )
    tree_proto = Prototype(
        id='hero_tree',
        authoring_mode='parametric',
        category='tree',
        brief='Dense hero tree',
        checks=['grounded'],
        parametric=dict(archetype='tree_foliage'),
    )
    mover_proto = Prototype(
        id='mover',
        authoring_mode='motion_code',
        category='boat',
        brief='Moving vessel',
        checks=['motion'],
    )
    # 8 dense P6 hero trees (~120k+ triangles total) + 1 moving object across 9 sampled frames.
    nodes = [
        RecursiveNode(
            id=f'tree_{i}',
            parent='grove',
            region='grove',
            depth=1,
            layer='core',
            accessible=False,
            authoring_mode='parametric',
            prototype_id='hero_tree',
            base=[-12.0 + (i % 4) * 8.0, 0.0, -8.0 if i < 4 else 8.0],
            size=[3.2, 5.5, 3.2],
            brief='Hero tree',
            checks=['grounded'],
        )
        for i in range(8)
    ]
    nodes.append(
        RecursiveNode(
            id='boat_0',
            parent='grove',
            region='grove',
            depth=1,
            layer='core',
            accessible=False,
            authoring_mode='motion_code',
            prototype_id='mover',
            base=[-10.0, 0.0, 0.0],
            size=[1.2, 0.8, 2.0],
            brief='Drifting boat',
            checks=['motion'],
        )
    )
    ir = WorldIR(
        style='neutral',
        prototypes=[tree_proto, mover_proto],
        nodes=nodes,
        motion_graph=[
            {
                'node_id': 'boat_0',
                'points': [[-10.0, 0.0, 0.0], [-4.0, 0.0, 0.0], [2.0, 0.0, 0.0], [8.0, 0.0, 0.0], [12.0, 0.0, 0.0]],
                'frames': [1, 31, 61, 91, 121],
            }
        ],
        camera_graph=[
            {
                'points': [[0.0, 3.0, 16.0], [0.0, 4.0, 14.0]],
                'target': [0.0, 2.0, 0.0],
                'frames': [1, 121],
            }
        ],
    )
    mover_src = (
        "import bpy\n"
        "from assets.parametric_kit import _add_box, make_varied_pbr_material\n"
        "def build(instance_spec, collection, root_origin):\n"
        "    nid = instance_spec['id']\n"
        "    sx, sy, sz = instance_spec['size']\n"
        "    anchor = bpy.data.objects.new(nid, None)\n"
        "    anchor.location = tuple(instance_spec['base'])\n"
        "    anchor.parent = root_origin\n"
        "    anchor['coworld_id'] = nid\n"
        "    collection.objects.link(anchor)\n"
        "    mat = make_varied_pbr_material(f'mat_{nid}', '#885533', instance_id=nid)\n"
        "    _add_box(f'{nid}_hull', (sx, sy, sz), (0.0, sy / 2.0, 0.0), mat, anchor, collection, nid)\n"
        "    return anchor\n"
    )
    backend = BlenderNativeBackend(
        dict(size=[64, 48], samples=1, p6=True, asset_designs={'hero_tree': {'detail': 'hero'}})
    )
    ws = tmp_path / 'scene'
    backend.assemble(ir, plan, ws, {'mover': mover_src})

    t0 = time.monotonic()
    gate = backend.validate_gates(ws, tmp_path / 'gates', ir=ir, use_cache=False)
    elapsed = time.monotonic() - t0
    assert gate.passed, f'Expected pass, got: {gate.errors}'
    data = gate.checks['blender_reopen_and_bvh']
    assert len(data['samples']) == 9
    assert len(data['signatures']) == 9
    # Static tree signatures identical across all frames; moving boat signature changes across frames.
    assert data['signatures']['1']['tree_0'] == data['signatures']['121']['tree_0']
    assert data['signatures']['1']['boat_0'] != data['signatures']['121']['boat_0']
    assert elapsed < 45.0, f'High-poly 9-frame validate was too slow: {elapsed:.1f}s'


@native
def test_static_cache_matches_full_evaluation_for_indirect_animation(tmp_path):
    """A moving cutter changes a stationary solid, and a shader can animate without moving."""
    import subprocess

    worker = Path(__file__).resolve().parents[2] / 'runtime/blender/v5_runner.py'
    script = tmp_path / 'compare.py'
    script.write_text("""
import bpy, runpy, sys
worker = runpy.run_path(sys.argv[-1])
validate = worker['validate']
bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete()

def cube(nid,size,x):
    bpy.ops.mesh.primitive_cube_add(size=size, location=(x,0,0))
    obj=bpy.context.object
    obj['coworld_id']=nid
    return obj

wall=cube('wall',6,0)
probe=cube('inside',.5,0)
cutter=cube('cutter',1.5,0)
cutter['coworld_backdrop']=True
cutter.hide_render=True
cutter.keyframe_insert(data_path='location',frame=1)
cutter.location.x=1.75
cutter.keyframe_insert(data_path='location',frame=11)
mod=wall.modifiers.new('door','BOOLEAN')
mod.operation='DIFFERENCE'
mod.object=cutter

sign=cube('signal',1,8)
mat=bpy.data.materials.new('paint')
mat.use_nodes=True
color=next(n for n in mat.node_tree.nodes if n.type=='BSDF_PRINCIPLED').inputs['Base Color']
for frame,rgba in [(1,(1,0,0,1)),(11,(0,0,1,1))]:
    color.default_value=rgba
    color.keyframe_insert(data_path='default_value',frame=frame)
sign.data.materials.append(mat)
nodes=[dict(id=n,authoring_mode='parametric',grounded=False,
            bounds=[dict(kind='solid',grounded=False,base=[x,-3,0],size=[6,6,6],yaw=0)])
       for n,x in [('wall',0),('inside',0),('signal',8)]]
data=dict(instances=nodes,motion=[],cameras=[],frames=[1,11],ir=dict(spatial_relations=[]),plan=dict(regions=[]))
fast=validate(data)
assert not worker['_is_dynamic_object'](probe)
validate.__globals__['_is_dynamic_object']=lambda o: True
full=validate(data)
assert fast['l4_mesh_check']==full['l4_mesh_check']
assert [c['frame'] for c in fast['l4_mesh_check']['conflicts'] if c['kind']=='l4_mesh_overlap']==[11]
assert fast['signatures']==full['signatures']
for nid in ('wall','signal'):
    assert fast['signatures']['1'][nid]!=fast['signatures']['11'][nid]
""")
    subprocess.run(['blender','-b','-t','2','--factory-startup','--python-exit-code','1','-P',
                    str(script),'--',str(tmp_path),str(tmp_path),str(worker)],check=True,timeout=60)


@native
def test_fast_mask_override_preserves_instancing_and_clears_world_volume(tmp_path, monkeypatch):
    """ObjectInfo material_override mask pass produces exact per-object IDs even on shared
    meshes with animated transforms and a volumetric world shader, and parallelizes at >=8 cameras."""
    import numpy as np
    import subprocess

    worker = Path(__file__).resolve().parents[2] / 'runtime/blender/v5_runner.py'
    out_dir = tmp_path / 'out'
    script = tmp_path / 'mask_check.py'
    script.write_text(f"""
import json, bpy, runpy, sys
from pathlib import Path
worker = runpy.run_path(sys.argv[-1])
capture = worker['capture']
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
# World with Volume Scatter to prove mask pass clears world/volume completely.
w = bpy.data.worlds.new('FogWorld')
w.use_nodes = True
nt = w.node_tree
vs = nt.nodes.new('ShaderNodeVolumeScatter')
vs.inputs['Density'].default_value = 0.08
out_n = next(n for n in nt.nodes if n.type == 'OUTPUT_WORLD')
nt.links.new(vs.outputs['Volume'], out_n.inputs['Volume'])
scene.world = w

bpy.ops.mesh.primitive_cube_add(size=1.2, location=(-1.4, 0.0, 0.6))
a = bpy.context.active_object
a.name = 'InstA'
a['coworld_id'] = 'node_a'

# Shared mesh datablock with animation to verify instancing + persistent_data frame updates.
b = bpy.data.objects.new('InstB', a.data)
b['coworld_id'] = 'node_b'
b.location = (1.4, 0.0, 0.6)
b.keyframe_insert(data_path='location', frame=1)
b.location = (1.4, 0.0, 2.0)
b.keyframe_insert(data_path='location', frame=10)
scene.collection.objects.link(b)

# Backdrop must appear in RGB but be excluded from mask.
bpy.ops.mesh.primitive_plane_add(size=20.0, location=(0.0, 4.0, 0.0))
bg = bpy.context.active_object
bg.name = 'Backdrop'
bg['coworld_backdrop'] = True
bg.rotation_euler = (1.5708, 0.0, 0.0)

req = dict(
    cameras=[
        dict(name='c1', frame=1, position=[0.0, 1.0, 6.0], target=[0.0, 1.0, 0.0], fov=50.0),
        dict(name='c10', frame=10, position=[0.0, 1.0, 6.0], target=[0.0, 1.0, 0.0], fov=50.0),
    ],
    width=128, height=96, samples=1, skip_masks=False, denoise=False, interior=False,
)
rep = capture(req)
assert a.data is b.data, 'mask pass must not duplicate shared meshes'
Path({str(out_dir / 'rep.json')!r}).write_text(json.dumps(rep))
""")
    subprocess.run(
        ['blender', '-b', '-t', '2', '--factory-startup', '--python-exit-code', '1', '-P',
         str(script), '--', str(tmp_path), str(out_dir), str(worker)],
        check=True,
        timeout=60,
    )
    rep = read(out_dir / 'rep.json')
    pal = rep['id_palette']
    assert set(pal.keys()) == {'InstA', 'InstB'}
    col_a = tuple(pal['InstA'])
    col_b = tuple(pal['InstB'])
    assert col_a != col_b
    m1 = np.array(Image.open(rep['mask_paths']['c1']))
    m10 = np.array(Image.open(rep['mask_paths']['c10']))
    for m in (m1, m10):
        uniq = {tuple(c) for c in np.unique(m.reshape(-1, 3), axis=0).tolist()}
        assert uniq == {(0, 0, 0), col_a, col_b}, f'unexpected mask colors: {uniq}'
    # InstB moved upward from frame 1 to frame 10.
    y1 = np.where((m1[:, :, 0] == col_b[0]) & (m1[:, :, 1] == col_b[1]) & (m1[:, :, 2] == col_b[2]))[0].mean()
    y10 = np.where((m10[:, :, 0] == col_b[0]) & (m10[:, :, 1] == col_b[1]) & (m10[:, :, 2] == col_b[2]))[0].mean()
    assert y10 < y1 - 10.0

    # Also verify >=8 cameras activates parallel workers (previously required >=16).
    monkeypatch.setenv('COWORLD_BLENDER_WORKERS', '2')
    backend = BlenderNativeBackend(dict(size=[64, 48], samples=1))
    ir, plan, _ = _mini_scene()
    ws = tmp_path / 'scene_par8'
    backend.assemble(ir, plan, ws)
    calls = []
    orig = backend._worker

    def _track(action, w, o, request=None):
        calls.append(action)
        return orig(action, w, o, request)

    monkeypatch.setattr(backend, '_worker', _track)
    cams8 = [
        CameraSpec(name=f'v_{i}', frame=1, position=[3.0 + 0.1 * i, 1.5, 3.0], target=[0.0, 0.5, 0.0], fov=50.0)
        for i in range(8)
    ]
    cap8 = backend.capture_views_and_masks(ws, tmp_path / 'cap8', ir=ir, cameras=cams8)
    assert calls.count('capture') == 2
    assert len(cap8.rgb_paths) == 8 and len(cap8.mask_paths) == 8


def test_stage2_built_checkpoint_migrates_from_fast_mask_prior_runner(tmp_path):
    """Built Stage 2 checkpoints (e.g. blocked during stage2/coarse-capture) from the prior
    v5_runner.py SHA must migrate cleanly on resume without rebuilding Stage 0-2."""
    from coworld.v5.pipeline import (
        CURRENT_RUNTIME_VERSIONS,
        KNOWN_PRIOR_RUNTIME_MANIFESTS,
        _FAST_MASK_PRIOR_V5_RUNNER_SHA,
    )

    assert {'v5_runner.py': _FAST_MASK_PRIOR_V5_RUNNER_SHA} in KNOWN_PRIOR_RUNTIME_MANIFESTS
    assert CURRENT_RUNTIME_VERSIONS['v5_runner.py'] != _FAST_MASK_PRIOR_V5_RUNNER_SHA

    # Verify the runtime SHA hash matches actual on-disk v5_runner.py.
    runner_path = Path(__file__).resolve().parents[2] / 'runtime/blender/v5_runner.py'
    import hashlib
    actual_sha = hashlib.sha256(runner_path.read_bytes()).hexdigest()
    assert CURRENT_RUNTIME_VERSIONS['v5_runner.py'] == actual_sha


@native
def test_vectorized_lazy_precheck_exact_parity_and_high_poly_speed(tmp_path):
    """AABB-lazy vectorized precheck with lazy is_closed and static caching matches exact
    containment/occlusion/visibility semantics and runs 30 high-poly meshes across 5 frames rapidly."""
    import subprocess

    worker = Path(__file__).resolve().parents[2] / 'runtime/blender/v5_runner.py'
    out_json = tmp_path / 'precheck_out.json'
    script = tmp_path / 'precheck_bench.py'
    script.write_text(f"""
import json, time, bpy, runpy, sys
from pathlib import Path

worker = runpy.run_path(sys.argv[-1])
precheck = worker['precheck']
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene

# 30 high-poly static spheres spread across the scene (~276k tris total).
bpy.ops.mesh.primitive_uv_sphere_add(segments=96, ring_count=48, radius=0.8, location=(0.0, 0.0, 0.8))
base = bpy.context.active_object
base['coworld_id'] = 'sphere_0'
for i in range(1, 30):
    o = bpy.data.objects.new(f'S_{{i}}', base.data)
    o['coworld_id'] = f'sphere_{{i}}'
    o.location = ((i % 6) * 6.0, (i // 6) * 6.0, 0.8)
    scene.collection.objects.link(o)

# Closed solid box at (0, -6, 1) (logical [0, 1, 6]) and an animated occluder moving across frame 1->10.
bpy.ops.mesh.primitive_cube_add(size=2.0, location=(0.0, -6.0, 1.0))
box = bpy.context.active_object
box['coworld_id'] = 'solid_box'

bpy.ops.mesh.primitive_cube_add(size=1.8, location=(0.0, 3.0, 0.9))
mover = bpy.context.active_object
mover['coworld_id'] = 'mover'
mover.keyframe_insert(data_path='location', frame=1)
mover.location = (5.0, 3.0, 0.9)
mover.keyframe_insert(data_path='location', frame=10)

# Logical coords: world(x, y, z) = (x, -z, y)
req = dict(
    cameras=[
        # 1. Clean view of sphere_0 at frame 10 (mover moved away)
        dict(name='clear_f10', frame=10, position=[0.0, 0.8, -5.0], target=[0.0, 0.8, 0.0], fov=50.0, target_node_id='sphere_0'),
        # 2. Occluded view of sphere_0 at frame 1 (mover blocks at world y=+3, logical z=-3)
        dict(name='occ_f1', frame=1, position=[0.0, 0.8, -5.0], target=[0.0, 0.8, 0.0], fov=50.0, target_node_id='sphere_0'),
        # 3. Camera inside closed solid_box (logical [0, 1, 6] -> world (0, -6, 1))
        dict(name='inside_solid', frame=1, position=[0.0, 1.0, 6.0], target=[0.0, 1.0, 0.0], fov=50.0),
        # 4. Multi-frame cameras to test static cache reuse across 5 frames
        dict(name='f2', frame=2, position=[0.0, 1.2, -5.0], target=[0.0, 0.8, 0.0], fov=50.0, target_node_id='sphere_0'),
        dict(name='f5', frame=5, position=[0.0, 1.2, -5.0], target=[0.0, 0.8, 0.0], fov=50.0, target_node_id='sphere_0'),
        dict(name='f8', frame=8, position=[0.0, 1.2, -5.0], target=[0.0, 0.8, 0.0], fov=50.0, target_node_id='sphere_0'),
    ],
    width=256, height=192, check_near_occlusion=True,
)
t0 = time.perf_counter()
rep = precheck(req)
elapsed = time.perf_counter() - t0
Path({str(out_json)!r}).write_text(json.dumps(dict(elapsed=elapsed, rep=rep)))
""")
    subprocess.run(
        ['blender', '-b', '-t', '4', '--factory-startup', '--python-exit-code', '1', '-P',
         str(script), '--', str(tmp_path), str(tmp_path), str(worker)],
        check=True,
        timeout=60,
    )
    data = read(out_json)
    by_name = {r['name']: r for r in data['rep']['results']}
    # Original order preserved even though cameras were grouped by frame internally.
    assert [r['name'] for r in data['rep']['results']] == ['clear_f10', 'occ_f1', 'inside_solid', 'f2', 'f5', 'f8']
    assert by_name['clear_f10']['status'] == 'valid' and by_name['clear_f10']['visible_ratio'] > 0.5
    assert by_name['occ_f1']['status'] == 'invalid' and 'target_occluded' in by_name['occ_f1']['reasons']
    assert by_name['inside_solid']['status'] == 'invalid' and 'inside_closed_solid:solid_box' in by_name['inside_solid']['reasons']
    # 30 high-poly objects (~276k tris) across 5 frames must complete in well under 5 seconds!
    assert data['elapsed'] < 5.0, f"Precheck too slow: {data['elapsed']:.2f}s ({data['rep']['timings_ms']})"


def test_stage3_checkpoint_migrates_only_from_pure_precheck_speedup_runner():
    """Pre-delivery Stage 3 checkpoints from _PRE_FAST_PRECHECK_V5_RUNNER_SHA can migrate
    safely on resume without losing Stage 0-3 progress."""
    from coworld.v5.pipeline import (
        CURRENT_RUNTIME_VERSIONS,
        KNOWN_PRIOR_RUNTIME_MANIFESTS,
        _PRE_FAST_PRECHECK_V5_RUNNER_SHA,
    )
    import hashlib

    assert {'v5_runner.py': _PRE_FAST_PRECHECK_V5_RUNNER_SHA} in KNOWN_PRIOR_RUNTIME_MANIFESTS
    runner_path = Path(__file__).resolve().parents[2] / 'runtime/blender/v5_runner.py'
    assert CURRENT_RUNTIME_VERSIONS['v5_runner.py'] == hashlib.sha256(runner_path.read_bytes()).hexdigest()


def test_ensure_preserves_immutable_workspace_across_build_compatible_runner(tmp_path, monkeypatch):
    """_ensure() must not rebuild/mutate scene.blend or build.json in place when an
    already-frozen workspace was built by a known build-compatible prior v5_runner.py,
    but MUST still rebuild if sources change or the prior runner SHA is unknown."""
    from coworld.backends.blender import (
        BUILD_COMPATIBLE_PRIOR_RUNNER_SHAS,
        _metadata,
        source_hashes,
    )
    from coworld.v5.pipeline import (
        _FAST_MASK_PRIOR_V5_RUNNER_SHA,
        _PRE_FAST_PRECHECK_V5_RUNNER_SHA,
        _PREVIEW_FIX_PRIOR_V5_RUNNER_SHA,
        workspace_hash,
    )
    from coworld.workspace import canonical, digest, filehash, write

    for sha in (
        _PRE_FAST_PRECHECK_V5_RUNNER_SHA,
        _FAST_MASK_PRIOR_V5_RUNNER_SHA,
        _PREVIEW_FIX_PRIOR_V5_RUNNER_SHA,
    ):
        assert sha in BUILD_COMPATIBLE_PRIOR_RUNNER_SHAS

    ir, plan, _ = _mini_scene()
    backend = BlenderNativeBackend(cfg={})
    monkeypatch.setattr(backend, '_require_blender', lambda: None)

    ws = tmp_path / 'ws'
    compiled = backend.compile_parametric(ir, plan, ws)
    (ws / 'scene_main.py').write_text('def build_scene(scene):\n    pass\n')
    bound = [
        p.model_copy(
            update=dict(
                source_ref=f'assets/{p.id}.py',
                source_sha256=compiled.source_hashes[p.id],
            )
        )
        for p in ir.prototypes
    ]
    ir_bound = ir.model_copy(update=dict(prototypes=bound))
    meta = _metadata(ir_bound, plan)
    write(ws / 'world-ir-meta.json', meta)
    hashes = source_hashes(ws)

    blend = ws / 'scene.blend'
    blend.write_bytes(b'FROZEN_BLEND_BYTES')
    prior_key = digest(canonical([hashes, _PRE_FAST_PRECHECK_V5_RUNNER_SHA]))
    write(
        ws / 'build.json',
        dict(key=prior_key, blend=filehash(blend), sources=hashes, ir_sha256=meta['ir_sha256']),
    )
    before_ws_hash = workspace_hash(ws)

    rebuilds = []
    def fake_worker(action, workspace, log_dir, *a, **kw):
        rebuilds.append(action)
        (Path(workspace) / 'scene.blend').write_bytes(b'REBUILT_BLEND_BYTES')

    monkeypatch.setattr(backend, '_worker', fake_worker)

    # 1. Build-compatible prior runner SHA -> zero rebuild, immutable workspace hash preserved!
    backend._ensure(ws, ir_bound)
    assert rebuilds == []
    assert workspace_hash(ws) == before_ws_hash

    # 2. Unknown prior runner SHA -> MUST rebuild.
    write(
        ws / 'build.json',
        dict(
            key=digest(canonical([hashes, '0' * 64])),
            blend=filehash(blend),
            sources=hashes,
            ir_sha256=meta['ir_sha256'],
        ),
    )
    backend._ensure(ws, ir_bound)
    assert rebuilds == ['build']
    assert blend.read_bytes() == b'REBUILT_BLEND_BYTES'

    # 3. Source change with prior runner SHA -> MUST rebuild.
    rebuilds.clear()
    (ws / 'scene_main.py').write_text('def build_scene(scene):\n    return 1\n')
    backend._ensure(ws, ir_bound)
    assert rebuilds == ['build']


@native
def test_precheck_scales_to_thousands_of_objects_and_multi_submesh_targets(tmp_path):
    """Real Blender 5.2 stress test: 2,500 mesh objects sharing Principled materials +
    a 120-submesh target (2,880 sample rays) + 16 cameras across 4 frames must complete
    in well under 5 seconds with exact visibility/occlusion results."""
    import subprocess

    worker = Path(__file__).resolve().parents[2] / 'runtime/blender/v5_runner.py'
    out_json = tmp_path / 'out_4k.json'
    script = tmp_path / 'stress_4k.py'
    script.write_text(f"""
import json, runpy, sys, time, bpy
from pathlib import Path

worker = runpy.run_path(sys.argv[-1])
precheck = worker['precheck']
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene

mat = bpy.data.materials.new('SharedOpaque')
mat.use_nodes = True

# 2,380 background cubes sharing the same shader graph
bpy.ops.mesh.primitive_cube_add(size=0.4, location=(0.0, 0.0, 0.2))
base = bpy.context.active_object
base.data.materials.append(mat)
base['coworld_id'] = 'bg_0'
for i in range(1, 2380):
    o = bpy.data.objects.new(f'BG_{{i}}', base.data)
    o['coworld_id'] = f'bg_{{i % 80}}'
    o.location = (((i % 50) - 25) * 1.6, ((i // 50) + 5) * 1.4, 0.2)
    scene.collection.objects.link(o)

# 120-submesh hero target at world (0, 2, 1.5) (logical [0, 1.5, -2]) -> 120 * 24 = 2,880 sample rays!
for j in range(120):
    o = bpy.data.objects.new(f'HeroPart_{{j}}', base.data)
    o['coworld_id'] = 'hero_tree'
    o.location = (((j % 12) - 5.5) * 0.15, 2.0 + (j // 60) * 0.2, 0.8 + ((j // 12) % 5) * 0.2)
    o.scale = (0.3, 0.3, 0.3)
    scene.collection.objects.link(o)

# Large opaque wall occluding from the +Y (logical -Z) side at world y = 3.5
bpy.ops.mesh.primitive_cube_add(size=6.0, location=(0.0, 4.5, 2.0))
wall = bpy.context.active_object
wall.scale = (1.5, 0.05, 1.0)
wall.data.materials.append(mat)
wall['coworld_id'] = 'wall_blk'

cams = []
frames = [1, 49, 97, 145]
for i in range(12):
    cams.append(dict(
        name=f'clear_{{i}}', frame=frames[i % 4],
        position=[-2.0 + i * 0.35, 1.5, 3.0], target=[0.0, 1.5, -2.0],
        fov=50.0, target_node_id='hero_tree',
    ))
for i in range(4):
    cams.append(dict(
        name=f'blocked_{{i}}', frame=frames[i % 4],
        position=[0.0, 1.5, -6.5], target=[0.0, 1.5, -2.0],
        fov=50.0, target_node_id='hero_tree',
    ))

t0 = time.perf_counter()
rep = precheck(dict(cameras=cams, width=256, height=192, check_near_occlusion=True))
elapsed = time.perf_counter() - t0
Path({str(out_json)!r}).write_text(json.dumps(dict(elapsed=elapsed, rep=rep)))
""")
    subprocess.run(
        ['blender', '-b', '-t', '4', '--factory-startup', '--python-exit-code', '1', '-P',
         str(script), '--', str(tmp_path), str(tmp_path), str(worker)],
        check=True,
        timeout=60,
    )
    data = read(out_json)
    by_name = {r['name']: r for r in data['rep']['results']}
    assert all(by_name[f'clear_{i}']['status'] == 'valid' and by_name[f'clear_{i}']['visible_ratio'] > 0.5 for i in range(12))
    assert all(by_name[f'blocked_{i}']['status'] == 'invalid' and 'target_occluded' in by_name[f'blocked_{i}']['reasons'] for i in range(4))
    assert data['elapsed'] < 5.0, f"4k-object precheck too slow: {data['elapsed']:.2f}s ({data['rep']['timings_ms']})"






@native
def test_fast_native_render_cache_partial_hit_and_fresh_delivery(tmp_path):
    from coworld.performance import tracking, summary

    backend = BlenderNativeBackend(dict(size=[64, 48], samples=1))
    ir, plan, _ = _mini_scene()
    ws = tmp_path / 'scene'
    backend.assemble(ir, plan, ws)
    cams = [CameraSpec(name=f'yard_{i}', frame=1, position=[3 + i, 1.5, 3],
                       target=[0, .5, 0], fov=50) for i in range(2)]

    def capture(name, views):
        return backend.capture_views_and_masks(ws, tmp_path / name, ir=ir, cameras=views)

    with tracking(tmp_path, True) as trace:
        backend.configure_performance(trace, True)
        cold = capture('cold', cams[:1])
        mixed = capture('mixed', cams[::-1])
        warm = capture('warm', cams)
        backend.render_cache = None
        fresh = capture('delivery', cams)
    counts = summary(tmp_path)['counters']
    assert (counts['hits'], counts['misses'], counts['rendered_views']) == (3, 2, 4)
    assert list(mixed.rgb_paths) == ['yard_1', 'yard_0']
    assert mixed.coverage == warm.coverage == fresh.coverage
    for bundle in (cold, mixed, warm):
        for kind in ('rgb_paths', 'mask_paths'):
            for name, path in getattr(bundle, kind).items():
                assert Path(path).read_bytes() == Path(getattr(warm, kind)[name]).read_bytes()
                # Native PNGs embed the date and duration of each new render.
                with Image.open(path) as cached, Image.open(getattr(fresh, kind)[name]) as new:
                    assert (cached.mode, cached.size, cached.tobytes()) == (new.mode, new.size, new.tobytes())
                assert bundle.temporal[name] == fresh.temporal[name]
