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
    for st in ('v5_video_camera_review', 'v5_image_camera_review', 'v5_active_query'):
        assert _effective_effort(st, 'high', judge=False) == 'low'
        assert _effective_effort(st, 'medium', judge=False) == 'low'
        assert _effective_effort(st, 'low', judge=False) == 'low'
        assert _effective_effort(st, 'minimal', judge=False) == 'minimal'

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

