"""Regression tests for material preview color/scalar coercion, Landlock crash fast-exit, and Stage 2 resume."""

from __future__ import annotations

import ast
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from coworld.backends.blender import BlenderNativeBackend
from coworld.v5 import pipeline
from coworld.v5.pipeline import V5Drivers, run_v5, workspace_hash
from coworld.v5.state import V5Config
from coworld.workspace import Failure, filehash, write
from coworld.world.lookdev import default_lookdev


RUNNER_PATH = Path(__file__).resolve().parents[2] / 'runtime/blender/v5_runner.py'


def _load_runner_helpers() -> dict:
    """Extract pure-Python coercion helpers from v5_runner.py without importing bpy."""
    source = RUNNER_PATH.read_text(encoding='utf-8')
    tree = ast.parse(source)
    wanted = {'_srgb_to_linear', '_coerce_float', '_coerce_rgba', '_material_base_color'}
    body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in wanted]
    assert {node.name for node in body} == wanted
    mod = ast.Module(body=body, type_ignores=[])
    ns: dict = {'math': math, 're': re}
    exec(compile(mod, str(RUNNER_PATH), 'exec'), ns)
    return ns


def test_material_color_and_scalar_coercion_handles_llm_formats():
    h = _load_runner_helpers()
    coerce_rgba = h['_coerce_rgba']
    coerce_float = h['_coerce_float']
    mat_base_color = h['_material_base_color']

    # Exact crash repro from v531-canal-q3-r01: 7-char '#RRGGBB' hex string!
    c_hex = mat_base_color({'base_color': '#8A7B6C'})
    assert len(c_hex) == 4 and all(0.0 <= v <= 1.0 for v in c_hex) and c_hex[3] == 1.0
    assert c_hex[0] > c_hex[1] > c_hex[2]

    # Short hex, RGBA hex, 0..255 ints, rgb(...) string, dict, descriptive fallback
    assert len(coerce_rgba('#abc')) == 4
    c_rgba_hex = coerce_rgba('#80402080')
    assert len(c_rgba_hex) == 4 and math.isclose(c_rgba_hex[3], 128 / 255.0, abs_tol=1e-4)
    c_255 = coerce_rgba([255, 0, 128])
    assert math.isclose(c_255[0], 1.0) and math.isclose(c_255[1], 0.0) and c_255[3] == 1.0
    c_rgb_str = coerce_rgba('rgb(200, 150, 100)')
    assert c_rgb_str[0] > c_rgb_str[1] > c_rgb_str[2]
    assert mat_base_color({'albedo': {'hex': '#336699'}})[2] > mat_base_color({'albedo': {'hex': '#336699'}})[0]
    assert mat_base_color({'base_color': 'warm weathered ochre plaster'}) == (0.65, 0.52, 0.42, 1.0)
    assert coerce_rgba([0.2, 0.3, 0.4]) == (0.2, 0.3, 0.4, 1.0)

    # Scalar PBR parameters
    assert math.isclose(coerce_float([0.4, 0.8], 0.55, lo=0.0, hi=1.0), 0.6)
    assert math.isclose(coerce_float('0.35', 0.55, lo=0.0, hi=1.0), 0.35)
    assert math.isclose(coerce_float({'min': 0.2, 'max': 0.6}, 0.55, lo=0.0, hi=1.0), 0.4)
    assert coerce_float('matte', 0.55, lo=0.0, hi=1.0) == 0.55
    assert coerce_float(True, 0.55, lo=0.0, hi=1.0) == 0.55
    assert coerce_float([2.0, 2.0], 1.0, lo=0.01, hi=100.0) == 2.0


def test_real_blender_material_preview_accepts_hex_and_nonscalar_mspec(tmp_path):
    blender_bin = (
        os.environ.get('COWORLD_BLENDER_BIN')
        or shutil.which('blender')
        or '/home/ipad_3d/.local/opt/blender-5.2.2-linux-x64/blender'
    )
    if not Path(blender_bin).is_file():
        pytest.skip('Blender binary not available')
    out = subprocess.check_output([blender_bin, '--version'], text=True)
    if 'Blender 5.' not in out and 'Blender 4.' not in out:
        pytest.skip(f'Need Blender 4+/5+, found: {out.splitlines()[0]}')

    sandbox = 'bwrap' if shutil.which('bwrap') else 'landlock'
    backend = BlenderNativeBackend({'blender_binary': blender_bin, 'sandbox': sandbox, 'timeout_s': 120})
    s4 = default_lookdev(interior=False).model_copy(update={'frozen': True})

    res = backend.render_material_preview(
        tmp_path / 'mat_hex_preview',
        material_spec={
            'family': 'stucco_plaster',
            'base_color': '#8A7B6C',
            'roughness': [0.55, 0.75],
            'metallic': '0.05',
            'ior': '1.48',
            'bump_strength': '0.15',
            'uv_scale': [2.0, 2.0],
        },
        lookdev=s4.to_blender_payload(),
        long_edge_px=128,
        samples=2,
    )
    assert Path(res['primary_rgb']).is_file()
    assert Path(res['secondary_rgb']).is_file()


def test_built_stage2_checkpoint_migrates_only_from_preview_fix_prior_runner(tmp_path, monkeypatch):
    cfg = V5Config(arm='Q3')
    drivers = V5Drivers(plan_fn=lambda *_: None)

    def make_prior_state(prior_sha: str, run_dir: Path, *, with_workspace: bool):
        with monkeypatch.context() as old:
            old.setattr(
                pipeline,
                'filehash',
                lambda p: prior_sha if p.name == 'v5_runner.py' else filehash(p),
            )
            state = run_v5(run_dir, 'canal town', cfg, drivers, prepare_only=True)
        state['current_stage'] = 'stage2_coarse'
        state['completed_stages'] = ['stage0_intent', 'stage1_plan']
        state['status'] = 'blocked'
        if with_workspace:
            ws = run_dir / 'versions' / 'dummyws'
            ws.mkdir(parents=True, exist_ok=True)
            (ws / 'scene_main.py').write_text('def build_scene(s):\n    pass\n', encoding='utf-8')
            (ws / 'world-ir-meta.json').write_text('{}', encoding='utf-8')
            (ws / 'scene.blend').write_bytes(b'BLENDER_STUB')
            (ws / 'build.json').write_text('{"status": "built"}', encoding='utf-8')
            (ws / 'assets').mkdir(exist_ok=True)
            wh = workspace_hash(ws)
            final_ws = run_dir / 'versions' / wh
            ws.rename(final_ws)
            state['workspace'] = str(final_ws)
            state['workspace_hash'] = wh
        write(run_dir / 'v5-state.json', state)
        return state

    # 1. Exact v531-canal-q3-r01 scenario: built Stage 2 workspace from _PREVIEW_FIX_PRIOR_V5_RUNNER_SHA resumes!
    r_ok = tmp_path / 'built_from_preview_prior'
    old_ok = make_prior_state(pipeline._PREVIEW_FIX_PRIOR_V5_RUNNER_SHA, r_ok, with_workspace=True)
    resumed = run_v5(r_ok, None, cfg, drivers, resume=True, prepare_only=True)
    assert resumed['fingerprint'] != old_ok['fingerprint']
    assert resumed['current_stage'] == 'stage2_coarse'
    assert resumed['workspace'] == old_ok['workspace']

    # 2. Built Stage 2 workspace from older validator-changing runner SHA MUST still fail with stale_revision!
    r_old = tmp_path / 'built_from_older_validator'
    make_prior_state(pipeline._PRIOR_V5_RUNNER_SHA, r_old, with_workspace=True)
    with pytest.raises(Failure, match='backend changed'):
        run_v5(r_old, None, cfg, drivers, resume=True, prepare_only=True)

    # 3. Stage 3 checkpoint from _PREVIEW_FIX_PRIOR_V5_RUNNER_SHA MUST still fail with stale_revision!
    r_s3 = tmp_path / 'stage3_from_preview_prior'
    st3 = make_prior_state(pipeline._PREVIEW_FIX_PRIOR_V5_RUNNER_SHA, r_s3, with_workspace=True)
    st3['current_stage'] = 'stage3_anchor'
    st3['completed_stages'] = ['stage0_intent', 'stage1_plan', 'stage2_coarse']
    write(r_s3 / 'v5-state.json', st3)
    with pytest.raises(Failure, match='backend changed'):
        run_v5(r_s3, None, cfg, drivers, resume=True, prepare_only=True)


def test_landlock_worker_error_path_calls_os_exit_1():
    """Verify v5_runner.py catches BaseException and fast-exits in Landlock mode to prevent pa_write deadlock."""
    source = RUNNER_PATH.read_text(encoding='utf-8')
    tail = source[source.rfind("if __name__ == '__main__':"):]
    assert 'except BaseException:' in tail
    assert 'traceback.print_exc()' in tail
    assert "os.environ.get('COWORLD_LANDLOCK_WORKER') == '1'" in tail
    assert 'os._exit(1)' in tail
