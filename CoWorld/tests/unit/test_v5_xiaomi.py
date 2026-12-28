"""Offline Xiaomi preflight diagnostics and portable Blender cache checks."""

import subprocess
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[3] / 'experiments/v5-xiaomi'


def test_portable_cache_is_private_and_reused(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(TOOLS))
    from local_blender import stage_blender

    source = tmp_path / 'share'
    cache = tmp_path / 'cache'
    (source / '5.2/scripts').mkdir(parents=True)
    (source / 'lib').mkdir()
    binary = source / 'blender'
    binary.write_bytes(b'fixture')
    binary.chmod(0o755)
    (source / 'unrelated').write_text('excluded')
    (source / 'lib/version.so').write_text('library')
    (source / 'lib/linked.so').symlink_to(source / 'lib/version.so')
    staged = stage_blender(binary, cache)
    assert staged.stat().st_mode & 0o100
    assert (staged.parent / '5.2/scripts').is_dir()
    assert not (staged.parent / 'unrelated').exists()
    assert (staged.parent / 'lib/linked.so').resolve() == staged.parent / 'lib/version.so'
    assert stage_blender(binary, cache).samefile(staged)
    binary.write_bytes(b'updated executable')
    assert stage_blender(binary, cache).read_bytes() == b'updated executable'
    cache.chmod(0o777)
    with pytest.raises(RuntimeError, match='Unsafe'):
        stage_blender(binary, cache)


def test_preflight_preserves_timeout_log_before_model_calls(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(TOOLS))
    import launcher

    from coworld import case_import
    from coworld.backends import BlenderNativeBackend

    monkeypatch.chdir(tmp_path)
    # launcher.main sets PATH for Blender lookup. Restore it after the simulated failure.
    monkeypatch.setenv('PATH', str(tmp_path))
    monkeypatch.setattr(sys, 'argv', ['launcher.py', 'check', '--arm', 'C', '--run', 'timeout'])
    monkeypatch.setattr(case_import, 'load_case', lambda name: dict(case_id=name, must_have=[]))
    monkeypatch.setattr(launcher, 'environment', lambda: {'PATH': str(tmp_path)})
    monkeypatch.setattr(BlenderNativeBackend, '_require_blender', lambda self: '/usr/bin/blender')

    def simulate(cmd, **kwargs):
        if cmd == ['codex', '--version']:
            return
        assert cmd[-1] != '--live' and 'build' in cmd
        print('[V5] sandbox ready, starting Blender', file=kwargs['stdout'], flush=True)
        raise subprocess.TimeoutExpired(cmd, kwargs['timeout'])

    monkeypatch.setattr(subprocess, 'run', simulate)
    with pytest.raises(SystemExit, match=r'blender_timeout.*build timed out after 300s'):
        launcher.main()
    log = (tmp_path / 'runs/timeout.blender-check.log').read_text()
    assert 'sandbox ready, starting Blender' in log
    assert 'blender_timeout' in log
    assert not (tmp_path / 'runs/timeout').exists()


def test_report_shows_plan_repair(tmp_path, monkeypatch, capsys):
    import json

    monkeypatch.syspath_prepend(str(TOOLS))
    import launcher

    from coworld.workspace import write

    write(tmp_path / 'v5-state.json', {
        'status': 'running', 'current_stage': 'stage1_plan', 'completed_stages': ['stage0_intent'],
        'refinement_outcomes': [], 'elapsed_s': 1,
    })
    write(tmp_path / 'optimization/plan-repair.json', {'attempt': 1, 'conflicts': 2})
    assert launcher.report(tmp_path) == 'running'
    assert json.loads(capsys.readouterr().out)['plan_repair']['conflicts'] == 2


def test_coarse_check_skips_credentials_and_model(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(TOOLS))
    import launcher

    from coworld.v5 import coarse_replay

    calls = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('BLENDER_BIN', str(tmp_path / 'blender'))
    monkeypatch.setattr(sys, 'argv', ['launcher.py', 'check-coarse', '--run', 'cached'])
    monkeypatch.setattr(launcher, 'environment', lambda: pytest.fail('model environment used'))
    monkeypatch.setattr(coarse_replay, 'replay_coarse', lambda *args: calls.append(args))
    launcher.main()
    assert calls[0][0].name == 'cached' and calls[0][2] == 'landlock'


def test_watch_waits_for_resumed_process(tmp_path, monkeypatch, capsys):
    import fcntl
    import json

    monkeypatch.syspath_prepend(str(TOOLS))
    import launcher
    from coworld.workspace import write

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, 'argv', ['launcher.py', 'watch', '--run', 'trial'])
    run = tmp_path / 'runs/trial'
    state = dict(status='blocked', current_stage='stage2_coarse', completed_stages=[],
                 refinement_outcomes=[], elapsed_s=10, error='old failure')
    state['checkpoints'] = {
        'coarse-sources': 'a', 'coarse-repair-0': 'b', 'coarse-repair-1': 'c',
        'coarse-validator-migration': 'd', 'coarse-contact-0': 'e',
    }
    write(run / 'v5-state.json', state)
    with (run.parent / '.trial.launcher.lock').open('a+') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        def advance(_):
            assert launcher.launcher_active(run)
            initial = json.loads(capsys.readouterr().out)
            assert initial['status'] == 'starting' and initial['error'] is None
            assert initial['checkpoint_status'] == 'blocked'
            write(run / 'v5-state.json', dict(state, error='new failure'))
            fcntl.flock(guard, fcntl.LOCK_UN)
        monkeypatch.setattr(launcher.time, 'sleep', advance)
        launcher.main()
    final = json.loads(capsys.readouterr().out)
    assert final['status'] == 'blocked' and final['error'] == 'new failure'
    assert not final['launcher_active']
    assert final['coarse_repairs'] == 2 and final['contact_repairs'] == 1
    assert final['gate_retries'] == 0


@pytest.mark.parametrize('arm', ['E2', 'E3'])
def test_solar_neutral_baseline_start_and_resume(tmp_path, monkeypatch, arm):
    from types import SimpleNamespace
    from coworld import case_import
    from coworld.v5.paired_q import export_shared_s3_baseline
    from coworld.workspace import write

    monkeypatch.syspath_prepend(str(TOOLS))
    import launcher

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('PATH', str(tmp_path))
    case = dict(case_id='case', prompt='A moving object', must_have=[])
    monkeypatch.setattr(case_import, 'load_case', lambda name: case)
    baseline = tmp_path / 'runs/prior/s3-baseline'
    ws = tmp_path / 'ws'
    ws.mkdir()
    (ws / 'scene.blend').write_bytes(b'fixture')
    export_shared_s3_baseline(
        dest_dir=baseline, prompt=case['prompt'], case_id='case', source_ws=ws,
        ir_dict={}, plan_dict={}, style_dict={}, workspace_hash='ws', lookdev_hash='ld',
    )
    monkeypatch.setattr(launcher, 'environment', lambda: {'PATH': str(tmp_path)})
    monkeypatch.setattr(launcher, 'smoke', lambda *args: None)
    checks, launches, prepares, qwen_checks = [], [], [], []
    qwen_args = []
    if arm == 'E3':
        weights = tmp_path / 'image-model'
        weights.mkdir()
        (weights / 'model_index.json').write_text('{}')
        monkeypatch.setenv('QWEN_PYTHON', sys.executable)
        monkeypatch.setenv('QWEN_WEIGHTS', str(weights))
        qwen_args = ['--qwen-python', sys.executable, '--qwen-weights', str(weights)]
    monkeypatch.setattr(launcher, 'check_solar', lambda env: checks.append(env))
    run = tmp_path / 'runs/new'

    def invoke(cmd, **kwargs):
        if cmd == ['codex', '--version']:
            return
        if cmd[:2] == [sys.executable, '-c'] and 'QwenImageEditPipeline' in cmd[2]:
            qwen_checks.append(cmd)
            return
        assert cmd[-1] == '--prepare-only'
        prepares.append(cmd)
        write(run / 'v5-state.json', dict(current_stage='stage0_intent'))
        write(run / 'v5-config.json', dict(
            arm=arm, case=case, video_backend='solar_single_gpu', shared_s3_baseline=str(baseline),
            **(dict(qwen_python=sys.executable, qwen_weights=str(weights)) if arm == 'E3' else {}),
        ))

    def launch(cmd, **kwargs):
        launches.append(cmd)
        return SimpleNamespace(pid=101)

    monkeypatch.setattr(subprocess, 'run', invoke)
    monkeypatch.setattr(subprocess, 'Popen', launch)
    # Explicit `check` runs full preflight (Solar + Qwen + Blender smoke).
    monkeypatch.setattr(sys, 'argv', ['launcher.py', 'check', '--run', 'new', '--arm', arm, '--baseline-run', 'prior'])
    launcher.main()
    assert len(checks) == 1 and len(qwen_checks) == (1 if arm == 'E3' else 0) and len(launches) == 0

    # `start` and `resume` skip slow preflight checks and launch directly after fast validation.
    start = ['launcher.py', 'start', '--run', 'new', '--arm', arm, '--baseline-run', 'prior']
    monkeypatch.setattr(sys, 'argv', start)
    launcher.main()
    assert prepares[0][prepares[0].index('--ablation'):] == [
        '--ablation', arm, *qwen_args, '--video-backend', 'solar_single_gpu',
        '--shared-s3-baseline', str(baseline), '--prepare-only',
    ]
    monkeypatch.delenv('QWEN_WEIGHTS', raising=False)
    monkeypatch.delenv('QWEN_PYTHON', raising=False)
    monkeypatch.setattr(sys, 'argv', ['launcher.py', 'resume', '--run', 'new'])
    launcher.main()
    assert prepares[1][-2:] == ['--resume', '--prepare-only']
    assert len(launches) == 2 and len(checks) == 1
    assert len(qwen_checks) == (1 if arm == 'E3' else 0)
    if arm == 'E3':
        monkeypatch.setenv('QWEN_PYTHON', sys.executable)
        monkeypatch.setenv('QWEN_WEIGHTS', str(weights))
    assert all(cmd[-2:] == ['--resume', '--live'] for cmd in launches)
    (baseline / 's3-workspace/scene.blend').write_bytes(b'changed')
    monkeypatch.setattr(sys, 'argv', [*start[:3], 'other', *start[4:]])
    with pytest.raises(SystemExit, match='Invalid S3 baseline'):
        launcher.main()
    assert len(launches) == 2 and not (tmp_path / 'runs/other').exists()


def test_e3_solar_host_requires_both_backends(tmp_path, monkeypatch):
    import os
    monkeypatch.syspath_prepend(str(TOOLS))
    import launcher

    monkeypatch.delenv('QWEN_PYTHON', raising=False)
    monkeypatch.setenv('H3_PYTHON', sys.executable)
    monkeypatch.setenv('QWEN_WEIGHTS', str(tmp_path))
    access = os.access
    monkeypatch.setattr(os, 'access', lambda path, mode: (
        False if str(path) == '/tmp/coworld-media/bin/python' else access(path, mode)
    ))
    with pytest.raises(SystemExit, match='QWEN_WEIGHTS'):
        launcher.guidance('E3', {})
    (tmp_path / 'model_index.json').write_text('{}')
    assert launcher.guidance('E3', {}) == [
        '--qwen-python', sys.executable, '--qwen-weights', str(tmp_path),
        '--video-backend', 'solar_single_gpu',
    ]
    with pytest.raises(SystemExit, match='real SolarRenderer E3'):
        launcher.guidance('E3', {'video_backend': 'worldrender_single_gpu'})
    with pytest.raises(SystemExit, match='QWEN_PYTHON'):
        launcher.guidance('E3', {'qwen_python': str(tmp_path / 'missing')})


def test_e2_solar_preflight_missing_weights_and_busy_gpu(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(TOOLS))
    import launcher

    monkeypatch.setenv('H3_PYTHON', sys.executable)
    monkeypatch.setenv('H3_WEIGHTS', str(tmp_path))
    monkeypatch.setenv('SOLAR_DIR', str(tmp_path))
    with pytest.raises(SystemExit, match='modular_model_index'):
        launcher.check_solar({})
    for rel in ('modular_model_index.json', 'scripts/render.py',
                'weights/solarrenderer_control_lora.safetensors',
                'weights/solarrenderer_4step_lora.safetensors'):
        path = tmp_path / rel
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b'fixture')
    monkeypatch.setattr(launcher.shutil, 'which', lambda name, path: name)
    monkeypatch.setattr(subprocess, 'run', lambda *a, **k: None)
    monkeypatch.setattr(subprocess, 'check_output', lambda *a, **k: '79000')
    with pytest.raises(SystemExit, match='80000 MiB'):
        launcher.check_solar({'PATH': ''})
    with pytest.raises(SystemExit, match='real SolarRenderer'):
        launcher.guidance('E2', {'video_mock': True})
