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
