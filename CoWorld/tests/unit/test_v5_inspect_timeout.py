"""Offline replay of a timed-out inspection with a fresh, bounded ledger entry."""
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from coworld.v5 import V5Config
from coworld.v5.live_drivers import make_live_drivers
from coworld.workspace import Failure, read, write


@pytest.fixture
def timeout_case(tmp_path, monkeypatch):
    write(tmp_path / 'case.json', {'must_have': ['keep windows']})
    settings = {'model': 'mock', 'effort': 'high', 'timeout_s': 1200}
    cfg = V5Config(model_config_frozen={'author': settings})
    ir = SimpleNamespace(
        nodes=[SimpleNamespace(id='window', region='room')], prototype_map=dict, model_dump=dict
    )
    frame = tmp_path / 'view.png'
    Image.new('RGB', (32, 24), 'blue').save(frame)
    cap = {'rgb_paths': {f'v{i}': frame for i in range(67)}, 'coverage': {}}
    calls = []

    def run(argv, **opts):
        log = Path(argv[argv.index('-o') + 1]).parent
        calls.append((log, opts['timeout']))
        assert argv.count('--image') == 8
        if len(calls) == 1:
            opts['stdout'].write('{"type":"turn.started"}\n')
            raise subprocess.TimeoutExpired(argv, opts['timeout'])
        opts['stdout'].write('{"type":"turn.completed","usage":{"input_tokens":30,"output_tokens":7}}\n')
        write(log / 'out.json', {'scores': {'window': {
            'geometry': 0.6, 'material': 0.9, 'spatial': 0.8, 'issues': ['frame']
        }}})
        return SimpleNamespace(returncode=0)

    monkeypatch.delenv('COWORLD_RETRY_INSPECT_KEY', raising=False)
    monkeypatch.setattr(subprocess, 'check_output', lambda *a, **kw: 'offline')
    monkeypatch.setattr(subprocess, 'run', run)

    def inspect():
        return make_live_drivers(tmp_path, cfg).inspect_fn(ir, cap, tmp_path, None)

    with pytest.raises(subprocess.TimeoutExpired):
        inspect()
    log = calls[0][0]
    return inspect, log, calls, read(log / 'pending.json')['key']


@pytest.mark.parametrize('empty_output', [False, True])
def test_exact_inspection_retry_and_replay(timeout_case, tmp_path, monkeypatch, empty_output):
    inspect, log, calls, key = timeout_case
    if empty_output:
        (log / 'out.json').touch()
        (log / 'events.raw.jsonl').write_text(
            '{"type":"thread.started"}\n{"type":"turn.started"}\n' + '{"type":"error"}\n' * 4
        )
    before = {p: p.read_bytes() for p in log.iterdir()}
    for value in ('', 'different-key'):
        monkeypatch.setenv('COWORLD_RETRY_INSPECT_KEY', value)
        with pytest.raises(Failure, match='Unresolved model invocation'):
            inspect()
    monkeypatch.setenv('COWORLD_RETRY_INSPECT_KEY', key)
    assert inspect()['window']['geometry'] == 0.6
    monkeypatch.delenv('COWORLD_RETRY_INSPECT_KEY')
    assert inspect()['window']['geometry'] == 0.6
    retry = log / 'timeout-retry'
    assert calls == [(log, 1200), (retry, 2400)]
    assert all(p.read_bytes() == data for p, data in before.items())
    new = read(retry / 'invocation.json')
    old = read(log / 'invocation.json')
    assert old['key'] != new['key']
    for name in ('model', 'effort', 'image_sha256', 'prompt_sha256'):
        assert old[name] == new[name]
    stats = read(tmp_path / 'usage_summary.json')['overall']
    assert stats['calls'] == 2 and stats['uncertain'] == stats['unknown_usage_calls'] == 1
    assert stats['total_tokens'] == 37


@pytest.mark.parametrize('reason', [
    'output', 'partial', 'completed', 'message', 'interrupted', 'mismatched', 'incomplete', 'symlink',
])
def test_uncertain_calls_remain_blocked(timeout_case, monkeypatch, reason):
    inspect, log, calls, key = timeout_case
    monkeypatch.setenv('COWORLD_RETRY_INSPECT_KEY', key)
    if reason != 'symlink':
        (log / 'out.json').touch()
    if reason == 'output':
        write(log / 'out.json', {})
    elif reason == 'partial':
        (log / 'out.json').write_bytes(b'{')
    elif reason == 'symlink':
        (log / 'out.json').symlink_to('missing')
    elif reason == 'message':
        (log / 'events.raw.jsonl').write_text(json.dumps({'item': {'type': 'agent_message'}}))
    elif reason == 'completed':
        (log / 'events.raw.jsonl').write_text(json.dumps({'type': 'turn.completed'}))
    elif reason == 'incomplete':
        (log / 'events.raw.jsonl').unlink()
    else:
        data = read(log / 'invocation.json')
        data.update({'error_type': 'KeyboardInterrupt'} if reason == 'interrupted' else {'key': 'unknown'})
        write(log / 'invocation.json', data)
    with pytest.raises(Failure, match='Unresolved model invocation'):
        inspect()
    assert len(calls) == 1


def test_second_timeout_cannot_recurse(timeout_case, monkeypatch):
    inspect, log, calls, key = timeout_case
    monkeypatch.setenv('COWORLD_RETRY_INSPECT_KEY', key)

    def timeout(argv, **opts):
        raise subprocess.TimeoutExpired(argv, opts['timeout'])

    monkeypatch.setattr(subprocess, 'run', timeout)
    with pytest.raises(subprocess.TimeoutExpired):
        inspect()
    with pytest.raises(Failure, match='Unresolved model invocation'):
        inspect()
    assert not (log / 'timeout-retry/timeout-retry').exists()
