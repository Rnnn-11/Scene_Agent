import json

import pytest
from PIL import Image

from coworld.adapters.codex import CodexAgent
from coworld.optimization import BlindABVerdict
from coworld.v5 import V5Config
from coworld.v5.live_drivers import make_live_drivers
from coworld.v5.visual_calls import combine, disconnected
from coworld.workspace import Failure, canonical, digest, filehash, write


def drivers(run):
    return make_live_drivers(
        run,
        V5Config(
            model_config_frozen={'judge': {'model': 'mock', 'effort': 'medium', 'timeout_s': 1}}
        ),
    )


def images(run, n, color):
    views = {}
    for i in range(n):
        p = run / f'{color}-{i}.png'
        Image.new('RGB', (8, 6), (color, i, 0)).save(p)
        views[f'view_{i:03d}'] = p
    return views


def failed(log):
    write(log / 'pending.json', {'key': 'x'})
    write(log / 'invocation.json', {'key': 'x', 'status': 'failed', 'exit': 1})
    (log / 'events.jsonl').write_text(
        json.dumps(
            {
                'type': 'turn.failed',
                'reason': 'stream disconnected before completion: stream closed before response.completed',
            }
        )
    )


def test_recover_big_compare(tmp_path, monkeypatch):
    a, b = images(tmp_path, 31, 10), images(tmp_path, 31, 20)
    payload = {
        'input': {'A': list(a), 'B': list(b)},
        'response_schema': BlindABVerdict.model_json_schema(),
    }
    key = digest(
        canonical(['v5_compare', payload, [filehash(p) for p in [*a.values(), *b.values()]]])
    )
    old = tmp_path / 'calls/v5_compare' / key / '0'
    failed(old)
    calls = []

    def invoke(self, stage, root, log, payload, *, images, **kwargs):
        assert log != old and stage == 'v5_compare'
        keys = payload['input']['A']
        assert keys == payload['input']['B']
        assert [filehash(p) for p in images] == [filehash(v[k]) for v in (a, b) for k in keys]
        calls.append(len(keys))
        return {'winner': 'B', 'accepted': True, 'gain': 0.2}

    monkeypatch.setattr(CodexAgent, 'invoke', invoke)
    verdict = drivers(tmp_path).ab_judge_fn(a, b, {})
    assert verdict.accepted and verdict.winner == 'B'
    assert calls == [8, 8, 8, 7] and disconnected(old)
    with pytest.raises(Failure):
        drivers(tmp_path).ab_judge_fn(a, dict(reversed(list(b.items()))), {})


def test_blind_conservative_vote():
    win = BlindABVerdict(winner='A', accepted=True, gain=0.2)
    assert not combine([win, win.model_copy(update={'winner': 'B'})]).accepted
    assert not combine([win, win.model_copy(update={'regression': True})]).accepted
    assert not combine([win.model_copy(update={'winner': 'tie'})]).accepted
    assert not combine([win, win.model_copy(update={'accepted': False})]).accepted


def test_disconnect_not_uncertain(tmp_path, monkeypatch):
    a, b = images(tmp_path, 1, 10), images(tmp_path, 1, 20)
    calls = []

    def invoke(self, stage, root, log, payload, **kwargs):
        calls.append(log)
        failed(log)
        raise Failure('blocked_live', 'disconnect')

    monkeypatch.setattr(CodexAgent, 'invoke', invoke)
    with pytest.raises(Failure):
        drivers(tmp_path).ab_judge_fn(a, b, {})
    assert len(calls) == 2 and calls[1] == calls[0] / 'stream-retry'
    write(calls[0] / 'invocation.json', {'key': 'x', 'status': 'uncertain', 'exit': 1})
    assert not disconnected(calls[0])
    monkeypatch.undo()
    with pytest.raises(Failure) as exc:
        drivers(tmp_path).ab_judge_fn(a, b, {})
    assert exc.value.code == 'reconcile_required'


def test_recover_429_rate_limit_in_fresh_slot(tmp_path, monkeypatch):
    a, b = images(tmp_path, 1, 10), images(tmp_path, 1, 20)
    calls = []

    def fail_429(log):
        write(log / 'pending.json', {'key': 'x'})
        write(log / 'invocation.json', {'key': 'x', 'status': 'failed', 'exit': 1})
        (log / 'events.jsonl').write_text(
            json.dumps({'type': 'turn.failed', 'reason': 'exceeded retry limit, last status: 429 Too Many Requests'})
        )

    def invoke(self, stage, root, log, payload, **kwargs):
        calls.append(log)
        if len(calls) <= 2:
            fail_429(log)
            raise Failure('blocked_live', '429')
        return {'winner': 'B', 'accepted': True, 'gain': 0.25}

    monkeypatch.setattr(CodexAgent, 'invoke', invoke)
    verdict = drivers(tmp_path).ab_judge_fn(a, b, {})
    assert verdict.accepted and verdict.winner == 'B'
    assert len(calls) == 3
    assert calls[1] == calls[0] / 'stream-retry'
    assert calls[2] == calls[0] / 'retry-2'
    # Prior failed 429 slot audit record remains intact.
    assert (calls[0] / 'invocation.json').is_file() and not (calls[0] / 'receipt.json').exists()


def test_resume_past_exhausted_retry3_429_into_retry4(tmp_path, monkeypatch):
    a, b = images(tmp_path, 1, 12), images(tmp_path, 1, 22)
    calls = []

    def fail_429(log):
        write(log / 'pending.json', {'key': 'x'})
        write(log / 'invocation.json', {'key': 'x', 'status': 'failed', 'exit': 1})
        (log / 'events.jsonl').write_text(
            json.dumps({'type': 'turn.failed', 'reason': 'exceeded retry limit, last status: 429 Too Many Requests'})
        )

    def invoke(self, stage, root, log, payload, **kwargs):
        calls.append(log)
        if len(calls) <= 4:
            fail_429(log)
            raise Failure('blocked_live', '429')
        return {'winner': 'A', 'accepted': False, 'gain': 0.0}

    monkeypatch.setattr(CodexAgent, 'invoke', invoke)
    verdict = drivers(tmp_path).ab_judge_fn(a, b, {})
    assert not verdict.accepted and verdict.winner == 'A'
    assert len(calls) == 5
    assert [p.name for p in calls[1:]] == ['stream-retry', 'retry-2', 'retry-3', 'retry-4']
    # On a subsequent resume, all 4 prior failed 429 slots are skipped straight to retry-4.
    resumed = []
    def invoke_resume(self, stage, root, log, payload, **kwargs):
        resumed.append(log)
        return {'winner': 'A', 'accepted': False, 'gain': 0.0}
    monkeypatch.setattr(CodexAgent, 'invoke', invoke_resume)
    verdict2 = drivers(tmp_path).ab_judge_fn(a, b, {})
    assert not verdict2.accepted and verdict2.winner == 'A'
    assert resumed == [calls[0] / 'retry-4']


def test_resume_past_exhausted_retry9_429_into_retry10_and_cap_per_run(tmp_path, monkeypatch):
    a, b = images(tmp_path, 1, 14), images(tmp_path, 1, 24)
    calls = []

    def fail_429(log):
        write(log / 'pending.json', {'key': 'x'})
        write(log / 'invocation.json', {'key': 'x', 'status': 'failed', 'exit': 1})
        (log / 'events.jsonl').write_text(
            json.dumps({'type': 'turn.failed', 'reason': 'exceeded retry limit, last status: 429 Too Many Requests'})
        )

    # First run exhausts its per-run budget of 12 live attempts (0, stream-retry, retry-2..retry-11)
    def always_429(self, stage, root, log, payload, **kwargs):
        calls.append(log)
        fail_429(log)
        raise Failure('blocked_live', '429')

    monkeypatch.setattr(CodexAgent, 'invoke', always_429)
    with pytest.raises(Failure) as exc:
        drivers(tmp_path).ab_judge_fn(a, b, {})
    assert exc.value.code == 'blocked_live'
    assert len(calls) == 12
    assert calls[-1].name == 'retry-11'

    # Subsequent resume skips 0..retry-11 cleanly and succeeds in retry-12 without code edits
    resumed = []

    def succeed_on_resume(self, stage, root, log, payload, **kwargs):
        resumed.append(log)
        return {'winner': 'B', 'accepted': True, 'gain': 0.3}

    monkeypatch.setattr(CodexAgent, 'invoke', succeed_on_resume)
    verdict = drivers(tmp_path).ab_judge_fn(a, b, {})
    assert verdict.accepted and verdict.winner == 'B'
    assert [p.name for p in resumed] == ['retry-12']


def test_fenced_json_and_opt_in_llm_concurrency(tmp_path, monkeypatch):
    import threading
    from types import SimpleNamespace

    # 1. Markdown-fenced JSON is cleanly parsed without wasted validation retries.
    a, b = images(tmp_path, 1, 15), images(tmp_path, 1, 25)
    monkeypatch.setattr(
        CodexAgent,
        'invoke',
        lambda *args, **kwargs: '```json\n{"winner": "B", "accepted": true, "gain": 0.2}\n```',
    )
    verdict = drivers(tmp_path).ab_judge_fn(a, b, {})
    assert verdict.accepted and verdict.winner == 'B'

    # 2. COWORLD_LLM_CONCURRENCY=3 runs independent inspect batches in parallel.
    monkeypatch.setenv('COWORLD_LLM_CONCURRENCY', '3')
    views = images(tmp_path, 201, 5)
    counts = dict.fromkeys(views, 600)
    coverage = {'item': {'per_view': counts, 'components': {}}}
    cfg = V5Config(model_config_frozen={'author': {'model': 'mock', 'effort': 'high', 'timeout_s': 1}})
    ir = SimpleNamespace(nodes=[SimpleNamespace(id='item', region='zone')], prototype_map=dict, model_dump=dict)
    write(tmp_path / 'case.json', {'must_have': ['fixture']})

    barrier = threading.Barrier(3, timeout=5.0)

    def parallel_invoke(self, stage, root, log, payload, **kwargs):
        barrier.wait()  # Proves all 3 batches enter invoke() concurrently
        return {'scores': {'item': {'geometry': 0.8, 'material': 0.8, 'spatial': 0.8, 'issues': []}}}

    monkeypatch.setattr(CodexAgent, 'invoke', parallel_invoke)
    res = make_live_drivers(tmp_path, cfg).inspect_fn(ir, {'rgb_paths': views, 'coverage': coverage}, tmp_path, None)
    assert res['item']['geometry'] == 0.8


def test_final_sheets_preserve_every_view(tmp_path, monkeypatch):
    views = images(tmp_path, 35, 11)

    def invoke(self, stage, root, log, payload, *, images, **kwargs):
        assert len(images) == 4
        seen = []
        for image, layout in zip(images, payload['view_sheets'], strict=True):
            with Image.open(image) as tile:
                for i, key in enumerate(layout['row_major_view_ids']):
                    assert tile.getpixel((8 * (i % 3), 6 * (i // 3))) == (11, len(seen), 0)
                    seen.append(key)
        assert seen == list(views)
        return {
            'overall': 0.1,
            'passed': False,
            'findings': [{'index': 0, 'passed': False, 'evidence': 'absent', 'views': [seen[-1]]}],
        }

    monkeypatch.setattr(CodexAgent, 'invoke', invoke)
    assert not drivers(tmp_path).independent_judge_fn({'must_have': ['item']}, views, [])['passed']


def test_large_inspection_uses_bounded_batches(tmp_path, monkeypatch):
    from types import SimpleNamespace

    views = images(tmp_path, 201, 3)
    counts = dict.fromkeys(views, 600)
    parts = {f'part_{i}': {'per_view': counts} for i in range(2500)}
    coverage = {'item': {'per_view': counts, 'components': parts}}
    original = len(json.dumps(coverage))
    assert original > 7_384_621
    cfg = V5Config(
        model_config_frozen={'author': {'model': 'mock', 'effort': 'high', 'timeout_s': 1}}
    )
    ir = SimpleNamespace(
        nodes=[SimpleNamespace(id='item', region='zone')],
        prototype_map=dict,
        model_dump=dict,
    )
    write(tmp_path / 'case.json', {'must_have': ['fixture']})
    batches = []

    def invoke(self, stage, root, log, payload, *, images, **kwargs):
        assert stage == 'v5_inspect' and len(images) <= 8
        size = len(json.dumps(payload))
        assert size < 30000
        row = payload['input']['coverage']['item']
        assert row['components_verified'] == 2500 and 'per_view' not in row
        batches.append(payload['input']['views'])
        return {
            'scores': {
                'item': {
                    'geometry': 0.9,
                    'material': 0.2 * len(batches),
                    'spatial': 0.7,
                    'issues': ['shared', str(len(batches))],
                }
            }
        }

    monkeypatch.setattr(CodexAgent, 'invoke', invoke)
    result = make_live_drivers(tmp_path, cfg).inspect_fn(
        ir, {'rgb_paths': views, 'coverage': coverage}, tmp_path, None
    )
    assert [v for group in batches for v in group] == list(views)
    assert result['item']['material'] == 0.2
    assert result['item']['issues'] == ['shared', '1', '2', '3']
    assert len(json.dumps(coverage)) == original


def test_oversized_prompt_stops_before_invocation(tmp_path, monkeypatch):
    from coworld.v5.live_drivers import check_input

    huge = 'x' * 1_048_576
    payload = check_input('v5_plan', {'previous_response': huge, 'input': 'unchanged'})
    assert payload['input'] == 'unchanged' and 'previous_response' not in payload
    monkeypatch.setattr(
        CodexAgent, 'invoke', lambda *args, **kwargs: pytest.fail('unexpected CLI call')
    )
    with pytest.raises(Failure) as exc:
        drivers(tmp_path).independent_judge_fn(
            {'prompt': huge, 'must_have': []}, images(tmp_path, 1, 42), []
        )
    assert exc.value.code == 'input_too_large'
