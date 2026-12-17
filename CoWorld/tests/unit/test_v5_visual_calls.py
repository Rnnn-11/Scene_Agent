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
