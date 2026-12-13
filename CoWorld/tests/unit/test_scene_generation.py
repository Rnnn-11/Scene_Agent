from copy import deepcopy

import pytest
from pydantic import ValidationError

from coworld.generation import generate_scene
from coworld.scene_records import SceneIntent, artifact, handoff, verify_handoffs
from coworld.workspace import Failure, read, write


def test_exact_unicode_source_spans():
    data = {'prompt': '山城：石阶与茶馆', 'items': [{'id': 'r1', 'text': '石阶',
        'kind': 'requirement', 'source': {'start': 3, 'end': 5, 'quote': '石阶'}}], 'unresolved': []}
    assert SceneIntent.model_validate(data).items[0].source.quote == '石阶'
    data['items'][0]['source']['start'] = 2
    with pytest.raises(ValidationError):
        SceneIntent.model_validate(data)


def test_prepare_resume_and_input_binding(tmp_path, cfg):
    run = tmp_path / 'run'
    state = generate_scene(run, '山城：石阶与茶馆', cfg, prepare_only=True)
    assert state['status'] == 'prepared'
    assert not (run / 'head.json').exists()
    assert generate_scene(run, None, cfg, resume=True, prepare_only=True) == state
    with pytest.raises(Failure, match='use generate --resume'):
        generate_scene(run, 'different', cfg, prepare_only=True)
    with pytest.raises(Failure, match='prompt changed'):
        generate_scene(run, 'different', cfg, resume=True, prepare_only=True)
    altered = deepcopy(cfg)
    altered['codex']['model'] = 'replacement'
    with pytest.raises(Failure, match='configuration changed'):
        generate_scene(run, None, altered, resume=True, prepare_only=True)


def test_handoff_immutable_and_tamper_evident(tmp_path):
    prompt = tmp_path / 'prompt.txt'
    prompt.write_text('mountain town')
    intent = SceneIntent(prompt='mountain town', items=[], unresolved=['purpose'])
    handoff(tmp_path, 'intent', intent, [artifact(tmp_path, prompt)])
    verify_handoffs(tmp_path)
    with pytest.raises(Failure, match='intent.json'):
        handoff(tmp_path, 'intent', intent.model_copy(update={'unresolved': []}))
    from coworld.scene_records import LayoutProposal
    output = tmp_path / 'proposal.png'
    output.write_bytes(b'fixture')
    proposal = LayoutProposal(source='image', status='unverified', artifacts=[artifact(tmp_path, output)],
        intended_uses=['layout'], unverified_relations=['scale'], source_snapshot=None)
    handoff(tmp_path, 'layout', proposal)
    output.write_bytes(b'corrupt')
    with pytest.raises(Failure):
        verify_handoffs(tmp_path)
    output.write_bytes(b'fixture')
    prompt.write_text('changed')
    with pytest.raises(Failure):
        verify_handoffs(tmp_path)


def test_failed_call_saves_recovery_state(tmp_path, cfg, monkeypatch):
    def fail(*a, **kw):
        raise Failure('blocked_live', 'quota evidence')
    monkeypatch.setattr('coworld.generation.CodexAgent.invoke', fail)
    run = tmp_path / 'run'
    with pytest.raises(Failure):
        generate_scene(run, 'mountain town', cfg, live=True)
    state = read(run / 'generation-state.json')
    assert state['status'] == 'blocked'
    assert state['stage'] == 'intent'
    assert 'quota evidence' in state['error']
    assert not (run / 'head.json').exists()


def test_checkpoint_corruption_stops_resume(tmp_path, cfg):
    run = tmp_path / 'run'
    generate_scene(run, 'mountain town', cfg, prepare_only=True)
    write(run / 'intent.json', {'old': True})
    write(run / 'checkpoints/intent.json', [artifact(run, run / 'intent.json').model_dump()])
    state = read(run / 'generation-state.json')
    state['completed'] = ['intent']
    write(run / 'generation-state.json', state)
    write(run / 'intent.json', {'new': True})
    with pytest.raises(Failure):
        generate_scene(run, None, cfg, resume=True, prepare_only=True)


def test_model_timeout_durable_no_automatic_retry(tmp_path, cfg, monkeypatch):
    import subprocess
    from coworld.adapters.codex import CodexAgent
    run = tmp_path / 'run'
    run.mkdir()
    write(run / 'case.json', {})
    log = run / 'calls/intent'
    monkeypatch.setattr('coworld.adapters.codex.subprocess.check_output', lambda *a, **kw: 'test-cli')
    calls = []

    def timeout(argv, **kwargs):
        calls.append(argv)
        kwargs['stdout'].write('{"type":"thread.started"}\n')
        kwargs['stdout'].flush()
        raise subprocess.TimeoutExpired(argv, 1)

    monkeypatch.setattr('coworld.adapters.codex.subprocess.run', timeout)
    with pytest.raises(subprocess.TimeoutExpired):
        CodexAgent(cfg, True).invoke('intent', run, log, {'prompt': 'test'})
    assert read(log / 'invocation.json')['status'] == 'uncertain'
    assert 'thread.started' in (log / 'events.raw.jsonl').read_text()
    assert (log / 'prompt.txt').is_file()
    with pytest.raises(Failure, match='Unresolved'):
        CodexAgent(cfg, True).invoke('intent', run, log, {'prompt': 'test'})
    assert len(calls) == 1


def test_timeout_recovery_binds_media_and_preserves_uncertain_charge(tmp_path, cfg, monkeypatch):
    import sqlite3
    import subprocess
    from coworld.adapters.codex import CodexAgent
    from coworld.generation import _timed_out_edit

    write(tmp_path / 'case.json', {})
    image = tmp_path / 'sample-000.png'
    image.write_bytes(b'fixture')
    log = tmp_path / 'calls/build-0'
    monkeypatch.setattr(subprocess, 'check_output', lambda *a, **kw: 'test-cli')

    def timeout(argv, **kwargs):
        raise subprocess.TimeoutExpired(argv, 1200)

    monkeypatch.setattr(subprocess, 'run', timeout)
    with pytest.raises(subprocess.TimeoutExpired):
        CodexAgent(cfg, True).invoke('scene_build', tmp_path, log, {}, images=[image], edit=True)
    assert _timed_out_edit(log, 'scene_build', [image], cfg)
    with sqlite3.connect(tmp_path / 'ledger.sqlite') as db:
        assert db.execute('SELECT status, tokens FROM agent_calls').fetchall() == [('uncertain', None)]
    image.write_bytes(b'changed')
    with pytest.raises(Failure, match='inputs changed'):
        _timed_out_edit(log, 'scene_build', [image], cfg)
    write(log / 'invocation.json', {'status': 'uncertain', 'error_type': 'KeyboardInterrupt'})
    assert not _timed_out_edit(log, 'scene_build', [image], cfg)


def test_timeout_isolation_rejects_missing_entry_and_modified_plan(tmp_path):
    from coworld.generation import _isolate_timeout

    plan = tmp_path / 'planning/workspace'
    dest = tmp_path / 'candidates/c000'
    ws = dest / 'workspace'
    log = tmp_path / 'calls/build-0'
    for name in ('spec.json', 'plan.json', 'scene-plan.json'):
        write(ws / name, {})
        write((tmp_path if name == 'scene-plan.json' else plan) / name, {})
    with pytest.raises(Failure, match='no scene entry'):
        _isolate_timeout(tmp_path, dest, log, plan)
    (ws / 'src').mkdir()
    (ws / 'src/scene.js').write_text('export function createScene() {}')
    write(ws / 'plan.json', {'changed': True})
    with pytest.raises(Failure, match='changed plan.json'):
        _isolate_timeout(tmp_path, dest, log, plan)
    assert not (dest / 'timeout.json').exists()


def test_registered_case_bound_to_exact_prompt_and_requirements(tmp_path, cfg):
    run = tmp_path / 'registered'
    generate_scene(run, None, cfg, case_id='scn_hard_canal_town', prepare_only=True)
    record = read(run / 'case.json')
    assert len(record['must_have']) == 12
    assert (run / 'prompt.txt').read_text() == record['prompt']
    assert record['content_sha256'] == '382244ff854c017aee1072855a02501f02ff6ede69c65a4b87a2452ada2cfe9b'
    record['must_have'].pop()
    write(run / 'case.json', record)
    with pytest.raises(Failure, match='registered case changed'):
        generate_scene(run, None, cfg, resume=True, prepare_only=True)
