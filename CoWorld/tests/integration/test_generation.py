"""Offline orchestration test with explicitly substituted modeling, real native tools."""
import shutil
import subprocess
import pytest
from copy import deepcopy
from pathlib import Path

from coworld.blockout_review import review_blockout
from coworld.generation import generate_scene
from coworld.region_generation import reviewed_source
from coworld.regions import issue_task
from coworld.scene_completion import complete_scene
from coworld.scene_records import ScenePlan, verify_artifact
from coworld.workspace import Failure, filehash, read, write


@pytest.mark.parametrize("stop_budget_at", [None, "alternate_build", "whole_repair", "timeout_build"])
def test_native_generation_and_reopen(tmp_path, cfg, monkeypatch, stop_budget_at):
    cfg = deepcopy(cfg)
    cfg['max_repairs'] = 0
    cfg['layout_proposals'] = []
    cfg['retain_blockout_alternatives'] = True
    if stop_budget_at == 'timeout_build':
        cfg['max_repairs'] = 1
        cfg['retain_blockout_alternatives'] = False
    calls = []

    def invoke(self, stage, root, log, payload, **kwargs):
        calls.append(stage)
        if stage == 'intent':
            return {'prompt': payload['prompt'], 'items': [], 'unresolved': ['offline fixture semantics']}
        fixtures = Path('tests/fixtures/scenes/garden')
        if stage == 'scene_plan':
            shutil.copyfile(fixtures / 'plan.json', root / 'plan.json')
            native = read(root / 'plan.json')
            plan = ScenePlan(intent_sha256=payload['intent_sha256'],
                regions=[{'id': z['name'], 'zone': z['name'], **z['bbox'],
                          'editable_paths': ['src/zones/pond_court.js'], 'neighbors': [], 'shared_resources': ['src/env.js']}
                         for z in native['zones']], spatial_relations=['fixture only'],
                capabilities=['editable source'], edit_granularity='region', assumptions=['fixture substitution'],
                acceptance=[{'id': 'reopen', 'text': 'open scene', 'intent_ids': [], 'method': 'native_reopen',
                             'hard': True, 'phase': 'delivery'},
                            {'id': 'pond', 'text': 'pond visible', 'intent_ids': [], 'method': 'visual',
                             'hard': True, 'phase': 'blockout'}])
            write(root / 'scene-plan.json', plan.model_dump())
        elif stage in ('scene_build', 'scene_repair'):
            assert payload['layout_proposals'][0]['source_snapshot'] is None
            assert payload['layout_proposals'][0]['source'] == 'program'
            if stop_budget_at == 'timeout_build' and stage == 'scene_build':
                (root / 'src/scene.js').write_text('export function createScene( /* interrupted */')
                write(log / 'pending.json', {'status': 'pending'})
                (log / 'prompt.txt').write_text('fixture')
                write(log / 'invocation.json', {
                    'stage': stage, 'status': 'uncertain', 'error_type': 'TimeoutExpired',
                    'model': self.cfg['model'], 'effort': self.cfg['effort'],
                    'prompt_sha256': filehash(log / 'prompt.txt'),
                    'images': [p.name for p in kwargs['images']],
                    'image_sha256': [filehash(p) for p in kwargs['images']],
                })
                raise subprocess.TimeoutExpired(['codex'], 1200)
            if stage == 'scene_repair':
                assert payload['failures']['build']['status'] != 'pass'
                assert 'interrupted' in (root / 'src/scene.js').read_text()
            if 'comparison_objective' in payload and stop_budget_at == 'alternate_build':
                raise Failure('budget_exceeded', 'fixture call reserve')
            shutil.copytree(fixtures / 'src', root / 'src', dirs_exist_ok=True)
            shutil.copytree(Path('tests/fixtures/scenes/common'), root / 'src', dirs_exist_ok=True)
            if 'comparison_objective' in payload:
                entry = root / 'src/scene.js'
                entry.write_text(entry.read_text() + '\n// Alternate fixture revision.\n')
        else:
            raise AssertionError(stage)
        return 'fixture source'

    monkeypatch.setattr('coworld.generation.CodexAgent.invoke', invoke)
    run = tmp_path / 'generation'
    original_write = write
    interrupted = []

    def interrupt_publish(path, value):
        if path == run / 'head.json' and not interrupted:
            interrupted.append(True)
            raise OSError('simulated interruption before publication')
        original_write(path, value)

    monkeypatch.setattr('coworld.generation.write', interrupt_publish)
    with pytest.raises(OSError, match='simulated interruption'):
        generate_scene(run, 'Offline garden fixture, not a free-prompt quality test', cfg, live=True)
    assert (run / 'delivery.json').exists()
    assert not (run / 'head.json').exists()
    assert read(run / 'generation-state.json')['status'] == 'blocked'
    result = generate_scene(run, None, cfg, live=True, resume=True)
    assert result['status'] == 'delivered'
    assert len(calls) == 4
    manifest = read(run / 'delivery.json')
    assert manifest['unverified']
    blockout = read(run / 'handoffs/04-blockout.json')['record']
    assert not blockout['stable']
    assert len(blockout['retained_candidates']) == (1 if stop_budget_at in ('alternate_build', 'timeout_build') else 2)
    evidence = read(run / 'blockout-evidence.json')
    assert set(evidence) == set(blockout['retained_candidates'])
    for revision, album in evidence.items():
        survey = read(verify_artifact(run, album['manifest']))
        assert survey['revision'] == revision
        assert survey['tool_versions']['capture_mode'] == 'authored_survey'
        assert len(album['rgb']) == len(read(run / 'delivery/workspace/plan.json')['cameras'])
        assert all(verify_artifact(run, ref).is_file() for ref in album['rgb'])
        assert reviewed_source(run, revision)['registry_ref'] == album['registry']['path']
    assert read(run / read(run / 'head.json')['registry_ref'])['registry']
    assert (run / 'delivery/workspace/src/scene.js').exists()
    result2 = generate_scene(run, None, cfg, live=True, resume=True)
    assert result == result2
    assert len(calls) == 4
    if stop_budget_at == 'timeout_build':
        assert calls == ['intent', 'scene_plan', 'scene_build', 'scene_repair']
        assert (run / 'calls/build-0/pending.json').exists()
        assert not (run / 'calls/build-0/receipt.json').exists()
        assert read(run / 'candidates/c000/timeout.json')['status'] == 'uncertain'
        assert 'interrupted' in (run / 'candidates/c000/workspace/src/scene.js').read_text()
        assert read(run / 'candidates/c001/snapshot.json')['revision'] == result['verified_revision']
        return
    if stop_budget_at == 'alternate_build':
        stopped = read(run / 'candidate-search-stop.json')
        assert stopped['stage'] == 'build-1'
        assert stopped['eligible_revisions'] == [result['verified_revision']]

        def exhausted(*args, **kwargs):
            raise Failure('budget_exceeded', 'fixture review reserve')

        monkeypatch.setattr('coworld.blockout_review.CodexAgent.invoke', exhausted)
        finished = complete_scene(run, cfg)
        assert finished['score'] is None
        assert finished['score_ref'] is None
        assert finished['snapshot']['revision'] == result['verified_revision']
        assert (run / finished['reopened'] / 'src/scene.js').is_file()
        assert read(run / 'completion/manifest.json')['unverified']
        assert read(run / 'completion/budget-stop.json')['code'] == 'budget_exceeded'
        assert complete_scene(run, cfg) == finished
        return

    reviews = []

    def assess(_self, stage, folder, _log, payload, *, images, schema=None, edit=False):
        if stage == 'scene_repair' and stop_budget_at == 'whole_repair':
            assert edit
            raise Failure('budget_exceeded', 'fixture repair reserve')
        assert stage == 'scene_blockout_review'
        assert [item['id'] for item in payload['criteria']] == ['pond']
        assert not (folder / 'src').exists()
        reviews.append((folder, [p.read_bytes() for p in images]))
        return {'observations': [{'id': 'pond', 'status': 'pass', 'views': [1], 'reason': 'fixture view'}]}

    monkeypatch.setattr('coworld.blockout_review.CodexAgent.invoke', assess)
    alternative = blockout['retained_candidates'][1]
    review = review_blockout(tmp_path / 'review', run, alternative, cfg, live=True)
    assert reviews[0][0] != reviews[1][0] and reviews[0][1] == reviews[1][1]
    plan = ScenePlan.model_validate(read(run / 'scene-plan.json'))
    task = issue_task(plan, review, [plan.regions[0].id], ['refine geometry'], ['pond visible'])
    assert task.accepted_blockout_revision == alternative
    assert read(run / 'head.json')['revision'] != alternative

    def rate(_run, _source, revision, out, _cfg, _case):
        value = 0.81 if revision['revision'] == alternative else 0.74
        judgment = {'overall': value, 'raw': f'{{"caps":{{"overall":{value}}}}}',
                    'acceptance_results': {},
                    'improvement_plan': ['Refine textured planting'] if stop_budget_at == 'whole_repair' else []}
        write(out / 'workspace/judge/r00/score.json', judgment)
        return judgment

    monkeypatch.setattr('coworld.scene_completion.score_revision', rate)
    finished = complete_scene(run, cfg)
    assert finished['snapshot']['revision'] == alternative
    assert set(finished['candidates']) == set(blockout['retained_candidates'])
    assert (run / finished['reopened'] / 'src/scene.js').is_file()
    if stop_budget_at == 'whole_repair':
        assert read(run / 'completion/budget-stop.json')['selected_revision'] == alternative
    assert complete_scene(run, cfg) == finished
