"""Real garden geometry, rendering and gates. All model and score responses are fixtures."""
import shutil
from pathlib import Path

import pytest

from coworld.case_import import init_args, load_case
from coworld.scene_adapter import ThreeSceneAdapter
from coworld.scene_completion import complete_scene
from coworld.scene_records import artifact
from coworld.workspace import Failure, filehash, read, snapshot, verified, write


def test_coverage_completion(tmp_path, cfg, monkeypatch):
    run = tmp_path / 'isolated'
    cfg.update(coverage_repair=True, whole_scene_repairs=0)
    case = load_case('scn_easy_japanese_garden', repo=Path(cfg['verse']))
    write(run / 'case.json', case)
    adapter = ThreeSceneAdapter(cfg)
    src = run / 'original'
    src.mkdir()
    adapter.harness.run('init', src, args=init_args(case), log=run / 'init.json')
    fixtures = Path('tests/fixtures/scenes')
    shutil.copyfile(fixtures / 'garden/plan.json', src / 'plan.json')
    adapter.harness.run('validate-plan', src, log=run / 'validate-plan.json')
    for path in [fixtures / 'garden/src', fixtures / 'common']:
        shutil.copytree(path, src / 'src', dirs_exist_ok=True)
    before = snapshot(run, src, case['case_id'])
    write(run / 'head.json', before)
    write(run / 'first/snapshot.json', before)
    adapter.validate(src, run / 'first/validation')
    write(run / 'blockout-evidence.json', {before['revision']: {
        'snapshot': artifact(run, run / 'first/snapshot.json').model_dump(), 'rgb': []}})
    write(run / 'scene-plan.json', dict(intent_sha256='fixture', capabilities=[], assumptions=[],
          spatial_relations=[], edit_granularity='region', regions=[dict(id='garden', zone='PondCourt',
          center=[0., 2., 0.], extents=[28., 8., 24.], neighbors=[], shared_resources=['src/env.js'],
          editable_paths=['src/zones/pond_court.js'])],
          acceptance=[dict(id='open', text='open', method='native_reopen', phase='delivery',
                           hard=True, intent_ids=[])]))
    calls = []

    def agent(self, stage, workspace, log, payload, *, images, schema, edit=False):
        calls.append(stage)
        assert images and all(p.is_file() for p in images)
        if stage == 'coverage_review':
            names = payload['regions']['garden']['outer_views']
            assert len(names) == 2
            return dict(regions=[dict(region='garden', views=names, quality=50,
                                       defect='fixture tree color', action='change tree tint')])
        if stage == 'scene_region':
            assert edit and payload['task']['target_regions'] == ['garden']
            assert [filehash(p) for p in images] == [v['image']['sha256'] for v in payload['visual_inputs']]
            path = workspace / 'src/zones/pond_court.js'
            path.write_text(path.read_text().replace('0x9f3028', '0xb02818'))
            return dict(summary='fixture tint', scope_proposals=[])
        assert stage == 'coverage_compare' and len(images) == 4
        return dict(winner='A' if int(before['revision'][:2], 16) % 2 else 'B',
                    regression=False, reason='simulated preference')

    def score(run, workspace, revision, out, cfg, case):
        value = .7 if revision == before else .8
        result = dict(overall=value, raw=f'{{"caps":{{"overall":{value}}}}}', acceptance_results={})
        write(out / 'workspace/judge/r00/score.json', result)
        return result

    monkeypatch.setattr('coworld.adapters.codex.CodexAgent.invoke', agent)
    monkeypatch.setattr('coworld.scene_completion.score_revision', score)
    result = complete_scene(run, cfg)
    assert calls == ['coverage_review', 'scene_region', 'coverage_compare']
    assert result['snapshot']['parent_revision'] == before['revision']
    assert read(run / 'completion/coverage/decision.json')['status'] == 'promoted'
    assert '0x9f3028' in (verified(run, before) / 'src/zones/pond_court.js').read_text()
    assert complete_scene(run, cfg) == result
    assert len(calls) == 3
    (run / 'completion/coverage/diagnosis.json').write_text('{}')
    with pytest.raises(Failure, match='diagnosis.json'):
        complete_scene(run, cfg)
