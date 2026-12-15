"""Test replies, actual native pipeline and browser."""
import shutil
import pytest
from pathlib import Path

from coworld.world.scheduler import configure
from coworld.generation import generate_scene
from coworld.workspace import read, write, verified


@pytest.mark.parametrize("v4", [False, True])
def test_world3_garden(tmp_path, cfg, monkeypatch, v4):
    cfg=configure({**cfg,'max_repairs':0})
    calls=[]
    def invoke(self, stage, root, log, payload, **kwargs):
        calls.append(stage)
        fixtures=Path('tests/fixtures/scenes/garden')
        if stage=='intent':
            return dict(prompt=payload['prompt'],items=[],unresolved=[])
        if stage=='scene_plan':
            shutil.copyfile(fixtures/'plan.json',root/'plan.json')
            z=read(root/'plan.json')['zones'][0]
            write(root/'scene-plan.json',dict(intent_sha256=payload['intent_sha256'],
                  regions=[dict(id='garden',zone=z['name'],**z['bbox'],editable_paths=['src/zones/pond_court.js'],
                  neighbors=[],shared_resources=['src/env.js'])],capabilities=[],spatial_relations=[],
                  edit_granularity='asset',assumptions=[],acceptance=[
                  dict(id='open',text='open',intent_ids=[],method='native_reopen',hard=True,phase='delivery')]))
        elif stage=='world_director':
            if v4:
                assert 'spatial_contract' in payload
            return dict(style='garden',nodes=[dict(**({'layer':'secondary'} if v4 else {}),id='pine',kind='tree',parent='garden',region='garden',
               base=[4.5,-.02,-3.],size=[.85,2.2,.85],yaw=0.,color='#456735',variant=2,
               accessible=True,brief='garden tree',checks=['visible crown'])])
        elif stage=='scene_build':
            assert 'mountWorld' in payload['world_assembly']['contract']
            if v4:
                assert payload['spatial_layers'] == {'pine': 'secondary'}
            for src in [fixtures/'src',fixtures.parent/'common']:
                shutil.copytree(src,root/'src',dirs_exist_ok=True)
            p=root/'src/scene.js'
            p.write_text("import {mountWorld} from './assets/cw3_assembly.js';\n"+p.read_text().replace(
                'return {scene,cameras', 'mountWorld(THREE,scene);return {scene,cameras'))
        elif v4 and stage == 'coverage_review':
            assert payload['regions']['pine']['layer'] == 'secondary'
            return dict(regions=[dict(region='pine', quality=None, views=[], defect='', action='')])
        else:
            raise AssertionError(stage)
    monkeypatch.setattr('coworld.adapters.codex.CodexAgent.invoke',invoke)
    run=tmp_path/'garden'
    if v4:
        return verify_lifecycle(run, cfg, monkeypatch, calls)
    result=generate_scene(run,'Fixture garden',cfg,live=True)
    assert result['status']=='delivered'
    assert (verified(run,read(run/'head.json'))/'src/assets/cw3_pine.js').exists()
    assert generate_scene(run,None,cfg,live=True,resume=True)==result
    assert calls==['intent','scene_plan','world_director','scene_build']
    verify_optimization(run,cfg,monkeypatch)


def verify_optimization(run,cfg,monkeypatch):
    from coworld.scene_completion import complete_scene
    previous=read(run/'head.json')['revision']
    calls=[]
    def score(run,workspace,revision,out,cfg,case):
        # A preferred local edit must be rolled back when the whole score falls.
        value=.8 if revision['revision']==previous else .7
        result=dict(overall=value,raw=f'{{"caps":{{"overall":{value}}}}}',acceptance_results={})
        write(out/'workspace/judge/r00/score.json',result)
        return result
    def invoke(self,stage,root,log,payload,**kwargs):
        calls.append(stage)
        if stage=='coverage_review':
            target=payload['regions']['pine']
            return dict(regions=[dict(region='pine',quality=55,views=target['outer_views'],
                      defect='fixture crown color',action='make foliage darker')])
        if stage=='scene_region':
            assert payload['permissions']=={'garden':['src/assets/cw3_pine.js']}
            path=root/'src/assets/cw3_pine.js'
            path.write_text(path.read_text().replace('#456735','#344a21'))
            return dict(summary='adjust tree color',scope_proposals=[])
        if stage=='coverage_compare':
            return dict(winner='A' if int(previous[:2],16)%2 else 'B',
                        regression=False,reason='fixture local preference')
        raise AssertionError(stage)
    monkeypatch.setattr('coworld.adapters.codex.CodexAgent.invoke',invoke)
    monkeypatch.setattr('coworld.scene_completion.score_revision',score)
    result=complete_scene(run,cfg)
    assert result['snapshot']['revision']==previous
    assert calls==['coverage_review','scene_region','coverage_compare']
    decisions=read(run/'completion/optimization.json')
    assert decisions[0]['candidate_score']=='0.7' and decisions[0]['status']=='retained_parent'
    assert decisions[1]['target'] is None
    assert complete_scene(run,cfg)==result


def verify_lifecycle(run, cfg, monkeypatch, calls):
    from coworld.world import pipeline
    from coworld.scene_records import artifact
    from coworld.workspace import Failure

    backend = 'both' if shutil.which('blender') else 'threejs'
    cfg = pipeline.settings(cfg, backend=backend)
    attempts = []

    def score(root, source, revision, out, settings, case):
        attempts.append(out)
        if out == run / 'independent' and attempts.count(out) == 1:
            raise Failure('capture_error', 'fixture interruption before final judge')
        result = dict(overall=.75, passed=False, raw='{"caps":{"overall":0.75}}', acceptance_results={})
        path = out / 'workspace/judge/r00/score.json'
        write(path, result)
        write(out / 'score-ref.json', artifact(root, path).model_dump())
        return result

    monkeypatch.setattr('coworld.scene_completion.score_revision', score)
    monkeypatch.setattr(pipeline, 'score_revision', score)
    pipeline.execute(run, 'Fixture garden', cfg, prepare_only=True)
    assert not calls
    with pytest.raises(Failure, match='fixture interruption'):
        pipeline.execute(run, None, cfg, resume=True, live=True)
    state = pipeline.status(run)
    assert state['pipeline']['stage'] == 'independent' and state['pipeline']['status'] == 'blocked'
    assert state['generation']['status'] == 'delivered'
    assert calls == ['intent', 'scene_plan', 'world_director', 'scene_build', 'coverage_review']
    result = pipeline.execute(run, None, cfg, resume=True, live=True)
    assert result['score'] == '0.75' and not result['passed'] and result['status'] == 'scored'
    summary = read(run / result['outputs']['coverage']['path'])
    assert summary['objects']['pine']['status'] == 'observed'
    assert 'detail-pine-rear' in summary['objects']['pine']['views']
    assert (run / 'inspection.html').is_file()
    assert len(attempts) == 3
    if backend == 'both':
        assert (run / 'blender' / result['revision'] / 'scene.blend').is_file()
    assert pipeline.execute(run, None, cfg, resume=True, live=True) == result
    assert len(calls) == 5 and len(attempts) == 3
    score_file = run / result['outputs']['independent']['path']
    score_file.write_text('{}')
    with pytest.raises(Failure, match='score.json'):
        pipeline.execute(run, None, cfg, resume=True, live=True)
