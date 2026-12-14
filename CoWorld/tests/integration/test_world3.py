"""Test replies, actual native pipeline and browser."""
import shutil
from pathlib import Path

from coworld.world.scheduler import configure
from coworld.generation import generate_scene
from coworld.workspace import read, write, verified


def test_world3_garden(tmp_path, cfg, monkeypatch):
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
            return dict(style='garden',nodes=[dict(id='pine',kind='tree',parent='garden',region='garden',
               base=[4.5,-.02,-3.],size=[.85,2.2,.85],yaw=0.,color='#456735',variant=2,
               accessible=True,brief='garden tree',checks=['visible crown'])])
        elif stage=='scene_build':
            assert 'mountWorld' in payload['world_assembly']['contract']
            for src in [fixtures/'src',fixtures.parent/'common']:
                shutil.copytree(src,root/'src',dirs_exist_ok=True)
            p=root/'src/scene.js'
            p.write_text("import {mountWorld} from './assets/cw3_assembly.js';\n"+p.read_text().replace(
                'return {scene,cameras', 'mountWorld(THREE,scene);return {scene,cameras'))
        else:
            raise AssertionError(stage)
    monkeypatch.setattr('coworld.adapters.codex.CodexAgent.invoke',invoke)
    run=tmp_path/'garden'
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
