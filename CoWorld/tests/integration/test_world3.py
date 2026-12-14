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
