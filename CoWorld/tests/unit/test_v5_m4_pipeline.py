"""End-to-end offline regression tests for CoWorld V5 M4: native Blender, resume, ablations & CLI."""
import shutil
from pathlib import Path

import pytest

from coworld import cli
from coworld.ledger import Ledger
from coworld.optimization import BlindABVerdict
from coworld.scene_records import ScenePlan
from coworld.v5 import V5Config, V5Drivers, run_v5
from coworld.workspace import Failure, read
from coworld.world import pipeline as world_pipeline
from coworld.world.ir import (
    InstanceVariation,
    ParametricStyle,
    Prototype,
    PrototypeFamily,
    RecursiveNode,
    SpatialRelation,
    StyleBible,
    TerrainProfile,
    WorldIR,
)
from coworld.world.recursive_plan import Subdivision


@pytest.fixture(autouse=True)
def fixed_order(monkeypatch):
    monkeypatch.setattr('coworld.optimization.hero_refine.secrets.choice',lambda labels:labels[1])


def sources(ir,*_):
    code = (Path(__file__).parents[1]/'fixtures/v5_builder.py').read_text()
    return {p.id:code for p in ir.prototypes if p.authoring_mode!='parametric'}


def _plan(regions):
    return ScenePlan(
        intent_sha256='fixture',
        capabilities=[],
        assumptions=[],
        spatial_relations=[],
        edit_granularity='object',
        regions=regions,
        acceptance=[dict(id='open', text='reopen', intent_ids=[], method='native_reopen', hard=True)],
    )


def _style_v0(lang: str):
    return StyleBible(
        architecture_language=lang,
        geometry_vocabulary=['clean proportions', 'layered trim'],
        material_palette=['masonry', 'timber', 'stone'],
        color_palette=['#a6634b', '#d4c8b4', '#4d5e6b'],
        lighting='warm afternoon key light with cool sky fill',
        weather='clear',
        detail_density='high',
        age_and_weathering='light natural patina',
        vegetation='courtyard foliage',
        forbidden_features=['neon signage'],
    )


@pytest.mark.skipif(shutil.which('blender') is None, reason='Blender executable not installed')
def test_v5_end_to_end_outdoor_blender_with_crash_resume_and_ablations(tmp_path):
    """Full outdoor Blender Arm G (with simulated Stage 4 crash + clean resume) and Arm C comparison."""
    prompt = 'A terraced courtyard with a focal stone archway and rear row of masonry houses.'
    counters = {'plan': 0, 'subdivide': 0, 'hero': 0, 'boundary': 0, 'judge': 0}
    should_crash = [True]

    def plan_fn(p_text, b_choice, run_dir, ledger):
        counters['plan'] += 1
        assert b_choice['backend'] == 'blender'
        ledger.record_usage(
            'stage1-plan', role='coworld', stage='scene_plan', target_id='world',
            model='mock-llm', effort='high',
            usage={'input_tokens': 12000, 'cached_input_tokens': 4000, 'output_tokens': 2400, 'reasoning_tokens': 600},
            status='succeeded', elapsed_s=4.2,
        )
        plan = _plan([
            dict(id='front_court', zone='FrontCourt', center=[-6., 4., 0.], extents=[12., 12., 16.],
                 editable_paths=[], shared_resources=[], neighbors=['rear_terrace']),
            dict(id='rear_terrace', zone='RearTerrace', center=[8., 5., 0.], extents=[12., 12., 16.],
                 editable_paths=[], shared_resources=[], neighbors=['front_court']),
        ])
        terrain = TerrainProfile(kind='zone_levels', base_y=0.0, zone_levels={'front_court': 0.0, 'rear_terrace': 1.0})
        p_arch = Prototype(id='focal_arch', authoring_mode='hero_code', category='landmark',
                           brief='Focal stone archway', checks=['clear opening'], priority=90)
        p_rear = Prototype(id='terrace_house', family_id='terrace_fam', authoring_mode='parametric', category='building',
                           brief='Rear row masonry house', checks=['pitched roof', 'windows'],
                           parametric=ParametricStyle(archetype='pitched_building', primary_color='#a6634b'), priority=75)
        fam = PrototypeFamily(id='terrace_fam', category='building', brief='Terrace row', prototype_ids=['terrace_house'])
        ir = WorldIR(
            style='warm terraced courtyard',
            terrain=terrain,
            prototype_families=[fam],
            prototypes=[p_arch, p_rear],
            nodes=[
                RecursiveNode(
                    id='front_grp', parent='front_court', region='front_court', depth=1, layer='core', accessible=True,
                    authoring_mode='group', base=[-6., 0., 0.], size=[10., 10., 14.], needs_subdivision=True,
                    brief='Front courtyard group', checks=['open'],
                ),
                RecursiveNode(
                    id='rear_h1', parent='rear_terrace', region='rear_terrace', depth=1, layer='secondary', accessible=True,
                    authoring_mode='parametric', prototype_id='terrace_house', base=[8., 1.0, -4.], size=[4., 6., 4.],
                    variation=InstanceVariation(roof_style='gable', primary_color='#a6634b', window_bays=3, seed=1),
                    brief='Rear house 1', checks=['grounded'],
                ),
                RecursiveNode(
                    id='rear_h2', parent='rear_terrace', region='rear_terrace', depth=1, layer='secondary', accessible=True,
                    authoring_mode='parametric', prototype_id='terrace_house', base=[8., 1.0, 4.], size=[4.5, 7.2, 4.2],
                    variation=InstanceVariation(roof_style='hip', primary_color='#c4a882', window_bays=4, seed=2),
                    brief='Rear house 2', checks=['grounded'],
                ),
            ],
            spatial_relations=[
                SpatialRelation(subject='rear_h1', relation='adjacent_to', target='front_court', tolerance_m=15.0, boundary_contract=True),
            ],
        )
        return plan, ir, _style_v0('warm terraced masonry')

    def subdivide_call(name, stage, context, images, schema, validate):
        counters['subdivide'] += 1
        draft = Subdivision(
            prototypes=[],
            children=[
                RecursiveNode(
                    id='arch_01', parent='front_grp', region='front_court', depth=2, layer='core', accessible=True,
                    authoring_mode='hero_code', prototype_id='focal_arch', base=[-6., 0., 0.], size=[4., 5., 3.],
                    brief='Main stone arch', checks=['archway'],
                ),
            ],
            rationale='Place focal arch in front courtyard',
        )
        return draft, validate(draft)

    def inspect_fn(ir, cap_dict, run_dir, ledger):
        # Simulate coarse inspection finding rear-row terrace_house weak & undercovered -> triggers Stage 2 promotion!
        return {
            'focal_arch': {'evidence_coverage': 0.95, 'view_count': 4, 'multiview_visibility': 0.95, 'geometry': 0.88, 'material': 0.86, 'spatial': 0.95},
            'terrace_house': {'evidence_coverage': 0.52, 'view_count': 2, 'multiview_visibility': 0.45, 'geometry': 0.50, 'material': 0.48, 'spatial': 0.82, 'issues': ['plain rear facade']},
        }

    def author_hero_fn(packet, ws):
        counters['hero'] += 1
        if should_crash[0] and counters['hero']==2:
            should_crash[0] = False
            raise RuntimeError('simulated_network_drop')
        src = ws / packet['source_ref']
        src.write_text(src.read_text().replace('#923924','#127881').replace('#4a5c68','#213485'))

    def author_boundary_fn(packet, ws):
        counters['boundary'] += 1
        rel = packet['contract']['authorized_paths'][0]
        src = ws / rel
        src.write_text(src.read_text().replace('#127881','#964732'))

    def ab_judge_fn(before_views, after_views, meta):
        # Strictly verify real 3D views only (never Qwen reference paths).
        assert all('reference' not in p for p in [*before_views.values(), *after_views.values()])
        return BlindABVerdict(winner='B', accepted=True, gain=0.18, geometry=0.90, material=0.89, spatial=0.96, remaining_issues=[])

    def independent_judge_fn(brief,views,dynamic):
        counters['judge'] += 1
        ledger = Ledger(run_g/'ledger.sqlite')
        ledger.record_usage(
            'stage7-independent-judge', role='independent_judge', stage='judge', target_id='final',
            model='mock-llm', effort='high',
            usage={'input_tokens': 8000, 'output_tokens': 1200},
            status='succeeded', elapsed_s=2.1,
        )
        return {'overall': 0.91, 'passed': True, 'findings':[dict(index=0,passed=True,views=[next(iter(views))],evidence='visible silhouette')], 'motion_pass_rate': None}

    drivers = V5Drivers(
        plan_fn=plan_fn, coarse_hero_fn=sources,
        subdivide_call=subdivide_call,
        inspect_fn=inspect_fn,
        author_hero_fn=author_hero_fn,
        author_boundary_fn=author_boundary_fn,
        ab_judge_fn=ab_judge_fn,
        independent_judge_fn=independent_judge_fn,
    )
    cfg_g = V5Config(arm='G', qwen_mock=True,promote_threshold=.32,blender_capture_samples=2)
    run_g = tmp_path / 'run_arm_g'

    # 1. First execution crashes mid-Stage 4 -> state saved as blocked after Stage 3.
    with pytest.raises(RuntimeError, match='simulated_network_drop'):
        run_v5(run_g, prompt, cfg_g, drivers)
    blocked = read(run_g / 'v5-state.json')
    assert len(blocked['refinement_outcomes'])==1 and blocked['refinement_outcomes'][0]['accepted']
    assert blocked['status'] == 'blocked'
    assert blocked['current_stage'] == 'stage4_hero'
    assert blocked['completed_stages'] == ['stage0_intent', 'stage1_plan', 'stage2_coarse', 'stage3_anchor']
    assert blocked['promoted_heroes'] == ['terrace_house']  # Rear-row dynamically promoted!

    # 2. Resume completes Stage 4 -> 5 -> 5.5 -> 6 -> 7 WITHOUT re-running Stage 0-3!
    done_g = run_v5(run_g, None, cfg_g, drivers, resume=True)
    assert done_g['status'] == 'scored' and done_g['current_stage'] == 'done'
    assert counters['hero']==3
    assert run_v5(run_g,None,cfg_g,drivers,resume=True)==done_g
    assert done_g['elapsed_s']>blocked['elapsed_s']
    assert counters['plan'] == 1 and counters['subdivide'] == 1  # Never re-run on resume!
    assert counters['boundary'] >= 1 and counters['judge'] == 1
    assert done_g['stop_decision']['should_stop']
    assert done_g['stop_decision']['accepted']==(done_g['stop_decision']['reason']=='target_reached')
    with pytest.raises(Failure,match='configuration'):
        run_v5(run_g,None,cfg_g.model_copy(update={'model_config_frozen':{'model':'changed'}}),drivers,resume=True)
    (Path(done_g['workspace'])/'scene_main.py').write_text('modified')
    with pytest.raises(Failure,match='workspace'):
        run_v5(run_g,None,cfg_g,drivers,resume=True)
    assert (run_g / 'experiment-report.json').is_file()
    assert (run_g / 'usage_ledger.jsonl').is_file()
    usage = read(run_g / 'usage_summary.json')
    assert usage['by_role']['coworld']['total_tokens'] == 14400  # Exact input+output, zero double-counting!
    assert usage['by_role']['independent_judge']['total_tokens'] == 9200

    # Verify unified status() reports V5 state & usage cleanly.
    st = world_pipeline.status(run_g)
    assert st['version'] == 'v5' and st['state']['status'] == 'scored' and 'usage_summary' in st

    # 3. Run Arm C (code-only V5): zero Hero/Region/Boundary edits, zero Qwen calls, still runs Stage 6 & 7!
    counters_c = {'hero': 0, 'judge': 0}
    drivers_c = V5Drivers(
        plan_fn=plan_fn, coarse_hero_fn=sources,
        subdivide_call=subdivide_call,
        inspect_fn=inspect_fn,
        author_hero_fn=lambda pkt, w: counters_c.__setitem__('hero', counters_c['hero'] + 1),
        independent_judge_fn=lambda brief, views, dynamic: (counters_c.__setitem__('judge', counters_c['judge'] + 1) or {'overall': 0.80, 'passed': True, 'findings':[dict(index=0,passed=True,views=[next(iter(views))],evidence='visible facade')]}),
    )
    done_c = run_v5(tmp_path / 'run_arm_c', prompt, V5Config(arm='C', backend='blender'), drivers_c)
    assert done_c['status'] == 'scored' and done_c['ablation_arm'] == 'C'
    assert counters_c['hero'] == 0 and counters_c['judge'] == 1
    assert done_c['anchor_result'] is None and done_c['refinement_outcomes'] == []


@pytest.mark.skipif(shutil.which('blender') is None, reason='Blender executable not installed')
def test_v5_end_to_end_indoor_native_blender_with_qwen_mock_daemon(tmp_path):
    """Full indoor native Blender Arm G: auto-route -> .blend + BVH + Cycles masks -> Qwen anchor V1 -> zero-token recapture -> reopen."""
    prompt = 'Create a photorealistic warm minimalist reading studio interior and deliver an editable .blend file.'
    capture_calls = [0]

    def plan_fn(p_text, b_choice, run_dir, ledger):
        assert b_choice['backend'] == 'blender'
        ledger.record_usage(
            'indoor-plan', role='coworld', stage='scene_plan', target_id='studio',
            model='mock-llm', effort='high',
            usage={'input_tokens': 10000, 'output_tokens': 2000},
            status='succeeded', elapsed_s=3.0,
        )
        plan = _plan([
            dict(id='studio', zone='Studio', center=[0., 2., 0.], extents=[10., 5., 10.],
                 editable_paths=[], shared_resources=[], neighbors=[]),
        ])
        p_desk = Prototype(id='oak_desk', authoring_mode='parametric', category='furniture',
                           brief='Oak study desk', checks=['four legs'],
                           parametric=ParametricStyle(archetype='furniture_set', primary_color='#8b6442'), priority=65)
        p_chair = Prototype(id='accent_chair', authoring_mode='hero_code', category='furniture',
                            brief='Sculpted reading chair', checks=['clean silhouette'], priority=90)
        ir = WorldIR(
            style='warm minimalist studio',
            interior=True,
            prototypes=[p_desk, p_chair],
            nodes=[
                RecursiveNode(id='desk_01', parent='studio', region='studio', depth=1, layer='core', accessible=True, interior=True,
                              authoring_mode='parametric', prototype_id='oak_desk', base=[0., 0., 0.], size=[2.0, 0.8, 1.0],
                              brief='Study desk', checks=['flat']),
                RecursiveNode(id='chair_01', parent='studio', region='studio', depth=1, layer='core', accessible=True, interior=True,
                              authoring_mode='hero_code', prototype_id='accent_chair', base=[2.4, 0., 0.], size=[0.7, 0.9, 0.7],
                              brief='Reading chair', checks=['upright']),
            ],
        )
        return plan, ir, _style_v0('warm timber interior')

    def inspect_fn(ir, cap_dict, run_dir, ledger):
        capture_calls[0] += 1
        # First inspection marks oak_desk unverified (coverage 0.35 < 0.50) -> forces zero-token recapture in Stage 5!
        if capture_calls[0] == 1:
            return {
                'accent_chair': {'evidence_coverage': 0.90, 'view_count': 4, 'geometry': 0.75, 'material': 0.74, 'spatial': 0.94},
                'oak_desk': {'evidence_coverage': 0.35, 'view_count': 1, 'spatial': 0.95},
            }
        # After Stage 5 zero-token recapture, oak_desk becomes verified and passes!
        return {
            'accent_chair': dict(geometry=.91,material=.9,spatial=.95),
            'oak_desk': {'evidence_coverage': 0.88, 'view_count': 4, 'geometry': 0.90, 'material': 0.88, 'spatial': 0.95, 'issues': []},
        }

    def author_hero_fn(packet, ws):
        assert packet['qwen_reference'] is not None
        assert packet['qwen_reference']['admission_tier'] == 'Appearance Only'
        assert packet['qwen_reference']['whitebox_has_priority'] is True
        assert packet['style_bible']['version'] == 'V1' and packet['style_bible']['locked'] is True
        src = ws / packet['source_ref']
        src.write_text(src.read_text().replace('#923924','#127881').replace('#4a5c68','#213485'))

    def ab_judge_fn(before_views, after_views, meta):
        assert len(before_views) == 4 and len(after_views) == 4
        assert all('reference' not in p for p in [*before_views.values(), *after_views.values()])
        return BlindABVerdict(winner='B', accepted=True, gain=0.16, geometry=0.91, material=0.90, spatial=0.95, remaining_issues=[])

    def independent_judge_fn(brief,views,dynamic):
        assert brief['prompt']==prompt and views and not dynamic
        assert all(p.suffix=='.png' for p in Path(next(iter(views.values()))).parent.iterdir())
        ledger=Ledger(run_dir/'ledger.sqlite')
        ledger.record_usage(
            'indoor-judge', role='independent_judge', stage='judge', target_id='final',
            model='mock-llm', effort='high',
            usage={'input_tokens': 7500, 'output_tokens': 1100},
            status='succeeded', elapsed_s=1.8,
        )
        return {'overall': 0.92, 'passed': True, 'findings':[dict(index=0,passed=True,views=[next(iter(views))],evidence='visible silhouette')]}

    cfg = V5Config(
        arm='G',
        backend='blender',
        qwen_mock=True,
        qwen_steps=2,
        blender_capture_size=[128, 96],
        blender_capture_samples=2,
    )
    run_dir = tmp_path / 'run_indoor_blender'
    res = run_v5(run_dir, prompt, cfg, V5Drivers(
        plan_fn=plan_fn, coarse_hero_fn=sources,
        inspect_fn=inspect_fn,
        author_hero_fn=author_hero_fn,
        ab_judge_fn=ab_judge_fn,
        independent_judge_fn=independent_judge_fn,
    ))
    assert res['status'] == 'scored' and res['backend'] == 'blender'
    assert res['anchor_result']['admitted'] is True and res['anchor_result']['tier'] == 'Appearance Only'
    assert capture_calls[0] == 2  # Coarse capture + Stage 5 zero-token recapture for unverified oak_desk!
    assert res['stop_decision']['reason'] == 'target_reached' and res['stop_decision']['accepted'] is True
    assert res['deliverable']['status'] == 'reopened' and res['deliverable']['primary_file'] == 'scene.blend'
    assert res['metrics']['qwen_admission_rate'] == 1.0
    assert res['metrics']['gpu_telemetry']['requests'] == 2  # Global anchor + accent_chair Hero!
    assert (run_dir / 'guidance/world-model-status.json').is_file()


def test_v5_cli_prepare_only_and_guards(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / 'configs').mkdir()
    (tmp_path / 'configs/mvp.yaml').write_text('schema_version: 1\n', encoding='utf-8')
    monkeypatch.setattr(cli, 'config', lambda _p: {'schema_version': 1})

    args = cli.parser().parse_args([
        'generate', '--v5', '--ablation', 'E', '--backend', 'auto',
        '--prompt', 'An interactive courtyard market', '--run', 'demo-v5', '--prepare-only',
    ])
    out = cli.execute(args)
    assert out['status'] == 'prepared' and out['ablation_arm'] == 'E'

    st = cli.execute(cli.parser().parse_args(['status', '--run', 'demo-v5']))
    assert st['version'] == 'v5' and st['state']['status'] == 'prepared'

    # V5 rejects --max-calls cleanly since V5 is strictly token-only.
    bad = cli.parser().parse_args([
        'generate', '--v5', '--prompt', 'test', '--run', 'demo-bad', '--max-calls', '60', '--prepare-only',
    ])
    with pytest.raises(Failure, match='token-only'):
        cli.execute(bad)
