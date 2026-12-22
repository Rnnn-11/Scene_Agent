"""Unit tests for CoWorld V5 M1.5: token-only accounting, SpatialRelation, PrototypeFamily, StyleBible, QualityMap."""
import json
from copy import deepcopy

import pytest
from pydantic import ValidationError

from coworld.ledger import Ledger, extract_codex_usage
from coworld.optimization import (
    DimensionState,
    PlanningCandidate,
    QualityEntry,
    QualityMap,
    StopDecision,
    rank_planning_heroes,
    rebalance_heroes,
)
from coworld.scene_records import ScenePlan
from coworld.workspace import read
from coworld.world import pipeline
from coworld.world.ir import (
    InstanceVariation,
    ParametricStyle,
    Prototype,
    PrototypeFamily,
    RecursiveNode,
    SpatialRelation,
    StyleBible,
    TerrainProfile,
    Volume,
    WorldIR,
    boundary_region_pairs,
    diagnose_repetition,
)
from coworld.world.massing import ir_conflicts, save_ir_whitebox
from coworld.world.recursive_plan import Subdivision, plan_recursively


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


def test_token_only_ledger_no_call_caps_and_exact_accounting(tmp_path):
    ledger = Ledger(tmp_path / 'ledger.sqlite')
    track_limits = {'mode': 'track_only', 'model_calls': 2, 'tokens': 100}

    # Exceeds both legacy 2-call and 100-token limits without raising budget_exceeded.
    for idx in range(25):
        key = f'call-{idx}'
        meta = {
            'role': 'coworld',
            'stage': 'hero_refine',
            'target_id': f'proto_{idx % 3}',
            'model': 'nxai/gpt-6.2-astra',
            'effort': 'high',
        }
        ledger.reserve_agent(key, 32000, track_limits, metadata=meta)
        usage = {
            'input_tokens': 32000,
            'cached_input_tokens': 24000,
            'output_tokens': 4800,
            'reasoning_tokens': 1800,
        }
        ledger.settle_agent(key, None, 'succeeded', usage=usage, metadata={**meta, 'elapsed_s': 12.5}, export=False)

    # Idempotent resume / cache reuse with the same key must NOT double-count.
    ledger.settle_agent(
        'call-0',
        36800,
        'succeeded',
        usage={'input_tokens': 32000, 'cached_input_tokens': 24000, 'output_tokens': 4800, 'reasoning_tokens': 1800},
        metadata={'role': 'coworld', 'stage': 'hero_refine', 'target_id': 'proto_0', 'model': 'nxai/gpt-6.2-astra', 'effort': 'high', 'elapsed_s': 12.5},
        export=False,
    )

    # Record Native (with OpenAI nested details shape) and Independent Judge (missing usage -> "unknown").
    native_usage = extract_codex_usage([
        {
            'type': 'turn.completed',
            'usage': {
                'input_tokens': 50000,
                'input_tokens_details': {'cached_tokens': 30000},
                'output_tokens': 8000,
                'output_tokens_details': {'reasoning_tokens': 2500},
            },
        },
        {
            'type': 'turn.completed',
            'usage': {'input_tokens': 10000, 'output_tokens': 2000},
        },
    ])
    assert native_usage == {
        'input_tokens': 60000,
        'cached_input_tokens': 30000,
        'output_tokens': 10000,
        'reasoning_tokens': 2500,
        'total_tokens': 70000,
    }
    ledger.record_usage(
        'native-session-1',
        role='native',
        stage='native_build',
        target_id='scene',
        model='nxai/gpt-6.2-astra',
        effort='high',
        usage=native_usage,
        status='succeeded',
        elapsed_s=400.0,
        export=False,
    )
    ledger.record_usage(
        'judge-1',
        role='independent_judge',
        stage='judge',
        target_id='r00',
        model='nxai/gpt-6.2-astra',
        effort='high',
        usage=None,
        status='succeeded',
        elapsed_s=35.0,
        export=False,
    )
    jsonl_path, summary_path = ledger.export_usage()

    rows = [json.loads(line) for line in jsonl_path.read_text().splitlines() if line.strip()]
    assert len(rows) == 27  # 25 coworld (deduped!) + 1 native + 1 judge
    first = rows[0]
    # Total strictly equals input + output (cached & reasoning are subsets, never added).
    assert first['total_tokens'] == 36800
    assert first['cached_input_tokens'] == 24000
    assert first['reasoning_tokens'] == 1800

    judge_row = next(r for r in rows if r['role'] == 'independent_judge')
    assert judge_row['total_tokens'] == 'unknown'
    assert judge_row['input_tokens'] == 'unknown'
    assert judge_row['output_tokens'] == 'unknown'

    summary = read(summary_path)
    assert summary['by_role']['coworld']['calls'] == 25
    assert summary['by_role']['coworld']['total_tokens'] == 25 * 36800
    assert summary['by_role']['coworld']['usage_complete'] is True
    assert summary['by_role']['native']['calls'] == 1
    assert summary['by_role']['native']['total_tokens'] == 70000
    assert summary['by_role']['independent_judge']['calls'] == 1
    assert summary['by_role']['independent_judge']['total_tokens'] == 'unknown'
    assert summary['by_role']['independent_judge']['unknown_usage_calls'] == 1
    assert summary['overall']['unknown_usage_calls'] == 1
    assert summary['overall']['usage_complete'] is False


def test_track_only_lifts_pipeline_recursive_and_motion_caps(cfg, tmp_path):
    conf = pipeline.settings(deepcopy(cfg), track_only=True)
    assert conf['budgets']['mode'] == 'track_only'
    # limits() must not subtract judge slots or token reserves in track_only mode.
    gen_cfg = pipeline.limits(conf, 'generation')
    sel_cfg = pipeline.limits(conf, 'selection')
    assert gen_cfg['budgets'] == conf['budgets'] == sel_cfg['budgets']

    # Motion prototypes are never demoted even if an explicit legacy max_heroes cap is called.
    p_m1 = Prototype(id='mover_a', authoring_mode='motion_code', category='vehicle', brief='A', checks=['ok'], priority=90)
    p_m2 = Prototype(id='mover_b', authoring_mode='motion_code', category='vehicle', brief='B', checks=['ok'], priority=80)
    p_h1 = Prototype(id='hero_a', authoring_mode='hero_code', category='landmark', brief='H', checks=['ok'], priority=70)
    nodes = [
        RecursiveNode(id='n1', parent='r1', region='r1', depth=1, layer='core', accessible=True,
                      authoring_mode='motion_code', prototype_id='mover_a', base=[-4., 0., 0.], size=[1., 1., 1.],
                      brief='m1', checks=['ok']),
        RecursiveNode(id='n2', parent='r1', region='r1', depth=1, layer='core', accessible=True,
                      authoring_mode='motion_code', prototype_id='mover_b', base=[0., 0., 0.], size=[1., 1., 1.],
                      brief='m2', checks=['ok']),
        RecursiveNode(id='n3', parent='r1', region='r1', depth=1, layer='core', accessible=True,
                      authoring_mode='hero_code', prototype_id='hero_a', base=[4., 0., 0.], size=[1., 1., 1.],
                      brief='h1', checks=['ok']),
    ]
    ir = WorldIR(style='general', prototypes=[p_m1, p_m2, p_h1], nodes=nodes)
    # Uncapped (None) keeps all.
    kept_ir, demoted_none = ir.enforce_hero_quota(None)
    assert demoted_none == [] and len(kept_ir.prototypes) == 3
    # Explicit cap=1 still keeps BOTH motion prototypes and only demotes hero_a.
    capped_ir, demoted = ir.enforce_hero_quota(1)
    assert demoted == ['hero_a']
    by_p = capped_ir.prototype_map()
    assert by_p['mover_a'].authoring_mode == 'motion_code'
    assert by_p['mover_b'].authoring_mode == 'motion_code'
    assert by_p['hero_a'].authoring_mode == 'parametric'

    # plan_recursively defaults to track_only=True: ignores remaining_calls=0 and keeps all heroes.
    plan = _plan([dict(id='r1', zone='R1', center=[0., 4., 0.], extents=[20., 10., 20.],
                       editable_paths=[], shared_resources=[], neighbors=[])])
    initial = WorldIR(
        style='general',
        prototypes=[],
        nodes=[RecursiveNode(id='grp', parent='r1', region='r1', depth=1, layer='core', accessible=True,
                             authoring_mode='group', base=[0., 0., 0.], size=[16., 8., 16.],
                             needs_subdivision=True, brief='Group', checks=['ok'])],
    )

    def fake_call(name, stage, context, images, schema, validate):
        draft = Subdivision(
            prototypes=[p_m1, p_h1],
            children=[
                RecursiveNode(id='c1', parent='grp', region='r1', depth=2, layer='core', accessible=True,
                              authoring_mode='motion_code', prototype_id='mover_a', base=[-3., 0., 0.],
                              size=[2., 2., 2.], brief='m', checks=['ok']),
                RecursiveNode(id='c2', parent='grp', region='r1', depth=2, layer='core', accessible=True,
                              authoring_mode='hero_code', prototype_id='hero_a', base=[3., 0., 0.],
                              size=[2., 2., 2.], brief='h', checks=['ok']),
            ],
            rationale='split',
        )
        return draft, validate(draft)

    out_ir, audit, _ = plan_recursively(
        tmp_path, plan, dict(prompt='general scene', must_have=[]), initial, fake_call,
        remaining_calls=lambda: 0, min_reserve=12, cameras=[],
    )
    assert audit['track_only'] is True
    assert len(audit['expanded']) == 1 and audit['stopped'] == [] and audit['demoted_heroes'] == []
    assert out_ir.prototype_map()['hero_a'].authoring_mode == 'hero_code'


def test_spatial_relations_exemptions_and_checks(tmp_path):
    plan = _plan([
        dict(id='west', zone='West', center=[-10., 4., 0.], extents=[10., 10., 20.],
             editable_paths=[], shared_resources=[], neighbors=['center']),
        dict(id='center', zone='Center', center=[0., 4., 0.], extents=[10., 10., 20.],
             editable_paths=[], shared_resources=[], neighbors=['west', 'east']),
        dict(id='east', zone='East', center=[10., 4., 0.], extents=[10., 10., 20.],
             editable_paths=[], shared_resources=[], neighbors=['center']),
    ])
    terrain = TerrainProfile(kind='zone_levels', base_y=0.0, zone_levels={'west': 1.2, 'center': 0.0, 'east': 1.2})
    p_std = Prototype(id='std', authoring_mode='parametric', category='structure', brief='Std', checks=['ok'])
    p_hero = Prototype(id='hero', authoring_mode='hero_code', category='landmark', brief='Hero', checks=['ok'])
    p_mot = Prototype(id='mot', authoring_mode='motion_code', category='vessel', brief='Craft', checks=['ok'])

    water = RecursiveNode(
        id='water_body', parent='center', region='center', depth=1, layer='core', accessible=False,
        authoring_mode='parametric', prototype_id='std', base=[0., 0.0, 0.], size=[9.5, 0.8, 18.],
        brief='Water volume', checks=['surface y=0.8'],
    )
    vessel = RecursiveNode(
        id='vessel_01', parent='center', region='center', depth=1, layer='core', accessible=True,
        authoring_mode='motion_code', prototype_id='mot', base=[0., 0.55, 4.], size=[1.4, 1.0, 3.0],
        brief='Floating craft (draft 0.25m into y=0.8 water)', checks=['floats'],
    )
    span = RecursiveNode(
        id='crossing_span', parent='center', region='center', depth=1, layer='core', accessible=True,
        authoring_mode='hero_code', prototype_id='hero', base=[0., 1.2, 0.], size=[14., 2.4, 3.0],
        grounded=False, brief='Bridge spanning west-center-east', checks=['spans'],
        volumes=[
            Volume(id='span/deck', kind='solid', role='structure', base=[0., 2.4, 0.], size=[14., 0.5, 3.0], grounded=False),
            Volume(id='span/arch', kind='void', role='portal', base=[0., 0.0, 0.], size=[6., 2.3, 3.2], grounded=False),
        ],
    )
    tree = RecursiveNode(
        id='tree_w', parent='west', region='west', depth=1, layer='secondary', accessible=True,
        authoring_mode='parametric', prototype_id='std', base=[-12., 0.9, 5.], size=[2., 5., 2.],
        brief='Tree rooted 0.3m into y=1.2 ground', checks=['rooted'],
    )
    wall = RecursiveNode(
        id='wall_w', parent='west', region='west', depth=1, layer='core', accessible=True,
        authoring_mode='parametric', prototype_id='std', base=[-13., 1.2, -5.], size=[1., 4., 6.],
        brief='Wall', checks=['solid'],
    )
    window = RecursiveNode(
        id='win_w', parent='west', region='west', depth=1, layer='secondary', accessible=True,
        authoring_mode='parametric', prototype_id='std', base=[-13., 2.2, -5.], size=[1.1, 1.4, 1.2],
        grounded=False, brief='Window embedded in wall', checks=['embedded'],
    )
    lamp = RecursiveNode(
        id='wall_lamp', parent='west', region='west', depth=1, layer='secondary', accessible=True,
        authoring_mode='parametric', prototype_id='std', base=[-12.45, 3.0, -3.2], size=[0.3, 0.5, 0.3],
        brief='Wall-mounted lamp attached to wall', checks=['attached'],
    )
    deck = RecursiveNode(
        id='raised_deck', parent='east', region='east', depth=1, layer='core', accessible=True,
        authoring_mode='parametric', prototype_id='std', base=[10., 1.2, 4.], size=[5., 0.4, 5.],
        brief='Raised terrace deck (top y=1.6)', checks=['flat'],
    )
    table = RecursiveNode(
        id='table_e', parent='east', region='east', depth=1, layer='secondary', accessible=True,
        authoring_mode='parametric', prototype_id='std', base=[10., 1.6, 4.], size=[1.2, 0.8, 1.2],
        brief='Table on raised deck', checks=['on deck'],
    )
    chair = RecursiveNode(
        id='chair_e', parent='east', region='east', depth=1, layer='secondary', accessible=True,
        authoring_mode='parametric', prototype_id='std', base=[10.5, 1.6, 4.], size=[0.5, 0.75, 0.5],
        brief='Chair partially tucked under table', checks=['tucked'],
    )
    plinth = RecursiveNode(
        id='plinth_e', parent='east', region='east', depth=1, layer='secondary', accessible=True,
        authoring_mode='parametric', prototype_id='std', base=[10., 1.2, -4.], size=[2., 1.0, 2.],
        brief='Separate plinth with clearance from deck', checks=['clear'],
    )
    step = RecursiveNode(
        id='step_e', parent='east', region='east', depth=1, layer='secondary', accessible=True,
        authoring_mode='parametric', prototype_id='std', base=[10., 1.2, 6.8], size=[2., 0.4, 0.6],
        brief='Step adjacent to deck (touching at z=6.5)', checks=['adjacent'],
    )

    relations = [
        SpatialRelation(subject='water_body', relation='passes_through', target='crossing_span'),
        SpatialRelation(subject='vessel_01', relation='floats_on', target='water_body', allowed_immersion_m=[0.1, 0.35]),
        SpatialRelation(subject='vessel_01', relation='passes_through', target='crossing_span'),
        SpatialRelation(subject='crossing_span', relation='crosses', target='center',
                        allowed_regions=['west', 'center', 'east'], boundary_contract=True),
        SpatialRelation(subject='tree_w', relation='embedded_in', target='terrain', allowed_immersion_m=[0.0, 0.6]),
        SpatialRelation(subject='win_w', relation='embedded_in', target='wall_w'),
        SpatialRelation(subject='wall_lamp', relation='attached_to', target='wall_w'),
        SpatialRelation(subject='table_e', relation='supported_by', target='raised_deck'),
        SpatialRelation(subject='chair_e', relation='supported_by', target='raised_deck'),
        SpatialRelation(subject='chair_e', relation='contained_in', target='table_e'),
        SpatialRelation(subject='step_e', relation='adjacent_to', target='raised_deck', tolerance_m=0.05),
        SpatialRelation(subject='plinth_e', relation='clearance_from', target='raised_deck', min_clearance_m=2.0),
    ]

    ir = WorldIR(
        style='architectural waterfront',
        terrain=terrain,
        prototypes=[p_std, p_hero, p_mot],
        nodes=[water, vessel, span, tree, wall, window, lamp, deck, table, chair, plinth, step],
        spatial_relations=relations,
    )
    assert ir.validate_tree(plan)
    assert ir_conflicts(ir, plan) == []

    # Verify cross-region boundary pairs are surfaced cleanly.
    pairs = boundary_region_pairs(ir)
    cross_id = next(r.id for r in relations if r.relation == 'crosses')
    assert {'regions': ['center', 'west'], 'relation_ids': [cross_id]} in pairs
    assert {'regions': ['center', 'east'], 'relation_ids': [cross_id]} in pairs

    # Negative checks: bad immersion, excessive embed depth, adjacency gap, clearance violation.
    sunk_vessel = vessel.model_copy(update={'base': [0., 0.1, 4.]})  # draft 0.7 > 0.35
    errs = ir_conflicts(ir.model_copy(update={'nodes': [water, sunk_vessel, span, tree, wall, window, lamp, deck, table, chair, plinth, step]}), plan)
    assert any(e['kind'] == 'invalid_immersion' for e in errs)

    deep_tree = tree.model_copy(update={'base': [-12., 0.1, 5.]})  # embed 1.1 > 0.6
    errs = ir_conflicts(ir.model_copy(update={'nodes': [water, vessel, span, deep_tree, wall, window, lamp, deck, table, chair, plinth, step]}), plan)
    assert any(e['kind'] == 'invalid_embed_depth' for e in errs)

    gapped_step = step.model_copy(update={'base': [10., 1.2, 7.5]})  # 0.7m gap > 0.05
    errs = ir_conflicts(ir.model_copy(update={'nodes': [water, vessel, span, tree, wall, window, lamp, deck, table, chair, plinth, gapped_step]}), plan)
    assert any(e['kind'] == 'adjacency_gap' for e in errs)

    close_plinth = plinth.model_copy(update={'base': [10., 1.2, 0.2]})  # ~0.3m < 2.0m
    errs = ir_conflicts(ir.model_copy(update={'nodes': [water, vessel, span, tree, wall, window, lamp, deck, table, chair, close_plinth, step]}), plan)
    assert any(e['kind'] == 'clearance_violation' for e in errs)

    files = save_ir_whitebox(tmp_path, ir, plan, cameras=[])
    review = read(files[1])
    assert 'L1_aabb' in review['verified'] and 'L2_obb' in review['verified']
    assert 'L3_spatial_relations' in review['verified']
    assert 'L4_mesh_bvh' in review['unverified']
    assert review['boundary_contracts']


def test_prototype_family_repetition_and_style_bible():
    p_a = Prototype(id='house_a', family_id='row_houses', authoring_mode='parametric', category='building',
                    brief='Type A', checks=['ok'],
                    parametric=ParametricStyle(archetype='pitched_building', primary_color='#9b4f3a', facade_detail='shutters'))
    p_b = Prototype(id='house_b', family_id='row_houses', authoring_mode='parametric', category='building',
                    brief='Type B', checks=['ok'],
                    parametric=ParametricStyle(archetype='flat_building', primary_color='#c2b280', facade_detail='balconies'))
    p_c = Prototype(id='house_c', family_id='row_houses', authoring_mode='parametric', category='building',
                    brief='Type C', checks=['ok'],
                    parametric=ParametricStyle(archetype='hip_building', primary_color='#566d7e', facade_detail='planters'))
    fam = PrototypeFamily(id='row_houses', category='building', brief='Row house family',
                          prototype_ids=['house_a', 'house_b', 'house_c'],
                          variation_rules={'roof_style': ['gable', 'stepped', 'hip'], 'colors': ['#9b4f3a', '#c2b280', '#566d7e']})

    # 4 copy-paste identical buildings -> repetition diagnostic flags them.
    clones = [
        RecursiveNode(id=f'h_{i}', parent='row', region='row', depth=1, layer='secondary', accessible=True,
                      authoring_mode='parametric', prototype_id='house_a',
                      base=[i * 5.0, 0., 0.], size=[4.5, 9.0, 6.0], brief='Clone', checks=['ok'])
        for i in range(4)
    ]
    ir_clone = WorldIR(style='historic row', prototype_families=[fam], prototypes=[p_a, p_b, p_c], nodes=clones)
    rep_bad = diagnose_repetition(ir_clone)
    assert rep_bad['passed'] is False
    assert rep_bad['repetition_score'] >= 0.95
    assert len(rep_bad['warnings']) == 1 and rep_bad['warnings'][0]['consecutive_count'] == 4

    # 4 varied buildings across A/B/C with distinct InstanceVariation -> passes cleanly.
    varied = [
        RecursiveNode(id='h_0', parent='row', region='row', depth=1, layer='secondary', accessible=True,
                      authoring_mode='parametric', prototype_id='house_a', base=[0., 0., 0.], size=[4.4, 9.2, 6.0],
                      variation=InstanceVariation(roof_style='gable', primary_color='#9b4f3a', window_bays=3, decor_tags=['planter'], seed=1),
                      brief='V0', checks=['ok']),
        RecursiveNode(id='h_1', parent='row', region='row', depth=1, layer='secondary', accessible=True,
                      authoring_mode='parametric', prototype_id='house_b', base=[5., 0., 0.], size=[5.2, 11.0, 6.2],
                      variation=InstanceVariation(roof_style='stepped', primary_color='#c2b280', window_bays=4, balcony=True, seed=2),
                      brief='V1', checks=['ok']),
        RecursiveNode(id='h_2', parent='row', region='row', depth=1, layer='secondary', accessible=True,
                      authoring_mode='parametric', prototype_id='house_c', base=[10.5, 0., 0.], size=[4.0, 8.2, 5.8],
                      variation=InstanceVariation(roof_style='hip', primary_color='#566d7e', window_bays=2, decor_tags=['sign'], seed=3),
                      brief='V2', checks=['ok']),
        RecursiveNode(id='h_3', parent='row', region='row', depth=1, layer='secondary', accessible=True,
                      authoring_mode='parametric', prototype_id='house_a', base=[15.2, 0., 0.], size=[5.0, 10.4, 6.1],
                      variation=InstanceVariation(roof_style='mansard', primary_color='#7a5c47', window_bays=3, interior_hint='warm_lit', seed=4),
                      brief='V3', checks=['ok']),
    ]
    v0 = StyleBible(
        architecture_language='weathered brick and plaster masonry',
        geometry_vocabulary=['pitched roofs', 'recessed window reveals', 'stone plinths'],
        material_palette=['red brick', 'lime plaster', 'cut limestone', 'dark timber'],
        color_palette=['#9b4f3a', '#c2b280', '#566d7e', '#d8cfc0'],
        lighting='low golden-hour directional sun with cool ambient fill',
        weather='clear crisp late afternoon',
        detail_density='high',
        age_and_weathering='moderate moss at waterline and subtle mortar wear',
        vegetation='trimmed courtyard trees and window-box shrubs',
        forbidden_features=['neon signage', 'modern glass curtain walls'],
    )
    with pytest.raises(ValidationError):
        v0.model_copy(update={'locked': True})
        StyleBible.model_validate({**v0.model_dump(), 'locked': True})
    v1 = v0.promote_to_v1('guidance/global/style_anchor.png', detail_density='high')
    assert v1.version == 'V1' and v1.locked is True and v1.anchor_ref == 'guidance/global/style_anchor.png'

    ir_varied = WorldIR(style='historic row', style_bible=v1, prototype_families=[fam], prototypes=[p_a, p_b, p_c], nodes=varied)
    rep_good = diagnose_repetition(ir_varied)
    assert rep_good['passed'] is True and rep_good['repetition_score'] < 0.5


def test_two_stage_hero_priority_and_rear_row_promotion():
    # Stage 1 (planning): rear_house has low spatial_position so starts parametric; landmark + mover start hero/motion.
    stage1 = rank_planning_heroes([
        PlanningCandidate(prototype_id='landmark', requirement_importance=0.95, instance_count=1, total_instances=15, spatial_position=0.95),
        PlanningCandidate(prototype_id='mover', requirement_importance=0.80, instance_count=2, total_instances=15, spatial_position=0.80, is_motion=True),
        PlanningCandidate(prototype_id='rear_house', requirement_importance=0.55, instance_count=10, total_instances=15, spatial_position=0.20),
        PlanningCandidate(prototype_id='lamp', requirement_importance=0.35, instance_count=2, total_instances=15, spatial_position=0.60),
    ], hero_threshold=0.55)
    assert 'landmark' in stage1['selected_ids']
    assert 'mover' in stage1['selected_ids']
    assert 'rear_house' not in stage1['selected_ids']

    # Stage 2 (post-coarse): inspection finds rear_house affects 10/15 instances, has low visual score & poor coverage!
    p_land = Prototype(id='landmark', authoring_mode='hero_code', category='landmark', brief='L', checks=['ok'])
    p_mot = Prototype(id='mover', authoring_mode='motion_code', category='vehicle', brief='M', checks=['ok'])
    p_rear = Prototype(id='rear_house', authoring_mode='parametric', category='building', brief='Rear', checks=['ok'])
    p_lamp = Prototype(id='lamp', authoring_mode='parametric', category='prop', brief='Lamp', checks=['ok'])
    ir = WorldIR(
        style='general',
        prototypes=[p_land, p_mot, p_rear, p_lamp],
        nodes=[
            RecursiveNode(id='n_l', parent='r1', region='r1', depth=1, layer='core', accessible=True,
                          authoring_mode='hero_code', prototype_id='landmark', base=[0., 0., 0.], size=[4., 4., 4.], brief='L', checks=['ok']),
            RecursiveNode(id='n_m', parent='r1', region='r1', depth=1, layer='core', accessible=True,
                          authoring_mode='motion_code', prototype_id='mover', base=[6., 0., 0.], size=[2., 1., 2.], brief='M', checks=['ok']),
            RecursiveNode(id='n_r', parent='r1', region='r1', depth=1, layer='secondary', accessible=True,
                          authoring_mode='parametric', prototype_id='rear_house', base=[-6., 0., -8.], size=[4., 8., 4.], brief='R', checks=['ok']),
            RecursiveNode(id='n_p', parent='r1', region='r1', depth=1, layer='secondary', accessible=True,
                          authoring_mode='parametric', prototype_id='lamp', base=[2., 0., 4.], size=[0.4, 3., 0.4], brief='P', checks=['ok']),
        ],
    )
    qm = QualityMap()
    qm.upsert(QualityEntry(target_id='landmark', requirement_importance=0.95, instance_coverage=0.07, multiview_visibility=0.95))
    qm.record_evidence('landmark', evidence_coverage=1.0, view_count=5, geometry=0.91, material=0.88, spatial=0.96)
    qm.upsert(QualityEntry(target_id='rear_house', requirement_importance=0.75, instance_coverage=0.67, multiview_visibility=0.45))
    qm.record_evidence('rear_house', evidence_coverage=0.52, view_count=2, geometry=0.48, material=0.45, spatial=0.80)
    qm.upsert(QualityEntry(target_id='lamp', requirement_importance=0.35, instance_coverage=0.13, multiview_visibility=0.85))
    qm.record_evidence('lamp', evidence_coverage=0.95, view_count=4, geometry=0.90, material=0.88, spatial=0.95)

    revised, report = rebalance_heroes(ir, qm, promote_threshold=0.45)
    assert report['promoted_ids'] == ['rear_house']
    # Verify rear_house outranks already-clear lamp by a wide margin.
    scores = {r['prototype_id']: r['priority_score'] for r in report['rankings']}
    assert scores['rear_house'] > scores['lamp'] + 0.20
    assert revised.prototype_map()['rear_house'].authoring_mode == 'hero_code'
    assert revised.prototype_map()['mover'].authoring_mode == 'motion_code'
    assert next(n for n in revised.nodes if n.id == 'n_r').authoring_mode == 'hero_code'


def test_quality_map_unverified_and_four_stop_reasons():
    # Unverified cannot hold a numeric score (never confused with 0.0).
    with pytest.raises(ValidationError):
        DimensionState(status='unverified', score=0.0)
    with pytest.raises(ValidationError):
        StopDecision(should_stop=True, reason='converged', accepted=True, unresolved_issues=[])

    # 1. evidence_exhausted: low-coverage object triggers zero-token capture first, then stops honestly.
    qm_ev = QualityMap(max_capture_attempts=2, min_coverage=0.5)
    qm_ev.upsert(QualityEntry(target_id='rear_row', requirement_importance=0.8, instance_coverage=0.5))
    qm_ev.record_evidence('rear_row', evidence_coverage=0.30, view_count=1, geometry=0.4, material=0.4, spatial=0.8)
    assert qm_ev.entries['rear_row'].geometry.status == 'unverified'
    assert qm_ev.entries['rear_row'].overall_score() is None
    act1 = qm_ev.next_action()
    assert act1 is not None and act1.kind == 'capture_more_views' and act1.target_id == 'rear_row'
    qm_ev.record_capture_attempt('rear_row', new_coverage=0.35, view_count=2)
    qm_ev.record_capture_attempt('rear_row', new_coverage=0.40, view_count=3)
    stop_ev = qm_ev.evaluate_stop()
    assert stop_ev.should_stop is True and stop_ev.reason == 'evidence_exhausted'
    assert stop_ev.accepted is False and len(stop_ev.unresolved_issues) == 1

    # 2. repair_exhausted: repeated failed repairs stop honestly without marking accepted.
    qm_rep = QualityMap(max_failed_repairs=2, target_score=0.85)
    qm_rep.upsert(QualityEntry(target_id='bridge', requirement_importance=0.9, instance_coverage=0.2))
    qm_rep.record_evidence('bridge', evidence_coverage=0.9, view_count=4, geometry=0.60, material=0.65, spatial=0.90, issues=['rough arch'])
    assert qm_rep.next_action().kind == 'refine'
    qm_rep.record_repair_outcome('bridge', accepted=False, gain=0.0, remaining_issues=['rough arch'])
    qm_rep.record_repair_outcome('bridge', accepted=False, gain=0.0, remaining_issues=['rough arch'])
    stop_rep = qm_rep.evaluate_stop()
    assert stop_rep.should_stop is True and stop_rep.reason == 'repair_exhausted'
    assert stop_rep.accepted is False and stop_rep.unresolved_issues[0]['target_id'] == 'bridge'

    # 3. converged: 2 consecutive tiny accepted gains below min_gain_delta stop honestly with unresolved issues kept.
    qm_conv = QualityMap(target_score=0.85, min_gain_delta=0.01)
    qm_conv.upsert(QualityEntry(target_id='facade', requirement_importance=0.8, instance_coverage=0.4))
    qm_conv.record_evidence('facade', evidence_coverage=0.9, view_count=4, geometry=0.78, material=0.78, spatial=0.82)
    qm_conv.record_repair_outcome('facade', accepted=True, gain=0.005, geometry=0.785, material=0.785, spatial=0.82)
    assert qm_conv.evaluate_stop().should_stop is False
    qm_conv.record_repair_outcome('facade', accepted=True, gain=0.004, geometry=0.79, material=0.79, spatial=0.82)
    stop_conv = qm_conv.evaluate_stop()
    assert stop_conv.should_stop is True and stop_conv.reason == 'converged'
    assert stop_conv.accepted is False and len(stop_conv.unresolved_issues) == 1

    # 4. target_reached: verified & above target with zero unresolved issues.
    qm_ok = QualityMap(target_score=0.85)
    qm_ok.upsert(QualityEntry(target_id='facade', requirement_importance=0.8, instance_coverage=0.4))
    qm_ok.record_evidence('facade', evidence_coverage=0.95, view_count=4, geometry=0.90, material=0.88, spatial=0.92, issues=[])
    stop_ok = qm_ok.evaluate_stop()
    assert stop_ok.should_stop is True and stop_ok.reason == 'target_reached'
    assert stop_ok.accepted is True and stop_ok.unresolved_issues == []
