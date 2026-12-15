"""Unit tests for CoWorld V5 M1: engine-agnostic IR, Solid/Void whitebox, adaptive recursion and general comparison."""
import pytest

from coworld.case_import import load_case
from coworld.prompt_comparison import comparison_report
from coworld.scene_records import ScenePlan, artifact
from coworld.workspace import Failure, canonical, digest, read, write
from coworld.world.ir import (
    ParametricStyle,
    Prototype,
    RecursiveNode,
    TerrainProfile,
    Volume,
    WorldIR,
    choose_backend,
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


def test_backend_routing_respects_protocol_explicit_and_intent():
    locked = choose_backend('Photorealistic Blender Cycles .blend with snow spray', protocol_language='scene_threejs')
    assert locked.backend == 'threejs' and locked.source == 'protocol'

    override = choose_backend('A cozy village street', explicit='blender')
    assert override.backend == 'blender' and override.source == 'explicit'

    auto_blender = choose_backend(
        'Recreate the snowboarder with rigged character, powder spray simulation, and deliver an editable .blend + 1080p mp4.'
    )
    assert auto_blender.backend == 'blender' and auto_blender.source == 'intent_route'
    assert auto_blender.matched_cues

    auto_three = choose_backend('An interactive courtyard market with stone stalls, lanterns, and warm sunset lighting.')
    assert auto_three.backend == 'threejs' and auto_three.source == 'intent_route'


def test_solid_void_whitebox_indoor_doorway_and_portal(tmp_path):
    # 1. Indoor room with doorway void and interior walkway void.
    plan = _plan([
        dict(id='living_room', zone='LivingRoom', center=[0., 2., 0.], extents=[10., 4., 10.],
             editable_paths=[], shared_resources=[], neighbors=[]),
    ])
    p_wall = Prototype(id='room_shell', authoring_mode='parametric', category='interior',
                       brief='Room walls with doorway', checks=['clear door'],
                       parametric=ParametricStyle(archetype='wall_segment', material_family='plaster'))
    p_sofa = Prototype(id='sofa_hero', authoring_mode='hero_code', category='furniture',
                       brief='Sofa', checks=['cushions'], priority=80)
    shell = RecursiveNode(
        id='walls', parent='living_room', region='living_room', depth=1,
        layer='core', accessible=True, interior=True, authoring_mode='parametric', prototype_id='room_shell',
        base=[0., 0., 0.], size=[8., 3., 8.], yaw=0., brief='Walls with south doorway', checks=['door opening'],
        volumes=[
            Volume(id='walls/north', kind='solid', role='structure', base=[0., 0., -3.8], size=[8., 3., 0.3], yaw=0.),
            Volume(id='walls/doorway', kind='void', role='doorway', base=[0., 0., 3.8], size=[1.4, 2.2, 0.8], yaw=0.),
        ],
    )
    sofa = RecursiveNode(
        id='sofa', parent='living_room', region='living_room', depth=1,
        layer='core', accessible=True, interior=True, authoring_mode='hero_code', prototype_id='sofa_hero',
        base=[0., 0., -1.5], size=[2.4, 0.9, 1.0], yaw=0., brief='Sofa facing doorway', checks=['backrest'],
    )
    ir = WorldIR(style='warm minimalist interior', interior=True, prototypes=[p_wall, p_sofa], nodes=[shell, sofa])
    cams = [dict(name='InteriorView', points=[[0., 1.6, 2.5], [1.5, 1.6, 2.0]])]
    assert ir_conflicts(ir, plan, cameras=cams) == []

    # Move sofa into the doorway void -> void_intrusion; move into camera -> camera_collision.
    blocked_sofa = sofa.model_copy(update={'base': [0., 0., 3.6]})
    errs = ir_conflicts(ir.model_copy(update={'nodes': [shell, blocked_sofa]}), plan, cameras=cams)
    assert any(e['kind'] == 'void_intrusion' and e['role'] == 'doorway' for e in errs)

    clip_sofa = sofa.model_copy(update={'base': [0., 0., 2.4], 'size': [2.4, 2.0, 1.0]})
    errs_cam = ir_conflicts(ir.model_copy(update={'nodes': [shell, clip_sofa]}), plan, cameras=cams)
    assert any(e['kind'] == 'camera_collision' and e['camera'] == 'InteriorView' for e in errs_cam)

    # 2. Portal structure (piers + elevated deck + vaulted void) crossed cleanly by a moving object.
    p_portal = Prototype(id='portal_hero', authoring_mode='hero_code', category='landmark',
                         brief='Vaulted span', checks=['vault'], priority=90)
    p_mover = Prototype(id='mover_proto', authoring_mode='motion_code', category='vehicle',
                        brief='Moving craft', checks=['smooth pass'], priority=95)
    portal = RecursiveNode(
        id='span', parent='living_room', region='living_room', depth=1,
        layer='core', accessible=True, authoring_mode='hero_code', prototype_id='portal_hero',
        base=[0., 0., 0.], size=[8., 3.5, 3.], yaw=0., brief='Vaulted span', checks=['clear vault'],
        volumes=[
            Volume(id='span/pier_l', kind='solid', role='structure', base=[-3.2, 0., 0.], size=[1.4, 3.0, 2.4], yaw=0.),
            Volume(id='span/pier_r', kind='solid', role='structure', base=[3.2, 0., 0.], size=[1.4, 3.0, 2.4], yaw=0.),
            Volume(id='span/deck', kind='solid', role='structure', base=[0., 2.6, 0.], size=[8.0, 0.6, 2.4], yaw=0., grounded=False),
            Volume(id='span/vault', kind='void', role='portal', base=[0., 0., 0.], size=[4.4, 2.5, 2.8], yaw=0.),
        ],
    )
    mover = RecursiveNode(
        id='craft', parent='living_room', region='living_room', depth=1,
        layer='core', accessible=True, authoring_mode='motion_code', prototype_id='mover_proto',
        base=[0., 0., 3.0], size=[1.4, 1.2, 2.4], yaw=0., brief='Moving craft', checks=['clearance'],
        volumes=[
            Volume(id='craft/hull', kind='solid', role='structure', base=[0., 0., 3.0], size=[1.4, 1.2, 2.4], yaw=0.),
            Volume(id='craft/corridor', kind='void', role='motion_corridor', base=[0., 0., 0.], size=[1.8, 2.0, 9.0], yaw=0.),
        ],
    )
    ir2 = WorldIR(style='stone architecture', prototypes=[p_portal, p_mover], nodes=[portal, mover])
    assert ir_conflicts(ir2, plan) == []
    files = save_ir_whitebox(tmp_path, ir2, plan, cameras=cams)
    assert files[0].read_text().count('\no ') == 6  # 4 solids + 2 voids
    review = read(files[1])
    assert 'void_clearance' in review['verified'] and 'camera_clearance' in review['verified']
    assert len(review['solids']) == 4 and len(review['voids']) == 2


def test_terrain_profile_elevation_and_support():
    plan = _plan([
        dict(id='low', zone='Low', center=[-6., 2., 0.], extents=[10., 8., 10.],
             editable_paths=[], shared_resources=[], neighbors=['high']),
        dict(id='high', zone='High', center=[6., 2., 0.], extents=[10., 8., 10.],
             editable_paths=[], shared_resources=[], neighbors=['low']),
    ])
    terrain = TerrainProfile(kind='zone_levels', base_y=0.0, zone_levels={'low': 0.0, 'high': 1.2})
    proto = Prototype(id='house_p', authoring_mode='parametric', category='building',
                      brief='House', checks=['grounded'])
    bad = RecursiveNode(
        id='h_high', parent='high', region='high', depth=1, layer='core', accessible=True,
        authoring_mode='parametric', prototype_id='house_p',
        base=[6., 0.0, 0.], size=[4., 6., 4.], yaw=0., brief='Misaligned house', checks=['contact'],
    )
    low_n = RecursiveNode(
        id='h_low', parent='low', region='low', depth=1, layer='secondary', accessible=True,
        authoring_mode='parametric', prototype_id='house_p',
        base=[-6., 0.0, 0.], size=[4., 6., 4.], yaw=0., brief='Low house', checks=['contact'],
    )
    ir = WorldIR(style='terrace', terrain=terrain, prototypes=[proto], nodes=[bad, low_n])
    errs = ir_conflicts(ir, plan)
    assert len(errs) == 1 and errs[0]['kind'] == 'unsupported_base' and errs[0]['expected_y'] == 1.2

    fixed = bad.model_copy(update={'base': [6., 1.2, 0.]})
    assert ir_conflicts(ir.model_copy(update={'nodes': [fixed, low_n]}), plan) == []

    slope = TerrainProfile(kind='slope', base_y=1.0, slope_x=0.25, slope_z=-0.1)
    assert slope.elevation(4.0, 10.0) == pytest.approx(1.0)
    terrace = TerrainProfile(kind='terrace', base_y=0.0, step_height=1.5, step_run=5.0, step_axis='z')
    assert terrace.elevation(0.0, 11.0) == pytest.approx(3.0)


def test_recursive_plan_retry_budget_stop_and_hero_quota(tmp_path):
    plan = _plan([
        dict(id='plaza', zone='Plaza', center=[-8., 4., 0.], extents=[14., 12., 14.],
             editable_paths=[], shared_resources=[], neighbors=['lane']),
        dict(id='lane', zone='Lane', center=[8., 4., 0.], extents=[14., 12., 14.],
             editable_paths=[], shared_resources=[], neighbors=['plaza']),
    ])
    initial = WorldIR(
        style='stone courtyard',
        prototypes=[],
        nodes=[
            RecursiveNode(
                id='plaza_grp', parent='plaza', region='plaza', depth=1, layer='core', accessible=True,
                authoring_mode='group', base=[-8., 0., 0.], size=[12., 10., 12.], yaw=0.,
                needs_subdivision=True, brief='Main plaza', checks=['open center'],
            ),
            RecursiveNode(
                id='lane_grp', parent='lane', region='lane', depth=1, layer='secondary', accessible=True,
                authoring_mode='group', base=[8., 0., 0.], size=[12., 10., 12.], yaw=0.,
                needs_subdivision=True, brief='Back lane', checks=['complete facades'],
            ),
        ],
    )

    budget_left = [15]  # Enough to expand plaza_grp (drops to 14 -> > 12), then drops to 12 so lane_grp stops!
    calls = []

    def fake_call(name, stage, context, images, schema, validate):
        calls.append(name)
        assert stage == 'world_subdivide'
        p_hero1 = Prototype(id='fountain_hero', authoring_mode='hero_code', category='landmark',
                            brief='Fountain', checks=['basin'], priority=90)
        p_hero2 = Prototype(id='stall_hero', authoring_mode='hero_code', category='prop',
                            brief='Market stall', checks=['canopy'], priority=40)
        p_motion = Prototype(id='cart_motion', authoring_mode='motion_code', category='vehicle',
                             brief='Rolling cart', checks=['wheels'], priority=80)
        # First draft intentionally puts child outside parent to verify local validation retry.
        bad = Subdivision(
            prototypes=[p_hero1],
            children=[RecursiveNode(
                id='fountain', parent='plaza_grp', region='plaza', depth=2, layer='core', accessible=True,
                authoring_mode='hero_code', prototype_id='fountain_hero',
                base=[-14., 0., 0.], size=[3., 2., 3.], yaw=0., brief='Out of parent', checks=['basin'],
            )],
            rationale='bad placement',
        )
        with pytest.raises(Failure, match='outside_parent'):
            validate(bad)

        good = Subdivision(
            prototypes=[p_hero1, p_hero2, p_motion],
            children=[
                RecursiveNode(
                    id='fountain', parent='plaza_grp', region='plaza', depth=2, layer='core', accessible=True,
                    authoring_mode='hero_code', prototype_id='fountain_hero',
                    base=[-8., 0., -3.], size=[3., 2., 3.], yaw=0., brief='Center fountain', checks=['basin'],
                ),
                RecursiveNode(
                    id='stall', parent='plaza_grp', region='plaza', depth=2, layer='core', accessible=True,
                    authoring_mode='hero_code', prototype_id='stall_hero',
                    base=[-5., 0., 3.], size=[3., 2.6, 2.], yaw=0., brief='Corner stall', checks=['canopy'],
                ),
                RecursiveNode(
                    id='cart', parent='plaza_grp', region='plaza', depth=2, layer='core', accessible=True,
                    authoring_mode='motion_code', prototype_id='cart_motion',
                    base=[-11., 0., 3.], size=[1.6, 1.4, 2.4], yaw=0., brief='Moving cart', checks=['motion'],
                ),
            ],
            rationale='Valid plaza decomposition',
        )
        budget_left[0] = 12  # Trigger budget guard before lane_grp expands.
        return good, validate(good)

    ir, audit, files = plan_recursively(
        tmp_path, plan, dict(prompt='A courtyard market', must_have=[]), initial, fake_call,
        max_depth=3, max_heroes=2, remaining_calls=lambda: budget_left[0], min_reserve=12,
        track_only=False, cameras=[],
    )
    assert calls == ['subdivide-d1-plaza_grp']
    assert len(audit['expanded']) == 1
    assert audit['stopped'] == [dict(node='lane_grp', depth=1, reason='budget_reserve(12)')]
    # max_heroes=2 keeps cart_motion (motion first) + fountain_hero (priority 90), demoting stall_hero (priority 40).
    assert audit['demoted_heroes'] == ['stall_hero']
    by_proto = ir.prototype_map()
    assert by_proto['cart_motion'].authoring_mode == 'motion_code'
    assert by_proto['fountain_hero'].authoring_mode == 'hero_code'
    assert by_proto['stall_hero'].authoring_mode == 'parametric'
    # lane_grp was collapsed cleanly to a valid parametric leaf so the full IR is buildable.
    lane_node = next(n for n in ir.nodes if n.id == 'lane_grp')
    assert lane_node.authoring_mode == 'parametric' and not lane_node.needs_subdivision
    assert all(p.is_file() for p in files)


def test_general_comparison_report_accepts_non_canal_case(tmp_path):
    case = load_case('scn_med_medieval_market')
    protocol = {
        'status': 'frozen',
        'scope': 'preliminary',
        'groups': 1,
        'case': {
            'id': case['case_id'],
            'content_sha256': case['content_sha256'],
            'must_have_count': len(case['must_have']),
        },
        'sides': {
            'native': {'commit': 'a' * 40},
            'coworld': {'commit': 'b' * 40},
        },
        'required_temporal_evidence': ['general_motion'],
    }
    receipt = tmp_path / 'receipt.json'
    write(receipt, {'ok': True})
    ref = artifact(tmp_path, receipt).model_dump()
    rows = []
    for side, sc in [('native', '0.7200'), ('coworld', '0.8100')]:
        sp = tmp_path / f'{side}-score.json'
        write(sp, {
            'overall': float(sc),
            'raw': f'{{"caps":{{"overall":{sc}}}}}',
            'acceptance_results': {f'must{i}': True for i in range(1, len(case['must_have']) + 1)},
        })
        rows.append({
            'group': 1, 'side': side, 'protocol_sha256': digest(canonical(protocol)),
            'harness_commit': protocol['sides'][side]['commit'], 'status': 'delivered',
            'scene': ref, 'judgment': artifact(tmp_path, sp).model_dump(),
            'gate_report': ref, 'model_log': ref, 'model_calls': 10,
            'reference_model_uses': {}, 'elapsed_s': 12.0, 'usd': None,
            'cost_receipt': None, 'fault_records': [],
            'temporal_evidence': {'general_motion': [ref]},
        })
    write(tmp_path / 'submissions.json', rows)
    report = comparison_report(tmp_path, protocol)
    assert report['status'] == 'complete'
    assert report['coworld_passed'] is None  # Preliminary 1-pair pilots do not declare formal pass.
    assert report['groups'][0]['outcome'] == 'coworld'
    assert report['groups'][0]['delta'] == '0.0900'
    assert len(report['groups'][0]['coworld']['must_have']) == len(case['must_have'])
