"""CoWorld V5.3.1 Wave 3 acceptance tests (diagnosis, joint transactions, Tier-2 extensions, cross-genre observatory).

Covers every Wave 3 checklist item from CoWorld/docs/CoWorld-V5.3.1.md Section 11.3 & 11.4:
1. Counterfactual diagnosis: entry threshold gate, early stopping on decisive evidence,
   non-mutation of committed baseline, and hard non-promotion ban (`diagnostic_promotion_forbidden`).
2. Multi-object joint transactions: read-only neighbor protection, all-or-nothing rollback on
   single-member out-of-scope write or joint verification failure, atomic multi-member commit.
3. Tier-2 extension switches (`Q3_WM0`, `W0-W7`, `H1-H8`), honest `capability_missing` when
   WM0 FLUX.1-dev is absent, and strict rejection when mixing Tier-2 runs into Tier-1 main table.
4. Cross-genre generalization in real local Blender: Mountain Observatory on sloped terrain
   (zero canal/bridge/boat/water priors!).
"""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from coworld.cli import parser as cli_parser
from coworld.optimization import (
    BlindABVerdict,
    CounterfactualDiagnoser,
    DiagnosisTrigger,
    InterventionSpec,
    JointMemberTask,
    JointTransactionCoordinator,
    JointTransactionSpec,
    guard_forbid_diagnostic_promotion,
)
from coworld.scene_records import Acceptance, Region, ScenePlan
from coworld.v5 import (
    H_ABLATION_TARGET,
    W_STAGE_MATRIX,
    V5Config,
    V5Drivers,
    audit_paired_q_runs,
    resolve_extension_config,
    run_v5,
)
from coworld.workspace import Failure, read, write
from coworld.world.ir import ParametricStyle, Prototype, RecursiveNode, TerrainProfile, WorldIR
from coworld.world.lookdev import ColorManagementSpec, LightSpec, LookdevSnapshot, SkySpec
from coworld.world.style import StyleBible


# ---------------------------------------------------------------------------
# 1. Counterfactual Diagnosis Gate, Early Stop & Non-Promotion Ban
# ---------------------------------------------------------------------------

def test_counterfactual_diagnosis_gate_early_stop_and_non_promotion(tmp_path):
    ws = tmp_path / 'committed_ws'
    (ws / 'assets').mkdir(parents=True)
    (ws / 'assets/surface.py').write_text('ROUGHNESS = 0.85\n', encoding='utf-8')

    # 1a. Disabled by default -> gate refuses.
    diag_off = CounterfactualDiagnoser(run_dir=tmp_path / 'run_off', enabled=False)
    trig_global = DiagnosisTrigger(
        diagnosis_id='diag-01',
        observation_gap='Missing specular highlight across multiple views',
        affected_views=['overview_main', 'trail_approach'],
        is_global_or_cross_view=True,
    )
    r_off = diag_off.run_diagnosis(
        trigger=trig_global,
        world_revision='r010',
        committed_ws=ws,
        interventions=[],
        evaluate_intervention_fn=lambda *_: (0.1, 0.5, 'supported', ''),
    )
    assert not r_off.gate_passed and 'disabled' in r_off.gate_reason

    # 1b. Enabled, but trivial single-view issue with 0 prior repair failures -> gate refuses!
    diag_on = CounterfactualDiagnoser(run_dir=tmp_path / 'run_on', enabled=True)
    r_unmet = diag_on.run_diagnosis(
        trigger=DiagnosisTrigger(
            diagnosis_id='diag-trivial',
            observation_gap='Minor local roughness tweak',
            affected_views=['closeup_01'],
            is_global_or_cross_view=False,
            prior_local_repair_failures=0,
        ),
        world_revision='r010',
        committed_ws=ws,
        interventions=[],
        evaluate_intervention_fn=lambda *_: (0.1, 0.2, 'ambiguous', ''),
    )
    assert not r_unmet.gate_passed and 'threshold_unmet' in r_unmet.gate_reason

    # 1c. Missing evidence -> gate refuses (must capture first!).
    r_missing = diag_on.run_diagnosis(
        trigger=DiagnosisTrigger(
            diagnosis_id='diag-missing-ev',
            observation_gap='Rear facade unseen',
            affected_views=['rear'],
            is_global_or_cross_view=True,
            evidence_missing=True,
        ),
        world_revision='r010',
        committed_ws=ws,
        interventions=[],
        evaluate_intervention_fn=lambda *_: (0.0, 0.0, 'ambiguous', ''),
    )
    assert not r_missing.gate_passed and 'evidence_missing' in r_missing.gate_reason

    # 1d. Coupled-pair intervention without physical justification rejected at schema level.
    with pytest.raises(ValueError, match='physical justification'):
        InterventionSpec(
            intervention_id='int-pair',
            hypothesis='Couple roughness and sun angle',
            variables=['roughness', 'sun_elevation'],
            frozen_controls=['geometry', 'camera'],
            expected_observation='Highlight band widens',
        )

    # 1e. Valid cross-view bottleneck -> runs sequentially, stops immediately on decisive hypothesis,
    # NEVER modifies committed_ws, and forbids diagnostic promotion!
    specs = [
        InterventionSpec(
            intervention_id='int-roughness',
            hypothesis='Surface roughness too high',
            variables=['roughness'],
            frozen_controls=['sun_angle', 'camera', 'geometry'],
            expected_observation='Specular band contrast increases by > 0.2',
        ),
        InterventionSpec(
            intervention_id='int-sun',
            hypothesis='Sun azimuth blocked',
            variables=['sun_azimuth'],
            frozen_controls=['roughness', 'camera', 'geometry'],
            expected_observation='Shadow moves off surface',
        ),
    ]
    executed_ids: list[str] = []

    def eval_iv(diag_copy: Path, spec: InterventionSpec):
        executed_ids.append(spec.intervention_id)
        # Mutate disposable diagnostic copy only!
        (diag_copy / 'assets/surface.py').write_text('ROUGHNESS = 0.05\n', encoding='utf-8')
        return 0.12, 0.48, 'supported', ''

    rec = diag_on.run_diagnosis(
        trigger=trig_global,
        world_revision='r010',
        committed_ws=ws,
        interventions=specs,
        evaluate_intervention_fn=eval_iv,
    )
    assert rec.gate_passed is True
    assert executed_ids == ['int-roughness']  # Stopped immediately after decisive support!
    assert rec.stopped_early is True
    assert rec.winning_hypothesis == 'Surface roughness too high'
    assert rec.recommended_formal_variables == ['roughness']
    assert (ws / 'assets/surface.py').read_text() == 'ROUGHNESS = 0.85\n'  # Committed baseline untouched!
    assert all(e.scene_type == 'diagnostic' and not e.can_certify_pass() for e in rec.diagnostic_evidence)

    # Non-promotion guard MUST block promoting diagnostic record or trial!
    with pytest.raises(Failure) as e_prom:
        guard_forbid_diagnostic_promotion(rec)
    assert e_prom.value.code == 'diagnostic_promotion_forbidden'
    with pytest.raises(Failure) as e_prom2:
        guard_forbid_diagnostic_promotion(rec.trials[0])
    assert e_prom2.value.code == 'diagnostic_promotion_forbidden'


# ---------------------------------------------------------------------------
# 2. Multi-Object Joint Transactions & All-or-Nothing Rollback
# ---------------------------------------------------------------------------

def test_joint_transaction_readonly_protection_all_or_nothing_rollback_and_commit(tmp_path):
    ws = tmp_path / 'committed'
    (ws / 'assets').mkdir(parents=True)
    (ws / 'assets/dome.py').write_text('DOME = 1\n', encoding='utf-8')
    (ws / 'assets/terrace.py').write_text('TERRACE = 1\n', encoding='utf-8')
    (ws / 'assets/ridge_pine.py').write_text('PINE = 1\n', encoding='utf-8')
    rev_store = tmp_path / 'rev.json'
    write(rev_store, {'revision': 'rev_0', 'dependencies': {'lookdev': 'ld1'}})

    # Read-only neighbor overlap rejected by schema!
    with pytest.raises(ValueError, match='read-only'):
        JointTransactionSpec(
            tx_id='j-bad',
            parent_owner='summit_zone',
            members=[
                JointMemberTask(member_id='dome', allowed_paths=['assets/dome.py'], objective='adjust dome'),
                JointMemberTask(member_id='terrace', allowed_paths=['assets/terrace.py'], objective='adjust terrace'),
            ],
            read_only_neighbors=['dome'],
            regression_views=['overview_main'],
        )

    spec = JointTransactionSpec(
        tx_id='j-skyline-01',
        parent_owner='summit_zone',
        members=[
            JointMemberTask(member_id='dome', allowed_paths=['assets/dome.py'], objective='raise dome plinth'),
            JointMemberTask(member_id='terrace', allowed_paths=['assets/terrace.py'], objective='align terrace curb'),
        ],
        read_only_neighbors=['ridge_pine'],
        read_only_paths=['assets/ridge_pine.py'],
        regression_views=['overview_main', 'trail_approach'],
        read_versions={'lookdev': 'ld1'},
    )

    # 2a. Disabled by default -> returns disabled without mutating anything.
    coord_off = JointTransactionCoordinator(run_dir=tmp_path / 'joff', enabled=False)
    res_off = coord_off.execute_joint(
        spec=spec,
        committed_ws=ws,
        revision_store=rev_store,
        member_executors={},
        joint_verifier=lambda _: (True, {}, 'ok'),
    )
    assert res_off.status == 'disabled'

    # 2b. Single-member violation (member 2 writes into read-only neighbor) -> ENTIRE joint tx rolls back!
    coord_on = JointTransactionCoordinator(run_dir=tmp_path / 'jon', enabled=True)
    res_bad = coord_on.execute_joint(
        spec=spec,
        committed_ws=ws,
        revision_store=rev_store,
        member_executors={
            'dome': lambda c: (c / 'assets/dome.py').write_text('DOME = 2\n', encoding='utf-8'),
            'terrace': lambda c: (
                (c / 'assets/terrace.py').write_text('TERRACE = 2\n', encoding='utf-8'),
                (c / 'assets/ridge_pine.py').write_text('PINE = 999\n', encoding='utf-8'),
            ),
        },
        joint_verifier=lambda _: (True, {'local': True}, 'ok'),
    )
    assert res_bad.status == 'rolled_back' and res_bad.failed_member == 'terrace'
    # Zero partial commit: dome MUST remain DOME = 1 and pine MUST remain PINE = 1!
    assert (ws / 'assets/dome.py').read_text() == 'DOME = 1\n'
    assert (ws / 'assets/terrace.py').read_text() == 'TERRACE = 1\n'
    assert (ws / 'assets/ridge_pine.py').read_text() == 'PINE = 1\n'

    # 2c. Valid joint edit passing joint verification commits BOTH members atomically!
    spec_ok = spec.model_copy(update={'tx_id': 'j-skyline-02'})
    res_ok = coord_on.execute_joint(
        spec=spec_ok,
        committed_ws=ws,
        revision_store=rev_store,
        member_executors={
            'dome': lambda c: (c / 'assets/dome.py').write_text('DOME = 2\n', encoding='utf-8'),
            'terrace': lambda c: (c / 'assets/terrace.py').write_text('TERRACE = 2\n', encoding='utf-8'),
        },
        joint_verifier=lambda _: (True, {'local': True, 'regional': True, 'global': True, 'motion': True}, 'ok'),
    )
    assert res_ok.status == 'committed' and res_ok.new_revision != 'rev_0'
    assert (ws / 'assets/dome.py').read_text() == 'DOME = 2\n'
    assert (ws / 'assets/terrace.py').read_text() == 'TERRACE = 2\n'
    assert (ws / 'assets/ridge_pine.py').read_text() == 'PINE = 1\n'


# ---------------------------------------------------------------------------
# 3. Tier-2 Extension Switches (Q3_WM0, W0-W7, H1-H8) & Tier-1 Table Isolation
# ---------------------------------------------------------------------------

def test_tier2_extensions_wm0_w_h_switches_and_main_table_isolation(tmp_path):
    # CLI accepts Wave 3 flags cleanly.
    args = cli_parser().parse_args([
        'generate', '--v5', '--ablation', 'Q3', '--extension', 'Q3_WM0',
        '--enable-diagnosis', '--enable-joint-tx', '--flux-mock', '--run', 'r_ext', '--prompt', 'test',
    ])
    assert args.extension == 'Q3_WM0' and args.enable_diagnosis and args.enable_joint_tx and args.flux_mock

    # Verify all 8 W0-W7 stage combinations (WM0 always off, tier2_extension bucket).
    for w_name, (e1, e2, e3) in W_STAGE_MATRIX.items():
        cfg = resolve_extension_config(arm='Q3', extension_profile=w_name)
        assert cfg.tier_bucket == 'tier2_extension'
        assert (cfg.wm0, cfg.wm1, cfg.wm2, cfg.wm3) == (False, e1, e2, e3)

    # Verify all 8 H1-H8 single-mechanism ablations disable ONLY their exact target switch.
    for h_name, (field_name, config_path) in H_ABLATION_TARGET.items():
        cfg = resolve_extension_config(arm='Q3', extension_profile=h_name)
        assert cfg.tier_bucket == 'tier2_extension'
        assert cfg.disabled_config_path == config_path
        sw = cfg.switches.model_dump(exclude={'schema_version'})
        assert sw[field_name] is False
        assert all(v is True for k, v in sw.items() if k != field_name)

    # Q3_WM0 without FLUX weights or flux_mock fails honestly with capability_missing (never faked by code!).
    plan = ScenePlan(
        intent_sha256='0' * 64,
        regions=[
            Region(
                id='ridge',
                zone='summit',
                center=[0.0, 0.0, 0.0],
                extents=[30.0, 20.0, 30.0],
                editable_paths=['src/ridge.py'],
                neighbors=[],
                shared_resources=[],
            )
        ],
        spatial_relations=[],
        capabilities=['cycles_render'],
        edit_granularity='prototype',
        assumptions=[],
        acceptance=[
            Acceptance(id='a1', text='builds', intent_ids=['i1'], method='native_reopen', hard=True, phase='both')
        ],
    )
    cfg_missing_wm0 = V5Config(
        arm='Q3',
        extension_profile='Q3_WM0',
        qwen_mock=True,
        flux_weights=str(tmp_path / 'nonexistent_flux'),
        flux_python=str(tmp_path / 'nonexistent_py'),
        flux_mock=False,
    )
    with pytest.raises(Failure) as e_cap:
        run_v5(tmp_path / 'wm0_missing', 'alpine ridge observatory', cfg_missing_wm0, V5Drivers(plan_fn=lambda *_: None))
    assert e_cap.value.code == 'capability_missing'

    # Tier-2 extension run MUST be rejected if someone tries to mix it into the Tier-1 Q0-Q3 main table!
    fake_t2 = tmp_path / 'fake_t2'
    write(fake_t2 / 'v5-state.json', {'refinement_outcomes': []})
    write(
        fake_t2 / 'experiment-report.json',
        {
            'tier_bucket': 'tier2_extension',
            'paired_q': {'s3_baseline_hash': 'h1', 'limits_hash': 'l1'},
            'reference_router': {},
            'metrics': {'tokens_overall': {}},
        },
    )
    audit = audit_paired_q_runs({'Q3': fake_t2})
    assert audit.valid_for_formal_comparison is False
    assert any('tier2_extension_mixed_into_main_table' in v for v in audit.violations)


# ---------------------------------------------------------------------------
# 4. Cross-Genre Generalization in Real Local Blender: Mountain Observatory
# ---------------------------------------------------------------------------

OBSERVATORY_DOME_SRC = """
import math
import bpy

def build(instance_spec, collection, root_origin):
    anchor = bpy.data.objects.new(instance_spec['id'], None)
    anchor.parent = root_origin
    anchor.location = tuple(instance_spec['base'])
    collection.objects.link(anchor)
    w, h, d = instance_spec['size']
    rad = min(w, d) * 0.44
    drum_h = max(0.5, h - rad)
    # Cylindrical drum upright along local +Y + upper dome sphere strictly inside [0, h].
    bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=rad, depth=drum_h)
    drum = bpy.context.active_object
    drum.name = instance_spec['id'] + '_drum'
    drum.parent = anchor
    drum.location = (0.0, drum_h * 0.5, 0.0)
    drum.rotation_euler = (math.pi / 2.0, 0.0, 0.0)
    drum['coworld_id'] = instance_spec['id']

    bpy.ops.mesh.primitive_uv_sphere_add(segments=20, ring_count=12, radius=rad * 0.98)
    dome = bpy.context.active_object
    dome.name = instance_spec['id'] + '_dome'
    dome.parent = anchor
    dome.location = (0.0, drum_h, 0.0)
    dome['coworld_id'] = instance_spec['id']

    mat = bpy.data.materials.new('ObservatoryMetal')
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get('Principled BSDF')
    if bsdf:
        bsdf.inputs['Base Color'].default_value = (0.82, 0.85, 0.88, 1.0)
        bsdf.inputs['Roughness'].default_value = 0.35
    for obj in (drum, dome):
        obj.data.materials.append(mat)
        for col in list(obj.users_collection):
            col.objects.unlink(obj)
        collection.objects.link(obj)
    return anchor
"""


def test_cross_genre_mountain_observatory_real_blender_with_wave3_extensions(tmp_path):
    """Verify full CoWorld V5.3.1 core on a Mountain Observatory on sloped terrain (zero canal/water priors)."""
    terrain = TerrainProfile(kind='slope', base_y=0.0, slope_x=0.0, slope_z=0.15)
    plan = ScenePlan(
        intent_sha256='0' * 64,
        regions=[
            Region(
                id='summit_ridge',
                zone='alpine_summit',
                center=[0.0, 1.0, 0.0],
                extents=[40.0, 25.0, 40.0],
                editable_paths=['src/summit_ridge.py'],
                neighbors=[],
                shared_resources=[],
            )
        ],
        spatial_relations=[],
        capabilities=['cycles_render'],
        edit_granularity='prototype',
        assumptions=['cold crisp alpine afternoon light'],
        acceptance=[
            Acceptance(
                id='obs_reopen',
                text='observatory dome visible above sloped ridge along ascending trail camera',
                intent_ids=['i1'],
                method='temporal',
                hard=True,
                phase='both',
            )
        ],
    )
    style = StyleBible(
        architecture_language='high-altitude scientific observatory and alpine timber',
        geometry_vocabulary=['hemisphere_dome', 'cylindrical_drum', 'conifer_silhouette'],
        material_palette=['brushed_aluminum', 'alpine_granite', 'pine_needles'],
        color_palette=['#d8e0e8', '#4f5d48', '#6b6f75'],
        lighting='crisp cool high-altitude afternoon sun',
        weather='clear alpine air',
        age_and_weathering='wind-scoured mountain metal and rock',
        vegetation='sparse alpine conifers along lower trail',
    )
    alpine_lookdev = LookdevSnapshot(
        lighting_intent='crisp_alpine_afternoon',
        sky=SkySpec(mode='gradient', color_rgba=[0.28, 0.48, 0.82, 1.0], horizon_rgba=[0.72, 0.80, 0.90, 1.0], strength=1.1),
        lights=[LightSpec(name='AlpineSun', light_type='SUN', color_rgb=[0.95, 0.97, 1.0], energy=4.2, rotation_euler=[0.55, 0.1, 0.8])],
        color_management=ColorManagementSpec(view_transform='Standard', exposure=0.1),
    ).freeze_at_s4()

    dome_z, pine_z, marker_z = 4.0, -4.0, -8.0
    ir = WorldIR(
        style='photoreal',
        terrain=terrain,
        environment={'lookdev': alpine_lookdev.model_dump()},
        prototypes=[
            Prototype(
                id='observatory_dome',
                authoring_mode='hero_code',
                category='observatory',
                brief='Domed astronomical observatory on ridge summit',
                checks=['grounded_on_slope', 'silhouette_readable'],
            ),
            Prototype(
                id='alpine_pine',
                authoring_mode='parametric',
                category='conifer',
                brief='Side-framing alpine pine along mountain trail',
                checks=['grounded_on_slope'],
                parametric=ParametricStyle(archetype='tree_foliage', material_family='foliage', primary_color='#2f4a32'),
            ),
            Prototype(
                id='trail_cairn',
                authoring_mode='parametric',
                category='landmark',
                brief='Stone trail cairn along mountain ridge path',
                checks=['grounded_on_slope'],
                parametric=ParametricStyle(archetype='prop_solid', material_family='stone', primary_color='#76787a'),
            ),
        ],
        nodes=[
            RecursiveNode(
                id='dome_01',
                parent='summit_ridge',
                region='summit_ridge',
                depth=1,
                layer='core',
                accessible=True,
                authoring_mode='hero_code',
                prototype_id='observatory_dome',
                base=[0.0, terrain.elevation(0.0, dome_z), dome_z],
                size=[4.0, 4.5, 4.0],
                support_y=terrain.elevation(0.0, dome_z),
                brief='Summit observatory dome',
                checks=['grounded_on_slope'],
            ),
            RecursiveNode(
                id='pine_01',
                parent='summit_ridge',
                region='summit_ridge',
                depth=1,
                layer='secondary',
                accessible=True,
                authoring_mode='parametric',
                prototype_id='alpine_pine',
                base=[-4.5, terrain.elevation(-4.5, pine_z), pine_z],
                size=[2.2, 4.0, 2.2],
                support_y=terrain.elevation(-4.5, pine_z),
                brief='Left trail framing pine',
                checks=['grounded_on_slope'],
            ),
            RecursiveNode(
                id='cairn_01',
                parent='summit_ridge',
                region='summit_ridge',
                depth=1,
                layer='secondary',
                accessible=True,
                authoring_mode='parametric',
                prototype_id='trail_cairn',
                base=[3.0, terrain.elevation(3.0, marker_z), marker_z],
                size=[1.0, 1.2, 1.0],
                support_y=terrain.elevation(3.0, marker_z),
                brief='Trail cairn marker',
                checks=['grounded_on_slope'],
            ),
        ],
        camera_graph=[
            {
                'frames': [1, 25],
                'points': [[-2.0, 2.0, -13.0], [-1.0, 3.6, -7.0]],
                'target': [0.0, 2.8, dome_z],
                'fov': 50.0,
            }
        ],
    )

    diag_called = {'ok': False}
    joint_called = {'ok': False}

    def run_diag(*, ir, world_revision, committed_ws, diagnoser):
        rec = diagnoser.run_diagnosis(
            trigger=DiagnosisTrigger(
                diagnosis_id='obs-glare-diag',
                observation_gap='Check dome aluminum specular response across trail views',
                affected_views=['shot_0_1', 'shot_0_25'],
                is_global_or_cross_view=True,
            ),
            world_revision=world_revision,
            committed_ws=committed_ws,
            interventions=[
                InterventionSpec(
                    intervention_id='check_roughness',
                    hypothesis='Dome roughness controls alpine sun glint',
                    variables=['dome_roughness'],
                    frozen_controls=['sun', 'terrain', 'camera'],
                    expected_observation='Glint narrows',
                )
            ],
            evaluate_intervention_fn=lambda _copy, _spec: (0.35, 0.62, 'supported', ''),
        )
        diag_called['ok'] = rec.gate_passed and rec.winning_hypothesis is not None

    def run_joint(*, ir, world_revision, committed_ws, revision_store, coordinator):
        spec = JointTransactionSpec(
            tx_id='j-obs-01',
            parent_owner='summit_ridge',
            members=[
                JointMemberTask(member_id='dome', allowed_paths=['assets/observatory_dome.py'], objective='tune dome trim'),
                JointMemberTask(member_id='cairn', allowed_paths=['assets/trail_cairn.py'], objective='keep cairn aligned'),
            ],
            read_only_neighbors=['alpine_pine'],
            read_only_paths=['assets/alpine_pine.py'],
            regression_views=['shot_0_1', 'shot_0_25'],
        )
        res = coordinator.execute_joint(
            spec=spec,
            committed_ws=committed_ws,
            revision_store=revision_store,
            member_executors={
                'dome': lambda c: (c / 'assets/observatory_dome.py').write_text(
                    OBSERVATORY_DOME_SRC.replace('0.35', '0.28'), encoding='utf-8'
                ),
                'cairn': lambda c: (c / 'assets/trail_cairn.py').write_text(
                    (c / 'assets/trail_cairn.py').read_text(encoding='utf-8').replace('#76787a', '#637983'),
                    encoding='utf-8',
                ),
            },
            joint_verifier=lambda _c: (True, {'local': True, 'regional': True, 'global': True, 'motion': True}, 'ok'),
        )
        joint_called['ok'] = res.status == 'committed'
        return res

    cfg = V5Config(
        arm='Q3',
        extension_profile='Q3_WM0',
        enable_counterfactual_diagnosis=True,
        enable_joint_transactions=True,
        qwen_mock=True,
        flux_mock=True,
        blender_capture_size=[128, 96],
        blender_capture_samples=2,
        max_capture_attempts=1,
        max_adaptive_rounds=1,
    )
    drivers = V5Drivers(
        plan_fn=lambda p, brief, wd, ledger: (plan, ir, style),
        coarse_hero_fn=lambda cur_ir, cur_plan, p, wd, ledger: {'observatory_dome': OBSERVATORY_DOME_SRC},
        inspect_fn=lambda cur_ir, cap, wd, ledger: {
            'observatory_dome': {'geometry': 0.9, 'material': 0.88, 'spatial': 0.9, 'issues': []},
            'alpine_pine': {'geometry': 0.86, 'material': 0.85, 'spatial': 0.88, 'issues': []},
            'trail_cairn': {'geometry': 0.86, 'material': 0.85, 'spatial': 0.88, 'issues': []},
        },
        diagnose_fn=run_diag,
        joint_edit_fn=run_joint,
        independent_judge_fn=lambda brief, views, dynamic: {
            'overall': 0.89,
            'passed': True,
            'motion_pass_rate': 1.0,
            'findings': [{'index': 0, 'passed': True, 'evidence': 'Observatory dome framed on sloped ridge', 'views': [next(iter(views))]}],
        },
        backend_cfg={'size': [128, 96], 'samples': 2},
    )

    run_dir = tmp_path / 'mountain_observatory_wave3'
    state = run_v5(
        run_dir,
        'a high-altitude mountain observatory with a domed roof emerging above a pine-framed sloped trail',
        cfg,
        drivers,
    )
    assert state['status'] == 'scored'
    assert state['deliverable']['status'] == 'reopened'
    assert diag_called['ok'] is True
    assert joint_called['ok'] is True
    assert (run_dir / 'v531/wm0-ideation.json').is_file()
    assert (run_dir / 'v531/diagnoses.json').is_file()
    assert (run_dir / 'v531/joint-transactions.json').is_file()
    rep = read(run_dir / 'experiment-report.json')
    assert rep['tier_bucket'] == 'tier2_extension'
    assert rep['wave3_extensions']['wm0'] is True
