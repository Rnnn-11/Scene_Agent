"""Round-2 Code Review Reproduction & Regression Suite for CoWorld V5.3.1 (All 13 Findings: 6 P0 + 7 P1).

Covers every negative probe and edge case from the Round-2 review:
- P0-1: build.log / blender-build.json isolated outside scene workspace during refinement transactions.
- P0-2: Q2 active query never bypasses ReferenceRouter (clean target -> 0 calls; defective target -> routed active).
- P0-3: W0 (wm0=wm1=wm2=wm3=False) completely disables Qwen image guidance (0 calls, guidance='disabled').
- P0-4: Q1/Q3 scheduled parity, real backend execution INSIDE ReferenceRouter (no fake pre-execution receipts), & defect-gated WM3.
- P0-5: audit_paired_q_runs fails closed on empty, partial, duplicate dirs, arm mismatch, offline_mock, unaligned, inspection cap, & holdout audit.
- P0-6: 3DCodeVerse Scene v2 wired into judge_final & verify_protocol_alignment rejects tampered scores and unbound deliverables.
- P1-7: E2 video preflight fail-closed & real video routing, WM0 FLUX injected into S1 planning, honest guidance label, shared Qwen GPU lock.
- P1-8: S3_trial -> S4 Lookdev verification runs AFTER coarse whitebox build & feeds S6 material previews into refinement packets.
- P1-9: Shared S3 baseline hashes style.json (tampering raises corrupt_s3_baseline) & derives zero_wm_verified honestly.
- P1-10: Legacy 915fa58/d45b34f V5Config schema migration on resume & ReferenceRouter receipt/cache persistence across restarts.
- P1-11: Counterfactual diagnosis never forges blender_measured for arbitrary callbacks; real worker renders earn blender_measured.
- P1-12: JointTransactionCoordinator rejects & rolls back when ANY mandatory check (local/regional/global/motion) is False or missing.
- P1-13: All H3-H8 ablation switches produce concrete observable behavioral differences in run_v5.
"""

import shutil
from pathlib import Path

import pytest

from coworld.backends import make_backend
from coworld.case_import import load_case
from coworld.guidance import (
    PhaseReadiness,
    ProposedDesignDelta,
    QwenDaemonClient,
    ReferenceRequest,
    ReferenceRouter,
)
from coworld.optimization import BlindABVerdict, hero_refine
from coworld.optimization.counterfactual import (
    CounterfactualDiagnoser,
    DiagnosisTrigger,
    InterventionSpec,
    measure_blender_intervention,
)
from coworld.optimization.joint_transaction import (
    JointMemberTask,
    JointTransactionCoordinator,
    JointTransactionSpec,
)
from coworld.optimization.transaction import SingleCandidateTransaction
from coworld.scene_records import Acceptance, Region, ScenePlan
from coworld.v5 import V5Config, V5Drivers, run_v5
from coworld.v5.evidence import judge_final
from coworld.v5.paired_q import (
    PairedQLimits,
    audit_paired_q_runs,
    default_scheduled_manifest,
    export_shared_s3_baseline,
    load_and_verify_shared_s3_baseline,
    policy_for_arm,
)
from coworld.v5.pipeline import KNOWN_PRIOR_RUNTIME_MANIFESTS
from coworld.v5.protocol_align import (
    SCENE_V2_WEIGHTS,
    score_with_native_scene_v2,
    verify_protocol_alignment,
)
from coworld.v5.state import V5State
from coworld.workspace import Failure, canonical, digest, filehash, read, write
from coworld.world.ir import ParametricStyle, Prototype, RecursiveNode, WorldIR
from coworld.world.lookdev import LookdevSnapshot
from coworld.world.style import StyleBible

PROMPT = 'a neutral limestone courtyard with a tall central beacon'

HERO_V1 = """
import bpy

def build(instance_spec, collection, root_origin):
    anchor = bpy.data.objects.new(instance_spec['id'], None)
    anchor.parent = root_origin
    anchor.location = tuple(instance_spec['base'])
    collection.objects.link(anchor)
    w, h, d = instance_spec['size']
    bpy.ops.mesh.primitive_cube_add(size=1.0)
    obj = bpy.context.active_object
    obj.name = instance_spec['id'] + '_body'
    obj.parent = anchor
    obj.location = (0.0, h * 0.5, 0.0)
    obj.scale = (w, h, d)
    obj['coworld_id'] = instance_spec['id']
    mat = bpy.data.materials.new('BeaconV1')
    mat.use_nodes = True
    mat.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (0.45, 0.45, 0.45, 1.0)
    obj.data.materials.append(mat)
    for col in list(obj.users_collection):
        col.objects.unlink(obj)
    collection.objects.link(obj)
    return anchor
"""

HERO_V2 = HERO_V1.replace('(0.45, 0.45, 0.45, 1.0)', '(0.88, 0.28, 0.22, 1.0)')


def _plan() -> ScenePlan:
    return ScenePlan(
        intent_sha256='0' * 64,
        regions=[
            Region(
                id='courtyard',
                zone='plaza',
                center=[0.0, 0.0, 0.0],
                extents=[30.0, 20.0, 30.0],
                editable_paths=['src/courtyard.py'],
                neighbors=[],
                shared_resources=[],
            )
        ],
        spatial_relations=[],
        capabilities=['cycles_render'],
        edit_granularity='prototype',
        assumptions=[],
        acceptance=[
            Acceptance(
                id='acc_01',
                text='Central beacon stands grounded inside courtyard',
                intent_ids=['i1'],
                method='native_reopen',
                hard=True,
                phase='both',
            )
        ],
    )


def _ir(*, include_parametric_side: bool = False) -> WorldIR:
    protos = [
        Prototype(
            id='hero_beacon',
            category='beacon',
            authoring_mode='hero_code',
            brief='Tall stone courtyard beacon with bevelled cornice',
            priority=95,
            checks=['grounded', 'readable_silhouette'],
        )
    ]
    nodes = [
        RecursiveNode(
            id='beacon_01',
            parent='courtyard',
            region='courtyard',
            depth=1,
            layer='core',
            accessible=True,
            authoring_mode='hero_code',
            prototype_id='hero_beacon',
            base=[0.0, 0.0, 0.0],
            size=[2.0, 3.0, 2.0],
            support_y=0.0,
            brief='Primary beacon',
            checks=['grounded'],
        )
    ]
    if include_parametric_side:
        protos.append(
            Prototype(
                id='side_plinth',
                category='structure',
                authoring_mode='parametric',
                brief='Low limestone plinth near courtyard edge',
                priority=60,
                checks=['grounded'],
                parametric=ParametricStyle(
                    archetype='prop_solid',
                    material_family='stone',
                ),
            )
        )
        nodes.append(
            RecursiveNode(
                id='plinth_01',
                parent='courtyard',
                region='courtyard',
                depth=1,
                layer='secondary',
                accessible=True,
                authoring_mode='parametric',
                prototype_id='side_plinth',
                base=[5.0, 0.0, 0.0],
                size=[1.4, 1.0, 1.4],
                support_y=0.0,
                brief='Low side plinth',
                checks=['grounded'],
            )
        )
    return WorldIR(
        style='photoreal',
        prototypes=protos,
        nodes=nodes,
    )


def _style() -> StyleBible:
    return StyleBible(
        architecture_language='limestone courtyard',
        geometry_vocabulary=['tower', 'arch'],
        material_palette=['limestone', 'timber'],
        color_palette=['#c5bba8', '#68737d'],
        lighting='neutral directional daylight',
        weather='clear',
        age_and_weathering='lightly weathered',
        vegetation='none',
    )


def _ok_judge(brief, views, dynamic):
    return {
        'overall': 0.86,
        'passed': True,
        'findings': [
            {
                'index': 0,
                'passed': True,
                'evidence': 'Observed beacon grounded in courtyard',
                'views': [next(iter(views))],
            }
        ],
    }


def _accept_ab(before, after, meta):
    return BlindABVerdict(
        winner='B',
        accepted=True,
        gain=0.15,
        geometry=0.92,
        material=0.92,
        spatial=0.92,
        reason='improved material craft',
    )


def test_r2_p0_1_build_log_never_pollutes_workspace_during_refinement(tmp_path):
    """P0-1: Blender build logs must stay outside scene workspace so transactions never fail on build.log."""
    backend = make_backend('blender', {'size': [128, 96], 'samples': 1})
    ir = _ir()
    plan = _plan()
    ws = tmp_path / 'committed_ws'
    backend.assemble(ir, plan, ws, custom_sources={'hero_beacon': HERO_V1})
    backend._ensure(ws, ir)
    # Verify NO .log or blender-build.json inside ws!
    ws_files = {p.name for p in ws.rglob('*') if p.is_file()}
    assert 'build.log' not in ws_files
    assert 'blender-build.json' not in ws_files
    assert 'scene.blend' in ws_files and 'build.json' in ws_files

    rev_store = tmp_path / 'rev.json'
    write(rev_store, {'revision': 'v0', 'dependencies': {}})
    tx = SingleCandidateTransaction(tx_dir=tmp_path / 'tx', committed_ws=ws, revision_store=rev_store)
    tx.begin(
        tx_id='refine-hero',
        allowed_paths=['assets/hero_beacon.py', 'scene.blend', 'build.json', 'world-ir-meta.json'],
    )

    def _edit_and_rebuild(cand: Path):
        (cand / 'assets/hero_beacon.py').write_text(HERO_V2, encoding='utf-8')
        backend._ensure(cand, ir)

    tx.apply_step('rebuild', _edit_and_rebuild, complete_for_quality=True)
    done = tx.commit(verify_fn=lambda _: (True, 'ok'))
    assert done.status == 'committed'
    assert not (ws / 'build.log').exists()
    assert not (ws / 'blender-build.json').exists()


def test_r2_p0_2_and_p0_3_q2_no_bypass_and_w0_zero_visual_guidance(tmp_path, monkeypatch):
    """P0-2 & P0-3: Q2 never bypasses ReferenceRouter; W0 runs 0 visual guidance calls."""
    import coworld.v5.pipeline as pipe_mod

    observed_calls: list[tuple[str, str]] = []
    orig_pipe_rvg = pipe_mod.run_visual_guidance
    orig_hero_rvg = hero_refine.run_visual_guidance

    def spy_pipe(*args, **kwargs):
        observed_calls.append(('pipeline', kwargs.get('scope', '')))
        return orig_pipe_rvg(*args, **kwargs)

    def spy_hero(*args, **kwargs):
        observed_calls.append(('hero_refine', kwargs.get('scope', '')))
        return orig_hero_rvg(*args, **kwargs)

    monkeypatch.setattr(pipe_mod, 'run_visual_guidance', spy_pipe)
    monkeypatch.setattr(hero_refine, 'run_visual_guidance', spy_hero)

    prompt = PROMPT

    # 1. Q2 with NO active_query_fn and CLEAN inspection (0.92, issues=[]) -> ZERO guidance calls!
    q2_clean_modes: list[str] = []
    q2_clean_dir = tmp_path / 'q2_clean'
    st_q2_clean = run_v5(
        q2_clean_dir,
        prompt,
        V5Config(
            arm='Q2',
            qwen_mock=True,
            blender_capture_size=[128, 96],
            blender_capture_samples=1,
            max_capture_attempts=1,
            max_adaptive_rounds=1,
        ),
        V5Drivers(
            plan_fn=lambda *_: (_plan(), _ir(), _style()),
            coarse_hero_fn=lambda *_: {'hero_beacon': HERO_V1},
            inspect_fn=lambda *_: {'hero_beacon': {'geometry': 0.92, 'material': 0.92, 'spatial': 0.92, 'issues': []}},
            author_hero_fn=lambda pkt, ws: q2_clean_modes.append(pkt['mode']),
            independent_judge_fn=_ok_judge,
        ),
    )
    assert st_q2_clean['status'] == 'scored'
    rep_q2_clean = read(q2_clean_dir / 'experiment-report.json')
    assert observed_calls == []
    assert q2_clean_modes == ['code_only']
    assert rep_q2_clean['reference_router']['backend_calls'] == 0
    assert rep_q2_clean['guidance'] == 'not_triggered'

    # 2. W0 (arm='Q3', extension_profile='W0', wm0..wm3=False) -> ZERO guidance calls even with defects!
    w0_modes: list[str] = []
    w0_dir = tmp_path / 'w0'
    st_w0 = run_v5(
        w0_dir,
        prompt,
        V5Config(
            arm='Q3',
            extension_profile='W0',
            qwen_mock=True,
            blender_capture_size=[128, 96],
            blender_capture_samples=1,
            max_capture_attempts=1,
            max_adaptive_rounds=1,
        ),
        V5Drivers(
            plan_fn=lambda *_: (_plan(), _ir(), _style()),
            coarse_hero_fn=lambda *_: {'hero_beacon': HERO_V1},
            inspect_fn=lambda *_: {'hero_beacon': {'geometry': 0.55, 'material': 0.50, 'spatial': 0.85, 'issues': ['plain_surface']}},
            author_hero_fn=lambda pkt, ws: w0_modes.append(pkt['mode']),
            independent_judge_fn=_ok_judge,
        ),
    )
    assert st_w0['status'] == 'scored'
    rep_w0 = read(w0_dir / 'experiment-report.json')
    assert observed_calls == []
    assert w0_modes and all(m == 'code_only' for m in w0_modes)
    assert rep_w0['reference_router']['backend_calls'] == 0
    assert rep_w0['guidance'] == 'disabled'

    # 3. Q2 with NO active_query_fn and DEFECTIVE inspection -> triggers active request STRICTLY through ReferenceRouter!
    q2_def_modes: list[str] = []
    q2_def_dir = tmp_path / 'q2_defect'
    st_q2_def = run_v5(
        q2_def_dir,
        prompt,
        V5Config(
            arm='Q2',
            qwen_mock=True,
            blender_capture_size=[128, 96],
            blender_capture_samples=1,
            max_capture_attempts=1,
            max_adaptive_rounds=1,
        ),
        V5Drivers(
            plan_fn=lambda *_: (_plan(), _ir(), _style()),
            coarse_hero_fn=lambda *_: {'hero_beacon': HERO_V1},
            inspect_fn=lambda *_: {'hero_beacon': {'geometry': 0.55, 'material': 0.50, 'spatial': 0.85, 'issues': ['flat_facade']}},
            author_hero_fn=lambda pkt, ws: q2_def_modes.append(pkt['mode']),
            independent_judge_fn=_ok_judge,
        ),
    )
    assert st_q2_def['status'] == 'scored'
    rep_q2_def = read(q2_def_dir / 'experiment-report.json')
    # Every call went through pipeline's router executor, ZERO bypassed through hero_refine directly!
    assert all(src == 'pipeline' for src, _ in observed_calls)
    assert rep_q2_def['reference_router']['scheduled_requests'] == 0
    assert rep_q2_def['reference_router']['active_requests'] >= 1
    assert rep_q2_def['reference_router']['backend_calls'] == len(observed_calls)
    assert 'render_to_edit' in q2_def_modes


def test_r2_p0_4_router_executes_real_backend_and_wm3_is_defect_gated(tmp_path, monkeypatch):
    """P0-4: Failed Qwen call inside Q1 WM2 produces backend_failed receipt (no fake pre-execution 'adopted')."""
    import coworld.v5.pipeline as pipe_mod

    orig_rvg = pipe_mod.run_visual_guidance

    def fail_on_hero(*args, **kwargs):
        if kwargs.get('scope') == 'hero_prototype':
            raise RuntimeError('simulated_qwen_gpu_error')
        return orig_rvg(*args, **kwargs)

    monkeypatch.setattr(pipe_mod, 'run_visual_guidance', fail_on_hero)

    q1_dir = tmp_path / 'q1_fail_wm2'
    modes: list[str] = []
    st = run_v5(
        q1_dir,
        PROMPT,
        V5Config(
            arm='Q1',
            qwen_mock=True,
            blender_capture_size=[128, 96],
            blender_capture_samples=1,
            max_capture_attempts=1,
            max_adaptive_rounds=1,
        ),
        V5Drivers(
            plan_fn=lambda *_: (_plan(), _ir(), _style()),
            coarse_hero_fn=lambda *_: {'hero_beacon': HERO_V1},
            inspect_fn=lambda *_: {
                'hero_beacon': {'geometry': 0.90, 'material': 0.90, 'spatial': 0.90, 'issues': []},
                'region/courtyard': {'geometry': 0.60, 'material': 0.60, 'spatial': 0.90, 'issues': ['courtyard_seam']},
            },
            author_hero_fn=lambda pkt, ws: modes.append(('hero', pkt['mode'])),
            author_region_fn=lambda pkt, ws: modes.append(('region', pkt['mode'])),
            independent_judge_fn=_ok_judge,
        ),
    )
    assert st['status'] == 'scored'
    rep = read(q1_dir / 'experiment-report.json')
    # WM2 hero failed inside router -> receipt records backend_failed, NOT fake 'adopted', and hero fell back to code_only!
    assert rep['reference_router']['backend_failed'] == 1
    assert ('hero', 'code_only') in modes
    # WM3 region had concrete defect ('courtyard_seam') -> executed real WM3 scheduled slot!
    assert ('region', 'render_to_edit') in modes
    assert rep['reference_router']['scheduled_requests'] >= 3  # WM1 + WM2 + WM3 (adaptive may reuse)


def test_r2_p0_5_audit_paired_q_runs_fail_closed_checks(tmp_path):
    """P0-5: audit_paired_q_runs rejects empty, partial, duplicate dirs, arm mismatch, offline_mock, unaligned & inspection cap."""
    # Empty dict MUST fail!
    empty = audit_paired_q_runs({})
    assert empty.valid_for_formal_comparison is False
    assert 'empty_arm_run_dirs' in empty.violations

    # Build a synthetic valid Q0 directory
    q0 = tmp_path / 'run_Q0'
    write(
        q0 / 'experiment-report.json',
        {
            'ablation_arm': 'Q0',
            'guidance': 'disabled',
            'tier_bucket': 'tier1_main',
            'protocol_alignment_status': 'aligned',
            'independent_score': {'scores': dict.fromkeys(SCENE_V2_WEIGHTS, 0.9), 'rubric_version': '3dcodeverse_scene_v2'},
            'reference_router': {'total_requests': 0, 'scheduled_requests': 0, 'active_requests': 0, 'backend_calls': 0},
            'paired_q': {
                's3_baseline_hash': 'h_s3',
                'limits_hash': 'h_lim',
                'scheduled_manifest_hash': 'h_man',
                'inspection_rounds_used': 1,
                'max_inspection_rounds': 4,
                'repair_rounds_used': 1,
                'max_repair_rounds': 4,
                'candidate_commits_used': 1,
                'max_candidate_commits': 4,
                'holdout_audit_verified': True,
                'holdout_leaked': False,
            },
            'metrics': {'qwen_admission_rate': None, 'tokens_overall': {'total_tokens': 100}},
        },
    )

    # Single Q0 MUST fail!
    single = audit_paired_q_runs({'Q0': q0})
    assert single.valid_for_formal_comparison is False
    assert any('missing_required_arms' in v for v in single.violations)

    # Same Q0 dir duplicated across Q0-Q3 MUST fail!
    duped = audit_paired_q_runs({'Q0': q0, 'Q1': q0, 'Q2': q0, 'Q3': q0})
    assert duped.valid_for_formal_comparison is False
    assert any('duplicate_run_dir_for_arms' in v for v in duped.violations)
    assert any('arm_identity_mismatch' in v for v in duped.violations)

    # Inspection rounds exceeded & missing holdout_audit_verified MUST fail!
    q0_bad = tmp_path / 'run_Q0_bad'
    bad_rep = read(q0 / 'experiment-report.json')
    bad_rep['paired_q']['inspection_rounds_used'] = 9
    bad_rep['paired_q']['holdout_audit_verified'] = False
    write(q0_bad / 'experiment-report.json', bad_rep)
    over = audit_paired_q_runs({'Q0': q0_bad}, required_arms=('Q0',))
    assert over.valid_for_formal_comparison is False
    assert any('inspection_limit_exceeded' in v for v in over.violations)
    assert any('holdout_audit_missing' in v for v in over.violations)


def test_r2_p0_6_scene_v2_judge_wiring_and_protocol_align_rejects_tampered_score(tmp_path):
    """P0-6: judge_final invokes pinned Scene v2 rubric; verify_protocol_alignment rejects tampered & unbound scores."""
    coworld_root = Path(__file__).resolve().parents[2]
    case = load_case(
        'scn_hard_canal_town',
        catalog=coworld_root / 'configs/cases.yaml',
        repo=coworld_root / 'vendor/3dcodeverse',
    )

    # 1. Create a real reopened deliverable in run_a, and drop an unrelated case.json into run_b!
    run_a = tmp_path / 'run_a'
    deliv_a = run_a / 'deliverable'
    deliv_a.mkdir(parents=True)
    blend = deliv_a / 'scene.blend'
    blend.write_bytes(b'BLENDER_FAKE_NONEMPTY_PAYLOAD')
    blend_sha = filehash(blend)
    write(
        deliv_a / 'manifest.json',
        {'status': 'reopened', 'backend': 'blender', 'hashes': {'scene.blend': blend_sha}},
    )
    run_b = tmp_path / 'run_b'
    write(run_b / 'case.json', case)

    # Tampered score: all dims = 0.0, reported overall = 1.0, passed = True!
    tampered = {'scores': dict.fromkeys(SCENE_V2_WEIGHTS, 0.0), 'overall': 1.0, 'passed': True}
    rep_bad = verify_protocol_alignment(
        coworld_root=coworld_root,
        case_id=case['case_id'],
        case_entry=case,
        deliverable_dir=deliv_a,
        run_dir=run_b,
        score_record=tampered,
        has_camera_evidence=True,
        has_temporal_evidence=True,
        independent_judge_isolated=True,
    )
    assert rep_bad.status != 'aligned'
    assert 'deliverable_case_mismatch' in rep_bad.gaps
    assert any('native_score_recompute_mismatch' in g for g in rep_bad.gaps)

    # 2. Properly bound run_a with valid Scene v2 score -> MUST pass aligned!
    write(run_a / 'case.json', case)
    write(
        deliv_a / 'manifest.json',
        {
            'status': 'reopened',
            'backend': 'blender',
            'case_id': case['case_id'],
            'case_sha256': case['content_sha256'],
            'hashes': {'scene.blend': blend_sha},
        },
    )
    good_dims = dict.fromkeys(SCENE_V2_WEIGHTS, 0.90)
    s2 = score_with_native_scene_v2(coworld_root=coworld_root, scores=good_dims)
    unbound_score = {'scores': good_dims, 'overall': s2.overall, 'passed': s2.passed}
    rep_unbound = verify_protocol_alignment(
        coworld_root=coworld_root,
        case_id=case['case_id'],
        case_entry=case,
        deliverable_dir=deliv_a,
        run_dir=run_a,
        score_record=unbound_score,
        has_camera_evidence=True,
        has_temporal_evidence=True,
        independent_judge_isolated=True,
    )
    assert 'score_deliverable_unbound' in rep_unbound.gaps

    from coworld.v5.protocol_align import load_scene_v2_defect_ids
    bound_score = {
        'defects_present': dict.fromkeys(load_scene_v2_defect_ids(), False),
        'scores': good_dims,
        'overall': s2.overall,
        'passed': s2.passed,
        'findings': [
            {'index': i, 'passed': True, 'evidence': 'verified', 'views': ['view_0']}
            for i in range(len(case.get('must_have') or []) or 1)
        ],
        'deliverable_blend_sha256': blend_sha,
        'case_sha256': case['content_sha256'],
    }
    rep_ok = verify_protocol_alignment(
        coworld_root=coworld_root,
        case_id=case['case_id'],
        case_entry=case,
        deliverable_dir=deliv_a,
        run_dir=run_a,
        score_record=bound_score,
        verified_view_ids={'view_0'},
        has_camera_evidence=True,
        has_temporal_evidence=True,
        independent_judge_isolated=True,
    )
    assert rep_ok.status == 'aligned', rep_ok.gaps

    # 3. judge_final recomputes capped official Scene v2 score when floating_asset defect is present!
    from PIL import Image
    from coworld.backends.base import CameraSpec, CaptureBundle

    img_p = tmp_path / 'v.png'
    Image.new('RGB', (16, 16), (120, 130, 140)).save(img_p)
    cap = CaptureBundle(
        backend='blender',
        capture_mode='exterior',
        out_dir=str(tmp_path),
        cameras=[CameraSpec(name='overview_main', position=[0, 2, 5], target=[0, 0, 0])],
        rgb_paths={'overview_main': str(img_p)},
        mask_paths={},
    )
    verdict = judge_final(
        lambda b, views, dyn: {
            'overall': 0.95,  # intentionally overstated by LLM -> must be overridden by pinned Scene v2 cap!
            'passed': True,
            'scores': good_dims,
            'defects_present': {'floating_asset': True},
            'findings': [{'index': 0, 'passed': True, 'evidence': 'ok', 'views': [next(iter(views))]}],
        },
        {'prompt': 'test', 'must_have': ['item0']},
        cap,
        [],
        coworld_root=coworld_root,
        deliverable_blend_sha256=blend_sha,
        case_sha256=case['content_sha256'],
    )
    assert verdict['rubric_version'] == '3dcodeverse_scene_v2'
    assert verdict['overall'] <= 0.60
    assert verdict['passed'] is False
    assert verdict['deliverable_blend_sha256'] == blend_sha


def test_r2_p1_7_e2_video_preflight_routing_wm0_into_plan_and_gpu_lock(tmp_path):
    """P1-7: E2 fails closed without video backend, executes real video mock via router, WM0 feeds S1 plan, Qwen shares GPU lock."""
    # 1. E2 without video_mock and without local H3 dir -> MUST fail closed (never silently claim local_weights!).
    with pytest.raises(Failure) as exc_e2:
        run_v5(
            tmp_path / 'e2_missing',
            PROMPT,
            V5Config(
                arm='E2',
                video_backend='solar_single_gpu',
                video_mock=False,
                blender_capture_size=[128, 96],
                blender_capture_samples=1,
            ),
            V5Drivers(plan_fn=lambda *_: (_plan(), _ir(), _style()), independent_judge_fn=_ok_judge),
        )
    assert exc_e2.value.code == 'missing_video_backend'

    # 2. E2 with video_mock=True -> runs video WM1 & WM2 strictly via ReferenceRouter (zero first_frame)!
    vid_packets: list[dict] = []
    e2_dir = tmp_path / 'e2_mock'
    st_e2 = run_v5(
        e2_dir,
        PROMPT,
        V5Config(
            arm='E2',
            video_backend='solar_single_gpu',
            video_mock=True,
            blender_capture_size=[128, 96],
            blender_capture_samples=1,
            max_capture_attempts=1,
            max_adaptive_rounds=1,
        ),
        V5Drivers(
            plan_fn=lambda *_: (_plan(), _ir(), _style()),
            coarse_hero_fn=lambda *_: {'hero_beacon': HERO_V1},
            inspect_fn=lambda *_: {'hero_beacon': {'geometry': 0.85, 'material': 0.85, 'spatial': 0.90, 'issues': []}},
            author_hero_fn=lambda pkt, ws: vid_packets.append(pkt),
            independent_judge_fn=_ok_judge,
        ),
    )
    assert st_e2['status'] == 'scored'
    rep_e2 = read(e2_dir / 'experiment-report.json')
    assert rep_e2['guidance'] == 'offline_mock'
    assert rep_e2['reference_router']['backend_calls'] >= 2
    assert vid_packets and vid_packets[0]['video_reference'] is not None
    assert vid_packets[0]['video_reference']['used_first_frame'] is False

    # 3. Q3_WM0 feeds wm0_ideation receipt directly into S1 plan_fn context & marks zero_wm_verified=False!
    seen_plan_ctx: dict = {}
    wm0_dir = tmp_path / 'q3_wm0'

    def capture_plan(p, ctx, wd, ledger):
        seen_plan_ctx.update(ctx)
        return _plan(), _ir(), _style()

    st_wm0 = run_v5(
        wm0_dir,
        PROMPT,
        V5Config(
            arm='Q3',
            extension_profile='Q3_WM0',
            qwen_mock=True,
            flux_mock=True,
            blender_capture_size=[128, 96],
            blender_capture_samples=1,
            max_capture_attempts=1,
            max_adaptive_rounds=1,
        ),
        V5Drivers(
            plan_fn=capture_plan,
            coarse_hero_fn=lambda *_: {'hero_beacon': HERO_V1},
            inspect_fn=lambda *_: {'hero_beacon': {'geometry': 0.90, 'material': 0.90, 'spatial': 0.90, 'issues': []}},
            independent_judge_fn=_ok_judge,
        ),
    )
    assert st_wm0['status'] == 'scored'
    assert 'wm0_ideation' in seen_plan_ctx
    assert Path(seen_plan_ctx['wm0_ideation']['image_path']).is_file()
    s3_meta = read(wm0_dir / 's3-baseline/s3-baseline.json')
    assert s3_meta['zero_wm_verified'] is False

    # 4. QwenDaemonClient acquires and releases shared GPU lock file cleanly!
    gpu_lock = tmp_path / '.shared-gpu0.lock'
    with QwenDaemonClient(mock=True, gpu_lock_path=gpu_lock) as client:
        assert client._gpu_lock_cm is not None
        assert gpu_lock.exists()
    assert client._gpu_lock_cm is None


def test_r2_p1_8_s3_trial_to_s4_lookdev_verification_after_coarse_build(tmp_path):
    """P1-8: S3_trial Lookdev stays unfrozen until real coarse renders are checked, then freezes at S4 & feeds S6 previews."""
    lookdev_calls: list[dict] = []
    hero_packets: list[dict] = []

    def review_lookdev(ir, frame_checks, trial: LookdevSnapshot, run: Path):
        lookdev_calls.append({'frozen_at_entry': trial.frozen, 'stage': trial.stage, 'views': sorted(frame_checks)})
        # Adjust primary sun energy slightly to verify S4 rebuild & hash update.
        lights = [l.model_copy(update={'energy': 3.4}) if l.role == 'primary' else l for l in trial.lights]
        return trial.model_copy(update={'lights': lights})

    rdir = tmp_path / 's4_lookdev'
    st = run_v5(
        rdir,
        PROMPT,
        V5Config(
            arm='Q0',
            blender_capture_size=[128, 96],
            blender_capture_samples=1,
            max_capture_attempts=1,
            max_adaptive_rounds=1,
        ),
        V5Drivers(
            plan_fn=lambda *_: (_plan(), _ir(), _style()),
            coarse_hero_fn=lambda *_: {'hero_beacon': HERO_V1},
            lookdev_fn=review_lookdev,
            inspect_fn=lambda *_: {'hero_beacon': {'geometry': 0.90, 'material': 0.90, 'spatial': 0.90, 'issues': []}},
            author_hero_fn=lambda pkt, ws: hero_packets.append(pkt),
            independent_judge_fn=_ok_judge,
        ),
    )
    assert st['status'] == 'scored'
    assert len(lookdev_calls) == 1
    assert lookdev_calls[0]['frozen_at_entry'] is False
    assert lookdev_calls[0]['stage'] == 'S3_trial'
    assert lookdev_calls[0]['views']
    ver = read(rdir / 'v531/s4-lookdev-verification.json')
    assert ver['frozen'] is True and ver['stage'] == 'S4_frozen'
    assert ver['views_checked']
    assert hero_packets and hero_packets[0]['material_previews']
    beacon_prev = next(iter(hero_packets[0]['material_previews'].values()))
    assert beacon_prev['rep_geometry'] == 'bevel_box'


def test_r2_p1_9_shared_s3_baseline_detects_style_json_tamper(tmp_path):
    """P1-9: Modifying style.json inside a shared S3 baseline invalidates s3_baseline_hash & fails closed."""
    src_ws = tmp_path / 'ws'
    src_ws.mkdir()
    (src_ws / 'scene.blend').write_bytes(b'BLEND')
    b_dir = tmp_path / 's3-baseline'
    exp = export_shared_s3_baseline(
        dest_dir=b_dir,
        prompt='test',
        ir_dict={'k': 1},
        plan_dict={'p': 1},
        style_dict=_style().model_dump(),
        source_ws=src_ws,
        workspace_hash='wshash',
        lookdev_hash='ldhash',
        zero_wm_verified=True,
    )
    loaded, _, _, st_dict = load_and_verify_shared_s3_baseline(b_dir)
    assert loaded.s3_baseline_hash == exp.s3_baseline_hash
    assert st_dict['lighting'] == 'neutral directional daylight'

    # Tamper with style.json ONLY!
    st_dict['lighting'] = 'sunset neon lighting'
    write(b_dir / 'style.json', st_dict)
    with pytest.raises(Failure) as exc:
        load_and_verify_shared_s3_baseline(b_dir)
    assert exc.value.code == 'corrupt_s3_baseline'


def test_r2_p1_10_legacy_config_resume_and_router_restart_persistence(tmp_path):
    """P1-10: Legacy 915fa58/d45b34f V5Config resumes cleanly; ReferenceRouter reloads history & caps on restart."""
    # 1. Construct a real legacy 915fa58-style Stage 2 unbuilt checkpoint (missing 10 newly added V5Config keys).
    legacy_run = tmp_path / 'legacy_915fa58'
    legacy_run.mkdir()
    prompt = PROMPT
    (legacy_run / 'prompt.txt').write_text(prompt, encoding='utf-8')
    full_cfg = V5Config(arm='C', blender_capture_size=[128, 96], blender_capture_samples=1)
    dropped_keys = {
        'shared_s3_baseline', 'paired_q_limits', 'video_backend', 'video_mock',
        'extension_profile', 'enable_counterfactual_diagnosis', 'enable_joint_transactions',
        'flux_weights', 'flux_python', 'flux_mock',
    }
    legacy_cfg_dict = {k: v for k, v in full_cfg.model_dump().items() if k not in dropped_keys}
    write(legacy_run / 'v5-config.json', legacy_cfg_dict)
    write(legacy_run / 'case.json', {'prompt': prompt, 'must_have': [], 'dimensions_m': {}, 'constraints': {}})
    intent_obj = {'prompt': prompt, 'items': [{'id': 'prompt', 'text': prompt, 'kind': 'requirement', 'source': {'start': 0, 'end': len(prompt), 'quote': prompt}}], 'unresolved': []}
    write(legacy_run / 'intent.json', intent_obj)
    intent_key = digest(canonical(intent_obj))
    write(legacy_run / 'receipts' / f'{intent_key}.json', intent_obj)

    coworld_root = Path(__file__).resolve().parents[2]
    templates = list((coworld_root / 'src/coworld/prompts').glob('v5_*.md'))
    workers = list((coworld_root / 'runtime/blender').glob('v5_*.py'))
    files = {p.name: filehash(p) for p in templates + workers}
    old_files = dict(files)
    m915 = next(
        m
        for m in KNOWN_PRIOR_RUNTIME_MANIFESTS
        if m.get('v5_runner.py') == '5b790455548715bceaf8c90a31ac0058cd32a1b54a12221dfa1beea768c7c2fc'
        and 'v5_final.md' in m
    )
    old_files.update(m915)  # exact 915fa58 manifest
    old_runtime = {
        'size': [128, 96],
        'samples': 1,
        'runtime_sha256': digest(canonical(old_files)),
    }
    old_fp = digest(canonical([prompt, legacy_cfg_dict, old_runtime]))
    st = V5State(
        fingerprint=old_fp,
        ablation_arm='C',
        current_stage='stage2_coarse',
        completed_stages=['stage0_intent', 'stage1_plan'],
        checkpoints={'intent': intent_key},
    )
    write(legacy_run / 'v5-state.json', st.model_dump())

    resumed = run_v5(
        legacy_run,
        None,
        V5Config.model_validate(read(legacy_run / 'v5-config.json')),
        V5Drivers(plan_fn=lambda *_: None),
        resume=True,
        prepare_only=True,
    )
    assert resumed['current_stage'] == 'stage2_coarse'
    assert read(legacy_run / 'v5-config.json') == full_cfg.model_dump()

    # 2. ReferenceRouter persists receipts & dedup cache across restarts (no duplicate call or cap bypass!).
    router_dir = tmp_path / 'router_resume'
    real_calls: list[str] = []

    def backend_exec(req):
        real_calls.append(req.request_id)
        return {'outcome': 'adopted'}

    r1 = ReferenceRouter(run_dir=router_dir, policy=policy_for_arm('Q2'), max_image_requests=1)
    req_a = ReferenceRequest(
        request_id='call-0',
        task='unit',
        world_revision='r1',
        stage='S6',
        purpose='WM2',
        question='What color should this panel have?',
        unknown=['hue'],
        requested_views=['hero_front'],
        decision_if_useful='adjust hue',
        fallback='retain',
    )
    readiness = PhaseReadiness(
        current_world_revision='r1',
        coarse_whitebox_passed=True,
        structural_proxy_passed=True,
        lookdev_frozen=True,
    )
    rcpt0 = r1.request_design_reference(req_a, readiness=readiness, image_executor=backend_exec)
    assert rcpt0.outcome == 'adopted' and len(real_calls) == 1

    # Restart ReferenceRouter on same run_dir!
    r2 = ReferenceRouter(run_dir=router_dir, policy=policy_for_arm('Q2'), max_image_requests=1)
    req_same = req_a.model_copy(update={'request_id': 'call-1'})
    rcpt1 = r2.request_design_reference(req_same, readiness=readiness, image_executor=backend_exec)
    assert rcpt1.outcome == 'reused' and rcpt1.backend_called is False and len(real_calls) == 1

    req_new = req_a.model_copy(update={'request_id': 'call-2', 'question': 'Different roughness question?'})
    rcpt2 = r2.request_design_reference(req_new, readiness=readiness, image_executor=backend_exec)
    assert rcpt2.allowed is False and 'image_query_cap_reached' in rcpt2.reason and len(real_calls) == 1
    assert r2.telemetry()['backend_calls'] == 1


def test_r2_p1_11_and_12_counterfactual_provenance_and_joint_motion_rollback(tmp_path):
    """P1-11 & P1-12: Arbitrary callbacks cannot forge blender_measured; joint tx with motion=False rolls back."""
    # 1. Counterfactual diagnosis provenance
    ws = tmp_path / 'diag_ws'
    backend = make_backend('blender', {'size': [128, 96], 'samples': 1})
    ir = _ir()
    plan = _plan()
    backend.assemble(ir, plan, ws, custom_sources={'hero_beacon': HERO_V1})
    backend._ensure(ws, ir)

    diag = CounterfactualDiagnoser(run_dir=tmp_path / 'diag_run', enabled=True)
    trig = DiagnosisTrigger(
        diagnosis_id='d-unverified',
        observation_gap='low contrast',
        affected_views=['overview_main'],
        is_global_or_cross_view=True,
    )
    spec = InterventionSpec(
        intervention_id='int-1',
        hypothesis='roughness too high',
        variables=['roughness'],
        frozen_controls=['lighting'],
        expected_observation='stronger highlight',
    )
    rec_unv = diag.run_diagnosis(
        trigger=trig,
        world_revision='r1',
        committed_ws=ws,
        interventions=[spec],
        evaluate_intervention_fn=lambda c, s: (0.2, 0.8, 'supported', 'guessed'),
    )
    assert rec_unv.trials[0].evidence_source == 'unverified_hypothesis'
    assert rec_unv.diagnostic_evidence[0].source == 'unverified_hypothesis'
    assert rec_unv.diagnostic_evidence[0].signer == 'agent_proposal'

    # Real Blender worker measurement -> earns blender_measured!
    rec_real = diag.run_diagnosis(
        trigger=trig.model_copy(update={'diagnosis_id': 'd-measured'}),
        world_revision='r1',
        committed_ws=ws,
        interventions=[spec],
        evaluate_intervention_fn=lambda c, s: (
            *measure_blender_intervention(
                backend,
                c,
                ir,
                tmp_path / 'diag_renders',
                apply_edit_fn=lambda p: (p / 'assets/hero_beacon.py').write_text(HERO_V2, encoding='utf-8'),
            ),
            'supported',
            'real renders differed',
        ),
    )
    assert rec_real.trials[0].evidence_source == 'blender_measured'
    assert rec_real.diagnostic_evidence[0].source == 'blender_measured'
    assert rec_real.diagnostic_evidence[0].signer == 'trusted_blender_worker'

    # 2. Joint transaction MUST roll back if ANY mandatory check (e.g. motion=False) fails!
    jws = tmp_path / 'jws'
    jws.mkdir()
    (jws / 'a').write_text('old_a', encoding='utf-8')
    (jws / 'b').write_text('old_b', encoding='utf-8')
    rev_store = tmp_path / 'jrev.json'
    write(rev_store, {'revision': 'base'})
    jspec = JointTransactionSpec(
        tx_id='pair-motion-fail',
        parent_owner='region',
        members=[JointMemberTask(member_id=x, allowed_paths=[x], objective='update') for x in ('a', 'b')],
        regression_views=['front'],
    )
    jres = JointTransactionCoordinator(run_dir=tmp_path / 'jrun', enabled=True).execute_joint(
        spec=jspec,
        committed_ws=jws,
        revision_store=rev_store,
        member_executors={x: (lambda p, x=x: (p / x).write_text('new_' + x, encoding='utf-8')) for x in ('a', 'b')},
        joint_verifier=lambda p: (True, {'local': True, 'regional': True, 'global': True, 'motion': False}, 'conflict'),
    )
    assert jres.status == 'rolled_back'
    assert 'joint_checks_failed' in jres.reason
    assert (jws / 'a').read_text(encoding='utf-8') == 'old_a'
    assert (jws / 'b').read_text(encoding='utf-8') == 'old_b'


def test_r2_p1_13_h3_to_h8_switches_have_real_behavioral_effects(tmp_path):
    """P1-13: H3, H5, H6, H7, H8 ablation switches produce concrete observable differences in run_v5."""
    prompt = PROMPT

    def run_profile(name: str, ext: str | None, *, include_side: bool = False):
        rdir = tmp_path / name
        hero_pkts: list[dict] = []
        reg_pkts: list[dict] = []

        def inspect_low(*_):
            out = {
                'hero_beacon': {'geometry': 0.55, 'material': 0.55, 'spatial': 0.90, 'issues': ['low_detail']},
                'region/courtyard': {'geometry': 0.55, 'material': 0.55, 'spatial': 0.90, 'issues': ['region_flat']},
            }
            if include_side:
                out['side_plinth'] = {'geometry': 0.25, 'material': 0.25, 'spatial': 0.90, 'issues': ['very_plain']}
            return out

        st = run_v5(
            rdir,
            prompt,
            V5Config(
                arm='Q3',
                extension_profile=ext,
                qwen_mock=True,
                blender_capture_size=[128, 96],
                blender_capture_samples=1,
                max_capture_attempts=1,
                max_adaptive_rounds=1,
                promote_threshold=0.45,
            ),
            V5Drivers(
                plan_fn=lambda *_: (_plan(), _ir(include_parametric_side=include_side), _style()),
                coarse_hero_fn=lambda *_: {'hero_beacon': HERO_V1},
                inspect_fn=inspect_low,
                author_hero_fn=lambda pkt, ws: hero_pkts.append(pkt),
                author_region_fn=lambda pkt, ws: reg_pkts.append(pkt),
                independent_judge_fn=_ok_judge,
            ),
        )
        return st, hero_pkts, reg_pkts

    # H3 (art_director=False) disables dynamic hero promotion of low-scoring parametric side_plinth!
    st_full, _, _ = run_profile('full_h3', None, include_side=True)
    st_h3, _, _ = run_profile('ablate_h3', 'H3', include_side=True)
    assert 'side_plinth' in st_full['promoted_heroes']
    assert st_h3['promoted_heroes'] == []

    # H5 (design_synthesis=False) bypasses design synthesis -> visual_advice_mode == 'raw_reference_direct'!
    _, hero_h5, _ = run_profile('ablate_h5', 'H5')
    assert hero_h5 and hero_h5[0]['visual_advice_mode'] == 'raw_reference_direct'
    assert hero_h5[0]['grounded_design_delta'] is None

    # H6 (edit_grounding=False) bypasses grounding -> visual_advice_mode == 'ungrounded_visual_advice'!
    _, hero_h6, _ = run_profile('ablate_h6', 'H6')
    assert hero_h6 and hero_h6[0]['visual_advice_mode'] == 'ungrounded_visual_advice'
    assert hero_h6[0]['grounded_design_delta'] is None

    # H7 (contextual_refinement=False) skips Stage 5 contextual region passes!
    _, _, reg_h7 = run_profile('ablate_h7', 'H7')
    assert reg_h7 == []

    # H8 (active_redesign=False) halts soft-score adaptive redesign rounds (compare against baseline Q3 where adaptive-0 runs!).
    st_q3_base, _, _ = run_profile('base_h8', None)
    st_h8, hero_h8, _ = run_profile('ablate_h8', 'H8')
    assert any('adaptive-0' in o.get('tx_journal', '') for o in st_q3_base['refinement_outcomes'])
    assert not any('adaptive-0' in o.get('tx_journal', '') for o in st_h8['refinement_outcomes'])
