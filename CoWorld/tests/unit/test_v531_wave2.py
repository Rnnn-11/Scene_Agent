"""CoWorld V5.3.1 Wave 2 acceptance tests (Q0-Q3 active routing, G2/G3 grounding, paired S3, single-GPU video).

Covers every Wave 2 checklist item from CoWorld/docs/CoWorld-V5.3.1.md Section 11.3 & 11.5:
1. ReferenceRouter: authorized vs unauthorized requests, phase gates (WM0-WM3), vague question
   rejection, stale revision rejection, within-run dedup/reuse, E2/E3 first-frame isolation,
   backend unavailability (`capability_missing`) without silent switch.
2. G2/G3 grounding & 3-state provenance: rejects forged `blender_measured` / `approved_constraint`,
   rejects unknown target or missing G3 component, rejects stale revision/lookdev, traces real
   query -> G2/G3 design -> 3D edit -> Blender gate -> retained commit in SQLite + JSON.
3. Single-GPU SolarRenderer & WorldRender adapters under shared GPU device lock (E2 vs E3).
4. Real end-to-end paired Q0 / Q1 / Q2 / Q3 suite in real local Blender sharing ONE verified
   neutral S3 baseline & identical `paired_q` limits, audited via `audit_paired_q_runs`.
"""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from coworld.cli import parser as cli_parser
from coworld.guidance import (
    PhaseReadiness,
    ProposedDesignDelta,
    ReferenceRequest,
    ReferenceRouter,
    SingleGPUVideoAdapter,
    SingleGPUVideoConfig,
    ground_design_proposal,
)
from coworld.ledger import Ledger
from coworld.optimization.hero_refine import BlindABVerdict
from coworld.scene_records import Acceptance, Region, ScenePlan
from coworld.v5 import (
    PairedQLimits,
    V5Config,
    V5Drivers,
    audit_paired_q_runs,
    default_scheduled_manifest,
    load_and_verify_shared_s3_baseline,
    policy_for_arm,
    run_v5,
)
from coworld.workspace import Failure, read
from coworld.world.ir import Prototype, RecursiveNode, WorldIR
from coworld.world.lookdev import default_lookdev
from coworld.world.snapshot import EvidenceRecord
from coworld.world.style import StyleBible


def _plan():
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
                text='scene builds and reopens cleanly',
                intent_ids=['i1'],
                method='native_reopen',
                hard=True,
                phase='both',
            )
        ],
    )


def _style():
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
    mat = bpy.data.materials.new('TowerV1')
    mat.use_nodes = True
    mat.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (0.45, 0.45, 0.45, 1.0)
    obj.data.materials.append(mat)
    for col in list(obj.users_collection):
        col.objects.unlink(obj)
    collection.objects.link(obj)
    return anchor
"""

HERO_V2 = HERO_V1.replace('(0.45, 0.45, 0.45, 1.0)', '(0.88, 0.28, 0.22, 1.0)')


def _ir():
    s4 = default_lookdev().freeze_at_s4()
    return WorldIR(
        style='photoreal',
        environment={'lookdev': s4.model_dump()},
        prototypes=[
            Prototype(
                id='hero_beacon',
                authoring_mode='hero_code',
                category='structure',
                brief='Primary architectural beacon',
                checks=['grounded'],
            )
        ],
        nodes=[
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
        ],
    )


# ---------------------------------------------------------------------------
# 1. ReferenceRouter Permissions, Anti-Loop, Dedup, E2/E3 & Backend Unavailable
# ---------------------------------------------------------------------------

def test_reference_router_permissions_dedup_stale_e2_and_missing_backend(tmp_path):
    manifest = default_scheduled_manifest(['overview_main'])
    readiness_s4 = PhaseReadiness(
        current_world_revision='r010',
        coarse_whitebox_passed=True,
        structural_proxy_passed=True,
        lookdev_frozen=True,
    )

    # 1a. Vague question rejected at schema level.
    with pytest.raises(ValueError, match='decision-changing'):
        ReferenceRequest(
            request_id='rq-vague',
            task='beacon_01',
            world_revision='r010',
            stage='S6',
            purpose='WM2',
            question='make it prettier',
            unknown=['detail'],
            requested_views=['hero_front'],
            decision_if_useful='change facade',
            fallback='keep current',
        )

    def _req(rid, *, purpose='WM2', stage='S6', trigger='active', slot=None, modality='image',
             rev='r010', first_frame=None, defect=None, src_img=None):
        return ReferenceRequest(
            request_id=rid,
            task='beacon_01',
            world_revision=rev,
            stage=stage,
            purpose=purpose,
            trigger_kind=trigger,
            scheduled_slot_id=slot,
            question='How should the cornice and upper stone reveal terminate at the corner?',
            known=['envelope', 'stone_scale'],
            unknown=['cornice_profile'],
            already_checked=['hero_front'],
            requested_modality=modality,
            requested_views=['hero_front', 'hero_side'],
            preserve=['footprint', 'clearances'],
            decision_if_useful='Update cornice bevel and cap geometry',
            fallback='Keep chamfered coping',
            first_frame_ref=first_frame,
            concrete_defect=defect,
            source_image_ref=src_img,
            exported_conditions=['rgb', 'depth_exr', 'instance_mask'],
        )

    # 1b. Q0 denies everything.
    r_q0 = ReferenceRouter(run_dir=tmp_path / 'q0', policy=policy_for_arm('Q0'))
    rc0 = r_q0.request_design_reference(_req('rq-q0'), readiness=readiness_s4)
    assert not rc0.allowed and rc0.outcome == 'denied'

    # 1c. Q1 allows scheduled manifest slot, denies active request.
    r_q1 = ReferenceRouter(run_dir=tmp_path / 'q1', policy=policy_for_arm('Q1'), scheduled_manifest=manifest)
    rc1_bad = r_q1.request_design_reference(_req('rq-q1-act', trigger='active'), readiness=readiness_s4)
    assert not rc1_bad.allowed and 'scheduled_policy_Q1' in rc1_bad.reason
    rc1_ok = r_q1.request_design_reference(
        _req('rq-q1-sched', trigger='scheduled', slot='sched_wm2_hero'),
        readiness=readiness_s4,
        image_executor=lambda _r: {
            'backend_name': 'qwen_image_edit',
            'sent': ['rgb', 'prompt'],
            'accepted': ['rgb', 'prompt'],
            'consumption_verified': ['rgb', 'prompt'],
            'outcome': 'adopted',
        },
    )
    assert rc1_ok.allowed and rc1_ok.backend_called and rc1_ok.outcome == 'adopted'
    # Local depth_exr export was NOT claimed as consumption_verified!
    assert 'depth_exr' in rc1_ok.exported and 'depth_exr' not in rc1_ok.consumption_verified

    # 1d. Q2 denies pre-scheduled query, allows active query, deduplicates identical repeat within run!
    r_q2 = ReferenceRouter(run_dir=tmp_path / 'q2', policy=policy_for_arm('Q2'), scheduled_manifest=manifest)
    rc2_sched = r_q2.request_design_reference(
        _req('rq-q2-sched', trigger='scheduled', slot='sched_wm2_hero'), readiness=readiness_s4
    )
    assert not rc2_sched.allowed and 'active_policy_Q2' in rc2_sched.reason

    calls = {'n': 0}

    def img_exec(_r):
        calls['n'] += 1
        return {
            'backend_name': 'qwen_image_edit',
            'sent': ['rgb', 'prompt'],
            'accepted': ['rgb', 'prompt'],
            'consumption_verified': ['rgb', 'prompt'],
            'outcome': 'adopted',
        }

    rc2_a = r_q2.request_design_reference(_req('rq-q2-a'), readiness=readiness_s4, image_executor=img_exec)
    rc2_dup = r_q2.request_design_reference(_req('rq-q2-dup'), readiness=readiness_s4, image_executor=img_exec)
    assert rc2_a.outcome == 'adopted' and calls['n'] == 1
    assert rc2_dup.outcome == 'reused' and not rc2_dup.backend_called and calls['n'] == 1
    assert rc2_dup.reused_from_request_id == 'rq-q2-a'

    # 1e. Phase gates: WM1 before S3 whitebox, WM3 without concrete defect, stale revision, S11 judge ban.
    not_ready = PhaseReadiness(current_world_revision='r010', coarse_whitebox_passed=False, structural_proxy_passed=False)
    assert not r_q2.request_design_reference(_req('rq-wm1-early', purpose='WM1', stage='S3'), readiness=not_ready).allowed
    assert r_q2.request_design_reference(_req('rq-wm3-nodef', purpose='WM3', stage='S10'), readiness=readiness_s4).outcome == 'not_triggered'
    assert not r_q2.request_design_reference(_req('rq-stale', rev='r009'), readiness=readiness_s4).allowed
    in_judge = PhaseReadiness(current_world_revision='r010', coarse_whitebox_passed=True, structural_proxy_passed=True, in_independent_final_judge=True)
    assert not r_q2.request_design_reference(_req('rq-judge'), readiness=in_judge).allowed

    # 1f. Backend missing -> capability_missing (no silent switch).
    rc_miss = r_q2.request_design_reference(_req('rq-nobackend', stage='S7', purpose='WM3', defect='flat_trim', src_img='/tmp/x.png'), readiness=readiness_s4, image_executor=None)
    assert rc_miss.outcome == 'capability_missing' and not rc_miss.allowed

    # 1g. E2 video-only rejects image AND rejects video with generated first_frame_ref!
    r_e2 = ReferenceRouter(run_dir=tmp_path / 'e2', policy=policy_for_arm('E2', allow_video=True))
    assert not r_e2.request_design_reference(_req('rq-e2-img', modality='image'), readiness=readiness_s4).allowed
    assert not r_e2.request_design_reference(
        _req('rq-e2-ff', modality='video', first_frame='/tmp/anchor.png'), readiness=readiness_s4
    ).allowed
    rc_e2_ok = r_e2.request_design_reference(
        _req('rq-e2-vid', modality='video', first_frame=None),
        readiness=readiness_s4,
        video_executor=lambda _r: {
            'backend_name': 'solar_single_gpu',
            'sent': ['structure_video', 'prompt'],
            'accepted': ['structure_video', 'prompt'],
            'consumption_verified': ['structure_video', 'prompt'],
            'used_first_frame': False,
            'outcome': 'adopted',
        },
    )
    assert rc_e2_ok.allowed and rc_e2_ok.used_first_frame is False


# ---------------------------------------------------------------------------
# 2. G2/G3 Grounding, 3-State Provenance Anti-Forgery & Stale Rejection
# ---------------------------------------------------------------------------

def test_g2_g3_grounding_rejects_forged_provenance_bad_target_and_stale_ref(tmp_path):
    ir = _ir()
    r = ReferenceRouter(run_dir=tmp_path / 'gr', policy=policy_for_arm('Q2'))
    readiness = PhaseReadiness(current_world_revision='r020', coarse_whitebox_passed=True, structural_proxy_passed=True)
    rcpt = r.request_design_reference(
        ReferenceRequest(
            request_id='rq-g3-01',
            task='beacon_01',
            world_revision='r020',
            stage='S6',
            purpose='WM2',
            question='How should the upper cornice recess be articulated?',
            unknown=['recess_depth'],
            requested_views=['hero_front'],
            decision_if_useful='Add stepped stone recess',
            fallback='Keep flat face',
        ),
        readiness=readiness,
        image_executor=lambda _r: {'backend_name': 'qwen_image_edit', 'outcome': 'adopted'},
    )

    # 2a. Forging blender_measured fails with forged_provenance!
    with pytest.raises(Failure) as e_forge:
        ground_design_proposal(
            ProposedDesignDelta(
                design_id='d-forge',
                request_id=rcpt.request_id,
                source_world_revision='r020',
                target_node_id='beacon_01',
                scope='G3',
                component='upper_cornice',
                decision='Add recess',
                next_check='l4_mesh',
                submitted_evidence=[{'source': 'blender_measured', 'ref': 'fake/m1', 'value': 0.25}],
            ),
            ir=ir,
            receipt=rcpt,
            current_world_revision='r020',
        )
    assert e_forge.value.code == 'forged_provenance'

    # 2b. Unknown target or G3 without component fails with invalid_grounding!
    with pytest.raises(Failure) as e_bad_tgt:
        ground_design_proposal(
            ProposedDesignDelta(
                design_id='d-badtgt',
                request_id=rcpt.request_id,
                source_world_revision='r020',
                target_node_id='ghost_object',
                scope='G2',
                decision='Add recess',
                next_check='l4_mesh',
            ),
            ir=ir,
            receipt=rcpt,
            current_world_revision='r020',
        )
    assert e_bad_tgt.value.code == 'invalid_grounding'

    with pytest.raises(Failure) as e_nocomp:
        ground_design_proposal(
            ProposedDesignDelta(
                design_id='d-nocomp',
                request_id=rcpt.request_id,
                source_world_revision='r020',
                target_node_id='beacon_01',
                scope='G3',
                component=None,
                decision='Add recess',
                next_check='l4_mesh',
            ),
            ir=ir,
            receipt=rcpt,
            current_world_revision='r020',
        )
    assert e_nocomp.value.code == 'invalid_grounding'

    # 2c. Stale revision or changed lookdev hash fails with stale_reference!
    with pytest.raises(Failure) as e_stale:
        ground_design_proposal(
            ProposedDesignDelta(
                design_id='d-stale',
                request_id=rcpt.request_id,
                source_world_revision='r020',
                source_lookdev_hash='ld_old',
                target_node_id='beacon_01',
                scope='G2',
                decision='Add recess',
                next_check='l4_mesh',
            ),
            ir=ir,
            receipt=rcpt,
            current_world_revision='r020',
            current_lookdev_hash='ld_new',
        )
    assert e_stale.value.code == 'stale_reference'

    # 2d. Valid G3 design citing trusted measurement + unverified hypothesis passes cleanly!
    trusted_m = EvidenceRecord(
        ref='r020/wall_plane',
        source='blender_measured',
        scene_type='committed',
        world_revision='r020',
        target_id='beacon_01',
        metric='wall_width_m',
        value=2.0,
        signer='trusted_blender_worker',
    )
    design = ground_design_proposal(
        ProposedDesignDelta(
            design_id='d-ok',
            request_id=rcpt.request_id,
            source_world_revision='r020',
            source_lookdev_hash='ld_cur',
            target_node_id='beacon_01',
            scope='G3',
            component='upper_cornice',
            decision='Carve 0.12m stone cornice reveal',
            proposed_variables={'reveal_depth_m': 0.12},
            next_check='l4_mesh_and_ab',
            submitted_evidence=[
                {'source': 'blender_measured', 'ref': 'r020/wall_plane', 'signer': 'trusted_blender_worker'},
                {'source': 'unverified_hypothesis', 'ref': 'hyp/reveal', 'metric': 'reveal_depth_m', 'value': 0.12},
            ],
        ),
        ir=ir,
        receipt=rcpt,
        current_world_revision='r020',
        current_lookdev_hash='ld_cur',
        trusted_measured_refs={'r020/wall_plane': trusted_m},
    )
    assert design.scope == 'G3' and design.component == 'upper_cornice'
    assert {e.source for e in design.evidence} == {'blender_measured', 'unverified_hypothesis'}


# ---------------------------------------------------------------------------
# 3. Single-GPU SolarRenderer & WorldRender Adapters + Shared GPU Lock
# ---------------------------------------------------------------------------

def test_single_gpu_video_adapters_solar_and_worldrender_e2_vs_e3(tmp_path):
    struct_mp4 = tmp_path / 'structure.mp4'
    struct_mp4.write_bytes(b'fake_struct_mp4')
    anchor_png = tmp_path / 'anchor.png'
    Image.fromarray(np.full((64, 64, 3), 128, dtype=np.uint8)).save(anchor_png)
    lock_file = tmp_path / '.gpu0.lock'

    solar = SingleGPUVideoAdapter(
        SingleGPUVideoConfig(
            backend='solar_single_gpu',
            offload_blocks=16,
            gpu_lock_path=str(lock_file),
            mock=True,
        )
    )
    # Verify exact single-GPU command flags (E2 omits --first, E3 passes --first)
    argv_e2, env_e2, sent_e2 = solar.build_command(
        structure_video=struct_mp4, prompt_file=tmp_path / 'p.txt', out_dir=tmp_path / 'e2_out', first_frame=None
    )
    assert '--first' not in argv_e2 and 'first_frame' not in sent_e2
    assert env_e2['HF_HUB_OFFLINE'] == '1' and env_e2['OMNI_CPU_OFFLOAD'] == '1'
    assert env_e2['PYTORCH_CUDA_ALLOC_CONF'] == 'expandable_segments:True'

    argv_e3, _, sent_e3 = solar.build_command(
        structure_video=struct_mp4, prompt_file=tmp_path / 'p.txt', out_dir=tmp_path / 'e3_out', first_frame=anchor_png
    )
    assert '--first' in argv_e3 and 'first_frame' in sent_e3

    # Offline mock execution under shared GPU lock
    rc_e2 = solar.generate(structure_video=struct_mp4, prompt='limestone tower', out_dir=tmp_path / 'e2_run', first_frame=None)
    rc_e3 = solar.generate(structure_video=struct_mp4, prompt='limestone tower', out_dir=tmp_path / 'e3_run', first_frame=anchor_png)
    assert rc_e2.mode == 'offline_mock' and not rc_e2.used_first_frame and rc_e2.external_media_api_cost == 0.0
    assert rc_e3.mode == 'offline_mock' and rc_e3.used_first_frame and rc_e3.first_frame_sha256 is not None

    # WorldRender adapter command check + mock execution
    wr = SingleGPUVideoAdapter(
        SingleGPUVideoConfig(
            backend='worldrender_single_gpu',
            repo_dir='/tmp/WorldRender',
            control_lora='/dev/shm/wr.safetensors',
            sampler_lora='/dev/shm/dmad.safetensors',
            gpu_lock_path=str(lock_file),
            mock=True,
        )
    )
    depth_npy = tmp_path / 'depth.npy'
    depth_npy.write_bytes(b'depth')
    cams_npz = tmp_path / 'cameras.npz'
    cams_npz.write_bytes(b'cams')
    pfile = tmp_path / 'wr_prompt.txt'
    pfile.write_text('stone courtyard', encoding='utf-8')
    wr_argv, _, wr_sent = wr.build_command(
        structure_video=struct_mp4, prompt_file=pfile, out_dir=tmp_path / 'wr_out',
        first_frame=anchor_png, depth_path=depth_npy, cameras_path=cams_npz,
    )
    assert '--proxy' in wr_argv and '--depth' in wr_argv and '--cameras' in wr_argv
    assert {'structure_video', 'prompt', 'depth', 'cameras', 'first_frame'} <= set(wr_sent)
    wr_rc = wr.generate(
        structure_video=struct_mp4, prompt='stone courtyard', out_dir=tmp_path / 'wr_run',
        first_frame=anchor_png, depth_path=depth_npy, cameras_path=cams_npz,
    )
    assert wr_rc.backend_name == 'worldrender_single_gpu_mock' and Path(wr_rc.output_video).is_file()


# ---------------------------------------------------------------------------
# 4. Real End-to-End Paired Q0 / Q1 / Q2 / Q3 Suite + Shared S3 Baseline + Audit
# ---------------------------------------------------------------------------

def test_end_to_end_paired_q0_q1_q2_q3_shared_s3_baseline_and_trace(tmp_path):
    """Real Blender paired Q0-Q3 suite verifying shared S3 hash, paired_q limits, Q2 active trigger, Q1/Q3 manifest & trace."""
    # CLI supports all Wave 2 arms and flags.
    parsed = cli_parser().parse_args([
        'generate', '--v5', '--ablation', 'Q3', '--run', 'r_q3', '--prompt', 'test',
        '--shared-s3-baseline', '/tmp/s3', '--video-backend', 'worldrender_single_gpu', '--video-mock',
    ])
    assert parsed.ablation == 'Q3' and parsed.shared_s3_baseline == '/tmp/s3'
    assert parsed.video_backend == 'worldrender_single_gpu' and parsed.video_mock is True

    prompt = 'a neutral limestone courtyard with a tall central beacon'
    limits = PairedQLimits(
        max_inspection_rounds=4,
        max_repair_rounds=3,
        max_candidate_commits=3,
        max_adaptive_rounds=1,
        max_capture_attempts=1,
        max_failed_repairs=1,
        scheduled_manifest=default_scheduled_manifest(['overview_main']),
    )

    def ab_pick_red(left, right, _meta):
        def red_delta(paths):
            with Image.open(next(iter(paths.values()))) as im:
                arr = np.asarray(im.convert('RGB'), dtype=np.float32)
            return float(arr[..., 0].mean() - arr[..., 2].mean())

        winner = 'A' if red_delta(left) > red_delta(right) else 'B'
        return BlindABVerdict(
            winner=winner, accepted=True, gain=0.18, geometry=0.92, material=0.92, spatial=0.92
        )

    def author_hero(packet, cand_ws):
        (cand_ws / 'assets/hero_beacon.py').write_text(HERO_V2, encoding='utf-8')

    def active_query(*, ir, target_id, stage, router, readiness, daemon, video_adapter, lookdev_hash):
        node = next(n for n in ir.nodes if n.prototype_id == target_id)
        req = ReferenceRequest(
            request_id=f'rq-active-{target_id}',
            task=node.id,
            world_revision=readiness.current_world_revision,
            stage=stage,
            purpose='WM2',
            trigger_kind='active',
            question='How should the beacon facade color and masonry bands read under directional daylight?',
            known=['envelope', 'lookdev'],
            unknown=['surface_palette', 'masonry_banding'],
            already_checked=['hero_front'],
            requested_modality='image',
            requested_views=['hero_front'],
            preserve=['footprint', 'clearances'],
            decision_if_useful='Refine beacon facade material and finish',
            fallback='Keep neutral limestone finish',
        )
        rcpt = router.request_design_reference(
            req,
            readiness=readiness,
            image_executor=lambda _r: {
                'backend_name': 'qwen_image_edit',
                'sent': ['rgb', 'prompt'],
                'accepted': ['rgb', 'prompt'],
                'consumption_verified': ['rgb', 'prompt'],
                'outcome': 'adopted',
            },
        )
        prop = ProposedDesignDelta(
            design_id=f'design-active-{target_id}',
            request_id=rcpt.request_id,
            source_world_revision=readiness.current_world_revision,
            source_lookdev_hash=lookdev_hash,
            target_node_id=node.id,
            scope='G3',
            component='facade_surface',
            decision='Apply warm masonry finish verified by active WM2 query',
            next_check='l4_mesh_and_blind_ab',
        )
        return rcpt, prop

    def make_drivers():
        return V5Drivers(
            plan_fn=lambda p, brief, wd, ledger: (_plan(), _ir(), _style()),
            coarse_hero_fn=lambda cur_ir, cur_plan, p, wd, ledger: {'hero_beacon': HERO_V1},
            inspect_fn=lambda cur_ir, cap, wd, ledger: {
                'hero_beacon': {'geometry': 0.65, 'material': 0.60, 'spatial': 0.88, 'issues': ['plain_finish']},
            },
            author_hero_fn=author_hero,
            active_query_fn=active_query,
            ab_judge_fn=ab_pick_red,
            independent_judge_fn=lambda brief, views, dynamic: {
                'overall': 0.87,
                'passed': True,
                'findings': [{'index': 0, 'passed': True, 'evidence': 'Reopened beacon verified', 'views': [next(iter(views))]}],
            },
            backend_cfg={'size': [128, 96], 'samples': 2},
        )

    # 1. Run Q0 first -> exports verified neutral s3-baseline/
    q0_dir = tmp_path / 'run_Q0'
    cfg_q0 = V5Config(
        arm='Q0',
        paired_q_limits=limits.model_dump(),
        blender_capture_size=[128, 96],
        blender_capture_samples=2,
        max_capture_attempts=1,
        max_adaptive_rounds=1,
    )
    st_q0 = run_v5(q0_dir, prompt, cfg_q0, make_drivers())
    assert st_q0['status'] == 'scored'
    s3_dir = q0_dir / 's3-baseline'
    s3_obj, _, _, _ = load_and_verify_shared_s3_baseline(s3_dir)
    assert s3_obj.zero_wm_verified is True

    # 2. Fork Q1, Q2, Q3 from the EXACT SAME verified s3-baseline!
    arm_dirs = {'Q0': q0_dir}
    for arm in ('Q1', 'Q2', 'Q3'):
        rdir = tmp_path / f'run_{arm}'
        cfg = V5Config(
            arm=arm,
            shared_s3_baseline=str(s3_dir),
            paired_q_limits=limits.model_dump(),
            qwen_mock=True,
            blender_capture_size=[128, 96],
            blender_capture_samples=2,
            max_capture_attempts=1,
            max_adaptive_rounds=1,
        )
        st = run_v5(rdir, prompt, cfg, make_drivers())
        assert st['status'] == 'scored'
        arm_dirs[arm] = rdir

    # 3. Audit all 4 paired arms together!
    # Strict formal default MUST reject offline_mock & unaligned runs (fail-closed P0-5).
    strict_audit = audit_paired_q_runs(arm_dirs)
    assert strict_audit.valid_for_formal_comparison is False
    assert any('offline_mock_forbidden_in_formal_comparison' in v for v in strict_audit.violations)
    assert any('protocol_not_aligned' in v for v in strict_audit.violations)

    # With explicit offline-smoke opt-in, structural fairness, Q1==Q3 scheduled parity & isolation MUST pass!
    audit = audit_paired_q_runs(arm_dirs, allow_offline_mock=True, require_aligned=False)
    assert audit.valid_for_formal_comparison is True, audit.violations
    assert audit.shared_s3_hash == s3_obj.s3_baseline_hash
    assert audit.shared_limits_hash == limits.limits_hash()
    assert audit.q1_q3_manifest_match is True
    assert audit.hidden_views_isolated is True

    # Arm-specific query-policy invariants verified end-to-end (including exact Q1 == Q3 scheduled parity!):
    assert audit.per_arm['Q0']['wm_backend_calls'] == 0
    assert audit.per_arm['Q1']['wm_scheduled'] == 2 and audit.per_arm['Q1']['wm_active'] == 0
    assert audit.per_arm['Q2']['wm_scheduled'] == 0 and audit.per_arm['Q2']['wm_active'] >= 1
    assert audit.per_arm['Q3']['wm_scheduled'] == audit.per_arm['Q1']['wm_scheduled']
    assert audit.per_arm['Q3']['wm_active'] >= 1

    # Traceability verified in BOTH v531/reference-traces.json AND ledger.sqlite for Q2 & Q3!
    for arm in ('Q1', 'Q2', 'Q3'):
        traces_json = read(arm_dirs[arm] / 'v531/reference-traces.json')
        assert traces_json['count'] >= 1
        tr = traces_json['traces'][0]
        assert tr['retained_in_committed'] is True
        assert tr['reverify_gate_passed'] is True
        assert 'assets/hero_beacon.py' in tr['changed_files']
        sql_traces = Ledger(arm_dirs[arm] / 'ledger.sqlite').list_reference_traces()
        assert len(sql_traces) >= 1

    # Tampering with shared S3 baseline fails closed!
    (s3_dir / 's3-workspace/assets/hero_beacon.py').write_text('# tampered\n', encoding='utf-8')
    with pytest.raises(Failure) as e_tamper:
        load_and_verify_shared_s3_baseline(s3_dir)
    assert e_tamper.value.code == 'corrupt_s3_baseline'
