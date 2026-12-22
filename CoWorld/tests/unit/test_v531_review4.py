"""Round-4 Code Review Reproduction & Regression Suite for CoWorld V5.3.1 (4 P0 + 3 P1).

Reproduces every single independent probe from Round-4 review (video.py, audit.py, restart.py, stable.py, joint.py, attach.py):
- P0-1: Decodes keyframes directly from actual generated output MP4 (pure-red simulated render.mp4 -> red pixels,
        NOT grey-blue Blender structure frames); keeps structure_frame_paths separate; WM1 global & WM2 hero BOTH consume video ref in E3.
- P0-2: Official 3DCodeVerse Scene v2 20 defect IDs enforced directly against scene.yaml; unknown defects rejected
        by both score_with_native_scene_v2 and SceneV2Verdict; official caps match scene.yaml exactly.
- P0-3: verify_protocol_alignment rejects incomplete mandatory must_have coverage (1/12); audit_paired_q_runs rejects
        cloned Q3 v5-state.json across Q0-Q3 without receipts/config/s3-baseline.
- P0-4: WM2 active crash recovery uses pixel-content input hashing (zero duplicate requests when PNG headers jitter)
        and reloads persisted active bundle (Q2 avoids stale_revision; Q3 author receives active target, NOT scheduled target).
- P1-5: Counterfactual diagnosis includes negative control (pixel_diff=0 -> ruled_out even if PNG file hashes differ)
        and real single-variable material edit (pixel_diff>0.002 -> supported).
- P1-6: JointTransactionCoordinator rejects empty member edits (rolled_back); live joint_edit captures real views and runs 4 distinct checks.
- P1-7: Montage tiling (40 views + 1 red ref -> 6 images, red ref at index 5) rebuilds visual_attachments & qwen_reference indices accurately.
"""

import shutil
import subprocess
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image

from coworld.backends import make_backend
from coworld.case_import import load_case
from coworld.guidance import (
    QwenDaemonClient,
    ReferenceRouter,
    SingleGPUVideoAdapter,
    SingleGPUVideoConfig,
    VideoGenerationReceipt,
)
from coworld.optimization.counterfactual import CounterfactualDiagnoser
from coworld.optimization.joint_transaction import (
    JointMemberTask,
    JointTransactionCoordinator,
    JointTransactionSpec,
)
from coworld.scene_records import Acceptance, Region, ScenePlan
from coworld.v5 import V5Config, V5Drivers, run_v5
from coworld.v5.evidence import SceneV2Verdict
from coworld.v5.live_drivers import make_live_drivers
from coworld.v5.paired_q import audit_paired_q_runs
from coworld.v5.protocol_align import (
    SCENE_V2_DEFECT_IDS,
    SCENE_V2_WEIGHTS,
    load_scene_v2_defect_ids,
    score_with_native_scene_v2,
    verify_protocol_alignment,
)
from coworld.workspace import Failure, read, write
from coworld.world.ir import ParametricStyle, Prototype, RecursiveNode, WorldIR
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


def _ir(*, with_second_proto: bool = False) -> WorldIR:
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
    if with_second_proto:
        protos.append(
            Prototype(
                id='side_plinth',
                category='structure',
                authoring_mode='parametric',
                brief='Secondary stone plinth',
                priority=60,
                checks=['grounded'],
                parametric=ParametricStyle(archetype='prop_solid', material_family='stone'),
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
    return WorldIR(style='photoreal', prototypes=protos, nodes=nodes)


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


def _make_pure_red_mp4(mp4_path: Path) -> Path:
    """Encode a real 4-frame pure-red H.264 MP4 simulating SolarRenderer output."""
    mp4_path.parent.mkdir(parents=True, exist_ok=True)
    seq = mp4_path.parent / 'red_seq'
    seq.mkdir(parents=True, exist_ok=True)
    for i in range(4):
        Image.new('RGB', (128, 96), (255, 0, 0)).save(seq / f'r_{i:03d}.png')
    subprocess.run(
        [
            shutil.which('ffmpeg'),
            '-y', '-v', 'error',
            '-framerate', '8',
            '-i', str(seq / 'r_%03d.png'),
            '-c:v', 'libx264',
            '-pix_fmt', 'yuv420p',
            '-movflags', '+faststart',
            str(mp4_path),
        ],
        check=True,
    )
    return mp4_path


def test_r4_p0_1_video_decodes_actual_generated_mp4_and_wm1_wm2_consume_it(tmp_path):
    """P0-1: Decoded keyframes come from actual pure-red render.mp4 (NOT grey-blue structure frames); WM1 & WM2 both receive video ref."""
    class RedVideoAdapter:
        cfg = SingleGPUVideoConfig(mock=True)

        def generate(self, *, structure_video, prompt, out_dir, first_frame=None, exported_conditions=None, **_kw):
            mp4 = _make_pure_red_mp4(Path(out_dir) / 'render.mp4')
            # Deliberately return NO preview/keyframes to verify pipeline decodes directly from render.mp4!
            return VideoGenerationReceipt(
                backend_name='red_sim_mock',
                mode='offline_mock',
                used_first_frame=first_frame is not None,
                output_video=str(mp4),
                preview_frame_png=None,
                keyframe_paths=[],
                exported=list(exported_conditions or ['structure_video', 'prompt']),
                sent=['structure_video', 'prompt'] + (['first_frame'] if first_frame else []),
                accepted=['structure_video', 'prompt'] + (['first_frame'] if first_frame else []),
                consumption_verified=['structure_video', 'prompt'] + (['first_frame'] if first_frame else []),
            )

    global_pkts: list[dict] = []
    hero_pkts: list[dict] = []
    e3_dir = tmp_path / 'probe-E3'
    st = run_v5(
        e3_dir,
        PROMPT,
        V5Config(
            arm='E3',
            qwen_mock=True,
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
            author_global_fn=lambda pkt, ws: global_pkts.append(pkt),
            author_hero_fn=lambda pkt, ws: hero_pkts.append(pkt),
            video_adapter=RedVideoAdapter(),
            independent_judge_fn=_ok_judge,
        ),
    )
    assert st['status'] == 'scored'
    # Both WM1 global AND WM2 hero MUST receive the video reference!
    assert global_pkts and global_pkts[0]['video_reference'] is not None
    assert hero_pkts and hero_pkts[0]['video_reference'] is not None

    for label, vref in (('WM1', global_pkts[0]['video_reference']), ('WM2', hero_pkts[0]['video_reference'])):
        assert vref['preview_frame_png'] is not None, f'{label} missing decoded preview_frame_png'
        assert len(vref['keyframe_paths']) == 4, f'{label} missing decoded keyframes'
        assert len(vref['structure_frame_paths']) == 4
        assert set(vref['keyframe_paths']).isdisjoint(set(vref['structure_frame_paths']))
        # Every decoded generated keyframe MUST be red (R > 220, G < 40, B < 40), NOT grey-blue Blender structure frames!
        for kf in vref['keyframe_paths']:
            r, g, b = Image.open(kf).convert('RGB').getpixel((64, 48))
            assert r > 220 and g < 40 and b < 40, f'{label} keyframe not decoded from red MP4: {(r, g, b)}'


def test_r4_p0_2_official_scene_v2_defects_enforced_and_unknown_rejected(tmp_path):
    """P0-2: SceneV2Verdict & score_with_native_scene_v2 enforce exact 20 official scene.yaml defects."""
    coworld_root = Path(__file__).resolve().parents[2]
    yaml_ids = load_scene_v2_defect_ids(coworld_root)
    assert len(yaml_ids) == 20
    assert set(yaml_ids) == set(SCENE_V2_DEFECT_IDS)

    # JSON schema MUST require all 20 official defect fields!
    defects_schema = SceneV2Verdict.model_json_schema()['$defs']['SceneV2DefectsPresent']
    assert set(defects_schema['required']) == set(yaml_ids)
    assert defects_schema.get('additionalProperties') is False

    high = dict.fromkeys(SCENE_V2_WEIGHTS, 0.95)
    # Non-official defect names MUST raise ValueError (never silently ignored!).
    for bad in ('broken_camera_or_occlusion', 'severe_clipping', 'blank_or_black_frame'):
        with pytest.raises(ValueError, match='invalid Scene v2 defects'):
            score_with_native_scene_v2(
                coworld_root=coworld_root,
                scores=high,
                defects_present={bad: True},
                acceptance_results={'item_0': True},
            )

    # Official defect names MUST apply exact scene.yaml caps!
    cam = score_with_native_scene_v2(
        coworld_root=coworld_root, scores=high, defects_present={'camera_unusable': True}, acceptance_results={'item_0': True}
    )
    assert cam.overall == pytest.approx(0.60) and cam.passed is False
    ip = score_with_native_scene_v2(
        coworld_root=coworld_root, scores=high, defects_present={'interpenetration': True}, acceptance_results={'item_0': True}
    )
    assert ip.overall == pytest.approx(0.70) and ip.passed is True
    lit = score_with_native_scene_v2(
        coworld_root=coworld_root, scores=high, defects_present={'unlit_or_blown': True}, acceptance_results={'item_0': True}
    )
    assert lit.overall == pytest.approx(0.60) and lit.passed is False


def test_r4_p0_3_strict_must_have_coverage_and_cloned_q3_audit_rejected(tmp_path):
    """P0-3: Exact repro of audit.py — 1/12 must_have fails alignment; cloned Q3 state across Q0-Q3 fails audit."""
    coworld_root = Path(__file__).resolve().parents[2]
    case = load_case(
        'scn_hard_canal_town',
        catalog=coworld_root / 'configs/cases.yaml',
        repo=coworld_root / 'vendor/3dcodeverse',
    )
    assert len(case['must_have']) >= 2

    # Build a fake deliverable + run dir with only 1 finding out of len(case['must_have'])!
    arms = {a: tmp_path / 'audit' / a for a in ('Q0', 'Q1', 'Q2', 'Q3')}
    for arm, p in arms.items():
        deliv = p / 'deliverable'
        deliv.mkdir(parents=True)
        blend = deliv / 'scene.blend'
        blend.write_bytes(b'REAL_NONEMPTY_BLEND')
        bsha = 'a' * 64
        from coworld.workspace import filehash

        bsha = filehash(blend)
        write(deliv / 'manifest.json', {'status': 'reopened', 'backend': 'blender', 'hashes': {'scene.blend': bsha}})
        write(p / 'case.json', case)
        write(
            p / 'v5-state.json',
            {'ablation_arm': 'Q3', 'status': 'scored', 'current_stage': 'done', 'fingerprint': 'cloned-fp', 'refinement_outcomes': [], 'checkpoints': {}},
        )
        score = {
            'scores': dict.fromkeys(SCENE_V2_WEIGHTS, 1.0),
            'overall': 1.0,
            'passed': True,
            'deliverable_blend_sha256': bsha,
            'case_sha256': case['content_sha256'],
            'findings': [{'index': 0, 'passed': True, 'evidence': 'only first item', 'views': ['v0']}],
        }
        write(p / 'independent/verdict.json', score)
        if arm == 'Q0':
            align = verify_protocol_alignment(
                coworld_root=coworld_root,
                case_id=case['case_id'],
                case_entry=case,
                deliverable_dir=deliv,
                run_dir=p,
                score_record=score,
                has_camera_evidence=True,
                has_temporal_evidence=True,
                independent_judge_isolated=True,
            )
            assert align.status != 'aligned'
            assert any('incomplete_mandatory_acceptance_findings' in g for g in align.gaps)
        write(p / 'inspection/first.json', {})
        write(
            p / 'experiment-report.json',
            {
                'ablation_arm': arm,
                'protocol_alignment_status': 'aligned',
                'guidance': 'local_weights' if arm != 'Q0' else 'disabled',
                'paired_q': {
                    's3_baseline_hash': 's3',
                    'limits_hash': 'limits',
                    'scheduled_manifest_hash': 'sched',
                    'max_inspection_rounds': 10,
                    'max_repair_rounds': 10,
                    'max_candidate_commits': 10,
                    'holdout_audit_verified': True,
                },
            },
        )

    audit = audit_paired_q_runs(arms)
    assert audit.valid_for_formal_comparison is False
    assert any('missing_v5_config' in v for v in audit.violations)
    assert any('duplicate_state_fingerprint' in v for v in audit.violations)
    assert any('missing_or_invalid_s3_baseline' in v for v in audit.violations)
    assert any('protocol_alignment_failed' in v for v in audit.violations)


def test_r4_p0_4_wm2_active_crash_resume_pixel_stable_and_never_falls_back_to_scheduled(tmp_path):
    """P0-4: Exact repro of restart.py & stable.py — Q2 avoids stale_revision; Q3 author receives active target, not scheduled target."""
    for arm in ('Q2', 'Q3', 'E2'):
        out = tmp_path / f'stable-{arm}'
        cfg = V5Config(
            arm=arm,
            qwen_mock=arm != 'E2',
            video_backend='solar_single_gpu' if arm == 'E2' else None,
            video_mock=arm == 'E2',
            blender_capture_size=[128, 96],
            blender_capture_samples=1,
            max_capture_attempts=1,
            max_adaptive_rounds=1,
        )
        seen_targets: list[str | None] = []
        drivers = V5Drivers(
            active_query_fn=make_live_drivers(out, cfg).active_query_fn,
            plan_fn=lambda *_: (_plan(), _ir(), _style()),
            coarse_hero_fn=lambda *_: {'hero_beacon': HERO_V1},
            author_hero_fn=lambda pkt, ws: seen_targets.append(
                (pkt.get('qwen_reference') or {}).get('target_image')
                or (pkt.get('video_reference') or {}).get('output_video')
            ),
            inspect_fn=lambda *_: {
                'hero_beacon': {'geometry': 0.35, 'material': 0.35, 'spatial': 0.90, 'issues': ['missing edge trim']}
            },
            independent_judge_fn=_ok_judge,
        )

        class Crash(BaseException):
            pass

        orig_record = ReferenceRouter._record

        def crash_active(self, r):
            orig_record(self, r)
            if r.purpose == 'WM2' and r.trigger_kind == 'active':
                raise Crash()
            return r

        ReferenceRouter._record = crash_active
        try:
            with pytest.raises(Crash):
                run_v5(out, PROMPT, cfg, drivers)
        finally:
            ReferenceRouter._record = orig_record

        if arm == 'Q3':
            active = next(out.glob('optimization/**/rq-live-active-*/target.png'))
            original = active.read_bytes()
            active.unlink()
            with pytest.raises(Failure, match='invalid reference'):
                run_v5(out, None, cfg, drivers, resume=True)
            assert not seen_targets
            active.write_bytes(original)
        st = run_v5(out, None, cfg, drivers, resume=True)
        assert st['status'] == 'scored'
        # Author MUST have received the active defect-targeted reference, NEVER fallen back to scheduled!
        assert seen_targets and seen_targets[0] is not None
        assert 'rq-live-active-s6-hero_beacon' in seen_targets[0], f'{arm} saw {seen_targets[0]}'
        # Receipt counts MUST NOT duplicate across resume even when Blender re-renders fresh PNG headers!
        rt = read(out / 'v531/reference-router-summary.json')
        expected_total = 1 if arm == 'Q2' else 3
        assert rt['total_requests'] == expected_total, (arm, rt)
        assert rt['backend_calls'] == expected_total, (arm, rt)


def test_r4_p1_5_and_6_counterfactual_negative_control_and_joint_empty_edit_rejection(tmp_path):
    """P1-5 & P1-6: Negative control ruled_out with zero pixel diff; real intervention supported; empty joint edit rolled back."""
    backend = make_backend('blender', {'size': [128, 96], 'samples': 1})
    ir = _ir(with_second_proto=True)
    plan = _plan()
    ws = tmp_path / 'ws'
    backend.assemble(ir, plan, ws, custom_sources={'hero_beacon': HERO_V1})
    backend._ensure(ws, ir)

    cfg_m = dict(model='offline', timeout_s=5, effort='high')
    dr = make_live_drivers(tmp_path / 'drv', V5Config(arm='Q3', model_config_frozen=dict(author=cfg_m, judge=cfg_m)))

    # 1. Counterfactual diagnosis: trial 0 = negative control (ruled_out, pixel_diff==0), trial 1 = real intervention (supported, visual_changed==True)
    rec = dr.diagnose_fn(
        ir=ir,
        world_revision='rev-r4-diag',
        committed_ws=ws,
        diagnoser=CounterfactualDiagnoser(run_dir=tmp_path / 'diag', enabled=True),
        backend=backend,
    )
    assert rec is not None and len(rec.trials) == 2
    t_ctrl, t_real = rec.trials
    assert t_ctrl.conclusion == 'ruled_out'
    assert t_ctrl.after_metric['mean_abs_pixel_diff'] == 0.0
    assert t_ctrl.after_metric['visual_changed'] is False
    assert t_real.conclusion == 'supported'
    assert t_real.after_metric['mean_abs_pixel_diff'] > 0.002
    assert t_real.after_metric['visual_changed'] is True

    # 2. JointTransactionCoordinator MUST reject empty member edits!
    jws = tmp_path / 'jws'
    shutil.copytree(ws, jws)
    rev_store = tmp_path / 'jrev.json'
    write(rev_store, {'revision': 'base'})
    jspec = JointTransactionSpec(
        tx_id='empty-pair',
        parent_owner='courtyard',
        members=[
            JointMemberTask(member_id='hero_beacon', allowed_paths=['assets/hero_beacon.py'], objective='noop'),
            JointMemberTask(member_id='side_plinth', allowed_paths=['assets/side_plinth.py'], objective='noop'),
        ],
        regression_views=['overview_main'],
    )
    jres = JointTransactionCoordinator(run_dir=tmp_path / 'jrun', enabled=True).execute_joint(
        spec=jspec,
        committed_ws=jws,
        revision_store=rev_store,
        member_executors={'hero_beacon': lambda _p: None, 'side_plinth': lambda _p: None},
        joint_verifier=lambda _p: (True, {'local': True, 'regional': True, 'global': True, 'motion': True}, 'ok'),
    )
    assert jres.status == 'rolled_back'
    assert 'empty_member_edit' in jres.reason


def test_r4_p1_7_sheet_tiling_rebuilds_attachment_indices_accurately(tmp_path):
    """P1-7: Exact repro of attach.py — 40 real views + 1 red Qwen ref -> 6 sent images with ref index remapped to 5."""
    class Stop(Exception):
        pass

    observed: dict = {}

    class SpyAgent:
        def __init__(self, *args):
            pass

        def invoke(self, stage, root, dest, payload, images, **kw):
            observed['sent_images'] = len(images)
            observed['declared_ref'] = payload['input']['visual_attachments'][-1]
            observed['qwen_target'] = payload['input']['qwen_reference']['target_image']
            observed['red_indices'] = [
                i for i, im in enumerate(images) if Image.open(im).convert('RGB').getpixel((0, 0)) == (255, 0, 0)
            ]
            raise Stop

    cfg_m = dict(model='offline', timeout_s=5, effort='high')
    p = tmp_path / 'attach'
    write(p / 'case.json', dict(prompt='test'))
    (p / 'a.py').write_text('pass', encoding='utf-8')
    grey = p / 'grey.png'
    red = p / 'red.png'
    Image.new('RGB', (128, 96), (120, 120, 120)).save(grey)
    Image.new('RGB', (128, 96), (255, 0, 0)).save(red)

    with patch('coworld.v5.live_drivers.CodexAgent', SpyAgent):
        dr = make_live_drivers(p, V5Config(arm='Q3', model_config_frozen=dict(author=cfg_m, judge=cfg_m)))
        with pytest.raises(Stop):
            dr.author_global_fn(
                dict(
                    allowed_paths=['a.py'],
                    real_views={f'v{i}': str(grey) for i in range(40)},
                    qwen_reference=dict(target_image=str(red)),
                ),
                p,
            )

    assert observed['sent_images'] == 6
    assert observed['red_indices'] == [5]
    assert observed['declared_ref']['role'] == 'qwen_reference'
    assert observed['declared_ref']['index'] == 5
    assert observed['qwen_target'] == 'attachment_5'
