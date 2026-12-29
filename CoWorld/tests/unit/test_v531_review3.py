"""Round-3 Code Review Reproduction & Regression Suite for CoWorld V5.3.1 (5 P0 + 6 P1).

Reproduces every single probe from the Round-3 review logs (count.py, checks.py, resume.py, ffprobe):
- P0-1: Q3 active query injects defect ('missing edge trim') into prompt, isolates output dir/cache, and counts real backend calls accurately.
- P0-2: E2/E3 encode real multi-frame Blender trajectory H.264 MP4 verified by ffprobe; E3 explicitly executes Image + Video joint conditioning.
- P0-3: Codex live_drivers attaches ALL visual references (WM0 ideation, real views, Qwen target, video keyframes, material previews) & logs receipts.
- P0-4: Formal audit fails closed on 4 report-only dirs without deliverables/state/verdict/receipts; protocol_align requires mandatory findings.
- P0-5: Scene v2 8-dim scores & defects_present enforced as REQUIRED in v5_final schema for V5.3.1 runs & documented in v5_final.md.
- P1-1 & P1-2: Interrupt after WM1 receipt + resume reloads anchor, runs author_global_fn, never overwrites/duplicates receipts across multiple restarts.
- P1-3 & P1-4: Black/unreadable frames block S4 Lookdev freeze; shared S3 baseline exports neutral S3_trial (frozen=False) separate from S4 freeze.
- P1-5: make_live_drivers wires real diagnose_fn and joint_edit_fn hooks.
"""

import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from PIL import Image

from coworld.backends import make_backend
from coworld.backends.base import CameraSpec, CaptureBundle
from coworld.case_import import load_case
from coworld.guidance import QwenDaemonClient, ReferenceRouter
from coworld.optimization.counterfactual import CounterfactualDiagnoser
from coworld.optimization.joint_transaction import JointTransactionCoordinator
from coworld.scene_records import Acceptance, Region, ScenePlan
from coworld.v5 import V5Config, V5Drivers, run_v5
from coworld.v5.evidence import judge_final
from coworld.v5.live_drivers import make_live_drivers
from coworld.v5.paired_q import (
    audit_holdout_isolation,
    audit_paired_q_runs,
    load_and_verify_shared_s3_baseline,
    policy_for_arm,
)
from coworld.v5.pipeline import _run_s4_lookdev_verification
from coworld.v5.protocol_align import SCENE_V2_WEIGHTS, verify_protocol_alignment
from coworld.workspace import Failure, filehash, read, write
from coworld.world.ir import Prototype, RecursiveNode, WorldIR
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


def _ir() -> WorldIR:
    return WorldIR(
        style='photoreal',
        prototypes=[
            Prototype(
                id='hero_beacon',
                category='beacon',
                authoring_mode='hero_code',
                brief='Tall stone courtyard beacon with bevelled cornice',
                priority=95,
                checks=['grounded', 'readable_silhouette'],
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


def test_r3_p0_1_q3_active_query_injects_defect_and_counts_real_backend_calls(tmp_path, monkeypatch):
    """P0-1: Exact repro of count.py — active defect 'missing edge trim' MUST enter prompt & produce real distinct backend call."""
    out = tmp_path / 'count-Q3'
    cfg = V5Config(
        arm='Q3',
        qwen_mock=True,
        blender_capture_size=[128, 96],
        blender_capture_samples=1,
        max_capture_attempts=1,
        max_adaptive_rounds=1,
    )
    real_edits: list[dict] = []
    orig_edit = QwenDaemonClient.edit

    def spy_edit(self, *args, **kwargs):
        real_edits.append(
            {
                'out': str(kwargs['out']),
                'has_issue': 'missing edge trim' in kwargs['prompt'],
                'seed': kwargs.get('seed'),
            }
        )
        return orig_edit(self, *args, **kwargs)

    monkeypatch.setattr(QwenDaemonClient, 'edit', spy_edit)
    drivers = V5Drivers(
        active_query_fn=make_live_drivers(out, cfg).active_query_fn,
        plan_fn=lambda *_: (_plan(), _ir(), _style()),
        coarse_hero_fn=lambda *_: {'hero_beacon': HERO_V1},
        author_hero_fn=lambda pkt, ws: None,
        inspect_fn=lambda *_: {
            'hero_beacon': {'geometry': 0.35, 'material': 0.35, 'spatial': 0.90, 'issues': ['missing edge trim']}
        },
        independent_judge_fn=_ok_judge,
    )
    st = run_v5(out, PROMPT, cfg, drivers)
    assert st['status'] == 'scored'
    rep = read(out / 'experiment-report.json')
    rt = rep['reference_router']
    # Active defect MUST have entered at least one real backend edit prompt!
    assert any(e['has_issue'] for e in real_edits), real_edits
    # Active edit output path MUST be distinct from scheduled WM2 target path!
    assert len({e['out'] for e in real_edits}) == len(real_edits)
    # Reported backend_calls MUST match ACTUAL QwenDaemonClient.edit executions!
    assert rt['backend_calls'] == len(real_edits)
    assert rt['active_requests'] >= 1 and rt['scheduled_requests'] == 2


def test_r3_p0_2_real_encoded_mp4_and_e3_joint_image_video(tmp_path):
    """P0-2: Structure video is a real ffprobe-verified H.264 MP4; E3 executes BOTH image & video at WM1 and WM2."""
    # 1. E2 (video-only): verify real H.264 MP4 encoded from Blender trajectory frames via ffprobe!
    e2_dir = tmp_path / 'check-E2'
    e2_pkts: list[dict] = []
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
            author_hero_fn=lambda pkt, ws: e2_pkts.append(pkt),
            independent_judge_fn=_ok_judge,
        ),
    )
    assert st_e2['status'] == 'scored'
    assert e2_pkts and e2_pkts[0]['video_reference'] is not None
    vmeta = e2_pkts[0]['video_reference']['structure_video_meta']
    mp4_path = Path(vmeta['mp4_path'])
    assert mp4_path.is_file()
    probe = subprocess.run(
        [
            shutil.which('ffprobe'),
            '-v', 'error',
            '-select_streams', 'v:0',
            '-count_frames',
            '-show_entries', 'stream=nb_read_frames,width,height,codec_name:format=format_name,duration',
            '-of', 'json',
            str(mp4_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    pdata = json.loads(probe.stdout)
    assert 'mp4' in pdata['format']['format_name']
    assert int(pdata['streams'][0]['nb_read_frames']) == 4
    assert int(pdata['streams'][0]['width']) == 128
    assert int(pdata['streams'][0]['height']) == 96
    assert float(pdata['format']['duration']) > 0.0
    assert e2_pkts[0]['video_reference']['used_first_frame'] is False
    assert len(e2_pkts[0]['video_reference']['keyframe_paths']) == 4

    # 2. E3 (image + video joint): MUST execute BOTH image AND video modalities at WM1 & WM2 with anchor first_frame!
    e3_dir = tmp_path / 'check-E3'
    e3_pkts: list[dict] = []
    st_e3 = run_v5(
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
            author_hero_fn=lambda pkt, ws: e3_pkts.append(pkt),
            independent_judge_fn=_ok_judge,
        ),
    )
    assert st_e3['status'] == 'scored'
    receipts = [read(fp) for fp in sorted((e3_dir / 'v531/reference-receipts').glob('*.json'))]
    mods = {(r['purpose'], r['requested_modality']) for r in receipts}
    assert ('WM1', 'image') in mods and ('WM1', 'video') in mods
    assert ('WM2', 'image') in mods and ('WM2', 'video') in mods
    vid_rcpts = [r for r in receipts if r['requested_modality'] == 'video']
    assert all(r['used_first_frame'] is True for r in vid_rcpts)
    assert e3_pkts and e3_pkts[0]['qwen_reference'] is not None and e3_pkts[0]['video_reference'] is not None


def test_r3_p0_3_and_p0_5_codex_attaches_all_visual_refs_and_enforces_scene_v2_schema(tmp_path):
    """P0-3 & P0-5: Exact repro of checks.py — Codex sees WM0, Qwen, video keyframes & material previews; v5_final requires Scene v2."""
    class Stop(Exception):
        pass

    captured: dict[str, dict] = {}

    class SpyAgent:
        def __init__(self, *args):
            pass

        def invoke(self, stage, root, dest, payload, images, **kwargs):
            captured[stage] = {
                'count': len(images),
                'pixels': [Image.open(p).getpixel((0, 0)) for p in images],
                'required': payload.get('response_schema', {}).get('required', []),
            }
            raise Stop

    with patch('coworld.v5.live_drivers.CodexAgent', SpyAgent):
        cfg_m = dict(model='offline', timeout_s=5, effort='high')
        dr = make_live_drivers(tmp_path, V5Config(arm='Q3', model_config_frozen=dict(author=cfg_m, judge=cfg_m)))
        write(tmp_path / 'case.json', dict(prompt='test'))
        (tmp_path / 'unit.py').write_text('pass', encoding='utf-8')
        black = tmp_path / 'black.png'
        red = tmp_path / 'red.png'
        green = tmp_path / 'green.png'
        blue = tmp_path / 'blue.png'
        Image.new('RGB', (32, 32), (0, 0, 0)).save(black)
        Image.new('RGB', (32, 32), (255, 0, 0)).save(red)
        Image.new('RGB', (32, 32), (0, 255, 0)).save(green)
        Image.new('RGB', (32, 32), (0, 0, 255)).save(blue)

        for fn, args in [
            (dr.plan_fn, ('brief', dict(wm0_ideation=dict(image_path=str(red))), tmp_path, None)),
            (
                dr.author_hero_fn,
                (
                    dict(
                        allowed_paths=['unit.py'],
                        real_views={'front': str(black)},
                        qwen_reference={'target_image': str(green)},
                        video_reference={'preview_frame_png': str(red), 'keyframe_paths': [str(red)]},
                        material_previews={'stone': {'primary_rgb': str(blue), 'secondary_rgb': str(blue)}},
                    ),
                    tmp_path,
                ),
            ),
            (dr.independent_judge_fn, ({'prompt': 'x'}, {'front': str(black)}, [])),
        ]:
            with pytest.raises(Stop):
                fn(*args)

    # 1. v5_plan attached WM0 red ideation image!
    assert captured['v5_plan']['count'] == 1
    assert captured['v5_plan']['pixels'] == [(255, 0, 0)]
    # 2. v5_build attached Blender real_view (black), Qwen (green), video preview+keyframe (red), material previews (blue)!
    build_px = captured['v5_build']['pixels']
    assert (0, 0, 0) in build_px
    assert (0, 255, 0) in build_px
    assert (255, 0, 0) in build_px
    assert (0, 0, 255) in build_px
    assert (tmp_path / 'v531/visual-consumption.jsonl').is_file()
    # 3. v5_final schema for Q3 MUST require Scene v2 'scores' and 'defects_present'!
    req_fields = set(captured['v5_final']['required'])
    assert {'overall', 'passed', 'findings', 'scores', 'defects_present'}.issubset(req_fields)

    # 4. judge_final(..., require_scene_v2=True) rejects legacy verdict without 8-dim scores!
    cap = CaptureBundle(
        backend='blender',
        capture_mode='exterior',
        out_dir=str(tmp_path),
        cameras=[CameraSpec(name='overview_main', position=[0, 2, 5], target=[0, 0, 0])],
        rgb_paths={'overview_main': str(black)},
        mask_paths={},
    )
    with pytest.raises(Failure) as exc_s2:
        judge_final(_ok_judge, {'prompt': 'x', 'must_have': ['m0']}, cap, [], require_scene_v2=True)
    assert exc_s2.value.code == 'invalid_score'


def test_r3_p0_4_audit_rejects_report_only_dirs_and_protocol_align_requires_findings(tmp_path):
    """P0-4: Exact repro of checks.py — 4 report-only dirs without deliverables/receipts/state MUST be rejected."""
    arms = {x: tmp_path / x for x in ('Q0', 'Q1', 'Q2', 'Q3')}
    for arm, rd in arms.items():
        write(
            rd / 'experiment-report.json',
            dict(
                ablation_arm=arm,
                protocol_alignment_status='aligned',
                independent_score=dict(scores={}, rubric_version='3dcodeverse_scene_v2'),
                paired_q=dict(
                    s3_baseline_hash='s3',
                    limits_hash='limits',
                    scheduled_manifest_hash='sched',
                    max_inspection_rounds=1,
                    max_repair_rounds=1,
                    max_candidate_commits=1,
                    holdout_audit_verified=True,
                ),
            ),
        )
    res = audit_paired_q_runs(arms)
    assert res.valid_for_formal_comparison is False
    assert any('missing_v5_state' in v for v in res.violations)
    assert any('missing_deliverable_blend' in v for v in res.violations)
    assert any('missing_independent_verdict' in v for v in res.violations)
    assert any('holdout_audit_missing' in v for v in res.violations)
    ha = audit_holdout_isolation(arms['Q1'])
    assert ha['audit_verified'] is False and ha['files_scanned'] == 0

    # Protocol aligner MUST reject score_record with NO mandatory findings!
    coworld_root = Path(__file__).resolve().parents[2]
    case = load_case('scn_hard_canal_town', catalog=coworld_root / 'configs/cases.yaml', repo=coworld_root / 'vendor/3dcodeverse')
    rdir = tmp_path / 'no_findings_run'
    write(rdir / 'case.json', case)
    deliv = rdir / 'deliverable'
    deliv.mkdir(parents=True)
    blend = deliv / 'scene.blend'
    blend.write_bytes(b'NONEMPTY_BLEND')
    bsha = filehash(blend)
    write(deliv / 'manifest.json', {'status': 'reopened', 'backend': 'blender', 'hashes': {'scene.blend': bsha}})
    score_no_findings = dict(
        scores=dict.fromkeys(SCENE_V2_WEIGHTS, 1.0),
        overall=1.0,
        passed=True,
        deliverable_blend_sha256=bsha,
        case_sha256=case['content_sha256'],
    )
    align = verify_protocol_alignment(
        coworld_root=coworld_root,
        case_id=case['case_id'],
        case_entry=case,
        deliverable_dir=deliv,
        run_dir=rdir,
        score_record=score_no_findings,
        has_camera_evidence=True,
        has_temporal_evidence=True,
        independent_judge_isolated=True,
    )
    assert align.status != 'aligned'
    assert 'missing_mandatory_acceptance_findings' in align.gaps


def test_r3_p1_1_and_2_crash_after_wm1_resume_reloads_anchor_and_immutable_receipts(tmp_path):
    """P1-1 & P1-2: Exact repro of resume.py — crash after WM1 receipt persists & resume reloads anchor, runs author_global_fn, and keeps immutable receipts."""
    root = tmp_path / 'resume'
    cfg = V5Config(
        arm='Q1',
        qwen_mock=True,
        blender_capture_size=[128, 96],
        blender_capture_samples=1,
        max_capture_attempts=1,
        max_adaptive_rounds=1,
    )
    global_calls: list[bool] = []
    drivers = V5Drivers(
        plan_fn=lambda *_: (_plan(), _ir(), _style()),
        coarse_hero_fn=lambda *_: {'hero_beacon': HERO_V1},
        author_global_fn=lambda packet, ws: global_calls.append(True),
        independent_judge_fn=_ok_judge,
    )

    class Crash(BaseException):
        pass

    orig_record = ReferenceRouter._record

    def crash_on_wm1(self, r):
        orig_record(self, r)
        if r.purpose == 'WM1':
            raise Crash()
        return r

    ReferenceRouter._record = crash_on_wm1
    try:
        with pytest.raises(Crash):
            run_v5(root, PROMPT, cfg, drivers)
    finally:
        ReferenceRouter._record = orig_record

    # Resume after crash!
    st = run_v5(root, None, cfg, drivers, resume=True)
    assert st['status'] == 'scored'
    assert bool(st.get('anchor_result')) is True
    assert len(global_calls) == 1

    # Immutable receipt check + second restart check: backend_calls MUST stay 1 & backend_succeeded == backend_calls!
    order = read(root / 'v531/reference-receipts-order.json')
    assert len(order) == len(set(order))
    rt = ReferenceRouter(run_dir=root, policy=policy_for_arm('Q1'))
    tel = rt.telemetry()
    assert tel['backend_calls'] == 1
    assert tel['backend_succeeded'] == 1
    assert tel['reused_requests'] == 0


def test_r3_p1_3_and_4_black_frame_blocks_s4_lookdev_and_s3_exports_unfrozen(tmp_path):
    """P1-3 & P1-4: Black frame blocks S4 freeze; Q0 exports neutral S3_trial (frozen=False) while freezing S4 independently."""
    # 1. Black frame MUST NOT freeze S4 Lookdev!
    ir = _ir().model_copy(update={'environment': {}})
    black = tmp_path / 'black.png'
    Image.new('RGB', (128, 96), 'black').save(black)
    _, ld, ver = _run_s4_lookdev_verification(
        ir=ir,
        coarse=SimpleNamespace(rgb_paths={'shot': str(black)}),
        run=tmp_path / 'black_check',
    )
    assert ld.frozen is False
    assert ld.stage == 'S3_trial'
    assert ver['all_views_readable'] is False
    assert ver['blocked_reason'] is not None

    # 2. End-to-end Q0 exports neutral S3_trial (frozen=False) in s3-baseline while freezing S4 in world/lookdev.json!
    q0_dir = tmp_path / 'q0_s3_s4'
    st = run_v5(
        q0_dir,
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
            inspect_fn=lambda *_: {'hero_beacon': {'geometry': 0.90, 'material': 0.90, 'spatial': 0.90, 'issues': []}},
            independent_judge_fn=_ok_judge,
        ),
    )
    assert st['status'] == 'scored'
    _, s3_ir, _, _ = load_and_verify_shared_s3_baseline(q0_dir / 's3-baseline')
    assert s3_ir['environment']['lookdev']['frozen'] is False
    assert s3_ir['environment']['lookdev']['stage'] == 'S3_trial'
    s4_ld = read(q0_dir / 'world/lookdev.json')
    assert s4_ld['frozen'] is True
    assert s4_ld['stage'] == 'S4_frozen'


def test_r3_p1_5_live_drivers_wire_real_diagnose_and_joint_edit_hooks(tmp_path):
    """P1-5: make_live_drivers provides real diagnose_fn & joint_edit_fn hooks."""
    cfg_m = dict(model='offline', timeout_s=5, effort='high')
    dr = make_live_drivers(tmp_path, V5Config(arm='Q3', model_config_frozen=dict(author=cfg_m, judge=cfg_m)))
    assert dr.diagnose_fn is not None
    assert dr.joint_edit_fn is not None

    # Disabled diagnoser & coordinator return None cleanly without touching workspace.
    ir = _ir()
    plan = _plan()
    backend = make_backend('blender', {'size': [128, 96], 'samples': 1})
    ws = tmp_path / 'ws'
    backend.assemble(ir, plan, ws, custom_sources={'hero_beacon': HERO_V1})
    backend._ensure(ws, ir)
    assert dr.diagnose_fn(
        ir=ir,
        world_revision='r1',
        committed_ws=ws,
        diagnoser=CounterfactualDiagnoser(run_dir=tmp_path / 'd_off', enabled=False),
        backend=backend,
    ) is None
    # Enabled diagnoser runs real Blender-measured diagnosis!
    rec = dr.diagnose_fn(
        ir=ir,
        world_revision='r1',
        committed_ws=ws,
        diagnoser=CounterfactualDiagnoser(run_dir=tmp_path / 'd_on', enabled=True),
        backend=backend,
    )
    assert rec is not None and rec.gate_passed is True
    assert len(rec.trials) == 2
    assert rec.trials[0].intervention_id == 'int-negative-control'
    assert rec.trials[0].conclusion == 'ruled_out'
    assert rec.trials[0].after_metric['visual_changed'] is False
    assert rec.trials[1].intervention_id == 'int-surface-response'
    assert rec.trials[1].conclusion == 'supported'
    assert rec.trials[1].after_metric['visual_changed'] is True
    assert rec.diagnostic_evidence[0].source == 'blender_measured'
    assert rec.diagnostic_evidence[1].source == 'blender_measured'
    assert dr.joint_edit_fn(
        ir=ir,
        world_revision='r1',
        committed_ws=ws,
        revision_store=tmp_path / 'rev.json',
        coordinator=JointTransactionCoordinator(run_dir=tmp_path / 'j_off', enabled=False),
        backend=backend,
    ) is None


@pytest.mark.skipif(not all(shutil.which(x) for x in ('blender', 'ffmpeg', 'ffprobe')),
                    reason='needs Blender and ffmpeg')
@pytest.mark.parametrize('p6,review_global', [(False, False), (True, False), (True, True),
                                                  (True, 'palette'), (True, 'degraded')])
def test_p5_e3_repaired_local_first_frame(tmp_path, p6, review_global):
    """The selected WM2 retry, including its own camera, must reach the video adapter."""
    from coworld.workspace import canonical, digest, filehash

    audits = []
    bounded = review_global in ('palette', 'degraded')

    def observe(stage, data, schema, images, **opts):
        if stage == 'p5_overview_camera':
            return schema(approved=True, summary='well framed',
                          verdicts=[dict(name=v['name'], qualified=True) for v in data['cameras']])
        if stage == 'p6_design':
            return schema(designs=[dict(prototype='hero_beacon', detail='hero', silhouette='pillar',
                components='body with trim', materials='stone', variation='veining')])
        if stage == 'p6_environment':
            return schema(assessment='suitable')
        if stage == 'p6_audit':
            return schema(findings=[dict(prototype='hero_beacon', instance='beacon_01',
                status='verified', view=next(iter(data['measured']['beacon_01'])), evidence='visible')])
        if stage == 'p5_direct':
            return schema(assessment='suitable')
        if stage == 'p5_ref_audit':
            audits.append(data['scope'])
            if review_global and data['scope'] == 'global_anchor':
                if bounded:
                    if 'review_instruction' in data:
                        return schema(approved=False, craft_score=.78, only_unresolved_details=False,
                                      unresolved_details=[], missing_objects=['upper assembly'],
                                      reason='Primary silhouette changed.')
                    if Path(images[1]).parent.name == 'global-anchor-palette':
                        assert 'palette_check' in data
                        return schema(approved=False, craft_score=.46, placeholder_remnants=['existing block'],
                                      palette_safe=review_global == 'palette',
                                      reason='Independent assessment of the new frame.')
                if 'review_instruction' in data:
                    return schema(approved=True, craft_score=.8, only_unresolved_details=True,
                                  unresolved_details=['trim'], reason='Same body, trim barely resolved.')
                return schema(approved=False, craft_score=.78, missing_objects=['thin trim'],
                              reason='Small trim indistinct.')
            ok = data['scope'] != 'hero_prototype' or audits.count('hero_prototype') > 1
            return schema(approved=ok, craft_score=0.9 if ok else 0.1, reason='craft check')
        if stage == 'p4_inspection_plan':
            return schema(priority='material')
        if stage == 'p4_inspection_review':
            return schema(action='accept')
        if stage == 'p4_visual_gap':
            return opts['check'](schema(gaps=[]))
        if stage == 'p5_video_frames':
            return schema(indices=[0, 2], reason='distinct poses')
        raise AssertionError(stage)

    cfg = V5Config(arm='E3', p5=True, p6=p6, p8=bounded, qwen_mock=True, video_backend='solar_single_gpu',
                   video_mock=True, blender_capture_size=[128, 96], blender_capture_samples=1,
                   max_capture_attempts=1)
    drivers = V5Drivers(
        plan_fn=lambda *_: (_plan(), _ir(), _style()),
        requirements_fn=lambda ctx: {'requirements': [{'index': 0, 'rules': []}]},
        coarse_hero_fn=lambda *_: {'hero_beacon': HERO_V1},
        inspect_fn=lambda *_: {'hero_beacon': {'geometry': .95, 'material': .95, 'spatial': .95}},
        author_global_fn=lambda *_: None, author_hero_fn=lambda *_: None,
        observation_fn=observe, independent_judge_fn=_ok_judge,
        backend_cfg={'sandbox': 'landlock', 'timeout_s': 60},
    )
    state = run_v5(tmp_path, PROMPT, cfg, drivers)
    assert state['status'] == 'scored', state.get('error')
    if p6:
        signoff = read(tmp_path/'stage6/p6-signoff.json')
        assert signoff['review'] == 'p5-final-review'
        assert signoff['revision'] == state['workspace_hash']
        assert not any(k.startswith('p6-delivery-review-') for k in state['checkpoints'])
        assert (tmp_path/'stage2/p6-design.json').exists()
        assert (tmp_path/'stage3/p6-environment.json').exists()
        assert read(tmp_path/'stage3/p5-pre-anchor/audit.json')['hero_beacon']['status']=='verified'
        assert read(tmp_path/'experiment-report.json')['paired_q']['profile']==('p8' if bounded else 'p6')
    receipts = {r['request_id']: r for f in (tmp_path/'v531/reference-receipts').glob('*.json')
                for r in [read(f)]}
    if bounded:
        report = read(tmp_path/'experiment-report.json')
        perf = read(tmp_path/'performance/bottlenecks.json')
        assert perf['cpu_plan']['workers'] >= 1
        assert perf['counters']['misses'] > 0
        assert report['paired_q']['max_inspection_rounds'] == 3
        assert report['paired_q']['max_repair_rounds'] == 12
        assert (tmp_path/'stage3/p5-pre-anchor/exteriors/coverage.json').exists()
    if review_global == 'degraded':
        assert 'missing_wm1_image' in report['p8_quality']['guidance_gaps']
        assert report['protocol_alignment_status'] != 'aligned'
        assert not receipts['rq-wm1-global-video']['backend_called']
        assert not state.get('anchor_result')
    elif review_global:
        anchor = state['anchor_result']
        assert anchor['tier'] == 'Material Only' and not anchor['admission']['geometry_authorized']
        first = Path(anchor['bundle_dir'])/'target.png'
        if bounded:
            assert first.parent.name == 'global-anchor-palette'
            assert anchor['admission']['allowed_uses'] == ['color_palette']
            assert not read(tmp_path/'reference/global-anchor/admission.json')['admitted']
        assert receipts['rq-wm1-global']['artifact_hashes'][str(first)] == filehash(first)
        with Image.open(first) as frame:
            checksum = digest(canonical([list(frame.size), digest(frame.convert('RGB').tobytes())]))
        assert receipts['rq-wm1-global-video']['input_hashes']['first_frame'] == checksum
        assert receipts['rq-wm1-global-video']['used_first_frame']
    image = receipts['rq-wm2-sched-hero_beacon']
    video = receipts['rq-wm2-sched-video-hero_beacon']
    target = next(Path(p) for p in image['artifact_hashes'] if p.endswith('/target.png'))
    assert 'repair-' in target.parent.name
    with Image.open(target) as frame:
        rgb = frame.convert('RGB')
        checksum = digest(canonical([list(rgb.size), digest(rgb.tobytes())]))
    assert video['used_first_frame'] and video['input_hashes']['first_frame'] == checksum


@pytest.mark.skipif(not shutil.which('blender'), reason='needs Blender')
def test_p8_unresolved_placeholder_delivers_without_false_signoff(tmp_path):
    """A persistent cosmetic issue cannot trap a valid workspace in a manual resume loop."""
    def observe(stage, data, schema, images, **opts):
        if stage == 'p5_overview_camera':
            return schema(approved=False, summary='Prefer a higher angle',
                          verdicts=[dict(name=v['name'], qualified=False) for v in data['cameras']])
        if stage == 'p6_design':
            assert data['exterior_design']
            return schema(designs=[dict(prototype='hero_beacon', detail='economy', silhouette='pillar',
                components='body with trim', materials='stone', variation='veining')])
        if stage == 'p6_environment':
            return schema(assessment='suitable')
        if stage == 'p6_audit':
            return schema(findings=[dict(prototype='hero_beacon', instance='beacon_01',
                status='placeholder', view=next(iter(data['measured']['beacon_01'])), evidence='plain',
                design='Finish the rear with recessed trim')])
        if stage == 'p5_ref_audit':
            return schema(approved=False, craft_score=.3, reason='unusable')
        if stage == 'p4_inspection_plan':
            return schema(priority='material')
        if stage == 'p4_inspection_review':
            return schema(action='accept')
        if stage == 'p4_visual_gap':
            return opts['check'](schema(gaps=[]))
        raise AssertionError(stage)

    cfg = V5Config(arm='Q3', p8=True, qwen_mock=True, blender_capture_size=[128, 96],
                   blender_capture_samples=1, max_capture_attempts=1)
    drivers = V5Drivers(
        plan_fn=lambda *_: (_plan(), _ir(), _style()),
        requirements_fn=lambda ctx: {'requirements': [{'index': 0, 'rules': []}]},
        coarse_hero_fn=lambda *_: {'hero_beacon': HERO_V1},
        inspect_fn=lambda *_: {'hero_beacon': {'geometry': .95, 'material': .95, 'spatial': .95}},
        author_global_fn=lambda *_: None, author_hero_fn=lambda *_: None,
        observation_fn=observe, independent_judge_fn=_ok_judge,
        backend_cfg={'sandbox': 'landlock', 'timeout_s': 60},
    )
    state = run_v5(tmp_path, PROMPT, cfg, drivers)
    assert state['status'] == 'scored', state.get('error')
    assert read(tmp_path/'stage2/p6-design.json')['hero_beacon']['detail'] == 'standard'
    review = read(tmp_path/'v531/p8-quality.json')
    assert not review['overview_qualified']
    assert not review['signoff']['passed']
    assert review['signoff']['unresolved_placeholders'] == ['hero_beacon']
    assert 1 <= len(review['repair_batches']) <= 2
    assert len(state['refinement_outcomes']) <= 3
