"""Failure cases at the boundaries between reference, audit, and Blender transactions."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from coworld.backends import CameraSpec, CaptureBundle
from coworld.case_import import load_case
from coworld.guidance import SingleGPUVideoAdapter, SingleGPUVideoConfig
from coworld.optimization.counterfactual import CounterfactualDiagnoser
from coworld.optimization.joint_transaction import JointMemberTask, JointTransactionCoordinator, JointTransactionSpec
from coworld.v5 import V5Config
from coworld.v5.evidence import judge_final, verify_final_evidence
from coworld.v5.live_drivers import make_live_drivers
from coworld.v5.paired_q import audit_paired_q_runs
from coworld.v5.pipeline import _store
from coworld.v5.protocol_align import SCENE_V2_WEIGHTS, load_scene_v2_defect_ids, verify_protocol_alignment
from coworld.workspace import Failure, digest, filehash, write


def test_video_adapter_rejects_stale_and_corrupt_outputs(tmp_path):
    scripts = tmp_path / 'scripts'
    scripts.mkdir()
    out = tmp_path / 'out'
    out.mkdir()
    adapter = SingleGPUVideoAdapter(SingleGPUVideoConfig(
        python_bin=sys.executable, h3_dir=str(tmp_path), repo_dir=str(tmp_path),
        gpu_lock_path=str(tmp_path / 'gpu.lock'),
    ))
    src = tmp_path / 'proxy.mp4'
    src.write_bytes(b'input')
    for script in ('pass', "from pathlib import Path\nPath('out/render.mp4').write_bytes(b'bad')"):
        (out / 'render.mp4').write_bytes(b'stale')
        (scripts / 'render.py').write_text(script)
        with pytest.raises(Failure) as exc:
            adapter.generate(structure_video=src, prompt='test', out_dir=out)
        assert exc.value.code in ('video_decode_failed', 'video_backend_failed')
        assert not (out / 'video-receipt.json').exists()


def test_formal_evidence_replays_only_matching_judge_inputs(tmp_path):
    case = load_case('scn_easy_japanese_garden')
    write(tmp_path / 'case.json', case)
    brief = {k: case.get(k, {}) for k in ('prompt', 'must_have', 'constraints', 'dimensions_m')}
    atlas = tmp_path / 'atlas'
    atlas.mkdir()
    image = atlas / 'main.png'
    Image.new('RGB', (48, 32), 'green').save(image)
    cap = CaptureBundle(
        backend='blender', capture_mode='exterior', out_dir=str(atlas),
        cameras=[CameraSpec(name='main', position=[1, 2, 4], target=[0, 1, 0])],
        rgb_paths={'main': str(image)},
    )
    frames = [{'frame': 1, 'motion': {}, 'cameras': {}}]
    write(atlas / 'temporal.json', frames)
    write(tmp_path / 'stage6/final-gates/v5-gates.json',
          {'passed': True, 'checks': {'blender_reopen_and_bvh': {'samples': frames}}})
    delivery = tmp_path / 'deliverable'
    delivery.mkdir()
    blend = delivery / 'scene.blend'
    blend.write_bytes(b'fixture')
    write(delivery / 'manifest.json', dict(
        backend='blender', status='reopened', hashes={'scene.blend': filehash(blend)},
        case_id=case['case_id'], case_sha256=case['content_sha256'],
    ))
    log = tmp_path / 'calls/v5_final/offline/0'

    def driver(original, views, temporal):
        result = dict(
            overall=1., passed=True, scores=dict.fromkeys(SCENE_V2_WEIGHTS, 1.),
            defects_present=dict.fromkeys(load_scene_v2_defect_ids(), False),
            findings=[dict(index=i, passed=True, evidence='test fixture', views=list(views))
                      for i in range(len(original['must_have']))],
        )
        prompt = json.dumps(dict(input=dict(brief=original, views=list(views), temporal=temporal)))
        write(log / 'result.json', json.dumps(result))
        (log / 'prompt.txt').write_text(prompt)
        write(log / 'invocation.json', dict(
            stage='v5_final', status='succeeded', key='fixture', shell_tool=False,
            image_sha256=[filehash(path) for path in views.values()], prompt_sha256=digest(prompt.encode()),
        ))
        write(log / 'receipt.json', dict(key='fixture', result_sha256=filehash(log / 'result.json')))
        return result

    verdict = judge_final(driver, brief, cap, frames, require_scene_v2=True,
                          deliverable_blend_sha256=filehash(blend), case_sha256=case['content_sha256'])
    checkpoints = dict(
        atlas=_store(tmp_path, dict(capture=cap.model_dump(), hashes={str(image): filehash(image)})),
        samples=_store(tmp_path, frames), verdict=_store(tmp_path, verdict),
    )
    labels, temporal, isolated = verify_final_evidence(tmp_path, checkpoints, brief, verdict)
    assert (labels, temporal, isolated) == ({'view_000'}, True, True)

    def align(record):
        return verify_protocol_alignment(
            coworld_root=Path(__file__).resolve().parents[2], case_id=case['case_id'],
            case_entry=case, deliverable_dir=delivery, run_dir=tmp_path,
            score_record=record, verified_view_ids=labels, has_camera_evidence=bool(labels),
            has_temporal_evidence=temporal, independent_judge_isolated=isolated,
        ).status

    assert align(verdict) == 'aligned'
    assert align(dict(verdict, defects_present={})) != 'aligned'
    assert align(dict(verdict, findings=[], acceptance_results={
        f'other_{i}': 'false' for i in range(len(case['must_have']))
    })) != 'aligned'
    assert align(dict(verdict, findings=[dict(row, views=['missing']) for row in verdict['findings']])) != 'aligned'
    (log / 'receipt.json').unlink()
    assert verify_final_evidence(tmp_path, checkpoints, brief, verdict)[2] is False
    write(atlas / 'temporal.json', [])
    assert verify_final_evidence(tmp_path, checkpoints, brief, verdict)[1] is False
    image.unlink()
    assert not verify_final_evidence(tmp_path, checkpoints, brief, verdict)[0]


def test_paired_audit_rejects_mixed_cases_and_denied_only(tmp_path):
    dirs = {}
    for arm, name in [('Q1', 'scn_easy_japanese_garden'), ('Q3', 'scn_med_coastal_village')]:
        case = load_case(name)
        run = dirs[arm] = tmp_path / arm
        write(run / 'case.json', case)
        write(run / 'v5-config.json', dict(arm=arm, case=case))
        write(run / 'experiment-report.json', dict(ablation_arm=arm, protocol_alignment_status='aligned'))
        write(run / 'v531/reference-receipts/one.json', dict(
            request_id='first', dedup_key='key', group=arm, query_policy='scheduled',
            trigger_kind='scheduled', purpose='WM1', stage='S4', requested_modality='image',
            world_revision='test', outcome='denied', allowed=False, backend_name='qwen_image_edit_mock',
        ))
    issues = audit_paired_q_runs(dirs, required_arms=('Q1', 'Q3')).violations
    assert 'paired_case_mismatch' in issues
    for arm in dirs:
        assert f'no_completed_scheduled_query:{arm}' in issues
        assert f'offline_mock_receipt:{arm}' in issues


def test_unstable_control_prevents_recommendation(tmp_path):
    ws = tmp_path / 'ws'
    (ws / 'assets').mkdir(parents=True)
    (ws / 'assets/tile.py').write_text('def build(*args): pass')
    ir = SimpleNamespace(prototypes=[SimpleNamespace(id='tile')], nodes=[],
                         prototype_map=lambda: {'tile': SimpleNamespace(priority=2)})

    def capture(ws, out, **kwargs):
        out.mkdir(parents=True)
        path = out / 'img.png'
        Image.new('RGB', (24, 24), 'blue' if out.name == 'before' else 'white').save(path)
        return SimpleNamespace(rgb_paths={'main': str(path)}, cameras=[], coverage={})

    record = make_live_drivers(tmp_path, V5Config(arm='Q3')).diagnose_fn(
        ir=ir, world_revision='test', committed_ws=ws,
        diagnoser=CounterfactualDiagnoser(run_dir=tmp_path, enabled=True),
        backend=SimpleNamespace(capture_views_and_masks=capture),
    )
    assert record.trials[0].after_metric['visual_changed']
    assert all(t.conclusion == 'ambiguous' for t in record.trials)
    assert not record.recommended_formal_variables


def test_joint_comments_cannot_commit(tmp_path):
    ws = tmp_path / 'ws'
    ws.mkdir()
    members = []
    executors = {}
    for key in ['a', 'b']:
        path = key + '.py'
        (ws / path).write_text('scale = 1')
        members.append(JointMemberTask(member_id=key, allowed_paths=[path], objective='change size'))
        executors[key] = lambda dest, path=path: (dest / path).write_text('scale = 1  # bigger')
    write(tmp_path / 'rev.json', {'revision': 'initial'})
    tx = JointTransactionCoordinator(run_dir=tmp_path, enabled=True).execute_joint(
        spec=JointTransactionSpec(tx_id='pair', parent_owner='root', members=members, regression_views=['main']),
        committed_ws=ws, revision_store=tmp_path / 'rev.json', member_executors=executors,
        joint_verifier=lambda _: pytest.fail('comment-only edit reached verifier'),
    )
    assert tx.status == 'rolled_back' and 'empty_member_edit' in tx.reason
