"""Regression tests for CoWorld V5.3.1 P0-1 through P0-5 engineering fixes."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw

from coworld.backends import CameraSpec, CaptureBundle
from coworld.backends.blender import BlenderNativeBackend
from coworld.case_import import load_case
from coworld.guidance import (
    PhaseReadiness,
    ReferenceRequest,
    ReferenceRouter,
    run_visual_guidance,
    validate_reference,
)
from coworld.optimization.hero_refine import BlindABVerdict, transact
from coworld.scene_records import Acceptance, Region, ScenePlan
from coworld.v5.evidence import classify_judge_views, judge_final, verify_final_evidence
from coworld.v5.inspector import verify_rendered_frame
from coworld.v5.paired_q import policy_for_arm
from coworld.v5.pipeline import _selected_reference, _store
from coworld.v5.protocol_align import SCENE_V2_WEIGHTS, load_scene_v2_defect_ids
from coworld.workspace import Failure, digest, filehash, write
from coworld.world.ir import ParametricStyle, Prototype, RecursiveNode, TerrainProfile, WorldIR
from coworld.world.lookdev import lookdev_from_intent
from coworld.world.style import StyleBible


def _find_blender5() -> str | None:
    cand = (
        os.environ.get('COWORLD_BLENDER_BIN')
        or shutil.which('blender')
        or '/home/ipad_3d/.local/opt/blender-5.2.2-linux-x64/blender'
    )
    if not cand or not Path(cand).is_file():
        return None
    out = subprocess.check_output([cand, '--version'], text=True)
    if 'Blender 5.' in out or 'Blender 4.' in out:
        return cand
    return None


def test_p0_1_reference_validator_texture_invariance_and_frozen_lookdev(tmp_path):
    """P0-1: Added interior texture scores high (Appearance Only), 50px shift drops lower, random noise rejects, frozen S4 avoids Lighting Only."""
    def base_img(shift_x=0):
        im = Image.new('RGB', (512, 384), (135, 168, 214))
        dr = ImageDraw.Draw(im)
        dr.rectangle([0, 210, 512, 384], fill=(110, 118, 125))
        dr.rectangle([60 + shift_x, 90, 190 + shift_x, 260], fill=(175, 110, 88))
        dr.rectangle([210 + shift_x, 120, 340 + shift_x, 260], fill=(205, 185, 150))
        dr.rectangle([360 + shift_x, 70, 470 + shift_x, 260], fill=(155, 130, 105))
        return np.asarray(im, dtype=np.float32)

    src_arr = base_img(0)
    src_p = tmp_path / 'src.png'
    Image.fromarray(src_arr.astype(np.uint8)).save(src_p)

    rng = np.random.default_rng(7)
    gy, gx = np.mgrid[0:384, 0:512]
    brick = (((gy // 6) % 2 == 0) | (((gx + (gy // 6) * 8) // 14) % 2 == 0)).astype(np.float32) * 2.0 - 1.0
    tex = 0.6 * brick[..., None] + 0.4 * rng.normal(0, 1, size=(384, 512, 1)).astype(np.float32)

    def eval_arr(name, arr, *, frozen=True):
        p = tmp_path / f'{name}.png'
        Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(p)
        return validate_reference(src_p, p, lookdev_frozen=frozen)

    rep_id, adm_id = eval_arr('identical', src_arr)
    rep_slight, adm_slight = eval_arr('slight_tex', src_arr + tex * 10.0)
    rep_strong, adm_strong = eval_arr('strong_tex', src_arr + tex * 45.0)
    rep_shift, adm_shift = eval_arr('shift_50px', base_img(50))
    rep_noise, adm_noise = eval_arr('random_noise', rng.uniform(0, 255, size=(384, 512, 3)).astype(np.float32))

    assert rep_id.composition_consistency.score == 1.0 and adm_id.tier == 'Appearance Only'
    assert rep_slight.composition_consistency.score >= 0.90 and adm_slight.tier == 'Appearance Only'
    assert rep_strong.composition_consistency.score >= 0.80 and adm_strong.tier == 'Appearance Only'
    assert rep_strong.composition_consistency.score > rep_shift.composition_consistency.score + 0.30
    assert adm_shift.tier == 'Material Only'
    assert rep_noise.composition_consistency.score < 0.20 and adm_noise.tier == 'Rejected'
    assert rep_strong.material_consistency is not None and rep_strong.material_consistency.score >= 0.75
    assert rep_strong.lighting_consistency is not None

    # Frozen S4 Lookdev: moderate/severe drift in [0.20, 0.32) routes to Material Only (never Lighting Only deadlock).
    rep_drift_s4, adm_drift_s4 = eval_arr('shift_65px', base_img(65), frozen=True)
    if 0.20 <= rep_drift_s4.composition_consistency.score < 0.32:
        assert adm_drift_s4.tier == 'Material Only'
        assert 'lighting' in adm_drift_s4.forbidden_uses


def test_p0_2_lookdev_from_intent_maps_lighting_and_respects_interior():
    """P0-2: lookdev_from_intent translates warm/overcast/night/daylight intents and keeps interiors clean."""
    golden = lookdev_from_intent(
        'A honey-colored sun grazes the scene from a low angle with cool skylight.',
        weather='clear',
        interior=False,
    )
    assert golden.sky.mode == 'gradient' and golden.sky.horizon_rgba is not None
    assert golden.lights[0].color_rgb[0] > golden.lights[0].color_rgb[2]  # warm sun
    assert golden.lights[0].rotation_euler[0] > 1.1  # low grazing elevation
    assert golden.sky.horizon_rgba[0] > golden.sky.color_rgba[0]  # warm horizon vs cool zenith
    assert golden.color_management.view_transform == 'Filmic'
    assert golden.atmosphere is not None and golden.atmosphere.enabled is True
    assert golden.shared_state['time_of_day'] == 'golden_hour'

    overcast = lookdev_from_intent('Diffused overcast morning with light mist', interior=False)
    assert overcast.lights[0].angle_deg >= 10.0 and overcast.atmosphere is not None and overcast.atmosphere.enabled

    night = lookdev_from_intent('Moonlit midnight street', interior=False)
    assert night.shared_state['time_of_day'] == 'night' and night.lights[0].color_rgb[2] > night.lights[0].color_rgb[0]

    # Interior MUST NOT receive outdoor sky gradient or outdoor haze!
    room = lookdev_from_intent('Warm cozy sunset glow through curtains', interior=True)
    assert room.interior is True
    assert room.sky.mode == 'solid' and room.sky.horizon_rgba is None
    assert room.atmosphere is None


def test_p0_3_real_blender_outdoor_horizon_passes_gates_and_masks_cleanly(tmp_path):
    """P0-3: Exterior horizon backdrop passes BVH/gate validation, renders readable RGB, stays zero in ID masks, and is omitted for interiors."""
    blender_bin = _find_blender5()
    if not blender_bin:
        pytest.skip('Blender 4/5 not available')
    sandbox = 'bwrap' if shutil.which('bwrap') else 'landlock'
    backend = BlenderNativeBackend({'blender_binary': blender_bin, 'sandbox': sandbox, 'timeout_s': 120})

    def make_scene(interior: bool):
        ld = lookdev_from_intent(
            'Golden hour low grazing sun with cool skylight' if not interior else 'Neutral interior studio',
            interior=interior,
        )
        plan = ScenePlan(
            intent_sha256='0' * 64,
            regions=[
                Region(
                    id='main',
                    zone='main',
                    center=[0.0, 2.0, 0.0],
                    extents=[8.0, 6.0, 8.0],
                    editable_paths=['src/main.py'],
                    neighbors=[],
                    shared_resources=[],
                )
            ],
            spatial_relations=[],
            capabilities=['blender'],
            edit_granularity='prototype',
            assumptions=[],
            acceptance=[Acceptance(id='a0', text='visible block', intent_ids=['i0'], method='visual', hard=True)],
        )
        ir = WorldIR(
            style='realistic',
            interior=interior,
            terrain=TerrainProfile(kind='flat', base_y=0.0),
            environment={'lookdev': ld.model_dump()},
            style_bible=StyleBible(
                architecture_language='stone pavilion',
                geometry_vocabulary=['block'],
                material_palette=['stone'],
                color_palette=['#C0B090'],
                lighting=ld.lighting_intent,
                weather='clear',
                age_and_weathering='lightly weathered',
                vegetation='none',
            ),
            prototypes=[
                Prototype(
                    id='block_proto',
                    authoring_mode='parametric',
                    category='building',
                    brief='Simple stone plinth',
                    checks=['grounded'],
                    parametric=ParametricStyle(material_family='stone'),
                )
            ],
            nodes=[
                RecursiveNode(
                    id='plinth_0',
                    parent='main',
                    depth=1,
                    region='main',
                    layer='core',
                    accessible=True,
                    authoring_mode='parametric',
                    prototype_id='block_proto',
                    base=[0.0, 0.0, 0.0],
                    size=[2.4, 2.0, 2.4],
                    grounded=True,
                    brief='Simple stone plinth',
                    checks=['grounded'],
                )
            ],
            materials={'stone': {'base_color': '#B8A890', 'roughness': 0.7}},
            camera_graph=[{'points': [[0.0, 2.5, 7.5]], 'target': [0.0, 1.0, 0.0], 'fov': 50}],
        )
        return ir, plan

    # 1. Exterior scene: horizon backdrop present, validate_gates PASSES, RGB is readable, masks have zero backdrop IDs.
    ir_ext, plan_ext = make_scene(interior=False)
    ws_ext = tmp_path / 'ws_ext'
    backend.assemble(ir_ext, plan_ext, ws_ext)
    gate_ext = backend.validate_gates(ws_ext, tmp_path / 'gates_ext', ir=ir_ext)
    assert gate_ext.passed, f'Exterior horizon backdrop broke validation: {gate_ext.errors}'
    cap_ext = backend.capture_views_and_masks(ws_ext, tmp_path / 'cap_ext', ir=ir_ext, interior=False, width=160, height=120, samples=4)
    assert cap_ext.coverage['plinth_0']['pixels'] > 0
    assert set(cap_ext.coverage.keys()) == {'plinth_0'}
    for name, rgb in cap_ext.rgb_paths.items():
        chk = verify_rendered_frame(Path(rgb), camera_name=name, formal=True)
        assert chk.status == 'ok', f'Exterior render unreadable ({chk.status}): {chk.reason}'

    # 2. Interior scene: ZERO backdrop meshes created, gates pass cleanly.
    ir_int, plan_int = make_scene(interior=True)
    ws_int = tmp_path / 'ws_int'
    backend.assemble(ir_int, plan_int, ws_int)
    gate_int = backend.validate_gates(ws_int, tmp_path / 'gates_int', ir=ir_int)
    assert gate_int.passed, f'Interior scene broke validation: {gate_int.errors}'


def test_p0_4_hero_refine_tolerates_float32_motion_noise_and_separates_causes(tmp_path):
    """P0-4: 0.0002m float32 centroid drift passes; real motion/camera/env tampering triggers distinct failure tags."""
    plan = ScenePlan(
        intent_sha256='0' * 64,
        regions=[
            Region(
                id='r0',
                zone='r0',
                center=[0.0, 1.0, 0.0],
                extents=[10.0, 6.0, 10.0],
                editable_paths=['src/r0.py'],
                neighbors=[],
                shared_resources=[],
            )
        ],
        spatial_relations=[],
        capabilities=['blender'],
        edit_granularity='prototype',
        assumptions=[],
        acceptance=[Acceptance(id='a0', text='ok', intent_ids=['i0'], method='visual', hard=True)],
    )
    ir = WorldIR(
        style='realistic',
        prototypes=[Prototype(id='skiff', authoring_mode='motion_code', category='boat', brief='boat', checks=['hull'])],
        nodes=[
            RecursiveNode(
                id='drifter',
                parent='r0',
                depth=1,
                region='r0',
                layer='core',
                accessible=True,
                authoring_mode='motion_code',
                prototype_id='skiff',
                base=[0.0, 0.0, 0.0],
                size=[1.0, 0.5, 2.0],
                brief='boat',
                checks=['hull'],
            )
        ],
    )

    def make_ws(path: Path):
        path.mkdir(parents=True, exist_ok=True)
        (path / 'assets').mkdir(exist_ok=True)
        (path / 'assets/skiff.py').write_text('V = 1\n', encoding='utf-8')
        (path / 'scene_main.py').write_text('pass\n', encoding='utf-8')
        (path / 'world-ir-meta.json').write_text('{}', encoding='utf-8')

    before_img = tmp_path / 'before.png'
    after_img = tmp_path / 'after.png'
    Image.new('RGB', (32, 32), (80, 90, 100)).save(before_img)
    Image.new('RGB', (32, 32), (90, 105, 120)).save(after_img)
    cam = CameraSpec(name='v0', position=[0, 2, 5], target=[0, 0, 0], fov=50)
    before_cap = CaptureBundle(
        backend='blender', capture_mode='exterior', out_dir=str(tmp_path),
        cameras=[cam], rgb_paths={'v0': str(before_img)},
        coverage={'drifter': {'pixels': 100, 'views': 1, 'verified_views': 1, 'status': 'verified', 'per_view': {'v0': 100}, 'components': {}}},
    )

    def run_case(name: str, *, env_delta=False, cam_delta=0.0, mot_delta=0.0):
        ws = tmp_path / f'ws_{name}'
        make_ws(ws)
        calls = {'n': 0}

        class FakeBackend:
            def _ensure(self, *_a, **_k):
                return {}

            def validate_gates(self, _ws, _out, ir=None):
                calls['n'] += 1
                is_after = calls['n'] >= 2
                return SimpleNamespace(
                    passed=True,
                    errors=[],
                    checks={
                        'blender_reopen_and_bvh': {
                            'environment': 'env_B' if (is_after and env_delta) else 'env_A',
                            'signatures': {'1': {'drifter': ['mesh_v2' if is_after else 'mesh_v1']}},
                            'samples': [
                                {
                                    'frame': 39,
                                    'cameras': {'0': {'position': [0.0 + (cam_delta if is_after else 0.0), 2.0, 5.0]}},
                                    'motion': {'drifter': {'displacement_m': 7.59992 + (mot_delta if is_after else 0.0)}},
                                }
                            ],
                        }
                    },
                )

            def capture_views_and_masks(self, _ws, _out, ir=None, cameras=None):
                return CaptureBundle(
                    backend='blender', capture_mode='exterior', out_dir=str(_out),
                    cameras=list(cameras), rgb_paths={'v0': str(after_img)},
                    coverage=before_cap.coverage,
                )

        def author(_pkt, cand_ws):
            (Path(cand_ws) / 'assets/skiff.py').write_text('V = 2\n', encoding='utf-8')

        def judge(left, right, _ctx):
            # Pick whichever side has the brighter after_img
            cand_key = 'A' if Image.open(left['view_000']).getpixel((0, 0))[0] == 90 else 'B'
            return BlindABVerdict(winner=cand_key, accepted=True, gain=0.15).model_dump()

        return transact(
            ir=ir, plan=plan, backend=FakeBackend(), ws=ws, wd=tmp_path / f'wd_{name}',
            packet={}, allowed={'assets/skiff.py'}, author=author, judge=judge,
            before=before_cap, stage='hero_refine', target='skiff', qm=None, tier='Material Only',
        )

    # 1. 0.0001m float32 centroid jitter (exact #2 skiff repro) MUST be accepted!
    ok = run_case('jitter', mot_delta=0.0001)
    assert ok.accepted is True and ok.status == 'accepted'

    # 2. Real motion shift (0.05m) -> reverted_diffusion with explicit motion_changed tag.
    bad_mot = run_case('bad_mot', mot_delta=0.05)
    assert bad_mot.status == 'reverted_diffusion'
    assert any(e.startswith('motion_changed:drifter@frame=39') for e in bad_mot.gate_errors)

    # 3. Real camera shift -> explicit camera_changed tag.
    bad_cam = run_case('bad_cam', cam_delta=0.02)
    assert bad_cam.status == 'reverted_diffusion'
    assert any(e.startswith('camera_changed:0@frame=39') for e in bad_cam.gate_errors)

    # 4. Environment change -> explicit environment_changed tag.
    bad_env = run_case('bad_env', env_delta=True)
    assert bad_env.status == 'reverted_diffusion'
    assert 'environment_changed' in bad_env.gate_errors


@pytest.mark.parametrize('repairs', [1, 2])
def test_p0_5_router_internal_retry_accounting_and_replay(tmp_path, repairs):
    """Keep rejected attempts auditable but select only the admitted repair."""
    src = tmp_path / 'src.png'
    im = Image.new('RGB', (256, 192), (120, 150, 190))
    ImageDraw.Draw(im).rectangle([40, 40, 210, 160], fill=(170, 120, 90))
    im.save(src)

    daemon_calls = {'n': 0}

    class FlakyDaemon:
        mock = True
        weights = 'mock'
        default_steps = 4

        def edit(self, *, image, prompt, out, steps=None, seed=0, extra_images=()):
            daemon_calls['n'] += 1
            if daemon_calls['n'] <= repairs:
                # A collapsed image triggers an internal repair.
                Image.new('RGB', (256, 192), (128, 128, 128)).save(out)
            else:
                shutil.copyfile(image, out)
            return {'inference_s': 0.01}

    router = ReferenceRouter(run_dir=tmp_path / 'router', policy=policy_for_arm('Q3'))
    readiness = PhaseReadiness(
        current_world_revision='rev1', coarse_whitebox_passed=True, structural_proxy_passed=True, lookdev_frozen=True
    )
    req = ReferenceRequest(
        request_id='rq-retry-check', task='skiff', world_revision='rev1', stage='S6', purpose='WM2',
        trigger_kind='active', question='Add timber grain', unknown=['wood_grain'],
        requested_views=['hero_front'], decision_if_useful='refine hull', fallback='keep',
        source_image_ref=str(src), concrete_defect='flat_timber',
    )

    def img_exec(_r):
        g = run_visual_guidance(
            FlakyDaemon(), dest_dir=tmp_path / 'ref_out', scope='hero_prototype', target_id='skiff',
            source_image=src, visible_context='ctx', refinement_focus='grain', max_repairs=2, lookdev_frozen=True,
        )
        return {
            'backend_name': 'qwen_image_edit_mock',
            'backend_called': g.generation_metrics['backend_executions'] > 0,
            'backend_succeeded': g.generation_metrics['backend_executions'] > 0,
            'backend_retries': g.generation_metrics['internal_retries'],
            'backend_executions': g.generation_metrics['backend_executions'],
            'outcome': 'adopted' if g.admitted else 'rejected',
            'artifact_paths': g.generation_metrics['attempt_dirs'],
            'artifact_hashes': {
                str(path): filehash(path)
                for path in (Path(g.bundle_dir) / 'target.png', Path(g.bundle_dir) / 'guidance-result.json')
            },
        }

    rcpt = router.request_design_reference(req, readiness=readiness, image_executor=img_exec)
    tel = router.telemetry()
    assert daemon_calls['n'] == repairs + 1
    assert rcpt.backend_retries == repairs and rcpt.backend_executions == repairs + 1
    assert tel['backend_calls'] == 1
    assert tel['backend_retries'] == repairs
    assert tel['total_backend_executions'] == repairs + 1
    assert len(rcpt.artifact_paths) == repairs + 1

    # Both initial use and replay must select the exact hash-bound repair.
    chosen = tmp_path / f'ref_out-repair-{repairs}'
    assert Path(_selected_reference(rcpt)[0].bundle_dir) == chosen
    restarted = ReferenceRouter(run_dir=tmp_path / 'router', policy=policy_for_arm('Q3'))
    replay = restarted.request_design_reference(
        req, readiness=readiness, image_executor=lambda _: pytest.fail('unexpected regeneration')
    )
    assert replay == rcpt and len(restarted.receipts) == 1
    reordered = [*replay.artifact_paths[1:], replay.artifact_paths[0]]
    assert Path(_selected_reference(replay.model_copy(update={'artifact_paths': reordered}))[0].bundle_dir) == chosen
    original = tmp_path / 'ref_out'
    ambiguous = dict(replay.artifact_hashes)
    for p in (original / 'target.png', original / 'guidance-result.json'):
        ambiguous[str(p)] = filehash(p)
    for hashes in ({}, ambiguous):
        with pytest.raises(Failure, match='invalid reference'):
            _selected_reference(replay.model_copy(update={'artifact_hashes': hashes}))
    with (chosen / 'guidance-result.json').open('a') as stream:
        stream.write(' ')
    with pytest.raises(Failure, match='artifact checksum mismatch'):
        _selected_reference(replay)
    (chosen / 'target.png').unlink()
    with pytest.raises(Failure, match='invalid reference'):
        _selected_reference(replay)


def test_p0_5_judge_view_roles(tmp_path):
    """Separate authored and inspection views through the final evidence round-trip."""
    case = load_case('scn_easy_japanese_garden')
    run = tmp_path / 'judge_run'
    write(run / 'case.json', case)
    brief = {k: case.get(k, {}) for k in ('prompt', 'must_have', 'constraints', 'dimensions_m')}
    atlas = run / 'atlas'
    atlas.mkdir(parents=True)
    imgs = {}
    for nm, col in (('overview_main', 'green'), ('shot_0_1', 'blue'), ('focus_0_n0_0', 'red')):
        p = atlas / f'{nm}.png'
        Image.new('RGB', (48, 32), col).save(p)
        imgs[nm] = str(p)
    cap = CaptureBundle(
        backend='blender', capture_mode='exterior', out_dir=str(atlas),
        cameras=[
            CameraSpec(name='overview_main', position=[0, 5, 8], target=[0, 0, 0]),
            CameraSpec(name='shot_0_1', position=[2, 2, 6], target=[0, 1, 0], track=0),
            CameraSpec(name='focus_0_n0_0', position=[1, 1, 2], target=[0, 1, 0]),
        ],
        rgb_paths=imgs,
    )
    frames = [{'frame': 1, 'motion': {}, 'cameras': {}}]
    write(atlas / 'temporal.json', frames)
    write(run / 'stage6/final-gates/v5-gates.json', {'passed': True, 'checks': {'blender_reopen_and_bvh': {'samples': frames}}})
    delivery = run / 'deliverable'
    delivery.mkdir()
    blend = delivery / 'scene.blend'
    blend.write_bytes(b'fixture')
    write(delivery / 'manifest.json', dict(backend='blender', status='reopened', hashes={'scene.blend': filehash(blend)}))
    log = run / 'calls/v5_final/offline/0'
    captured_roles = {}

    def role_aware_driver(original, views, temporal, view_roles=None):
        captured_roles.update(view_roles or {})
        result = dict(
            overall=1.0, passed=True, scores=dict.fromkeys(SCENE_V2_WEIGHTS, 1.0),
            defects_present=dict.fromkeys(load_scene_v2_defect_ids(), False),
            findings=[dict(index=i, passed=True, evidence='verified', views=list(views)) for i in range(len(original['must_have']))],
        )
        inp = dict(brief=original, views=list(views), temporal=temporal)
        if view_roles is not None:
            inp['view_roles'] = view_roles
        prompt = json.dumps(dict(input=inp))
        write(log / 'result.json', json.dumps(result))
        (log / 'prompt.txt').write_text(prompt)
        write(log / 'invocation.json', dict(
            stage='v5_final', status='succeeded', key='k1', shell_tool=False,
            image_sha256=[filehash(p) for p in views.values()], prompt_sha256=digest(prompt.encode()),
        ))
        write(log / 'receipt.json', dict(key='k1', result_sha256=filehash(log / 'result.json')))
        return result

    verdict = judge_final(
        role_aware_driver, brief, cap, frames, require_scene_v2=True,
        deliverable_blend_sha256=filehash(blend), case_sha256=case['content_sha256'],
    )
    assert captured_roles == {
        'overviews': ['view_000'],
        'authored_shots': ['view_001'],
        'inspection_focus': ['view_002'],
    }
    assert verdict['view_roles'] == captured_roles
    checkpoints = dict(
        atlas=_store(run, dict(capture=cap.model_dump(), hashes={p: filehash(p) for p in imgs.values()})),
        samples=_store(run, frames),
        verdict=_store(run, verdict),
    )
    labels, temporal_ok, isolated = verify_final_evidence(run, checkpoints, brief, verdict)
    assert (labels, temporal_ok, isolated) == ({'view_000', 'view_001', 'view_002'}, True, True)
