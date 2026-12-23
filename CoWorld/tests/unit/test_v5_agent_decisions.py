"""Tests for #1 (S4 Lookdev LLM visual tuning) and #2 (LLM active query decision + WM1 blind-spot awareness)."""

import json
import math
from pathlib import Path
from unittest.mock import patch

from coworld.adapters.codex import CodexAgent
from coworld.guidance import PhaseReadiness, ReferenceRouter
from coworld.scene_records import Acceptance, Region, ScenePlan
from coworld.v5 import V5Config, V5Drivers, run_v5
from coworld.v5.agent_decisions import (
    ActiveQueryDecision,
    LookdevAdjustment,
    apply_lookdev_adjustment,
    resolve_active_query_modality,
)
from coworld.v5.live_drivers import make_live_drivers
from coworld.v5.paired_q import policy_for_arm
from coworld.workspace import read
from coworld.world.ir import Prototype, RecursiveNode, WorldIR
from coworld.world.lookdev import ColorManagementSpec, LookdevSnapshot, default_lookdev
from coworld.world.style import StyleBible

HERO_SRC = """
import bpy

def build(instance_spec, collection, root_origin):
    anchor = bpy.data.objects.new(instance_spec['id'], None)
    anchor.parent = root_origin
    anchor.location = tuple(instance_spec['base'])
    collection.objects.link(anchor)
    w, h, d = instance_spec['size']
    bpy.ops.mesh.primitive_cube_add(size=1.0)
    obj = bpy.context.active_object
    obj.name = instance_spec['id'] + '_mesh'
    obj.parent = anchor
    obj.location = (0.0, h * 0.5, 0.0)
    obj.scale = (w, h, d)
    obj['coworld_id'] = instance_spec['id']
    mat = bpy.data.materials.new('StoneBlock')
    mat.use_nodes = True
    mat.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (0.58, 0.46, 0.36, 1.0)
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
                id='plaza',
                zone='outdoor',
                center=[0.0, 0.0, 0.0],
                extents=[24.0, 14.0, 24.0],
                editable_paths=[],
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
                id='a1',
                text='Central monument stands grounded in sunlit plaza',
                intent_ids=['i1'],
                method='native_reopen',
                hard=True,
                phase='both',
            )
        ],
    )


def _ir() -> WorldIR:
    return WorldIR(
        style='warm stone plaza',
        interior=False,
        prototypes=[
            Prototype(
                id='hero_monument',
                category='monument',
                authoring_mode='hero_code',
                brief='Carved limestone monument',
                priority=95,
                checks=['grounded'],
            )
        ],
        nodes=[
            RecursiveNode(
                id='monument_01',
                parent='plaza',
                region='plaza',
                depth=1,
                layer='core',
                accessible=True,
                authoring_mode='hero_code',
                prototype_id='hero_monument',
                base=[0.0, 0.0, 0.0],
                size=[2.0, 3.0, 2.0],
                support_y=0.0,
                brief='Central monument',
                checks=['grounded'],
            )
        ],
    )


def test_lookdev_adjustment_invariants_outdoor_interior_and_locked_exposure():
    # Outdoor: applies sun elevation/azimuth, gradient sky, Filmic, and mist atmosphere.
    out_trial = default_lookdev(interior=False)
    adj = LookdevAdjustment(
        rationale='Warm low afternoon light with subtle distance haze.',
        keep_current=False,
        lighting_intent='Low golden sun grazes carved facades.',
        sun_color_rgb=[1.0, 0.78, 0.50],
        sun_energy=4.6,
        sun_elevation_deg=18.0,
        sun_azimuth_deg=42.0,
        sun_angle_deg=1.6,
        sky_mode='gradient',
        sky_zenith_rgba=[0.22, 0.42, 0.76, 1.0],
        sky_horizon_rgba=[0.95, 0.70, 0.45, 1.0],
        sky_strength=1.1,
        view_transform='Filmic',
        exposure=0.25,
        atmosphere_enabled=True,
        atmosphere_density=0.0026,
        atmosphere_color_rgb=[0.92, 0.76, 0.56],
        atmosphere_horizon_haze=0.45,
    )
    revised = apply_lookdev_adjustment(out_trial, adj)
    assert revised.lookdev_hash() != out_trial.lookdev_hash()
    assert not revised.frozen
    assert abs(revised.lights[0].rotation_euler[0] - math.radians(72.0)) < 1e-3
    assert revised.sky.mode == 'gradient'
    assert revised.atmosphere is not None and revised.atmosphere.enabled is True
    assert revised.color_management.exposure == 0.25

    # Interior: strictly blocks gradient sky & atmosphere even if requested.
    int_trial = default_lookdev(interior=True)
    int_rev = apply_lookdev_adjustment(int_trial, adj)
    assert int_rev.sky.mode == 'solid'
    assert int_rev.sky.horizon_rgba is None
    assert int_rev.atmosphere is None

    # Protocol-locked exposure cannot be mutated.
    locked = out_trial.model_copy(
        update={'color_management': ColorManagementSpec(exposure=0.0, protocol_locked=True)}
    )
    locked_rev = apply_lookdev_adjustment(locked, adj)
    assert locked_rev.color_management.exposure == 0.0

    # keep_current returns identical snapshot.
    same = apply_lookdev_adjustment(out_trial, LookdevAdjustment(rationale='Already good', keep_current=True))
    assert same.lookdev_hash() == out_trial.lookdev_hash()


def test_active_query_modality_policy_clamping():
    skip_d = ActiveQueryDecision(action='skip_code_only', rationale='Purely geometric alignment fix')
    assert resolve_active_query_modality(skip_d, allow_image=True, allow_video=True) is None

    vid_d = ActiveQueryDecision(
        action='query_video',
        rationale='Target was outside WM1 path and needs multi-view context',
        question='Inspect rear facade masonry craft',
    )
    assert resolve_active_query_modality(vid_d, allow_image=True, allow_video=True) == 'video'
    assert resolve_active_query_modality(vid_d, allow_image=True, allow_video=False) == 'image'
    assert resolve_active_query_modality(vid_d, allow_image=False, allow_video=False) is None

    img_d = ActiveQueryDecision(
        action='query_image',
        rationale='Localized patina texture check',
        question='Inspect surface patina detail',
    )
    assert resolve_active_query_modality(img_d, allow_image=True, allow_video=True) == 'image'
    assert resolve_active_query_modality(img_d, allow_image=False, allow_video=True) == 'video'


def test_live_lookdev_and_active_query_decisions_with_real_blender(tmp_path: Path):
    """End-to-end real Blender 5.2 check: S4 Lookdev LLM visual tuning + re-render + live active_query skip/video."""
    out = tmp_path / 'run-decisions'
    cfg_m = {'model': 'mock-llm', 'effort': 'low', 'timeout_s': 60}
    cfg = V5Config(
        arm='Q0',
        blender_capture_size=[128, 96],
        blender_capture_samples=1,
        max_capture_attempts=1,
        max_adaptive_rounds=1,
        model_config_frozen={'author': cfg_m, 'judge': cfg_m},
    )

    seen_lookdev_views: list[int] = []

    def fake_codex_invoke(self, stage, root, dest, payload, images=(), **_kw):
        if stage == 'v5_lookdev':
            seen_lookdev_views.append(len(images))
            assert len(images) >= 1
            return json.dumps(
                LookdevAdjustment(
                    rationale='Shift to warm low grazing afternoon light with subtle outdoor haze.',
                    keep_current=False,
                    lighting_intent='Warm low afternoon sun grazing the stone plaza.',
                    sun_color_rgb=[1.0, 0.80, 0.52],
                    sun_energy=4.2,
                    sun_elevation_deg=20.0,
                    sun_azimuth_deg=35.0,
                    sky_mode='gradient',
                    sky_zenith_rgba=[0.25, 0.45, 0.78, 1.0],
                    sky_horizon_rgba=[0.95, 0.72, 0.46, 1.0],
                    view_transform='Filmic',
                    atmosphere_enabled=True,
                    atmosphere_density=0.0024,
                    atmosphere_color_rgb=[0.92, 0.76, 0.55],
                    atmosphere_horizon_haze=0.45,
                ).model_dump()
            )
        raise AssertionError(f'Unexpected stage: {stage}')

    live_drv = make_live_drivers(out, cfg)
    style = StyleBible(
        version='V0',
        architecture_language='weathered limestone civic architecture',
        geometry_vocabulary=['chamfered plinths', 'stepped cornices'],
        material_palette=['cut limestone', 'forged iron', 'worn cobbles'],
        color_palette=['warm sandstone', 'cream lime', 'slate grey'],
        age_and_weathering='subtle rain streaks and mortar patina',
        vegetation='clipped boxwood planters',
        lighting='clear daylight',
        weather='clear',
    )
    ok_judge = lambda _brief, views, *_rest: {
        'overall': 0.90,
        'passed': True,
        'scores': {
            'brief_fidelity': 0.9,
            'composition_and_camera': 0.9,
            'lighting_atmosphere': 0.9,
            'asset_quality_detail': 0.9,
            'spatial_coherence_scale': 0.9,
            'materials_shaders_effects': 0.9,
            'animation_life': 0.9,
            'technical_cleanliness': 0.9,
        },
        'defects_present': {},
        'findings': [{'index': 0, 'passed': True, 'evidence': 'Grounded monument', 'views': [next(iter(views))]}],
    }

    drivers = V5Drivers(
        plan_fn=lambda *_: (_plan(), _ir(), style),
        coarse_hero_fn=lambda *_: {'hero_monument': HERO_SRC},
        inspect_fn=lambda *_: {'hero_monument': {'geometry': 0.92, 'material': 0.92, 'spatial': 0.95, 'issues': []}},
        independent_judge_fn=ok_judge,
        lookdev_fn=live_drv.lookdev_fn,
    )

    with patch.object(CodexAgent, 'invoke', fake_codex_invoke):
        st = run_v5(out, 'warm stone plaza with central monument', cfg, drivers)

    assert st['status'] == 'scored'
    assert seen_lookdev_views and seen_lookdev_views[0] >= 1
    # S4 retry probe ran under newly tuned Lookdev WITHOUT duplicate focus sweeps; full focus ran ONCE after freeze!
    assert (out / 'stage2/coarse-capture-s4-retry').is_dir()
    assert not (out / 'stage2/coarse-capture/focus-0-0').exists()
    assert not (out / 'stage2/coarse-capture-s4-retry/focus-0-0').exists()
    assert (out / 'stage2/coarse-capture-s4').is_dir()
    ld_saved = read(out / 'world/lookdev.json')
    assert ld_saved['frozen'] is True
    assert ld_saved['sky']['mode'] == 'gradient'
    assert ld_saved['atmosphere']['enabled'] is True
    assert (out / 'v531/s4-lookdev-decision.json').is_file()

    # Now test live LLM active_query_fn in E3: skip_code_only vs autonomous query_video choice!
    out_q = tmp_path / 'run-e3-active'
    cfg_e3 = V5Config(arm='E3', model_config_frozen={'author': cfg_m, 'judge': cfg_m})
    drv_e3 = make_live_drivers(out_q, cfg_e3)
    policy_e3 = policy_for_arm('E3', allow_video=True, image_backend='qwen_image_edit', video_backend='solar_single_gpu')
    router = ReferenceRouter(run_dir=out_q, policy=policy_e3, max_image_requests=5, max_video_requests=5)
    readiness = PhaseReadiness(
        current_world_revision='rev-abc',
        coarse_whitebox_passed=True,
        structural_proxy_passed=True,
        lookdev_frozen=True,
    )
    img_called = []
    vid_called = []

    def img_exec(req):
        img_called.append(req)
        return {'outcome': 'adopted', 'backend_called': True, 'backend_succeeded': True}

    def vid_exec(req):
        vid_called.append(req)
        return {'outcome': 'adopted', 'backend_called': True, 'backend_succeeded': True}

    responses = [
        ActiveQueryDecision(action='skip_code_only', rationale='Simple geometric trim fix; code alone suffices.'),
        ActiveQueryDecision(
            action='query_video',
            rationale='Monument rear was outside WM1 path; request multi-angle video reference.',
            question='Reveal carved stone relief and weathering on monument rear and flanks',
            unknowns=['carved_relief_depth', 'stone_patina'],
        ),
    ]

    def fake_active_invoke(self, stage, root, dest, payload, images=(), **_kw):
        assert stage == 'v5_active_query'
        assert payload['input']['wm1_coverage_summary']['wm1_video_used'] is True
        return json.dumps(responses.pop(0).model_dump())

    with patch.object(CodexAgent, 'invoke', fake_active_invoke):
        # 1st call: LLM chooses skip_code_only -> zero backend executions!
        r1 = drv_e3.active_query_fn(
            ir=_ir(),
            target_id='hero_monument',
            stage='S6',
            router=router,
            readiness=readiness,
            image_executor=img_exec,
            video_executor=vid_exec,
            issues=['slight alignment offset'],
            score=0.72,
            wm1_coverage_summary={'wm1_video_used': True, 'wm1_video_rationale': 'Front corridor pass only'},
            remaining_image_budget=4,
            remaining_video_budget=3,
        )
        assert r1 is None
        assert not img_called and not vid_called

        # 2nd call: LLM chooses query_video in E3 -> dispatches directly to video_executor!
        r2 = drv_e3.active_query_fn(
            ir=_ir(),
            target_id='hero_monument',
            stage='S6',
            router=router,
            readiness=readiness,
            image_executor=img_exec,
            video_executor=vid_exec,
            issues=['flat rear stone face'],
            score=0.65,
            wm1_coverage_summary={'wm1_video_used': True, 'wm1_video_rationale': 'Front corridor pass only'},
            remaining_image_budget=4,
            remaining_video_budget=3,
        )
        assert r2 is not None
        rcpt, prop = r2
        assert rcpt.allowed and rcpt.requested_modality == 'video'
        assert len(vid_called) == 1 and not img_called
        assert 'carved stone relief' in vid_called[0].question

    decisions_log = (out_q / 'v531/active-query-decisions.jsonl').read_text().strip().splitlines()
    assert len(decisions_log) == 2
    assert json.loads(decisions_log[0])['action'] == 'skip_code_only'
    assert json.loads(decisions_log[1])['resolved_modality'] == 'video'
