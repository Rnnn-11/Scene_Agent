"""CoWorld V5.3.1 Wave 1 acceptance tests (real local Blender + offline deterministic checks).

Covers every Wave 1 checklist item from CoWorld/docs/CoWorld-V5.3.1.md Section 11.3:
1. S3/S4 Lookdev freeze, S6 inheritance, and sky/exposure change invalidation.
2. 0-LLM deterministic Inspector & camera precheck:
   - inside closed solid,
   - valid near-surface close-up,
   - hollow/concave target,
   - transparent occluder,
   - formal camera failure preserved faithfully (never silently replaced).
3. Tiered S6 clay preview fallback, S6 material family dual-light preview reuse & invalidation,
   and S7 walkthrough deduplication.
4. Bounded 3-step spatial placement solver determinism + SOLVED / UNRESOLVED / INFEASIBLE.
5. Single-candidate multi-step transaction, crash recovery, and stale commit rejection.
6. Generic RoleTaskRunner (0-LLM Inspector, Q0 zero-WM), real Q0 reopen + motion check,
   and 3DCodeVerse Scene v2 protocol lock & rubric alignment.
"""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from coworld.backends.base import CameraSpec
from coworld.backends.blender import BlenderNativeBackend
from coworld.case_import import load_case
from coworld.cli import parser as cli_parser
from coworld.optimization.hero_refine import BlindABVerdict
from coworld.optimization.transaction import SingleCandidateTransaction, recover_commit_intent
from coworld.scene_records import Acceptance, Region, ScenePlan
from coworld.v5 import (
    DeterministicInspector,
    MaterialPreviewCache,
    RoleSpec,
    RoleTaskRunner,
    V5Config,
    V5Drivers,
    WalkthroughDeduplicator,
    WalkthroughRequest,
    make_q0_policy,
    run_v5,
    score_with_native_scene_v2,
    verify_protocol_alignment,
    verify_rendered_frame,
    verify_scene_v2_scores,
)
from coworld.v5.evidence import _apply_post_render_gate
from coworld.workspace import Failure, read, write
from coworld.world.ir import ParametricStyle, Prototype, RecursiveNode, WorldIR
from coworld.world.lookdev import ColorManagementSpec, LightSpec, LookdevSnapshot, SkySpec, default_lookdev
from coworld.world.placement import ObstacleBox, PlacementProblem, SearchAxis, solve_placement
from coworld.world.snapshot import (
    EnvironmentUnit,
    EvidenceRecord,
    InterfaceUnit,
    ObjectUnit,
    SharedMaterialUnit,
    WorldSnapshot,
    compute_invalidation,
)
from coworld.world.style import StyleBible


def _minimal_plan():
    return ScenePlan(
        intent_sha256='0' * 64,
        regions=[
            Region(
                id='main_zone',
                zone='courtyard',
                center=[0.0, 0.0, 0.0],
                extents=[30.0, 20.0, 30.0],
                editable_paths=['src/main_zone.py'],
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


def _minimal_style():
    return StyleBible(
        architecture_language='clean stone courtyard',
        geometry_vocabulary=['block', 'frame'],
        material_palette=['stone', 'glass'],
        color_palette=['#c8bfa8', '#6b7a8c'],
        lighting='neutral directional daylight',
        weather='clear',
        age_and_weathering='lightly weathered',
        vegetation='none',
    )


def _make_snapshot(rev: str, *, lookdev: LookdevSnapshot, obj_hash: str = 'h1', mat_hash: str = 'm1'):
    return WorldSnapshot(
        revision=rev,
        scene_type='committed',
        objects={
            'block_a': ObjectUnit(
                unit_id='block_a',
                prototype_id='p_block',
                source_hash=obj_hash,
                instance_ids=['block_a'],
                bbox_min=[-1.0, 0.0, -1.0],
                bbox_max=[1.0, 2.0, 1.0],
                material_families=['stone_fam'],
                interfaces=['iface_ground'],
            ),
            'block_b': ObjectUnit(
                unit_id='block_b',
                prototype_id='p_block',
                source_hash='h2',
                instance_ids=['block_b'],
                bbox_min=[1.2, 0.0, -1.0],
                bbox_max=[3.2, 2.0, 1.0],
                material_families=['stone_fam'],
            ),
        },
        interfaces={
            'iface_ground': InterfaceUnit(
                interface_id='iface_ground',
                owner='main_zone',
                version=1,
                spec_hash='if1',
                connected_objects=['block_a', 'block_b'],
            )
        },
        shared_materials={
            'stone_fam': SharedMaterialUnit(
                family_id='stone_fam',
                material_hash=mat_hash,
                uv_scale=1.0,
                bound_objects=['block_a', 'block_b'],
            )
        },
        environment=EnvironmentUnit(
            lookdev_version=lookdev.version,
            lookdev_hash=lookdev.lookdev_hash(),
            sky_hash=str(lookdev.sky.color_rgba),
            exposure=lookdev.color_management.exposure,
            view_transform=lookdev.color_management.view_transform,
            frozen=lookdev.frozen,
        ),
    )


# ---------------------------------------------------------------------------
# 1. S3/S4 Lookdev Freeze, Exposure/Sky Invalidation & 3-State Evidence
# ---------------------------------------------------------------------------

def test_lookdev_s4_freeze_and_sky_exposure_invalidation(tmp_path):
    plan = _minimal_plan()
    s3 = default_lookdev(interior=False)
    s4_frozen = s3.freeze_at_s4(views_checked=['overview_main'])
    assert s4_frozen.frozen and s4_frozen.stage == 'S4_frozen'

    # Revising exposure or sky creates an unfrozen new revision with a distinct hash.
    s4_bright = s4_frozen.revise(
        sky=SkySpec(color_rgba=[0.85, 0.72, 0.55, 1.0], strength=1.6),
        color_management=ColorManagementSpec(view_transform='Standard', exposure=1.4),
    ).freeze_at_s4(views_checked=['overview_main'])
    assert s4_bright.lookdev_hash() != s4_frozen.lookdev_hash()

    snap_before = _make_snapshot('r001', lookdev=s4_frozen)
    snap_after = _make_snapshot('r002', lookdev=s4_bright)

    # Unauthorized environment change is caught and escalates.
    unauth = compute_invalidation(snap_before, snap_after, allow_environment_edit=False)
    assert 'environment:lookdev' in unauth.unauthorized_writes
    assert unauth.invalidated_renders == 'full_scene'

    # Authorized S4 re-lookdev invalidates all material previews and triggers full lighting reverify.
    inv = compute_invalidation(snap_before, snap_after, allow_environment_edit=True)
    assert not inv.unauthorized_writes
    assert inv.full_lighting_reverify is True
    assert inv.invalidated_renders == 'full_scene'
    assert 'stone_fam' in inv.invalidated_material_previews

    # 3-state evidence provenance: agent cannot sign blender_measured, diagnostic cannot pollute committed.
    with pytest.raises(ValueError, match='trusted_blender_worker'):
        EvidenceRecord(
            ref='fake/1',
            source='blender_measured',
            scene_type='committed',
            world_revision='r001',
            target_id='block_a',
            metric='height_m',
            value=2.0,
            signer='agent_proposal',
        )
    diag_rec = EvidenceRecord(
        ref='diag/1',
        source='blender_measured',
        scene_type='diagnostic',
        world_revision='r001',
        target_id='block_a',
        metric='luminance',
        value=0.4,
        signer='trusted_blender_worker',
    )
    assert not diag_rec.can_certify_pass()
    with pytest.raises(Failure) as exc:
        snap_before.attach_evidence(diag_rec)
    assert exc.value.code == 'evidence_isolation_violation'

    # Real Blender verification: changing exposure + sky updates environment signature and brightness.
    proto = Prototype(
        id='stone_cube',
        authoring_mode='parametric',
        category='structure',
        brief='Neutral stone block',
        checks=['grounded'],
        parametric=ParametricStyle(archetype='prop_solid', material_family='stone', primary_color='#9a958d'),
    )
    node = RecursiveNode(
        id='block_a',
        parent='main_zone',
        region='main_zone',
        depth=1,
        layer='core',
        accessible=True,
        authoring_mode='parametric',
        prototype_id='stone_cube',
        base=[0.0, 0.0, 0.0],
        size=[2.0, 2.0, 2.0],
        brief='Test stone block',
        checks=['grounded'],
    )
    backend = BlenderNativeBackend({'size': [128, 96], 'samples': 4})

    ir_base = WorldIR(
        style='photoreal',
        environment={'lookdev': s4_frozen.model_dump()},
        prototypes=[proto],
        nodes=[node],
    )
    ws1 = tmp_path / 'ws_base'
    backend.assemble(ir_base, plan, ws1)
    g1 = backend.validate_gates(ws1, tmp_path / 'g1', ir=ir_base)
    assert g1.passed, g1.errors
    c1 = backend.capture_views_and_masks(ws1, tmp_path / 'c1', ir=ir_base)

    ir_bright = ir_base.model_copy(update={'environment': {'lookdev': s4_bright.model_dump()}})
    ws2 = tmp_path / 'ws_bright'
    backend.assemble(ir_bright, plan, ws2)
    g2 = backend.validate_gates(ws2, tmp_path / 'g2', ir=ir_bright)
    assert g2.passed, g2.errors
    assert g1.checks['blender_reopen_and_bvh']['environment'] != g2.checks['blender_reopen_and_bvh']['environment']

    c2 = backend.capture_views_and_masks(ws2, tmp_path / 'c2', ir=ir_bright)
    lum1 = verify_rendered_frame(Path(c1.rgb_paths['overview_main']), camera_name='overview_main', formal=True)
    lum2 = verify_rendered_frame(Path(c2.rgb_paths['overview_main']), camera_name='overview_main', formal=True)
    assert lum2.mean_luminance > lum1.mean_luminance + 0.05


# ---------------------------------------------------------------------------
# 2. 0-LLM Deterministic Inspector & Camera Precheck (All 4 Edge Cases + Formal)
# ---------------------------------------------------------------------------

HOLLOW_ARCH_SRC = """
import bpy

def build(instance_spec, collection, root_origin):
    anchor = bpy.data.objects.new(instance_spec['id'], None)
    anchor.parent = root_origin
    anchor.location = tuple(instance_spec['base'])
    collection.objects.link(anchor)
    w, h, d = instance_spec['size']
    # Build a hollow portal frame (2 side pillars + top lintel) whose AABB center is empty air!
    parts = [
        ('left_pillar', (-w * 0.4, h * 0.5, 0.0), (w * 0.2, h, d)),
        ('right_pillar', (w * 0.4, h * 0.5, 0.0), (w * 0.2, h, d)),
        ('top_lintel', (0.0, h * 0.9, 0.0), (w, h * 0.2, d)),
    ]
    for pname, loc, dims in parts:
        bpy.ops.mesh.primitive_cube_add(size=1.0)
        obj = bpy.context.active_object
        obj.name = f"{instance_spec['id']}_{pname}"
        obj.parent = anchor
        obj.location = loc
        obj.scale = dims
        obj['coworld_id'] = instance_spec['id']
        for col in list(obj.users_collection):
            col.objects.unlink(obj)
        collection.objects.link(obj)
    return anchor
"""

GLASS_PANE_SRC = """
import bpy

def build(instance_spec, collection, root_origin):
    anchor = bpy.data.objects.new(instance_spec['id'], None)
    anchor.parent = root_origin
    anchor.location = tuple(instance_spec['base'])
    collection.objects.link(anchor)
    w, h, d = instance_spec['size']
    bpy.ops.mesh.primitive_cube_add(size=1.0)
    obj = bpy.context.active_object
    obj.name = f"{instance_spec['id']}_glass"
    obj.parent = anchor
    obj.location = (0.0, h * 0.5, 0.0)
    obj.scale = (w, h, d)
    obj['coworld_id'] = instance_spec['id']
    mat = bpy.data.materials.new('ClearGlass')
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get('Principled BSDF')
    if bsdf and 'Alpha' in bsdf.inputs:
        bsdf.inputs['Alpha'].default_value = 0.2
    obj.data.materials.append(mat)
    for col in list(obj.users_collection):
        col.objects.unlink(obj)
    collection.objects.link(obj)
    return anchor
"""


def test_inspector_camera_precheck_four_edge_cases_and_formal_failure(tmp_path):
    plan = _minimal_plan()
    protos = [
        Prototype(
            id='solid_proto',
            authoring_mode='parametric',
            category='wall',
            brief='Solid closed box',
            checks=['closed'],
            parametric=ParametricStyle(archetype='prop_solid'),
        ),
        Prototype(
            id='hollow_proto',
            authoring_mode='hero_code',
            category='frame',
            brief='Hollow portal frame',
            checks=['hollow_center'],
        ),
        Prototype(
            id='glass_proto',
            authoring_mode='hero_code',
            category='glazing',
            brief='Transparent glass pane',
            checks=['transparent'],
        ),
    ]
    nodes = [
        RecursiveNode(
            id='solid_wall',
            parent='main_zone',
            region='main_zone',
            depth=1,
            layer='core',
            accessible=True,
            authoring_mode='parametric',
            prototype_id='solid_proto',
            base=[-6.0, 0.0, 0.0],
            size=[4.0, 4.0, 4.0],
            brief='Closed solid obstacle',
            checks=['closed'],
        ),
        RecursiveNode(
            id='hollow_arch',
            parent='main_zone',
            region='main_zone',
            depth=1,
            layer='core',
            accessible=True,
            authoring_mode='hero_code',
            prototype_id='hollow_proto',
            base=[0.0, 0.0, 0.0],
            size=[4.0, 4.0, 1.0],
            brief='Hollow frame target',
            checks=['hollow_center'],
        ),
        RecursiveNode(
            id='behind_glass',
            parent='main_zone',
            region='main_zone',
            depth=1,
            layer='core',
            accessible=True,
            authoring_mode='parametric',
            prototype_id='solid_proto',
            base=[7.0, 0.0, 0.0],
            size=[1.2, 1.6, 1.0],
            brief='Target behind glass pane',
            checks=['visible'],
        ),
        RecursiveNode(
            id='glass_pane',
            parent='main_zone',
            region='main_zone',
            depth=1,
            layer='core',
            accessible=True,
            authoring_mode='hero_code',
            prototype_id='glass_proto',
            base=[7.0, 0.0, 1.8],
            size=[4.0, 3.0, 0.1],
            brief='Transparent occluder in front of behind_glass',
            checks=['transparent'],
        ),
    ]
    ir = WorldIR(style='photoreal', prototypes=protos, nodes=nodes)
    ws = tmp_path / 'ws_precheck'
    backend = BlenderNativeBackend({'size': [128, 96], 'samples': 2})
    backend.assemble(
        ir,
        plan,
        ws,
        custom_sources={'hollow_proto': HOLLOW_ARCH_SRC, 'glass_proto': GLASS_PANE_SRC},
    )

    inspector = DeterministicInspector(backend)
    formal_cams = [
        # Formal camera intentionally placed inside solid_wall: must be reported as failed, NEVER replaced!
        CameraSpec(name='formal_clipped', position=[-6.0, 2.0, 0.0], target=[0.0, 2.0, 0.0], fov=50.0),
    ]
    auto_cands = {
        # Case A + B: 1st candidate inside solid_wall (rejected), 2nd is valid close-up at 0.22m from solid_wall!
        'solid_wall': [
            CameraSpec(name='auto_inside', position=[-6.0, 2.0, 0.0], target=[-6.0, 2.0, 2.0], fov=50.0),
            CameraSpec(name='auto_valid_closeup', position=[-6.0, 2.0, 2.22], target=[-6.0, 2.0, 0.0], fov=50.0),
        ],
        # Case C: Hollow target whose AABB center (0, 2, 0) is empty air!
        'hollow_arch': [
            CameraSpec(name='auto_hollow_view', position=[0.0, 2.0, 5.5], target=[0.0, 2.0, 0.0], fov=50.0),
        ],
        # Case D: Looking directly through transparent glass_pane at behind_glass -> uncertain (preview, not hard reject)
        'behind_glass': [
            CameraSpec(name='auto_through_glass', position=[7.0, 0.8, 3.2], target=[7.0, 0.8, 0.0], fov=45.0),
        ],
    }

    selected, selections, summary = inspector.precheck_and_select(
        workspace=ws,
        out_dir=tmp_path / 'insp',
        ir=ir,
        formal_cameras=formal_cams,
        auto_target_candidates=auto_cands,
        clip_start=0.05,
    )

    assert summary.inspector_llm_calls == 0
    assert summary.formal_total == 1 and summary.formal_failed == 1
    assert summary.formal_failures[0].name == 'formal_clipped'
    assert summary.formal_failures[0].auto_replaceable is False
    assert any('inside_closed_solid:solid_wall' in r for r in summary.formal_failures[0].reasons)

    # Case A intercepted, Case B valid near-surface closeup accepted (< 0.35m, > clip_start=0.05!)
    sel_wall = selections['solid_wall']
    assert sel_wall.status == 'selected'
    assert sel_wall.selected_camera.name == 'auto_valid_closeup'
    assert len(sel_wall.rejected_candidates) == 1
    assert any('inside_closed_solid:solid_wall' in r for r in sel_wall.rejected_candidates[0].reasons)
    assert sel_wall.selected_precheck.human_scale_clearance_warning is True  # < 0.35m logged, not falsely rejected

    # Case C hollow target visible via multi-point triangle surface sampling
    sel_hollow = selections['hollow_arch']
    assert sel_hollow.status == 'selected'
    assert sel_hollow.selected_precheck.visible_ratio > 0.0

    # Case D transparent occluder marked uncertain AND routed through cheap preview screening!
    sel_glass = selections['behind_glass']
    assert sel_glass.status == 'selected_uncertain_preview'
    assert sel_glass.selected_precheck.status == 'uncertain'
    assert 'transparent_occluder' in sel_glass.selected_precheck.reasons
    assert sel_glass.cheap_preview_paths and Path(next(iter(sel_glass.cheap_preview_paths.values()))).is_file()
    assert summary.auto_intercepted_invalid == 1
    assert summary.auto_uncertain_for_preview == 1
    assert 'eval_ms' in summary.timings_ms and 'bvh_build_ms' in summary.timings_ms


# ---------------------------------------------------------------------------
# 3. Tiered S6 Clay Fallback, Material Dual-Light Cache & S7 Walkthrough Dedup
# ---------------------------------------------------------------------------

def test_tiered_previews_material_cache_and_walkthrough_dedup(tmp_path):
    plan = _minimal_plan()
    s4 = default_lookdev().freeze_at_s4()
    proto = Prototype(
        id='stone_cube',
        authoring_mode='parametric',
        category='structure',
        brief='Stone block',
        checks=['grounded'],
        parametric=ParametricStyle(archetype='prop_solid'),
    )
    node = RecursiveNode(
        id='block_a',
        parent='main_zone',
        region='main_zone',
        depth=1,
        layer='core',
        accessible=True,
        authoring_mode='parametric',
        prototype_id='stone_cube',
        base=[0.0, 0.0, 0.0],
        size=[2.0, 2.0, 2.0],
        brief='Test block',
        checks=['grounded'],
    )
    ir = WorldIR(style='photoreal', environment={'lookdev': s4.model_dump()}, prototypes=[proto], nodes=[node])
    ws = tmp_path / 'ws_prev'
    backend = BlenderNativeBackend({'size': [128, 96], 'samples': 4})
    backend.assemble(ir, plan, ws)

    # 3a. S6 clay preview (handles headless OpenGL absence gracefully via software_silhouette fallback)
    cam = CameraSpec(name='clay_front', position=[0.0, 2.0, 5.0], target=[0.0, 1.0, 0.0], fov=50.0)
    clay = backend.render_geometry_preview(ws, tmp_path / 'clay', ir=ir, cameras=[cam], width=128, height=96)
    assert Path(clay['image_paths']['clay_front']).is_file()
    assert clay['engine_used'] in ('BLENDER_WORKBENCH', 'software_silhouette')
    if clay['fallback_used']:
        assert clay['fallback_reason']
    assert 'load_ms' in clay['timings_ms'] and 'render_ms' in clay['timings_ms']

    # 3b. S6 material family dual-light preview cache reuse + invalidation on lookdev/UV change
    mat_cache = MaterialPreviewCache(tmp_path / 'mat_cache')
    render_calls = {'n': 0}

    def render_mat(dest: Path):
        render_calls['n'] += 1
        res = backend.render_material_preview(
            dest,
            material_spec={'base_color': [0.7, 0.45, 0.32, 1.0], 'roughness': 0.4},
            lookdev=s4.to_blender_payload(),
            long_edge_px=128,  # Fast unit test size; production default is 512
            samples=2,
        )
        return res['primary_rgb'], res['secondary_rgb']

    e1, hit1 = mat_cache.get_or_render(
        family_id='brick_fam',
        material_hash='mh1',
        uv_scale=1.0,
        rep_geometry_hash='gh1',
        lookdev_hash=s4.lookdev_hash(),
        render_fn=render_mat,
        long_edge_px=128,
    )
    assert not hit1 and render_calls['n'] == 1
    assert Path(e1.primary_rgb).is_file() and Path(e1.secondary_rgb).is_file()

    # Exact same inputs -> cache hit (0 Blender calls!)
    e2, hit2 = mat_cache.get_or_render(
        family_id='brick_fam',
        material_hash='mh1',
        uv_scale=1.0,
        rep_geometry_hash='gh1',
        lookdev_hash=s4.lookdev_hash(),
        render_fn=render_mat,
        long_edge_px=128,
    )
    assert hit2 and e2.cache_key == e1.cache_key and render_calls['n'] == 1

    # Exposure change -> new lookdev_hash -> cache miss (invalidated!)
    s4_new = s4.revise(color_management=ColorManagementSpec(view_transform='Standard', exposure=0.8)).freeze_at_s4()
    _, hit3 = mat_cache.get_or_render(
        family_id='brick_fam',
        material_hash='mh1',
        uv_scale=1.0,
        rep_geometry_hash='gh1',
        lookdev_hash=s4_new.lookdev_hash(),
        render_fn=render_mat,
        long_edge_px=128,
    )
    assert not hit3 and render_calls['n'] == 2

    # 3c. S7 walkthrough deduplication (within-batch and across-batch + invalidation on lookdev change)
    dedup = WalkthroughDeduplicator(tmp_path / 'walk_cache')
    rendered_batches: list[int] = []

    def fake_batch_render(reqs: list[WalkthroughRequest], out_dir: Path) -> dict[str, str]:
        rendered_batches.append(len(reqs))
        out = {}
        for r in reqs:
            p = out_dir / f'{r.camera_key}.png'
            Image.fromarray(np.full((16, 16, 3), 120, dtype=np.uint8)).save(p)
            out[r.camera_key] = str(p)
        return out

    reqs = [
        WalkthroughRequest(camera_key='walk_a', frame=1, position=[0, 2, 5], target=[0, 1, 0], requester='zone_a'),
        WalkthroughRequest(camera_key='walk_a_dup', frame=1, position=[0, 2, 5], target=[0, 1, 0], requester='zone_b'),
        WalkthroughRequest(camera_key='walk_b', frame=1, position=[5, 2, 0], target=[0, 1, 0], requester='zone_b'),
    ]
    res1 = dedup.resolve_batch(
        scene_version_hash='scene_v1',
        lookdev_hash=s4.lookdev_hash(),
        requests=reqs,
        render_batch_fn=fake_batch_render,
    )
    assert rendered_batches == [2]  # 3 requests -> only 2 unique shots rendered!
    assert res1['walk_a']['rgb_path'] == res1['walk_a_dup']['rgb_path']

    # Second batch with identical scene & lookdev -> 0 new renders!
    dedup.resolve_batch(
        scene_version_hash='scene_v1',
        lookdev_hash=s4.lookdev_hash(),
        requests=reqs,
        render_batch_fn=fake_batch_render,
    )
    assert rendered_batches == [2]

    # Lookdev change invalidates walkthrough cache!
    dedup.resolve_batch(
        scene_version_hash='scene_v1',
        lookdev_hash=s4_new.lookdev_hash(),
        requests=reqs[:1],
        render_batch_fn=fake_batch_render,
    )
    assert rendered_batches == [2, 1]


# ---------------------------------------------------------------------------
# 4. Bounded 3-Step Placement Solver (Determinism + SOLVED / UNRESOLVED / INFEASIBLE)
# ---------------------------------------------------------------------------

def test_bounded_placement_solver_distinguishes_solved_unresolved_infeasible():
    # 4a. Discrete search resolves obstacle conflict deterministically across reruns.
    prob = PlacementProblem(
        object_id='bench_01',
        initial_base=[0.0, 0.5, 0.0],
        size=[1.2, 0.8, 0.6],
        support_y=0.0,
        min_clearance_m=0.3,
        obstacles=[ObstacleBox(id='pillar_01', base=[0.0, 0.0, 0.0], size=[0.8, 2.5, 0.8])],
        axes=[
            SearchAxis(name='x', min_val=-2.0, max_val=2.0, step=0.25, preferred=0.0, weight=1.0),
            SearchAxis(name='z', min_val=-1.0, max_val=1.0, step=0.5, preferred=0.0, weight=1.0),
        ],
    )
    r1 = solve_placement(prob)
    r2 = solve_placement(prob)
    assert r1.status == 'SOLVED' and r1.stage_reached == 'discrete_search'
    assert r1.selected == r2.selected
    assert r1.selected.base[1] == 0.0  # analytic support elevation preserved
    assert r1.selected.min_clearance_measured_m >= 0.3

    # 4b. Search exhausted within narrow approved interval -> UNRESOLVED (not INFEASIBLE!).
    prob_exhausted = prob.model_copy(
        update={
            'axes': [SearchAxis(name='x', min_val=-0.2, max_val=0.2, step=0.1, preferred=0.0)],
            'max_evaluations': 32,
        }
    )
    r_unres = solve_placement(prob_exhausted)
    assert r_unres.status == 'UNRESOLVED'
    assert r_unres.best_rejected is not None
    assert r_unres.replan_options

    # 4c. Provable contradiction (object wider than locked host span minus clearance) -> INFEASIBLE!
    prob_infeasible = PlacementProblem(
        object_id='wide_stall',
        initial_base=[0.0, 0.0, 0.0],
        size=[4.0, 2.0, 3.0],
        min_clearance_m=0.5,
        host_bounds_xz=[-1.5, 1.5, -1.5, 1.5],  # available span 2.0 x 2.0 < 4.0 x 3.0
    )
    r_inf = solve_placement(prob_infeasible)
    assert r_inf.status == 'INFEASIBLE' and r_inf.stage_reached == 'preflight'


# ---------------------------------------------------------------------------
# 5. Single-Candidate Multi-Step Transaction: Crash Recovery & Stale Commit Rejection
# ---------------------------------------------------------------------------

def test_single_candidate_transaction_multistep_crash_recovery_and_stale_reject(tmp_path):
    ws = tmp_path / 'committed_ws'
    (ws / 'assets').mkdir(parents=True)
    (ws / 'assets/facade.py').write_text('VERSION = 1\n', encoding='utf-8')
    (ws / 'assets/neighbor.py').write_text('NEIGHBOR = 1\n', encoding='utf-8')
    rev_store = tmp_path / 'revision.json'
    write(rev_store, {'revision': 'rev_001', 'dependencies': {'iface_1': 'v1', 'lookdev': 'ld1'}})

    # 5a. Multi-step edit (intermediate incomplete step allowed, commit only after complete_for_quality=True)
    tx1 = SingleCandidateTransaction(tx_dir=tmp_path / 'tx1', committed_ws=ws, revision_store=rev_store)
    tx1.begin(tx_id='tx1', allowed_paths=['assets/facade.py'])
    tx1.apply_step(
        'remove_old_windows',
        lambda cand: (cand / 'assets/facade.py').write_text('VERSION = "wip"\n', encoding='utf-8'),
        complete_for_quality=False,
    )
    with pytest.raises(Failure) as inc_exc:
        tx1.commit(verify_fn=lambda _: (True, 'ok'))
    assert inc_exc.value.code == 'incomplete_transaction'

    tx1.apply_step(
        'install_new_windows',
        lambda cand: (cand / 'assets/facade.py').write_text('VERSION = 2\n', encoding='utf-8'),
        complete_for_quality=True,
    )
    done = tx1.commit(verify_fn=lambda cand: ('VERSION = 2' in (cand / 'assets/facade.py').read_text(), 'ok'))
    assert done.status == 'committed' and done.new_revision != 'rev_001'
    assert (ws / 'assets/facade.py').read_text() == 'VERSION = 2\n'

    # 5b. Crash recovery: interrupted mid-stepping rolls back cleanly without corrupting committed baseline.
    tx_crash = SingleCandidateTransaction(tx_dir=tmp_path / 'tx_crash', committed_ws=ws, revision_store=rev_store)
    tx_crash.begin(tx_id='tx_crash', allowed_paths=['assets/facade.py'])
    tx_crash.apply_step(
        'partial_edit',
        lambda cand: (cand / 'assets/facade.py').write_text('PARTIAL = True\n', encoding='utf-8'),
        complete_for_quality=False,
    )
    recovered = tx_crash.recover_if_crashed()
    assert recovered is not None and recovered.status == 'rolled_back'
    assert 'crash_recovery' in recovered.abort_reason
    assert (ws / 'assets/facade.py').read_text() == 'VERSION = 2\n'

    # 5c. Stale commit rejection: concurrent commit advances baseline before tx_stale commits.
    tx_stale = SingleCandidateTransaction(tx_dir=tmp_path / 'tx_stale', committed_ws=ws, revision_store=rev_store)
    tx_stale.begin(tx_id='tx_stale', allowed_paths=['assets/facade.py'], read_versions={'lookdev': 'ld1'})
    tx_stale.apply_step(
        'edit_on_old_base',
        lambda cand: (cand / 'assets/facade.py').write_text('VERSION = 99\n', encoding='utf-8'),
        complete_for_quality=True,
    )
    # Simulate another committed update advancing lookdev dependency version.
    cur = read(rev_store)
    cur['dependencies']['lookdev'] = 'ld2'
    write(rev_store, cur)
    with pytest.raises(Failure) as stale_exc:
        tx_stale.commit(verify_fn=lambda _: (True, 'ok'))
    assert stale_exc.value.code == 'stale_revision'
    assert (ws / 'assets/facade.py').read_text() == 'VERSION = 2\n'


# ---------------------------------------------------------------------------
# 6. Generic RoleTaskRunner, Q0 Zero-WM Real Reopen + Motion & Scene v2 Protocol Alignment
# ---------------------------------------------------------------------------

def test_role_runner_q0_zero_wm_real_reopen_motion_and_protocol_alignment(tmp_path):
    # 6a. Inspector strictly forbidden from LLM or generative WM tools.
    with pytest.raises(ValueError, match='requires_llm=False'):
        RoleSpec(role='Inspector', prompt_instructions='Run checks', requires_llm=True)
    with pytest.raises(ValueError, match='forbidden'):
        RoleSpec(
            role='Inspector',
            prompt_instructions='Run checks',
            requires_llm=False,
            allowed_tools=['inspect_geometry', 'request_design_reference'],
        )

    q0_policy = make_q0_policy()
    runner = RoleTaskRunner(run_dir=tmp_path / 'q0_runner', policy=q0_policy)
    builder_spec = RoleSpec(
        role='Builder',
        prompt_instructions='Build asset',
        allowed_tools=['inspect_geometry', 'request_design_reference'],
    )
    with pytest.raises(Failure) as wm_exc:
        runner.request_design_reference(role=builder_spec, purpose='WM1', payload={'q': 'test'})
    assert wm_exc.value.code == 'wm_disabled_by_policy'
    assert runner.telemetry()['inspector_llm_calls'] == 0
    assert runner.telemetry()['generative_wm_requests'] == 0

    # 6b. Real Q0 (arm='C', code-only) end-to-end run with real Blender reopen & moving object verification.
    plan = _minimal_plan()
    s4 = default_lookdev().freeze_at_s4()
    moving_src = """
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
    for col in list(obj.users_collection):
        col.objects.unlink(obj)
    collection.objects.link(obj)
    return anchor
"""
    ir = WorldIR(
        style='photoreal',
        environment={'lookdev': s4.model_dump()},
        prototypes=[
            Prototype(
                id='static_marker',
                authoring_mode='parametric',
                category='structure',
                brief='Static reference pier',
                checks=['grounded'],
                parametric=ParametricStyle(archetype='prop_solid'),
            ),
            Prototype(
                id='moving_craft',
                authoring_mode='motion_code',
                category='vehicle',
                brief='Moving test craft',
                checks=['moves_cleanly'],
            ),
        ],
        nodes=[
            RecursiveNode(
                id='pier_01',
                parent='main_zone',
                region='main_zone',
                depth=1,
                layer='core',
                accessible=True,
                authoring_mode='parametric',
                prototype_id='static_marker',
                base=[-5.0, 0.0, 0.0],
                size=[2.0, 2.0, 2.0],
                brief='Static pier',
                checks=['grounded'],
            ),
            RecursiveNode(
                id='craft_01',
                parent='main_zone',
                region='main_zone',
                depth=1,
                layer='core',
                accessible=True,
                authoring_mode='motion_code',
                prototype_id='moving_craft',
                base=[0.0, 0.0, -3.0],
                size=[1.5, 1.0, 2.0],
                brief='Moving craft',
                checks=['moves_cleanly'],
            ),
        ],
        motion_graph=[
            {'node_id': 'craft_01', 'frames': [1, 25], 'points': [[0.0, 0.0, -3.0], [0.0, 0.0, 3.0]]}
        ],
        camera_graph=[
            {
                'frames': [1, 25],
                'points': [[6.0, 3.0, 6.0], [6.0, 5.0, 4.0]],
                'target': [0.0, 1.0, 0.0],
                'fov': 50.0,
            }
        ],
    )
    cfg = V5Config(arm='C', blender_capture_size=[128, 96], blender_capture_samples=2, max_capture_attempts=1)
    drivers = V5Drivers(
        plan_fn=lambda prompt, brief, wd, ledger: (plan, ir, _minimal_style()),
        coarse_hero_fn=lambda cur_ir, cur_plan, p, wd, ledger: {'moving_craft': moving_src},
        inspect_fn=lambda cur_ir, cap, wd, ledger: {
            'static_marker': {'geometry': 0.9, 'material': 0.85, 'spatial': 0.9, 'issues': []},
            'moving_craft': {'geometry': 0.9, 'material': 0.85, 'spatial': 0.9, 'motion': 0.92, 'issues': []},
        },
        independent_judge_fn=lambda brief, views, dynamic: {
            'overall': 0.88,
            'passed': True,
            'motion_pass_rate': 1.0,
            'findings': [{'index': 0, 'passed': True, 'evidence': 'Reopened craft displaced 6m', 'views': [next(iter(views))]}],
        },
        backend_cfg={'size': [128, 96], 'samples': 2},
    )
    run_dir = tmp_path / 'q0_run'
    state = run_v5(run_dir, 'a generic test courtyard with a moving craft', cfg, drivers)
    assert state['status'] == 'scored'
    assert state['metrics']['qwen_admission_rate'] is None  # Zero generative visual requests in Q0!
    assert state['deliverable']['status'] == 'reopened'

    # 6c. 3DCodeVerse Scene v2 lock & rubric alignment check (now strictly detects generic deliverable vs canal case!)
    coworld_root = Path(__file__).resolve().parents[2]
    mismatch = verify_protocol_alignment(
        coworld_root=coworld_root,
        case_id='scn_hard_canal_town',
        deliverable_dir=Path(state['deliverable']['deliverable_dir']),
        run_dir=run_dir,
        has_camera_evidence=True,
        has_temporal_evidence=True,
        independent_judge_isolated=True,
    )
    assert mismatch.locks_match_v531 is True
    assert mismatch.reopened_scene_present is True
    assert mismatch.deliverable_case_bound is False
    assert mismatch.status == 'misaligned'
    assert 'deliverable_case_mismatch' in mismatch.gaps

    ok_scores, weighted, errs = verify_scene_v2_scores(
        {
            'brief_fidelity': 0.9,
            'composition_and_camera': 0.85,
            'lighting_atmosphere': 0.88,
            'asset_quality_detail': 0.82,
            'spatial_coherence_scale': 0.9,
            'materials_shaders_effects': 0.84,
            'animation_life': 0.86,
            'technical_cleanliness': 0.92,
        }
    )
    assert ok_scores and not errs and 0.85 < weighted < 0.90


# ---------------------------------------------------------------------------
# Regression tests directly reproducing ALL 9 Review Findings (P0 + P1)
# ---------------------------------------------------------------------------

def test_review_p0_1_q0_arm_wires_all_wave1_modules_and_runs_code_refinement(tmp_path):
    """P0-1: Q0 arm is accepted by CLI, keeps full code refinement with 0 WM, and executes all Wave 1 modules."""
    args = cli_parser().parse_args(['generate', '--v5', '--ablation', 'Q0', '--run', 'r_q0', '--prompt', 'test'])
    assert args.ablation == 'Q0'

    plan = _minimal_plan()
    s4 = default_lookdev().freeze_at_s4()
    hero_v1 = """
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
    mat = bpy.data.materials.new('HeroV1')
    mat.use_nodes = True
    mat.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (0.4, 0.4, 0.4, 1.0)
    obj.data.materials.append(mat)
    for col in list(obj.users_collection):
        col.objects.unlink(obj)
    collection.objects.link(obj)
    return anchor
"""
    hero_v2 = hero_v1.replace('(0.4, 0.4, 0.4, 1.0)', '(0.85, 0.25, 0.2, 1.0)')

    ir = WorldIR(
        style='photoreal',
        environment={'lookdev': s4.model_dump()},
        prototypes=[
            Prototype(
                id='hero_tower',
                authoring_mode='hero_code',
                category='structure',
                brief='Refinable test tower',
                checks=['grounded'],
            ),
        ],
        nodes=[
            RecursiveNode(
                id='tower_01',
                parent='main_zone',
                region='main_zone',
                depth=1,
                layer='core',
                accessible=True,
                authoring_mode='hero_code',
                prototype_id='hero_tower',
                base=[0.0, 0.0, 0.0],
                size=[2.0, 3.0, 2.0],
                support_y=0.0,
                brief='Test hero tower',
                checks=['grounded'],
            ),
        ],
    )
    cfg = V5Config(
        arm='Q0',
        blender_capture_size=[128, 96],
        blender_capture_samples=2,
        max_capture_attempts=1,
        max_adaptive_rounds=1,
    )
    applied = {'hero': 0}

    def author_hero(packet, cand_ws):
        assert packet['mode'] == 'code_only' and packet['qwen_reference'] is None
        applied['hero'] += 1
        (cand_ws / 'assets/hero_tower.py').write_text(hero_v2, encoding='utf-8')

    def ab_accept(left, right, _meta):
        # Pick whichever side has higher red channel (hero_v2 is reddish vs neutral gray hero_v1).
        def red_mean(paths):
            with Image.open(next(iter(paths.values()))) as img:
                arr = np.asarray(img.convert('RGB'), dtype=np.float32)
            return float(arr[..., 0].mean() - arr[..., 2].mean())

        winner = 'A' if red_mean(left) > red_mean(right) else 'B'
        return BlindABVerdict(
            winner=winner, accepted=True, gain=0.15, geometry=0.92, material=0.92, spatial=0.92
        )

    drivers = V5Drivers(
        plan_fn=lambda prompt, brief, wd, ledger: (plan, ir, _minimal_style()),
        coarse_hero_fn=lambda cur_ir, cur_plan, p, wd, ledger: {'hero_tower': hero_v1},
        inspect_fn=lambda cur_ir, cap, wd, ledger: {
            'hero_tower': {'geometry': 0.65, 'material': 0.60, 'spatial': 0.85, 'issues': ['plain_surface']},
        },
        author_hero_fn=author_hero,
        ab_judge_fn=ab_accept,
        independent_judge_fn=lambda brief, views, dynamic: {
            'overall': 0.86,
            'passed': True,
            'findings': [{'index': 0, 'passed': True, 'evidence': 'Refined tower verified', 'views': [next(iter(views))]}],
        },
        backend_cfg={'size': [128, 96], 'samples': 2},
    )

    run_dir = tmp_path / 'q0_full_wired'
    state = run_v5(run_dir, 'a generic test courtyard with a tower', cfg, drivers)
    assert state['ablation_arm'] == 'Q0'
    assert state['status'] == 'scored'
    assert state['metrics']['qwen_admission_rate'] is None
    assert applied['hero'] >= 1
    assert len(state['refinement_outcomes']) >= 1
    assert any(o['accepted'] for o in state['refinement_outcomes'])

    # Verify ALL Wave 1 modules produced real artifacts inside run_dir!
    assert (run_dir / 'world/lookdev.json').is_file()
    assert (run_dir / 'world/placement-preflight.json').is_file()
    assert (run_dir / 'world/snapshots/latest.json').is_file()
    assert list((run_dir / 'world/snapshots').glob('invalidation-*.json'))
    assert list((run_dir / 'optimization').rglob('tx-journal.json'))
    assert (run_dir / 'v531/role-runner-telemetry.json').is_file()
    rr_tel = read(run_dir / 'v531/role-runner-telemetry.json')
    assert rr_tel['inspector_llm_calls'] == 0 and rr_tel['generative_wm_requests'] == 0
    assert (run_dir / 'v531/preview-and-walkthrough.json').is_file()
    pw = read(run_dir / 'v531/preview-and-walkthrough.json')
    assert pw['material_preview_cache']['misses'] >= 1
    assert pw['walkthrough_dedup']['misses'] >= 1
    assert (run_dir / 'v531/protocol-alignment.json').is_file()
    assert (run_dir / 'stage2/coarse-capture/post-render-checks.json').is_file()


def test_review_p0_2_stale_tx_never_clobbers_committed_workspace_and_crash_recovers(tmp_path):
    """P0-2: Stale Tx B based on V0 must NOT overwrite Tx A's committed V1, and mid-commit crash recovers."""
    ws = tmp_path / 'ws'
    (ws / 'assets').mkdir(parents=True)
    (ws / 'assets/mod.py').write_text('VAL = "base"\n', encoding='utf-8')
    rev_store = tmp_path / 'rev.json'
    write(rev_store, {'revision': 'V0', 'dependencies': {'lookdev': 'L0'}})

    # Open BOTH Tx A and Tx B from V0
    tx_a = SingleCandidateTransaction(tx_dir=tmp_path / 'txA', committed_ws=ws, revision_store=rev_store)
    tx_b = SingleCandidateTransaction(tx_dir=tmp_path / 'txB', committed_ws=ws, revision_store=rev_store)
    tx_a.begin(tx_id='txA', allowed_paths=['assets/mod.py'])
    tx_b.begin(tx_id='txB', allowed_paths=['assets/mod.py'])

    # Tx A commits V1 ("A")
    tx_a.apply_step('set_A', lambda c: (c / 'assets/mod.py').write_text('VAL = "A"\n', encoding='utf-8'), complete_for_quality=True)
    res_a = tx_a.commit(verify_fn=lambda _: (True, 'ok'))
    assert res_a.status == 'committed'
    state_after_a = read(rev_store)
    assert (ws / 'assets/mod.py').read_text() == 'VAL = "A"\n'

    # Tx B (based on V0) tries to commit -> rejected as stale AND MUST NOT clobber ws back to "base"!
    tx_b.apply_step('set_B', lambda c: (c / 'assets/mod.py').write_text('VAL = "B"\n', encoding='utf-8'), complete_for_quality=True)
    with pytest.raises(Failure) as exc:
        tx_b.commit(verify_fn=lambda _: (True, 'ok'))
    assert exc.value.code == 'stale_revision'
    assert read(rev_store)['revision'] == state_after_a['revision']
    assert (ws / 'assets/mod.py').read_text() == 'VAL = "A"\n'

    # Simulated mid-commit crash after backup rename -> recover_commit_intent finishes forward atomically!
    tx_c = SingleCandidateTransaction(tx_dir=tmp_path / 'txC', committed_ws=ws, revision_store=rev_store)
    tx_c.begin(tx_id='txC', allowed_paths=['assets/mod.py'])
    tx_c.apply_step('set_C', lambda c: (c / 'assets/mod.py').write_text('VAL = "C"\n', encoding='utf-8'), complete_for_quality=True)
    with pytest.raises(RuntimeError, match='simulated_crash_after_backup_rename'):
        tx_c.commit(verify_fn=lambda _: (True, 'ok'), _simulate_crash_point='after_backup_rename')
    rec = recover_commit_intent(ws, rev_store)
    assert rec is not None and rec['action'] == 'completed_swap_forward'
    assert (ws / 'assets/mod.py').read_text() == 'VAL = "C"\n'
    assert tx_c.recover_if_crashed().status == 'committed'


def test_review_p0_3_protocol_alignment_strict_case_hash_and_native_scene_v2_scorer(tmp_path):
    """P0-3: Empty inputs cannot pass aligned; load_case() hash matches; native Scene v2 caps/penalties work."""
    coworld_root = Path(__file__).resolve().parents[2]

    # 1. Missing case & deliverable with 3 booleans True -> MUST NOT return 'aligned'!
    empty_rep = verify_protocol_alignment(
        coworld_root=coworld_root,
        has_camera_evidence=True,
        has_temporal_evidence=True,
        independent_judge_isolated=True,
    )
    assert empty_rep.status != 'aligned'
    assert 'missing_case_id' in empty_rep.gaps
    assert 'missing_deliverable_dir' in empty_rep.gaps

    # 2. Native load_case('scn_hard_canal_town') MUST match canonical hash without double-hashing content_sha256!
    case = load_case(
        'scn_hard_canal_town',
        catalog=coworld_root / 'configs/cases.yaml',
        repo=coworld_root / 'vendor/3dcodeverse',
    )
    case_rep = verify_protocol_alignment(
        coworld_root=coworld_root,
        case_id='scn_hard_canal_town',
        case_entry=case,
    )
    assert case_rep.case_hash_verified is True
    assert case_rep.native_rubric_verified is True

    # 3. Native Scene v2 scorer applies binary defect penalties, caps, floors, and mandatory acceptance!
    high_scores = {
        'brief_fidelity': 0.92,
        'composition_and_camera': 0.90,
        'lighting_atmosphere': 0.90,
        'asset_quality_detail': 0.88,
        'spatial_coherence_scale': 0.92,
        'materials_shaders_effects': 0.88,
        'animation_life': 0.85,
        'technical_cleanliness': 0.94,
    }
    clean = score_with_native_scene_v2(
        coworld_root=coworld_root,
        scores=high_scores,
        defects_present={'floating_asset': False},
        acceptance_results={'must1': True, 'must2': True},
    )
    assert clean.passed is True and clean.overall > 0.85

    capped = score_with_native_scene_v2(
        coworld_root=coworld_root,
        scores=high_scores,
        defects_present={'floating_asset': True},
        acceptance_results={'must1': True, 'must2': True},
    )
    assert capped.penalties_total >= 0.10
    assert capped.overall <= 0.60  # floating_asset cap = 0.60 in pinned scene.yaml!
    assert capped.passed is False


def test_review_p1_4_and_5_clip_sync_black_frame_gate_and_opaque_hashed_wall(tmp_path):
    """P1-4 & P1-5: 0.075m near-clip blocked; black auto frame excluded from coverage; HASHED opaque wall not transparent."""
    plan = _minimal_plan()
    hashed_wall_src = """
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
    mat = bpy.data.materials.new('OpaqueHashedWall')
    mat.use_nodes = True
    # Simulate Blender 5.2 default blend_method='HASHED' on an ordinary opaque material!
    if hasattr(mat, 'blend_method'):
        mat.blend_method = 'HASHED'
    obj.data.materials.append(mat)
    for col in list(obj.users_collection):
        col.objects.unlink(obj)
    collection.objects.link(obj)
    return anchor
"""
    ir = WorldIR(
        style='photoreal',
        prototypes=[
            Prototype(id='opaque_wall', authoring_mode='hero_code', category='wall', brief='Opaque wall', checks=['opaque']),
            Prototype(
                id='target_box',
                authoring_mode='parametric',
                category='prop',
                brief='Target behind opaque wall',
                checks=['solid'],
                parametric=ParametricStyle(archetype='prop_solid'),
            ),
        ],
        nodes=[
            RecursiveNode(
                id='wall_01',
                parent='main_zone',
                region='main_zone',
                depth=1,
                layer='core',
                accessible=True,
                authoring_mode='hero_code',
                prototype_id='opaque_wall',
                base=[0.0, 0.0, 2.0],
                size=[5.0, 4.0, 0.4],
                brief='Opaque wall with HASHED blend_method',
                checks=['opaque'],
            ),
            RecursiveNode(
                id='tgt_01',
                parent='main_zone',
                region='main_zone',
                depth=1,
                layer='core',
                accessible=True,
                authoring_mode='parametric',
                prototype_id='target_box',
                base=[0.0, 0.0, 0.0],
                size=[1.0, 1.5, 1.0],
                brief='Target completely occluded by wall_01',
                checks=['solid'],
            ),
        ],
    )
    ws = tmp_path / 'ws_clip'
    backend = BlenderNativeBackend({'size': [128, 96], 'samples': 2})
    backend.assemble(ir, plan, ws, custom_sources={'opaque_wall': hashed_wall_src})

    inspector = DeterministicInspector(backend)
    # 1. Camera at 0.075m from wall face (wall face is z=2.2, cam at z=2.275) with default clip_start=0.10 -> INVALID!
    # 2. Camera looking through opaque HASHED wall at tgt_01 -> INVALID (target_occluded, transparent_ratio=0.0)!
    _, sels, summary = inspector.precheck_and_select(
        workspace=ws,
        out_dir=tmp_path / 'precheck_4_5',
        ir=ir,
        auto_target_candidates={
            'wall_01': [
                CameraSpec(name='too_close_075', position=[0.0, 1.5, 2.275], target=[0.0, 1.5, 2.0], fov=50.0),
                CameraSpec(name='safe_220', position=[0.0, 1.5, 2.42], target=[0.0, 1.5, 2.0], fov=50.0),
            ],
            'tgt_01': [
                CameraSpec(name='blocked_by_hashed', position=[0.0, 0.8, 4.0], target=[0.0, 0.8, 0.0], fov=50.0),
            ],
        },
    )
    assert sels['wall_01'].selected_camera.name == 'safe_220'
    assert len(sels['wall_01'].rejected_candidates) == 1
    assert any('near_clip' in r or 'near_plane' in r for r in sels['wall_01'].rejected_candidates[0].reasons)

    assert sels['tgt_01'].status == 'unverified'
    rej = sels['tgt_01'].rejected_candidates[0]
    assert rej.transparent_ratio == 0.0
    assert 'target_occluded' in rej.reasons

    # 3. Post-render black-frame gate zeroes out verified coverage for a black auto frame!
    black_png = tmp_path / 'black.png'
    Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8)).save(black_png)
    from coworld.backends.base import CaptureBundle

    fake_cap = CaptureBundle(
        backend='blender',
        capture_mode='exterior',
        cameras=[CameraSpec(name='focus_0_tgt_01_0', position=[0, 1, 3], target=[0, 1, 0])],
        rgb_paths={'focus_0_tgt_01_0': str(black_png)},
        mask_paths={},
        coverage={
            'tgt_01': {
                'per_view': {'focus_0_tgt_01_0': 4000},
                'pixels': 4000,
                'views': 1,
                'coverage_ratio': 0.5,
                'verified_views': 1,
                'status': 'verified',
                'components': {},
            }
        },
        out_dir=str(tmp_path),
    )
    checks_log: list[dict] = []
    invalid_views = _apply_post_render_gate(fake_cap, post_checks=checks_log)
    assert 'focus_0_tgt_01_0' in invalid_views
    assert fake_cap.coverage['tgt_01']['status'] == 'unverified'
    assert fake_cap.coverage['tgt_01']['verified_views'] == 0


def test_review_p1_6_material_preview_inherits_primary_light_not_index_0(tmp_path):
    """P1-6: S6 material preview must select role=='primary' light (even at index 1) and reflect energy changes."""
    backend = BlenderNativeBackend()
    fill = LightSpec(name='FillArea', light_type='AREA', role='fill', energy=0.5, location=[2.0, 2.0, 2.0], size_m=2.0)
    ld_dim = LookdevSnapshot(
        lights=[fill, LightSpec(name='KeySun', light_type='SUN', role='primary', energy=0.1, rotation_euler=[0.6, 0.1, 0.3])],
        sky=SkySpec(mode='gradient', color_rgba=[0.1, 0.15, 0.25, 1.0], horizon_rgba=[0.2, 0.18, 0.15, 1.0], strength=0.3),
        color_management=ColorManagementSpec(view_transform='Standard', exposure=0.0),
    ).freeze_at_s4()
    ld_bright = ld_dim.revise(
        lights=[fill, LightSpec(name='KeySun', light_type='SUN', role='primary', energy=20.0, rotation_euler=[0.6, 0.1, 0.3])],
    ).freeze_at_s4()

    r_dim = backend.render_material_preview(
        tmp_path / 'mat_dim',
        material_spec={'base_color': [0.7, 0.7, 0.7, 1.0], 'roughness': 0.5},
        lookdev=ld_dim.to_blender_payload(),
        long_edge_px=96,
        samples=2,
    )
    r_bright = backend.render_material_preview(
        tmp_path / 'mat_bright',
        material_spec={'base_color': [0.7, 0.7, 0.7, 1.0], 'roughness': 0.5},
        lookdev=ld_bright.to_blender_payload(),
        long_edge_px=96,
        samples=2,
    )
    assert r_dim['primary_light_name'] == 'KeySun' and r_bright['primary_light_name'] == 'KeySun'
    with Image.open(r_dim['primary_rgb']) as i1, Image.open(r_bright['primary_rgb']) as i2:
        diff = float(np.abs(np.asarray(i2, dtype=np.float32) - np.asarray(i1, dtype=np.float32)).mean())
    assert diff > 15.0  # 200x primary light energy change MUST clearly change preview pixels!


def test_review_p1_7_placement_vertical_lock_and_45deg_rotated_beam():
    """P1-7: Never violate support_y via discrete Y search, and allow 10x1 beam at 45 deg inside 8x8 host."""
    # Error A: obstacle at (0,0,0), support_y=0.0 locked, Y search axis tries to lift to y=1.0 -> MUST NOT solve!
    prob_a = PlacementProblem(
        object_id='crate_01',
        initial_base=[0.0, 0.0, 0.0],
        size=[1.0, 1.0, 1.0],
        support_y=0.0,
        obstacles=[ObstacleBox(id='blocker', base=[0.0, 0.0, 0.0], size=[1.0, 1.0, 1.0])],
        axes=[SearchAxis(name='y', min_val=0.0, max_val=2.0, step=0.5)],
    )
    res_a = solve_placement(prob_a)
    assert res_a.status != 'SOLVED'

    # Error B: 10x1 beam fits diagonally at 45 deg inside 8x8 host (7.778m <= 8.0m) -> MUST solve, NOT INFEASIBLE!
    prob_b = PlacementProblem(
        object_id='long_beam',
        initial_base=[0.0, 0.0, 0.0],
        size=[10.0, 0.5, 1.0],
        initial_yaw=0.0,
        host_bounds_xz=[-4.0, 4.0, -4.0, 4.0],
        axes=[SearchAxis(name='yaw', min_val=0.0, max_val=90.0, step=15.0)],
    )
    res_b = solve_placement(prob_b)
    assert res_b.status == 'SOLVED'
    assert abs(res_b.selected.yaw - 45.0) < 1e-6


def test_review_p1_8_walkthrough_dedup_isolates_frames_and_verifies_hash(tmp_path):
    """P1-8: Same camera_key across frame 1 and frame 2 must not overwrite frame 1; tampering invalidates hit."""
    dedup = WalkthroughDeduplicator(tmp_path / 'wt')
    calls = {'n': 0}

    def render_by_frame(reqs: list[WalkthroughRequest], out_dir: Path) -> dict[str, str]:
        calls['n'] += 1
        out = {}
        for r in reqs:
            p = out_dir / f'{r.camera_key}.png'
            # Encode frame number into pixel value so we can prove which frame was returned!
            val = min(255, r.frame * 50)
            Image.fromarray(np.full((16, 16, 3), val, dtype=np.uint8)).save(p)
            out[r.camera_key] = str(p)
        return out

    f1 = WalkthroughRequest(camera_key='cam_main', frame=1, position=[0, 2, 5], target=[0, 1, 0])
    f2 = WalkthroughRequest(camera_key='cam_main', frame=2, position=[0, 2, 5], target=[0, 1, 0])

    r1 = dedup.resolve_batch(scene_version_hash='s1', lookdev_hash='l1', requests=[f1], render_batch_fn=render_by_frame)
    r2 = dedup.resolve_batch(scene_version_hash='s1', lookdev_hash='l1', requests=[f2], render_batch_fn=render_by_frame)
    r1_again = dedup.resolve_batch(scene_version_hash='s1', lookdev_hash='l1', requests=[f1], render_batch_fn=render_by_frame)

    assert calls['n'] == 2  # r1_again was a cache hit
    assert r1_again['cam_main']['dedup_hit'] is True
    with Image.open(r1_again['cam_main']['rgb_path']) as im1, Image.open(r2['cam_main']['rgb_path']) as im2:
        assert int(np.asarray(im1)[0, 0, 0]) == 50   # Frame 1 pixels intact!
        assert int(np.asarray(im2)[0, 0, 0]) == 100  # Frame 2 pixels intact!

    # Tampering with cached PNG causes hash mismatch -> cache miss and clean re-render!
    Image.fromarray(np.full((16, 16, 3), 255, dtype=np.uint8)).save(r1_again['cam_main']['rgb_path'])
    r1_fixed = dedup.resolve_batch(scene_version_hash='s1', lookdev_hash='l1', requests=[f1], render_batch_fn=render_by_frame)
    assert calls['n'] == 3 and r1_fixed['cam_main']['dedup_hit'] is False
    with Image.open(r1_fixed['cam_main']['rgb_path']) as im1_fixed:
        assert int(np.asarray(im1_fixed)[0, 0, 0]) == 50


def test_review_p1_9_cross_version_915fa58_stage2_checkpoint_migrates(tmp_path, monkeypatch):
    """P1-9: Real 915fa58 unbuilt Stage 2 checkpoint (both v5_runner.py + v5_scene.py hashes) resumes cleanly."""
    from coworld.v5 import pipeline
    from coworld.workspace import filehash

    cfg = V5Config(arm='C')
    drivers = V5Drivers(plan_fn=lambda *_: None)

    def prior_915fa58(path):
        if path.name == 'v5_runner.py':
            return '5b790455548715bceaf8c90a31ac0058cd32a1b54a12221dfa1beea768c7c2fc'
        if path.name == 'v5_scene.py':
            return '44c2ee13507155eaddbd48ef9ad094f89be5d8b48c7606a3a921cd78f779ca1d'
        return filehash(path)

    with monkeypatch.context() as mp:
        mp.setattr(pipeline, 'filehash', prior_915fa58)
        old_state = run_v5(tmp_path, 'legacy stage2 prompt', cfg, drivers, prepare_only=True)
    old_state['current_stage'] = 'stage2_coarse'
    old_state['status'] = 'blocked'
    write(tmp_path / 'v5-state.json', old_state)

    # Unbuilt Stage 2 checkpoint from 915fa58 migrates cleanly!
    migrated = run_v5(tmp_path, None, cfg, drivers, resume=True, prepare_only=True)
    assert migrated['fingerprint'] != old_state['fingerprint']

    # Post-build stage3_anchor checkpoint from 915fa58 is STILL strictly rejected!
    old_state['current_stage'] = 'stage3_anchor'
    write(tmp_path / 'v5-state.json', old_state)
    with pytest.raises(Failure, match='backend changed'):
        run_v5(tmp_path, None, cfg, drivers, resume=True, prepare_only=True)
