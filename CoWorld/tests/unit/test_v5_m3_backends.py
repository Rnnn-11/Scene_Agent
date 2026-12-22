"""Offline tests for CoWorld V5 M3: native Blender, L4 BVH, masks, and refinement loops."""
import shutil
from pathlib import Path

import pytest

from coworld.backends import BlenderNativeBackend, build_inspection_cameras, make_backend
from coworld.guidance import QwenDaemonClient
from coworld.optimization import (
    BlindABVerdict,
    QualityEntry,
    QualityMap,
    coordinate_boundary,
    issue_boundary_contract,
    refine_hero_prototype,
    refine_region,
)
from coworld.scene_records import ScenePlan
from coworld.workspace import Failure
from coworld.world.ir import (
    InstanceVariation,
    ParametricStyle,
    Prototype,
    RecursiveNode,
    SpatialRelation,
    StyleBible,
    WorldIR,
)


@pytest.fixture(autouse=True)
def fixed_order(monkeypatch):
    monkeypatch.setattr('coworld.optimization.hero_refine.secrets.choice',lambda labels:labels[1])


def sources(ir,*_):
    code = (Path(__file__).parents[1]/'fixtures/v5_builder.py').read_text()
    return {p.id:code for p in ir.prototypes if p.authoring_mode!='parametric'}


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


def _sample_outdoor_scene():
    plan = _plan([
        dict(id='west', zone='West', center=[-8., 4., 0.], extents=[10., 12., 16.],
             editable_paths=[], shared_resources=[], neighbors=['east']),
        dict(id='east', zone='East', center=[8., 4., 0.], extents=[10., 12., 16.],
             editable_paths=[], shared_resources=[], neighbors=['west']),
        dict(id='far_north', zone='FarNorth', center=[0., 4., -16.], extents=[20., 12., 10.],
             editable_paths=[], shared_resources=[], neighbors=[]),
    ])
    p_house = Prototype(
        id='courtyard_house', authoring_mode='parametric', category='building',
        brief='Multi-style masonry house', checks=['pitched roof'],
        parametric=ParametricStyle(archetype='pitched_building', primary_color='#a65a45'),
    )
    p_hero = Prototype(
        id='central_pavilion', authoring_mode='hero_code', category='landmark',
        brief='Focal pavilion', checks=['clear arch'], priority=90,
    )
    p_north = Prototype(
        id='north_tree', authoring_mode='parametric', category='foliage',
        brief='North boundary tree', checks=['canopy'],
        parametric=ParametricStyle(archetype='tree_foliage', primary_color='#4a7a42'),
    )
    nodes = [
        RecursiveNode(
            id='house_w', parent='west', region='west', depth=1, layer='core', accessible=True,
            authoring_mode='parametric', prototype_id='courtyard_house',
            base=[-8., 0., 0.], size=[4., 6., 4.], yaw=0.,
            variation=InstanceVariation(roof_style='pitched', primary_color='#a65a45', window_bays=3, seed=1),
            brief='West house', checks=['grounded'],
        ),
        RecursiveNode(
            id='pavilion_e', parent='east', region='east', depth=1, layer='core', accessible=True,
            authoring_mode='hero_code', prototype_id='central_pavilion',
            base=[6., 0., 0.], size=[4., 4., 4.], yaw=0.,
            brief='East pavilion', checks=['clear'],
        ),
        RecursiveNode(
            id='tree_n', parent='far_north', region='far_north', depth=1, layer='secondary', accessible=True,
            authoring_mode='parametric', prototype_id='north_tree',
            base=[0., 0., -16.], size=[3., 5., 3.], yaw=0.,
            brief='Far north tree', checks=['grounded'],
        ),
    ]
    relations = [
        SpatialRelation(
            subject='house_w', relation='adjacent_to', target='pavilion_e',
            tolerance_m=15.0, boundary_contract=True,
        ),
    ]
    style = StyleBible(
        architecture_language='weathered stone and warm brick',
        geometry_vocabulary=['pitched roofs', 'stone plinths'],
        material_palette=['brick', 'limestone', 'timber'],
        color_palette=['#a65a45', '#d5c7b2', '#4a7a42'],
        lighting='warm afternoon sun',
        weather='clear',
        detail_density='high',
        age_and_weathering='light weathering',
        vegetation='courtyard trees',
        forbidden_features=['neon'],
    )
    ir = WorldIR(
        style='warm masonry courtyard',
        style_bible=style,
        prototypes=[p_house, p_hero, p_north],
        nodes=nodes,
        spatial_relations=relations,
    )
    return ir, plan


def _sample_indoor_scene():
    plan = _plan([
        dict(id='studio', zone='Studio', center=[0., 2., 0.], extents=[10., 5., 10.],
             editable_paths=[], shared_resources=[], neighbors=[]),
    ])
    p_table = Prototype(
        id='studio_table', authoring_mode='parametric', category='furniture',
        brief='Timber desk', checks=['four legs'],
        parametric=ParametricStyle(archetype='furniture_set', primary_color='#8b6442', accent_color='#3a3a3a'),
    )
    p_chair = Prototype(
        id='studio_chair', authoring_mode='hero_code', category='furniture',
        brief='Reading chair', checks=['tucked cleanly'], priority=85,
    )
    nodes = [
        RecursiveNode(
            id='desk_01', parent='studio', region='studio', depth=1, layer='core', accessible=True, interior=True,
            authoring_mode='parametric', prototype_id='studio_table',
            base=[0., 0., 0.], size=[2.0, 0.8, 1.0], yaw=0., brief='Center desk', checks=['flat'],
        ),
        RecursiveNode(
            id='chair_01', parent='studio', region='studio', depth=1, layer='core', accessible=True, interior=True,
            authoring_mode='hero_code', prototype_id='studio_chair',
            base=[2.4, 0., 0.], size=[0.7, 0.9, 0.7], yaw=0., brief='Reading chair', checks=['upright'],
        ),
    ]
    ir = WorldIR(style='minimalist warm studio', interior=True, prototypes=[p_table, p_chair], nodes=nodes)
    return ir, plan


@pytest.mark.skipif(shutil.which('blender') is None, reason='Blender executable not installed')
def test_blender_outdoor_and_refinement_guards(tmp_path):
    ir, plan = _sample_outdoor_scene()
    backend = make_backend('blender')
    assert isinstance(backend, BlenderNativeBackend)

    # 1. render_proxy
    proxy = backend.render_proxy(ir, plan, tmp_path / 'proxy')
    assert Path(proxy['obj']).is_file() and Path(proxy['review']).is_file()

    # 2. compile_parametric + 3. assemble
    ws = tmp_path / 'ws_outdoor'
    asm = backend.assemble(ir, plan, ws,sources(ir))
    assert (ws / 'scene_main.py').is_file()
    assert set(asm.mounted_nodes) == {'house_w', 'pavilion_e', 'tree_n'}
    assert 'central_pavilion' in asm.prototype_refs

    # 4. validate_gates
    gates = backend.validate_gates(ws, tmp_path / 'gates_outdoor', ir=ir)
    assert gates.passed is True and gates.checks['py_syntax']['status'] == 'pass'

    # 5. capture_views_and_masks (checks exterior, indoor ring, and 4-view Hero camera rigs)
    cap_ext = backend.capture_views_and_masks(ws, tmp_path / 'cap_ext', ir=ir)
    assert cap_ext.capture_mode == 'exterior' and len(cap_ext.cameras) == 4
    cap_hero = backend.capture_views_and_masks(ws, tmp_path / 'cap_hero', ir=ir, hero_target='central_pavilion')
    assert cap_hero.capture_mode == 'hero_multiview'
    assert [c.role for c in cap_hero.cameras] == ['hero_front', 'hero_back', 'hero_side', 'hero_top']

    # 6. export_deliverable
    deliv = backend.export_deliverable(ws, tmp_path / 'deliverable_outdoor')
    assert deliv.status == 'reopened' and deliv.primary_file == 'scene.blend'

    # Stage 4 Hero Refinement safety gates:
    hero_ref = asm.prototype_refs['central_pavilion']['source_ref']
    other_ref = asm.prototype_refs['courtyard_house']['source_ref']
    orig_hero = (ws / hero_ref).read_text(encoding='utf-8')
    orig_other = (ws / other_ref).read_text(encoding='utf-8')

    qm = QualityMap()
    qm.upsert(QualityEntry(target_id='central_pavilion', requirement_importance=0.9, instance_coverage=0.3))
    qm.record_evidence('central_pavilion', evidence_coverage=0.9, view_count=4, geometry=0.70, material=0.70, spatial=0.90)

    # Gate A: Anti-diffusion rejects unauthorized edit to courtyard_house and restores BOTH files!
    def rogue_author(packet, workspace):
        (workspace / hero_ref).write_text(orig_hero + '\n# refined\n', encoding='utf-8')
        (workspace / other_ref).write_text(orig_other + '\n# unauthorized!\n', encoding='utf-8')

    res_diff = refine_hero_prototype(
        ir=ir, plan=plan, backend=backend, workspace=ws, work_dir=tmp_path / 'hero_diff',
        prototype_id='central_pavilion', source_ref=hero_ref,
        author_fn=rogue_author,
        ab_judge_fn=lambda b, a, m: BlindABVerdict(winner='B', accepted=True, gain=0.1),
        quality_map=qm,
    )
    assert res_diff.status == 'reverted_diffusion' and res_diff.reverted is True
    assert other_ref in res_diff.unauthorized_files
    assert (ws / hero_ref).read_text(encoding='utf-8') == orig_hero
    assert (ws / other_ref).read_text(encoding='utf-8') == orig_other

    # Gate B: Syntax break reverts automatically via validate_gates!
    def broken_syntax_author(packet, workspace):
        (workspace / hero_ref).write_text('def build( { broken syntax', encoding='utf-8')

    res_gate = refine_hero_prototype(
        ir=ir, plan=plan, backend=backend, workspace=ws, work_dir=tmp_path / 'hero_gate',
        prototype_id='central_pavilion', source_ref=hero_ref,
        author_fn=broken_syntax_author,
        ab_judge_fn=lambda b, a, m: BlindABVerdict(winner='B', accepted=True, gain=0.1),
        quality_map=qm,
    )
    assert res_gate.status == 'reverted_gate' and res_gate.reverted is True
    assert (ws / hero_ref).read_text(encoding='utf-8') == orig_hero

    # Gate C: Real 3D Blind A/B rejection reverts cleanly; acceptance updates QualityMap!
    def valid_author(packet, workspace):
        assert packet['prototype_id'] == 'central_pavilion'
        assert packet['style_bible'] is not None
        (workspace / hero_ref).write_text(orig_hero.replace('#923924','#107e86'), encoding='utf-8')

    res_ab_no = refine_hero_prototype(
        ir=ir, plan=plan, backend=backend, workspace=ws, work_dir=tmp_path / 'hero_ab_no',
        prototype_id='central_pavilion', source_ref=hero_ref,
        author_fn=valid_author,
        ab_judge_fn=lambda b, a, m: BlindABVerdict(winner='A', accepted=False, gain=0.0, remaining_issues=['flat cornice']),
        quality_map=qm,
    )
    assert res_ab_no.status == 'reverted_ab' and (ws / hero_ref).read_text(encoding='utf-8') == orig_hero

    res_ab_ok = refine_hero_prototype(
        ir=ir, plan=plan, backend=backend, workspace=ws, work_dir=tmp_path / 'hero_ab_ok',
        prototype_id='central_pavilion', source_ref=hero_ref,
        author_fn=valid_author,
        ab_judge_fn=lambda b, a, m: BlindABVerdict(winner='B', accepted=True, gain=0.15, geometry=0.88, material=0.86, spatial=0.92),
        quality_map=qm,
    )
    assert res_ab_ok.status == 'accepted' and '#107e86' in (ws / hero_ref).read_text(encoding='utf-8')
    assert qm.entries['central_pavilion'].geometry.score == 0.88

    # Stage 5.5 Boundary Contract: unrelated region pair (west, far_north) MUST be rejected!
    with pytest.raises(Failure, match='no explicit cross-region SpatialRelation'):
        issue_boundary_contract(ir, 'west', 'far_north', asm.prototype_refs)

    # Authorized pair (west, east) allows joint edit on west+east, but blocks touching far_north!
    contract = issue_boundary_contract(ir, 'west', 'east', asm.prototype_refs)
    assert contract.regions == ['east', 'west']
    north_ref = asm.prototype_refs['north_tree']['source_ref']
    assert north_ref not in contract.authorized_paths

    res_bnd_rogue = coordinate_boundary(
        ir=ir, plan=plan, backend=backend, workspace=ws, work_dir=tmp_path / 'bnd_rogue',
        region_a='west', region_b='east', prototype_refs=asm.prototype_refs,
        author_fn=lambda pkt, w: (w / north_ref).write_text('# rogue touch\n', encoding='utf-8'),
        ab_judge_fn=lambda b, a, m: BlindABVerdict(winner='B', accepted=True, gain=0.1),
    )
    assert res_bnd_rogue.status == 'reverted_diffusion' and north_ref in res_bnd_rogue.unauthorized_files

    res_bnd_ok = coordinate_boundary(
        ir=ir, plan=plan, backend=backend, workspace=ws, work_dir=tmp_path / 'bnd_ok',
        region_a='west', region_b='east', prototype_refs=asm.prototype_refs,
        author_fn=lambda pkt, w: (w / other_ref).write_text(orig_other.replace('#4a5c68','#156421'), encoding='utf-8'),
        ab_judge_fn=lambda b, a, m: BlindABVerdict(winner='B', accepted=True, gain=0.08, spatial=0.95),
    )
    assert res_bnd_ok.status == 'accepted' and '#156421' in (ws / other_ref).read_text(encoding='utf-8')

    # Stage 5 Region Refinement: west can edit courtyard_house, cannot edit far_north!
    cur_west = (ws / other_ref).read_text(encoding='utf-8')
    res_reg_rogue = refine_region(
        ir=ir, plan=plan, backend=backend, workspace=ws, work_dir=tmp_path / 'reg_rogue',
        region_id='west', prototype_refs=asm.prototype_refs,
        author_fn=lambda pkt, w: (w / north_ref).write_text('# cross-region leak\n', encoding='utf-8'),
        ab_judge_fn=lambda b, a, m: BlindABVerdict(winner='B', accepted=True, gain=0.1),
    )
    assert res_reg_rogue.status == 'reverted_diffusion'
    res_reg_ok = refine_region(
        ir=ir, plan=plan, backend=backend, workspace=ws, work_dir=tmp_path / 'reg_ok',
        region_id='west', prototype_refs=asm.prototype_refs,
        author_fn=lambda pkt, w: (w / other_ref).write_text(cur_west.replace('#156421','#2246b1'), encoding='utf-8'),
        ab_judge_fn=lambda b, a, m: BlindABVerdict(winner='B', accepted=True, gain=0.07, material=0.90),
    )
    assert res_reg_ok.status == 'accepted' and '#2246b1' in (ws / other_ref).read_text(encoding='utf-8')


@pytest.mark.skipif(shutil.which('blender') is None, reason='Blender executable not installed')
def test_blender_native_backend_real_indoor_bvh_masks_and_hero_refine(tmp_path):
    ir, plan = _sample_indoor_scene()
    backend = make_backend('blender')
    assert isinstance(backend, BlenderNativeBackend)

    # 1-3. Proxy + compile_parametric + native bpy assemble (.blend created!)
    ws = tmp_path / 'ws_blender'
    proxy = backend.render_proxy(ir, plan, tmp_path / 'proxy_b')
    assert Path(proxy['obj']).is_file()
    asm = backend.assemble(ir, plan, ws,sources(ir))
    assert (ws / 'scene_main.py').is_file() and (ws / 'scene.blend').is_file()

    # 4. Real Level-4 Blender BVHTree mesh validation passes for separated desk & chair!
    gates = backend.validate_gates(ws, tmp_path / 'gates_ok', ir=ir)
    assert gates.passed is True
    assert gates.l4_mesh_check['status'] == 'verified'
    assert gates.l4_mesh_check['source'] == 'blender_bvhtree'
    assert gates.l4_mesh_check['conflicts'] == []

    # 5. Real Cycles RGB + flat-emission instance masks + interior=True 360-degree ring capture!
    cap = backend.capture_views_and_masks(ws, tmp_path / 'cap_indoor', ir=ir, interior=True, width=128, height=96, samples=2)
    assert cap.capture_mode == 'interior_ring' and len(cap.cameras) == 4
    assert len(cap.rgb_paths) == 4 and all(Path(p).is_file() for p in cap.rgb_paths.values())
    assert len(cap.mask_paths) == 4 and all(Path(p).is_file() for p in cap.mask_paths.values())
    # Real pixel coverage extracted from rendered instance masks!
    assert cap.coverage['desk_01']['pixels'] > 0 and cap.coverage['chair_01']['pixels'] > 0

    # Verify Level-4 BVHTree CATCHES a genuine overlapping mesh when no SpatialRelation exempts it!
    bad_ir = ir.model_copy(update={
        'nodes': [
            ir.nodes[0],
            ir.nodes[1].model_copy(update={'base': [0.2, 0., 0.]}),  # chair shoved right into desk!
        ]
    })
    ws_bad = tmp_path / 'ws_blender_bad'
    backend.assemble(bad_ir, plan, ws_bad,sources(ir))
    bad_gates = backend.validate_gates(ws_bad, tmp_path / 'gates_bad', ir=bad_ir)
    assert bad_gates.passed is False
    assert bad_gates.l4_mesh_check['status'] == 'failed'
    assert any(c['kind'] == 'l4_mesh_overlap' for c in bad_gates.l4_mesh_check['conflicts'])

    # Containment cannot excuse a real intersection.
    exempt_ir = bad_ir.model_copy(update={
        'spatial_relations': [SpatialRelation(subject='chair_01', relation='contained_in', target='desk_01')]
    })
    exempt_gates = backend.validate_gates(ws_bad, tmp_path / 'gates_exempt', ir=exempt_ir)
    assert not exempt_gates.passed and exempt_gates.l4_mesh_check['conflicts']

    # Full Stage 4 Hero Refinement on real Blender + mock Qwen daemon (verifying Qwen never leaks to Blind A/B!).
    chair_ref = asm.prototype_refs['studio_chair']['source_ref']
    orig_chair = (ws / chair_ref).read_text(encoding='utf-8')
    seen_judge_paths = []

    def judge_real_only(before_views, after_views, meta):
        seen_judge_paths.extend(before_views.values())
        seen_judge_paths.extend(after_views.values())
        assert all('reference' not in p for p in seen_judge_paths)
        return BlindABVerdict(winner='B', accepted=True, gain=0.12, geometry=0.89, material=0.87, spatial=0.94)

    with QwenDaemonClient(mock=True, steps=2) as daemon:
        hero_out = refine_hero_prototype(
            ir=ir, plan=plan, backend=backend, workspace=ws, work_dir=tmp_path / 'hero_blender',
            prototype_id='studio_chair', source_ref=chair_ref,
            author_fn=lambda pkt, w: (w / chair_ref).write_text(orig_chair.replace('#923924','#226644'), encoding='utf-8'),
            ab_judge_fn=judge_real_only,
            daemon=daemon,
        )
    assert hero_out.status == 'accepted' and hero_out.guidance_tier == 'Appearance Only'
    assert len(seen_judge_paths) == 8  # 4 real before views + 4 real after views

    # 6. Isolated native .blend reopen deliverable export!
    deliv = backend.export_deliverable(ws, tmp_path / 'deliverable_blender')
    assert deliv.status == 'reopened' and deliv.primary_file == 'scene.blend'
    assert 'scene.blend' in deliv.hashes and 'scene_main.py' in deliv.hashes
