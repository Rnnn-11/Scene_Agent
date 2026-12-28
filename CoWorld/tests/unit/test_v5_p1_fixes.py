"""Regression tests for CoWorld V5.3.1 P1-1 (stage budget), P1-2 (camera occlusion), and P1-3 (instance variation)."""

from __future__ import annotations

import ast
import colorsys
import hashlib
import math
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from coworld.backends.blender import BlenderNativeBackend
from coworld.optimization.priority import rebalance_heroes
from coworld.optimization.quality_map import QualityEntry, QualityMap
from coworld.scene_records import Acceptance, Region, ScenePlan
from coworld.v5.inspector import CameraPrecheckResult
from coworld.v5.paired_q import PairedQLimits
from coworld.world.ir import ParametricStyle, Prototype, RecursiveNode, TerrainProfile, WorldIR
from coworld.world.lookdev import lookdev_from_intent
from coworld.world.style import StyleBible

KIT_PATH = Path(__file__).resolve().parents[2] / 'runtime/blender/v5_kit.py'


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


def _load_kit_helpers() -> dict:
    src = KIT_PATH.read_text(encoding='utf-8')
    tree = ast.parse(src)
    wanted = {'instance_seed', 'instance_rand', 'modular_count', '_hex_to_rgba', 'jitter_rgba'}
    body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
    assert {n.name for n in body} == wanted
    ns: dict = {'colorsys': colorsys, 'hashlib': hashlib, 'math': math}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(KIT_PATH), 'exec'), ns)
    return ns


def test_p1_1_stage_reserved_repair_budget_and_parametric_promotion():
    """P1-1: Default paired_q reserves region+adaptive rounds, caps video calls, and promotes below-target parametric assets."""
    lim = PairedQLimits()
    assert lim.max_repair_rounds == 12
    assert lim.max_video_requests == 5
    # Heroes cannot starve region (3) or adaptive (2)
    assert lim.reserved_repair_rounds_after('stage3_anchor') == 5
    assert lim.reserved_repair_rounds_after('stage4_hero') == 5
    assert lim.reserved_repair_rounds_after('stage5_region', is_adaptive=False) == 2
    assert lim.reserved_repair_rounds_after('stage5_region', is_adaptive=True) == 0
    assert lim.reserved_repair_rounds_after('stage5_5_boundary') == 0

    # Small custom budgets (< 10) keep zero reserve for test backward compatibility.
    small = PairedQLimits(max_repair_rounds=4)
    assert small.reserved_repair_rounds_after('stage4_hero') == 0

    # Parametric building with 0.84 score + concrete defect IS promoted; clean 0.92 prop is NOT.
    p_house = Prototype(id='brick_gable', authoring_mode='parametric', category='building', brief='House', checks=['ok'])
    p_lamp = Prototype(id='lamp', authoring_mode='parametric', category='prop', brief='Lamp', checks=['ok'])
    ir = WorldIR(
        style='realistic',
        prototypes=[p_house, p_lamp],
        nodes=[
            RecursiveNode(
                id='h0', parent='r1', region='r1', depth=1, layer='secondary', accessible=True,
                authoring_mode='parametric', prototype_id='brick_gable', base=[0, 0, 0], size=[5, 8, 5], brief='H', checks=['ok']
            ),
            RecursiveNode(
                id='l0', parent='r1', region='r1', depth=1, layer='secondary', accessible=True,
                authoring_mode='parametric', prototype_id='lamp', base=[4, 0, 2], size=[0.4, 3, 0.4], brief='L', checks=['ok']
            ),
        ],
    )
    qm = QualityMap(target_score=0.90)
    qm.upsert(QualityEntry(target_id='brick_gable', requirement_importance=0.80, instance_coverage=0.55, multiview_visibility=0.75))
    qm.record_evidence(
        'brick_gable', evidence_coverage=1.0, view_count=4,
        geometry=0.84, material=0.82, spatial=0.86,
        issues=['Uniform dark panes across sibling houses'],
    )
    qm.upsert(QualityEntry(target_id='lamp', requirement_importance=0.30, instance_coverage=0.10, multiview_visibility=0.70))
    qm.record_evidence('lamp', evidence_coverage=1.0, view_count=4, geometry=0.92, material=0.91, spatial=0.94)

    revised, rep = rebalance_heroes(ir, qm, promote_threshold=0.45)
    assert rep['promoted_ids'] == ['brick_gable']
    assert revised.prototype_map()['brick_gable'].authoring_mode == 'hero_code'
    assert revised.prototype_map()['lamp'].authoring_mode == 'parametric'


def test_p1_2_and_p1_3_real_blender_camera_occlusion_and_instance_variation(tmp_path):
    """P1-2 & P1-3: Real Blender 5.2 precheck flags near-field foreground occlusion; v5_kit produces deterministic per-instance variation."""
    # Pure helper determinism & modular bay checks
    h = _load_kit_helpers()
    assert h['modular_count'](6.0, 2.0) == 3
    assert h['modular_count'](0.5, 2.0, lo=1) == 1
    c_a1 = h['jitter_rgba']((0.7, 0.4, 0.3, 1.0), 'house_west_0')
    c_a2 = h['jitter_rgba']((0.7, 0.4, 0.3, 1.0), 'house_west_0')
    c_b = h['jitter_rgba']((0.7, 0.4, 0.3, 1.0), 'house_west_1')
    assert c_a1 == c_a2 and c_a1 != c_b

    blender_bin = _find_blender5()
    if not blender_bin:
        pytest.skip('Blender 4/5 not available')
    sandbox = 'bwrap' if shutil.which('bwrap') else 'landlock'
    backend = BlenderNativeBackend({'blender_binary': blender_bin, 'sandbox': sandbox, 'timeout_s': 120})

    ld = lookdev_from_intent('Clear afternoon daylight', interior=False)
    plan = ScenePlan(
        intent_sha256='0' * 64,
        regions=[
            Region(
                id='main', zone='main', center=[0.0, 3.0, 0.0], extents=[20.0, 12.0, 20.0],
                editable_paths=['src/main.py'], neighbors=[], shared_resources=[],
            )
        ],
        spatial_relations=[],
        capabilities=['blender'],
        edit_granularity='prototype',
        assumptions=[],
        acceptance=[Acceptance(id='a0', text='buildings', intent_ids=['i0'], method='visual', hard=True)],
    )
    ir = WorldIR(
        style='realistic',
        interior=False,
        terrain=TerrainProfile(kind='flat', base_y=0.0),
        environment={'lookdev': ld.model_dump()},
        style_bible=StyleBible(
            architecture_language='rowhouses',
            geometry_vocabulary=['gable'],
            material_palette=['brick'],
            color_palette=['#A05040'],
            lighting=ld.lighting_intent,
            weather='clear',
            age_and_weathering='lightly weathered',
            vegetation='none',
        ),
        prototypes=[
            Prototype(
                id='house_proto',
                authoring_mode='parametric',
                category='building',
                brief='Pitched brick house',
                checks=['grounded'],
                parametric=ParametricStyle(
                    archetype='pitched_building',
                    material_family='plaster',
                    primary_color='#A86854',
                    trim_color='#E6DFD3',
                    accent_color='#3E5062',
                    facade_detail='shutters',
                ),
            )
        ],
        nodes=[
            RecursiveNode(
                id='house_a', parent='main', depth=1, region='main', layer='core', accessible=True,
                authoring_mode='parametric', prototype_id='house_proto',
                base=[-3.5, 0.0, 0.0], size=[4.0, 6.0, 3.6], grounded=True, brief='House A', checks=['grounded'],
            ),
            RecursiveNode(
                id='house_b', parent='main', depth=1, region='main', layer='core', accessible=True,
                authoring_mode='parametric', prototype_id='house_proto',
                base=[3.5, 0.0, 0.0], size=[4.0, 6.0, 3.6], grounded=True, brief='House B', checks=['grounded'],
            ),
        ],
        camera_graph=[
            {'points': [[0.0, 3.0, 9.0]], 'target': [0.0, 2.5, 0.0], 'fov': 50},
        ],
    )

    ws = tmp_path / 'ws_p1'
    backend.assemble(ir, plan, ws)
    gate = backend.validate_gates(ws, tmp_path / 'gates_p1', ir=ir)
    assert gate.passed, f'P1 varied parametric houses failed validation: {gate.errors}'

    # P1-2: Precheck one blocked formal camera (0.8m in front of house_a face) vs one clear formal camera.
    pc = backend.precheck_cameras(
        ws,
        tmp_path / 'precheck_p1',
        ir=ir,
        camera_specs=[
            {
                'name': 'shot_blocked',
                'position': [-3.5, 2.2, 2.55],  # 0.75m in front of house_a front wall (z=+1.8)
                'target': [-3.5, 2.2, 0.0],
                'fov': 50.0,
                'frame': 1,
                'formal': True,
            },
            {
                'name': 'shot_clear',
                'position': [0.0, 3.0, 9.0],
                'target': [0.0, 2.5, 0.0],
                'fov': 50.0,
                'frame': 1,
                'formal': True,
            },
        ],
    )
    by_name = {r['name']: CameraPrecheckResult.model_validate(r) for r in pc['results']}
    assert by_name['shot_blocked'].foreground_occlusion_warning is True
    assert (by_name['shot_blocked'].near_occlusion_ratio or 0.0) >= 0.32
    assert 'house_a' in by_name['shot_blocked'].near_occluders
    assert by_name['shot_blocked'].status == 'uncertain'

    assert by_name['shot_clear'].foreground_occlusion_warning is False
    assert by_name['shot_clear'].near_occlusion_ratio == 0.0
    assert by_name['shot_clear'].status == 'valid'


def test_multi_volume_floating_and_embedded_nodes_check_keel_not_superstructure():
    """ir_conflicts checks floats_on/embedded_in against the node's lowest solid volume, not upper rigging/decks."""
    from coworld.world.ir import SpatialRelation, Volume
    from coworld.world.massing import ir_conflicts

    plan = ScenePlan(
        intent_sha256='0' * 64,
        regions=[
            Region(
                id='water', zone='water', center=[0.0, 0.0, 0.0], extents=[20.0, 10.0, 20.0],
                editable_paths=['src/water.py'], neighbors=[], shared_resources=[],
            )
        ],
        spatial_relations=[],
        capabilities=['blender'],
        edit_granularity='prototype',
        assumptions=[],
        acceptance=[Acceptance(id='a0', text='boat floats', intent_ids=['i0'], method='visual', hard=True)],
    )
    ir = WorldIR(
        style='realistic',
        terrain=TerrainProfile(kind='flat', base_y=-1.0),
        prototypes=[
            Prototype(id='channel', authoring_mode='parametric', category='water', brief='water', checks=['ok']),
            Prototype(id='launch', authoring_mode='hero_code', category='boat', brief='boat', checks=['ok']),
        ],
        nodes=[
            RecursiveNode(
                id='water_reach', parent='water', depth=1, region='water', layer='core', accessible=True,
                authoring_mode='parametric', prototype_id='channel',
                base=[0.0, -1.0, 0.0], size=[16.0, 1.0, 16.0], grounded=True, brief='water', checks=['ok'],
            ),
            RecursiveNode(
                id='west_launch', parent='water', depth=1, region='water', layer='core', accessible=True,
                authoring_mode='hero_code', prototype_id='launch',
                base=[0.0, -0.22, 0.0], size=[1.4, 1.2, 4.0], grounded=False, brief='boat', checks=['ok'],
                volumes=[
                    Volume(id='hull', kind='solid', role='structure', base=[0.0, -0.22, 0.0], size=[1.4, 0.65, 4.0], grounded=False),
                    Volume(id='w_lines', kind='solid', role='structure', base=[0.0, 0.54, 0.0], size=[1.1, 0.45, 3.2], grounded=False),
                ],
            ),
        ],
        spatial_relations=[
            SpatialRelation(
                id='boat_floats', subject='west_launch', relation='floats_on', target='water_reach',
                allowed_immersion_m=[0.21, 0.23], tolerance_m=0.01,
            )
        ],
    )
    # Valid keel draft (0.0 - (-0.22) = 0.22 in [0.21, 0.23]) with upper volume at +0.54 MUST pass!
    errs = [e for e in ir_conflicts(ir, plan) if e.get('kind') == 'invalid_immersion']
    assert errs == []

    # Floating keel above waterline (+0.10 -> draft=-0.10) MUST STILL fail!
    bad_ir = ir.model_copy(
        update={
            'nodes': [
                ir.nodes[0],
                ir.nodes[1].model_copy(
                    update={
                        'volumes': [
                            Volume(id='hull', kind='solid', role='structure', base=[0.0, 0.10, 0.0], size=[1.4, 0.65, 4.0], grounded=False),
                            Volume(id='w_lines', kind='solid', role='structure', base=[0.0, 0.80, 0.0], size=[1.1, 0.45, 3.2], grounded=False),
                        ]
                    }
                ),
            ]
        }
    )
    bad_errs = [e for e in ir_conflicts(bad_ir, plan) if e.get('kind') == 'invalid_immersion']
    assert len(bad_errs) == 1 and bad_errs[0]['volume'] == 'hull'


def test_real_blender_float_cutout_keeps_moving_open_hull_interior_dry(tmp_path):
    """Real Blender 5.2 test: floats_on dynamic Boolean cutout removes water inside a moving open boat hull."""
    from coworld.world.ir import SpatialRelation
    from PIL import Image
    import numpy as np

    blender_bin = _find_blender5()
    if not blender_bin:
        pytest.skip('Blender 4/5 not available')
    sandbox = 'bwrap' if shutil.which('bwrap') else 'landlock'
    backend = BlenderNativeBackend({'blender_binary': blender_bin, 'sandbox': sandbox, 'timeout_s': 120})

    ld = lookdev_from_intent('Clear midday daylight', interior=False)
    plan = ScenePlan(
        intent_sha256='0' * 64,
        regions=[
            Region(
                id='canal', zone='canal', center=[0.0, 0.0, 0.0], extents=[16.0, 8.0, 16.0],
                editable_paths=['src/canal.py'], neighbors=[], shared_resources=[],
            )
        ],
        spatial_relations=[],
        capabilities=['blender'],
        edit_granularity='prototype',
        assumptions=[],
        acceptance=[Acceptance(id='a0', text='dry boat interior', intent_ids=['i0'], method='visual', hard=True)],
    )
    ir = WorldIR(
        style='realistic',
        interior=False,
        terrain=TerrainProfile(kind='flat', base_y=-1.0),
        environment={'lookdev': ld.model_dump()},
        style_bible=StyleBible(
            architecture_language='watercraft',
            geometry_vocabulary=['hull'],
            material_palette=['wood', 'water'],
            color_palette=['#8B5A2B', '#1E5B88'],
            lighting=ld.lighting_intent,
            weather='clear',
            age_and_weathering='lightly weathered',
            vegetation='none',
        ),
        prototypes=[
            Prototype(
                id='water_body', authoring_mode='parametric', category='water', brief='water', checks=['ok'],
                parametric=ParametricStyle(material_family='stone', primary_color='#0A55FF'),
            ),
            Prototype(
                id='open_skiff', authoring_mode='motion_code', category='boat', brief='open boat', checks=['ok'],
            ),
        ],
        nodes=[
            RecursiveNode(
                id='canal_water', parent='canal', depth=1, region='canal', layer='core', accessible=True,
                authoring_mode='parametric', prototype_id='water_body',
                base=[0.0, -1.0, 0.0], size=[14.0, 1.0, 14.0], grounded=True, brief='water', checks=['ok'],
            ),
            RecursiveNode(
                id='drifter', parent='canal', depth=1, region='canal', layer='core', accessible=True,
                authoring_mode='motion_code', prototype_id='open_skiff',
                base=[0.0, -0.22, -2.0], size=[1.6, 0.72, 3.6], grounded=False, brief='open boat', checks=['ok'],
            ),
        ],
        spatial_relations=[
            SpatialRelation(
                id='drifter_floats', subject='drifter', relation='floats_on', target='canal_water',
                allowed_immersion_m=[0.18, 0.26], tolerance_m=0.02,
            )
        ],
        motion_graph=[
            {'node_id': 'drifter', 'frames': [1, 25], 'points': [[0.0, -0.22, -2.0], [0.0, -0.22, 2.0]]}
        ],
        camera_graph=[
            {'frames': [1, 25], 'points': [[0.0, 3.2, -2.0], [0.0, 3.2, 2.0]], 'target': [0.0, 0.0, 0.0], 'fov': 45},
        ],
    )

    # Custom hollow open-top boat with bright warm red-orange wooden floorboard below waterline (y=-0.12)
    boat_src = """import bmesh, bpy, math
from mathutils import Vector

def build(spec, collection, root_origin):
    nid = spec['id']
    anchor = bpy.data.objects.new(nid, None)
    anchor.parent = root_origin
    anchor.location = Vector((float(spec['base'][0]), float(spec['base'][1]), float(spec['base'][2])))
    anchor.rotation_euler = (0.0, math.radians(float(spec.get('yaw') or 0.0)), 0.0)
    anchor['coworld_id'] = nid
    collection.objects.link(anchor)

    mat = bpy.data.materials.new(nid + '_wood')
    mat.use_nodes = True
    bsdf = next(n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    bsdf.inputs['Base Color'].default_value = (0.85, 0.22, 0.05, 1.0)
    bsdf.inputs['Roughness'].default_value = 0.7

    mesh = bpy.data.meshes.new(nid + '_hull')
    bm = bmesh.new()
    def part(sz, ctr):
        r = bmesh.ops.create_cube(bm, size=1.0)
        bmesh.ops.scale(bm, vec=Vector(sz), verts=r['verts'])
        bmesh.ops.translate(bm, vec=Vector(ctr), verts=r['verts'])
    part((1.6, 0.10, 3.6), (0.0, 0.05, 0.0))      # floor at y=-0.22..-0.12 (below waterline y=0!)
    part((0.10, 0.72, 3.6), (-0.75, 0.36, 0.0))   # port wall
    part((0.10, 0.72, 3.6), (0.75, 0.36, 0.0))    # starboard wall
    part((1.6, 0.72, 0.10), (0.0, 0.36, -1.75))   # stern
    part((1.6, 0.72, 0.10), (0.0, 0.36, 1.75))    # bow
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mat)
    obj = bpy.data.objects.new(nid + '_mesh', mesh)
    obj.parent = anchor
    obj['coworld_id'] = nid
    collection.objects.link(obj)
    return anchor
"""
    ws = tmp_path / 'ws_float_cutout'
    backend.assemble(ir, plan, ws, custom_sources={'open_skiff': boat_src})
    gate = backend.validate_gates(ws, tmp_path / 'gates_float', ir=ir)
    assert gate.passed, f'Float cutout broke validation: {gate.errors}'

    signatures = gate.checks['blender_reopen_and_bvh']['signatures']
    assert signatures['1']['canal_water'] != signatures['25']['canal_water']

    # Render straight down into the moving open boat cockpit at BOTH frame 1 (z=-2) and frame 25 (z=+2)!
    from coworld.backends.base import CameraSpec
    cap = backend.capture_views_and_masks(
        ws,
        tmp_path / 'cap_float',
        ir=ir,
        cameras=[
            CameraSpec(name='top_f1', position=[0.05, 5.5, -2.0], target=[0.0, -0.1, -2.0], fov=45.0, frame=1),
            CameraSpec(name='top_f25', position=[0.05, 5.5, 2.0], target=[0.0, -0.1, 2.0], fov=45.0, frame=25),
        ],
        width=128,
        height=128,
        samples=4,
    )
    for cname in ('top_f1', 'top_f25'):
        arr = np.asarray(Image.open(cap.rgb_paths[cname]).convert('RGB'), dtype=np.float32)
        # Center patch looks straight into the open cockpit floor (below waterline y=0!):
        # Must show warm wood (R >> B), NOT blue water (B > R)!
        center = arr[58:70, 58:70].mean(axis=(0, 1))
        assert center[0] > center[2] + 30.0, f'{cname} cockpit interior flooded with water! center RGB={center}'
        # Outer border looks at the surrounding water -> must still be blue (B > R)!
        outer = arr[4:16, 4:16].mean(axis=(0, 1))
        assert outer[2] > outer[0] + 20.0, f'{cname} surrounding water missing! outer RGB={outer}'


def test_open_shell_winding_flip_does_not_change_mesh_signature(tmp_path):
    """Real Blender 5.2 test: canonical triangle triples keep open-shell signatures stable across winding flips."""
    blender_bin = _find_blender5()
    if not blender_bin:
        pytest.skip('Blender 4/5 not available')
    sandbox = 'bwrap' if shutil.which('bwrap') else 'landlock'
    backend = BlenderNativeBackend({'blender_binary': blender_bin, 'sandbox': sandbox, 'timeout_s': 120})

    plan = ScenePlan(
        intent_sha256='0' * 64,
        regions=[
            Region(
                id='main', zone='main', center=[0.0, 1.0, 0.0], extents=[8.0, 6.0, 8.0],
                editable_paths=['src/main.py'], neighbors=[], shared_resources=[],
            )
        ],
        spatial_relations=[],
        capabilities=['blender'],
        edit_granularity='prototype',
        assumptions=[],
        acceptance=[Acceptance(id='a0', text='shell', intent_ids=['i0'], method='visual', hard=True)],
    )
    ir = WorldIR(
        style='realistic',
        interior=True,
        terrain=TerrainProfile(kind='flat', base_y=0.0),
        prototypes=[Prototype(id='fender', authoring_mode='hero_code', category='prop', brief='fender', checks=['ok'])],
        nodes=[
            RecursiveNode(
                id='cycle_0', parent='main', depth=1, region='main', layer='core', accessible=True,
                authoring_mode='hero_code', prototype_id='fender',
                base=[0.0, 0.0, 0.0], size=[1.0, 1.0, 1.0], grounded=True, brief='fender', checks=['ok'],
            )
        ],
    )

    def make_src(reverse_faces: bool) -> str:
        face_expr = '(3, 2, 1, 0)' if reverse_faces else '(0, 1, 2, 3)'
        return f"""import bpy, math
from mathutils import Vector

def build(spec, collection, root_origin):
    nid = spec['id']
    anchor = bpy.data.objects.new(nid, None)
    anchor.parent = root_origin
    anchor.location = Vector((0.0, 0.0, 0.0))
    anchor['coworld_id'] = nid
    collection.objects.link(anchor)
    mesh = bpy.data.meshes.new(nid + '_shell')
    verts = [(-0.4, 0.0, -0.4), (0.4, 0.0, -0.4), (0.4, 1.0, 0.4), (-0.4, 1.0, 0.4)]
    mesh.from_pydata(verts, [], [{face_expr}])
    mesh.update()
    obj = bpy.data.objects.new(nid + '_obj', mesh)
    obj.parent = anchor
    obj['coworld_id'] = nid
    collection.objects.link(obj)
    return anchor
"""

    ws_a, ws_b = tmp_path / 'ws_a', tmp_path / 'ws_b'
    backend.assemble(ir, plan, ws_a, custom_sources={'fender': make_src(False)})
    backend.assemble(ir, plan, ws_b, custom_sources={'fender': make_src(True)})
    ga = backend.validate_gates(ws_a, tmp_path / 'ga', ir=ir)
    gb = backend.validate_gates(ws_b, tmp_path / 'gb', ir=ir)
    assert ga.passed and gb.passed
    assert ga.checks['blender_reopen_and_bvh']['signatures'] == gb.checks['blender_reopen_and_bvh']['signatures']



