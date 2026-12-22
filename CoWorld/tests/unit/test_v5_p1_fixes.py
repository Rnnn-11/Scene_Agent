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

