"""Regression coverage for parameterized assets, edit scope and matched-view decisions."""

import json
import math
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from coworld.guidance.visual_guide import run_visual_guidance
from coworld.optimization.hero_refine import BlindABVerdict, _blind, guidance_view
from coworld.optimization.region_refine import refine_region
from coworld.v5.agent_decisions import LookdevAdjustment, apply_lookdev_adjustment
from coworld.v5.evidence import quality_map
from coworld.v5.pipeline import CURRENT_RUNTIME_VERSIONS, _hero_queue
from coworld.v5.visual_calls import combine
from coworld.workspace import filehash
from coworld.world.lookdev import lookdev_from_intent

ROOT = Path(__file__).resolve().parents[2]


def test_pinned_workers_and_prompts():
    for name, expected in CURRENT_RUNTIME_VERSIONS.items():
        folder = 'runtime/blender' if name.endswith('.py') else 'src/coworld/prompts'
        assert filehash(ROOT / folder / name) == expected


def test_solar_angles_and_haze():
    for intent, sun, expected in [
        ('A 9-degree apricot sun', None, 9),
        ('Solar elevation: 11.5 degrees', {}, 11.5),
        ('Warm sunset at solar altitude 13°', {'elevation_deg': 7.5}, 7.5),
    ]:
        ld = lookdev_from_intent(intent, sun=sun, weather='Clear, light distance haze')
        assert ld.shared_state['time_of_day'] == 'golden_hour'
        x, y, _ = ld.lights[0].rotation_euler
        assert math.degrees(math.asin(math.cos(x) * math.cos(y))) == pytest.approx(expected)
        assert ld.sky.sun_elevation_deg == expected
        assert ld.lights[0].color_rgb[0] > ld.lights[0].color_rgb[2]
    assert lookdev_from_intent('Overcast sky', weather='haze').lights[0].angle_deg == 14
    assert lookdev_from_intent('9-degree camera tilt. Blue sky.', weather='haze').sky.sun_elevation_deg == 36
    assert lookdev_from_intent('sunset', interior=True, sun={'elevation_deg': 8}).atmosphere is None


def test_s4_preserves_authored_sun_direction_but_can_change_energy():
    trial = lookdev_from_intent('Warm directional light', sun={
        'direction_toward_sun': [1, 1, 0], 'angular_diameter_deg': 0.7,
    })
    adjustment = LookdevAdjustment(
        rationale='Reduce glare', sun_energy=1.0, sun_elevation_deg=55, sun_azimuth_deg=0,
        sun_angle_deg=4.0,
    )
    revised = apply_lookdev_adjustment(trial, adjustment)
    assert revised.lights[0].rotation_euler == pytest.approx([math.pi / 4, 0, math.pi / 2])
    assert revised.lights[0].angle_deg == 0.7
    assert revised.lights[0].energy == 1.0
    assert not revised.frozen


def test_uneditable_regions_do_not_spend_calls_or_steal_shared_edits(tmp_path):
    def instance(name, proto, zone, editable=True):
        return SimpleNamespace(id=name, prototype_id=proto, region=zone, editable=editable,
                               authoring_mode='parametric')

    nodes = [
        instance('one', 'barn', 'hill'), instance('two', 'barn', 'valley'),
        instance('lock', 'bench', 'hill', False), instance('box', 'box', 'shed'),
    ]
    protos = {key: SimpleNamespace(id=key, authoring_mode='parametric', priority=50)
              for key in ('barn', 'bench', 'box')}
    ir = SimpleNamespace(nodes=nodes, prototypes=list(protos.values()), prototype_map=lambda: protos,
                         motion_graph=[])
    refs = {key: {'source_ref': f'assets/{key}.py'} for key in protos}
    result = refine_region(ir=ir, plan=None, backend=None, workspace=tmp_path, work_dir=tmp_path,
                           region_id='hill', prototype_refs=refs, author_fn=None, ab_judge_fn=None,
                           guidance_executor=lambda *_: pytest.fail('uneditable region issued guidance'))
    assert result.status == 'skipped_no_scope' and not result.reverted
    cfg = SimpleNamespace(target_score=0.9, min_coverage=0.5, min_gain_delta=0.01,
                          max_capture_attempts=1, max_failed_repairs=2)
    cap = SimpleNamespace(cameras=[1, 2], coverage={
        n.id: dict(verified_views=2, views=2, coverage_ratio=0.32 if n.prototype_id == 'barn' else 0.01)
        for n in nodes
    })
    qm = quality_map(ir, cfg, cap, {k: dict(geometry=0.65, material=0.6, spatial=0.8) for k in protos})
    assert not qm.entries['region/hill'].editable
    assert not qm.entries['region/valley'].editable
    assert qm.entries['region/shed'].editable
    assert _hero_queue(ir, qm, ['box']) == ['barn', 'box']
    assert qm.next_action().target_id == 'barn'
    assert qm.entries['region/hill'].repair_attempts == 0


def test_blind_pair_excludes_unreadable_parent_but_rejects_new_black_view(tmp_path):
    def cap(prefix, colors):
        paths = {}
        for key, val in colors.items():
            p = tmp_path / f'{prefix}-{key}.png'
            Image.new('RGB', (24, 24), (val, val, val)).save(p)
            paths[key] = str(p)
        return SimpleNamespace(rgb_paths=paths, cameras=[SimpleNamespace(name=k) for k in paths],
                               temporal={}, mask_paths={'right': 'matching-mask'},
                               coverage={'obj': {'per_view': {'left': 600, 'right': 300}}})

    old = cap('old', dict(left=0, right=90))
    new = cap('new', dict(left=120, right=140))
    assert guidance_view(old, ['obj']) == (old.rgb_paths['right'], 'matching-mask')
    (tmp_path / 'private-order.json').write_text('{"candidate":"B"}')
    win = BlindABVerdict(winner='B', accepted=True, gain=0.3, material=0.65, other_scores={'material': 0.5})
    assert _blind(old, new, lambda *_: win, tmp_path)[1] == []
    assert json.loads((tmp_path / 'ab-decision.json').read_text())['paired_views'] == ['right']
    loss = win.model_copy(update={'material': 0.4})
    assert _blind(old, new, lambda *_: loss, tmp_path)[1] == ['material:0.5->0.4']
    assert not combine([win, loss]).accepted
    assert _blind(new, old, lambda *_: win, tmp_path)[1] == ['candidate_capture_failure:left']
    assert _blind(old, new, lambda *_: win.model_copy(update={'regression': True}), tmp_path)[1]


def test_rejected_attempt_has_actionable_reason_and_tracked_retry(tmp_path):
    source = tmp_path / 'source.png'
    image = Image.new('RGB', (100, 100), 'navy')
    image.paste('orange', (25, 20, 70, 90))
    image.save(source)
    prompts = []

    class Editor:
        def edit(self, **kw):
            prompts.append(kw['prompt'])
            (Image.new('RGB', (100, 100)) if len(prompts) == 1 else image).save(kw['out'])
            return {}

    result = run_visual_guidance(Editor(), dest_dir=tmp_path / 'ref', max_repairs=1,
                                 scope='region', target_id='garden', source_image=source,
                                 visible_context='Exterior', refinement_focus='Texture')
    first, second = result.generation_metrics['admission_attempts']
    assert 'collapsed' in first['rejection_codes']
    assert 'readable midtones' in prompts[1]
    assert first['reasons'] and all(reason not in prompts[1] for reason in first['reasons'])
    assert not first['admitted'] and second['admitted']


def test_blender_oriented_occupancy_and_segmented_void(tmp_path):
    blender = os.getenv('COWORLD_BLENDER_BIN') or shutil.which('blender')
    if not blender:
        pytest.skip('Blender required')
    script = tmp_path / 'verify.py'
    script.write_text("""
import bpy, math, sys
from mathutils import Vector, Matrix
sys.path.insert(0, sys.argv[-1])
from v5_kit import build_parametric
c = bpy.context.scene.collection
root = bpy.data.objects.new('origin', None)
c.objects.link(root)
for archetype, required in [
    ('pitched_building', {'roof', 'panel', 'body'}),
    ('lamp_fixture', {'stem', 'shade', 'cap'}),
    ('furniture_set', {'top', 'leg'}),
    ('tree_foliage', {'trunk', 'crown'}),
]:
    solid = dict(kind='solid', id='frame', base=[2, 0.5, -3], yaw=37, size=[2, 4, 3])
    spec = dict(id='renamed', base=[1, 0, -2], yaw=-18, scale=[2, 2, 2], size=[5, 6, 5], volumes=[solid])
    proto = dict(parametric=dict(archetype=archetype))
    a = build_parametric(spec, proto, c, root)
    bpy.context.view_layer.update()
    assert required <= {p.name.split('_')[1].split('.')[0] for p in a.children}
    for part in a.children:
        for v in part.data.vertices:
            x,y,z = Matrix.Rotation(-math.radians(37), 3, 'Y') @ (part.matrix_world @ v.co - Vector(solid['base']))
            assert abs(x) <= 1.0001 and -0.0001 <= y <= 4.0001 and abs(z) <= 1.5001
spec['volumes'] = [dict(solid, id=str(i), base=[i,0,0], size=[1,1,1], yaw=0,
                        kind='void' if i == 0 else 'solid') for i in (-1,0,1)]
a = build_parametric(spec, proto, c, root)
bpy.context.view_layer.update()
assert len(a.children) == 2
assert all(abs((p.matrix_world @ v.co).x) > 0.49 for p in a.children for v in p.data.vertices)
""")
    subprocess.run([blender, '-b', '-t', '2', '--factory-startup', '--python-exit-code', '1',
                    '-P', str(script), '--', str(ROOT / 'runtime/blender')], check=True, timeout=90)
