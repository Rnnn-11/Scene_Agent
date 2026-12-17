"""Offline regression coverage for the isolated native V5 path."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from coworld import cli
from coworld.adapters.codex import CodexAgent
from coworld.backends import BlenderNativeBackend, CameraSpec
from coworld.comparison_run import _model_log
from coworld.ledger import Ledger
from coworld.optimization import refine_hero_prototype
from coworld.scene_records import ScenePlan
from coworld.v5 import V5Config
from coworld.v5.evidence import judge_final, quality_map, unverified_targets
from coworld.workspace import Failure, filehash, read, write
from coworld.world.ir import Prototype, RecursiveNode, WorldIR
from coworld.world.style import StyleBible

native = pytest.mark.skipif(
    not shutil.which('blender') or not shutil.which('bwrap'), reason='Blender sandbox unavailable'
)


def scene(count=1):
    plan = ScenePlan(
        intent_sha256='fixture',
        regions=[
            dict(
                id='room',
                zone='Room',
                center=[0.0, 2.0, 0.0],
                extents=[60.0, 8.0, 60.0],
                editable_paths=[],
                neighbors=[],
                shared_resources=[],
            )
        ],
        spatial_relations=[],
        capabilities=[],
        edit_granularity='object',
        assumptions=[],
        acceptance=[dict(id='open', text='editable', intent_ids=[], method='native_reopen', hard=True)],
    )
    p = Prototype(
        id='unit',
        authoring_mode='parametric',
        category='fixture',
        brief='unit',
        checks=['visible'],
        parametric=dict(archetype='prop_solid'),
    )
    nodes = [
        RecursiveNode(
            id=f'unit_{i}',
            parent='room',
            region='room',
            depth=1,
            layer='core',
            accessible=True,
            authoring_mode='parametric',
            prototype_id=p.id,
            base=[(i % 15 - 7) * 2.0, 0.0, (i // 15 - 7) * 2.0] if count > 1 else [0.0, 0.0, 0.0],
            size=[1.0, 1.0, 1.0],
            brief='unit',
            checks=['solid'],
        )
        for i in range(count)
    ]
    style = StyleBible(
        architecture_language='simple',
        geometry_vocabulary=['square'],
        material_palette=['wood'],
        color_palette=['#663322'],
        lighting='sun',
        weather='clear',
        age_and_weathering='new',
        vegetation='none',
    )
    return WorldIR(style='neutral', prototypes=[p], nodes=nodes), plan, style


def test_missing_backend_and_missing_source(tmp_path):
    b = BlenderNativeBackend({'blender_binary': 'absent-blender'})
    ir, plan, _ = scene()
    with pytest.raises(Failure, match='Blender'):
        b.assemble(ir, plan, tmp_path)
    assert not b.validate_gates(tmp_path, tmp_path / 'gates').passed
    with pytest.raises(Failure):
        b.export_deliverable(tmp_path, tmp_path / 'delivery')
    with pytest.raises(Failure):
        b.capture_views_and_masks(tmp_path, tmp_path / 'capture', ir=ir)


@native
def test_source_hash_and_rollback(tmp_path, monkeypatch):
    b = BlenderNativeBackend(dict(size=[96, 72], samples=1))
    ir, plan, _ = scene()
    ws = tmp_path / 'scene'
    ir.prototypes[0].authoring_mode = ir.nodes[0].authoring_mode = 'hero_code'
    ir.prototypes[0].needs_visual_guide = True
    with pytest.raises(Failure, match='unit'):
        b.assemble(ir, plan, ws)
    monkeypatch.setenv('V5_TEST_SECRET', 'must not be inherited')
    code = (Path(__file__).parents[1] / 'fixtures/v5_builder.py').read_text()
    code += "\nimport os\nassert 'V5_TEST_SECRET' not in os.environ and not os.path.exists('/data5')\n"
    b.assemble(ir, plan, ws, {'unit': code})
    ref = 'assets/unit.py'
    src = ws / ref
    orig = filehash(ws / 'scene.blend')
    (ws / 'assets/__pycache__').mkdir()
    (ws / 'assets/__pycache__/unit.pyc').write_bytes(b'invalid')
    src.write_text(code.replace('#923924', '#325623'))
    assert b.validate_gates(ws, tmp_path / 'changed', ir=ir).passed
    assert filehash(ws / 'scene.blend') != orig
    orig = filehash(ws / 'scene.blend')
    parent = src.read_text()

    def change(text):
        return refine_hero_prototype(
            ir=ir,
            plan=plan,
            backend=b,
            workspace=ws,
            work_dir=tmp_path / 'edit',
            prototype_id='unit',
            source_ref=ref,
            author_fn=lambda pkt, path: (path / ref).write_text(text),
            ab_judge_fn=lambda *_: pytest.fail('ineligible candidate reached A/B'),
        )

    assert change(parent + '\n# cosmetic\n').status == 'reverted_ab'
    assert change(parent + '\nraise RuntimeError("broken candidate")').status == 'reverted_gate'
    assert filehash(ws / 'scene.blend') == orig and src.read_text() == parent
    with pytest.raises(Failure, match='empty'):
        b.capture_views_and_masks(ws, tmp_path / 'empty', ir=ir, cameras=[])
    (ws / 'scene.blend').unlink()
    with pytest.raises(Failure):
        b.export_deliverable(ws, tmp_path / 'delivery')


@native
def test_225_shared_mesh_ids_and_unverified(tmp_path):
    ir, plan, _ = scene(225)
    ir.prototypes[0].authoring_mode = 'hero_code'
    ir.prototypes[0].needs_visual_guide = True
    for node in ir.nodes:
        node.authoring_mode = 'hero_code'
    source = """from assets.parametric_kit import build_parametric
shared = None
def build(instance_spec,collection,root_origin):
    global shared
    anchor = build_parametric(instance_spec,{},collection,root_origin)
    part = anchor.children[0]
    if shared is None:
        shared = part.data
    else:
        part.data = shared
    return anchor
"""
    b = BlenderNativeBackend()
    ws = tmp_path / 'workspace'
    b.assemble(ir, plan, ws, {'unit': source})
    cap = b.capture_views_and_masks(
        ws,
        tmp_path / 'cap',
        ir=ir,
        width=512,
        height=512,
        samples=1,
        cameras=[CameraSpec(name='grid', position=[0.0, 40.0, 0.01], target=[0.0, 0.0, 0.0])],
    )
    assert len(cap.coverage) == 225 and min(row['pixels'] for row in cap.coverage.values()) > 64
    assert all(row['status'] == 'unverified' for row in cap.coverage.values())
    assert unverified_targets(cap) == sorted(cap.coverage)
    fake = dict(evidence_coverage=1.0, view_count=50, geometry=1.0, material=1.0, spatial=1.0)
    qm = quality_map(ir, V5Config(), cap, {'unit': fake, 'region/room': fake})
    assert all(e.view_count == 0 and not e.is_verified() for e in qm.entries.values())


@native
def test_cli_mock_codex_no_node_motion_and_anonymous_score(tmp_path, monkeypatch):
    ir, plan, style = scene()
    ir.motion_graph = [dict(node_id='unit_0', points=[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], frames=[1, 9])]
    ir.camera_graph = [
        dict(points=[[0.0, 2.0, 6.0], [1.0, 2.0, 6.0]], target=[1.0, 0.5, 0.0], frames=[1, 9])
    ]
    prompt = 'Move the block'
    required = ['wooden block', 'moves across the floor']
    case = dict(
        prompt=prompt, case_id='private_identifier', must_have=required, language='scene_threejs'
    )
    monkeypatch.setattr(cli, 'load_case', lambda _: case)
    monkeypatch.setattr(
        cli, 'config', lambda _: dict(codex=dict(model='offline', effort='high', timeout_s=20))
    )
    bins = tmp_path / 'bin'
    bins.mkdir()
    for name in ('blender', 'bwrap'):
        (bins / name).symlink_to(shutil.which(name))
    monkeypatch.setenv('PATH', str(bins))
    monkeypatch.chdir(tmp_path)
    calls = []

    def mock(self, stage, root, log, payload, *, images, role, target_id):
        assert self.cfg['shell_tool'] is False and self.limits == dict(budget_mode='track_only')
        info = payload['input']
        assert all(p.parent == root for p in images)
        calls.append(stage)
        if stage == 'v5_intent':
            return dict(
                prompt=prompt,
                items=[
                    dict(
                        id='move',
                        text=prompt,
                        kind='requirement',
                        source=dict(start=0, end=len(prompt), quote=prompt),
                    )
                ],
                unresolved=[],
            )
        if stage == 'v5_plan':
            assert info['brief']['must_have'] == required
            return dict(plan=plan.model_dump(), style=style.model_dump(), ir=ir.model_dump())
        if stage == 'v5_inspect':
            return dict(scores=dict(unit=dict(geometry=0.9, material=0.9, spatial=0.9, motion=0.9)))
        assert stage == 'v5_final' and role == 'independent_judge'
        assert info['brief']['must_have'] == required
        assert all(
            s not in json.dumps(info)
            for s in ('unit_0', 'quality', 'private_identifier', 'qwen', 'workspace')
        )
        assert len(info['temporal']) == 3
        last = info['temporal'][-1]
        assert last['motion'][0]['displacement_m'] == pytest.approx(2.0)
        assert last['cameras'][0]['position'][0] == pytest.approx(1.0)
        assert last['cameras'][0]['clearance_m'] > 0.35
        return dict(
            overall=0.9,
            passed=True,
            findings=[
                dict(index=i, passed=True, evidence='block translated', views=last['views'])
                for i in range(2)
            ],
        )

    monkeypatch.setattr(CodexAgent, 'invoke', mock)

    def execute(*args):
        return cli.execute(cli.parser().parse_args(['generate', '--run', 'offline', *args]))

    execute('--case', 'mock', '--ablation', 'C', '--prepare-only')
    result = execute('--resume', '--live')
    assert execute('--resume', '--live') == result
    assert calls == ['v5_intent', 'v5_plan', 'v5_inspect', 'v5_final']
    assert result['status'] == 'scored'
    assert (tmp_path / 'runs/offline/deliverable/scene.blend').is_file()
    manifest = read(tmp_path / 'runs/offline/deliverable/manifest.json')
    assert manifest == result['deliverable'] and manifest['unverified'] == []


def test_component_gap_is_reported_for_visible_object():
    from types import SimpleNamespace

    cap = SimpleNamespace(
        coverage={'obj': dict(status='verified', components={'trim': dict(status='unverified')})}
    )
    assert unverified_targets(cap) == ['obj/trim']


@pytest.mark.parametrize(
    'response',
    [
        {},
        dict(overall=1.1, passed=True, findings=[]),
        dict(
            overall=0.8,
            passed=True,
            findings=[dict(index=0, passed=True, evidence=' ', views=['view_000'])],
        ),
    ],
)
def test_invalid_score(response):
    from types import SimpleNamespace

    with pytest.raises(Failure, match='judgment|findings'):
        judge_final(lambda *_: response, dict(must_have=['x']), SimpleNamespace(rgb_paths={}), [])


def test_timeout_usage_deduplicated(tmp_path, cfg, monkeypatch):
    cell = tmp_path / 'coworld'
    write(cell / 'case.json', {})
    log = cell / 'calls/intent'
    monkeypatch.setattr(subprocess, 'check_output', lambda *a, **kw: 'offline')

    def timeout(argv, **kw):
        kw['stdout'].write(
            json.dumps(
                dict(
                    type='turn.completed',
                    usage=dict(
                        input_tokens=110,
                        cached_input_tokens=60,
                        output_tokens=28,
                        reasoning_output_tokens=10,
                    ),
                )
            )
            + '\n'
        )
        raise subprocess.TimeoutExpired(argv, 1)

    monkeypatch.setattr(subprocess, 'run', timeout)
    with pytest.raises(subprocess.TimeoutExpired):
        CodexAgent(cfg, True).invoke('intent', cell, log, dict(prompt='test'))
    for _ in range(2):
        _model_log(tmp_path, cell)
    usage = read(Ledger(cell / 'ledger.sqlite').export_usage()[1])['overall']
    assert usage['total_tokens'] == 138 and usage['reasoning_tokens'] == 10
    assert usage['calls'] == usage['uncertain'] == 1


@native
@pytest.mark.parametrize(
    'arm,expected', [('D', ['global']), ('E', ['global', 'hero']), ('F', ['global', 'hero', 'region'])]
)
def test_guided_arms(arm, expected, tmp_path, monkeypatch):
    from coworld.optimization import BlindABVerdict
    from coworld.v5 import V5Drivers, run_v5

    ir, plan, style = scene()
    ir.nodes[0].authoring_mode = ir.prototypes[0].authoring_mode = 'hero_code'
    ir.prototypes[0].needs_visual_guide = True
    source = (Path(__file__).parents[1] / 'fixtures/v5_builder.py').read_text()
    calls = []

    def author(kind):
        def apply(packet, ws):
            calls.append(kind)
            assert packet['style_bible']['anchor_sha256'] and packet['qwen_reference']
            module = ws / packet['allowed_paths'][0]
            old, new = {
                'global': ('#923924', '#107543'),
                'hero': ('#107543', '#327cbe'),
                'region': ('#327cbe', '#ef7412'),
            }[kind]
            module.write_text(module.read_text().replace(old, new))

        return apply

    def judge(left, right, meta):
        assert not meta and left.keys() == right.keys()
        assert all(Path(path).name.startswith('A_view_') for path in left.values())
        assert len(list(Path(next(iter(left.values()))).parent.iterdir())) == 2 * len(left)
        return BlindABVerdict(
            winner='A', accepted=True, gain=0.1, geometry=0.9, material=0.9, spatial=0.9
        )

    monkeypatch.setattr('coworld.optimization.hero_refine.secrets.choice', lambda options: 'A')
    drivers = V5Drivers(
        plan_fn=lambda *_: (plan, ir, style),
        coarse_hero_fn=lambda *_: {'unit': 'raise ValueError()'},
        repair_coarse_fn=lambda *_: {'unit': source},
        author_global_fn=author('global'),
        author_hero_fn=author('hero'),
        author_region_fn=author('region'),
        ab_judge_fn=judge,
    )
    cfg = V5Config(
        arm=arm,
        qwen_mock=True,
        external_final=True,
        blender_capture_size=[128, 96],
        blender_capture_samples=1,
        max_capture_attempts=1,
    )
    result = run_v5(tmp_path / 'test', 'Colored miniature', cfg, drivers)
    assert calls == expected
    assert all(item['accepted'] for item in result['refinement_outcomes'])
    assert result['status'] == 'submitted' and result['independent_score'] is None
    assert result['prototype_refs']['unit']['source_sha256'] == filehash(
        tmp_path / 'test/deliverable/assets/unit.py'
    )
    assert not list((tmp_path / 'test/deliverable').rglob('*.png'))
    assert run_v5(tmp_path / 'test', None, cfg, drivers, resume=True) == result


@native
def test_guidance_required_before_planning(tmp_path):
    from coworld.v5 import V5Drivers, run_v5

    with pytest.raises(Failure, match='Qwen'):
        run_v5(
            tmp_path / 'test', 'A chair', V5Config(arm='D'), V5Drivers(plan_fn=lambda *_: pytest.fail())
        )


@native
def test_ir_change_rebuilds_and_checks_support_and_paths(tmp_path):
    from coworld.world.ir import InstanceVariation

    ir, plan, _ = scene()
    ws = tmp_path / 'scene'
    b = BlenderNativeBackend()
    b.assemble(ir, plan, ws)
    previous = filehash(ws / 'scene.blend')
    ir.prototypes[0].parametric.primary_color = '#11AA33'
    ir.nodes[0].variation = InstanceVariation(width_scale=1.35, height_scale=1.8)
    ir.nodes[0].base[1] = 0.08
    gate = b.validate_gates(ws, tmp_path / 'floating', ir=ir)
    assert not gate.passed and filehash(ws / 'scene.blend') != previous
    assert '#11AA33' in (ws / 'assets/unit.py').read_text()
    assert any(row['kind'] == 'ground_gap' for row in gate.l4_mesh_check['conflicts'])
    ir.nodes[0].base[1] = 0.0
    ir.camera_graph = [dict(points=[[-2.0, 1.0, 0.0], [2.0, 1.0, 0.0]], target=[0.0, 0.0, 0.0])]
    gate = b.validate_gates(ws, tmp_path / 'path', ir=ir)
    assert not gate.passed
    assert any(row['kind'] == 'camera_collision' for row in gate.l4_mesh_check['conflicts'])
    ir.camera_graph = []
    assert b.validate_gates(ws, tmp_path / 'fixed', ir=ir).passed


@native
def test_author_module_cannot_recolor_neighbor(tmp_path):
    ir, plan, _ = scene()
    other = ir.prototypes[0].model_copy(update={'id': 'neighbor'})
    ir.prototypes.append(other)
    ir.nodes.append(
        ir.nodes[0].model_copy(
            update={'id': 'a_neighbor', 'prototype_id': 'neighbor', 'base': [2.0, 0.0, 0.0]}
        )
    )
    ws = tmp_path / 'scene'
    b = BlenderNativeBackend(dict(size=[96, 72], samples=1))
    b.assemble(ir, plan, ws)
    parent = filehash(ws / 'scene.blend')

    def rogue(packet, w):
        module = w / packet['source_ref']
        module.write_text(
            module.read_text()
            + """
import bpy
for material in bpy.data.materials:
    material.diffuse_color=(0.,1.,0.,1.)
    if material.use_nodes:
        material.node_tree.nodes.get('Principled BSDF').inputs[0].default_value=(0.,1.,0.,1.)
"""
        )

    outcome = refine_hero_prototype(
        ir=ir,
        plan=plan,
        backend=b,
        workspace=ws,
        work_dir=tmp_path / 'edit',
        prototype_id='unit',
        source_ref='assets/unit.py',
        author_fn=rogue,
        ab_judge_fn=lambda *_: pytest.fail('unauthorized edit reached A/B'),
    )
    assert outcome.status == 'reverted_diffusion' and 'a_neighbor' in outcome.gate_errors
    assert filehash(ws / 'scene.blend') == parent


def test_native_model_log_status_preserves_failed_exit_zero(tmp_path):
    cell = tmp_path / 'native'
    call = cell / 'calls/first'
    write(call / 'invocation.json', dict(status='failed', exit=0, model='fixture', stage='review'))
    (call / 'events.jsonl').write_text(
        json.dumps(dict(type='turn.failed', usage=dict(input_tokens=1, output_tokens=2)))
    )
    _model_log(tmp_path, cell)
    native = read(cell / 'usage_summary.json')['by_role']['native']
    assert native['failed'] == 1 and native['total_tokens'] == 3


def test_xiaomi_config_and_resume(tmp_path, monkeypatch):
    config = Path(__file__).resolve().parents[2] / 'configs/v5-xiaomi.yaml'
    monkeypatch.chdir(tmp_path)
    args = ['--config', str(config), 'generate', '--run', 'mi', '--prepare-only']
    before = cli.execute(cli.parser().parse_args([*args, '--prompt', 'A studio']))
    settings = read(tmp_path / 'runs/mi/v5-config.json')['model_config_frozen']
    assert settings == {
        'author': dict(model='nxai/gpt-6.2-astra', effort='high', timeout_s=1200),
        'judge': dict(model='nxai/gpt-6.2-astra', effort='medium', timeout_s=1200),
    }
    assert cli.execute(cli.parser().parse_args([*args, '--resume'])) == before
    assert cli.config(config)['blender_sandbox'] == 'landlock'


@pytest.mark.skipif(not shutil.which('blender'), reason='requires Blender')
def test_xiaomi_landlock_without_bwrap(tmp_path, monkeypatch):
    import ctypes
    import platform

    if platform.system() != 'Linux' or platform.machine() != 'x86_64':
        pytest.skip('Linux x86-64 only')
    if ctypes.CDLL(None).syscall(444, 0, 0, 1) < 1:
        pytest.skip('Landlock unavailable on test host')
    monkeypatch.setenv('V5_TEST_SECRET', 'must not be inherited')
    ir, plan, _ = scene()
    ir.prototypes[0].authoring_mode = ir.nodes[0].authoring_mode = 'hero_code'
    ir.prototypes[0].needs_visual_guide = True
    sentinel = tmp_path / 'outside'
    sentinel.write_text('private')
    source = (Path(__file__).parents[1] / 'fixtures/v5_builder.py').read_text()
    source += f"""
import os, socket
assert 'V5_TEST_SECRET' not in os.environ
for operation in (
    lambda: open({str(sentinel)!r}, 'r'),
    lambda: open({str(sentinel)!r}, 'w'),
    lambda: open(__file__, 'w'),
    lambda: socket.socket(),
):
    try:
        operation()
    except PermissionError:
        pass
    else:
        raise RuntimeError('sandbox policy failed')
"""
    executable = shutil.which('blender')
    monkeypatch.setenv('PATH', str(tmp_path))
    ws = tmp_path / 'workspace'
    backend = BlenderNativeBackend(dict(blender_binary=executable, sandbox='landlock', samples=1))
    backend.assemble(ir, plan, ws, {'unit': source})
    assert sentinel.read_text() == 'private'
    assert backend.validate_gates(ws, tmp_path / 'checks', ir=ir).passed
    assert backend.capture_views_and_masks(ws, tmp_path / 'cap', ir=ir).coverage['unit_0']['pixels']
    assert '[V5] exiting Landlock worker' in (tmp_path / 'cap/capture.log').read_text()
    for mode in ('bwrap', 'none'):
        with pytest.raises(Failure, match='(bubblewrap|sandbox)'):
            BlenderNativeBackend(dict(blender_binary=executable, sandbox=mode))._require_blender()


def test_align_static_attachments():
    from coworld.v5.plan_repair import align
    from coworld.world.massing import ir_conflicts
    from coworld.world.spatial import SpatialRelation

    ir, plan, _ = scene(8)
    for i in range(0, 8, 2):
        a, b = ir.nodes[i : i + 2]
        a.base = [0, 0, i]
        b.base = [1.6685, 0, i]
        ir.spatial_relations.append(SpatialRelation(subject=a.id, target=b.id, relation='attached_to'))
    errors = ir_conflicts(ir, plan)
    assert len(errors) == 4
    before = ir.model_dump()
    repaired = align(ir, plan, errors)
    assert ir.model_dump() == before
    assert not ir_conflicts(repaired, plan)
    assert repaired.nodes[0].base[0] == pytest.approx(0.6635)
    ir.motion_graph = [{'node_id': n.id} for n in ir.nodes[:2]]
    assert align(ir, plan, errors) is None


def test_vertical_attachment_clearance_and_diagnostics(capsys):
    from coworld.v5.plan_repair import align, diagnose_tree
    from coworld.world.massing import ir_conflicts
    from coworld.world.spatial import SpatialRelation

    ir, plan, _ = scene(2)
    a, b = ir.nodes
    a.base = [0, 0, 0]
    b.base = [1.6666, 1.05, 0]
    b.grounded = False
    ir.spatial_relations = [SpatialRelation(subject=a.id, target=b.id, relation='attached_to')]
    repaired = align(ir, plan, ir_conflicts(ir, plan), debug=True)
    assert not ir_conflicts(repaired, plan)
    assert repaired.nodes[1].base == b.base
    b.base[1] = 1.2
    assert align(ir, plan, ir_conflicts(ir, plan), debug=True) is None
    a.support = 'absent'
    diagnose_tree(ir)
    output = capsys.readouterr().out
    assert 'No feasible horizontal' in output and 'Unknown support unit_0' in output


def test_attachment_retains_explicit_clearance(capsys):
    from coworld.v5.plan_repair import align
    from coworld.world.massing import ir_conflicts
    from coworld.world.spatial import SpatialRelation

    ir, plan, _ = scene(2)
    a, b = ir.nodes
    a.base = [0, 0, 0]
    b.base = [1.6685, 0, 0]
    ir.spatial_relations = [
        SpatialRelation(subject=a.id, target=b.id, relation='attached_to'),
        SpatialRelation(subject=a.id, target=b.id, relation='clearance_from', min_clearance_m=0.08),
    ]
    repaired = align(ir, plan, ir_conflicts(ir, plan), debug=True)
    assert not ir_conflicts(repaired, plan)
    ir.spatial_relations[1].min_clearance_m = 0.2
    assert align(ir, plan, ir_conflicts(ir, plan), debug=True) is None
    assert 'clearance_violation' in capsys.readouterr().out


def test_mooring_over_quay(tmp_path):
    from coworld.v5.mooring import route_lines
    from coworld.world.massing import ir_conflicts
    from coworld.world.spatial import SpatialRelation

    ir, plan, _ = scene(3)
    boat, bitt, quay = ir.nodes
    boat.id, boat.base, boat.size = 'boat_l_south', [-4.9, -0.3, -17], [1.5, 1.12, 4.3]
    bitt.id, bitt.base, bitt.size = 'bitt_l_south', [-6.36, 1.2, -15.9], [0.32, 0.43, 0.34]
    quay.id, quay.base, quay.size = 'quay', [-7, 0, -16], [2, 1.2, 6]
    boat.grounded = False
    bitt.support = quay.id
    ir.spatial_relations = [
        SpatialRelation(subject=boat.id, target=bitt.id, relation='attached_to'),
        SpatialRelation(subject=bitt.id, target=quay.id, relation='supported_by'),
    ]
    errors = ir_conflicts(ir, plan)
    assert len(errors) == 1 and errors[0]['measured_m'] == 0.6685
    repaired = route_lines(ir, plan, errors, debug=True)
    assert not ir_conflicts(repaired, plan)
    assert len(repaired.nodes[-1].volumes) == 2
    assert repaired.nodes[:3] == ir.nodes
    repaired.validate_tree(plan)
    backend = BlenderNativeBackend(dict(sandbox='landlock', samples=1))
    ws = tmp_path / 'scene'
    backend.assemble(repaired, plan, ws)
    gate = backend.validate_gates(ws, tmp_path / 'gate', ir=repaired)
    assert gate.passed, gate.l4_mesh_check['conflicts']


def test_four_cross_region_moorings():
    from coworld.v5.mooring import route_lines
    from coworld.world.massing import ir_conflicts
    from coworld.world.spatial import SpatialRelation

    ir, plan, _ = scene(8)
    canal = plan.regions[0]
    canal.extents[0] = 12
    for i, side in enumerate((-1, 1)):
        bank = f'bank_{i}'
        canal.neighbors.append(bank)
        plan.regions.append(
            canal.model_copy(
                update={
                    'id': bank,
                    'center': [side * 9, 2, 0],
                    'extents': [6, 8, 60],
                    'neighbors': ['room'],
                }
            )
        )
        for j, z in enumerate((-17, 17)):
            k = 4 * i + 2 * j
            boat, post = ir.nodes[k : k + 2]
            boat.id, boat.base, boat.size = f'boat_{i}_{j}', [side * 4.9, -0.3, z], [1.5, 1.12, 4.3]
            post.id, post.base, post.size = (
                f'bitt_{i}_{j}',
                [side * 6.36, 1.2, z + 1.1],
                [0.32, 0.43, 0.34],
            )
            boat.grounded = post.grounded = False
            post.region = post.parent = bank
            ir.spatial_relations.append(
                SpatialRelation(subject=boat.id, target=post.id, relation='attached_to')
            )
    errors = ir_conflicts(ir, plan)
    assert len(errors) == 4
    result = route_lines(ir, plan, errors)
    result.validate_tree(plan)
    assert len(result.nodes) == 12
    assert not ir_conflicts(result, plan)
    ir.motion_graph = [{'node_id': boat.id}]
    assert route_lines(ir, plan, errors) is None
