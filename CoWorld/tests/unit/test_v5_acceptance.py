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
        if stage == 'v5_lookdev':
            assert images and info['attached_views']
            return dict(keep_current=True, rationale='Readable views and consistent shadows.')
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
    assert calls == ['v5_intent', 'v5_plan', 'v5_lookdev', 'v5_inspect', 'v5_final']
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


@pytest.mark.parametrize('ids', [('boat_a', 'bitt_b'), ('frame', 'bracket'), ('a', 'b')])
def test_plan_repair_is_independent_of_object_names(tmp_path, monkeypatch, ids):
    from coworld.v5.live_drivers import make_live_drivers

    ir, plan, style = scene(2)
    a, b = ir.nodes
    a.id, b.id = ids
    a.base, b.base = [0, 0, 0], [1.4, 0, 0]
    b.grounded = False
    from coworld.world.spatial import SpatialRelation

    ir.spatial_relations = [SpatialRelation(subject=a.id, target=b.id, relation='attached_to')]
    cfg = V5Config(model_config_frozen={'author': {'model': 'mock', 'effort': 'low', 'timeout_s': 1}})
    write(tmp_path / 'intent.json', {})

    def respond(*args, **kwargs):
        return {'ir': ir.model_dump(), 'plan': plan.model_dump(), 'style': style.model_dump()}

    monkeypatch.setattr(CodexAgent, 'invoke', respond)
    drivers = make_live_drivers(tmp_path, cfg)
    _, result, _ = drivers.plan_fn('', {}, tmp_path, None)
    assert [n.id for n in result.nodes] == list(ids)
    assert result.nodes[0].base == pytest.approx([0.395, 0, 0])
    assert result.spatial_relations == ir.spatial_relations
    b.base[1] = 1.3
    with pytest.raises(Failure, match='adjacency_gap'):
        drivers.plan_fn('', {}, tmp_path, None)


def repair_drivers(tmp_path, monkeypatch, respond):
    from coworld.v5.live_drivers import make_live_drivers

    config = {'model': 'offline', 'effort': 'low', 'timeout_s': 1}
    cfg = V5Config(model_config_frozen={'author': config, 'judge': config})
    write(tmp_path / 'intent.json', {})
    write(tmp_path / 'case.json', {'prompt': 'assembly'})
    monkeypatch.setattr(CodexAgent, 'invoke', respond)
    return make_live_drivers(tmp_path, cfg)


def test_plan_patch_rolls_back_and_preserves_unrelated_nodes(tmp_path, monkeypatch):
    ir, plan, style = scene(3)
    ir.nodes[1].base = list(ir.nodes[0].base)
    calls = []

    def respond(self, stage, root, log, payload, **kwargs):
        calls.append(payload['response_schema']['title'])
        if len(calls) == 1:
            return {'ir': ir.model_dump(), 'plan': plan.model_dump(), 'style': style.model_dump()}
        assert stage == 'v5_plan'
        if len(calls) == 2:
            return {'translations': {'unit_2': [0, 0, 1]}}
        assert 'outside editable' in payload['input']['feedback']['error']
        return {'translations': {'unit_1': [0, 0, 2]}}

    drivers = repair_drivers(tmp_path, monkeypatch, respond)
    _, result, _ = drivers.plan_fn('', {}, tmp_path, None)
    assert calls == ['Proposal', 'PlanPatch', 'PlanPatch']
    assert result.nodes[2] == ir.nodes[2]
    assert result.nodes[1].base[2] == ir.nodes[1].base[2] + 2
    assert read(tmp_path / 'optimization/plan-patch-0.json')['conflicts']
    assert not read(tmp_path / 'optimization/plan-patch-1.json')['conflicts']


def test_patch_adds_physical_connection_and_rejects_gaps():
    from coworld.v5.live_drivers import Proposal
    from coworld.v5.local_patch import PlanPatch, apply_patch
    from coworld.world.massing import ir_conflicts
    from coworld.world.spatial import SpatialRelation

    ir, plan, style = scene(2)
    a, b = ir.nodes
    a.base, b.base = [0, 0, 0], [0, 2, 0]
    b.grounded = False
    rel = SpatialRelation(subject=a.id, target=b.id, relation='attached_to', tolerance_m=0.02)
    ir.spatial_relations = [rel]
    proposal = Proposal(ir=ir, plan=plan, style=style)
    errors = ir_conflicts(ir, plan)
    proto = ir.prototypes[0].model_copy(update={'id': 'spacer'})
    node = a.model_copy(
        update={'id': 'joint', 'prototype_id': proto.id, 'base': [0, 1, 0], 'grounded': False}
    )
    patch = PlanPatch(connections=[{'relation_id': rel.id, 'prototype': proto, 'instance': node}])
    updated, remaining = apply_patch(proposal, errors, patch)
    assert not remaining and len(updated.ir.nodes) == 3
    assert [r.tolerance_m for r in updated.ir.spatial_relations] == [0.02, 0.02]
    node.base = [4, 1, 0]
    with pytest.raises(Failure, match='rolled back'):
        apply_patch(proposal, errors, patch)
    assert len(ir.nodes) == 2 and ir.spatial_relations == [rel]


def test_repair_intent_and_judge_only_when_invalid(tmp_path, monkeypatch):
    history = []

    def respond(self, stage, root, log, payload, **kwargs):
        history.append(stage)
        if history.count(stage) == 1:
            return {}
        assert payload['previous_response'] == {} and payload['validation_error']
        if stage == 'v5_intent':
            return {
                'prompt': 'abc',
                'unresolved': [],
                'items': [
                    {
                        'id': 'x',
                        'kind': 'requirement',
                        'text': 'abc',
                        'source': {'start': 0, 'end': 3, 'quote': 'abc'},
                    }
                ],
            }
        assert kwargs['role'] == 'independent_judge'
        return {
            'overall': 0.1,
            'passed': False,
            'findings': [
                {'index': 0, 'passed': False, 'evidence': 'missing shape', 'views': ['v']}
            ],
        }

    drivers = repair_drivers(tmp_path, monkeypatch, respond)
    assert drivers.intent_fn({'prompt': 'abc'}).prompt == 'abc'
    from PIL import Image

    path = tmp_path / 'image.png'
    Image.new('RGB', (4, 4)).save(path)
    result = drivers.independent_judge_fn({'must_have': ['x']}, {'v': path}, [])
    assert not result['passed'] and history == ['v5_intent'] * 2 + ['v5_final'] * 2


def test_rejected_reference_retries_in_separate_directory(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from coworld.guidance import visual_guide

    calls = []

    def generate(daemon, **kwargs):
        calls.append(kwargs)
        return SimpleNamespace(
            generation_metrics={},
            admitted=len(calls) == 2,
            admission=SimpleNamespace(reasons=['layout']),
        )

    monkeypatch.setattr(visual_guide, '_generate_reference', generate)
    result = visual_guide.run_visual_guidance(
        None, dest_dir=tmp_path / 'anchor', seed=4, max_repairs=2, refinement_focus='structure'
    )
    assert result.admitted and [x['seed'] for x in calls] == [4, 5]
    assert calls[0]['dest_dir'] != calls[1]['dest_dir'] and 'layout' in calls[1]['refinement_focus']


def test_capture_retry_is_bounded_and_preserves_integrity(tmp_path):
    from types import SimpleNamespace
    from coworld.v5.evidence import inspect_views

    calls = []

    def capture(ws, dest, **kwargs):
        calls.append(dest)
        raise Failure('invalid_capture' if len(calls) < 2 else 'stale_revision', 'changed')

    with pytest.raises(Failure, match='changed') as exc:
        inspect_views(
            SimpleNamespace(capture_views_and_masks=capture),
            tmp_path,
            tmp_path / 'atlas',
            scene()[0],
            V5Config(),
        )
    assert exc.value.code == 'stale_revision' and len(calls) == 2 and calls[0] != calls[1]


def test_resume_old_plan_receipts_only_invokes_new_patch(tmp_path, monkeypatch):
    from coworld.v5.live_drivers import Proposal, make_live_drivers
    from coworld.workspace import canonical, digest
    from coworld.world.massing import ir_conflicts

    ir, plan, style = scene(2)
    ir.nodes[1].base = list(ir.nodes[0].base)
    cfg = V5Config(
        model_config_frozen={'author': {'model': 'mock', 'effort': 'low', 'timeout_s': 1}}
    )
    write(tmp_path / 'intent.json', {})
    payload = {'input': {}, 'response_schema': Proposal.model_json_schema()}
    key = digest(canonical(['v5_plan', payload, []]))
    config = dict(cfg.model_config_frozen['author'], shell_tool=False)
    template = (Path(__file__).parents[2] / 'src/coworld/prompts/v5_plan.md').read_text()
    for i in range(3):
        folder = tmp_path / 'calls/v5_plan' / key / str(i)
        folder.mkdir(parents=True)
        prompt = template + '\n' + json.dumps(payload, ensure_ascii=False)
        (folder / 'prompt.txt').write_text(prompt)
        trial = ir.model_copy(deep=True)
        if i != 1:
            trial.nodes[0].support = 'unresolved'
        raw = Proposal(plan=plan, ir=trial, style=style).model_dump_json()
        write(folder / 'result.json', raw)
        write(
            folder / 'receipt.json',
            {
                'key': digest(canonical([str(folder), prompt, config, [], None])),
                'result_sha256': filehash(folder / 'result.json'),
                'tokens': 1,
            },
        )
        payload['validation_error'] = 'unknown support' if i != 1 else str(ir_conflicts(ir, plan))
    calls = []
    original = CodexAgent.invoke

    def invoke(self, stage, root, log, payload, **kw):
        if (log / 'receipt.json').exists():
            return original(self, stage, root, log, payload, **kw)
        calls.append(payload['response_schema']['title'])
        return {'translations': {'unit_1': [0, 0, 2]}}

    monkeypatch.setattr(CodexAgent, 'invoke', invoke)
    with pytest.raises(Failure) as exc:
        make_live_drivers(tmp_path, cfg, cached_only=True).plan_fn('', {}, tmp_path, None)
    assert exc.value.code == 'missing_cache' and not calls
    _, result, _ = make_live_drivers(tmp_path, cfg).plan_fn('', {}, tmp_path, None)
    assert not ir_conflicts(result, plan) and calls == ['PlanPatch']


@native
def test_gate_repair_restarts_from_clean_parent(tmp_path, monkeypatch):
    from coworld.optimization import BlindABVerdict

    ir, plan, _ = scene()
    ir.nodes[0].authoring_mode = ir.prototypes[0].authoring_mode = 'hero_code'
    ir.prototypes[0].needs_visual_guide = True
    source = (Path(__file__).parents[1] / 'fixtures/v5_builder.py').read_text()
    ws = tmp_path / 'workspace'
    b = BlenderNativeBackend(dict(size=[96, 72], samples=1))
    b.assemble(ir, plan, ws, {'unit': source})
    ref = 'assets/unit.py'
    calls = []

    def author(packet, candidate):
        calls.append(packet)
        assert (candidate / ref).read_text() == source
        if len(calls) == 1:
            (candidate / ref).write_text('raise ValueError("bad shape")')
        else:
            assert 'bad shape' in packet['repair']['failed_sources'][ref]
            assert packet['repair']['gate_errors']
            (candidate / ref).write_text(source.replace('#923924', '#349c98'))

    monkeypatch.setattr('coworld.optimization.hero_refine.secrets.choice', lambda _: 'A')
    outcome = refine_hero_prototype(
        ir=ir,
        plan=plan,
        backend=b,
        workspace=ws,
        work_dir=tmp_path / 'edit',
        prototype_id='unit',
        source_ref=ref,
        author_fn=author,
        max_repairs=1,
        ab_judge_fn=lambda *_: BlindABVerdict(winner='A', accepted=True, gain=0.3),
    )
    assert outcome.accepted and len(calls) == 2 and '#349c98' in (ws / ref).read_text()


def test_coarse_repair_merges_only_returned_modules(tmp_path, monkeypatch):
    ir, plan, _ = scene()
    ir.prototypes[0].authoring_mode = 'hero_code'
    ir.prototypes.append(ir.prototypes[0].model_copy(update={'id': 'other'}))
    old = {'unit': 'def build(): pass', 'other': 'def build(): return 1'}

    def respond(self, stage, root, log, payload, **kwargs):
        assert payload['input']['previous'] == old and not payload['input']['require_all']
        return {'files': {'unit': 'def build(): return 2'}}

    drivers = repair_drivers(tmp_path, monkeypatch, respond)
    result = drivers.repair_coarse_fn(ir, plan, old, 'unit failed', 0)
    assert result['other'] == old['other'] and result['unit'] != old['unit']


def test_partial_patch_preserves_improvement_and_rejects_protected_node():
    from coworld.v5.live_drivers import Proposal
    from coworld.v5.local_patch import PlanPatch, apply_patch
    from coworld.world.massing import ir_conflicts

    ir, plan, style = scene(4)
    ir.nodes[0].editable = False
    ir.nodes[1].base = list(ir.nodes[0].base)
    ir.nodes[3].base = list(ir.nodes[2].base)
    original = Proposal(plan=plan, ir=ir, style=style)
    conflicts = ir_conflicts(ir, plan)
    assert len(conflicts) == 2
    with pytest.raises(Failure, match='outside editable'):
        apply_patch(original, conflicts, PlanPatch(translations={'unit_0': [0, 0, 2]}))
    best, remaining = apply_patch(
        original, conflicts, PlanPatch(translations={'unit_1': [0, 0, 2]})
    )
    assert len(remaining) == 1
    final, remaining = apply_patch(best, remaining, PlanPatch(translations={'unit_3': [0, 0, 2]}))
    assert not remaining and final.ir.nodes[1] == best.ir.nodes[1]


def test_plan_structure_retry_identifies_exact_nodes(tmp_path, monkeypatch):
    ir, plan, style = scene()
    seen = []

    def respond(self, stage, root, log, payload, **kwargs):
        seen.append(dict(payload))
        proposed = ir.model_copy(deep=True)
        if len(seen) == 1:
            proposed.nodes[0].support = 'missing'
        return {'ir': proposed.model_dump(), 'plan': plan.model_dump(), 'style': style.model_dump()}

    drivers = repair_drivers(tmp_path, monkeypatch, respond)
    drivers.plan_fn('', {}, tmp_path, None)
    assert len(seen) == 2
    assert 'unit_0' in seen[1]['tree_issues'][0]
    assert seen[1]['previous_response']['ir']['nodes'][0]['support'] == 'missing'


@native
def test_float_draft_thin_surface_and_cached_replay(tmp_path, capsys):
    from coworld.v5.coarse_replay import replay_coarse
    from coworld.v5.pipeline import _store
    from coworld.v5.state import V5State
    from coworld.world.spatial import SpatialRelation

    ir, plan, _ = scene(2)
    a, b = ir.nodes
    a.base = [0.0, -0.25, 0.0]
    b.base = [0.0, -0.02, 0.0]
    b.size = [4.0, 0.02, 4.0]
    a.grounded = b.grounded = False
    ir.spatial_relations = [
        SpatialRelation(
            subject=a.id,
            target=b.id,
            relation='floats_on',
            allowed_immersion_m=[0.2, 0.3],
            tolerance_m=0.01,
        )
    ]
    run = tmp_path / 'cached'
    state = V5State(
        fingerprint='test',
        current_stage='stage2_coarse',
        snapshot=_store(run, {'ir': ir.model_dump(), 'plan': plan.model_dump()}),
        checkpoints={'coarse-sources': _store(run, {})},
    )
    write(run / 'v5-state.json', state.model_dump())
    write(run / 'v5-config.json', V5Config().model_dump())
    replay_coarse(run, shutil.which('blender'), 'bwrap')
    assert 'Coarse replay passed' in capsys.readouterr().out
    assert read(run / 'v5-state.json') == state.model_dump()
    a.base[1] = -0.5
    backend = BlenderNativeBackend()
    ws = tmp_path / 'scene'
    backend.assemble(ir, plan, ws)
    gate = backend.validate_gates(ws, tmp_path / 'check', ir=ir)
    assert any(c['kind'] == 'invalid_immersion' for c in gate.l4_mesh_check['conflicts'])


@native
def test_lateral_contact_requires_ground_and_real_attachment(tmp_path):
    from coworld.world.spatial import SpatialRelation

    ir, plan, _ = scene(2)
    a, b = ir.nodes
    a.base = [0.0, 0.0, 0.0]
    b.base = [1.0, 0.5, 0.0]
    b.grounded = False
    a.support = b.id
    ir.spatial_relations = [SpatialRelation(subject=a.id, target=b.id, relation='attached_to')]
    backend = BlenderNativeBackend()
    ws = tmp_path / 'scene'
    backend.assemble(ir, plan, ws)
    assert backend.validate_gates(ws, tmp_path / 'valid', ir=ir).passed
    a.base[1] = 0.2
    gate = backend.validate_gates(ws, tmp_path / 'bad', ir=ir)
    assert any(c['kind'] == 'support_gap' for c in gate.l4_mesh_check['conflicts'])
    a.base[1] = 0.0
    b.base[0] = 2.0
    gate = backend.validate_gates(ws, tmp_path / 'apart', ir=ir)
    assert any(c['kind'] == 'mesh_clearance' for c in gate.l4_mesh_check['conflicts'])
    b.base[0] = 1.0
    ir.spatial_relations.append(SpatialRelation(subject=a.id, target=b.id, relation='supported_by'))
    gate = backend.validate_gates(ws, tmp_path / 'support', ir=ir)
    assert any(c['kind'] == 'support_gap' for c in gate.l4_mesh_check['conflicts'])


@pytest.mark.parametrize('prior_sha', [
    '311b6fec177ad6126827f65c039a1252fd3d3190fc50d649a25f308d3a8b1482',
    '447d6e3cb9ddf66aebb0bbe2b3cbf8e7e46fb6a0ca038dba4a6080302eb8f5cc',
])
def test_unbuilt_checkpoint_allows_only_previous_validator(tmp_path, monkeypatch, prior_sha):
    from coworld.v5 import pipeline
    from coworld.v5.pipeline import V5Drivers, run_v5

    cfg = V5Config(arm='C')
    drivers = V5Drivers(plan_fn=lambda *_: None)

    def prior(path):
        if path.name == 'v5_runner.py':
            return prior_sha
        return filehash(path)

    with monkeypatch.context() as old:
        old.setattr(pipeline, 'filehash', prior)
        state = run_v5(tmp_path, 'assembly', cfg, drivers, prepare_only=True)
    state['current_stage'] = 'stage2_coarse'
    state['status'] = 'blocked'
    write(tmp_path / 'v5-state.json', state)
    current = run_v5(tmp_path, None, cfg, drivers, resume=True, prepare_only=True)
    assert current['fingerprint'] != state['fingerprint']
    with pytest.raises(Failure, match='backend changed'):
        run_v5(
            tmp_path,
            None,
            cfg,
            V5Drivers(plan_fn=lambda *_: None, backend_cfg={'sandbox': 'landlock'}),
            resume=True,
            prepare_only=True,
        )
    state['current_stage'] = 'stage3_anchor'
    write(tmp_path / 'v5-state.json', state)
    with pytest.raises(Failure, match='backend changed'):
        run_v5(tmp_path, None, cfg, drivers, resume=True, prepare_only=True)


@native
def test_shared_floor_bracing_and_passage_roles(tmp_path):
    from coworld.world.ir import Volume
    from coworld.world.spatial import SpatialRelation

    ir, plan, _ = scene(2)
    first, second = ir.nodes
    first.base = [0.0, 0.0, 0.0]
    second.base = [1.0, 0.0, 0.0]
    first.support_y = second.support_y = 0.0
    first.volumes = [
        Volume(id='base', kind='solid', base=[0.0, 0.0, 0.0], size=[0.2, 0.6, 0.2]),
        Volume(id='top', kind='solid', base=[0.0, 0.6, 0.0], size=[1.0, 0.4, 1.0], grounded=False),
    ]
    ir.spatial_relations = [
        SpatialRelation(subject=first.id, target=second.id, relation='supported_by')
    ]
    backend = BlenderNativeBackend()
    ws = tmp_path / 'scene'
    backend.assemble(ir, plan, ws)
    gate = backend.validate_gates(ws, tmp_path / 'gate', ir=ir)
    assert gate.passed, gate.errors
    info = gate.checks['blender_reopen_and_bvh']['samples'][0]['support'][first.id]
    assert info['bottom_gap_m'] > 0.3 and info['lateral_gap_m'] < 0.015
    second.base[0] = 1.07
    gate = backend.validate_gates(ws, tmp_path / 'gap', ir=ir)
    assert any(e['kind'] == 'support_gap' for e in gate.l4_mesh_check['conflicts'])
    ir.spatial_relations = [
        SpatialRelation(subject=first.id, target=second.id, relation='passes_through')
    ]
    second.volumes = [
        *second.effective_volumes(),
        Volume(
            id='free', kind='void', role='main passage', base=[0.0, 0.0, 0.0], size=[1.0, 1.0, 1.0]
        ),
    ]
    assert backend.validate_gates(ws, tmp_path / 'through', ir=ir).passed
    second.volumes[-1].role = 'protected passage'
    gate = backend.validate_gates(ws, tmp_path / 'protected', ir=ir)
    assert any(
        e['kind'] == 'mesh_void_intrusion' and e['role'] == 'protected passage'
        for e in gate.l4_mesh_check['conflicts']
    )


@pytest.mark.parametrize('unknown', ['room', 'missing_part'])
def test_reference_patch_after_rejected_proposals(tmp_path, monkeypatch, unknown):
    from coworld.world.spatial import SpatialRelation

    ir, plan, style = scene(2)
    ir.spatial_relations = [SpatialRelation(subject=unknown, target='unit_1',
        relation='clearance_from', min_clearance_m=0.02)]
    calls = []

    def respond(self, stage, root, log, payload, **kwargs):
        title = payload['response_schema']['title']
        calls.append(title)
        if title == 'Proposal':
            return {'ir': ir.model_dump(), 'plan': plan.model_dump(), 'style': style.model_dump()}
        assert title == 'ReferencePatch'
        assert payload['input']['missing'] == {'0.subject': unknown}
        if calls.count(title) == 1:
            return {'replacements': {'0.subject': 'unit_1'}}
        return {'replacements': {'0.subject': 'unit_0'}}

    drivers = repair_drivers(tmp_path, monkeypatch, respond)
    _, result, _ = drivers.plan_fn('', {}, tmp_path, None)
    assert calls.count('ReferencePatch') == 2
    assert result.spatial_relations[0].subject == 'unit_0'
    assert result.spatial_relations[0].min_clearance_m == 0.02
    assert result.nodes == ir.nodes


def test_reference_patch_preserves_valid_slots(tmp_path, monkeypatch):
    from coworld.world.spatial import SpatialRelation
    from coworld.v5.local_patch import ReferencePatch, repair_references
    from coworld.v5.live_drivers import Proposal

    ir, plan, style = scene(2)
    ir.spatial_relations = [SpatialRelation(subject='unit_0', target='bad',
        relation='contained_in', allowed_regions=['bad'])]
    proposal = Proposal(ir=ir, plan=plan, style=style)
    fixes = {'0.target': 'room', '0.allowed_regions.0': 'room'}
    with pytest.raises(Failure, match='exactly'):
        repair_references(proposal, ReferencePatch(replacements={**fixes, '0.subject':'unit_1'}))
    trial = repair_references(proposal, ReferencePatch(replacements=fixes))
    trial.ir.validate_tree(plan)
    assert ir.spatial_relations[0].allowed_regions == ['bad']


def test_region_camera_and_unresolved_route_share_one_patch(tmp_path, monkeypatch):
    from coworld.world.spatial import SpatialRelation, boundary_region_pairs
    from coworld.world.massing import ir_conflicts

    ir, plan, style = scene()
    plan.regions.append(plan.regions[0].model_copy(update={'id': 'gallery', 'extents': [8, 4, 8]}))
    ir.camera_graph = [
        {key: f'path{i}', 'points': [[-2, 1, 2], [2, 1, 2]], 'target': [0, 0, 0]}
        for i, key in enumerate(('name', 'id', 'camera_id'))
    ]
    ir.spatial_relations = [
        SpatialRelation(subject='gallery', target='room', relation='contained_in', boundary_contract=True),
        SpatialRelation(subject='unit_0', target='aisle', relation='passes_through'),
        *(SpatialRelation(subject=f'path{i}', target='unit_0', relation='clearance_from',
                          min_clearance_m=0.9) for i in range(3)),
    ]

    def respond(self, stage, root, log, payload, **kwargs):
        if payload['response_schema']['title'] == 'Proposal':
            return {'ir': ir.model_dump(), 'plan': plan.model_dump(), 'style': style.model_dump()}
        assert payload['input']['missing'] == {'1.target': 'aisle'}
        assert payload['input']['cameras'] == ir.camera_graph
        return {'replacements': {'1.target': 'room'}}

    drivers = repair_drivers(tmp_path, monkeypatch, respond)
    _, result, _ = drivers.plan_fn('', {}, tmp_path, None)
    assert len(result.spatial_relations) == 5
    assert result.spatial_relations[1].target == 'room'
    assert boundary_region_pairs(result)[0]['regions'] == ['gallery', 'room']
    assert not ir_conflicts(result, plan)
    result.camera_graph[0]['points'] = [[-2, 0.5, 1.2], [2, 0.5, 1.2]]
    plan.regions[1].center = [29, 2, 0]
    assert {e['kind'] for e in ir_conflicts(result, plan)} == {
        'camera_clearance', 'region_outside_container'
    }


def test_reference_kinds_reject_ambiguous_or_wrong_subject():
    from coworld.world.spatial import SpatialRelation

    ir, plan, _ = scene()
    cam = dict(name='sweep', points=[[1, 2, 3]], target=[0, 0, 0])
    ir.camera_graph = [cam, dict(cam)]
    ir.spatial_relations = [SpatialRelation(subject='sweep', target='unit_0', relation='clearance_from')]
    with pytest.raises(Failure, match='unknown subject'):
        ir.validate_tree(plan)
    ir.camera_graph.pop()
    ir.spatial_relations[0].relation = 'supported_by'
    with pytest.raises(Failure, match='unknown subject'):
        ir.validate_tree(plan)


def test_translation_scope_reports_locked_and_unrelated_nodes():
    from coworld.v5.live_drivers import Proposal
    from coworld.v5.local_patch import PlanPatch, apply_patch, patch_context
    from coworld.world.spatial import SpatialRelation

    ir, plan, style = scene(5)
    ir.nodes[2].editable = False
    ir.motion_graph = [{'node_id': 'unit_3'}]
    ir.spatial_relations = [SpatialRelation(subject='unit_0', target='unit_1', relation='supported_by')]
    proposal = Proposal(ir=ir, plan=plan, style=style)
    errors = [{'kind': 'outside_region', 'ids': [f'unit_{i}']} for i in range(4)]
    ctx = patch_context({}, proposal, errors)
    assert ctx['translatable_ids'] == ['unit_0']
    assert ctx['locked_ids'] == {'unit_1': 'support', 'unit_2': 'not editable', 'unit_3': 'motion'}
    with pytest.raises(Failure, match='unit_1.*support.*unit_4.*unrelated'):
        apply_patch(proposal, errors, PlanPatch(translations={
            'unit_0': [1, 0, 0], 'unit_1': [2, 0, 0], 'unit_4': [0, 0, 1],
        }))


def test_oriented_bounds_distinguish_displacement_and_infeasible_fit():
    from coworld.v5.live_drivers import Proposal
    from coworld.v5.local_patch import region_translation_bounds
    from coworld.world.spatial import SpatialRelation
    from coworld.world.massing import ir_conflicts

    ir, plan, style = scene()
    node = ir.nodes[0]
    node.base = [31, 0, 0]
    node.size = [1, 1, 4]
    node.yaw = 90
    proposal = Proposal(ir=ir, plan=plan, style=style)
    errors = ir_conflicts(ir, plan)
    row = region_translation_bounds(proposal, errors)[node.id]
    assert row['fits'] and row['dx'][1] == pytest.approx(-2.999)
    node.size[2] = 62
    assert not region_translation_bounds(proposal, errors)[node.id]['fits']
    ir.spatial_relations = [SpatialRelation(subject=node.id, target='room', relation='crosses')]
    assert not region_translation_bounds(proposal, errors)


def _crossing_proposal():
    """Reconstruct the geometry of the 45-node failure without model receipts."""
    from coworld.v5.live_drivers import Proposal
    from coworld.world.ir import Volume
    from coworld.world.spatial import SpatialRelation

    ir, plan, style = scene()
    template = ir.nodes.pop()
    ir.terrain.base_y = -2
    plan.assumptions = ['Region extents are half-sizes. Node sizes are full dimensions.']
    plan.regions = [
        plan.regions[0].model_copy(update=dict(id=k, center=c, extents=d))
        for k, c, d in [
            ('medium', [0, 2, 0], [6, 4, 34]),
            ('west', [-13, 6, 0], [7, 8, 34]),
            ('east', [13, 6, 0], [7, 8, 34]),
            ('span', [0, 1.8, 0], [12, 3.8, 2.2]),
            ('inner', [10.8, 2.85, 16], [3.45, 1.65, 8.5]),
        ]
    ]
    for key, kind in [('film', 'surface_patch'), ('post', 'lamp_fixture')]:
        ir.prototypes.append(
            Prototype(
                id=key,
                authoring_mode='parametric',
                category=key,
                brief=key,
                checks=['visible'],
                parametric=dict(archetype=kind),
            )
        )

    def node(k, region, base, size, support=None, proto='unit', grounded=True):
        n = template.model_copy(
            deep=True,
            update=dict(
                id=k,
                region=region,
                parent=region,
                base=base,
                size=size,
                grounded=grounded,
                support=support,
                prototype_id=proto,
            ),
        )
        ir.nodes.append(n)
        return n

    def rel(a, kind, b, **kw):
        ir.spatial_relations.append(SpatialRelation(subject=a, relation=kind, target=b, **kw))

    node('sheet', 'medium', [0, -0.01, 0], [12, 0.01, 68], proto='film', grounded=False)
    rel('inner', 'contained_in', 'east')
    for sign, side in [(-1, 'west'), (1, 'east')]:
        floor = side + '_floor'
        node(floor, side, [sign * 13, -2, 0], [14, 3.2, 68], 'terrain').support_y = -2
        for i, z in enumerate([-17, -11.4, -5.8, 10, 15.6, 21.2]):
            node(side + str(i), side, [sign * 16.7, 1.2, z], [6.4, 9, 5.56], floor)
        for i, z in enumerate([-24, -10, 10, 24]):
            b = node(
                side + '_post' + str(i), side, [sign * 6.48, 1.2, z], [0.44, 3.65, 4], floor, 'post'
            )
            b.volumes = [
                Volume(
                    id=b.id + '/foot',
                    kind='solid',
                    base=[sign * 6.48, 1.2, z + 1.8],
                    size=[0.25, 0.12, 0.25],
                )
            ]
            if i != (2 if sign < 0 else 1):
                a = node(side + '_prop' + str(i), side, [sign * 6.86, 1.2, z], [0.7, 1.14, 1.82], floor)
                rel(a.id, 'supported_by', b.id)
    arch = node('portal', 'span', [0, -2, 0], [24, 7.45, 4.4], 'terrain')
    arch.support_y = -2
    rel('portal', 'supported_by', 'terrain')
    arch.volumes = [
        Volume(id=k, kind='solid', base=[x, -2, 0], size=[0.7, 2.65, 4.4])
        for k, x in [('left', -5.65), ('right', 5.65)]
    ] + [
        Volume(id='top', kind='solid', base=[0, 3.81, 0], size=[3, 0.48, 4.4], grounded=False),
        Volume(
            id='hole',
            kind='void',
            role='navigation opening',
            base=[0, -0.6, 0],
            size=[6, 3.75, 4.4],
            grounded=False,
        ),
    ]
    rel('portal', 'crosses', 'medium', allowed_regions=['west', 'east', 'span', 'medium'])
    for side in ['west', 'east']:
        rel('portal', 'supported_by', side + '_floor')
    for i in range(6):
        node(
            'set' + str(i),
            'inner',
            [[8.85, 12][i % 2], 1.2, 10.5 + 5.5 * (i // 2)],
            [2.5, 2.82, 2.5],
            'east_floor',
        )
    for i, (base, size, z) in enumerate(
        [
            ([-4.82, -0.34, -18], [1.65, 1.04, 5], -15.8),
            ([-4.82, -0.22, 17], [1.48, 0.82, 4.6], 19),
            ([4.8, -0.38, -18.5], [1.8, 1.16, 5.6], -16),
            ([4.82, -0.26, 14], [1.5, 0.92, 4.1], 15.8),
            ([0, -0.3, 9], [1.62, 1.06, 4.5], None),
        ]
    ):
        a = node('float' + str(i), 'medium', base, size, 'sheet', grounded=False)
        rel(a.id, 'floats_on', 'sheet')
        if z is None:
            rel(a.id, 'passes_through', 'portal')
            ir.motion_graph = [dict(node_id=a.id, points=[base, [0, -0.3, 0], [0, -0.3, -9]])]
        else:
            side = 'west' if i < 2 else 'east'
            b = node(
                'anchor' + str(i),
                side,
                [-6.32 if i < 2 else 6.32, 1.2, z],
                [0.36, 0.52, 0.36],
                side + '_floor',
            )
            rel(a.id, 'attached_to', b.id)
    ir.camera_graph = [
        dict(target=[0, 2, 0], points=points)
        for points in [
            [[-6.9, 2.75, 29], [-5.1, 3.15, 25], [-3.35, 3.8, 21], [-1.8, 4.65, 17], [-0.65, 5.5, 13]],
            [[8.6, 2.85, 29.5], [7.1, 4.95, 27.5], [4.8, 6.15, 23], [2.5, 7.05, 18]],
            [[-4, 2.8, -29], [-3.5, 3.55, -24], [-2.4, 4.65, -19], [-1, 5.6, -14]],
        ]
    ]
    return Proposal(plan=plan, ir=ir, style=style)


def test_normalize_crossing_geometry():
    from coworld.v5.plan_normalize import normalize
    from coworld.world.massing import ir_conflicts

    original = _crossing_proposal()
    before = original.model_dump()
    errors = ir_conflicts(original.ir, original.plan, cameras=original.ir.camera_graph)
    result, remaining, actions = normalize(original, errors)
    assert len(errors) == 59
    assert [a['after'] for a in actions] == [13, 10, 4]
    assert original.model_dump() == before
    assert [n.base for n in result.ir.nodes] == [n.base for n in original.ir.nodes]
    assert [e['ids'] for e in remaining] == [[f'float{i}', f'anchor{i}'] for i in range(4)]
    assert normalize(result, remaining)[2] == []
    assert result.ir.nodes[0].authoring_mode == 'hero_code'
    assert len(result.ir.nodes[0].volumes) == 3


def test_normalize_keeps_ambiguous_conflicts():
    from coworld.v5.plan_normalize import normalize
    from coworld.world.massing import ir_conflicts

    p = _crossing_proposal()
    p.plan.assumptions = []
    p.ir.motion_graph = []
    for n in p.ir.nodes:
        if n.prototype_id == 'post':
            n.editable = False
    errors = ir_conflicts(p.ir, p.plan, cameras=p.ir.camera_graph)
    assert normalize(p, errors)[2] == []


def test_normalized_plan_requests_only_missing_links(tmp_path, monkeypatch):
    from coworld.world.massing import ir_conflicts

    p = _crossing_proposal()
    calls = []

    def respond(self, stage, root, log, payload, **kwargs):
        calls.append(payload['response_schema']['title'])
        if len(calls) == 1:
            return p.model_dump()
        conflicts = payload['input']['conflicts']
        assert len(conflicts) == 4
        links = []
        by_id = {n.id: n for n in p.ir.nodes}
        for i, e in enumerate(conflicts):
            a, b = [by_id[k] for k in e['ids']]
            top = a.base[1] + a.size[1]
            x, z = a.base[0], b.base[2]
            proto = p.ir.prototypes[0].model_copy(update=dict(id=f'link{i}'))
            n = a.model_copy(
                update=dict(
                    id=f'wire{i}',
                    prototype_id=proto.id,
                    support=None,
                    base=[(x + b.base[0]) / 2, top, z],
                    size=[abs(x - b.base[0]) + 0.02, 1.4 - top, 0.02],
                )
            )
            links.append(
                dict(
                    relation_id=e['relation'],
                    prototype=proto.model_dump(),
                    instance=dict(
                        n.model_dump(),
                        volumes=[
                            dict(
                                id=f'leg{i}',
                                kind='solid',
                                base=[x, top, z],
                                size=[0.02, 1.38 - top, 0.02],
                                grounded=False,
                            ),
                            dict(
                                id=f'arm{i}',
                                kind='solid',
                                base=[n.base[0], 1.38, z],
                                size=[n.size[0], 0.02, 0.02],
                                grounded=False,
                            ),
                        ],
                    ),
                )
            )
        return dict(connections=links)

    drivers = repair_drivers(tmp_path, monkeypatch, respond)
    plan, ir, _ = drivers.plan_fn('', {}, tmp_path, None)
    assert calls == ['Proposal', 'PlanPatch']
    assert len(ir.nodes) == 49
    assert not ir_conflicts(ir, plan, cameras=ir.camera_graph)


def test_normalization_preserves_protected_opening_and_rejects_mixed_dimensions():
    from coworld.v5.plan_normalize import normalize
    from coworld.world.massing import ir_conflicts

    p = _crossing_proposal()
    portal = next(n for n in p.ir.nodes if n.id == 'portal')
    portal.volumes[-1].role = 'protected opening'
    p.plan.regions[0].extents = [12, 8, 68]
    errors = ir_conflicts(p.ir, p.plan, cameras=p.ir.camera_graph)
    trial, remaining, actions = normalize(p, errors)
    assert trial.plan == p.plan
    assert any(e['kind'] == 'void_intrusion' for e in remaining)
    assert all(a['operation'] == 'braces' for a in actions)
    assert trial.ir.spatial_relations == p.ir.spatial_relations


def test_layout_rotated_assembly_and_identity():
    from coworld.v5.layout import Layout, expand
    from coworld.world.ir import Volume
    from coworld.world.massing import ir_conflicts
    from coworld.world.spatial import SpatialRelation

    ir, plan, _ = scene(2)
    low, high = ir.nodes
    low.base, high.base = [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]
    low.size, low.yaw = [2.0, 1.0, 3.0], 90.0
    high.support = low.id
    high.volumes = [Volume(id='cap', base=high.base, size=high.size, kind='solid')]
    ir.spatial_relations = [
        SpatialRelation(subject=high.id, relation='supported_by', target=low.id)
    ]
    original = ir.model_dump()
    spec = Layout(
        arrays=[dict(members=[low.id, high.id], count_x=3, count_z=2, gap_x=0.5, gap_z=0.25)]
    )
    result, _ = expand(ir, spec)
    assert ir.model_dump() == original
    assert len(result.nodes) == 12 and len(result.spatial_relations) == 6
    result.validate_tree(plan)
    assert not ir_conflicts(result, plan)
    last = result.nodes[-1]
    assert last.base == pytest.approx([7, 1, 2.25])
    assert last.support == result.spatial_relations[-1].target == 'unit_0_2_1'
    assert result.spatial_relations[-1].subject == last.id
    assert last.volumes[0].base == last.base and last.volumes[0].id != 'cap'


def test_layout_limits_and_motion():
    from coworld.v5.layout import Layout, expand

    ir, _, _ = scene(2)

    def spec(count=2):
        return Layout(arrays=[dict(members=['unit_0'], count_x=count)])

    with pytest.raises(ValueError, match='512'):
        expand(ir, spec(512))
    ir.nodes[1].id = 'unit_0_1_0'
    with pytest.raises(ValueError, match='collision'):
        expand(ir, spec())
    ir.motion_graph = [dict(node_id='unit_0', points=[ir.nodes[0].base, [0, 0, 1]])]
    with pytest.raises(ValueError, match='static'):
        expand(ir, spec())


def test_layout_search_respects_locks_and_camera():
    from coworld.v5.layout import Layout, expand, solve_slides
    from coworld.v5.live_drivers import Proposal
    from coworld.world.massing import ir_conflicts

    ir, plan, style = scene(2)
    for n in ir.nodes:
        n.base = [0.0, 0.0, 0.0]
    ir.camera_graph = [dict(points=[[-1, 0.5, 0]], target=[0, 0, 0])]
    spec = Layout(slides=[dict(member=n.id, axis='x', step_m=0.5, steps=2) for n in ir.nodes])
    ir.nodes[0].editable = False
    ir, slides = expand(ir, spec)
    errors = ir_conflicts(ir, plan, cameras=ir.camera_graph)
    p = Proposal(ir=ir, plan=plan, style=style)
    q, remaining, moves = solve_slides(p, errors, slides)
    assert not remaining and moves == [dict(node='unit_1', dx=1.0, dz=0.0)]
    assert q.ir.nodes[0] == ir.nodes[0] and q.ir.nodes[1].base == [1, 0, 0]
    assert p.ir.nodes[1].base == [0, 0, 0]
    slides['unit_1'].steps = 1
    assert solve_slides(p, errors, slides) == (p, errors, [])


def test_layout_paths_repair_contacts(tmp_path, monkeypatch):
    from coworld.world.massing import ir_conflicts

    p = _crossing_proposal()
    calls = []

    def respond(self, stage, root, log, payload, **kw):
        calls.append(payload['response_schema']['title'])
        if len(calls) == 1:
            return p.model_dump()
        assert 'path_instructions' in payload['input']
        by_id = {n.id: n for n in p.ir.nodes}
        paths = []
        for i, e in enumerate(payload['input']['conflicts']):
            a, b = [by_id[k] for k in e['ids']]
            sign = 1 if b.base[0] > 0 else -1
            z = b.base[2]
            path = [
                [a.base[0], a.base[1] + a.size[1], z],
                [sign * 5.85, 1.5, z],
                [sign * 6.14, 1.62, z],
            ]
            paths.append(
                dict(
                    id=f'tie{i}',
                    relation_id=e['relation'],
                    brief='Braided line',
                    diameter_m=0.02,
                    points=path,
                )
            )
        if len(calls) == 2:
            paths[0]['points'][0][1] += 1
        else:
            assert 'misses' in payload['input']['feedback']['error']
        return dict(paths=paths)

    plan, ir, _ = repair_drivers(tmp_path, monkeypatch, respond).plan_fn('', {}, tmp_path, None)
    assert calls == ['Proposal', 'PlanPatch', 'PlanPatch']
    assert len(ir.nodes) == 49 and len(p.ir.nodes) == 45
    assert not ir_conflicts(ir, plan, cameras=ir.camera_graph)
    assert ir.nodes[-1].authoring_mode == 'hero_code'
    assert ir.prototypes[-1].interface_spec['endpoints'] == ['float3', 'anchor3']


@native
def test_layout_grid_native(tmp_path, monkeypatch):
    ir, plan, style = scene()

    def respond(self, stage, root, log, payload, **kw):
        assert 'layout_instructions' in payload['input']
        return dict(
            ir=ir.model_dump(),
            plan=plan.model_dump(),
            style=style.model_dump(),
            layout=dict(
                arrays=[dict(members=['unit_0'], count_x=4, count_z=3, gap_x=0.5, gap_z=0.5)]
            ),
        )

    plan, result, _ = repair_drivers(tmp_path, monkeypatch, respond).plan_fn('', {}, tmp_path, None)
    assert len(result.nodes) == 12
    b = BlenderNativeBackend(dict(size=[96, 72], samples=1))
    ws = tmp_path / 'scene'
    b.assemble(result, plan, ws)
    assert b.validate_gates(ws, tmp_path / 'validate', ir=result).passed


def test_layout_seats_on_rotated_support_and_rejects_overhang():
    from coworld.v5.layout import Layout, expand
    from coworld.world.massing import ir_conflicts

    ir, plan, _ = scene(2)
    host, part = ir.nodes
    host.base, host.size, host.yaw = [0.0, 0.0, 0.0], [2.0, 0.8, 6.0], 90.0
    part.base, part.support = [-2.0, 5.0, 0.0], host.id
    part.volumes = part.effective_volumes()
    spec = Layout(seat_on_support=[part.id], arrays=[dict(members=[part.id], count_x=5)])
    result, _ = expand(ir, spec)
    assert not ir_conflicts(result, plan)
    assert all(n.base[1] == n.support_y == 0.8 for n in result.nodes[1:])
    assert result.nodes[-1].volumes[0].base == pytest.approx([2, 0.8, 0])
    assert part.base[1] == 5.0
    spec.arrays[0].count_x = 6
    with pytest.raises(ValueError, match='footprint'):
        expand(ir, spec)
    spec.arrays[0].count_x = 1
    part.support_y = 1.0
    with pytest.raises(ValueError, match='locked'):
        expand(ir, spec)


def test_layout_receipt_replay_only_expands_once(tmp_path, monkeypatch):
    from coworld.v5.live_drivers import make_live_drivers
    from coworld.workspace import canonical, digest

    ir, plan, style = scene()
    cfg = V5Config(model_config_frozen={'author': dict(model='mock', effort='low', timeout_s=1)})
    write(tmp_path / 'intent.json', {})
    calls = []

    def respond(self, stage, root, log, payload, **kw):
        calls.append(stage)
        template = (Path(__file__).parents[2] / 'src/coworld/prompts/v5_plan.md').read_text()
        prompt = template + '\n' + json.dumps(payload, ensure_ascii=False)
        log.mkdir(parents=True)
        raw = dict(
            ir=ir.model_dump(),
            plan=plan.model_dump(),
            style=style.model_dump(),
            layout=dict(arrays=[dict(members=['unit_0'], count_z=5, gap_z=1)]),
        )
        write(log / 'result.json', raw)
        write(
            log / 'receipt.json',
            dict(
                key=digest(canonical([str(log), prompt, self.cfg, [], None])),
                result_sha256=filehash(log / 'result.json'),
            ),
        )
        return raw

    monkeypatch.setattr(CodexAgent, 'invoke', respond)
    a = make_live_drivers(tmp_path, cfg).plan_fn('', {}, tmp_path, None)
    b = make_live_drivers(tmp_path, cfg, cached_only=True).plan_fn('', {}, tmp_path, None)
    assert len(a[1].nodes) == 5 and a == b and calls == ['v5_plan']


def test_layout_path_cannot_tunnel_through_endpoint():
    from coworld.v5.live_drivers import Proposal
    from coworld.v5.path_patch import PathPatch, compile_paths
    from coworld.world.spatial import SpatialRelation

    ir, plan, style = scene(2)
    a, b = ir.nodes
    a.base, b.base = [0.0, 0.0, 0.0], [2.0, 0.0, 0.0]
    ir.spatial_relations = [
        SpatialRelation(id='join', subject=a.id, relation='attached_to', target=b.id)
    ]
    proposal = Proposal(ir=ir, plan=plan, style=style)
    patch = PathPatch(
        paths=[
            dict(
                id='cable',
                brief='flexible',
                relation_id='join',
                diameter_m=0.02,
                points=[[-0.5, 0.5, 0], [1.5, 0.5, 0]],
            )
        ]
    )
    with pytest.raises(ValueError, match='crosses'):
        compile_paths(proposal, patch)


@native
def test_layout_native_straight_link(tmp_path):
    from coworld.v5.live_drivers import Proposal
    from coworld.v5.local_patch import apply_patch
    from coworld.v5.path_patch import PathPatch, compile_paths
    from coworld.world.massing import ir_conflicts
    from coworld.world.spatial import SpatialRelation

    ir, plan, style = scene(2)
    a, b = ir.nodes
    a.base, b.base = [0.0, 0.0, 0.0], [2.0, 0.0, 0.0]
    ir.spatial_relations = [
        SpatialRelation(id='join', subject=a.id, relation='attached_to', target=b.id)
    ]
    proposal = Proposal(ir=ir, plan=plan, style=style)
    patch = PathPatch(
        paths=[
            dict(
                id='rod',
                brief='straight bar',
                relation_id='join',
                diameter_m=0.04,
                points=[[0.5, 0.5, 0], [1.5, 0.5, 0]],
            )
        ]
    )
    compiled = compile_paths(proposal, patch)
    result, remaining = apply_patch(proposal, ir_conflicts(ir, plan), compiled)
    assert not remaining
    spec = result.ir.prototypes[-1].interface_spec
    assert len(spec['world_centerline']) == len(result.ir.nodes[-1].volumes) + 1
    # Fixture builder for a square bar along X. Trim the conservative proxy
    # boxes to touch at the segment endpoints, including the two mounting faces.
    code = """from assets.parametric_kit import build_parametric
def build(instance_spec, collection, root_origin):
    for v in instance_spec['volumes']:
        v['size'][0] -= v['size'][1]
    return build_parametric(instance_spec, {}, collection, root_origin)
"""
    backend = BlenderNativeBackend(dict(size=[96, 72], samples=1))
    ws = tmp_path / 'scene'
    backend.assemble(result.ir, plan, ws, {'rod_asset': code})
    assert backend.validate_gates(ws, tmp_path / 'validate', ir=result.ir).passed


@native
def test_sampled_portal_keeps_opening_envelope_and_all_contacts(tmp_path):
    from coworld.world.ir import SpatialRelation, Volume

    ir, plan, _ = scene(2)
    span, side = ir.nodes
    span.base, span.size = [0, 0, 0], [4, 3, 1]
    side.base, side.size = [2.5, 0, 0], [1, 1, 1]
    span.support = side.support = 'terrain'
    span.support_y = side.support_y = 0.0
    span.authoring_mode, span.prototype_id = 'hero_code', 'frame'
    ir.prototypes.append(
        Prototype(
            id='frame',
            authoring_mode='hero_code',
            category='frame',
            brief='structural frame',
            checks=['open'],
        )
    )
    span.volumes = [
        Volume(id='west', kind='solid', base=[-1.75, 0, 0], size=[0.5, 2, 1]),
        Volume(id='east', kind='solid', base=[1.75, 0, 0], size=[0.5, 2, 1]),
        Volume(id='top', kind='solid', base=[0, 2, 0], size=[0.4, 1, 1], grounded=False),
        Volume(
            id='clear',
            kind='void',
            role='passage',
            base=[0, 0, 0],
            size=[2.8, 1.9, 1],
            grounded=False,
        ),
    ]
    ir.spatial_relations = [
        SpatialRelation(subject=span.id, relation='crosses', target='room'),
        SpatialRelation(subject=span.id, relation='supported_by', target='terrain'),
        SpatialRelation(subject=span.id, relation='supported_by', target=side.id),
    ]
    code = """from assets.parametric_kit import build_parametric
def build(spec, collection, root_origin):
    spec['volumes'][2]['size'][0] = 3.4
    return build_parametric(spec, {}, collection, root_origin)
"""
    backend = BlenderNativeBackend()

    def check(label, source):
        ws = tmp_path / label
        compiled = WorldIR.model_validate(ir.model_dump())
        backend.assemble(compiled, plan, ws, {'frame': source})
        return backend.validate_gates(ws, tmp_path / (label + '-gate'), ir=compiled)

    ok = check('valid', code)
    assert ok.passed, ok.errors
    assert ok.checks['blender_reopen_and_bvh']['structural_envelopes'] == [span.id]
    wide = check('wide', code.replace('3.4', '4.4'))
    assert any(
        e['kind'] == 'outside_envelope' and e['point'] for e in wide.l4_mesh_check['conflicts']
    )
    obstructed = check(
        'blocked',
        code.replace(
            '= 3.4',
            """= 3.4
    spec['volumes'][2]['base'][1] = 1.7""",
        ),
    )
    assert any(e['kind'] == 'mesh_void_intrusion' for e in obstructed.l4_mesh_check['conflicts'])
    hollow = check(
        'missing', code.replace("spec['volumes'][2]['size'][0] = 3.4", "del spec['volumes'][2]")
    )
    assert any(
        e['kind'] == 'unsupported_or_missing_solid' for e in hollow.l4_mesh_check['conflicts']
    )
    side.base[0] += 0.25
    missing = check('gap', code)
    assert any(e['kind'] == 'mesh_clearance' for e in missing.l4_mesh_check['conflicts'])


@native
def test_shared_brace_envelope_requires_foot_and_side_contact(tmp_path):
    from coworld.world.ir import SpatialRelation, Volume

    ir, plan, _ = scene(3)
    floor, post, prop = ir.nodes
    floor.base, floor.size = [0, 0, 0], [6, 1, 6]
    post.base, post.size = [0, 1, 0], [1, 2, 1]
    prop.base = [1.0, 1, 0]
    post.support = prop.support = floor.id
    post.support_y = prop.support_y = 1.0
    post.authoring_mode, post.prototype_id = 'hero_code', 'stand'
    ir.prototypes.append(
        Prototype(
            id='stand',
            authoring_mode='hero_code',
            category='stand',
            brief='braced stand',
            checks=['touch'],
        )
    )
    post.volumes = [Volume(id='foot', kind='solid', base=[0, 1, 0], size=[0.4, 0.2, 0.4])]
    post.volumes.append(
        Volume(id='brace', kind='solid', base=[0, 1.2, 0], size=[1, 0.8, 0.5], grounded=False)
    )
    ir.spatial_relations = [
        SpatialRelation(subject=prop.id, relation='supported_by', target=post.id)
    ]
    code = """from assets.parametric_kit import build_parametric
def build(spec,collection,root_origin):
    spec['volumes'].append(dict(id='cap', kind='solid', base=[0,1.2,0], size=[1,.8,1], yaw=0))
    return build_parametric(spec,{},collection,root_origin)
"""
    backend = BlenderNativeBackend()
    ws = tmp_path / 'valid'
    ir = WorldIR.model_validate(ir.model_dump())
    backend.assemble(ir, plan, ws, {'stand': code})
    gate = backend.validate_gates(ws, tmp_path / 'review', ir=ir)
    assert gate.passed, gate.errors
    ir.spatial_relations = []
    gate = backend.validate_gates(ws, tmp_path / 'strict', ir=ir)
    assert any(e['kind'] == 'outside_envelope' for e in gate.l4_mesh_check['conflicts'])


def test_gate_feedback_preserves_distinct_failures():
    from coworld.backends.blender import _mesh_feedback

    ir, _, _ = scene(10)
    errors = [dict(kind='outside_envelope', ids=[n.id]) for n in ir.nodes]
    errors.append(dict(kind='support_gap', ids=[ir.nodes[-1].id]))
    feedback = _mesh_feedback(errors, ir)
    assert feedback['counts'] == dict(outside_envelope=10, support_gap=1)
    assert feedback['examples'] == [errors[0], errors[-1]]


@pytest.mark.parametrize('passing', ['cached', 'repaired', None])
def test_migrated_coarse_receipts_replay_and_stop(tmp_path, monkeypatch, passing):
    from types import SimpleNamespace
    from coworld.v5 import pipeline
    from coworld.v5.pipeline import V5Drivers, run_v5, _build_coarse, _store, _load
    from coworld.v5.state import V5State

    cfg = V5Config(arm='C', max_failed_repairs=2)
    calls, checks, frozen = [], [], []

    def repair(ir, plan, old, error, index):
        calls.append(old)
        assert 'l4_mesh_overlap' in error
        return {'candidate': 3 + index}

    drivers = V5Drivers(plan_fn=lambda *_: None, repair_coarse_fn=repair)
    with monkeypatch.context() as old:
        old.setattr(
            pipeline,
            'filehash',
            lambda p: pipeline._PRIOR_V5_RUNNER_SHA if p.name == 'v5_runner.py' else filehash(p),
        )
        state = run_v5(tmp_path, 'assembly', cfg, drivers, prepare_only=True)
    state.update(current_stage='stage2_coarse', status='blocked')
    saved = {
        k: _store(tmp_path, {'candidate': i})
        for i, k in enumerate(['coarse-sources', 'coarse-repair-0', 'coarse-repair-1'])
    }
    state['checkpoints'] = saved
    write(tmp_path / 'v5-state.json', state)
    state = V5State.model_validate(
        run_v5(tmp_path, None, cfg, drivers, resume=True, prepare_only=True)
    )
    assert 'coarse-validator-migration' in state.checkpoints

    class Backend:
        def assemble(self, ir, plan, ws, custom_sources):
            checks.append(custom_sources['candidate'])

        def validate_gates(self, ws, out, ir):
            candidate = checks[-1]
            errors = [dict(kind='l4_mesh_overlap', ids=['a', str(i)]) for i in range(candidate + 1)]
            passed = (passing == 'cached' and candidate == 1) or (
                passing == 'repaired' and candidate == 3
            )
            return SimpleNamespace(
                passed=passed, errors=errors, l4_mesh_check={'conflicts': errors}
            )

    def receipt(key, fn):
        assert key not in state.checkpoints
        state.checkpoints[key] = _store(tmp_path, fn())
        return _load(tmp_path, state.checkpoints[key])

    def replay():
        _build_coarse(
            tmp_path,
            None,
            None,
            state,
            cfg,
            drivers,
            Backend(),
            receipt,
            lambda _: frozen.append(checks[-1]),
        )

    if passing:
        replay()
        assert checks == ([2, 1] if passing == 'cached' else [2, 1, 0, 3])
        assert frozen == [checks[-1]]
        assert calls == ([] if passing == 'cached' else [{'candidate': 0}])
    else:
        for _ in range(2):
            with pytest.raises(Failure, match='l4_mesh_overlap'):
                replay()
        assert len(calls) == 2 and not frozen
    assert all(state.checkpoints[k] == v for k, v in saved.items())


@native
def test_triangle_evidence_is_in_logical_space(tmp_path):
    ir, plan, _ = scene(2)
    a, b = ir.nodes
    a.base, b.base = [0.0, 0.0, 1.0], [0.9, 0.0, 1.2]
    b.size = [1.0, 0.8, 1.0]
    backend = BlenderNativeBackend()
    ws = tmp_path / 'scene'
    backend.assemble(ir, plan, ws)
    report = backend.validate_gates(ws, tmp_path / 'gates', ir=ir)
    assert not report.passed
    error = next(e for e in report.l4_mesh_check['conflicts'] if e['kind'] == 'l4_mesh_overlap')
    assert len(error['meshes']) == 2
    assert error['hit_bounds_xyz_m'][0] == pytest.approx([0.4, 0.5], abs=0.001)
    assert error['hit_bounds_xyz_m'][2] == pytest.approx([0.7, 1.5], abs=0.001)


def _boundary_assembly():
    """Two adjacent work areas with a repeated suspended link between fixtures."""
    from coworld.v5.layout import Array, Layout, expand
    from coworld.v5.live_drivers import Proposal
    from coworld.world.ir import SpatialRelation, Volume

    ir, plan, style = scene(3)
    plan.regions = [
        plan.regions[0].model_copy(update=dict(id=k, center=center, extents=size))
        for k, center, size in [
            ('floor', [0, 2, 0], [12, 8, 64]),
            ('rack', [-14, 5, 0], [16, 14, 64]),
        ]
    ]
    station, holder, link = ir.nodes
    for n in ir.nodes:
        n.grounded = False
        n.region = n.parent = 'rack' if n is holder else 'floor'
    station.base, station.size = [-4.75, -0.24, -25], [1.4, 1.02, 4.2]
    holder.base, holder.size = [-6.45, 1.2, -23.8], [0.24, 0.58, 0.24]
    link.base, link.size = [-5.89, 0.715, -23.8], [0.88, 0.93, 0.03]
    link.volumes = [
        Volume(id=k, kind='solid', base=base, size=size, grounded=False)
        for k, base, size in [
            ('upper', [-6.165, 1.25, -23.8], [0.33, 0.395, 0.03]),
            ('lower', [-5.725, 0.715, -23.8], [0.55, 0.61, 0.03]),
        ]
    ]
    ir.spatial_relations = [
        SpatialRelation(
            subject=link.id, target=station.id, relation='attached_to', tolerance_m=0.005
        ),
        SpatialRelation(
            subject=link.id,
            target=holder.id,
            relation='attached_to',
            tolerance_m=0.005,
            allowed_regions=['floor', 'rack'],
            boundary_contract=True,
        ),
    ]
    ir, _ = expand(ir, Layout(arrays=[Array(members=[n.id for n in ir.nodes], count_z=4, gap_z=1)]))
    return Proposal(plan=plan, ir=ir, style=style)


def test_boundary_array_revalidates_without_patch_or_motion(tmp_path, monkeypatch):
    from coworld.v5.live_drivers import make_live_drivers
    from coworld.workspace import canonical, digest
    from coworld.world.massing import ir_conflicts

    p = _boundary_assembly()
    before = p.model_dump()
    cfg = V5Config(
        arm='Q3', model_config_frozen={'author': dict(model='mock', effort='low', timeout_s=1)}
    )
    write(tmp_path / 'intent.json', {})
    log_status = tmp_path / 'optimization/plan-repair.json'
    write(log_status, dict(status='rolled_back', conflicts=4))
    calls = []

    def respond(self, stage, root, log, payload, **kwargs):
        calls.append(payload['response_schema']['title'])
        template = (Path(__file__).parents[2] / 'src/coworld/prompts/v5_plan.md').read_text()
        prompt = template + '\n' + json.dumps(payload, ensure_ascii=False)
        write(log / 'result.json', before)
        write(
            log / 'receipt.json',
            dict(
                key=digest(canonical([str(log), prompt, self.cfg, [], None])),
                result_sha256=filehash(log / 'result.json'),
            ),
        )
        return before

    monkeypatch.setattr(CodexAgent, 'invoke', respond)
    result = make_live_drivers(tmp_path, cfg).plan_fn('', {}, tmp_path, None)
    assert read(log_status)['kind'] == 'revalidation' and read(log_status)['conflicts'] == 0
    write(log_status, {'status': 'rolled_back'})
    assert (
        make_live_drivers(tmp_path, cfg, cached_only=True).plan_fn('', {}, tmp_path, None) == result
    )
    assert read(log_status) == {'status': 'rolled_back'}
    assert calls == ['Proposal'] and result[1].model_dump() == before['ir']
    assert not ir_conflicts(result[1], result[0])
    assert not (tmp_path / 'optimization/plan-patch-0.json').exists()


def test_boundary_contract_requires_named_regions_and_actual_contact():
    from coworld.v5.local_patch import region_translation_bounds
    from coworld.world.massing import ir_conflicts

    p = _boundary_assembly()
    ir, plan = p.ir, p.plan
    contracts = [r for r in ir.spatial_relations if r.boundary_contract]
    for r in contracts:
        r.boundary_contract = False
    original = ir_conflicts(ir, plan)
    assert [e['kind'] for e in original] == ['outside_region'] * 4
    assert len(region_translation_bounds(p, original)) == 4
    for r in contracts:
        r.boundary_contract = True
        r.allowed_regions = ['floor']
    assert ir_conflicts(ir, plan) == original
    for r in contracts:
        r.allowed_regions.append('rack')
    assert not region_translation_bounds(p, original)
    assert not ir_conflicts(ir, plan)
    ir.nodes[1].base[0] -= 0.02
    assert [e['kind'] for e in ir_conflicts(ir, plan)] == ['adjacency_gap']
    ir.nodes[1].base[0] += 0.02
    plan.regions[1].center[0] -= 0.1
    # A strip between the regions remains unauthorized even if all corners fit.
    assert [e['kind'] for e in ir_conflicts(ir, plan)] == ['outside_region'] * 4


@native
def test_boundary_link_reopens_with_both_contacts(tmp_path):
    from coworld.world.ir import Volume
    from coworld.world.massing import ir_conflicts

    p = _boundary_assembly()
    ir, plan = p.ir, p.plan
    backend = BlenderNativeBackend()
    ws = tmp_path / 'assembly'
    backend.assemble(ir, plan, ws)
    gate = backend.validate_gates(ws, tmp_path / 'review', ir=ir)
    assert gate.passed, gate.errors
    samples = gate.checks['blender_reopen_and_bvh']['samples']
    assert len(samples[0]['clearance']) == 8
    # The same authorized link must still respect a reserved space.
    link = ir.nodes[2]
    link.volumes.append(
        Volume(
            id='protected',
            kind='void',
            base=[-6.16, 1.3, -23.8],
            size=[0.1, 0.2, 0.05],
            grounded=False,
        )
    )
    assert [e['kind'] for e in ir_conflicts(ir, plan)] == ['void_intrusion']


@pytest.mark.parametrize('role', [
    'non-navigable channel', 'not navigable', 'protected navigable space',
    'keep-out navigable zone', 'navigation prohibited', 'unrelated cavity',
])
def test_restricted_void_is_not_a_passage(role):
    from coworld.world.spatial import passage_role

    assert not passage_role(role)


@native
def test_transit_requires_permission_and_keeps_solid_checks(tmp_path):
    from coworld.world.ir import Volume
    from coworld.world.spatial import SpatialRelation

    ir, plan, _ = scene(2)
    mover, host = ir.nodes
    mover.base = [0.0, 0.0, -4.0]
    host.base = [1.5, 0.0, 0.0]
    host.volumes = [
        *host.effective_volumes(),
        Volume(
            id='lane', kind='void', role='navigable air above water',
            base=[0, 0, 0], size=[2, 2, 2], grounded=False,
        ),
    ]
    ir.motion_graph = [dict(node_id=mover.id, points=[mover.base, [0, 0, 4]], frames=[1, 17])]
    permit = SpatialRelation(subject=mover.id, relation='passes_through', target=host.id)
    ir.spatial_relations = [permit]
    backend = BlenderNativeBackend()
    ws = tmp_path / 'scene'
    backend.assemble(ir, plan, ws)

    def check(label):
        return backend.validate_gates(ws, tmp_path / label, ir=ir)

    valid = check('permitted')
    assert valid.passed, valid.errors
    ir.spatial_relations = []
    unauthorized = check('unauthorized')
    assert [
        e['frame'] for e in unauthorized.l4_mesh_check['conflicts']
        if e['kind'] == 'mesh_void_intrusion'
    ] == [9]
    ir.spatial_relations = [permit]
    host.volumes[-1].role = 'navigable space'
    ir.motion_graph[0].update(points=[mover.base, [0.8, 0, 0.2], [0, 0, 4]], frames=[1, 9, 17])
    hit = check('collision')
    assert any(
        e['kind'] == 'l4_mesh_overlap' and e['frame'] == 9
        for e in hit.l4_mesh_check['conflicts']
    )


def test_p3_wm0_all_images_reach_plan_and_hero_build(tmp_path, monkeypatch):
    from coworld.guidance.flux_dev import FluxDevConfig, FluxDevT2IAdapter
    from coworld.v5.live_drivers import make_live_drivers
    from coworld.v5.wm0_ideation import run_flux_wm0_ideation

    ir, plan, style = scene()
    ir.prototypes[0] = ir.prototypes[0].model_copy(update=dict(authoring_mode='hero_code', parametric=None))
    ir.nodes[0].authoring_mode = 'hero_code'
    config = dict(model='offline', effort='high', timeout_s=5)
    cfg = V5Config(arm='E3', p3=True, enable_wm0=True, flux_mock=True,
                   model_config_frozen={'author': config, 'judge': config})
    write(tmp_path / 'intent.json', {})
    write(tmp_path / 'case.json', {'prompt': 'assembly'})
    stages = []

    def invoke(self, stage, root, log, payload, *, images, role, target_id):
        stages.append(stage)
        if stage == 'v5_wm0_plan':
            return dict(rationale='complex', shared_style_anchor='dusk', shots=[
                dict(shot_id=f's{i}', purpose=purpose, prompt=f'concept {i}')
                for i, purpose in enumerate(['establishing', 'zone_detail', 'hero_craft', 'lighting_mood'])
            ])
        assert len(images) == 4 and all(p.is_file() for p in images)
        assert [x['ref'] for x in payload['input']['attached_images']] == [f'attachment_{i}' for i in range(4)]
        if stage == 'v5_plan':
            return dict(ir=ir.model_dump(), plan=plan.model_dump(), style=style.model_dump())
        assert stage == 'v5_build'
        return dict(files={'unit': 'def build(): pass'})

    monkeypatch.setattr(CodexAgent, 'invoke', invoke)
    drivers = make_live_drivers(tmp_path, cfg)
    bundle = run_flux_wm0_ideation(
        adapter=FluxDevT2IAdapter(FluxDevConfig(mock=True, gpu_lock_path=str(tmp_path / 'device.lock'))),
        out_dir=tmp_path / 'reference', brief={'prompt': 'assembly'}, intent={}, wm0_plan_fn=drivers.wm0_plan_fn,
    )
    write(tmp_path / 'v531/wm0-ideation.json', bundle)
    drivers.plan_fn('assembly', dict(wm0_ideation=bundle), tmp_path, None)
    drivers.coarse_hero_fn(ir, plan)
    assert stages == ['v5_wm0_plan', 'v5_plan', 'v5_build']
