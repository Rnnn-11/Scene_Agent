"""Offline P3 regressions with generic instance names and measured evidence."""

import sys
from types import SimpleNamespace

import pytest
from PIL import Image

from coworld.guidance.flux_dev import FluxDevConfig, FluxDevT2IAdapter
from coworld.optimization.hero_refine import BlindABVerdict, _blind
from coworld.v5 import V5Config
from coworld.v5.live_drivers import _effective_effort
from coworld.v5.pipeline import _build_experiment_control
from coworld.v5.refinement import actionable, author_context, refresh_due
from coworld.v5.requirements import Inventory, cameras, measure
from coworld.v5.wm0_ideation import run_flux_wm0_ideation, wm0_shot_entries
from coworld.workspace import Failure, read, write


def test_p3_opt_in_and_no_baseline_mixing(tmp_path):
    def control(**kw):
        return _build_experiment_control(V5Config(**kw), tmp_path)

    old = control(arm='E3')
    assert not old.use_wm0 and old.limits.max_repair_rounds == 12
    new = control(arm='E3', enable_wm0=True, p3=True)
    assert new.use_wm0 and new.allow_image and new.allow_video
    assert (
        new.limits.max_repair_rounds,
        new.limits.max_inspection_rounds,
        new.limits.max_candidate_commits,
        new.limits.max_video_requests,
    ) == (18, 6, 12, 5)
    assert _effective_effort('v5_wm0_plan', 'high') == 'medium'
    with pytest.raises(Failure):
        control(arm='Q3', enable_wm0=True, shared_s3_baseline='shared')
    with pytest.raises(Failure):
        control(arm='E2', enable_wm0=True)


def test_single_load_real_child_with_stubs(tmp_path, monkeypatch):
    # Execute the actual isolated Python script without CUDA or model weights.
    (tmp_path / 'model_index.json').write_text('{}')
    (tmp_path / 'torch.py').write_text("""
bfloat16 = 1
class Generator:
    def __init__(self, device): assert device == 'cuda'
    def manual_seed(self, seed): return seed
""")
    (tmp_path / 'diffusers.py').write_text("""
from PIL import Image
from pathlib import Path
class FluxPipeline:
    @classmethod
    def from_pretrained(cls, path, **params):
        assert params['local_files_only']
        (Path(path)/'loaded').touch(exist_ok=False)
        return cls()
    def to(self, device): return self
    def __call__(self, prompt, width, height, generator, **params):
        assert prompt.endswith('warm')
        self.images = [Image.new('RGB',(width,height),(generator,1,2))]
        return self
""")
    monkeypatch.setenv('PYTHONPATH', str(tmp_path))
    adapter = FluxDevT2IAdapter(
        FluxDevConfig(
            weights_dir=str(tmp_path),
            python_bin=sys.executable,
            width=128,
            height=96,
            gpu_lock_path=str(tmp_path / 'gpu.lock'),
        )
    )
    plan = dict(
        rationale='two zones',
        shared_style_anchor='warm',
        shots=[
            dict(shot_id='one', prompt='atrium', purpose='establishing'),
            dict(shot_id='one', prompt='table', purpose='zone_detail'),
            dict(shot_id='rim', prompt='trim', purpose='hero_craft', aspect='square'),
        ],
    )
    calls = []
    opts = dict(
        adapter=adapter,
        out_dir=tmp_path,
        brief=dict(prompt='hall'),
        intent={},
        wm0_plan_fn=lambda ctx: calls.append(ctx) or plan,
    )
    data = run_flux_wm0_ideation(**opts)
    assert [s['seed'] for s in data['shots']] == [0, 17, 34]
    assert [s['shot_id'] for s in wm0_shot_entries(data)] == ['one', 'one_2', 'rim']
    assert run_flux_wm0_ideation(**opts) == data and len(calls) == 1
    with pytest.raises(Failure):
        run_flux_wm0_ideation(**opts, seed=22)
    (tmp_path / 'wm0_01_one_2.png').write_bytes(b'damaged')
    with pytest.raises(Failure):
        run_flux_wm0_ideation(**opts)
    with pytest.raises(ValueError):
        adapter.generate_batch(shots=[dict(shot_id='../path', prompt='unsafe')], out_dir=tmp_path)


def fixture(count=6):
    nodes, edges, instances, coverage, gaps = [], [], [], {}, {}
    for i in range(count):
        obj, link, post = [f'{x}_{i}' for x in ('fixture', 'strap', 'beam')]
        nodes.append(
            SimpleNamespace(
                id=obj,
                base=[3 * i, 0, 1],
                prototype_id='signal',
                region=f'zone{i // 3}',
                effective_size=lambda: [1, 1, 2],
            )
        )
        keys = []
        for j, end in enumerate((obj, post)):
            key = f'edge_{i}_{j}'
            edges.append(
                SimpleNamespace(
                    id=key, subject=link, target=end, relation='attached_to', tolerance_m=0.01
                )
            )
            gaps[key] = 0.001
            keys.append(key)
        instances.append(dict(subject_id=obj, counterpart_id=post, relation_ids=keys))
        for k in (obj, link, post):
            coverage[k] = dict(per_view={'wide': 150, f'close{i}': 650})
    rule = dict(
        subject='hanging fixtures',
        minimum=6,
        exact=True,
        needs_contact=True,
        distinct_counterparts=True,
        instances=instances,
    )
    inventory = Inventory.model_validate(dict(requirements=[dict(index=0, rules=[rule])]))
    return (
        SimpleNamespace(nodes=nodes, spatial_relations=edges),
        inventory,
        coverage,
        [dict(clearance=gaps)],
    )


def test_count_requires_distinct_visible_connected_instances():
    args = fixture()
    ir, inv, coverage, samples = args
    assert measure(*args)[0]['evidenced'] == 6
    assert measure(*fixture(5))[0]['status'] == 'unverified'
    assert len(cameras(ir, inv)) <= 16
    samples.append(dict(clearance=dict(samples[0]['clearance'], edge_2_1=0.08)))
    assert measure(*args)[0]['evidenced'] == 5
    ir.nodes[5].base = ir.nodes[4].base
    coverage['strap_1']['per_view']['close1'] = 0
    coverage['fixture_0']['per_view']['wide'] = 0
    rows = measure(*args)
    assert rows[0]['status'] == 'unverified' and rows[0]['evidenced'] == 2
    assert len(actionable(rows)['signal']) == 4
    inv.requirements[0].rules[0].instances[3].relation_ids = ['edge_3_0', 'edge_1_1']
    assert measure(*args)[0]['evidenced'] == 1


def test_duplicate_ids_rejected():
    _, inv, *_ = fixture(1)
    rule = inv.requirements[0].rules[0]
    rule.instances.append(rule.instances[0])
    ctx = dict(
        requirements=['x'],
        instances=[dict(id=x) for x in ['fixture_0', 'beam_0']],
        contacts=[dict(id=k) for k in rule.instances[0].relation_ids],
    )
    with pytest.raises(Failure):
        inv.validate_ids(ctx)


def test_history_limit_and_periodic_inspection():
    attempts = [
        dict(accepted=False, target_id='x', changed_files=[], feedback={'number': i}) for i in range(4)
    ]
    ctx = author_context(attempts, 'x', dict(allowed_paths=[]), {})
    assert [e['number'] for e in ctx['prior_feedback']] == [2, 3]
    assert not author_context(attempts, 'y', dict(allowed_paths=[]), {})['prior_feedback']
    assert refresh_due(attempts[:3], {}, 6)
    assert not refresh_due(attempts, {'p3-reviewed-3': 1}, 6)
    assert not refresh_due(attempts, {f'inspect-{i}': i for i in range(6)}, 6)


def test_swap_compares_pixels_and_blocks_label_bias(tmp_path):
    def cap(v):
        p = tmp_path / f'{v}.png'
        Image.new('RGB', (64, 64), (v, v, v)).save(p)
        return SimpleNamespace(
            cameras=[SimpleNamespace(name='side')], temporal={}, rgb_paths={'side': str(p)}
        )

    write(tmp_path / 'private-order.json', dict(candidate='B'))

    def prefer_light(a, b, meta):
        assert meta == {}
        with Image.open(a['view_000']) as img:
            winner = 'A' if img.getpixel((0, 0))[0] == 180 else 'B'
        return BlindABVerdict(winner=winner, accepted=True, gain=0.2)

    assert _blind(cap(90), cap(180), prefer_light, tmp_path, audit=True)[1] == []
    assert read(tmp_path / 'ab-swapped.json')['winner'] == 'A'

    def biased(*_):
        return BlindABVerdict(winner='B', accepted=True, gain=0.2)

    assert _blind(cap(90), cap(180), biased, tmp_path, audit=True)[1] == ['inconsistent_swap']


def test_replan_must_preserve_quantity_and_attachment_contract():
    from coworld.v5.requirements import plan_gaps, preserves_contract

    ir, inv, *_ = fixture(5)
    assert plan_gaps(ir, inv)[0]['mapped'] == 5
    full, revised, *_ = fixture()
    assert preserves_contract(inv, revised) and not plan_gaps(full, revised)
    revised.requirements[0].rules[0].minimum = 5
    assert not preserves_contract(inv, revised)
    ir.spatial_relations.pop()
    assert len(plan_gaps(ir, inv)[0]['bound']) == 4


def test_disjoint_closeup_groups_do_not_establish_the_total():
    args = fixture()
    for name, row in args[2].items():
        pix = row['per_view']
        pix['group_one' if int(name[-1]) < 3 else 'group_two'] = pix.pop('wide')
    assert measure(*args)[0]['status'] == 'unverified'


def test_trace_counts_actual_final_source_retention(tmp_path):
    from coworld.v5.refinement import retained_sources

    for folder in ('before', 'after'):
        p = tmp_path / 'versions' / folder / 'assets'
        p.mkdir(parents=True)
        (p / 'shared.py').write_text('unchanged')
        (p / 'other.py').write_text(folder)
    trace = dict(
        request_id='r1',
        tx_id='one',
        world_revision_after='before',
        retained_in_committed=True,
        changed_files=['assets/shared.py', 'assets/other.py'],
    )
    rows = retained_sources(tmp_path, tmp_path / 'versions/after', [trace])
    assert rows[0]['unchanged'] == ['assets/shared.py']
    assert rows[0]['changed_or_missing'] == ['assets/other.py']
