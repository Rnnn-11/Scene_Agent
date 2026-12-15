from copy import deepcopy

import pytest
from pydantic import ValidationError

from coworld import comparison_run
from coworld.ledger import Ledger
from coworld.world import pipeline
from coworld.world.active import next_views
from coworld.world.atlas import LayerWorld, ranked, summarize, within_part
from coworld.workspace import Failure, read, write


def layered():
    return LayerWorld(style='stone', nodes=[
        dict(id=key, parent=region, region=region, kind='building',
             base=[i*10., 0., 0.], size=[2., 4., 3.], yaw=0., color='#aabbcc',
             variant=i, accessible=level != 'backdrop', brief='street', checks=['rear'], layer=level)
        for i, (key, region, level) in enumerate([
            ('a', 'west', 'core'), ('b', 'west', 'core'), ('c', 'west', 'secondary'),
            ('d', 'east', 'edge'), ('e', 'east', 'backdrop')])])


def test_layered_schema_and_fair_sampling():
    plan = layered()
    scene, layers = plan.split()
    assert 'layer' not in scene.nodes[0].model_dump()
    raw = plan.model_dump()
    raw['nodes'][-1]['accessible'] = True
    with pytest.raises(ValidationError):
        LayerWorld.model_validate(raw)
    survey = dict(objects={p.oid: {'views': {}} for p in scene.nodes}, frames=[])
    assert [n.id for n in ranked(scene, layers, survey, [])] == ['a', 'd', 'c', 'e', 'b']
    assert next(ranked(scene, layers, survey, ['a', 'd'])).id == 'c'
    survey['frames'] = [dict(name='top', target=None), dict(name='outer', target='west')]
    survey['objects']['cw3/a']['views'] = {'top': 600, 'outer': 512}
    survey['objects']['cw3/b']['views'] = {'top': 600, 'outer': 511}
    cell = summarize(scene, layers, survey)['cells']['west']['core']
    assert cell == dict(total=2, observed=1, unverified=['b'])


def test_blocked_targets_do_not_consume_slots(monkeypatch):
    scene, layers = layered().split()
    survey = dict(objects={p.oid: {'views': {}} for p in scene.nodes})
    capture = dict(registry=[dict(object_id=p.oid, world_aabb_m=[p.base, [p.base[0]+2, 4, 3]])
                             for p in scene.nodes])
    monkeypatch.setattr('coworld.world.active._blocked', lambda eye, center, boxes: center[0] < 5)
    attempted = []
    views = next_views(scene, capture, survey, limit=1, layers=layers, attempted=attempted)
    assert attempted == ['a', 'd']
    assert [v['name'] for v in views] == ['detail-d-rear', 'detail-d-front']


def test_authorized_children_do_not_open_neighbor_permissions():
    node = layered().nodes[0]
    anchor, child = node.oid, node.oid + '/pane'
    rows = {anchor: dict(parent_id='west', zone_id='West', edit_paths=[node.path]),
            child: dict(parent_id=anchor, zone_id='West', edit_paths=[node.path]),
            'other': dict(parent_id='west', zone_id='West', edit_paths=[node.path])}
    edited = deepcopy(rows)
    edited[child]['materials'] = ['blue']
    assert within_part(rows, edited, node)
    for key, field, value in [('other', 'materials', ['red']), (child, 'parent_id', 'other'),
                              (child, 'zone_id', 'East'), (anchor, 'transform', [42])]:
        changed = deepcopy(edited)
        changed[key][field] = value
        assert not within_part(rows, changed, node)


def test_offline_resume_and_budget(cfg, tmp_path):
    root = tmp_path / 'demo'
    base = deepcopy(cfg)
    conf = pipeline.settings(cfg, max_calls=60)
    assert base == cfg
    assert pipeline.execute(root, 'hill town', conf, prepare_only=True)['status'] == 'prepared'
    assert pipeline.execute(root, None, conf, resume=True, prepare_only=True)['stage'] == 'generation'
    with pytest.raises(Failure, match='configuration changed'):
        pipeline.execute(root, None, pipeline.settings(cfg), resume=True, prepare_only=True)
    with pytest.raises(Failure, match='live'):
        pipeline.execute(root, None, conf, resume=True)
    assert not (root / 'calls').exists()
    ledger = Ledger(root / 'ledger.sqlite')
    for i in range(60):
        stage = 'generation' if i < 56 else 'selection' if i < 59 else 'independent'
        if i in (56, 59):
            with pytest.raises(Failure, match='reserve'):
                ledger.reserve_agent(str(i), 1, budget)
        budget = pipeline.limits(conf, stage)['budgets']
        ledger.reserve_agent(str(i), 1, budget)
        ledger.settle_agent(str(i), None if i == 0 else 1, 'uncertain' if i == 0 else 'succeeded')
    with pytest.raises(Failure, match='reserve'):
        ledger.reserve_agent('extra', 1, budget)
    assert pipeline.status(root)['calls'] == {'uncertain': 1, 'succeeded': 59}


def test_pairs_stop_on_unknown_and_keep_prior_submission(monkeypatch, tmp_path):
    calls = []
    write(tmp_path / 'frozen.json', {'groups': 1, 'configuration': {'world4': True}, 'runtime': {'serial': True}})

    def side(root, protocol, group, key):
        calls.append((group, key))
        if key == 'native':
            write(root / 'marker.json', group)
        if key == 'coworld':
            raise Failure('reconcile_required', 'unconfirmed')

    monkeypatch.setattr(comparison_run, 'run_comparison_side', side)
    with pytest.raises(Failure, match='unconfirmed'):
        comparison_run.run_pairs(tmp_path)
    assert calls == [(1, 'native'), (1, 'coworld')]
    assert read(tmp_path / 'marker.json') == 1
