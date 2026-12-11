from decimal import Decimal

import pytest

from coworld.evaluate import native_unrounded_score
from coworld.prompt_comparison import comparison_report
from coworld.scene_records import artifact
from coworld.workspace import Failure, canonical, config, digest, write


def test_native_score_preserves_difference_hidden_by_display_precision():
    a = {'overall': 0.8, 'raw': '{"caps":{"overall":0.800000000001}}'}
    b = {'overall': 0.8, 'raw': '{"caps":{"overall":0.8}}'}
    assert native_unrounded_score(a) - native_unrounded_score(b) == Decimal('0.000000000001')


@pytest.mark.parametrize('raw', ['{}', '{"caps":{"overall":0.71}}', '{"caps":{"overall":NaN}}'])
def test_missing_or_inconsistent_precision_is_rejected(raw):
    with pytest.raises(Failure, match='unrounded native score'):
        native_unrounded_score({'overall': 0.8, 'raw': raw})


def test_official_report_counts_system_failure_and_requires_all_pairs(tmp_path):
    protocol = config('configs/prompt-scene-comparison.draft.yaml')
    with pytest.raises(Failure, match='frozen protocol'):
        comparison_report(tmp_path, protocol)
    protocol['status'] = 'frozen'
    for side, commit in (('native', 'a' * 40), ('coworld', 'b' * 40)):
        protocol['sides'][side]['commit'] = commit
    receipts = tmp_path / 'fixture-evidence.json'
    write(receipts, {'fixture': 'comparison arithmetic only'})
    ref = artifact(tmp_path, receipts).model_dump()
    cells = []
    for group in (1, 2, 3):
        for side in ('native', 'coworld'):
            failed = side == 'native' and group == 3
            score = tmp_path / f'{group}-{side}.json'
            write(score, {'overall': 0.8, 'raw': '{"caps":{"overall":0.800000001}}',
                          'acceptance_results': {'must1': True}})
            cells.append({'group': group, 'side': side, 'protocol_sha256': digest(canonical(protocol)),
                          'harness_commit': protocol['sides'][side]['commit'],
                          'status': 'system_failed' if failed else 'delivered',
                          'scene': None if failed else ref,
                          'judgment': None if failed else artifact(tmp_path, score).model_dump(),
                          'gate_report': ref, 'model_log': ref, 'model_calls': 1, 'reference_model_uses': {},
                          'elapsed_s': 2.0, 'usd': None, 'cost_receipt': None,
                          'fault_records': [ref] if failed else [], 'temporal_evidence': {
                              key: [] if failed else [ref] for key in protocol['required_temporal_evidence']}})
    write(tmp_path / 'submissions.json', cells[:-1])
    partial = comparison_report(tmp_path, protocol)
    assert partial['status'] == 'incomplete' and partial['coworld_passed'] is None
    write(tmp_path / 'submissions.json', cells)
    result = comparison_report(tmp_path, protocol)
    assert result['coworld_passed']
    assert result['score_sums'] == {'native': '1.600000002', 'coworld': '2.400000003'}
    assert result['groups'][2]['native']['score'] == '0'
    assert len(result['groups'][2]['native']['must_have']) == 12
    assert result['groups'][2]['native']['cost_status'] == 'not_obtained'

    native = cells[4]
    native.update(status='delivered', scene=ref, judgment=artifact(tmp_path, tmp_path / '3-native.json').model_dump(),
                  temporal_evidence={key: [ref] for key in protocol['required_temporal_evidence']})
    write(tmp_path / 'submissions.json', cells)
    tied = comparison_report(tmp_path, protocol)
    assert tied['coworld_passed'] is False
    assert all(pair['outcome'] == 'tie' for pair in tied['groups'])
