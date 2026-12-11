import pytest

from coworld.blockout_review import Assessment, build_review
from coworld.scene_records import ScenePlan
from coworld.workspace import Failure


def test_disagreeing_reviews_retain_a_question_and_both_versions():
    plan = ScenePlan.model_validate({
        'intent_sha256': 'fixture', 'regions': [{'id': 'court', 'zone': 'Court',
            'center': [0, 0, 0], 'extents': [3, 1, 3], 'editable_paths': [],
            'shared_resources': [], 'neighbors': []}],
        'spatial_relations': [], 'capabilities': [], 'edit_granularity': 'region', 'assumptions': [],
        'acceptance': [{'id': 'layout', 'text': 'The court has two entrances', 'intent_ids': [],
            'method': 'visual', 'hard': True}],
    })
    ref = {'schema_version': 1, 'path': 'capture/rgb-000.png', 'sha256': 'a' * 64}
    albums = {'a': {'rgb': [ref]}, 'b': {'rgb': [ref]}}
    reviews = [Assessment.model_validate({'observations': [{'id': 'layout', 'status': outcome,
        'views': [1], 'reason': reason}]}) for outcome, reason in (
        ('pass', 'Two openings shown'), ('fail', 'The second opening is occluded'))]
    report = build_review(plan, 'a', albums, reviews)
    assert not report.stable
    assert report.retained_candidates == ['a', 'b']
    assert report.findings[0].status == 'unverified'
    assert report.findings[0].evidence[0].model_dump() == ref
    assert report.local_trial_questions == ['The court has two entrances']

    reviews[1].observations[0].views = [3]
    with pytest.raises(Failure, match='outside the review packet'):
        build_review(plan, 'a', albums, reviews)
