import pytest
from coworld.regions import check_region_scope, issue_task, select_candidate
from coworld.scene_records import Acceptance, ScenePlan
from coworld.workspace import Failure


def plan():
    return ScenePlan(intent_sha256='x', regions=[dict(id=n,zone=n,center=[0.,0.,0.],extents=[2.,2.,2.],
        editable_paths=['src/'+n+'.js'],neighbors=[other],shared_resources=['src/shared.js'])
        for n,other in [('A','B'),('B','A')]],spatial_relations=['A beside B'],capabilities=['source'],
        edit_granularity='region', assumptions=[],acceptance=[dict(id='must1',text='required',intent_ids=[],method='probe',hard=True)])


def test_unstable_review_keeps_task_blocked():
    review=dict(candidate_revision='r',findings=[],stable=False,retained_candidates=['r','s'],local_trial_questions=['scale'])
    with pytest.raises(Failure):
        issue_task(plan(),review,['A'],['edit'],['scale verified'])


def test_unresolved_question_can_only_authorize_an_explicit_scoped_trial():
    pending = dict(candidate_revision='r', findings=[], stable=False,
                   retained_candidates=['r', 's'], local_trial_questions=['required'])
    with pytest.raises(Failure, match='resolve local trial questions'):
        issue_task(plan(), pending, ['A'], ['edit'], [])
    with pytest.raises(Failure, match='recorded question'):
        issue_task(plan(), pending, ['A'], ['edit'], [], trial_criterion='unknown')
    task = issue_task(plan(), pending, ['A'], ['edit'], [], trial_criterion='must1')
    assert task.target_regions == ['A'] and task.completion == ['required']
    assert task.protected_relations == ['A beside B']


def test_finished_motion_cannot_block_phase_specific_region_task():
    p = plan()
    p.acceptance.append(Acceptance(id='motion', text='finished motion', intent_ids=[],
        method='temporal', hard=True, phase='delivery'))
    review = dict(candidate_revision='r', stable=True, retained_candidates=['r'],
        local_trial_questions=[], findings=[
            dict(id='must1', status='pass', reason='measured',
                 evidence=[{'path': 'measurement.json', 'sha256': 'a' * 64}]),
            dict(id='motion', status='unverified', reason='regional editing pending', evidence=[]),
        ])
    assert issue_task(p, review, ['A'], ['edit'], ['scale verified']).target_regions == ['A']
    review['local_trial_questions'] = ['Scale differs across views']
    with pytest.raises(Failure, match='resolve local trial questions'):
        issue_task(p, review, ['A'], ['edit'], ['scale verified'])


def test_shared_and_indirect_neighbor_changes(tmp_path):
    p=plan()
    review=dict(candidate_revision='r',findings=[dict(id='must1',status='pass',evidence=[{'path':'measurement.json','sha256':'a'*64}],reason='measured')],stable=True,retained_candidates=['r'],local_trial_questions=[])
    task=issue_task(p,review,['A'],['edit'],['scale verified'])
    for name in ('before','after'):
        root=tmp_path/name
        (root/'src').mkdir(parents=True)
        for f in ('A.js','B.js','shared.js'):
            (root/'src'/f).write_text('same')
    (tmp_path/'after/src/shared.js').write_text('changed')
    before={'registry':[{'object_id':'b','zone_id':'B','geometry':'original'}]}
    after={'registry':[{'object_id':'b','zone_id':'B','geometry':'changed'}]}
    result=check_region_scope(p,task,'r',tmp_path/'before',tmp_path/'after',before,after)
    assert result['status']=='proposal_required'
    assert result['protected_changes']==['b']
    assert result['scope_proposals'][0]['path']=='src/shared.js'
    with pytest.raises(Failure):
        check_region_scope(p,task,'wrong',tmp_path/'before',tmp_path/'after',before,after)


def test_quality_cannot_override_unverified_hard_constraint(tmp_path):
    from coworld.workspace import filehash
    (tmp_path/'measurement.json').write_text('{}')
    artifact={'path':'measurement.json','sha256':filehash(tmp_path/'measurement.json')}
    findings=[dict(id=k,status='pass',evidence=[artifact],reason='measured')
        for k in ('must1','build','check','scene-probe','check-placement','scene-views')]
    good=dict(revision='good',findings=findings,tradeoffs=[],selection_reason='evidence')
    bad=dict(revision='bad',findings=[{**f,'status':'unverified'} if f['id']=='must1' else f for f in findings],tradeoffs=[],selection_reason='looks better')
    result=select_candidate(tmp_path,[good,bad],plan(),{'good':.5,'bad':.99},{'good':'measured','bad':'visual'})
    assert result['selected']=='good'
    assert result['retained']==['good','bad']
