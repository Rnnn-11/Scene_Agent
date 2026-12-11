"""Independently review the same authored views of an immutable blockout."""

import shutil
import tempfile
from pathlib import Path
from typing import Literal

from pydantic import Field

from .adapters.codex import CodexAgent
from .contracts import Strict
from .region_generation import reviewed_source
from .scene_records import BlockoutReview, Finding, ScenePlan, verify_artifact, verify_handoffs
from .workspace import Failure, filehash, lock, read, verified, write


class Observation(Strict):
    id: str
    status: Literal['pass', 'fail', 'unverified']
    views: list[int]
    reason: str = Field(min_length=1)


class Assessment(Strict):
    observations: list[Observation]


def build_review(plan, revision, albums, assessments):
    applicable = [entry for entry in plan.acceptance if entry.phase != 'delivery']
    visual = {entry.id for entry in applicable if entry.method == 'visual'}
    views = albums[revision]['rgb']
    records = []
    for assessment in assessments:
        index = {item.id: item for item in assessment.observations}
        if set(index) != visual or len(index) != len(assessment.observations):
            raise Failure('invalid_blockout_review', 'return exactly one observation for each visual criterion')
        if any(not 1 <= view <= len(views) for item in index.values() for view in item.views):
            raise Failure('invalid_blockout_review', 'retrieved view is outside the review packet')
        records.append(index)
    findings = []
    questions = []
    for entry in applicable:
        if entry.id not in visual:
            finding = Finding(id=entry.id, status='unverified', evidence=[],
                              reason=f'This criterion requires {entry.method} evidence.')
        else:
            observations = [record[entry.id] for record in records]
            statuses = {item.status for item in observations}
            evidence_ids = sorted({view for item in observations for view in item.views})
            complete = len(observations) >= 2 and len(statuses) == 1 and all(item.views for item in observations)
            status = observations[0].status if complete else 'unverified'
            reason = ('Independent reviews agree. ' if complete else 'Independent evidence is inconclusive. ')
            reason += ' '.join(dict.fromkeys(item.reason for item in observations))
            finding = Finding(id=entry.id, status=status, reason=reason,
                              evidence=[views[i - 1] for i in evidence_ids])
        if finding.status != 'pass':
            questions.append(entry.text)
        findings.append(finding)
    return BlockoutReview(candidate_revision=revision, findings=findings,
        stable=bool(applicable) and not questions, retained_candidates=list(albums),
        local_trial_questions=questions)


def review_blockout(run, parent, revision, cfg, *, live=False):
    if not live:
        raise Failure('live_required', 'blockout review requires two independent calls')
    with lock(run / '.blockout-review.lock'):
        verify_handoffs(parent)
        revision = revision or read(parent / 'head.json')['revision']
        verified(parent, reviewed_source(parent, revision))
        plan = ScenePlan.model_validate(read(parent / 'scene-plan.json'))
        albums_path = parent / 'blockout-evidence.json'
        albums = read(albums_path)
        if revision not in albums:
            raise Failure('stale_revision', 'no authored view packet for this blockout')
        refs = albums[revision]['rgb']
        images = [verify_artifact(parent, ref) for ref in refs]
        items = [a.model_dump() for a in plan.acceptance if a.phase != 'delivery' and a.method == 'visual']
        request = {'revision': revision, 'criteria': items, 'regions': [r.id for r in plan.regions],
                   'relations': plan.spatial_relations, 'views': refs, 'config': cfg}
        path = run / 'request.json'
        if path.exists() and read(path) != request:
            raise Failure('stale_revision', 'review inputs changed')
        if not path.exists() and any(p.name != '.blockout-review.lock' for p in run.iterdir()):
            raise Failure('run_exists', str(run))
        write(path, request)
        write(run / 'case.json', read(parent / 'case.json'))
        assessments = []
        review_count = 2 if items else 0
        for number in range(review_count):
            with tempfile.TemporaryDirectory() as temp:
                folder = Path(temp)
                copies = []
                for i, (image, ref) in enumerate(zip(images, refs, strict=True), 1):
                    path = folder / f'view-{i:02d}.png'
                    shutil.copyfile(image, path)
                    if filehash(path) != ref['sha256']:
                        raise Failure('corrupt_artifact', str(image))
                    copies.append(path)
                answer = CodexAgent(cfg, live).invoke('scene_blockout_review', folder,
                    run / 'calls' / str(number + 1), {k: request[k] for k in ('criteria', 'regions', 'relations')},
                    images=copies, schema=Assessment.model_json_schema())
                assessments.append(Assessment.model_validate(answer))
        output = build_review(plan, revision, albums, assessments).model_dump()
        write(run / 'review.json', output)
        return output
