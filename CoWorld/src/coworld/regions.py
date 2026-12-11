"""Explicit regional authorization and evidence-based candidate selection."""
from .scene_records import RegionTask, ScenePlan, BlockoutReview, SceneValidationReport, verify_artifact
from .workspace import Failure, canonical, digest, inventory


def issue_task(plan, review, targets, operations, completion, *, trial_criterion=None):
    plan = ScenePlan.model_validate(plan)
    review = BlockoutReview.model_validate(review)
    delivery_only = {a.id for a in plan.acceptance if a.phase == 'delivery'}
    required = {a.id for a in plan.acceptance if a.hard and a.id not in delivery_only}
    passed = {f.id for f in review.findings if f.status == 'pass' and f.evidence}
    unresolved = any(f.id not in delivery_only and f.status != 'pass' for f in review.findings)
    if trial_criterion is None:
        if not review.stable or review.local_trial_questions or not required <= passed or unresolved:
            raise Failure('unaccepted_blockout', 'retain alternatives and resolve local trial questions first')
    else:
        criterion = next((a for a in plan.acceptance if a.id == trial_criterion), None)
        if (criterion is None or criterion.phase == 'delivery' or review.stable
                or criterion.text not in review.local_trial_questions
                or review.candidate_revision not in review.retained_candidates):
            raise Failure('invalid_local_trial', 'trial must address a recorded question on a retained blockout')
        operations = [*operations, 'record a local trial within authorized source paths']
        completion = [*completion, criterion.text]
    ids = {r.id for r in plan.regions}
    if not targets or not set(targets) <= ids:
        raise Failure('unknown_region', str(targets))
    return RegionTask(plan_sha256=digest(canonical(plan.model_dump(exclude_unset=True))),
        accepted_blockout_revision=review.candidate_revision, target_regions=targets,
        allowed_operations=operations, protected_relations=plan.spatial_relations,
        completion=completion)


def check_region_scope(plan, task, base_revision, before, after, before_registry, after_registry):
    """Detect source and measured non-target/shared changes, including indirect imports."""
    plan = ScenePlan.model_validate(plan)
    task = RegionTask.model_validate(task)
    if task.plan_sha256 != digest(canonical(plan.model_dump(exclude_unset=True))) or task.accepted_blockout_revision != base_revision:
        raise Failure('stale_revision', 'region task is not based on this plan/blockout')
    targets = set(task.target_regions)
    regions = {r.id: r for r in plan.regions}
    if not targets or not targets <= regions.keys():
        raise Failure('unknown_region', str(targets))
    allowed = {p for r in plan.regions if r.id in targets for p in r.editable_paths}
    shared = {p for r in plan.regions for p in r.shared_resources}
    # A file owned by multiple regions needs all of those regions authorized.
    protected = {p for r in plan.regions if r.id not in targets for p in r.editable_paths} | shared
    a, b = inventory(before), inventory(after)
    changed = {p for p in a.keys() | b.keys() if a.get(p) != b.get(p)}
    proposals = [{'path': p, 'reason': 'shared resource or outside authorized regions'}
                 for p in sorted(changed - (allowed - protected))]
    target_zones = {regions[t].zone for t in targets}
    old = {o['object_id']: o for o in before_registry['registry']}
    new = {o['object_id']: o for o in after_registry['registry']}
    affected = [key for key in old.keys() | new.keys()
                if (old.get(key, {}).get('zone_id') not in target_zones
                    or new.get(key, {}).get('zone_id') not in target_zones)
                and old.get(key) != new.get(key)]
    for key in ('environment', 'cameras'):
        if before_registry.get(key) != after_registry.get(key):
            affected.append(key)
    return {'status': 'proposal_required' if proposals or affected else 'within_scope',
            'changed_paths': sorted(changed), 'scope_proposals': proposals,
            'protected_changes': sorted(affected),
            'remaining_checks': ['latest whole-scene gates', 'neighbor pixels and spatial relations', 'task completion']}


def select_candidate(root, reports, plan, scores, evidence_reasons):
    """Unknown hard evidence never qualifies; score losses may be retained for trials."""
    plan = ScenePlan.model_validate(plan)
    hard = {a.id for a in plan.acceptance if a.hard}
    eligible = []
    rejected = {}
    for raw in reports:
        report = SceneValidationReport.model_validate(raw)
        findings = {f.id: f for f in report.findings}
        if len(findings) != len(report.findings):
            raise Failure('duplicate_finding', report.revision)
        for finding in report.findings:
            for ref in finding.evidence:
                verify_artifact(root, ref)
        missing = [k for k in hard if k not in findings or findings[k].status != 'pass' or not findings[k].evidence]
        failed_gates = [k for k in ('build', 'check', 'scene-probe', 'check-placement', 'scene-views')
                        if k not in findings or findings[k].status != 'pass' or not findings[k].evidence]
        revision = report.revision
        if missing or failed_gates or revision not in scores or not evidence_reasons.get(revision):
            rejected[revision] = {'unmet_hard': missing, 'unmet_gates': failed_gates,
                                  'scored': revision in scores}
            continue
        import math
        if not math.isfinite(scores[revision]) or not 0 <= scores[revision] <= 1:
            raise Failure('invalid_score', revision)
        eligible.append(revision)
    # Stable ordering breaks ties without treating them as quality gains.
    best = max(eligible, key=lambda revision: scores[revision]) if eligible else None
    return {'selected': best, 'reason': evidence_reasons.get(best) if best else 'no fully evidenced eligible candidate',
            'retained': [r['revision'] for r in reports], 'ineligible': rejected}
