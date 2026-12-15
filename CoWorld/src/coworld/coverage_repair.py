"""One bounded peripheral repair of an already reopened, graded whole scene."""
import tempfile
from pathlib import Path
from typing import Literal

from pydantic import Field

from .adapters.codex import CodexAgent
from .contracts import Strict
from .region_generation import edit_region, visual_inputs
from .regions import check_region_scope
from .scene_coverage import inspect_scene
from .scene_records import RegionTask, artifact, verify_artifact
from .workspace import Failure, canonical, copy_source, describe, digest, read, snapshot, verified, write


class Detail(Strict):
    region: str
    quality: int | None = Field(ge=0, le=100)
    views: list[str]
    defect: str
    action: str


class Inspection(Strict):
    regions: list[Detail]


class Comparison(Strict):
    winner: Literal['A', 'B', 'tie', 'unverified']
    regression: bool
    reason: str = Field(min_length=1)


def review(cfg, log, stage, payload, images, schema):
    model = {**cfg.get('independent_judge', cfg['codex']), 'shell_tool': False}
    with tempfile.TemporaryDirectory() as tmp:
        result = CodexAgent({**cfg, 'codex': model}, True).invoke(
            stage, Path(tmp), log, payload, images=images, schema=schema.model_json_schema())
    return schema.model_validate(result)


def weakest(out, report, plan, cfg):
    """Only rate regions with a second view and actual outer mask support."""
    usable = [rid for rid, r in report['regions'].items() if r['visibility'] == 'observed']
    records, choices = [], []
    for i in range(0, len(usable), 3):
        group = usable[i:i+3]
        frames = [f for f in report['frames'] if f['target'] in group]
        for rid in group:
            frames.append(max((f for f in report['frames'] if f['target'] is None),
                              key=lambda f: f['pixels'][rid]))
        images = {f['name']: verify_artifact(out / 'before', f['rgb']) for f in frames}
        regions = {}
        for rid in group:
            region = dict(report['regions'][rid])
            region['observed_views'] = [name for name in images if name in region['observed_views']]
            regions[rid] = region
        payload = dict(regions=regions, views=list(images), relations=plan.spatial_relations,
                       capabilities=plan.capabilities, assumptions=plan.assumptions)
        answer = review(cfg, out / f'review-{i//3}', 'coverage_review', payload,
                        list(images.values()), Inspection)
        if sorted(d.region for d in answer.regions) != sorted(group):
            raise Failure('invalid_inspection', 'each requested region must occur once')
        for item in answer.regions:
            region = report['regions'][item.region]
            cited = set(item.views)
            if not cited <= set(region['observed_views']) & images.keys():
                raise Failure('invalid_inspection', 'cited view lacks measured support')
            if item.quality is not None and (len(cited) < 2 or not cited.intersection(region['outer_views'])):
                raise Failure('invalid_inspection', 'two supporting views including an outer view are required')
            records.append(item.model_dump())
            if item.quality is not None and item.defect.strip() and item.action.strip():
                choices.append(item)
    chosen = min(choices, key=lambda d: (d.quality, d.region), default=None)
    write(out / 'diagnosis.json', dict(regions=records, selected=chosen.region if chosen else None,
          unverified=[r for r in report['regions'] if r not in usable]))
    return chosen


def propose(run, parent, plan, cfg, adapter, *, out=None, skip=()):
    """Keep this isolated from coarse trials, authored cameras and final judge packets."""
    out = out or run / 'completion/coverage'
    snap = parent['snapshot']
    revision = snap['revision']
    source = verified(run, snap)
    reopened = run / parent['reopened']
    if (describe(source) != describe(reopened) or read(reopened.parent / 'reopen.json')['status'] != 'pass'
            or parent['score'] is None):
        raise Failure('stale_revision', 'inspection requires a reopened scored source')
    verify_artifact(run, parent['score_ref'])
    validation = read(verify_artifact(run, parent['validation']))
    required = {'build', 'check', 'scene-probe', 'check-placement', 'scene-views'}
    passed = {f['id'] for f in validation['findings'] if f['status'] == 'pass' and f['evidence']}
    if validation['revision'] != revision or not required <= passed:
        raise Failure('invalid_inspection', 'the selected scene lacks all five verified gates')
    for finding in validation['findings']:
        for ref in finding['evidence']:
            verify_artifact(run, ref)
    world = None
    extra = []
    if cfg.get('world3'):
        from .world.active import inspect_assets, asset_packet
        from .world.graph import World
        world = World.model_validate(read(run/'world/graph.json'))
        layers = read(run / 'world/layers.json') if cfg.get('world4') else None
        survey = run / 'coverage' / revision if layers else None
        before, scores, extra = inspect_assets(source, out, plan, world, cfg, skip,
                                              layers=layers, survey_dir=survey)
        plan = world.permissions(plan)
        packet = asset_packet(before,scores)
    else:
        packet = before = inspect_scene(source, out / 'before', plan, cfg)

    def reject(reason):
        write(out / 'decision.json', dict(parent=revision, status='retained_parent', reason=reason))
        return None

    try:
        issue = weakest(out, packet, plan, cfg)
    except Failure as exc:
        if exc.code != 'invalid_inspection':
            raise
        return reject(f'Unverified reviewer evidence: {exc}')
    if issue is None:
        return reject('No actionable defect supported by multiple views')
    node = next(n for n in world.nodes if n.id==issue.region) if world else None
    target = next(r for r in plan.regions if r.id == (node.region if node else issue.region))
    protected = {p for r in plan.regions for p in r.shared_resources}
    protected.update(p for r in plan.regions if r.id != target.id for p in r.editable_paths)
    allowed = sorted(set(target.editable_paths) - protected)
    if node:
        allowed = [node.path] if node.path in allowed else []
    if not allowed:
        return reject('Shared or unowned files require a separate proposal')
    task = RegionTask(plan_sha256=digest(canonical(plan.model_dump(exclude_unset=True))),
                      accepted_blockout_revision=revision, target_regions=[target.id],
                      allowed_operations=['Refine local geometry and materials in ' + ', '.join(allowed)],
                      protected_relations=plan.spatial_relations,
                      completion=[issue.action, 'Preserve verified hard items and all neighbors'])
    views = {f['name']: f for f in before['frames']}
    cited = list(dict.fromkeys(issue.views))
    outer = packet['regions'][issue.region]['outer_views']
    cited.sort(key=lambda name: name not in outer)
    cited = cited[:3]
    inputs = [dict(role='current peripheral view', view=name,
                   image=artifact(run, verify_artifact(out / 'before', views[name]['rgb'])).model_dump())
              for name in cited]
    inputs += visual_inputs(run, revision, region=target.id)
    request = dict(task=task.model_dump(), problem=issue.model_dump(), images=inputs,
                   inspection=artifact(run, out / 'before/coverage.json').model_dump())
    if node:
        request['target'] = node.model_dump()
    request_path = out / 'request.json'
    if request_path.exists() and read(request_path) != request:
        raise Failure('stale_revision', 'inspection repair inputs changed')
    write(request_path, request)
    work = out / 'workspace'
    if not work.exists():
        copy_source(source, work)
    elif not (out / 'edit/pending.json').exists() and not (out / 'edit/receipt.json').exists():
        if describe(work) != describe(source):
            raise Failure('reconcile_required', 'unrecorded workspace changes')
    registry = read(verify_artifact(out / 'before', before['capture']))
    edit = edit_region(run, work, out / 'edit', cfg, plan, task, registry, inputs,
                       defect=issue.model_dump(), permitted_files=allowed)
    write(out / 'edit-summary.json', edit.model_dump())
    pre = check_region_scope(plan, task, revision, source, work, registry, registry)
    write(out / 'source-scope.json', pre)
    if (pre['status'] != 'within_scope' or not pre['changed_paths'] or edit.scope_proposals
            or not set(pre['changed_paths']) <= set(allowed)):
        return reject('No scoped change or a cross-region proposal')
    candidate = snapshot(run, work, snap['case_id'], revision)
    write(out / 'snapshot.json', candidate)
    gates = adapter.validate(work, out / 'validation')
    if (set(gates) != required
            or any(g['status'] != 'pass' for g in gates.values())):
        return reject('Engineering gates failed')
    if describe(work) != describe(verified(run, candidate)):
        raise Failure('stale_revision', 'validation changed candidate source')
    after = inspect_scene(work, out / 'after', plan, cfg, extra=extra)
    current = read(verify_artifact(out / 'after', after['capture']))
    scope = check_region_scope(plan, task, revision, source, work, registry, current)
    write(out / 'scope.json', scope)
    if scope['status'] != 'within_scope':
        return reject('Protected neighbor, camera or environment changed')
    if node:
        old = {r['object_id']: r for r in registry['registry']}
        new = {r['object_id']: r for r in current['registry']}
        if cfg.get('world4'):
            from .world.atlas import within_part
            if not within_part(old, new, node):
                return reject('Edited objects escaped the authorized ownership tree')
        elif set(new)!=set(old) or any(old[k]!=new[k] for k in old if k!=node.oid):
            return reject('Object registry changed beyond the target')
        if any(after['objects'][node.oid]['views'].get(name,0)<512 for name in cited):
            return reject('Insufficient object visibility after editing')
    if current['registry'] == registry['registry']:
        return reject('No measured object change')
    for rid, region in before['regions'].items():
        if region['visibility'] == 'observed' and after['regions'][rid]['visibility'] != 'observed':
            return reject(f'Lost coverage in {rid}')
    if not set(cited) <= set(after['regions'][target.id]['observed_views']):
        return reject('The edited region disappeared from a comparison view')
    # Compare the same viewpoints without telling the reviewer which set is new.
    order = [('before', before), ('after', after)]
    if int(revision[:2], 16) % 2:
        order.reverse()
    images = []
    for side, evidence in order:
        by_name = {f['name']: f for f in evidence['frames']}
        images.extend(verify_artifact(out / side, by_name[n]['rgb']) for n in cited)
    verdict = review(cfg, out / 'comparison', 'coverage_compare',
                     dict(problem=issue.model_dump(), views_per_set=cited), images, Comparison)
    write(out / 'comparison.json', dict(order=[s for s, _ in order], **verdict.model_dump()))
    if verdict.regression or verdict.winner != ('B' if order[1][0] == 'after' else 'A'):
        return reject('Local improvement not verified without regressions')
    return candidate
