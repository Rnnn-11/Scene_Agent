"""Constrained edits to an otherwise validated spatial proposal."""

from collections import Counter
from typing import Annotated

from pydantic import Field, FiniteFloat

from ..contracts import Strict
from ..workspace import Failure, canonical
from ..world.ir import Prototype, RecursiveNode, WorldIR
from ..world.massing import _box_separation_3d, corners, ir_conflicts
from ..world.spatial import SpatialRelation, attachment_regions


class Connection(Strict):
    relation_id: str
    prototype: Prototype
    instance: RecursiveNode


class PlanPatch(Strict):
    translations: dict[str, Annotated[list[FiniteFloat], Field(min_length=3, max_length=3)]] = (
        Field(default_factory=dict)
    )
    connections: list[Connection] = Field(default_factory=list)


def translation_scope(scene, errors):
    """Use the same move permissions for the planner and the patch validator."""
    ids = {nid for e in errors for nid in e.get('ids', [])}
    tracked = {t['node_id'] for t in scene.motion_graph}
    supports = {n.support for n in scene.nodes}
    supports.update(r.target for r in scene.spatial_relations if r.relation == 'supported_by')
    locked = {}
    for node in scene.nodes:
        if node.id not in ids:
            continue
        if not node.editable:
            locked[node.id] = 'not editable'
        elif node.id in tracked or node.authoring_mode == 'motion_code':
            locked[node.id] = 'motion'
        elif node.authoring_mode == 'group':
            locked[node.id] = 'group'
        elif node.id in supports:
            locked[node.id] = 'support'
    return {n.id for n in scene.nodes if n.id in ids and n.id not in locked}, locked


def region_translation_bounds(proposal, errors):
    """Feasible world-space deltas for all oriented solids in a single XZ region."""
    regions = {r.id: r for r in proposal.plan.regions}
    outside = {nid for e in errors if e['kind'] == 'outside_region' for nid in e['ids']}
    crossing = {r.subject for r in proposal.ir.spatial_relations if r.relation == 'crosses'}
    crossing.update(attachment_regions(proposal.ir))
    bounds = {}
    for node in proposal.ir.nodes:
        if node.id not in outside or node.id in crossing:
            continue
        points = [p for v in node.effective_volumes() if v.kind == 'solid' for p in corners(v)]
        if not points:
            continue
        region = regions[node.region]
        axes = {}
        for axis, coords, i in (('dx', [x for x, _ in points], 0), ('dz', [z for _, z in points], 2)):
            half = region.extents[i] / 2 + 0.001
            axes[axis] = [region.center[i] - half - min(coords), region.center[i] + half - max(coords)]
        bounds[node.id] = dict(**axes, fits=all(lo <= hi for lo, hi in axes.values()))
    return bounds


def patch_context(brief, proposal, errors):
    scene = proposal.ir
    ids = {nid for e in errors for nid in e.get('ids', [])}
    local = [n for n in scene.nodes if n.id in ids]
    regions = {n.region for n in local}
    allowed, locked = translation_scope(scene, errors)
    return {
        'task': (
            'Repair the existing proposal. Return only a local patch matching response_schema. '
            'Translate only IDs listed in translatable_ids, by world-space xyz deltas. '
            'Omit locked IDs even for zero moves. Region extents are FULL widths, not radii. '
            'region_translation_bounds gives necessary [min,max] dx,dz for each affected leaf. '
            'If fits is false, translation cannot contain the leaf. Do not guess a move. '
            'Only if the intended attachment is indirect, supply a physical connecting instance '
            'and a fresh prototype per failed attached_to relation. Its solids must reach both '
            'endpoints and clear other geometry. Prefer connections with unchanged endpoint '
            'positions for indirect attachments. Use connected smaller solid boxes for bent '
            'links to avoid intersecting the underlying supports. Use grounded=false for suspended '
            'instances and their volumes. The host adds both contacts and cross-region '
            'permissions. Never change requirements, tolerances, or unrelated objects.'
        ),
        'brief': brief,
        'conflicts': errors,
        'translatable_ids': sorted(allowed),
        'locked_ids': locked,
        'region_translation_bounds': region_translation_bounds(proposal, errors),
        'terrain': scene.terrain.model_dump(),
        'style': proposal.style.model_dump(),
        'existing_prototypes': sorted(scene.prototype_map()),
        'regions': [r.model_dump() for r in proposal.plan.regions if r.id in regions],
        'targets': [n.model_dump() for n in local],
        'neighbors': [
            n.model_dump(include={'id', 'base', 'size', 'yaw', 'scale', 'volumes', 'region'})
            for n in scene.nodes
            if n.region in regions and n.id not in ids
        ],
        'relations': [
            r.model_dump() for r in scene.spatial_relations if ids & {r.subject, r.target}
        ],
        'motion': scene.motion_graph,
        'cameras': scene.camera_graph,
    }


def apply_patch(proposal, errors, patch):
    trial = proposal.model_copy(deep=True)
    scene = trial.ir
    nodes = {n.id: n for n in scene.nodes}
    allowed, locked = translation_scope(scene, errors)
    forbidden = patch.translations.keys() - allowed
    if forbidden:
        reasons = {nid: locked.get(nid, 'unknown or unrelated') for nid in sorted(forbidden)}
        raise Failure('invalid_patch', f'translation outside editable conflict set: {reasons}')
    for nid, delta in patch.translations.items():
        node = nodes[nid]
        for obj in (node, *node.volumes):
            obj.base = [x + d for x, d in zip(obj.base, delta, strict=True)]
    eligible = {(e['relation'], *e['ids']) for e in errors if e['kind'] == 'adjacency_gap'}
    for link in patch.connections:
        matches = [r for r in scene.spatial_relations if r.id == link.relation_id]
        if len(matches) != 1:
            raise Failure('invalid_patch', 'ambiguous attachment')
        rel = matches[0]
        if rel.relation != 'attached_to' or (rel.id, rel.subject, rel.target) not in eligible:
            raise Failure('invalid_patch', 'only conflicting attachments may be connected')
        a, b = nodes[rel.subject], nodes[rel.target]
        n, p = link.instance, link.prototype
        if (
            not a.editable
            or not b.editable
            or {a.id, b.id} & {t['node_id'] for t in scene.motion_graph}
            or any(x.authoring_mode in ('motion_code', 'group') for x in (a, b))
            or n.id in nodes
            or n.region not in {a.region, b.region}
            or n.parent != n.region
            or n.prototype_id != p.id
            or p.id in scene.prototype_map()
            or p.source_ref
            or p.source_sha256
            or p.authoring_mode == 'motion_code'
            or n.authoring_mode != p.authoring_mode
            or not any(v.kind == 'solid' for v in n.effective_volumes())
        ):
            raise Failure('invalid_patch', 'invalid connection or protected endpoint')
        solids = [v for v in n.effective_volumes() if v.kind == 'solid']
        reached = [solids.pop()]
        while solids:
            for i, volume in enumerate(solids):
                if any(_box_separation_3d(volume, other) <= 0.001 for other in reached):
                    reached.append(solids.pop(i))
                    break
            else:
                raise Failure('invalid_patch', 'connector solids are disconnected')
        scene.prototypes.append(p)
        scene.nodes.append(n)
        nodes[n.id] = n
        scene.spatial_relations.remove(rel)
        for target in (a, b):
            scene.spatial_relations.append(
                SpatialRelation(
                    subject=n.id,
                    target=target.id,
                    relation='attached_to',
                    tolerance_m=rel.tolerance_m,
                    boundary_contract=rel.boundary_contract,
                    note=rel.note,
                )
            )
            if target.region != n.region:
                scene.spatial_relations.append(
                    SpatialRelation(
                        subject=n.id,
                        target=target.region,
                        relation='crosses',
                        allowed_regions=[n.region, target.region],
                    )
                )
    trial.ir = WorldIR.model_validate(scene.model_dump())
    trial.ir.validate_tree(
        trial.plan, allow_pending_groups=any(n.needs_subdivision for n in scene.nodes)
    )
    remaining = ir_conflicts(trial.ir, trial.plan, cameras=trial.ir.camera_graph)

    # A partial improvement may only remove errors, never introduce or worsen one.
    def signatures(rows):
        return Counter(canonical(e) for e in rows)

    if not signatures(remaining) < signatures(errors):
        raise Failure('invalid_patch', f'no strict improvement, rolled back: {remaining[:6]}')
    return trial, remaining


class ReferencePatch(Strict):
    """Keys are the exact invalid slots reported by the host, never arbitrary paths."""

    replacements: dict[str, str]


def invalid_references(proposal):
    from ..world.spatial import MEDIA_TARGETS, valid_subject

    nodes = {node.id: node for node in proposal.ir.nodes}
    regions = {region.id for region in proposal.plan.regions}
    missing = {}
    for i, rel in enumerate(proposal.ir.spatial_relations):
        if not valid_subject(rel, nodes, regions, proposal.ir.camera_graph):
            missing[f'{i}.subject'] = rel.subject
        if rel.target not in nodes.keys() | regions | MEDIA_TARGETS:
            missing[f'{i}.target'] = rel.target
        for j, region in enumerate(rel.allowed_regions):
            if region not in regions:
                missing[f'{i}.allowed_regions.{j}'] = region
    return missing


def repair_references(proposal, patch):
    missing = invalid_references(proposal)
    if not missing or patch.replacements.keys() != missing.keys():
        absent = sorted(missing.keys() - patch.replacements.keys())
        extra = sorted(patch.replacements.keys() - missing.keys())
        raise Failure('invalid_patch', f'Replace exactly the reported missing references. Missing {absent}, unexpected {extra}')
    trial = proposal.model_copy(deep=True)
    for key, value in patch.replacements.items():
        index, field, *slot = key.split('.')
        rel = trial.ir.spatial_relations[int(index)]
        if slot:
            rel.allowed_regions[int(slot[0])] = value
        else:
            setattr(rel, field, value)
    # Preserve stable relation IDs and recheck constraints including self references.
    trial.ir.spatial_relations = [
        SpatialRelation.model_validate(rel.model_dump()) for rel in trial.ir.spatial_relations
    ]
    return trial
