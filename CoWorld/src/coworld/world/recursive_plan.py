"""Adaptive top-down recursive planner with per-branch Solid/Void whitebox validation and budget guards."""
from collections import deque
from pathlib import Path

from pydantic import Field

from ..contracts import Strict
from ..workspace import Failure, write
from .ir import SpatialRelation, PrototypeFamily, MAX_DEPTH, ParametricStyle, Prototype, RecursiveNode, WorldIR
from .massing import ir_conflicts, planned_cameras, save_ir_whitebox


class Subdivision(Strict):
    spatial_relations: list[SpatialRelation] = Field(default_factory=list)
    prototype_families: list[PrototypeFamily] = Field(default_factory=list)
    prototypes: list[Prototype] = Field(default_factory=list, max_length=16)
    children: list[RecursiveNode] = Field(min_length=1, max_length=24)
    rationale: str = Field(min_length=1)


def _merge_prototypes(existing: list[Prototype], added: list[Prototype]) -> list[Prototype]:
    by_id = {p.id: p for p in existing}
    for proto in added:
        if proto.id in by_id and by_id[proto.id] != proto:
            raise Failure('invalid_subdivision', f'conflicting prototype definition: {proto.id}')
        by_id[proto.id] = proto
    return list(by_id.values())


def apply_subdivision(
    ir: WorldIR,
    plan,
    parent_id: str,
    subdivision: Subdivision,
    *,
    cameras=(),
    support_tol: float = 0.15,
) -> WorldIR:
    """Apply one recursive group subdivision and immediately verify tree + Solid/Void whitebox geometry."""
    by_id = {n.id: n for n in ir.nodes}
    parent = by_id.get(parent_id)
    if parent is None or parent.authoring_mode != 'group' or not parent.needs_subdivision:
        raise Failure('invalid_subdivision', f'node {parent_id} is not eligible for subdivision')
    if parent.depth >= MAX_DEPTH:
        raise Failure('invalid_subdivision', f'node {parent_id} reached max_depth={MAX_DEPTH}')

    expected_depth = parent.depth + 1
    for child in subdivision.children:
        if child.parent != parent_id or child.region != parent.region:
            raise Failure('invalid_subdivision', f'child {child.id} must stay under {parent_id} in {parent.region}')
        if child.depth != expected_depth:
            raise Failure('invalid_subdivision', f'child {child.id} must have depth={expected_depth}')

    merged_protos = _merge_prototypes(ir.prototypes, subdivision.prototypes)
    updated_nodes = [
        n.model_copy(update={'needs_subdivision': False}) if n.id == parent_id else n
        for n in ir.nodes
    ]
    updated_nodes.extend(subdivision.children)
    if len(updated_nodes) > 512:
        raise Failure('invalid_subdivision', 'world IR capacity exceeded (512 nodes)')

    revised = ir.model_copy(update={'prototypes': merged_protos, 'nodes': updated_nodes,
                                    'spatial_relations': ir.spatial_relations + subdivision.spatial_relations,
                                    'prototype_families': ir.prototype_families + subdivision.prototype_families})
    revised.validate_tree(plan, allow_pending_groups=True)
    errors = ir_conflicts(revised, plan, cameras=cameras, support_tol=support_tol)
    if errors:
        raise Failure('invalid_subdivision', str(errors[:12]))
    return revised


def _collapse_pending_group(ir: WorldIR, node_id: str) -> WorldIR:
    """Convert an unexpanded group (stopped by depth/budget) into a valid parametric leaf with identical bounds."""
    proto_id = f'fallback_{node_id}'[:48]
    existing_ids = {p.id for p in ir.prototypes}
    suffix = 1
    while proto_id in existing_ids:
        proto_id = f'fallback_{node_id[:36]}_{suffix}'
        suffix += 1
    target = next(n for n in ir.nodes if n.id == node_id)
    proto = Prototype(
        id=proto_id,
        authoring_mode='parametric',
        category='cluster',
        brief=target.brief,
        checks=list(target.checks),
        parametric=ParametricStyle(archetype='prop_solid'),
        priority=10,
    )
    new_nodes = [
        n.model_copy(update={
            'authoring_mode': 'parametric',
            'prototype_id': proto_id,
            'needs_subdivision': False,
        }) if n.id == node_id else n
        for n in ir.nodes
    ]
    return ir.model_copy(update={'prototypes': [*ir.prototypes, proto], 'nodes': new_nodes})


def plan_recursively(
    run: Path,
    plan,
    case: dict,
    initial_ir: WorldIR,
    call,
    *,
    max_depth: int = MAX_DEPTH,
    max_heroes: int | None = None,
    max_subdivisions: int = 12,
    remaining_calls=None,
    min_reserve: int = 12,
    track_only: bool = True,
    cameras=None,
    support_tol: float = 0.15,
) -> tuple[WorldIR, dict, list[Path]]:
    """Top-down adaptive recursive expansion with per-branch Solid/Void whitebox verification."""
    if not 1 <= max_depth <= MAX_DEPTH:
        raise Failure('invalid_config', f'max_depth must be between 1 and {MAX_DEPTH}')
    if cameras is None:
        cameras = planned_cameras(run)

    ir = initial_ir
    ir.validate_tree(plan, allow_pending_groups=True)
    initial_errors = ir_conflicts(ir, plan, cameras=cameras, support_tol=support_tol)
    if initial_errors:
        raise Failure('invalid_ir', str(initial_errors[:12]))

    region_order = {r.id: idx for idx, r in enumerate(plan.regions)}
    queue = deque(
        sorted(
            (n.id for n in ir.nodes if n.authoring_mode == 'group' and n.needs_subdivision),
            key=lambda nid: next((n.depth, region_order.get(n.region, 999), n.id) for n in ir.nodes if n.id == nid),
        )
    )
    expanded = []
    stopped = []

    while queue:
        node_id = queue.popleft()
        node = next(n for n in ir.nodes if n.id == node_id)
        if not node.needs_subdivision:
            continue

        stop_reason = None
        if node.depth >= max_depth:
            stop_reason = f'max_depth({max_depth})'
        elif len(expanded) >= max_subdivisions:
            stop_reason = f'max_subdivisions({max_subdivisions})'
        elif not track_only and remaining_calls is not None and remaining_calls() <= min_reserve:
            stop_reason = f'budget_reserve({min_reserve})'

        if stop_reason is not None:
            has_children = any(n.parent == node_id for n in ir.nodes)
            if has_children:
                ir = ir.model_copy(update={
                    'nodes': [
                        n.model_copy(update={'needs_subdivision': False}) if n.id == node_id else n
                        for n in ir.nodes
                    ]
                })
            else:
                ir = _collapse_pending_group(ir, node_id)
            stopped.append(dict(node=node_id, depth=node.depth, reason=stop_reason))
            continue

        region_info = next(r.model_dump() for r in plan.regions if r.id == node.region)
        siblings = [
            n.model_dump() for n in ir.nodes
            if n.region == node.region and n.id != node.id
        ]
        context = dict(
            style=ir.style,
            interior=ir.interior or node.interior,
            terrain=ir.terrain.model_dump(),
            prompt=case['prompt'],
            requirements=case.get('must_have', []),
            relations=plan.spatial_relations,
            region=region_info,
            target_group=node.model_dump(),
            existing_prototypes=[p.model_dump() for p in ir.prototypes],
            region_neighbors=siblings,
            planned_cameras=cameras,
            max_depth=max_depth,
            max_hero_prototypes=None if track_only else max_heroes,
        )
        task_name = f'subdivide-d{node.depth}-{node.id}'
        draft, ir = call(
            task_name,
            'world_subdivide',
            context,
            [],
            Subdivision,
            validate=lambda d, nid=node_id, current=ir: apply_subdivision(
                current, plan, nid, d, cameras=cameras, support_tol=support_tol
            ),
        )
        expanded.append(dict(
            node=node_id,
            task=task_name,
            depth=node.depth,
            children=[c.id for c in draft.children],
            rationale=draft.rationale,
        ))
        for child in draft.children:
            if child.authoring_mode == 'group' and child.needs_subdivision:
                queue.append(child.id)

    demoted = []
    if not track_only and max_heroes is not None:
        ir, demoted = ir.enforce_hero_quota(max_heroes)
    ir.validate_tree(plan, allow_pending_groups=False)
    final_errors = ir_conflicts(ir, plan, cameras=cameras, support_tol=support_tol)
    if final_errors:
        raise Failure('invalid_ir', str(final_errors[:12]))

    wb_files = save_ir_whitebox(run, ir, plan, cameras=cameras)
    ir_path = run / 'world/ir.json'
    audit_path = run / 'world/recursion-audit.json'
    audit = dict(
        track_only=track_only,
        max_depth=max_depth,
        max_heroes=None if track_only else max_heroes,
        expanded=expanded,
        stopped=stopped,
        demoted_heroes=demoted,
        prototype_count=len(ir.prototypes),
        node_count=len(ir.nodes),
    )
    write(ir_path, ir.model_dump())
    write(audit_path, audit)
    return ir, audit, [ir_path, audit_path, *wb_files]
