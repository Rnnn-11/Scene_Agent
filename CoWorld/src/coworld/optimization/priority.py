"""Two-stage Hero priority calculation: planning-stage selection and post-coarse dynamic promotion."""
from pydantic import Field

from ..contracts import Strict

DEFAULT_PLANNING_WEIGHTS = {
    'requirement_importance': 0.50,
    'instance_coverage': 0.25,
    'spatial_position': 0.25,
}

DEFAULT_POST_COARSE_WEIGHTS = {
    'requirement_importance': 0.25,
    'visual_defect': 0.20,
    'multiview_visibility': 0.15,
    'instance_coverage': 0.15,
    'spatial_undercoverage': 0.15,
    'motion_importance': 0.10,
}


class PlanningCandidate(Strict):
    """Stage 1 (pre-render) inputs available strictly from Intent + ScenePlan + WorldIR."""
    prototype_id: str = Field(min_length=1)
    requirement_importance: float = Field(ge=0.0, le=1.0)
    instance_count: int = Field(ge=1)
    total_instances: int = Field(ge=1)
    spatial_position: float = Field(ge=0.0, le=1.0)
    is_motion: bool = False


class PostCoarseCandidate(Strict):
    """Stage 2 (post-coarse render) inputs grounded in real pixel coverage and inspection defects."""
    target_id: str = Field(min_length=1)
    requirement_importance: float = Field(ge=0.0, le=1.0)
    visual_defect: float = Field(ge=0.0, le=1.0)
    multiview_visibility: float = Field(ge=0.0, le=1.0)
    instance_coverage: float = Field(ge=0.0, le=1.0)
    spatial_undercoverage: float = Field(ge=0.0, le=1.0)
    motion_importance: float = Field(default=0.0, ge=0.0, le=1.0)


def score_planning_priority(candidate: PlanningCandidate, weights: dict[str, float] | None = None) -> float:
    w = weights or DEFAULT_PLANNING_WEIGHTS
    coverage = min(1.0, candidate.instance_count / max(1, candidate.total_instances))
    score = (
        w['requirement_importance'] * candidate.requirement_importance
        + w['instance_coverage'] * coverage
        + w['spatial_position'] * candidate.spatial_position
    )
    return round(min(1.0, max(0.0, score)), 4)


def rank_planning_heroes(
    candidates: list[PlanningCandidate],
    *,
    hero_threshold: float = 0.55,
    weights: dict[str, float] | None = None,
) -> dict:
    """Stage 1 dynamic Hero selection (no fixed count cap; motion prototypes always preserved)."""
    scored = []
    selected = []
    for cand in candidates:
        score = score_planning_priority(cand, weights=weights)
        chosen = cand.is_motion or score >= hero_threshold
        row = {
            'prototype_id': cand.prototype_id,
            'score': score,
            'is_motion': cand.is_motion,
            'selected': chosen,
            'reason': 'motion_preserved' if cand.is_motion else (
                'above_threshold' if chosen else 'parametric_initial'
            ),
        }
        scored.append(row)
        if chosen:
            selected.append(cand.prototype_id)
    scored.sort(key=lambda r: (0 if r['is_motion'] else 1, -r['score'], r['prototype_id']))
    return {
        'stage': 'planning',
        'hero_threshold': hero_threshold,
        'selected_ids': selected,
        'ranking': scored,
    }


def score_post_coarse_priority(candidate: PostCoarseCandidate, weights: dict[str, float] | None = None) -> float:
    """Stage 2 priority score driven by real rendering defects, visibility and spatial coverage."""
    w = weights or DEFAULT_POST_COARSE_WEIGHTS
    score = (
        w['requirement_importance'] * candidate.requirement_importance
        + w['visual_defect'] * candidate.visual_defect
        + w['multiview_visibility'] * candidate.multiview_visibility
        + w['instance_coverage'] * candidate.instance_coverage
        + w['spatial_undercoverage'] * candidate.spatial_undercoverage
        + w['motion_importance'] * candidate.motion_importance
    )
    return round(min(1.0, max(0.0, score)), 4)


def rebalance_heroes(
    ir,
    quality_map,
    *,
    promote_threshold: float = 0.45,
    weights: dict[str, float] | None = None,
):
    """Stage 2 dynamic promotion: upgrade under-performing parametric prototypes (e.g. rear rows) to hero_code.

    Never demotes motion_code prototypes and never enforces a rigid Hero count ceiling.
    """
    promoted = []
    rankings = []
    proto_by_id = ir.prototype_map()

    for proto in ir.prototypes:
        entry = quality_map.entries.get(proto.id)
        if entry is None:
            continue
        cand = PostCoarseCandidate(
            target_id=proto.id,
            requirement_importance=entry.requirement_importance,
            visual_defect=entry.visual_defect(),
            multiview_visibility=entry.multiview_visibility,
            instance_coverage=entry.instance_coverage,
            spatial_undercoverage=entry.spatial_undercoverage(),
            motion_importance=1.0 if (proto.authoring_mode == 'motion_code' or entry.is_motion) else 0.0,
        )
        score = score_post_coarse_priority(cand, weights=weights)
        has_issue_defect = bool(entry.unresolved_issues) and (
            (entry.overall_score(quality_map.min_coverage) or 0.0) < quality_map.target_score
        )
        has_concrete_defect = (
            entry.visual_defect() >= 0.12
            or entry.spatial_undercoverage() >= 0.4
            or has_issue_defect
        )
        # Static well-covered parametric prototypes have 0 motion_importance and 0 spatial_undercoverage
        # (0.25 of the post-coarse weight pool), so allow explicit below-target inspection defects
        # to promote with a slightly relaxed threshold while clean prototypes stay parametric.
        effective_threshold = (
            max(0.32, promote_threshold - 0.10) if has_issue_defect else promote_threshold
        )
        should_promote = (
            proto.authoring_mode == 'parametric'
            and entry.is_verified(quality_map.min_coverage)
            and score >= effective_threshold
            and has_concrete_defect
        )
        rankings.append({
            'prototype_id': proto.id,
            'previous_mode': proto.authoring_mode,
            'priority_score': score,
            'promoted': should_promote,
        })
        if should_promote:
            promoted.append(proto.id)

    rankings.sort(key=lambda r: (-r['priority_score'], r['prototype_id']))
    if not promoted:
        return ir, {'promoted_ids': [], 'rankings': rankings}

    promoted_set = set(promoted)
    new_protos = [
        p.model_copy(update={'authoring_mode': 'hero_code', 'needs_visual_guide': True})
        if p.id in promoted_set else p
        for p in ir.prototypes
    ]
    new_nodes = [
        n.model_copy(update={'authoring_mode': 'hero_code'})
        if n.prototype_id in promoted_set and proto_by_id[n.prototype_id].authoring_mode == 'parametric'
        else n
        for n in ir.nodes
    ]
    revised = ir.model_copy(update={'prototypes': new_protos, 'nodes': new_nodes})
    return revised, {'promoted_ids': sorted(promoted), 'rankings': rankings}
