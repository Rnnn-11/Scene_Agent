"""Adaptive quality-driven optimization: QualityMap, two-stage Priority, and Hero/Region/Boundary refinement."""
from .boundary_refine import BoundaryContract, coordinate_boundary, issue_boundary_contract
from .hero_refine import (
    BlindABVerdict,
    RefinementOutcome,
    build_hero_refinement_packet,
    refine_hero_prototype,
)
from .priority import (
    DEFAULT_PLANNING_WEIGHTS,
    DEFAULT_POST_COARSE_WEIGHTS,
    PlanningCandidate,
    PostCoarseCandidate,
    rank_planning_heroes,
    rebalance_heroes,
    score_planning_priority,
    score_post_coarse_priority,
)
from .quality_map import (
    DimensionState,
    OptimizationAction,
    QualityEntry,
    QualityMap,
    StopDecision,
)
from .region_refine import refine_region, region_exclusive_sources

__all__ = [
    'BlindABVerdict',
    'BoundaryContract',
    'DEFAULT_PLANNING_WEIGHTS',
    'DEFAULT_POST_COARSE_WEIGHTS',
    'DimensionState',
    'OptimizationAction',
    'PlanningCandidate',
    'PostCoarseCandidate',
    'QualityEntry',
    'QualityMap',
    'RefinementOutcome',
    'StopDecision',
    'build_hero_refinement_packet',
    'coordinate_boundary',
    'issue_boundary_contract',
    'rank_planning_heroes',
    'rebalance_heroes',
    'refine_hero_prototype',
    'refine_region',
    'region_exclusive_sources',
    'score_planning_priority',
    'score_post_coarse_priority',
]
