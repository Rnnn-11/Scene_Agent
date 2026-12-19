"""Adaptive quality-driven optimization: QualityMap, two-stage Priority, and Hero/Region/Boundary refinement."""
from .boundary_refine import BoundaryContract, coordinate_boundary, issue_boundary_contract
from .counterfactual import (
    CounterfactualDiagnoser,
    DiagnosisRecord,
    DiagnosisTrigger,
    InterventionSpec,
    InterventionTrial,
    check_diagnosis_gate,
    guard_forbid_diagnostic_promotion,
)
from .hero_refine import (
    BlindABVerdict,
    RefinementOutcome,
    build_hero_refinement_packet,
    refine_hero_prototype,
)
from .joint_transaction import (
    JointMemberTask,
    JointTransactionCoordinator,
    JointTransactionResult,
    JointTransactionSpec,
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
    'CounterfactualDiagnoser',
    'DEFAULT_PLANNING_WEIGHTS',
    'DEFAULT_POST_COARSE_WEIGHTS',
    'DiagnosisRecord',
    'DiagnosisTrigger',
    'DimensionState',
    'InterventionSpec',
    'InterventionTrial',
    'JointMemberTask',
    'JointTransactionCoordinator',
    'JointTransactionResult',
    'JointTransactionSpec',
    'OptimizationAction',
    'PlanningCandidate',
    'PostCoarseCandidate',
    'QualityEntry',
    'QualityMap',
    'RefinementOutcome',
    'StopDecision',
    'build_hero_refinement_packet',
    'check_diagnosis_gate',
    'coordinate_boundary',
    'guard_forbid_diagnostic_promotion',
    'issue_boundary_contract',
    'rank_planning_heroes',
    'rebalance_heroes',
    'refine_hero_prototype',
    'refine_region',
    'region_exclusive_sources',
    'score_planning_priority',
    'score_post_coarse_priority',
]
