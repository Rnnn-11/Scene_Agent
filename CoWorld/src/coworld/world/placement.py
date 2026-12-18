"""Bounded 3-step spatial constraint placement solver (CoWorld V5.3.1 Section 4.5).

Step 1: Analytic alignment (support elevation, anchor pairing, flush/waterline draft).
Step 2: Exact geometry / ray / BVH clearance & contact check.
Step 3: Bounded discrete search over approved intervals with fixed step size,
        deterministic axis order, evaluation cap, and tie-breaking by (soft_cost, stable_id).

Explicitly distinguishes:
- SOLVED: feasible placement verified against all hard constraints.
- UNRESOLVED: bounded search exhausted without a feasible candidate (returns best delta,
  tried range, and replan options — never pretends infeasibility is proven).
- INFEASIBLE: provable constraint contradiction (e.g., empty interval, object larger than
  available span minus clearance, conflicting locked anchors).
"""

import itertools
import math
from typing import Callable, Literal

from pydantic import Field, model_validator

from ..contracts import Strict

PlacementStatus = Literal['SOLVED', 'UNRESOLVED', 'INFEASIBLE']


class SearchAxis(Strict):
    """One approved bounded variable axis for discrete placement search."""

    name: Literal['x', 'y', 'z', 'yaw', 'width', 'height', 'depth']
    min_val: float
    max_val: float
    step: float = Field(gt=0.0)
    preferred: float | None = None
    weight: float = Field(default=1.0, ge=0.0)

    def values(self) -> list[float]:
        if self.min_val > self.max_val + 1e-9:
            return []
        if abs(self.max_val - self.min_val) <= 1e-9:
            return [round(self.min_val, 6)]
        count = int(math.floor((self.max_val - self.min_val) / self.step + 1e-9)) + 1
        vals = [round(self.min_val + i * self.step, 6) for i in range(count)]
        if vals[-1] < self.max_val - 1e-6:
            vals.append(round(self.max_val, 6))
        if self.preferred is not None:
            # Deterministic order: closest to preferred first, then ascending value.
            vals.sort(key=lambda v: (round(abs(v - self.preferred), 6), v))
        return vals


class ObstacleBox(Strict):
    """Axis-aligned obstacle proxy in CoWorld +Y-up metres (base = bottom-center)."""

    id: str = Field(min_length=1)
    base: list[float] = Field(min_length=3, max_length=3)
    size: list[float] = Field(min_length=3, max_length=3)
    exempt: bool = False


class PlacementProblem(Strict):
    """Complete scene-agnostic placement problem specification."""

    object_id: str = Field(min_length=1)
    initial_base: list[float] = Field(min_length=3, max_length=3)
    size: list[float] = Field(min_length=3, max_length=3)
    initial_yaw: float = 0.0
    support_y: float | None = None
    waterline_y: float | None = None
    draft_m: float = Field(default=0.0, ge=0.0)
    anchor_target: list[float] | None = Field(default=None, min_length=3, max_length=3)
    min_clearance_m: float = Field(default=0.0, ge=0.0)
    host_bounds_xz: list[float] | None = Field(
        default=None,
        min_length=4,
        max_length=4,
        description='Optional locked host footprint [min_x, max_x, min_z, max_z]',
    )
    obstacles: list[ObstacleBox] = Field(default_factory=list)
    axes: list[SearchAxis] = Field(default_factory=list)
    max_evaluations: int = Field(default=512, ge=1, le=50000)
    tolerance_m: float = Field(default=0.005, ge=0.0)

    @model_validator(mode='after')
    def check_size(self):
        if min(self.size) <= 0:
            raise ValueError('object size must be positive')
        return self


class PlacementCandidate(Strict):
    base: list[float]
    size: list[float]
    yaw: float
    min_clearance_measured_m: float | None = None
    soft_cost: float = 0.0
    hard_violations: list[str] = Field(default_factory=list)


class PlacementResult(Strict):
    object_id: str
    status: PlacementStatus
    stage_reached: Literal['preflight', 'analytic', 'exact_check', 'discrete_search']
    selected: PlacementCandidate | None = None
    best_rejected: PlacementCandidate | None = None
    evaluations: int = 0
    tried_ranges: dict[str, list[float]] = Field(default_factory=dict)
    reason: str = ''
    replan_options: list[str] = Field(default_factory=list)


def _aabb_bounds(base: list[float], size: list[float], yaw: float) -> tuple[list[float], list[float]]:
    rad = math.radians(yaw)
    c, s = abs(math.cos(rad)), abs(math.sin(rad))
    hx = 0.5 * (size[0] * c + size[2] * s)
    hz = 0.5 * (size[0] * s + size[2] * c)
    return (
        [base[0] - hx, base[1], base[2] - hz],
        [base[0] + hx, base[1] + size[1], base[2] + hz],
    )


def _box_distance(a_min: list[float], a_max: list[float], b_min: list[float], b_max: list[float]) -> float:
    gaps = [max(0.0, a_min[i] - b_max[i], b_min[i] - a_max[i]) for i in range(3)]
    if all(g == 0.0 for g in gaps):
        penetration = min(min(a_max[i], b_max[i]) - max(a_min[i], b_min[i]) for i in range(3))
        return -penetration
    return math.sqrt(sum(g * g for g in gaps))


def _check_provable_infeasibility(problem: PlacementProblem) -> str | None:
    """Detect mathematically provable constraint contradictions before searching."""
    for axis in problem.axes:
        if axis.min_val > axis.max_val + 1e-9:
            return f'empty_interval:{axis.name}({axis.min_val}>{axis.max_val})'

    if problem.support_y is not None and problem.waterline_y is not None:
        expected_water_base = problem.waterline_y - problem.draft_m
        if abs(problem.support_y - expected_water_base) > problem.tolerance_m + 1e-6:
            return (
                f'conflicting_vertical_locks:support_y={problem.support_y}'
                f'_vs_waterline_base={expected_water_base}'
            )

    if problem.host_bounds_xz is not None:
        min_x, max_x, min_z, max_z = problem.host_bounds_xz
        if min_x > max_x or min_z > max_z:
            return 'empty_host_bounds_xz'
        min_w = min(
            [problem.size[0]]
            + [a.min_val for a in problem.axes if a.name == 'width']
        )
        min_d = min(
            [problem.size[2]]
            + [a.min_val for a in problem.axes if a.name == 'depth']
        )
        # Even at optimal 90-deg rotation, minimum footprint cannot fit inside host minus clearance.
        avail_x = (max_x - min_x) - 2.0 * problem.min_clearance_m
        avail_z = (max_z - min_z) - 2.0 * problem.min_clearance_m
        can_fit_0 = min_w <= avail_x + problem.tolerance_m and min_d <= avail_z + problem.tolerance_m
        can_fit_90 = min_d <= avail_x + problem.tolerance_m and min_w <= avail_z + problem.tolerance_m
        if not (can_fit_0 or can_fit_90):
            return (
                f'object_exceeds_host_span:min_footprint=({min_w:.3f},{min_d:.3f})'
                f'_avail=({avail_x:.3f},{avail_z:.3f})'
            )

    return None


def _analytic_initial(problem: PlacementProblem) -> tuple[list[float], list[float], float]:
    """Step 1: analytic alignment for support elevation, waterline draft, and anchor pairing."""
    base = list(problem.initial_base)
    size = list(problem.size)
    yaw = float(problem.initial_yaw)
    if problem.anchor_target is not None:
        base = list(problem.anchor_target)
    if problem.support_y is not None:
        base[1] = float(problem.support_y)
    elif problem.waterline_y is not None:
        base[1] = float(problem.waterline_y - problem.draft_m)
    return base, size, yaw


def solve_placement(
    problem: PlacementProblem,
    *,
    exact_evaluator: Callable[[list[float], list[float], float], tuple[bool, float | None, list[str]]] | None = None,
) -> PlacementResult:
    """Run deterministic 3-step spatial placement solver.

    `exact_evaluator` (optional) hooks real Blender ray/BVH evaluation:
    given (base, size, yaw) -> (passed, min_clearance_m, violation_messages).
    """
    infeasible_reason = _check_provable_infeasibility(problem)
    if infeasible_reason is not None:
        return PlacementResult(
            object_id=problem.object_id,
            status='INFEASIBLE',
            stage_reached='preflight',
            reason=infeasible_reason,
            replan_options=['relax_locked_host_or_dimensions_at_parent', 'replan_spatial_interface'],
        )

    def evaluate(base: list[float], size: list[float], yaw: float) -> PlacementCandidate:
        violations: list[str] = []
        a_min, a_max = _aabb_bounds(base, size, yaw)
        if problem.host_bounds_xz is not None:
            min_x, max_x, min_z, max_z = problem.host_bounds_xz
            c = problem.min_clearance_m
            tol = problem.tolerance_m
            if a_min[0] < min_x + c - tol or a_max[0] > max_x - c + tol:
                violations.append('outside_host_x')
            if a_min[2] < min_z + c - tol or a_max[2] > max_z - c + tol:
                violations.append('outside_host_z')

        min_dist: float | None = None
        for obs in problem.obstacles:
            if obs.exempt or obs.id == problem.object_id:
                continue
            b_min, b_max = _aabb_bounds(obs.base, obs.size, 0.0)
            dist = _box_distance(a_min, a_max, b_min, b_max)
            min_dist = dist if min_dist is None else min(min_dist, dist)
            if dist + problem.tolerance_m < problem.min_clearance_m:
                violations.append(f'clearance_violation:{obs.id}:{dist:.4f}m')

        if exact_evaluator is not None:
            ok, bvh_dist, bvh_errs = exact_evaluator(base, size, yaw)
            if bvh_dist is not None:
                min_dist = bvh_dist if min_dist is None else min(min_dist, bvh_dist)
            if not ok:
                violations.extend(bvh_errs or ['exact_bvh_failed'])

        # Soft cost: deviation from preferred values / analytic initial pose.
        soft_cost = 0.0
        for axis in problem.axes:
            pref = axis.preferred
            if pref is None:
                continue
            cur = {
                'x': base[0], 'y': base[1], 'z': base[2], 'yaw': yaw,
                'width': size[0], 'height': size[1], 'depth': size[2],
            }[axis.name]
            soft_cost += axis.weight * abs(cur - pref)
        soft_cost = round(soft_cost, 6)
        return PlacementCandidate(
            base=[round(v, 6) for v in base],
            size=[round(v, 6) for v in size],
            yaw=round(yaw, 6),
            min_clearance_measured_m=round(min_dist, 6) if min_dist is not None else None,
            soft_cost=soft_cost,
            hard_violations=violations,
        )

    # Step 1 + Step 2: Analytic alignment followed by exact check.
    base0, size0, yaw0 = _analytic_initial(problem)
    cand0 = evaluate(base0, size0, yaw0)
    if not cand0.hard_violations:
        return PlacementResult(
            object_id=problem.object_id,
            status='SOLVED',
            stage_reached='exact_check' if exact_evaluator else 'analytic',
            selected=cand0,
            evaluations=1,
            reason='analytic_alignment_passed',
        )

    if not problem.axes:
        return PlacementResult(
            object_id=problem.object_id,
            status='UNRESOLVED',
            stage_reached='exact_check',
            best_rejected=cand0,
            evaluations=1,
            reason='no_adjustable_axes_for_conflict',
            replan_options=['add_bounded_search_axes', 'escalate_to_parent_replan'],
        )

    # Step 3: Bounded deterministic discrete search over approved axes.
    ordered_axes = list(problem.axes)
    grids = [a.values() for a in ordered_axes]
    tried_ranges = {a.name: [min(g), max(g)] for a, g in zip(ordered_axes, grids) if g}

    best_feasible: PlacementCandidate | None = None
    best_rejected: PlacementCandidate = cand0
    evals = 1

    for combo in itertools.product(*grids):
        if evals >= problem.max_evaluations:
            break
        b, s, y = list(base0), list(size0), float(yaw0)
        for axis, val in zip(ordered_axes, combo):
            if axis.name == 'x':
                b[0] = val
            elif axis.name == 'y':
                b[1] = val
            elif axis.name == 'z':
                b[2] = val
            elif axis.name == 'yaw':
                y = val
            elif axis.name == 'width':
                s[0] = val
            elif axis.name == 'height':
                s[1] = val
            elif axis.name == 'depth':
                s[2] = val
        cand = evaluate(b, s, y)
        evals += 1
        if not cand.hard_violations:
            if best_feasible is None or (
                cand.soft_cost,
                cand.base,
                cand.size,
                cand.yaw,
                problem.object_id,
            ) < (
                best_feasible.soft_cost,
                best_feasible.base,
                best_feasible.size,
                best_feasible.yaw,
                problem.object_id,
            ):
                best_feasible = cand
        else:
            if (len(cand.hard_violations), -(cand.min_clearance_measured_m or -1e9), cand.soft_cost) < (
                len(best_rejected.hard_violations),
                -(best_rejected.min_clearance_measured_m or -1e9),
                best_rejected.soft_cost,
            ):
                best_rejected = cand

    if best_feasible is not None:
        return PlacementResult(
            object_id=problem.object_id,
            status='SOLVED',
            stage_reached='discrete_search',
            selected=best_feasible,
            evaluations=evals,
            tried_ranges=tried_ranges,
            reason='bounded_discrete_search_solved',
        )

    return PlacementResult(
        object_id=problem.object_id,
        status='UNRESOLVED',
        stage_reached='discrete_search',
        best_rejected=best_rejected,
        evaluations=evals,
        tried_ranges=tried_ranges,
        reason='bounded_search_exhausted_without_feasible_candidate',
        replan_options=['widen_approved_bounds_at_parent', 'replan_neighbor_layout', 'reduce_step_size'],
    )
