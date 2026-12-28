"""P7 working-set selection. Never used to filter acceptance or blind comparison evidence."""

import ast
import math
from functools import lru_cache

from ..optimization.quality_map import OptimizationAction
from ..workspace import canonical, digest


@lru_cache(maxsize=2)
def kit_api(source):
    """Extract signatures from the actual SDK, without sending helper implementations."""
    return [
        f"{fn.name}({ast.unparse(fn.args)}) " + (ast.get_docstring(fn) or "")
        for fn in ast.parse(source).body
        if isinstance(fn, ast.FunctionDef)
    ]


def _near(a, b):
    # Enclosing spheres account for arbitrary yaw and absolute component volumes.
    def solids(n):
        return n.get("volumes") or [
            {
                "base": n["base"],
                "size": [x * y for x, y in zip(n["size"], n.get("scale", [1] * 3))],
            }
        ]

    def sphere(v):
        x, y, z = v["base"]
        return (x, y + v["size"][1] / 2, z), math.hypot(*v["size"]) / 2

    for left in solids(a):
        center, radius = sphere(left)
        for right in solids(b):
            other, reach = sphere(right)
            if math.dist(center, other) <= radius + reach + max(0.25, 0.25 * radius):
                return True
    return False


def neighbors(ir, instances):
    ids = {n["id"] for n in instances}
    linked = {
        end
        for r in ir.spatial_relations
        if ids.intersection((r.subject, r.target))
        for end in (r.subject, r.target)
    }
    linked.update(n.get("support") for n in instances)
    linked.update(t.get("node_id") for t in ir.motion_graph)
    result = []
    for node in ir.nodes:
        if node.id in ids or not node.prototype_id:
            continue
        row = node.model_dump(
            include={
                "id",
                "prototype_id",
                "region",
                "base",
                "size",
                "yaw",
                "scale",
                "volumes",
                "support",
            }
        )
        if node.id in linked or node.support in ids:
            result.append(_node(row))
        elif any(_near(i, row) for i in instances):
            # Near-only context needs the instance pose, not every mesh component.
            row.pop("volumes", None)
            result.append(_node(row))
    return result


def build_context(context, kit):
    """Keep full authorized sources, spatial constraints and briefs. Remove repeated representations."""
    data = dict(context)
    if kit:
        data["kit_api"] = kit_api(kit)
    sources = data.get("sources") or {}
    ref = data.get("source_ref")
    if ref in sources and data.get("current_source") == sources[ref]:
        data.pop("current_source")
    if data.get("spatial_relations") == data.get("constraints"):
        data.pop("spatial_relations", None)
    if data.get("instances"):
        data["instances"] = [_node(n) for n in data["instances"]]
    if isinstance(data.get("scene"), dict) and "nodes" in data["scene"]:
        # Coarse construction keeps every instance and every hard constraint.
        scene = dict(data["scene"])
        scene["nodes"] = [_node(n) for n in scene["nodes"]]
        data["scene"] = scene
    return data


def _node(n):
    # Drop absent optional fields only at the typed node level, never inside arbitrary specifications.
    return {k: v for k, v in n.items() if v is not None and k != "schema_version"}


def inspection_views(cap, subjects):
    if subjects is None:
        return list(cap["rgb_paths"])
    if not subjects:
        return []
    # Temporal sequences remain complete. Preserve an establishing view for context.
    keep = {
        c["name"]
        for c in cap["cameras"]
        if c.get("track") is not None or c["name"].startswith("shot_")
    }
    keep.update(list(cap["rgb_paths"])[:1])
    for nid in subjects:
        keep.update(v for v, px in cap["coverage"][nid]["per_view"].items() if px >= 64)
    return [v for v in cap["rgb_paths"] if v in keep]


def covered_by_regression(cap, focus):
    """Only skip extra scheduled diagnostic shots for already readable subjects."""
    return bool(focus) and all(
        cap.coverage.get(nid, {}).get("verified_views", 0) >= 2
        and all(
            c["status"] == "verified"
            for c in cap.coverage[nid].get("components", {}).values()
        )
        for nid in focus
    )


def evidence_key(entry):
    return digest(
        canonical(
            entry.model_dump(
                include={
                    "instance_evidence",
                    "unresolved_issues",
                    "view_count",
                    "evidence_coverage",
                    "geometry",
                    "spatial",
                    "material",
                    "motion",
                }
            )
        )
    )


def failure_kind(row):
    if row.get("accepted"):
        return None
    errors = row.get("gate_errors") or []
    if errors:
        if errors[0] == "lost visibility":
            return "visibility:" + digest(canonical(sorted(errors[1:])))
        return "gate:" + digest(canonical(errors))
    verdict = row.get("ab_verdict") or {}
    if verdict.get("regression"):
        return "regression"
    if verdict.get("winner") == "tie":
        return "tie"
    reasons = [r for r in row.get("decision_reasons", []) if r != "duplicate_candidate"]
    if reasons:
        return "ab:" + digest(canonical(sorted(reasons)))
    return None


def repeated_failure(prior, outcome):
    """Include rejected attempts within the same transaction, before a retry."""
    reason = failure_kind(outcome)
    if not reason:
        return False
    for row in prior:
        verdict = row.get("verdict")
        if (
            failure_kind(
                {
                    "ab_verdict": verdict.model_dump() if verdict else {},
                    "decision_reasons": row.get("reasons", []),
                    "gate_errors": row.get("errors", []),
                }
            )
            == reason
        ):
            return True
    return False


def protected_targets(ir, inventory, risks, placeholders, families):
    bound = {
        nid
        for _, rule in inventory.rules()
        for b in rule.instances
        for nid in (b.subject_id, b.counterpart_id)
        if nid
    }
    protected = (
        set(risks)
        | set(placeholders)
        | {pid for pid, f in families.items() if f.get("mandatory")}
    )
    protected.update(
        n.prototype_id for n in ir.nodes if n.id in bound and n.prototype_id
    )
    protected.update(
        "region/" + n.region for n in ir.nodes if n.prototype_id in protected
    )
    return protected | bound


def schedule_repairs(selection, outcomes, revision, protected):
    """Pause only optional refinements with two equivalent failures on unchanged evidence."""
    entries = dict(selection.entries)
    paused = {}
    for target, entry in selection.entries.items():
        if not entry.editable or not entry.is_verified(selection.min_coverage):
            continue
        history = [o for o in outcomes if o["target_id"] == target][-2:]
        if not history:
            continue
        reason = failure_kind(history[-1])
        if history[-1].get("repeated_failure"):
            history = history[-1:]
        elif len(history) < 2:
            continue
        if not reason or failure_kind(history[0]) != reason:
            continue
        if any(
            (r.get("feedback") or {}).get("parent") != revision
            or r.get("evidence_key") != evidence_key(entry)
            for r in history
        ):
            continue
        if (
            reason.startswith("visibility:")
            and entry.capture_attempts < selection.max_capture_attempts
            and entry.failed_repairs < selection.max_failed_repairs
        ):
            return (
                selection,
                paused,
                OptimizationAction(
                    kind="capture_more_views",
                    target_id=target,
                    target_kind=entry.target_kind,
                    priority_score=entry.priority_score(selection.min_coverage),
                    reason="inspect obstruction before another edit",
                ),
            )
        if target not in protected:
            paused[target] = reason
            del entries[target]
    return selection.model_copy(update={"entries": entries}), paused, None


def candidate_key(current, changed):
    """One edit transaction has a fixed parent and a fixed set of validation views."""
    return digest(canonical({path: current.get(path) for path in changed}))
