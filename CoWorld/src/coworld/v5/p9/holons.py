"""Recursive planning, shared leaf construction and bottom-up interface negotiation."""

from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from typing import Annotated

from pydantic import Field

from ...contracts import Strict
from ...workspace import Failure, canonical, digest
from ...world.ir import MAX_DEPTH, WorldIR
from ...world.massing import ir_conflicts
from ...world.recursive_plan import Subdivision, apply_subdivision
from ..p4_views import compact

Offset = Annotated[list[float], Field(min_length=3, max_length=3)]


class Module(Strict):
    source: str = Field(min_length=1)
    interfaces: str = Field(min_length=1)


class Placement(Strict):
    translations: dict[str, Offset] = Field(default_factory=dict)
    interfaces: str = Field(min_length=1)
    issues: list[str] = Field(default_factory=list)


def verify(ir, plan):
    ir.validate_tree(plan)
    if any(c.hard and c.method == "temporal" for c in plan.acceptance) and not (
        ir.motion_graph or any(len(t["points"]) > 1 for t in ir.camera_graph)
    ):
        raise Failure(
            "missing_temporal", "temporal acceptance requires motion or camera path"
        )
    conflicts = ir_conflicts(ir, plan, cameras=ir.camera_graph)
    if conflicts:
        raise Failure("invalid_ir", str(conflicts[:16]))


def translate(ir, offsets):
    """Move complete subtrees in world space, including absolute occupancy and motion."""
    by_id = {n.id: n for n in ir.nodes}
    if set(offsets) - by_id.keys():
        raise Failure("invalid_ir", "unknown translation target")
    delta = {}
    for node in sorted(ir.nodes, key=lambda n: n.depth):
        d = offsets.get(node.id, delta.get(node.parent))
        if d is None:
            continue
        if node.parent in delta and node.id in offsets:
            raise Failure("invalid_ir", "ambiguous parent and child offsets")
        if not node.editable:
            raise Failure("invalid_ir", f"locked node {node.id}")
        delta[node.id] = d
        for item in [node, *node.volumes]:
            item.base = [x + y for x, y in zip(item.base, d, strict=True)]
    for track in ir.motion_graph:
        if track["node_id"] in delta:
            track["points"] = [
                [x + y for x, y in zip(point, delta[track["node_id"]], strict=True)]
                for point in track["points"]
            ]


def _serial_active(run):
    import time
    from ...workspace import read

    sf = run / "p9/serial.json"
    if not sf.exists():
        return False
    try:
        until = read(sf).get("until")
        expiry = float(until) if until is not None else (sf.stat().st_mtime + 600.0)
        return time.time() < expiry
    except Exception:
        return time.time() < (sf.stat().st_mtime + 600.0)


def wave(run, jobs, worker):
    """Only submit jobs in the current dependency frontier. Merge in stable order."""
    from ..live_drivers import _llm_concurrency

    keys = sorted(jobs)
    slots = 1 if _serial_active(run) else _llm_concurrency()
    if len(keys) <= 1 or slots == 1:
        return {k: worker(k) for k in keys}
    with ThreadPoolExecutor(max_workers=min(slots, len(keys))) as pool:
        tasks = {k: pool.submit(copy_context().run, worker, k) for k in keys}
        return {k: f.result() for k, f in tasks.items()}


def group_context(ir, group, children):
    ids = {group, *children}
    return {
        "parent": group,
        "children": children,
        "scene": compact(ir),
        "contracts": [
            r.model_dump()
            for r in ir.spatial_relations
            if r.subject in ids or r.target in ids
        ],
        "members": [n.model_dump() for n in ir.nodes if n.id in ids],
    }


def plan_groups(run, ir, plan, ask):
    ir.validate_tree(plan, allow_pending_groups=True)
    while pending := {n.id: n for n in ir.nodes if n.needs_subdivision}:
        if any(n.depth >= MAX_DEPTH for n in pending.values()):
            raise Failure("invalid_subdivision", "pending group at depth limit")

        def expand(k, ir=ir):
            ctx = group_context(ir, k, [])
            ctx.update(
                regions=[r.model_dump() for r in plan.regions],
                max_depth=MAX_DEPTH,
                known_prototypes=list(ir.prototype_map()),
            )

            def validate(response):
                apply_subdivision(ir, plan, k, response, cameras=ir.camera_graph)
                return response

            return ask("p9_group", ctx, Subdivision, check=validate)

        for k, draft in wave(run, pending, expand).items():
            # Recheck against already merged siblings, even after parallel validation.
            try:
                ir = apply_subdivision(ir, plan, k, draft, cameras=ir.camera_graph)
            except (Failure, ValueError):
                ir = apply_subdivision(
                    ir, plan, k, expand(k, ir), cameras=ir.camera_graph
                )
    for obj in [*ir.prototypes, *ir.nodes]:
        if obj.authoring_mode == "parametric":
            obj.authoring_mode = "hero_code"
    for proto in ir.prototypes:
        if proto.id in ("parametric_kit", "p6_kit"):
            raise Failure("invalid_ir", "reserved asset module")
        proto.source_ref = proto.source_sha256 = None
    ir = WorldIR.model_validate(ir.model_dump())
    verify(ir, plan)
    return ir


def author(run, ir, ask):
    ir = ir.model_copy(deep=True)

    def build(pid):
        nodes = [n.id for n in ir.nodes if n.prototype_id == pid]
        ctx = group_context(ir, pid, nodes)
        ctx.update(
            prototype=ir.prototype_map()[pid].model_dump(),
            materials=ir.materials,
            environment=ir.environment,
        )

        def validate(module):
            try:
                compile(module.source, pid, "exec")
            except (ValueError, SyntaxError) as exc:
                raise ValueError(f"{pid}: {exc}") from exc
            return module

        return ask("p9_leaf", ctx, Module, check=validate)

    modules = wave(run, ir.prototype_map(), build)
    return {pid: module.model_dump() for pid, module in modules.items()}


def construct(run, ir, plan, ask, modules, sources, measure, *, verify_build=None):
    ir = ir.model_copy(deep=True)
    reports = {
        n.id: {
            "interfaces": modules[n.prototype_id]["interfaces"],
            "revision": digest(canonical([n.model_dump(), sources[n.prototype_id]])),
        }
        for n in ir.nodes
        if n.prototype_id
    }
    tree = {r.id: [] for r in plan.regions}
    for n in ir.nodes:
        tree.setdefault(n.parent, []).append(n.id)
    if set(tree) & reports.keys():
        raise Failure("invalid_ir", "ambiguous region and leaf identifiers")
    tree["@scene"] = [r.id for r in plan.regions]
    todo = set(tree)
    while todo:
        ready = [k for k in todo if all(c in reports for c in tree[k])]
        if not ready:
            raise Failure("invalid_ir", "blocked group dependencies")
        # Each frontier reads one immutable full-context Blender build. A single writer
        # merges proposed offsets, then reopens and verifies the new revision as a unit.
        observed, pictures = measure(ir)

        def assemble(k, observed=observed, pictures=pictures, snapshot=ir):
            ctx = group_context(snapshot, k, tree[k])
            ctx.update(measured=observed)
            ctx.update(
                child_results={c: reports[c] for c in tree[k]},
                regions=[r.model_dump() for r in plan.regions],
            )
            allowed = (
                tree[k]
                if k != "@scene"
                else [n.id for n in snapshot.nodes if n.depth == 1]
            )
            ctx.update(movable=allowed)

            def validate(response):
                if set(response.translations) - set(allowed):
                    raise ValueError("motion outside direct child interfaces")
                trial = snapshot.model_copy(deep=True)
                translate(trial, response.translations)
                verify(trial, plan)
                return response

            return ask("p9_assemble", ctx, Placement, pictures, check=validate)

        before = ir
        answers = wave(run, ready, assemble)
        for k, pose in answers.items():
            trial = ir.model_copy(deep=True)
            translate(trial, pose.translations)
            try:
                verify(trial, plan)
            except Failure:
                pose = assemble(k, *measure(ir), snapshot=ir)
                trial = ir.model_copy(deep=True)
                translate(trial, pose.translations)
                verify(trial, plan)
            ir = trial
            reports[k] = dict(
                pose.model_dump(),
                input_revision=observed["revision"],
                revision=digest(
                    canonical(
                        [pose.model_dump(), [reports[c]["revision"] for c in tree[k]]]
                    )
                ),
            )
            todo.remove(k)
        if before != ir:
            try:
                (verify_build or measure)(ir)
            except Failure as exc:
                if exc.code not in (
                    "geometry_failed",
                    "blender_failed",
                    "invalid_capture",
                ):
                    raise
                ir = before
                for k in ready:
                    reports[k] = {
                        "interfaces": "Previous verified placement retained",
                        "issues": [str(exc)[:1200]],
                        "revision": observed["revision"],
                    }
    return {"ir": ir.model_dump(), "interfaces": reports, "children": tree}


def owners(ir, targets, moved, *, global_change=False):
    """Smallest common parent with all affected instances, including shared assets."""
    by_id = {n.id: n for n in ir.nodes}
    groups = set()
    chains = []
    for n in ir.nodes:
        if n.prototype_id not in targets and n.id not in moved:
            continue
        path = []
        key = n.parent
        while key in by_id:
            path.append(key)
            key = by_id[key].parent
        path.extend([key, "@scene"])
        groups.update(path)
        chains.append(path)
    owner = "@scene"
    if chains and not global_change:
        owner = next(k for k in chains[0] if all(k in c for c in chains))
    return {"owner": owner, "review_groups": sorted(groups or {"@scene"})}
