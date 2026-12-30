"""P9 autonomous production between intent/WM0 and isolated native delivery."""

from typing import Literal

from pydantic import Field

from ...backends import CameraSpec
from ...contracts import Strict
from ...scene_records import ScenePlan
from ...workspace import Failure, canonical, digest, filehash, read, write
from ...world.ir import WorldIR
from ...world.style import StyleBible
from .. import requirements
from ..p4_views import compact, regression
from ..wm0_ideation import wm0_shot_entries
from .holons import author, construct, owners, plan_groups
from .media import reference
from .versions import Edit, Versions, apply


class Concepts(Strict):
    direction: str = Field(min_length=1)
    adopt: dict[str, str]
    exclusions: list[str]


class Gap(Strict):
    owner: str
    evidence: str
    correction: str
    verification: str


class GapPlan(Strict):
    priorities: list[Gap]
    ignored_reference_changes: list[str]


class Action(Strict):
    action: Literal["inspect", "qwen", "solar", "edit", "review", "revert", "complete"]
    goal: str = Field(min_length=1)
    targets: list[str] = Field(default_factory=list)
    cameras: list[CameraSpec] = Field(default_factory=list, max_length=6)
    revision: str | None = None
    render_review: bool = True
    memory: str = Field(min_length=1)
    unresolved: list[str]


class Review(Strict):
    decision: Literal["KEEP", "REVISE", "REVERT", "ESCALATE", "EXPLORE", "COMPLETE"]
    evidence: str = Field(min_length=1)
    next_step: str
    unresolved: list[str]


class Tour(Strict):
    cameras: list[CameraSpec] = Field(min_length=1, max_length=6)
    rationale: str


class Signoff(Strict):
    complete: bool
    evidence: str
    unresolved: list[str]


def poses(cameras):
    if len({c.name for c in cameras}) != len(cameras) or any(
        c.track is not None or c.position == c.target for c in cameras
    ):
        raise ValueError("use unique names and distinct world-space points, omit track")
    return cameras


def describe(cap, *, revision=None, tier=None):
    info = {
        "cameras": [c.model_dump() for c in cap.cameras],
        "pixels": {k: v["per_view"] for k, v in cap.coverage.items()},
    }
    if revision is not None:
        info["capture_revision"] = revision
    if tier is not None:
        info["capture_tier"] = tier
    return info


def images(cap):
    return [cap.rgb_paths[c.name] for c in cap.cameras]


def refs(record):
    solar = record.get("solar")
    return [record["image"], *(solar["receipt"]["keyframe_paths"] if solar else [])]


def produce(
    run,
    prompt,
    brief,
    cfg,
    drivers,
    backend,
    daemon,
    video_adapter,
    receipt,
    state,
    finish,
    ledger,
    intent,
    wm0,
    inventory_for,
):
    from ..pipeline import _resolve_lookdev

    root = run / "p9"
    entries = wm0_shot_entries(wm0)
    if not entries or not drivers.observation_fn:
        raise Failure("missing_driver", "P9 requires WM0 and a vision driver")

    def progress(phase, **kw):
        write(
            root / "progress.json",
            {"phase": phase, "max_actions": cfg.p9_actions, **kw},
        )

    def advance(stage, next_stage):
        if state.current_stage == stage:
            finish(next_stage)

    def select():
        context = {
            "brief": brief,
            "intent": intent,
            "anchor": wm0.get("shared_style_anchor"),
            "shots": [{k: v for k, v in e.items() if k != "path"} for e in entries],
        }

        def validate(result):
            if set(result.adopt) - {e["shot_id"] for e in entries}:
                raise ValueError("unknown concept shot ID")
            return result

        return drivers.observation_fn(
            "p9_concepts",
            context,
            Concepts,
            [e["path"] for e in entries],
            check=validate,
        ).model_dump()

    art = receipt("p9-concepts", select)
    write(root / "concept-selection.json", art)
    selected_entries = [e for e in entries if e["shot_id"] in art["adopt"]]

    def ask(stage, ctx, schema, files=(), *, check=None, concepts=True):
        attachments = list(files)
        concepts_used = selected_entries[: max(0, 12 - len(files))] if concepts else []
        attachments.extend(e["path"] for e in concepts_used)
        data = dict(
            ctx,
            brief=brief,
            style=style.model_dump(),
            concept_selection=art,
            evidence_count=len(files),
            concepts=[
                {k: v for k, v in e.items() if k != "path"} for e in concepts_used
            ],
        )
        # Stable per-group checkpoints survive a failed sibling in a parallel frontier.
        if stage in ("p9_group", "p9_assemble", "p9_leaf"):
            key = digest(canonical([stage, data, [filehash(f) for f in attachments]]))
            artifact = root / "groups" / stage / (key + ".json")
            if artifact.is_file():
                old = read(artifact)
                if (
                    digest(canonical(old["result"])) != old["sha256"]
                    or old["input"] != key
                ):
                    raise Failure("stale_revision", f"changed group checkpoint {key}")
                result = schema.model_validate(old["result"])
                return check(result) if check else result
            result = drivers.observation_fn(
                stage, data, schema, attachments, check=check
            )
            dumped = result.model_dump()
            write(
                artifact,
                {"input": key, "result": dumped, "sha256": digest(canonical(dumped))},
            )
            return result
        return drivers.observation_fn(stage, data, schema, attachments, check=check)

    progress("planning")

    def initial(repair=None):
        ctx = dict(
            state.backend_choice,
            brief=brief,
            intent=intent,
            wm0_ideation=wm0,
            concept_selection=art,
            p9="Plan root regions, shared interfaces and dependent objects. Use pending groups for local decomposition.",
        )
        if repair:
            ctx["count_repair"] = repair
        return [v.model_dump() for v in drivers.plan_fn(prompt, ctx, run, ledger)]

    previous = None
    inventory = None
    for attempt in range(cfg.max_failed_repairs + 1):
        raw_plan, seed, raw_style = receipt(
            f"p9-root-{attempt}", lambda previous=previous: initial(previous)
        )
        plan, style = (
            ScenePlan.model_validate(raw_plan),
            StyleBible.model_validate(raw_style),
        )

        def expand(seed=seed, plan=plan, style=style):
            ir = WorldIR.model_validate(seed)
            ir.style_bible = style
            ir.environment.setdefault("lookdev", _resolve_lookdev(ir).model_dump())
            return plan_groups(run, ir, plan, ask).model_dump()

        ir = WorldIR.model_validate(receipt(f"p9-tree-{attempt}", expand))
        mapping = inventory_for(ir)
        gaps = requirements.plan_gaps(ir, mapping)
        if inventory and not requirements.preserves_contract(inventory, mapping):
            gaps.append({"kind": "weakened_count_contract"})
        if not gaps:
            break
        inventory = inventory or mapping
        previous = {
            "gaps": gaps,
            "previous_ir": ir.model_dump(),
            "previous_plan": raw_plan,
            "instruction": "Keep all original requirements. Correct missing identities and contacts.",
        }
        write(root / f"count-gaps-{attempt}.json", previous)
    else:
        raise Failure("invalid_ir", f"unresolved count contracts: {gaps[:4]}")
    advance("stage1_plan", "stage2_coarse")
    progress("leaf_generation")
    modules = receipt("p9-leaves", lambda: author(run, ir, ask))
    sources = {k: m["source"] for k, m in modules.items()}
    versions = Versions(run, backend, plan, receipt, cfg)

    def cached(name, stage, ctx, schema, files=(), check=None):
        def invoke():
            answer = ask(stage, ctx, schema, files, check=check)
            return answer.model_dump()

        return schema.model_validate(receipt(f"p9-{name}", invoke))

    def cached_or_invalid(name, stage, ctx, schema, files=(), check=None):
        def invoke():
            try:
                answer = ask(stage, ctx, schema, files, check=check)
                return answer.model_dump()
            except Failure as exc:
                if exc.code != "invalid_response":
                    raise
                return {"_invalid_response": str(exc)[:3000]}

        stored = receipt(f"p9-{name}", invoke)
        if isinstance(stored, dict) and "_invalid_response" in stored:
            raise Failure("invalid_response", stored["_invalid_response"])
        return schema.model_validate(stored)

    def patch(name, model, code, ctx, files, *, allowed_sources=None):
        allowed = sources if allowed_sources is None else allowed_sources

        def validate(edit):
            apply(model, allowed, edit, plan)
            return edit

        def invoke():
            try:
                answer = ask(
                    "p9_edit",
                    dict(ctx, world=model.model_dump(), current_sources=code),
                    Edit,
                    files,
                    check=validate,
                )
                return answer.model_dump()
            except Failure as exc:
                if exc.code != "invalid_response":
                    raise
                return {"_invalid_response": str(exc)[:3000]}

        stored = receipt(f"p9-{name}", invoke)
        if isinstance(stored, dict) and "_invalid_response" in stored:
            raise Failure("invalid_response", stored["_invalid_response"])
        return Edit.model_validate(stored)

    for i in range(cfg.max_failed_repairs + 1):
        progress("coarse_geometry", attempt=i)
        try:
            current = versions.build(ir, sources)
            break
        except Failure as exc:
            if (
                exc.code not in ("geometry_failed", "blender_failed", "missing_source")
                or i == cfg.max_failed_repairs
            ):
                raise
            error = str(exc)
            affected = {n.prototype_id for n in ir.nodes if n.id in error}
            subset = {k: v for k, v in sources.items() if k in affected or k in error}
            edit = patch(
                f"coarse-{i}",
                ir,
                subset or sources,
                {"goal": "Repair hard geometry or build failure", "failure": error},
                [],
            )
            ir, sources = apply(ir, sources, edit, plan)
    progress("bottom_up_assembly")

    def measure(scene):
        # Bottom-up assembly negotiates geometric placement/interfaces only; skip Cycles renders.
        rev = versions.build(scene, sources)
        return dict(versions.measurements[rev]), []

    draft = receipt(
        "p9-assembly",
        lambda: construct(
            run,
            ir,
            plan,
            ask,
            modules,
            sources,
            measure,
            verify_build=lambda scene: versions.build(scene, sources),
        ),
    )
    write(
        root / "holarchy.json",
        {"children": draft["children"], "results": draft["interfaces"]},
    )
    ir = WorldIR.model_validate(draft["ir"])
    current = versions.build(ir, sources)
    advance("stage2_coarse", "stage3_anchor")
    progress("anchor", revision=current)
    cap = versions.capture(current, regression(ir)[:8], tier="full")
    cap_revision, cap_tier = current, "full"
    record = reference(
        root,
        "global",
        versions,
        current,
        cap,
        ask,
        daemon,
        video_adapter,
        drivers,
        brief["prompt"],
        cfg.arm == "E3",
    )
    records = [record]
    state.anchor_result = {
        "admitted": True,
        "path": record["image"],
        "sha256": filehash(record["image"]),
        "generation_metrics": {"rejected_attempts": len(record["choices"]) - 1},
    }
    progress("visual_gaps", revision=current)

    def validate_gaps(response):
        if any(g.owner not in draft["children"] for g in response.priorities):
            raise ValueError("gap owner must be a group ID or @scene")
        return response

    def spaced(paths):
        if len(paths) <= 3:
            return paths
        return [paths[0], paths[len(paths) // 2], paths[-1]]

    structure = spaced(record["frames"]) if "solar" in record else []
    generated = spaced(refs(record)[1:])
    gaps = cached(
        "gaps",
        "p9_gaps",
        dict(
            revision=current,
            scene=compact(ir),
            holons=draft["children"],
            overview_count=min(4, len(cap.cameras)),
            structure_count=len(structure),
            solar_count=len(generated),
            geometry=versions.measurements[current],
            **describe(cap),
        ),
        GapPlan,
        images(cap)[:4] + structure + [record["image"]] + generated,
        validate_gaps,
    )
    write(root / "gap-plan.json", gaps.model_dump())
    advance("stage3_anchor", "stage4_hero")
    history, committed, outcomes = [], [current], []
    pending = None
    pending_meta: dict = {}
    memory = {
        "initial_gap_plan": gaps.model_dump(),
        "interfaces": draft["interfaces"]["@scene"],
        "unresolved": [
            issue
            for group in draft["interfaces"].values()
            for issue in group.get("issues", [])
        ],
    }
    stop = "action_limit"
    recoverable_errors = (
        "geometry_failed",
        "blender_failed",
        "invalid_capture",
        "missing_source",
        "invalid_response",
    )

    def persist():
        state.refinement_outcomes = outcomes.copy()
        write(
            root / "scene-memory.json",
            dict(
                memory,
                committed=committed,
                current=current,
                pending=pending,
                images_revision=cap_revision,
                images_tier=cap_tier,
                references=[r["name"] for r in records],
            ),
        )
        write(root / "action-history.json", history)
        write(
            root / "decisions.json",
            [e for e in history if e["action"] in ("edit", "review", "revert", "complete")],
        )
        write(root / "unresolved-issues.json", memory["unresolved"])

    def roam(index):
        scene = versions.revisions[current][0]
        overview = versions.capture(current, regression(scene)[:6], tier="full")
        context = dict(
            revision=current,
            scene=compact(scene),
            memory=memory,
            counts=mapping.model_dump(),
            **describe(overview, revision=current, tier="full"),
        )

        def validate(request):
            poses(request.cameras)
            return request

        request = cached(
            f"tour-{index}", "p9_tour", context, Tour, images(overview), validate
        )
        extra = versions.capture(current, request.cameras, custom=True, tier="full")
        report = cached(
            f"signoff-{index}",
            "p9_signoff",
            dict(
                context,
                requested=request.model_dump(),
                extra=describe(extra, revision=current, tier="full") if extra else None,
            ),
            Signoff,
            images(overview) + (images(extra) if extra else []),
        )
        data = dict(
            revision=current,
            custom_views=len(extra.cameras) if extra else 0,
            **report.model_dump(),
        )
        write(root / "final-roam.json", data)
        return data

    def visual_review(index, action, candidate, revised, ownership, rationale):
        nonlocal current, pending, pending_meta, cap, cap_revision, cap_tier
        before_ir = versions.revisions[current][0]
        before = (
            versions.capture(current, action.cameras, custom=True, tier="full")
            if action.cameras
            else None
        )
        before = before or versions.capture(current, regression(before_ir)[:4], tier="full")
        # Camera-path changes are evaluated with both fixed poses and the new trajectory.
        if before_ir.camera_graph != revised.camera_graph:
            before = versions.capture(current, regression(before_ir)[:4], tier="full")
        after = versions.capture(
            candidate, [c.model_copy(deep=True) for c in before.cameras], tier="full"
        )
        track_evidence = []
        if before_ir.camera_graph != revised.camera_graph:
            tracks = [c for c in regression(revised) if c.track is not None]
            if tracks:
                track_evidence = images(versions.capture(candidate, tracks[:3], tier="full"))
        review = cached_or_invalid(
            f"review-{index}",
            "p9_review",
            {
                "goal": action.goal,
                "before": describe(before, revision=current, tier="full"),
                "after": describe(after, revision=candidate, tier="full"),
                "ownership": ownership,
                "extra_trajectory_images_after_pairs": len(track_evidence),
                "geometry": versions.measurements[candidate],
                "candidate": candidate,
                "accepted": current,
                "rationale": rationale,
                "memory": memory,
                "reference_revision": record["revision"],
            },
            Review,
            (
                images(before)
                + images(after)
                + track_evidence
                + refs(record)[:2]
            )[:12],
        )
        keep = review.decision in ("KEEP", "COMPLETE")
        next_pending = candidate if review.decision in ("REVISE", "EXPLORE") else None
        if keep:
            current = candidate
            committed.append(current)
            pending = None
            pending_meta = {}
            cap, cap_revision, cap_tier = after, current, "full"
        elif next_pending is not None:
            pending = next_pending
            cap, cap_revision, cap_tier = after, pending, "full"
        else:
            pending = None
            pending_meta = {}
            cap, cap_revision, cap_tier = before, current, "full"
        return review, keep, review.decision == "COMPLETE"

    for index in range(cfg.p9_actions):
        if index:
            advance("stage4_hero", "stage5_region")
        progress("agent", action=index + 1, revision=current, pending=pending)
        base = pending or current
        ir, sources, _ = versions.revisions[base]
        images_stale = cap_revision != base
        context = dict(
            revision=base,
            accepted=current,
            pending=pending,
            committed=committed,
            memory=memory,
            scene=compact(ir),
            environment=ir.environment,
            history=history[-5:],
            remaining_actions=cfg.p9_actions - index,
            geometry_passed=True,
            geometry=versions.measurements[base],
            images_revision=cap_revision,
            images_tier=cap_tier,
            images_stale=images_stale,
            **(
                {
                    "images_warning": (
                        f"Attached Blender renders show revision {cap_revision}, NOT current "
                        f"provisional draft {base}. Geometry measurements reflect {base}. "
                        f"Run inspect, review, or edit(render_review=true) to render {base}."
                    )
                }
                if images_stale
                else {}
            ),
            reference_revision=record["revision"],
            reference_count=len(refs(record)),
            allowed_video=cfg.arm == "E3",
            requirements=mapping.model_dump(),
            holons=draft["children"],
            **describe(cap, revision=cap_revision, tier=cap_tier),
        )

        def validate(action, sources=sources, pending=pending):
            poses(action.cameras)
            if action.action == "inspect" and not action.cameras:
                raise ValueError("inspect needs camera poses")
            if action.action == "solar" and cfg.arm != "E3":
                raise ValueError("no video in Q3")
            if action.action == "revert" and action.revision not in committed:
                raise ValueError("choose a committed revision")
            if action.action == "edit" and set(action.targets) - sources.keys():
                raise ValueError("targets must be prototype IDs")
            if action.action == "review" and not pending:
                raise ValueError("review requires a provisional pending revision")
            if pending and action.action == "complete":
                raise ValueError("resolve pending draft first by review, edit or revert")
            return action

        evidence = images(cap)[:7] + refs(record)[:5]
        action = cached(
            f"action-{index}", "p9_action", context, Action, evidence, validate
        )
        memory.update(summary=action.memory, unresolved=action.unresolved)
        event = dict(index=index, base=base, **action.model_dump())
        complete = action.action == "complete"
        if action.action == "revert":
            current, pending, pending_meta = action.revision, None, {}
            cap = versions.capture(
                current, regression(versions.revisions[current][0])[:8], tier="full"
            )
            cap_revision, cap_tier = current, "full"
        elif action.action in ("qwen", "solar"):
            if action.cameras:
                selected_views = versions.capture(base, action.cameras, custom=True, tier="full")
                if selected_views is None:
                    event["failure"] = memory["feedback"] = (
                        "No requested reference camera cleared precheck"
                    )
                else:
                    cap, cap_revision, cap_tier = selected_views, base, "full"
            elif cap_revision != base:
                # Never feed renders from an older revision into Qwen/Solar for a newer draft.
                cap = versions.capture(base, regression(ir)[:4], tier="full")
                cap_revision, cap_tier = base, "full"
            elif cap_tier != "full":
                # Upgrade draft-tier inspected pose to full reference resolution on the same revision.
                cap = versions.capture(base, [cap.cameras[0].model_copy(deep=True)], tier="full")
                cap_revision, cap_tier = base, "full"
            if "failure" not in event:
                record = reference(
                    root,
                    f"local-{index}",
                    versions,
                    base,
                    cap,
                    ask,
                    daemon,
                    video_adapter,
                    drivers,
                    action.goal,
                    action.action == "solar",
                )
                records.append(record)
                event["reference"] = record["name"]
        elif action.action == "inspect":
            extra = versions.capture(base, action.cameras, custom=True, tier="draft")
            event["returned"] = [c.name for c in extra.cameras] if extra else []
            if extra is not None:
                cap, cap_revision, cap_tier = extra, base, "draft"
        elif action.action == "review":
            outcome = {
                "stage": "p9",
                "target_id": ",".join(pending_meta.get("targets") or action.targets) or "scene",
                "guidance_tier": "Video" if "solar" in record else "Appearance Only",
                "accepted": False,
                "reverted": False,
                "reference": record["name"],
                "revision": pending,
            }
            terminal_key = f"p9-terminal-{index}"
            if terminal_key in state.checkpoints:
                term = receipt(terminal_key, lambda: None)
                event["failure"] = memory["feedback"] = term["detail"]
                event["candidate"] = term.get("candidate", pending)
                outcome.update(
                    status="reverted_invalid_response"
                    if term["code"] == "invalid_response"
                    else "reverted_gate",
                    gate_errors=[event["failure"]],
                )
            else:
                ownership = pending_meta.get("ownership") or {
                    "owner": "@scene",
                    "groups": [],
                    "global": False,
                }
                rationale = " | ".join(pending_meta.get("rationales") or [action.goal])
                candidate = pending
                try:
                    review, keep, complete = visual_review(
                        index, action, candidate, ir, ownership, rationale
                    )
                    event.update(
                        ownership,
                        review=review.model_dump(),
                        candidate=candidate,
                    )
                    memory.update(unresolved=review.unresolved, feedback=review.next_step)
                    outcome.update(
                        accepted=keep,
                        reverted=not keep and not pending,
                        status=review.decision.lower(),
                        revision=candidate,
                        decision_reasons=[review.evidence],
                    )
                except Failure as exc:
                    if exc.code not in recoverable_errors:
                        raise
                    detail = str(exc)[:3000]
                    term_payload = {
                        "code": exc.code,
                        "detail": detail,
                        "ownership": ownership,
                        "candidate": candidate,
                    }
                    receipt(terminal_key, lambda payload=term_payload: payload)
                    event["failure"] = memory["feedback"] = detail
                    event["candidate"] = candidate
                    outcome.update(
                        status="reverted_invalid_response"
                        if exc.code == "invalid_response"
                        else "reverted_gate",
                        gate_errors=[detail],
                    )
            outcomes.append(outcome)
        elif action.action == "edit":
            outcome = {
                "stage": "p9",
                "target_id": ",".join(action.targets) or "scene",
                "guidance_tier": "Video" if "solar" in record else "Appearance Only",
                "accepted": False,
                "reverted": True,
                "reference": record["name"],
            }
            terminal_key = f"p9-terminal-{index}"
            if terminal_key in state.checkpoints:
                term = receipt(terminal_key, lambda: None)
                if term.get("ownership"):
                    event.update(term["ownership"])
                if term.get("candidate"):
                    event["candidate"] = term["candidate"]
                    outcome["revision"] = term["candidate"]
                event["failure"] = memory["feedback"] = term["detail"]
                outcome.update(
                    status="reverted_invalid_response"
                    if term["code"] == "invalid_response"
                    else "reverted_gate",
                    gate_errors=[event["failure"]],
                )
            else:
                subset = {k: sources[k] for k in action.targets}
                step_ownership = None
                step_candidate = None
                try:
                    edit = patch(
                        f"patch-{index}",
                        ir,
                        subset,
                        dict(context, goal=action.goal),
                        evidence,
                        allowed_sources=subset,
                    )
                    revised, code = apply(ir, sources, edit, plan)
                    ownership = owners(
                        ir,
                        edit.sources,
                        edit.translations,
                        global_change=any(
                            x is not None
                            for x in (
                                edit.lookdev,
                                edit.camera_graph,
                                edit.motion_graph,
                                edit.materials,
                                edit.outdoor_horizon,
                            )
                        ),
                    )
                    step_ownership = ownership
                    event.update(ownership)
                    candidate = versions.build(revised, code)
                    step_candidate = candidate
                    skip_render = (
                        not action.render_review
                        and edit.lookdev is None
                        and edit.materials is None
                    )
                    if skip_render:
                        pending = candidate
                        prev_targets = list(pending_meta.get("targets") or [])
                        prev_rationales = list(pending_meta.get("rationales") or [])
                        pending_meta = {
                            "ownership": ownership,
                            "targets": sorted(set(prev_targets) | set(action.targets)),
                            "rationales": [*prev_rationales, edit.rationale][-6:],
                        }
                        event.update(candidate=candidate, skipped_render=True)
                        memory["feedback"] = (
                            f"Geometry edit passed BVH/gate checks and is staged as provisional "
                            f"revision {candidate} without rendering (attached renders remain from "
                            f"{cap_revision}). Continue geometry edits or call review / inspect / "
                            f"edit(render_review=true) to verify visually and commit."
                        )
                        outcome.update(
                            accepted=False,
                            reverted=False,
                            status="staged_geometry",
                            revision=candidate,
                            decision_reasons=["geometry_verified_render_deferred"],
                        )
                    else:
                        review, keep, complete = visual_review(
                            index, action, candidate, revised, ownership, edit.rationale
                        )
                        event.update(review=review.model_dump(), candidate=candidate)
                        memory.update(unresolved=review.unresolved, feedback=review.next_step)
                        if pending == candidate:
                            prev_targets = list(pending_meta.get("targets") or [])
                            prev_rationales = list(pending_meta.get("rationales") or [])
                            pending_meta = {
                                "ownership": ownership,
                                "targets": sorted(set(prev_targets) | set(action.targets)),
                                "rationales": [*prev_rationales, edit.rationale][-6:],
                            }
                        outcome.update(
                            accepted=keep,
                            reverted=not keep and not pending,
                            status=review.decision.lower(),
                            revision=candidate,
                            decision_reasons=[review.evidence],
                        )
                except Failure as exc:
                    if exc.code not in recoverable_errors:
                        raise
                    detail = str(exc)[:3000]
                    term_payload = {
                        "code": exc.code,
                        "detail": detail,
                        "ownership": step_ownership,
                        "candidate": step_candidate,
                    }
                    receipt(terminal_key, lambda payload=term_payload: payload)
                    event["failure"] = memory["feedback"] = detail
                    if step_candidate:
                        event["candidate"] = step_candidate
                        outcome["revision"] = step_candidate
                    outcome.update(
                        status="reverted_invalid_response"
                        if exc.code == "invalid_response"
                        else "reverted_gate",
                        gate_errors=[detail],
                    )
            outcomes.append(outcome)
        if complete or index == cfg.p9_actions - 1:
            advance("stage4_hero", "stage5_region")
            progress("roam", action=index + 1, revision=current)
            tour = roam(index)
            event["roam"] = tour
            memory.update(unresolved=tour["unresolved"], feedback=tour["evidence"])
            if complete and tour["complete"] and tour["custom_views"]:
                stop = "model_complete"
            elif not tour["custom_views"]:
                memory["unresolved"].append("No requested roam pose cleared precheck")
        event.update(selected=current, pending=pending)
        history.append(event)
        persist()
        if stop == "model_complete":
            break
    advance("stage5_region", "stage5_5_boundary")
    selected, _, ws = versions.revisions[current]
    for outcome in outcomes:
        outcome["selected_at_delivery"] = (
            outcome.get("revision") == current and outcome["accepted"]
        )
    persist()
    result = {
        "actions": len(history),
        "inspection_rounds_used": sum(
            e["action"] == "inspect" or "roam" in e for e in history
        ),
        "max_actions": cfg.p9_actions,
        "revision": current,
        "stop": stop,
        "unresolved": memory["unresolved"],
        "references": [
            {
                "name": r["name"],
                "revision": r["revision"],
                "image": r["image"],
                "qwen_attempts": len(r["choices"]),
                "solar": "solar" in r,
            }
            for r in records
        ],
    }
    state.stop_decision = {
        "should_stop": True,
        "accepted": stop == "model_complete",
        "reason": stop,
    }
    write(root / "summary.json", result)
    write(run / "optimization/stop-decision.json", state.stop_decision)
    progress("selected", **result)
    return selected, plan, ws, versions.capture(current, regression(selected)[:8])
