"""Stage a region edit against a verified and accepted native blockout."""

from .adapters.codex import CodexAgent, invoke_with_transient_retry
from .contracts import Strict
from .regions import check_region_scope, issue_task
from .scene_adapter import ThreeSceneAdapter
from .scene_records import (
    BlockoutReview,
    Finding,
    SceneCandidate,
    ScenePlan,
    SceneValidationReport,
    artifact,
    handoff,
    verify_artifact,
    verify_handoffs,
)
from .workspace import (
    Failure,
    canonical,
    contained,
    copy_source,
    digest,
    lock,
    materialize_internal_symlinks,
    read,
    snapshot,
    verified,
    write,
)


class RegionalEdit(Strict):
    summary: str
    scope_proposals: list[str]


def visual_inputs(parent, revision, review=None, *, region=None):
    """Use real scene views first. Only admitted concepts can suggest appearance."""
    inputs = []
    album = parent / "blockout-evidence.json"
    if album.exists():
        entries = read(album).get(revision, {}).get("rgb", [])
        for ref in entries[:4]:
            verify_artifact(parent, ref)
            inputs.append({"role": "current authored view", "image": ref})
    elif review:
        for finding in review.findings:
            for ref in finding.evidence:
                if ref.path.lower().endswith(".png") and len(inputs) < 4:
                    inputs.append({"role": "observed evidence", "image": ref.model_dump()})
    checkpoint = parent / "checkpoints/prebuild-layout.json"
    if checkpoint.is_file():
        refs = read(checkpoint)
        for ref in refs:
            if ref["path"] != "layout-proposals/admission.json":
                continue
            admitted = set()
            for entry in read(verify_artifact(parent, ref))["decisions"]:
                image = entry["image"]
                if not entry["admit"] or image not in refs:
                    continue
                if region and entry.get("targets") and region not in entry["targets"]:
                    continue
                path = verify_artifact(parent, image)
                modality = path.parent.name
                if modality in ("image", "video") and modality not in admitted:
                    inputs.append({"role": f"{modality} concept only", "cue": entry["cue"], "image": image})
                    admitted.add(modality)
    return inputs


def edit_region(parent, workspace, log, cfg, plan, task, registry, inputs, reset_workspace=None, **context):
    protected = {p for r in plan.regions for p in r.shared_resources}
    protected.update(p for r in plan.regions if r.id not in task.target_regions for p in r.editable_paths)
    permissions = {r.id: [p for p in r.editable_paths if p not in protected]
                   for r in plan.regions if r.id in task.target_regions}
    if "permitted_files" in context:
        permissions = {rid:[p for p in paths if p in context["permitted_files"]]
                       for rid,paths in permissions.items()}
    images = [verify_artifact(parent, entry["image"]) for entry in inputs]
    zones = {r.zone for r in plan.regions if r.id in task.target_regions}
    rows = registry["registry"]
    if len(rows) > 80:
        # A large scene can contain thousands of named submeshes. Keep full hashes
        # for validation and give the editor the target hierarchy in breadth order.
        roots = {r["object_id"] for r in rows if not r.get("parent_id")}
        ranked = sorted((r for r in rows if r["zone_id"] in zones),
                        key=lambda r: (r.get("parent_id") not in roots | {None}, -r.get("triangles", 0)))
        rows = [{k: row[k] for k in ("object_id", "zone_id", "parent_id", "node_name",
                                     "world_aabb_m", "edit_paths") if k in row} for row in ranked[:80]]
    payload = {"task": task.model_dump(), "permissions": permissions,
               "source_registry": rows, "registry_total": len(registry["registry"]),
               "plan": plan.model_dump(), **context}
    if images:
        payload["visual_inputs"] = inputs
        payload["image_guidance"] = (
            "Images are in the listed order. Use current evidence for location and scale. "
            "Use admitted concepts for visual cues only. Never infer movement from a single frame."
        )
    answer = invoke_with_transient_retry(
        CodexAgent(cfg, True),
        "scene_region", workspace, log, payload, images=images,
        reset_workspace=reset_workspace,
        schema=RegionalEdit.model_json_schema(), edit=True)
    materialize_internal_symlinks(workspace)
    return RegionalEdit.model_validate(answer)


def refine_region(run, parent, review_path, targets, cfg, *, live=False, resume=False, trial_criterion=None):
    if not live:
        raise Failure("live_required", "regional generation requires --live")
    with lock(run / ".region.lock"):
        return _stage(run, parent, review_path, targets, cfg, resume, trial_criterion)


def reviewed_source(parent, revision):
    source = read(parent / "head.json")
    if revision == source["revision"]:
        return source
    albums_path = parent / "blockout-evidence.json"
    review_path = parent / "handoffs/04-blockout.json"
    if not albums_path.is_file() or not review_path.is_file():
        raise Failure("stale_revision", "review does not match a retained blockout")
    entry = read(review_path)
    if artifact(parent, albums_path).model_dump() not in entry["inputs"]:
        raise Failure("corrupt_artifact", "blockout evidence is not bound to the handoff")
    verify_handoffs(parent)
    album = read(albums_path).get(revision)
    if revision not in entry["record"]["retained_candidates"] or not album:
        raise Failure("stale_revision", "review does not match a retained blockout")
    source = read(verify_artifact(parent, album["snapshot"]))
    manifest_path = verify_artifact(parent, album["manifest"])
    manifest = read(manifest_path)
    registry = verify_artifact(parent, album["registry"])
    if (source["revision"] != revision or manifest["revision"] != revision
            or registry != (manifest_path.parent / manifest["registry_ref"]).resolve()):
        raise Failure("stale_revision", "blockout snapshot and capture must match")
    return {**source, "registry_ref": album["registry"]["path"]}


def _stage(run, parent, review_path, targets, cfg, resume, trial_criterion):
    review = BlockoutReview.model_validate(read(review_path))
    source = reviewed_source(parent, review.candidate_revision)
    base = verified(parent, source)
    plan = ScenePlan.model_validate(read(parent / "scene-plan.json"))
    for finding in review.findings:
        for item in finding.evidence:
            verify_artifact(parent, item)
    task = issue_task(
        plan,
        review,
        targets,
        ["refine existing source and add geometry inside authorized region paths"],
        [
            "preserve neighboring registrations and shared resources",
            "rerun the whole-scene gates",
        ],
        trial_criterion=trial_criterion,
    )
    identity = {
        "parent": source,
        "task": task.model_dump(),
        "case": read(parent / "case.json"),
        "config": cfg,
    }
    if trial_criterion is not None:
        identity['local_trial'] = {
            'criterion': trial_criterion,
            'comparison_sha256': digest(canonical([task.plan_sha256, trial_criterion, sorted(targets)])),
        }
    inputs = visual_inputs(parent, source["revision"], review)
    if inputs:
        identity["visual_inputs"] = inputs
    request = run / "request.json"
    if request.exists() and (not resume or read(request) != identity):
        raise Failure(
            "stale_revision",
            "existing region run requires resume with the original inputs",
        )
    if not request.exists():
        if resume or any(p.name != ".region.lock" for p in run.iterdir()):
            raise Failure("run_exists", str(run))
        write(request, identity)
    write(run / "case.json", identity["case"])
    if (run / "result.json").exists():
        verify_handoffs(run)
        verified(run, read(run / "snapshot.json"))
        return SceneCandidate.model_validate(read(run / "result.json")).model_dump()
    handoff(run, "region-task", task, [artifact(run, request)])
    workspace = run / "workspace"
    if not workspace.exists():
        copy_source(base, workspace)
    registry = read(contained(parent, source["registry_ref"]))
    extra = {"local_trial": identity["local_trial"]} if trial_criterion else {}
    edit = edit_region(parent, workspace, run / "call", cfg, plan, task, registry, inputs, **extra)
    write(run / "edit-summary.json", edit.model_dump())
    adapter = ThreeSceneAdapter(cfg)
    gates = adapter.validate(workspace, run / "validation")
    revision = snapshot(run, workspace, source["case_id"], source["revision"])
    if len(gates) == 5 and all(result["status"] == "pass" for result in gates.values()):
        # Compare like capture modes so an orbit never masquerades as a camera edit.
        source_manifest = contained(parent, source["registry_ref"]).parent / "manifest.json"
        survey = source_manifest.is_file() and read(source_manifest).get("tool_versions", {}).get("capture_mode") == "authored_survey"
        if survey:
            adapter.capture(workspace, run / "capture", revision["revision"], survey=True)
        else:
            adapter.capture(workspace, run / "capture", revision["revision"])
        after = read(run / "capture/registry.json")
        revision["registry_ref"] = "capture/registry.json"
    else:
        # Source-level changes are still reported after a failed build.
        after = registry
    scope = check_region_scope(
        plan, task, source["revision"], base, workspace, registry, after
    )
    write(run / "scope.json", scope)
    gate_findings = [
        Finding(
            id=tool,
            status="pass" if result["status"] == "pass" else "fail",
            evidence=[artifact(run, run / "validation" / f"{tool}.json")],
            reason=result["status"],
        )
        for tool, result in gates.items()
    ]
    gate_findings.extend(
        Finding(
            id=item.id,
            status="unverified",
            evidence=[],
            reason="The regional edit requires a fresh whole-scene acceptance check.",
        )
        for item in plan.acceptance
    )
    report = SceneValidationReport(
        revision=revision["revision"],
        findings=gate_findings,
        tradeoffs=[],
        selection_reason=("Retain the isolated trial against the same unresolved criterion." if trial_criterion
                          else "Retain the isolated edit for independent comparison."),
    )
    write(run / "validation/report.json", report.model_dump())
    proposals = [item["path"] for item in scope["scope_proposals"]] + scope[
        "protected_changes"
    ]
    alive = len(gates) == 5 and all(
        result["status"] == "pass" for result in gates.values()
    )
    candidate = SceneCandidate(
        revision=revision["revision"],
        parent_revision=source["revision"],
        task_sha256=digest(canonical(task.model_dump())),
        scope_proposals=[*proposals, *edit.scope_proposals],
        status="staged" if alive and not proposals else "rejected",
    )
    write(run / "snapshot.json", revision)
    handoff(
        run,
        "region-candidate",
        candidate,
        [
            artifact(run, run / "snapshot.json"),
            artifact(run, run / "edit-summary.json"),
        ],
    )
    handoff(run, "region-validation", report, [artifact(run, run / "scope.json")])
    result = candidate.model_dump()
    write(run / "result.json", result)
    return result
