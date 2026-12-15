"""Close a prompt-to-scene run with evidence-driven trials and a verified delivery."""

import shutil
import tempfile
from decimal import Decimal
from pathlib import Path

from pydantic import Field

from .adapters.codex import CodexAgent
from .blockout_review import review_blockout
from .contracts import Strict
from .evaluate import native_unrounded_score, score_workspace
from .region_generation import refine_region, reviewed_source
from .scene_adapter import ThreeSceneAdapter
from .scene_records import DeliveryManifest, Finding, ScenePlan, SceneValidationReport, artifact, handoff, verify_artifact
from .temporal import canal_timing, scene_timing
from .workspace import (
    Failure,
    copy_source,
    describe,
    filehash,
    lock,
    materialize_internal_symlinks,
    read,
    snapshot,
    verified,
    write,
)


class TrialChoice(Strict):
    criterion: str | None
    regions: list[str] = Field(max_length=2)


def score_revision(run, workspace, revision, out, cfg, case):
    """Judge a faithful isolated copy, saving the original verdict before selection."""
    work = out / "workspace"
    if not work.exists():
        copy_source(workspace, work)
    if describe(work) != describe(workspace):
        raise Failure("stale_revision", "judge workspace differs from the owned scene")
    receipt = out / "score-ref.json"
    if receipt.exists():
        return read(verify_artifact(run, read(receipt)))
    if case["case_id"] == "scn_hard_canal_town" and (cfg.get("canal_evidence") == "canal-v2" or not cfg.get("general_timing")):
        timing = canal_timing(work, out / "timing", cfg)
    elif cfg.get("general_timing"):
        timing = scene_timing(work, out / "timing", cfg)
    else:
        timing = None
    scoring = {**cfg, "codex": cfg.get("independent_judge", cfg["codex"])}
    score_workspace(scoring, work, out / "rating", 0, revision, True, temporal=timing)
    ref = artifact(run, work / "judge/r00/score.json")
    write(receipt, ref.model_dump())
    verdict = read(verify_artifact(run, ref))
    if cfg.get("diagnostic_local_judge"):
        print("Scored", out, verdict.get("overall"), flush=True)
    return verdict


def acceptance_findings(plan, source, judgment, ref, reopened=False):
    mandatory = {text.strip(): f"must{i}" for i, text in enumerate(read(source / "spec.json")["constraints"].get("must_have", []), 1)}
    native = {entry["text"].strip(): entry["id"] for entry in read(source / "plan.json").get("acceptance", [])}
    flags = judgment["acceptance_results"]
    findings = []
    for item in plan.acceptance:
        key = mandatory.get(item.text.strip(), native.get(item.text.strip()))
        status = ("pass" if flags[key] else "fail") if key in flags else "unverified"
        evidence = [] if status == "unverified" else [ref]
        reason = "Independent native assessment of a matching requirement."
        if item.method == "native_reopen":
            status = "pass" if reopened else "unverified"
            reason = "Isolated native reopen." if reopened else "Native reopen pending."
            evidence = [reopened] if reopened else []
        elif status == "unverified":
            reason = "No matching independently scored item."
        findings.append(Finding(id=item.id, status=status, evidence=evidence, reason=reason))
    return findings


def choose_candidate(candidates):
    """Keep the best eligible scene, protecting verified hard items across repairs."""
    if not candidates:
        raise Failure("repair_exhausted", "No reproducible scene was eligible for delivery")
    return max(candidates, key=lambda c: (
        len(c["confirmed_hard"]), Decimal(c["score"]),
    ))


def complete_scene(run, cfg, *, blockout_cfg=None):
    run = run.resolve()
    with lock(run / ".completion.lock"):
        candidates, seen = [], {}
        try:
            return _complete(run, cfg, candidates, seen, blockout_cfg=blockout_cfg)
        except Failure as exc:
            if exc.code != "budget_exceeded":
                raise
            if not candidates:
                candidates.append(_technical_delivery(run))
            return _publish_completion(run, candidates, seen, budget_stop=str(exc))


def _technical_delivery(run):
    revision = read(run / "head.json")
    source = verified(run, revision)
    manifest = DeliveryManifest.model_validate(read(run / "delivery.json"))
    reopened = run / "delivery/workspace"
    reopen_report = verify_artifact(run, manifest.reopen_report)
    verify_artifact(run, manifest.validation_report)
    for ref in manifest.artifacts:
        verify_artifact(run, ref)
    if (manifest.revision != revision["revision"] or read(reopen_report)["status"] != "pass"
            or describe(reopened) != describe(source)):
        raise Failure("stale_revision", "technical delivery no longer matches its verified source")
    return {
        "snapshot": revision, "confirmed_hard": [], "score": None, "score_ref": None,
        "validation": manifest.validation_report.model_dump(),
        "reopened": str(reopened.relative_to(run)),
    }


def _complete(run, cfg, candidates, seen, *, blockout_cfg=None):
    base = run / "completion"
    delivery = base / "delivery.json"
    if delivery.exists():
        result = read(delivery)
        for ref in result["evidence"]:
            verify_artifact(run, ref)
        verified(run, result["snapshot"])
        manifest = DeliveryManifest.model_validate(read(base / "manifest.json"))
        for ref in [*manifest.artifacts, manifest.reopen_report, manifest.validation_report]:
            verify_artifact(run, ref)
        return result
    case = read(run / "case.json")
    plan = ScenePlan.model_validate(read(run / "scene-plan.json"))
    albums = read(run / "blockout-evidence.json")
    reviews = []
    # Revalidate original receipts under their original request including the old budget.
    original = blockout_cfg if blockout_cfg is not None else cfg
    review_cfg = {**original, "codex": original.get("independent_judge", original["codex"])}
    for index, revision in enumerate(albums):
        folder = base / f"blockout-{index}"
        reviews.append(review_blockout(folder, run, revision, review_cfg, live=True))
    common = set.intersection(*(set(review["local_trial_questions"]) for review in reviews))
    criteria = [item for item in plan.acceptance if item.text in common]
    if criteria and len(albums) >= 2:
        with tempfile.TemporaryDirectory() as isolated:
            answer = CodexAgent(cfg, True).invoke("scene_trial", Path(isolated), base / "trial-choice", {
                "criteria": [item.model_dump() for item in criteria], "plan": plan.model_dump(),
                "reviews": reviews,
            }, schema=TrialChoice.model_json_schema())
        choice = TrialChoice.model_validate(answer)
        if choice.criterion is not None and (choice.criterion not in {a.id for a in criteria}
                or not choice.regions or not set(choice.regions) <= {r.id for r in plan.regions}):
            raise Failure("invalid_local_trial", "trial must target a shared observed question")
        write(base / "trial-choice.json", choice.model_dump())
        for index in range(len(reviews)) if choice.criterion else ():
            folder = base / f"trial-{index}"
            refine_region(folder, run, base / f"blockout-{index}/review.json", choice.regions, cfg,
                          live=True, resume=(folder / "request.json").exists(), trial_criterion=choice.criterion)

    adapter = ThreeSceneAdapter(cfg)
    hard = {f"must{i}" for i in range(1, len(case["must_have"]) + 1)}
    hard |= {item.id for item in plan.acceptance if item.hard and item.method != "native_reopen"}

    def consider(revision, source, gates_dir, dest, parent=None):
        if revision["revision"] in seen:
            return seen[revision["revision"]]
        reopen_path = dest / "reopen/reopen.json"
        if reopen_path.is_file() and describe(reopen_path.parent / "workspace") != describe(source):
            raise Failure("stale_revision", "Reopened source changed")
        reopened = read(reopen_path) if reopen_path.is_file() else adapter.reopen(source, reopen_path.parent)
        if reopened["status"] != "pass":
            return None
        if cfg.get("world4"):
            from .world.atlas import survey_revision
            try:
                survey_revision(run, source, revision["revision"], cfg)
            except Failure as exc:
                if exc.code != "unassembled_tasks":
                    raise
                write(dest / "binding-failure.json", {"code": exc.code, "detail": str(exc)})
                return None
        judgment = score_revision(run, source, revision, dest / "review", cfg, case)
        score_ref = artifact(run, dest / "review/workspace/judge/r00/score.json")
        gates = read(gates_dir / "gates.json")
        judge_flags = judgment["acceptance_results"]
        findings = [
            Finding(id=key, status="pass" if record["status"] == "pass" else "fail",
                    evidence=[artifact(run, gates_dir / (key + ".json"))], reason=record["status"])
            for key, record in gates.items()
        ]
        findings += acceptance_findings(plan, source, judgment, score_ref, artifact(run, dest / "reopen/reopen.json"))
        known = {f.id for f in findings}
        findings += [
            Finding(id=key, status="pass" if judge_flags.get(key) else "fail" if key in judge_flags else "unverified",
                    evidence=[score_ref] if key in judge_flags else [], reason="Official prompt acceptance.")
            for key in sorted(hard - known) if key.startswith("must")
        ]
        confirmed = sorted(hard & {f.id for f in findings if f.status == "pass"})
        lost = sorted(set(parent["confirmed_hard"]) - set(confirmed)) if parent else []
        report = SceneValidationReport(revision=revision["revision"], findings=findings, tradeoffs=[
            f"Lost verified hard item {key}" for key in lost],
            selection_reason="Independent whole-scene reassessment of the reopened source.")
        record = {"snapshot": revision, "confirmed_hard": confirmed, "score": str(native_unrounded_score(judgment)),
                  "score_ref": score_ref.model_dump(), "validation": artifact(run, write_report(dest, report)).model_dump(),
                  "reopened": str((dest / "reopen/workspace").relative_to(run))}
        if not lost:
            candidates.append(record)
        seen[revision["revision"]] = record
        return record

    by_revision = {}
    for index, revision in enumerate(albums):
        source_snapshot = reviewed_source(run, revision)
        folder = verify_artifact(run, albums[revision]["snapshot"]).parent
        by_revision[revision] = consider(source_snapshot, verified(run, source_snapshot), folder / "validation",
                                        base / f"assess-blockout-{index}")
    for index, revision in enumerate(albums):
        folder = base / f"trial-{index}"
        result = folder / "result.json"
        if result.is_file() and read(result)["status"] == "staged" and by_revision[revision]:
            source_snapshot = read(folder / "snapshot.json")
            source = verified(folder, source_snapshot)
            mirrored = snapshot(run, source, case["case_id"], revision)
            consider(mirrored, source, folder / "validation", base / f"assess-trial-{index}", by_revision[revision])

    for step in range(cfg.get("whole_scene_repairs", 1)):
        parent = choose_candidate(candidates)
        score = read(verify_artifact(run, parent["score_ref"]))
        if not score.get("improvement_plan"):
            break
        dest = base / f"whole-repair-{step}"
        work = dest / "workspace"
        source = verified(run, parent["snapshot"])
        if not work.exists():
            copy_source(source, work)
            shutil.copyfile(run / "scene-plan.json", work / "scene-plan.json")
        before = describe(source)
        context = {}
        images = sorted(verify_artifact(run, parent["score_ref"]).parent.glob("img_*.png"))
        if cfg.get("world4"):
            atlas = read(run / "coverage" / parent["snapshot"]["revision"] / "atlas.json")
            survey = verify_artifact(run, atlas["evidence"])
            frames = read(survey)["frames"]
            outer = [f for f in frames if f["name"].startswith("edge-")]
            districts = [f for f in frames if f["target"] is not None]
            gaps = {key: sum(len(row["unverified"]) for row in cells.values())
                    for key, cells in atlas["cells"].items()}
            selected_views = outer + sorted(districts[::2], key=lambda f: -gaps.get(f["target"], 0))[:3]
            context["district_coverage"] = atlas["cells"]
            context["coverage_note"] = "Unverified means insufficient views. Preserve every cw3 anchor and ownership."
            context["additional_views"] = [f["name"] for f in selected_views]
            images.extend(verify_artifact(survey.parent, f["rgb"]) for f in selected_views)
        CodexAgent(cfg, True).invoke("scene_repair", work, dest / "call", {**context,
            "findings": score["improvement_plan"], "must_have": case["must_have"],
            "acceptance": score["acceptance_results"], "previous_revision": parent["snapshot"]["revision"],
        }, images=images, edit=True)
        materialize_internal_symlinks(work)
        after = describe(work)
        if (any(before[k] != after[k] for k in ("spec_sha256", "plan_sha256"))
                or filehash(work / "scene-plan.json") != filehash(run / "scene-plan.json")):
            raise Failure("protected_change", "whole-scene repair changed the locked spec or layout plan")
        if before == after:
            break
        gates = adapter.validate(work, dest / "validation")
        if len(gates) == 5 and all(g["status"] == "pass" for g in gates.values()):
            revision = snapshot(run, work, case["case_id"], parent["snapshot"]["revision"])
            consider(revision, work, dest / "validation", dest / "assessment", parent)

    if cfg.get("coverage_repair"):
        from .coverage_repair import propose

        history, skip = [], []
        v3 = cfg.get("world3")
        for step in range(cfg.get("world_repairs", 3) if v3 else 1):
            parent = choose_candidate(candidates)
            dest = base / (f"active-{step:02}" if v3 else "coverage")
            if cfg.get("diagnostic_local_judge"):
                print("Inspecting", dest, "parent score", parent["score"], flush=True)
            revision = propose(run, parent, plan, cfg, adapter, out=dest, skip=skip)
            if not revision:
                if not v3:
                    break
                decision = read(dest / "decision.json")
            else:
                candidate = consider(revision, verified(run, revision), dest / "validation",
                                     dest / "assessment", parent)
                if candidate and candidate in candidates and Decimal(candidate["score"]) < Decimal(parent["score"]):
                    candidates.remove(candidate)
                promoted = candidate is not None and choose_candidate(candidates) is candidate
                decision = dict(
                    parent=parent["snapshot"]["revision"], candidate=revision["revision"],
                    parent_score=parent["score"], candidate_score=candidate["score"] if candidate else None,
                    status="promoted" if promoted else "retained_parent",
                    reason="Local comparison, reopen, hard-item preservation and whole-scene score.",
                    provisional=True)
                write(dest / "decision.json",decision)
            if v3:
                diagnosis = read(dest/"diagnosis.json") if (dest/"diagnosis.json").exists() else {}
                target = diagnosis.get("selected")
                history.append(dict(step=step, target=target, **decision))
                write(base/"optimization.json",history)
                if cfg.get("diagnostic_local_judge"):
                    print("Optimization", history[-1], flush=True)
                if cfg.get("world4"):
                    index = read(dest / "assets.json")
                    skip.extend(index["attempted"])
                    if not index["attempted"] or len(skip) >= len(index["objects"]):
                        break
                elif not target:
                    break
                else:
                    skip.append(target)

    return _publish_completion(run, candidates, seen)


def _publish_completion(run, candidates, seen, *, budget_stop=None):
    base = run / "completion"
    best = candidates[0] if len(candidates) == 1 and candidates[0]["score"] is None else choose_candidate(candidates)
    report = SceneValidationReport.model_validate(read(verify_artifact(run, best["validation"])))
    reason = ("Selected by verified hard requirements, then native score, with stable ties."
              if best["score"] is not None else
              "Delivered the technically validated, reopened generation checkpoint. Semantic acceptance is unverified.")
    if budget_stop:
        reason += " The optimization budget prevented further candidate work."
    result_report = report.model_copy(update={"selection_reason": reason})
    report_path = write_report(base, result_report)
    reopened = run / best["reopened"]
    manifest = DeliveryManifest(revision=best["snapshot"]["revision"], backend="threejs",
        artifacts=[artifact(run, p) for p in sorted(reopened.rglob("*")) if p.is_file()],
        reopen_report=artifact(run, reopened.parent / "reopen.json"),
        validation_report=artifact(run, report_path),
        capabilities=["Editable native Three.js source", "Reopened in an isolated workspace"],
        unverified=[f.id for f in result_report.findings if f.status == "unverified"])
    write(base / "manifest.json", manifest.model_dump())
    evidence = [artifact(run, report_path)]
    if best["score_ref"] is not None:
        evidence.append(artifact(run, verify_artifact(run, best["score_ref"])))
    if budget_stop:
        stop_path = base / "budget-stop.json"
        write(stop_path, {"code": "budget_exceeded", "detail": budget_stop,
                          "selected_revision": best["snapshot"]["revision"]})
        evidence.append(artifact(run, stop_path))
    handoff(run, "06-final-delivery", manifest, evidence)
    result = {**best, "evidence": [artifact(run, base / "manifest.json").model_dump()],
              "candidates": list(seen), "eligible": [c["snapshot"]["revision"] for c in candidates]}
    if (base / "optimization.json").exists():
        result["evidence"].append(artifact(run,base/"optimization.json").model_dump())
    for step in sorted(base.glob("active-*")):
        for name in ("assets.json", "diagnosis.json", "scope.json", "decision.json", "request.json",
                     "comparison.json", "before/coverage.json", "after/coverage.json"):
            if (step/name).is_file():
                result["evidence"].append(artifact(run,step/name).model_dump())
    coverage = base / "coverage"
    if coverage.exists():
        for name in ("before/coverage.json", "diagnosis.json", "request.json", "scope.json",
                     "after/coverage.json", "comparison.json", "decision.json"):
            if (coverage / name).is_file():
                result["evidence"].append(artifact(run, coverage / name).model_dump())
    if budget_stop:
        result["evidence"].append(evidence[-1].model_dump())
    write(base / "delivery.json", result)
    return result


def write_report(dest, report):
    path = dest / "validation-report.json"
    write(path, report.model_dump())
    return path
