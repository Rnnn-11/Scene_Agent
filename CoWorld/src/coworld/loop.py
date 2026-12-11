import shutil
import tempfile
import time
from pathlib import Path

from .adapters.codex import CodexAgent
from .capture import Capture
from .contracts import PatchPlan, QueryDecision, ValidationReport, VisualEvidence
from .diagnosis import diagnose
from .evidence import collect
from .global_best import GlobalBest
from .ledger import Ledger
from .optimization_policy import costs, select
from .patch import fixture_edit, fixture_plan, scope
from .patch_permissions import compile_translations
from .query import ARMS, template
from .reference import generate
from .reference_assets import attachments, check_inputs, collect_assets
from .validate import Validator
from .workspace import (
    Failure,
    contained,
    copy_source,
    describe,
    lock,
    read,
    snapshot,
    verified,
    write,
)


def fork(source, run):
    if run.exists():
        raise Failure("run_exists", str(run))
    base = read(source / "base.json")
    verified(source, base)
    run.mkdir(parents=True)
    for ref in ("base.json", "case.json"):
        shutil.copy2(source / ref, run / ref)
    shutil.copytree(
        source / "snapshots" / base["revision"], run / "snapshots" / base["revision"]
    )
    meta = read(source / "run.json")
    judge_ref = meta.get("judge_ref")
    if judge_ref:
        judge = contained(source, judge_ref)
        if judge.is_file() and describe(judge.parents[2]) == describe(
            verified(source, base)
        ):
            shutil.copy2(judge, run / "baseline-score.json")
    ref = (
        meta["base_capture_ref"] if "base_capture_ref" in meta else meta["capture_ref"]
    )
    shutil.copytree(contained(source, ref), run / "baseline-capture")
    write(run / "head.json", base)
    write(
        run / "run.json",
        dict(
            status="ready",
            source=source.name,
            capture_ref="baseline-capture",
            base_capture_ref="baseline-capture",
            baseline_score=meta.get("baseline_score"),
            revision=base["revision"],
            completed_round=0,
        ),
    )


def publish(run, base, candidate, report, ledger):
    if (
        report.verdict != "accept"
        or report.candidate_revision != candidate["revision"]
        or report.base_revision != base["revision"]
    ):
        raise Failure("unverified_candidate", candidate["revision"])
    with lock(run / ".head.lock"):
        head = read(run / "head.json")
        if head["revision"] != candidate["revision"]:
            if (
                head["revision"] != base["revision"]
                or candidate["parent_revision"] != base["revision"]
            ):
                raise Failure("stale_revision", base["revision"])
            verified(run, candidate)
            write(run / "head.json", candidate)
        ledger.publish(candidate)


def choose(run, cfg, backend, live, arm, capdir, folder, n):
    cap = read(capdir / "manifest.json")
    initial = template(
        arm,
        cap,
        read(run / "case.json")["prompt"]
        + " Refine the visible timber detailing while preserving layout and camera.",
    )
    if backend == "fixture":
        return (
            template("skip", cap, "Use local evidence for the second pass.")
            if n > 1
            else initial
        )
    with tempfile.TemporaryDirectory() as tmp:
        data = CodexAgent(cfg, live).invoke(
            "query",
            Path(tmp),
            folder,
            {
                "candidate": initial.model_dump(),
                "allowed_modes": ARMS[arm],
                "registry": read(capdir / "registry.json")["registry"],
                "budget": cfg["budgets"],
            },
            images=[capdir / "first.png"],
            schema=QueryDecision.model_json_schema(),
        )
    return QueryDecision.model_validate(data)


def stage(run, cfg, backend, live, base, capdir, refs, folder, intents, feedback=()):
    ws = folder / "workspace"
    input_path = folder / "reference-inputs.json"
    if input_path.exists() or not (folder / "edited.json").exists():
        evidence = collect(capdir, refs)
        assets = collect_assets(run, capdir, refs, evidence, folder / "attachments")
        planner_images, planner_inputs = attachments(run, assets, attempt=folder)
        check_inputs(input_path, planner_inputs)
        if not input_path.exists():
            write(input_path, planner_inputs)
    if (folder / "edited.json").exists():
        if read(folder / "edited.json") != describe(ws):
            raise Failure("corrupt_candidate", str(ws))
        return PatchPlan.model_validate(read(folder / "patch/plan.json")), [
            VisualEvidence.model_validate(e) for e in read(folder / "evidence.json")
        ]
    registry = read(run / base["registry_ref"])["registry"]
    write(folder / "evidence.json", [e.model_dump() for e in evidence])
    if (folder / "patch/plan.json").exists():
        plan = PatchPlan.model_validate(read(folder / "patch/plan.json"))
    elif backend == "fixture":
        plan = fixture_plan(base, registry, evidence, intents)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            objective = cfg.get("editing_objective")
            raw = CodexAgent(cfg, live).invoke(
                "patch",
                Path(tmp),
                folder / "plan-call",
                {
                    "mode": "planning",
                    "base_revision": base["revision"],
                    "registry": registry,
                    "previous_findings": list(feedback),
                    "region_permissions": cfg.get("region_permissions", []),
                    "reference_assets": planner_inputs,
                    "evidence": [e.model_dump() for e in evidence],
                    **({"editing_objective": objective} if objective else {}),
                },
                images=planner_images,
                schema=PatchPlan.model_json_schema(),
            )
            plan = PatchPlan.model_validate(raw)
    objective = cfg.get("editing_objective")
    decision = objective.get("defect") if isinstance(objective, dict) else None
    if decision and decision["object_ids"] and backend != "fixture":
        targets = set(decision["object_ids"])
        if decision["intent"] != "layout":
            targets.intersection_update(read(capdir / "manifest.json")["object_ids"])
        if any(
            e.object_id not in targets or e.intent != decision["intent"]
            for e in plan.edits
        ):
            raise Failure(
                "scope_violation", "plan differs from the recorded adaptive target"
            )
    write(folder / "patch/plan.json", plan.model_dump())
    if plan.stop_reason and not plan.edits:
        return plan, evidence
    base_ws = verified(run, base)
    permissions = cfg.get("region_permissions", [])
    scope(base, plan, registry, evidence, base_ws, permissions=permissions)
    if not ws.exists():
        copy_source(base_ws, ws)
    if plan.permission is not None:
        sites = {site.object_id: site for site in plan.permission.sites}
        for path, source in compile_translations(plan, sites, base_ws).items():
            contained(ws, path).write_bytes(source.encode())
    elif backend == "fixture":
        fixture_edit(ws, plan)
    else:
        editor_images, editor_inputs = attachments(run, assets, plan, attempt=folder)
        write(folder / "editor-inputs.json", editor_inputs)
        CodexAgent(cfg, live).invoke(
            "patch",
            ws,
            folder / "edit-call",
            {
                "mode": "editing",
                "plan": plan.model_dump(),
                "reference_assets": editor_inputs,
            },
            images=editor_images,
            edit=True,
        )
        extra = {p.name for p in ws.iterdir()} - {
            "spec.json",
            "plan.json",
            "src",
            "public",
        }
        if extra:
            raise Failure("scope_violation", str(extra))
    write(folder / "edited.json", describe(ws))
    return plan, evidence


class Loop:
    def __init__(self, cfg):
        self.cfg = cfg

    def run(self, run, arm, backend, resume=False, live=False):
        with lock(run / ".loop.lock"):
            try:
                return self._run(run, arm, backend, resume, live)
            except Failure as error:
                state = read(run / "run.json")
                if state.get("status") == "running":
                    if state.get("adaptive"):
                        round_dir = (
                            run / f"rounds/r{state.get('completed_round', 0) + 1:02}"
                        )
                        policy_file = round_dir / "policy.json"
                        if policy_file.exists():
                            self.record_policy(
                                round_dir, read(policy_file), error.code, [str(error)]
                            )
                    state.update(status=error.code, stop_reason=str(error))
                    write(run / "run.json", state)
                raise

    def _run(self, run, arm, backend, resume, live):
        cfg = self.cfg
        state = read(run / "run.json")
        if state.get("backend") and state["backend"] != backend:
            raise Failure("resume_mismatch", backend)
        if not resume and state.get("status") not in ("ready", "baseline"):
            raise Failure("resume_required", str(run))
        arm = state.get("arm", arm)
        adaptive = cfg.get("adaptive", False)
        if state.get("adaptive", adaptive) != adaptive:
            raise Failure("resume_mismatch", "adaptive policy")
        if adaptive:
            state["adaptive"] = True
        ledger = Ledger(run / "ledger.sqlite")
        head = read(run / "head.json")
        verified(run, head)
        ledger.publish(head)
        if state["status"] == "complete":
            return state
        state.pop("stop_reason", None)
        state.update(backend=backend, arm=arm, status="running")
        state.setdefault("started", time.time())
        write(run / "run.json", state)
        checkpoint = GlobalBest(run, cfg, live) if "checkpoint" in cfg else None
        if checkpoint:
            checkpoint.start()
        for n in range(state.get("completed_round", 0) + 1, cfg["rounds"] + 1):
            if time.time() - state["started"] > cfg["budgets"]["wall_seconds"]:
                state.update(stop_reason="wall_budget", status="complete")
                break
            folder = run / f"rounds/r{n:02}/attempt-0"
            folder.mkdir(parents=True, exist_ok=True)
            base = (
                read(folder / "base.json")
                if (folder / "base.json").exists()
                else read(run / "head.json")
            )
            write(folder / "base.json", base)
            primary = folder
            selection_file = folder.parent / "policy.json"
            selection = read(selection_file) if selection_file.exists() else None
            repairs = sorted(folder.parent.glob("attempt-*"))
            published = [path for path in repairs if (path / "published.json").exists()]
            if published:
                folder = published[-1]
                c = read(folder / "published.json")
                report = ValidationReport.model_validate(
                    read(folder / "validation/report.json")
                )
                publish(run, base, c, report, ledger)
            else:
                capdir = contained(run, state["capture_ref"])
                if adaptive:
                    capdir, selection = self.adapt(
                        run, base, capdir, arm, folder, state
                    )
                round_cfg = (
                    cfg
                    if selection is None
                    else {
                        **cfg,
                        "editing_objective": {
                            "defect": selection,
                            "instruction": "Target the selected issue and use only permitted operations.",
                        },
                    }
                )
                result_path = folder / "refs/result.json"
                if result_path.exists() and read(result_path)["status"] == "succeeded":
                    result = read(result_path)
                    from .reference import verify_media

                    for child in result["children"]:
                        for a in child["artifacts"]:
                            verify_media(run, a)
                else:
                    if selection or "reference_rounds" in cfg:
                        mode = selection["mode"] if selection else arm
                        if (
                            "reference_rounds" in cfg
                            and n not in cfg["reference_rounds"]
                        ):
                            mode = "code-only"
                        prompt = (
                            selection["action"]
                            if selection
                            else (
                                read(run / "case.json")["prompt"]
                                + " Preserve camera and layout; improve the visible object."
                            )
                        )
                        decision = template(
                            mode, read(capdir / "manifest.json"), prompt
                        )
                        decision.reason = (
                            "Frozen reference schedule or recorded adaptive selection."
                        )
                    else:
                        decision = choose(
                            run, cfg, backend, live, arm, capdir, folder / "queries", n
                        )
                    result = generate(
                        run, decision, arm, capdir, folder / "refs", cfg, backend, live
                    )
                if result["status"] != "succeeded":
                    state.update(
                        status="blocked_live" if live else "blocked",
                        stop_reason=result["status"],
                    )
                    write(run / "run.json", state)
                    raise Failure(state["status"], str(result_path))
                feedback = []
                for attempt in range(cfg["max_repairs"] + 1):
                    folder = primary.parent / f"attempt-{attempt}"
                    folder.mkdir(exist_ok=True)
                    write(folder / "base.json", base)
                    prior = folder / "validation/report.json"
                    if prior.exists() and read(prior)["verdict"] == "reject":
                        report = ValidationReport.model_validate(read(prior))
                        feedback = report.findings
                        continue
                    plan, evidence = stage(
                        run,
                        round_cfg,
                        backend,
                        live,
                        base,
                        capdir,
                        result["children"],
                        folder,
                        [
                            selection["intent"]
                            if selection and selection["intent"] != "layout"
                            else "geometry"
                            if n == 1
                            else "appearance"
                        ],
                        feedback,
                    )
                    if not plan.edits:
                        if not plan.stop_reason:
                            raise Failure("invalid_plan", "empty patch with no reason")
                        if selection:
                            self.record_policy(
                                folder.parent, selection, "stop", plan.stop_reason
                            )
                        state.update(status="complete", stop_reason=plan.stop_reason)
                        write(run / "run.json", state)
                        return state
                    report = Validator(cfg).check(
                        run,
                        base,
                        folder / "workspace",
                        plan,
                        evidence,
                        folder / "validation",
                        n,
                    )
                    if checkpoint:
                        report = checkpoint.consider(base, folder, n, report)
                    elif report.verdict == "accept" and live:
                        from .evaluate import judge_candidate

                        report = judge_candidate(run, cfg, folder, n, report, state)
                    if report.verdict != "reject":
                        break
                    feedback = report.findings
                if report.verdict == "pending":
                    if selection:
                        self.record_policy(
                            folder.parent, selection, "pending", report.findings
                        )
                    state.update(status="pending", stop_reason=str(report.findings))
                    write(run / "run.json", state)
                    raise Failure("pending", str(folder))
                if report.verdict == "accept":
                    c = snapshot(
                        run,
                        folder / "workspace",
                        base["case_id"],
                        base["revision"],
                        read(folder / "validation/candidate/registry.json"),
                    )
                    write(folder / "published.json", c)
                    publish(run, base, c, report, ledger)
                else:
                    state["last_rejection"] = report.findings
            head = read(run / "head.json")
            if (folder / "published.json").exists():
                capture = folder / "validation/candidate"
                if live and n < cfg["rounds"]:
                    capture = folder / "capture"
                    Capture(cfg).export(verified(run, head), capture, head["revision"])
                state["capture_ref"] = str(capture.relative_to(run))
                if adaptive:
                    if report.score_ref:
                        state["current_judge_ref"] = str(
                            (folder / "validation" / report.score_ref)
                            .resolve()
                            .relative_to(run)
                        )
                    else:
                        state.pop("current_judge_ref", None)
                state["rejection_streak"] = 0
            else:
                state["rejection_streak"] = state.get("rejection_streak", 0) + 1
            if selection:
                accepted = (folder / "published.json").exists()
                self.record_policy(
                    folder.parent,
                    selection,
                    "accept" if accepted else "reject",
                    report.findings,
                )
            state.update(revision=head["revision"], completed_round=n)
            write(run / "run.json", state)
            if state["rejection_streak"] >= 2:
                state["stop_reason"] = "two_rejected_rounds"
                break
        state.update(
            status="complete",
            stop_reason=state.get("stop_reason", "round_limit"),
            elapsed_s=time.time() - state["started"],
        )
        write(run / "run.json", state)
        return state

    def adapt(self, run, base, capdir, arm, folder, state):
        policy_file = folder.parent / "policy.json"
        if policy_file.exists():
            selection = read(policy_file)
            return contained(run, selection["capture_ref"]), selection
        registry_path = contained(run, base["registry_ref"])
        judge_path = None
        if state.get("current_judge_ref"):
            judge_path = contained(run, state["current_judge_ref"])
        elif (
            base["parent_revision"] is None and (run / "baseline-score.json").is_file()
        ):
            judge_path = run / "baseline-score.json"
        diagnosis = diagnose(
            base,
            registry_path,
            judge_path,
            [capdir / "first.png"],
            run / "run.json",
        )
        write(folder.parent / "diagnosis.json", diagnosis.model_dump())
        previous = [
            path
            for path in sorted(folder.parent.parent.glob("r*/policy.json"))
            if path != policy_file
        ]
        policy = select(
            diagnosis,
            read(registry_path)["registry"],
            arm,
            self.cfg.get("region_permissions", []),
            [read(path)["fingerprint"] for path in previous],
        )
        if (
            "reference_rounds" in self.cfg
            and int(folder.parent.name[1:]) not in self.cfg["reference_rounds"]
        ):
            policy["mode"] = "code-only"
            policy["reason"] += " This round's registered schedule uses code only."
        current = read(capdir / "manifest.json")
        registry = read(registry_path)["registry"]
        target = next(
            (
                row["object_id"]
                for row in registry
                if row["object_id"] in policy["object_ids"]
                and (policy["intent"] != "layout" or row["editable"])
            ),
            None,
        )
        if policy["intent"] == "layout" and current["region_id"] != policy.get(
            "region_id"
        ):
            target = next(iter(policy["object_ids"]), None)
        if target and target not in current["object_ids"]:
            capdir = folder.parent / "capture"
            Capture(self.cfg).export(
                verified(run, base), capdir, base["revision"], object_id=target
            )
        policy.update(
            capture_ref=str(capdir.relative_to(run)), revision=base["revision"]
        )
        write(policy_file, policy)
        if previous:
            write(previous[-1].parent / "next-decision.json", policy)
        return capdir, policy

    @staticmethod
    def record_policy(round_dir, selection, status, findings):
        write(
            round_dir / "policy-outcome.json",
            {
                "selection": selection,
                "status": status,
                "findings": findings,
                "cost": costs(round_dir),
                "next": "diagnose the published head"
                if status == "accept"
                else "reconsider target and failed evidence",
            },
        )
